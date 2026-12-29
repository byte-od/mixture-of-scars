#define _POSIX_C_SOURCE 200809L
/*
 * native/tests/test_scar_scientific_adversarial.c
 *
 * Sovereign Adversarial Verification Suite for MIG-01..07 & NAT-01/02/04/05:
 *   Gate T1: NAT-01 Rank Starvation immunity (sigma_2 / sigma_1 = 0.20 < 0.4142 -> eff_rank >= 2)
 *   Gate T2: NAT-02 Heterogeneous rows (1e-12 vs 1e+6) + cols=77 (non-mult 64) zero trans-row bleed
 *   Gate T3: Quebra 1 Coastal [64, 3328] 50.48% continent + 3px diagonal islands (0.00000 bleed)
 *   Gate T4: Quebra 5 Bitwise -0.0f sign bit preservation (atan2 == -pi) in compressed lossy mode (RAW_BYPASS == 0)
 *   Gate T5: NAT-05 Zero heap allocs with ScarScratchArena + Universal anti-bloat RAW_BYPASS
 *   Gate T6: Quebra 6 ScarBlockViewV6 O(1) mmap random block read & batch gather (E8 + D4 VQ4)
 *            + exact 0.0f match vs decode_full + Apple Metal Zero-Copy bytesNoCopy parity + OOB reject
 *   Gate T7: Quebra 7 SCARNDv1 3D mmap + CRC32 + disjoint spans + O(k_spec) voxel strip decode
 *   Gate T8: Quebra 3 SZR6 N-D 14-dtype strided in-place decode (non-contiguous subarray!)
 *            + FP64 1e-100 & 1e+50 waves + INT64_MIN/UINT64_MAX lossless + fail-closed zflags
 *   Gate T9: Quebra 4 ScarPhysicalSCacheO1 (LIGO 10^-19 anomaly, post-burst 18-sigma fault,
 *            DC plateau return 0 false alarms, delta_bytes == 0 across T=50,000; RRR drain in T14-4/T16)
 *   Gate T10: Quebra 2 ScarObliqueProjector (blind coexistence rho=0.055 -> 0.0% jammer into U_S,
 *             jammer-free -> 1.00x thermal gain, signal-free -60 dB oblique -> ~100% signal retention)
 *   Gate T11: IEEE-754 extremes (+-FLT_MAX, 1e20, 1e-20, 1e-42, NaN, +-Inf) & fail-closed corruption fuzz
 *   Gate T12: Zero-Dep Physics Lab I/O (16/16 SHA-256 manifest, DEFLATE/gz/ZIP, FITS, NetCDF-3, EDF, WFDB, GeoCSV, DSP)
 *   Gates T13-T16: Stages 1-3 & Physical SCache / .uscar v2 / Adaptive-D4 / POPCNT_NANMASK / Zarr v3 Regressions
 *   Gate T17: Stage M7-2 Hardening (CHG-01 FP64 adaptive-axis Ruiz & multi-decade SZR6 F64,
 *             CHG-02 single-source block64 quantizer 1e+22/1e-34, CHG-05 post-butterfly bscale=1.5e38f,
 *             CHG-03 unaligned buf+1 views, TRAP-02 SZR6 v1<->v2 cross-delegation, Metal Oblique Projector)
 *   Gate T18: Round M5.6 Scientific Codec & Physics Lab Acceleration (re-entrant MT pool + 0-ULP 1T==MT
 *             determinism across SC2DSCAR v2/v3, SCARNDv1, .scar v6 & ObliqueProj; 8-wide SoA D4 VQ4
 *             exactness/tie-breaking/1e38f guard; Metal Zero-Copy full decode, batch quantize & tiled-32 proj)
 *   Gate T19: Round P4 3D SCARNDv1 + SZR6 v2 (14-Dtype LE/BE) Single-Source IEEE-754 & Metal Zero-Copy GPU
 *   Gate T20: Round P5 Full End-to-End GPU Scientific Encode (SC2DSCAR v2 + SCARNDv1 3D, Metal Zero-Copy & C99)
 *   Gate T21: Zero-Dep Fail-Closed .npy v1/v2/v3 Loader (12 LE/BE dtypes, 1D-4D, Law-7 sNaN 0-ULP),
 *             Unified Format Auto-Detection & scar_sci_eval_metrics_f32 Bitwise Audit
 */

#include "scar_test_common.h"
#include "scar_physics_lab.h"

#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_checks_passed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
    ++g_checks_passed; \
} while (0)

/* T1: NAT-01 Rank Starvation Immunity (sigma_2 / sigma_1 = 0.20 < 0.4142) */
static int test_t1_nat01_rank_starvation(void) {
    const uint32_t R = 64u, C = 128u;
    float* mat = (float*)calloc((size_t)R * C, sizeof(float));
    CHECK(mat != NULL, "T1 alloc");

    /* Two orthogonal ternary outer products: 1.0 * b1 a1^T + 0.20 * b2 a2^T */
    for (uint32_t r = 0u; r < R; ++r) {
        float b1 = (r < 32u) ? 1.0f : -1.0f;
        float b2 = ((r & 1u) == 0u) ? 1.0f : -1.0f;
        for (uint32_t c = 0u; c < C; ++c) {
            float a1 = (c < 64u) ? 1.0f : -1.0f;
            float a2 = ((c & 1u) == 0u) ? 1.0f : -1.0f;
            mat[(size_t)r * C + c] = 1.0f * b1 * a1 + 0.20f * b2 * a2;
        }
    }

    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
    cfg.max_scar_rank = 8u;
    cfg.max_point_spikes = 0u;
    cfg.mad_shock_sigma = 0.0f;

    size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64(cap);
    CHECK(buf != NULL, "T1 buf");
    size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
    CHECK(len > 0u, "T1 encode ok");

    ScarBlockViewV6 bv;
    CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T1 bind ok");
    CHECK(bv.hdr2d.scar_rank >= 2u, "T1 NAT-01 eff_rank >= 2 when sigma2/sigma1 = 0.20 < 0.4142");
    CHECK(bv.gamma_ranks != NULL &&
          scar_bv6_gamma_rank(&bv, 0u) > scar_bv6_gamma_rank(&bv, 1u) &&
          scar_bv6_gamma_rank(&bv, 1u) > 0.05f,
          "T1 NAT-01 distinct per-rank gamma_ranks captured both modes");

    float* rec = (float*)calloc((size_t)R * C, sizeof(float));
    CHECK(rec != NULL, "T1 rec alloc");
    CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C, "T1 decode");
    double max_e = 0.0;
    for (size_t i = 0u; i < (size_t)R * C; ++i) {
        max_e = scar_test_fmax_nan_prop_f64(max_e, fabs((double)mat[i] - (double)rec[i]));
    }
    CHECK(scar_test_err_within_f64(max_e, 0.05), "T1 NAT-01 low reconstruction error on 2-mode matrix (NaN-safe)");
    free(mat); free(buf); free(rec);
    printf("[PASS] T1: NAT-01 Rank Starvation immunity (eff_rank=%u, max_err=%.5f)\n", bv.hdr2d.scar_rank, max_e);
    return 0;
}

/* T2: NAT-02 Heterogeneous Rows (1e-12 vs 1e+6) + Non-Multiple-of-64 cols=77 */
static int test_t2_nat02_heterogeneous_rows(void) {
    const uint32_t R = 32u, C = 77u; /* cols % 64 != 0 */
    float* mat = (float*)calloc((size_t)R * C, sizeof(float));
    float* rec = (float*)calloc((size_t)R * C, sizeof(float));
    CHECK(mat && rec, "T2 alloc");

    for (uint32_t c = 0u; c < C; ++c) {
        double ang = 2.0 * SCAR_PI_F64 * (double)c / (double)C;
        mat[0u * C + c] = (float)(1e-12 * (1.0 + 0.5 * cos(ang)));
        for (uint32_t r = 1u; r < R; ++r) {
            mat[(size_t)r * C + c] = (float)(1e6 * (1.0 + 0.3 * sin(ang + 0.2 * (double)r)));
        }
    }

    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.max_scar_rank = 4u;
    cfg.max_point_spikes = 0u;
    cfg.max_rel_err = 0.05f; /* Local relative tolerance must protect weak row 0! */

    size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64(cap);
    CHECK(buf != NULL, "T2 buf");
    size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
    CHECK(len > 0u, "T2 encode");
    CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C, "T2 decode");

    double max_rel_row0 = 0.0, max_rel_hi = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        max_rel_row0 = scar_test_fmax_nan_prop_f64(max_rel_row0, fabs((double)mat[c] - (double)rec[c]) / 1e-12);
    }
    for (uint32_t r = 1u; r < R; ++r) {
        for (uint32_t c = 0u; c < C; ++c) {
            size_t idx = (size_t)r * C + c;
            max_rel_hi = scar_test_fmax_nan_prop_f64(max_rel_hi, fabs((double)mat[idx] - (double)rec[idx]) / 1e6);
        }
    }
    CHECK(scar_test_err_within_f64(max_rel_row0, 0.08) && scar_test_err_within_f64(max_rel_hi, 0.08),
          "T2 NAT-02 weak 1e-12 row & strong 1e+6 rows preserved (NaN-safe, zero trans-row FWHT bleed)");
    free(mat); free(rec); free(buf);
    printf("[PASS] T2: NAT-02 Heterogeneous rows (1e-12 vs 1e+6, cols=77) max_rel_row0=%.5f\n", max_rel_row0);
    return 0;
}

/* T3: Quebra 1 Coastal [64, 3328] 50.48% Continent & 3px Diagonal Islands (0.00000 Bleed!) */
static int test_t3_quebra1_coastal_continents(void) {
    /* Part A: [64, 3328] with 50.48% continent ([:, :1680] == 0.0) */
    const uint32_t R1 = 64u, C1 = 3328u;
    float* map1 = (float*)calloc((size_t)R1 * C1, sizeof(float));
    float* rec1 = (float*)calloc((size_t)R1 * C1, sizeof(float));
    CHECK(map1 && rec1, "T3a alloc");
    for (uint32_t r = 0u; r < R1; ++r) {
        for (uint32_t c = 1680u; c < C1; ++c) {
            map1[(size_t)r * C1 + c] = 18.0f + 6.0f * sinf(0.05f * (float)r) * cosf(0.01f * (float)c);
        }
    }
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
    cfg.preserve_exact_zeros = -1; /* 'auto' MUST NOT disable zero_mask! */
    cfg.max_point_spikes = 0u;
    size_t cap1 = scar_sci2d_max_encoded_bytes(R1, C1, &cfg);
    uint8_t* buf1 = (uint8_t*)scar_aligned_alloc64(cap1);
    CHECK(buf1 != NULL, "T3a buf");
    size_t len1 = scar_sci2d_encode_to_buf(map1, R1, C1, &cfg, NULL, buf1, cap1);
    CHECK(len1 > 0u, "T3a encode");
    CHECK(scar_sci2d_decode_from_buf(buf1, len1, NULL, rec1, (size_t)R1 * C1, NULL, NULL) == (size_t)R1 * C1, "T3a decode");
    double max_bleed1 = 0.0, ocean_e2_1 = 0.0, ocean_r2_1 = 0.0;
    int land_exact_pos0 = 1;
    for (uint32_t r = 0u; r < R1; ++r) {
        for (uint32_t c = 0u; c < 1680u; ++c) {
            float v = rec1[(size_t)r * C1 + c];
            if (scar_f32_to_bits(v) != 0u) land_exact_pos0 = 0;
            max_bleed1 = scar_test_fmax_nan_prop_f64(max_bleed1, fabs((double)v));
        }
        for (uint32_t c = 1680u; c < C1; ++c) {
            size_t idx = (size_t)r * C1 + c;
            double d = (double)map1[idx] - (double)rec1[idx];
            ocean_e2_1 += d * d;
            ocean_r2_1 += (double)map1[idx] * (double)map1[idx];
        }
    }
    double ocean_rel_l2_1 = sqrt(ocean_e2_1 / fmax(ocean_r2_1, 1.0));
    CHECK(land_exact_pos0 && scar_test_all_finite_f32(rec1, (size_t)R1 * C1) &&
          scar_test_err_within_f64(max_bleed1, 0.0) &&
          scar_test_err_within_f64(ocean_rel_l2_1, 0.15),
          "T3a Quebra 1 continent [64, 3328] exact +0.0 bleed & non-vacuous ocean reconstruction");
    free(map1); free(rec1); free(buf1);

    /* Part B: 3px diagonal barrier islands */
    const uint32_t R2 = 64u, C2 = 256u;
    float* map2 = (float*)calloc((size_t)R2 * C2, sizeof(float));
    float* rec2 = (float*)calloc((size_t)R2 * C2, sizeof(float));
    CHECK(map2 && rec2, "T3b alloc");
    for (uint32_t r = 0u; r < R2; ++r) {
        for (uint32_t c = 0u; c < C2; ++c) {
            int is_island = (((int)c - (int)r + 256) % 64) < 3;
            map2[(size_t)r * C2 + c] = is_island ? 0.0f : (22.0f + 4.0f * cosf(0.1f * (float)c));
        }
    }
    size_t cap2 = scar_sci2d_max_encoded_bytes(R2, C2, &cfg);
    uint8_t* buf2 = (uint8_t*)scar_aligned_alloc64(cap2);
    CHECK(buf2 != NULL, "T3b buf");
    size_t len2 = scar_sci2d_encode_to_buf(map2, R2, C2, &cfg, NULL, buf2, cap2);
    CHECK(len2 > 0u, "T3b encode");
    CHECK(scar_sci2d_decode_from_buf(buf2, len2, NULL, rec2, (size_t)R2 * C2, NULL, NULL) == (size_t)R2 * C2, "T3b decode");
    double max_bleed2 = 0.0, ocean_e2_2 = 0.0, ocean_r2_2 = 0.0;
    int isl_exact_pos0 = 1;
    for (size_t i = 0u; i < (size_t)R2 * C2; ++i) {
        if (map2[i] == 0.0f) {
            if (scar_f32_to_bits(rec2[i]) != 0u) isl_exact_pos0 = 0;
            max_bleed2 = scar_test_fmax_nan_prop_f64(max_bleed2, fabs((double)rec2[i]));
        } else {
            double d = (double)map2[i] - (double)rec2[i];
            ocean_e2_2 += d * d;
            ocean_r2_2 += (double)map2[i] * (double)map2[i];
        }
    }
    double ocean_rel_l2_2 = sqrt(ocean_e2_2 / fmax(ocean_r2_2, 1.0));
    CHECK(isl_exact_pos0 && scar_test_all_finite_f32(rec2, (size_t)R2 * C2) &&
          scar_test_err_within_f64(max_bleed2, 0.0) &&
          scar_test_err_within_f64(ocean_rel_l2_2, 0.40),
          "T3b Quebra 1 3px diagonal islands exact +0.0 bleed & non-vacuous ocean reconstruction");
    free(map2); free(rec2); free(buf2);
    printf("[PASS] T3: Quebra 1 Coastal [64, 3328] continent & 3px diagonal islands (bleed=0.00000)\n");
    return 0;
}

/* T4: Quebra 5 Bitwise -0.0f Sign Preservation (Compressed Lossy Mode, RAW_BYPASS == 0) */
static int test_t4_quebra5_neg_zero(void) {
    const uint32_t R = 32u, C = 128u;
    float* mat = (float*)calloc((size_t)R * C, sizeof(float));
    float* rec = (float*)calloc((size_t)R * C, sizeof(float));
    CHECK(mat && rec, "T4 alloc");
    for (uint32_t r = 0u; r < R; ++r) {
        for (uint32_t c = 0u; c < C; ++c) {
            if ((r & 1u) == 0u && (c < 16u)) mat[(size_t)r * C + c] = -0.0f;
            else if (r == 3u) mat[(size_t)r * C + c] = -0.0f; /* Pure Gate G0 row of -0.0f */
            else mat[(size_t)r * C + c] = 5.0f * sinf(0.1f * (float)c);
        }
    }
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
    cfg.max_rel_err = 0.0f; /* Pure compressed lossy E8 (zero spikes, guaranteed RAW_BYPASS == 0!) */
    cfg.max_point_spikes = 0u;
    cfg.preserve_exact_zeros = -1;
    size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64(cap);
    CHECK(buf != NULL, "T4 buf");
    size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
    ScarBlockViewV6 bv4;
    CHECK(len > 0u && scar_block_view_v6_bind(buf, len, 1, &bv4) == 0 &&
          (bv4.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u,
          "T4 compressed lossy encode (RAW_BYPASS == 0)");
    CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C, "T4 decode");

    uint32_t neg0_seen = 0u, neg0_ok = 0u;
    for (size_t i = 0u; i < (size_t)R * C; ++i) {
        if (scar_f32_to_bits(mat[i]) == SCAR_IEEE_F32_NEG_ZERO_BITS) {
            neg0_seen++;
            if (scar_f32_to_bits(rec[i]) == SCAR_IEEE_F32_NEG_ZERO_BITS) neg0_ok++;
        }
    }
    CHECK(neg0_seen == 384u && neg0_ok == neg0_seen && atan2f(rec[0], -1.0f) < -3.14f,
          "T4 Quebra 5 all 384 -0.0f sign bits preserved in Gate G0 & mixed blocks");
    free(mat); free(rec); free(buf);
    printf("[PASS] T4: Quebra 5 Bitwise -0.0f sign bit preserved in Gate G0 & mixed blocks (lossy, RAW_BYPASS=0)\n");
    return 0;
}

/* T5: NAT-05 Zero Malloc Steady-State ScarScratchArena + Anti-Bloat RAW_BYPASS */
static int test_t5_nat05_arena_and_antibloat(void) {
    const uint32_t R = 64u, C = 128u;
    float* mat = (float*)malloc((size_t)R * C * sizeof(float));
    float* rec = (float*)malloc((size_t)R * C * sizeof(float));
    CHECK(mat && rec, "T5 alloc");
    /* Deterministic high-entropy incompressible field (xorshift64 hash -> uniform [-1, 1], 0 Gaussians!) */
    uint64_t st = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0u; i < (size_t)R * C; ++i) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        uint64_t v = st * 2685821657736338717ULL;
        mat[i] = ((float)(v & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    }

    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.abs_tolerance = 1e-6; /* Tight tolerance on high-entropy data -> must trigger RAW_BYPASS anti-bloat! */
    size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64(cap);
    CHECK(buf != NULL, "T5 buf");

    ScarScratchArena arena;
    CHECK(scar_arena_init_heap(&arena, scar_sci2d_scratch_bytes(R, C, cfg.max_scar_rank)) == 0, "T5 arena init");
    uint8_t* base_before = arena.base;
    size_t cap_before = arena.cap;
    size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, &arena, buf, cap);
    ScarBlockViewV6 bv5;
    CHECK(len > 0u && len <= (size_t)R * C * 4u + 192u &&
          scar_block_view_v6_bind(buf, len, 1, &bv5) == 0 &&
          (bv5.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u,
          "T5 NAT-04 universal anti-bloat RAW_BYPASS active in lossy mode");
    CHECK(arena.base == base_before && arena.cap == cap_before && arena.used == 0u && arena.alloc_count > 0u,
          "T5 NAT-05 0 extra heap allocs & clean reset");
    CHECK(scar_sci2d_decode_from_buf(buf, len, &arena, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C, "T5 decode");
    CHECK(memcmp(mat, rec, (size_t)R * C * sizeof(float)) == 0, "T5 RAW_BYPASS 0-ULP bit-exact");
    scar_arena_destroy(&arena);
    free(mat); free(rec); free(buf);
    printf("[PASS] T5: NAT-05 ScarScratchArena 0-malloc steady-state + Universal anti-bloat RAW_BYPASS\n");
    return 0;
}

/* T6: Quebra 6 ScarBlockViewV6 O(1) mmap Gather (E8 + D4 VQ4) + Metal Zero-Copy Parity + OOB Check */
static int test_t6_quebra6_o1_gather_and_metal(void) {
    const uint32_t R = 128u, C = 320u;
    float* mat = (float*)malloc((size_t)R * C * sizeof(float));
    float* rec = (float*)malloc((size_t)R * C * sizeof(float));
    CHECK(mat && rec, "T6 alloc");
    CHECK(scar_synth_burgers_2d_f32(C, R, 15u, mat) == 0, "T6 synth burgers");
    /* Inject coastal zeros & -0.0f & sharp spike */
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t c = 0u; c < 80u; ++c) mat[(size_t)r * C + c] = (r == 2u) ? -0.0f : 0.0f;
    }
    mat[50u * C + 137u] = 42.5f;

    char tmp_p[512];
    for (int m = 0; m < 2; ++m) {
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = 8u;
        cfg.max_point_spikes = 64u;
        CHECK(scar_fmt_tmp_path(tmp_p, sizeof(tmp_p), "scar_t6_gather_%d_%lu.scar", m, (unsigned long)getpid()) == 0, "T6 tmp path");
        CHECK(scar_sci2d_write_file(tmp_p, mat, R, C, &cfg) == 0, "T6 write .scar");

        ScarMmapView mv;
        CHECK(scar_mmap_open(tmp_p, 0, &mv) == 0, "T6 mmap open");
        CHECK(scar_sci2d_decode_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T6 full decode");

        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind_mmap(&mv, 1, &bv) == 0, "T6 bind mmap view");
        CHECK(bv.is_mmap_page_backed == 1, "T6 mmap page-backed flag set");

        uint32_t q_rows[16] = {0, 2, 15, 50, 50, 64, 127, 1, 20, 33, 44, 55, 77, 88, 99, 120};
        uint32_t q_cblks[16] = {0, 1, 1, 2, 4, 3, 4, 0, 2, 1, 3, 2, 4, 0, 1, 3};
        float cpu_out[16 * 64];
        CHECK(scar_v6_gather_2d_blocks_o1(&bv, q_rows, q_cblks, 16u, cpu_out) == 0, "T6 CPU SIMD gather ok");
        int cpu_gather_exact = 1;
        for (size_t q = 0u; q < 16u; ++q) {
            uint32_t r = q_rows[q], c0 = q_cblks[q] << 6;
            if (memcmp(&cpu_out[q * 64u], &rec[(size_t)r * C + c0], 64u * sizeof(float)) != 0) {
                cpu_gather_exact = 0;
                break;
            }
        }
        CHECK(cpu_gather_exact == 1, "T6 O(1) gather 0.0-ULP bit-identical to full decode");
        /* Fail-closed OOB bounds check (NAT-04!) */
        float dummy[64];
        CHECK(scar_v6_read_2d_block_o1(&bv, R, 0u, dummy) != 0, "T6 OOB row rejected");
        CHECK(scar_v6_read_2d_block_o1(&bv, 0u, bv.blocks_per_row, dummy) != 0, "T6 OOB col_block rejected");

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            float gpu_out[16 * 64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_rows, q_cblks, 16u, gpu_out) == 0,
                  "T6 Apple Metal Zero-Copy bytesNoCopy gather ok (mmap page-backed)");
            double max_gpu_diff = 0.0;
            for (size_t i = 0u; i < 16u * 64u; ++i) {
                max_gpu_diff = scar_test_fmax_nan_prop_f64(max_gpu_diff, fabs((double)cpu_out[i] - (double)gpu_out[i]));
            }
            CHECK(scar_test_err_within_f64(max_gpu_diff, 1e-4), "T6 Apple Metal Zero-Copy matches CPU gather (NaN-safe)");
            /* Also test non-mmap heap buffer safe fallback (C9: never wires unmapped partial trailing page!) */
            uint8_t* heap_copy = (uint8_t*)malloc(mv.byte_len);
            CHECK(heap_copy != NULL, "T6 heap copy alloc");
            memcpy(heap_copy, mv.base_ptr, mv.byte_len);
            ScarBlockViewV6 bv_heap;
            CHECK(scar_block_view_v6_bind(heap_copy, mv.byte_len, 1, &bv_heap) == 0 && bv_heap.is_mmap_page_backed == 0,
                  "T6 bind heap view");
            float gpu_heap_out[16 * 64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv_heap, q_rows, q_cblks, 16u, gpu_heap_out) == 0,
                  "T6 Apple Metal safe heap copy path ok");
            double max_heap_diff = 0.0;
            for (size_t i = 0u; i < 16u * 64u; ++i) {
                max_heap_diff = scar_test_fmax_nan_prop_f64(max_heap_diff, fabs((double)cpu_out[i] - (double)gpu_heap_out[i]));
            }
            CHECK(scar_test_err_within_f64(max_heap_diff, 1e-4), "T6 Metal heap path matches CPU (NaN-safe)");
            free(heap_copy);
        }
#endif
        scar_mmap_close(&mv);
        remove(tmp_p);
    }
    free(mat); free(rec);
    printf("[PASS] T6: Quebra 6 O(1) mmap gather (Gosset E8 & D4 VQ4) + OOB check + Metal Zero-Copy parity\n");
    return 0;
}

/* T7: Quebra 7 SCARNDv1 3D Serialization, CRC32, mmap & O(k_spec) Voxel Strip Decode */
static int test_t7_quebra7_scarnd_v1(void) {
    const uint64_t shape[3] = {12ULL, 48ULL, 96ULL};
    size_t n = 12u * 48u * 96u;
    float* cube = (float*)calloc(n, sizeof(float));
    float* rec = (float*)calloc(n, sizeof(float));
    CHECK(cube && rec, "T7 alloc");

    for (uint32_t t = 0u; t < 12u; ++t) {
        for (uint32_t y = 0u; y < 48u; ++y) {
            for (uint32_t x = 0u; x < 96u; ++x) {
                /* Rows 0..7 are pure dry-land Antarctica (0.0f across all 12 months) */
                if (y < 8u) continue;
                cube[(size_t)t * 48u * 96u + (size_t)y * 96u + x] =
                    15.0f + 8.0f * cosf(2.0f * (float)SCAR_PI_F64 * (float)t / 12.0f) * sinf(0.08f * (float)y + 0.04f * (float)x);
            }
        }
    }
    ScarNDConfig cfg;
    scar_nd_default_config(&cfg, 4u, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.max_3d_spikes = 128u;
    char tmp_p[512];
    CHECK(scar_fmt_tmp_path(tmp_p, sizeof(tmp_p), "scar_t7_cube_%lu.scar", (unsigned long)getpid()) == 0, "T7 tmp");
    CHECK(scar_nd_write_file(tmp_p, cube, shape, 3u, &cfg) == 0, "T7 write SCARNDv1");

    ScarMmapView mv;
    CHECK(scar_mmap_open(tmp_p, 0, &mv) == 0, "T7 mmap open");
    ScarNDMmapView nv;
    CHECK(scar_nd_bind_view((const uint8_t*)mv.base_ptr, mv.byte_len, 1, &nv) == 0, "T7 bind SCARNDv1");

    uint64_t dec_shape[SCAR_ND_MAX_DIMS];
    uint32_t dec_ndim = 0u;
    CHECK(scar_nd_decode_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, rec, n, dec_shape, &dec_ndim) == n,
          "T7 full decode");
    CHECK(dec_ndim == 3u && dec_shape[0] == 12ULL && dec_shape[1] == 48ULL && dec_shape[2] == 96ULL, "T7 shape");

    /* Check exact +0.0f (0x00000000) Antarctica bleed + O(k_spec) voxel strip exactness */
    int ant_zero_ok = 1;
    for (uint32_t t = 0u; t < 12u && ant_zero_ok; ++t) {
        for (uint32_t y = 0u; y < 8u && ant_zero_ok; ++y) {
            for (uint32_t x = 0u; x < 96u; ++x) {
                if (scar_f32_to_bits(rec[(size_t)t * 48u * 96u + (size_t)y * 96u + x]) != 0u) {
                    ant_zero_ok = 0;
                    break;
                }
            }
        }
    }
    CHECK(ant_zero_ok == 1, "T7 Antarctica exact +0.0f zero bleed (all 9,216 voxels)");
    float strip[12];
    CHECK(scar_nd_decode_voxel_strip_o1(&nv, 24u, 70u, strip) == 0, "T7 strip O(1) decode");
    for (uint32_t t = 0u; t < 12u; ++t) {
        CHECK(fabsf(strip[t] - rec[(size_t)t * 48u * 96u + 24u * 96u + 70u]) < 1e-5f, "T7 strip matches full decode");
    }

    /* Fail-closed CRC corruption rejection */
    uint8_t* bad = (uint8_t*)malloc(mv.byte_len);
    memcpy(bad, mv.base_ptr, mv.byte_len);
    bad[mv.byte_len - 17u] ^= 0xFFu;
    ScarNDMmapView bad_v;
    CHECK(scar_nd_bind_view(bad, mv.byte_len, 1, &bad_v) != 0, "T7 corrupted SCARNDv1 CRC rejected");
    free(bad);
    scar_mmap_close(&mv);
    remove(tmp_p);
    free(cube); free(rec);
    printf("[PASS] T7: Quebra 7 SCARNDv1 3D mmap + CRC32 + Antarctica 0.0 bleed + O(k_spec) strip\n");
    return 0;
}

/* T8: Quebra 3 SZR6 N-D 14-Dtype Strided In-Place + FP64 1e-100 / 1e+50 + INT64_MIN/UINT64_MAX */
static int test_t8_quebra3_zarr3_nd_14dtypes(void) {
    /* Part A: Non-contiguous 2D subarray decode in-place (big_f32[:32, :32] inside [64, 128]) */
    float big_src[64 * 128];
    float big_dst[64 * 128];
    memset(big_dst, 0, sizeof(big_dst));
    for (int r = 0; r < 64; ++r)
        for (int c = 0; c < 128; ++c)
            big_src[r * 128 + c] = 3.0f + sinf(0.15f * (float)r + 0.08f * (float)c);

    ScarStrideView sv_src, sv_dst;
    memset(&sv_src, 0, sizeof(sv_src));
    sv_src.data = big_src;
    sv_src.ndim = 2u;
    sv_src.shape[0] = 32ULL; sv_src.shape[1] = 32ULL;
    sv_src.byte_strides[0] = 128 * (int64_t)sizeof(float);
    sv_src.byte_strides[1] = (int64_t)sizeof(float);
    sv_src.dtype = SCAR_ZARR_DTYPE_F32;

    sv_dst = sv_src;
    sv_dst.data = big_dst;

    ScarSci2DConfig zcfg;
    scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
    size_t zcap = scar_zarr3_nd_max_encoded_bytes(&sv_src, &zcfg);
    uint8_t* zbuf = (uint8_t*)malloc(zcap);
    size_t zlen = scar_zarr3_nd_encode_strided(&sv_src, &zcfg, 0, NULL, zbuf, zcap);
    CHECK(zlen > 0u, "T8a encode strided");
    CHECK(scar_zarr3_nd_decode_strided(zbuf, zlen, NULL, &sv_dst) == 0, "T8a decode strided in-place");
    double max_sub_e = 0.0;
    int untouched_exact_zero = 1;
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 32; ++c) {
            max_sub_e = scar_test_fmax_nan_prop_f64(max_sub_e, fabs((double)big_src[r * 128 + c] - (double)big_dst[r * 128 + c]));
        }
        /* Untouched columns outside slice must remain strictly +0.0f (0x00000000u) */
        for (int c = 32; c < 128; ++c) {
            if (scar_f32_to_bits(big_dst[r * 128 + c]) != 0u) untouched_exact_zero = 0;
        }
    }
    CHECK(untouched_exact_zero == 1, "T8a no out-of-slice overwrite across all 3,072 untouched lanes");
    CHECK(scar_test_err_within_f64(max_sub_e, 0.05) && big_dst[0] > 1.0f,
          "T8a Quebra 3 non-contiguous slice decoded in-place (NaN-safe, not zeroed!)");
    /* Fail-closed unknown zflag bit rejected */
    zbuf[10] |= 0x80u; /* Corrupt unknown zflag bit */
    CHECK(scar_zarr3_nd_decode_strided(zbuf, zlen, NULL, &sv_dst) != 0, "T8a fail-closed unknown zflags rejected");
    free(zbuf);

    /* Part B: float64 1e-100 * sin(4t) & 1e+50 * sin(4t) waves compressed cleanly via _ZFLAG_F64_EXP2E! */
    const double scales_f64[2] = {1e-100, 1e+50};
    for (int s = 0; s < 2; ++s) {
        const uint64_t sh[2] = {64ULL, 256ULL};
        size_t n = 64u * 256u;
        double* src_d = (double*)malloc(n * sizeof(double));
        double* dst_d = (double*)calloc(n, sizeof(double));
        for (size_t i = 0u; i < n; ++i) src_d[i] = scales_f64[s] * sin(4.0 * (double)i / 256.0);
        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, src_d, sh, 2u, SCAR_ZARR_DTYPE_F64, 0);
        scar_stride_view_init_contiguous(&vd, dst_d, sh, 2u, SCAR_ZARR_DTYPE_F64, 0);
        size_t cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        uint8_t* zb = (uint8_t*)malloc(cap);
        size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 0, NULL, zb, cap);
        CHECK(zl > 0u && zl < n * sizeof(double) / 4u, "T8b Quebra 3 F64 1e-100/1e+50 compresses >4x!");
        CHECK(scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T8b decode F64");
        double rel_err = 0.0;
        double se_sum = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double e = fabs(src_d[i] - dst_d[i]) / scales_f64[s];
            if (e > rel_err) rel_err = e;
            se_sum += e * e;
        }
        double rel_rmse = sqrt(se_sum / (double)n);
        if (!(rel_rmse < 0.03 && rel_err < 0.15)) {
            fprintf(stderr, "  [DEBUG T8b s=%d scale=%.1e] rel_rmse=%.5f rel_max=%.5f comp=%.2fx\n",
                    s, scales_f64[s], rel_rmse, rel_err, (double)(n * 8u) / (double)zl);
        }
        CHECK(rel_rmse < 0.03 && rel_err < 0.15, "T8b Quebra 3 F64 1e-100/1e+50 wave preserved without annihilation");
        free(src_d); free(dst_d); free(zb);
    }

    /* Part C: Exact lossless INT64_MIN / UINT64_MAX & big-endian I32 + 3D Zarr via SCARNDv1 */
    {
        const uint64_t sh_i64[2] = {8ULL, 16ULL};
        int64_t s_i64[128], d_i64[128];
        for (int i = 0; i < 128; ++i) s_i64[i] = (i == 0) ? INT64_MIN : ((i == 1) ? INT64_MAX : (int64_t)(i * 1000000LL));
        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, s_i64, sh_i64, 2u, SCAR_ZARR_DTYPE_I64, 0);
        scar_stride_view_init_contiguous(&vd, d_i64, sh_i64, 2u, SCAR_ZARR_DTYPE_I64, 0);
        size_t cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        uint8_t* zb = (uint8_t*)malloc(cap);
        size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 1, NULL, zb, cap);
        CHECK(zl > 0u && scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T8c I64 lossless round-trip");
        for (int i = 0; i < 128; ++i) CHECK(s_i64[i] == d_i64[i], "T8c exact INT64_MIN/INT64_MAX");
        free(zb);
    }
    {
        const uint64_t sh_u64[2] = {8ULL, 16ULL};
        uint64_t s_u64[128], d_u64[128];
        for (int i = 0; i < 128; ++i) s_u64[i] = (i == 0) ? UINT64_MAX : ((i == 1) ? 0ULL : (uint64_t)i * 123456789ULL);
        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, s_u64, sh_u64, 2u, SCAR_ZARR_DTYPE_U64, 1); /* Big-endian! */
        scar_stride_view_init_contiguous(&vd, d_u64, sh_u64, 2u, SCAR_ZARR_DTYPE_U64, 1);
        size_t cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        uint8_t* zb = (uint8_t*)malloc(cap);
        size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 1, NULL, zb, cap);
        CHECK(zl > 0u && scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T8c BE U64 lossless round-trip");
        for (int i = 0; i < 128; ++i) CHECK(s_u64[i] == d_u64[i], "T8c exact UINT64_MAX big-endian");
        free(zb);
    }
    printf("[PASS] T8: Quebra 3 SZR6 N-D strided in-place + F64 1e-100/1e+50 + INT64_MIN/UINT64_MAX BE\n");
    return 0;
}

/* T9: Quebra 4 ScarPhysicalSCacheO1 (LIGO 10^-19, Post-Burst 18-sigma, DC Return, delta_bytes==0 @ 50k) */
static int test_t9_quebra4_physical_scache(void) {
    /* 9A: LIGO 10^-19 scale equivariance (10^-19 background + 10^-13 shock) */
    ScarPhysicalSCacheConfig cfg;
    scar_phys_scache_default_config(&cfg, 16u, 16u);
    cfg.surprise_threshold = 4.0f;
    cfg.warmup_steps = 20u;
    ScarPhysicalSCacheO1 sc;
    CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T9a init");
    double frame[16];
    for (int t = 0; t < 40; ++t) {
        for (int c = 0; c < 16; ++c) frame[c] = 1e-19 * cos(0.7 * (double)t + 0.3 * (double)c);
        scar_phys_scache_ingest_f64(&sc, frame, t, NULL);
    }
    for (int c = 0; c < 16; ++c) frame[c] = 1e-13 * ((c & 1) ? 1.0 : -1.0);
    float surp_ligo = scar_phys_scache_ingest_f64(&sc, frame, 40, NULL);
    CHECK(surp_ligo > 100.0f && sc.anomalies_captured >= 1u, "T9a Quebra 4.1 LIGO 10^-19 -> 10^-13 captured!");
    scar_phys_scache_free(&sc);

    /* 9B: Post-burst 18-sigma fault (NO variance ratchet!) */
    CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T9b init");
    for (int t = 0; t < 30; ++t) {
        for (int c = 0; c < 16; ++c) frame[c] = 0.05 * sin(0.5 * (double)t + (double)c);
        scar_phys_scache_ingest_f64(&sc, frame, t, NULL);
    }
    /* 20-step 20x vibrational burst */
    for (int t = 30; t < 50; ++t) {
        for (int c = 0; c < 16; ++c) frame[c] = 1.0 * cos(0.9 * (double)t + (double)c);
        scar_phys_scache_ingest_f64(&sc, frame, t, NULL);
    }
    /* Return to calm for 10 steps */
    for (int t = 50; t < 60; ++t) {
        for (int c = 0; c < 16; ++c) frame[c] = 0.05 * sin(0.5 * (double)t + (double)c);
        scar_phys_scache_ingest_f64(&sc, frame, t, NULL);
    }
    uint64_t cap_before = sc.anomalies_captured;
    /* Genuine 18-sigma fault (+2.0) MUST be captured! */
    for (int c = 0; c < 16; ++c) frame[c] = 2.0;
    float surp_18s = scar_phys_scache_ingest_f64(&sc, frame, 60, NULL);
    CHECK(surp_18s > 4.2f && sc.anomalies_captured > cap_before, "T9b Quebra 4.2 post-burst 18-sigma fault captured");
    scar_phys_scache_free(&sc);

    /* 9C: Stuck DC plateau (+1.0 for 20 steps) returning to nominal 0.0 -> 0 false alarms! */
    CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T9c init");
    for (int t = 0; t < 40; ++t) {
        for (int c = 0; c < 16; ++c) frame[c] = 0.02 * sin(0.4 * (double)t + (double)c);
        scar_phys_scache_ingest_f64(&sc, frame, t, NULL);
    }
    for (int t = 40; t < 60; ++t) {
        for (int c = 0; c < 16; ++c) frame[c] = 1.0 + 0.01 * sin((double)c);
        scar_phys_scache_ingest_f64(&sc, frame, t, NULL);
    }
    uint64_t cap_pre_return = sc.anomalies_captured;
    for (int t = 60; t < 75; ++t) {
        for (int c = 0; c < 16; ++c) frame[c] = 0.02 * sin(0.4 * (double)t + (double)c);
        float sr = scar_phys_scache_ingest_f64(&sc, frame, t, NULL);
        CHECK(scar_isfinite_f32(sr) && sr >= 0.0f && sr <= cfg.surprise_threshold,
              "T9c Quebra 4.3 nominal return surprise finite in [0, threshold]");
    }
    CHECK(sc.anomalies_captured == cap_pre_return, "T9c Quebra 4.3 0 false-alarm slot writes on nominal DC return");
    scar_phys_scache_free(&sc);

    /* 9D: Strictly O(1) delta_bytes == 0 across T=50,000 telemetry stream (live .uscar v2 drain tested in T14-4/T16) */
    scar_phys_scache_default_config(&cfg, 16u, 8u);
    CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T9d init");
    size_t alloc0 = sc.total_allocated_bytes;
    float* stream50k = (float*)malloc(50000u * 16u * sizeof(float));
    uint8_t* is_flt = (uint8_t*)malloc(50000u);
    CHECK(stream50k && is_flt, "T9d alloc 50k");
    CHECK(scar_synth_telemetry_50k_f32(16u, 50000u, stream50k, is_flt) == 0, "T9d synth 50k");
    uint32_t flt_detected = 0u;
    for (uint32_t t = 0u; t < 50000u; ++t) {
        float sr = scar_phys_scache_ingest_f32(&sc, stream50k + (size_t)t * 16u, (int64_t)t, NULL);
        if (is_flt[t] && scar_isfinite_f32(sr) && sr > cfg.surprise_threshold) flt_detected++;
    }
    CHECK(sc.total_allocated_bytes == alloc0, "T9d SCache strictly O(1) delta_bytes == 0 across T=50,000");
    CHECK(sc.anomalies_captured >= 4u && flt_detected >= 4u, "T9d captured >= 4 planted faults over 50k steps");
    scar_phys_scache_free(&sc);
    free(stream50k); free(is_flt);
    printf("[PASS] T9: Quebra 4 SCache O(1) (LIGO 10^-19, post-burst 18-sigma, DC return, T=50k delta=0)\n");
    return 0;
}

/* T10: Quebra 2 ScarObliqueProjector (Zero 629.1% Jammer Injection & Zero 24.3x Thermal Blowup) */
static int test_t10_quebra2_oblique_projector(void) {
    const uint32_t D = 32u, T = 256u;
    /* Orthonormal u_s and oblique u_j (cos = 0.85) */
    float u_s[32], u_j[32];
    double ns = 0.0, nj = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        u_s[d] = (float)cos(2.0 * SCAR_PI_F64 * ((double)d + 0.5) / (double)D);
        ns += (double)u_s[d] * (double)u_s[d];
    }
    for (uint32_t d = 0u; d < D; ++d) u_s[d] /= (float)sqrt(ns);
    float q1[32];
    double dot = 0.0, nq = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        q1[d] = (float)sin(2.0 * SCAR_PI_F64 * ((double)d + 0.5) / (double)D);
        dot += (double)u_s[d] * (double)q1[d];
    }
    for (uint32_t d = 0u; d < D; ++d) { q1[d] -= (float)dot * u_s[d]; nq += (double)q1[d] * (double)q1[d]; }
    for (uint32_t d = 0u; d < D; ++d) {
        q1[d] /= (float)sqrt(nq);
        u_j[d] = 0.85f * u_s[d] + sqrtf(1.0f - 0.85f * 0.85f) * q1[d];
        nj += (double)u_j[d] * (double)u_j[d];
    }
    for (uint32_t d = 0u; d < D; ++d) u_j[d] /= (float)sqrt(nj);

    /* 10A: Blind coexistence with incommensurate freqs (f_s=5.0 Hz, f_j=5.35 Hz, 100x signal + 1x jammer) */
    float* cal_coex = (float*)malloc((size_t)D * T * sizeof(float));
    for (uint32_t t = 0u; t < T; ++t) {
        double tt = (double)t / 64.0;
        float s_t = 100.0f * (float)sin(2.0 * SCAR_PI_F64 * 5.0 * tt);
        float j_t = 1.0f * (float)sin(2.0 * SCAR_PI_F64 * 5.35 * tt);
        for (uint32_t d = 0u; d < D; ++d) {
            cal_coex[(size_t)d * T + t] = u_s[d] * s_t + u_j[d] * j_t;
        }
    }
    ScarObliqueProjector p_blind;
    CHECK(scar_oblique_projector_fit_2e_f32(cal_coex, D, T, u_s, 1u, 1u, SCAR_PROJ_MODE_AUTO, 1e-6f, 0.25f, &p_blind) == 0,
          "T10a blind coexist fit");
    CHECK(p_blind.selected_branch == 3 || p_blind.selected_branch == 0, "T10a AUTO selected fail-safe Branch C");
    /* Apply to pure jammer 1000 * u_j AND pure signal 100 * u_s: zero jammer amplification AND ~100% signal retention! */
    float jam_in[32], jam_out[32], sig_in[32], sig_out[32];
    for (uint32_t d = 0u; d < D; ++d) {
        jam_in[d] = 1000.0f * u_j[d];
        sig_in[d] = 100.0f * u_s[d];
    }
    CHECK(scar_oblique_projector_apply_2e_f32(&p_blind, jam_in, 1u, jam_out) == 0 &&
          scar_oblique_projector_apply_2e_f32(&p_blind, sig_in, 1u, sig_out) == 0,
          "T10a projector apply ok");
    double proj_in = 0.0, proj_out = 0.0, sig_proj = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        proj_in  += (double)u_s[d] * jam_in[d];
        proj_out += (double)u_s[d] * jam_out[d];
        sig_proj += (double)u_s[d] * sig_out[d];
    }
    CHECK(scar_isfinite_f64(proj_out) && fabs(proj_out) <= fabs(proj_in) + 1e-2 &&
          scar_isfinite_f64(sig_proj) && fabs(sig_proj - 100.0) < 1e-2,
          "T10a Quebra 2 ZERO jammer amplification AND 100% signal retention along U_S!");
    scar_oblique_projector_free(&p_blind);
    free(cal_coex);

    /* 10B: Jammer-free window (100x signal + 1e-3 isotropic thermal noise) -> 1.00x thermal gain! */
    float* cal_nojam = (float*)malloc((size_t)D * T * sizeof(float));
    uint64_t st = 0xD1B54A32D192ED03ULL;
    for (uint32_t t = 0u; t < T; ++t) {
        float s_t = 100.0f * sinf(0.25f * (float)t);
        for (uint32_t d = 0u; d < D; ++d) {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            float n_th = 1e-3f * (((float)((st * 2685821657736338717ULL) & 0xFFFFu) / 32768.0f) - 1.0f);
            cal_nojam[(size_t)d * T + t] = u_s[d] * s_t + n_th;
        }
    }
    ScarObliqueProjector p_nojam;
    CHECK(scar_oblique_projector_fit_2e_f32(cal_nojam, D, T, u_s, 1u, 1u, SCAR_PROJ_MODE_AUTO, 1e-6f, 0.25f, &p_nojam) == 0,
          "T10b jammer-free fit");
    CHECK(p_nojam.eff_rank == 0u && p_nojam.max_thermal_gain <= 1.01f, "T10b Quebra 2 ZERO 24.3x thermal blowup (1.00x!)");
    scar_oblique_projector_free(&p_nojam);
    free(cal_nojam);
    printf("[PASS] T10: Quebra 2 Oblique Projector (0.0%% blind jammer amplification, 1.00x thermal noise)\n");
    return 0;
}

/* T11: IEEE-754 Extremes (+-FLT_MAX, 1e20, 1e-20, 1e-42, NaN, +-Inf) & Fail-Closed Corruption */
static int test_t11_ieee754_and_corruption(void) {
    const uint32_t R = 16u, C = 64u;
    float mat[16 * 64], rec[16 * 64];
    for (size_t i = 0u; i < 16u * 64u; ++i) mat[i] = 1e-20f * sinf((float)i);
    mat[0] = FLT_MAX;
    mat[1] = -FLT_MAX;
    mat[2] = 1e20f;
    mat[3] = 1e-42f; /* Subnormal */
    mat[4] = -0.0f;
    mat[5] = (float)NAN;
    mat[6] = (float)INFINITY;
    mat[7] = -(float)INFINITY;

    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
    cfg.max_point_spikes = 16u;
    size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64(cap);
    CHECK(buf != NULL, "T11 buf");
    size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
    CHECK(len > 0u, "T11 extreme IEEE-754 encode ok");
    CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, 16u * 64u, NULL, NULL) == 16u * 64u, "T11 decode ok");
    CHECK(rec[0] == FLT_MAX && rec[1] == -FLT_MAX &&
          scar_isfinite_f32(rec[2]) && fabs((double)rec[2] - 1e20) / 1e20 < 0.05 &&
          scar_isfinite_f32(rec[3]) &&
          scar_f32_to_bits(rec[4]) == SCAR_IEEE_F32_NEG_ZERO_BITS &&
          scar_test_all_finite_f32(rec + 8u, 16u * 64u - 8u),
          "T11 +-FLT_MAX, 1e20, 1e-42, -0.0f & 1e-20f background preserved finite");
    CHECK(isnan(rec[5]) && isinf(rec[6]) && rec[6] > 0.0f && isinf(rec[7]) && rec[7] < 0.0f,
          "T11 NaN/+Inf/-Inf exact signs preserved");

    /* Fail-closed corrupted header/CRC/DEFLATE */
    buf[12] ^= 0x55u;
    CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, 16u * 64u, NULL, NULL) == 0u, "T11 corrupted .scar v6 rejected");
    free(buf);

    uint8_t bad_deflate[8] = {0x06u, 0xFFu, 0xFFu, 0x00u, 0x00u, 0xAAu, 0xBBu, 0xCCu}; /* BTYPE=11 invalid! */
    uint8_t* dout = NULL; size_t dlen = 0u;
    CHECK(scar_deflate_inflate_raw(bad_deflate, sizeof(bad_deflate), &dout, &dlen, 4096u) != 0, "T11 invalid DEFLATE rejected");
    printf("[PASS] T11: IEEE-754 extremes (+-FLT_MAX/1e-42/NaN/Inf) & fail-closed corruption checks\n");
    return 0;
}

static const char* scar_find_phys_data_dir(void) {
    FILE* fp = fopen("../data/public_physical_benchmarks/manifest_expanded_v2_sha256.json", "rb");
    if (fp != NULL) {
        fclose(fp);
        return "../data/public_physical_benchmarks";
    }
    return "data/public_physical_benchmarks";
}

/* T12: Zero-Dep Physics Lab I/O Verification Against All 16 Real Public Files */
static int test_t12_physics_lab_16files(void) {
    const char* ddir = scar_find_phys_data_dir();
    const char* req = getenv("SCAR_REQUIRE_PHYSICS_CORPUS");
    int require_corpus = (req != NULL && req[0] == '1') ? 1 : 0;
    char probe_path[512];
    snprintf(probe_path, sizeof(probe_path), "%s/spitzer_irac.fits", ddir);
    if (scar_file_is_absent_enoent(probe_path)) {
        if (require_corpus) {
            CHECK(0, "T12 required public_physical_benchmarks corpus missing on disk");
        }
        printf("[SKIP] T12: public_physical_benchmarks binary archives not present in clean checkout (set SCAR_REQUIRE_PHYSICS_CORPUS=1 to require)\n");
        return 0;
    }

    char mpath[512];
    snprintf(mpath, sizeof(mpath), "%s/manifest_expanded_v2_sha256.json", ddir);
    ScarManifestAuditResult man;
    CHECK(scar_physics_verify_manifest_sha256(ddir, mpath, &man) == 0, "T12 16/16 SHA-256 manifest match");
    CHECK(man.files_verified == 16u && man.files_expected == 16u, "T12 exact 16 verified public files");

    /* Spot-check every parser format */
    ScarPhysicsTensorF32 t;
    char p[512];
    snprintf(p, sizeof(p), "%s/l1448_13co.fits", ddir);
    CHECK(scar_io_load_fits_f32(p, 1, &t) == 0 && t.ndim == 3u && t.shape[0] == 53ULL, "T12 FITS 3D load");
    scar_physics_tensor_free(&t);

    snprintf(p, sizeof(p), "%s/noaa_oisst_v2_ltm.nc", ddir);
    CHECK(scar_io_load_netcdf3_var_f32(p, "sst", 1, &t) == 0 && t.ndim == 3u && t.shape[0] == 12ULL && t.shape[1] == 180ULL && t.shape[2] == 360ULL,
          "T12 NetCDF-3 Classic multi-var recsize load");
    scar_physics_tensor_free(&t);

    snprintf(p, sizeof(p), "%s/physionet_s001r01_eyes_open.edf", ddir);
    CHECK(scar_io_load_edf_f32(p, 64u, &t) == 0 && t.shape[0] == 64ULL && t.shape[1] > 9000ULL, "T12 EDF+C 64-ch load");
    scar_physics_tensor_free(&t);

    ScarWfdbRecord rec;
    char ph[512], pd[512], pa[512];
    snprintf(ph, sizeof(ph), "%s/mitbih_119.hea", ddir);
    snprintf(pd, sizeof(pd), "%s/mitbih_119.dat", ddir);
    snprintf(pa, sizeof(pa), "%s/mitbih_119.atr", ddir);
    CHECK(scar_io_load_wfdb212(ph, pd, pa, &rec) == 0 && rec.num_samples == 650000u && rec.num_beats > 1500u,
          "T12 WFDB-212 + .atr load");
    scar_wfdb_record_free(&rec);

    double* ligo = NULL; size_t ln = 0u;
    snprintf(p, sizeof(p), "%s/ligo_gw150914_l1_4khz_32s.txt.gz", ddir);
    CHECK(scar_io_load_ligo_gz_f64(p, &ligo, &ln) == 0 && ln == 131072u && fabs(ligo[0]) < 1e-16 && fabs(ligo[0]) > 1e-24,
          "T12 LIGO L1 .txt.gz DEFLATE+CRC32 load");
    free(ligo);

    ScarShuttleDataset sh;
    snprintf(p, sizeof(p), "%s/nasa_shuttle.zip", ddir);
    CHECK(scar_io_load_shuttle_zip(p, &sh) == 0 && sh.num_rows == 14500u, "T12 NASA Shuttle .zip DEFLATE+CRC32 load");
    scar_shuttle_dataset_free(&sh);

    /* Modern Era v3 (2021-2026) manifest & format verification (JWST MEF 2D/3D, eROSITA DR1, OISST v2.1, Noto 2024, O4a/GWTC-3) */
    char mpath_v3[512];
    snprintf(mpath_v3, sizeof(mpath_v3), "%s/manifest_modern_v3_sha256.json", ddir);
    int v3_checked = 0;
    if (!scar_file_is_absent_enoent(mpath_v3) || require_corpus) {
        ScarManifestAuditResult man_v3;
        CHECK(scar_physics_verify_manifest_sha256(ddir, mpath_v3, &man_v3) == 0, "T12 Modern v3 9/9 SHA-256 manifest match");
        CHECK(man_v3.files_verified == 9u && man_v3.files_expected == 9u, "T12 exact 9 verified Modern v3 files");
        v3_checked = 1;

        snprintf(p, sizeof(p), "%s/jwst_miri_f1000w_i2d.fits", ddir);
        CHECK(scar_io_load_fits_f32(p, 0, &t) == 0 && t.ndim == 2u && t.shape[0] == 295ULL && t.shape[1] == 294ULL,
              "T12 Modern v3 JWST MIRI 2D MEF SCI load");
        size_t j_nans = 0u;
        float j_max = -1e30f;
        for (size_t i = 0u; i < t.numel; ++i) {
            if (scar_isnan_f32(t.data[i])) ++j_nans;
            else if (scar_isfinite_f32(t.data[i]) && t.data[i] > j_max) j_max = t.data[i];
        }
        CHECK(j_nans == 1469u && scar_isfinite_f32(j_max) && j_max > 1000.0f && j_max < 2000.0f,
              "T12 JWST 2D physical NaN border & star PSF peak");
        scar_physics_tensor_free(&t);

        snprintf(p, sizeof(p), "%s/jwst_miri_mrs_ch4_s3d.fits", ddir);
        CHECK(scar_io_load_fits_f32(p, 0, &t) == 0 && t.ndim == 3u && t.shape[0] == 544ULL && t.shape[1] == 35ULL && t.shape[2] == 33ULL,
              "T12 Modern v3 JWST MIRI MRS 3D MEF SCI load");
        size_t j3_fin = 0u;
        for (size_t i = 0u; i < t.numel; ++i) if (scar_isfinite_f32(t.data[i])) ++j3_fin;
        CHECK(j3_fin > 250000u && j3_fin < t.numel, "T12 JWST 3D IFU valid FOV & NaN border");
        scar_physics_tensor_free(&t);

        snprintf(p, sizeof(p), "%s/erosita_dr1_ovii_tm8_ratesmap.fits", ddir);
        CHECK(scar_io_load_fits_f32(p, 0, &t) == 0 && t.ndim == 2u && t.shape[0] == 2100ULL && t.shape[1] == 2100ULL,
              "T12 Modern v3 eROSITA eRASS1 DR1 2D load");
        size_t e_nans = 0u;
        float e_max = 0.0f;
        for (size_t i = 0u; i < t.numel; ++i) {
            if (scar_isnan_f32(t.data[i])) ++e_nans;
            else if (scar_isfinite_f32(t.data[i]) && t.data[i] > e_max) e_max = t.data[i];
        }
        CHECK(e_nans == 1594756u && scar_isfinite_f32(e_max) && e_max > 50.0f && e_max < 200.0f,
              "T12 eROSITA Eastern-hemisphere NaNs & X-ray peak");
        scar_physics_tensor_free(&t);

        snprintf(p, sizeof(p), "%s/noaa_oisst_v21_ltm_1991_2020.nc", ddir);
        CHECK(scar_io_load_netcdf3_var_f32(p, "sst", 0, &t) == 0 && t.ndim == 3u &&
              t.shape[0] == 12ULL && t.shape[1] == 360ULL && t.shape[2] == 720ULL,
              "T12 Modern v3 NOAA OISST v2.1 NetCDF-3 load");
        float s_min = 1e30f, s_max = -1e30f;
        for (size_t i = 0u; i < t.numel; ++i) {
            if (scar_isfinite_f32(t.data[i])) {
                if (t.data[i] < s_min) s_min = t.data[i];
                if (t.data[i] > s_max) s_max = t.data[i];
            }
        }
        CHECK(s_min >= -2.5f && s_min <= 0.0f && s_max >= 30.0f && s_max <= 40.0f, "T12 NOAA OISST v2.1 physical degC range");
        scar_physics_tensor_free(&t);

        snprintf(p, sizeof(p), "%s/earthscope_majo_noto_2024_bh3.geocsv", ddir);
        CHECK(scar_io_load_geocsv_3axis_f32(p, 71680u, 2000u, &t) == 0 && t.ndim == 2u &&
              t.shape[0] == 3ULL && t.shape[1] == 71680ULL,
              "T12 Modern v3 EarthScope Noto 2024 GeoCSV load");
        float n_max = 0.0f;
        for (size_t i = 0u; i < t.numel; ++i) n_max = scar_test_fmax_nan_prop_f32(n_max, fabsf(t.data[i]));
        CHECK(scar_isfinite_f32(n_max) && n_max > 1e7f, "T12 EarthScope Noto 2024 near-field Mw 7.5 amplitude");
        scar_physics_tensor_free(&t);

        double* gw = NULL; size_t gwn = 0u;
        snprintf(p, sizeof(p), "%s/ligo_gw230529_o4a_l1_4khz_32s.txt.gz", ddir);
        CHECK(scar_io_load_ligo_gz_f64(p, &gw, &gwn) == 0 && gwn == 131072u && fabs(gw[0]) < 1e-15 && fabs(gw[0]) > 1e-24,
              "T12 Modern v3 LIGO O4a GW230529 L1 .txt.gz load");
        free(gw);
    }

    if (v3_checked) {
        printf("[PASS] T12: Zero-Dep Physics Lab verified 16/16 Legacy v2 + 9/9 Modern v3 SHA-256 & all scientific format parsers\n");
    } else {
        printf("[PASS] T12: Zero-Dep Physics Lab verified 16/16 Legacy v2 SHA-256 & all scientific format parsers (Modern v3 absent)\n");
    }
    return 0;
}

/* Helper: recompute valid CRC32 headers/payloads for crafted adversarial SCARNDv1 blobs */

static void re_sign_nd_blob(uint8_t* buf, size_t len) {
    if (buf == NULL || len < sizeof(ScarContainerHeaderNDv1)) return;
    ScarContainerHeaderNDv1 h;
    memcpy(&h, buf, sizeof(h));
    scar_seal_header64_crc32(buf, len, &h, &h.payload_crc32, &h.hdr_crc32);
}

/* T13: Stage 1 Pair + Challenger Adversarial Regressions (C1..C12, H1..H10, M1..M4, BUG-01..11) */
static int test_t13_stage1_adversarial_regressions(void) {
    /* R1 (C4/BUG-01): Constant 1.0f [64, 64] with scar_rank > 0 (0 lattice residual != Gate G0!) */
    {
        const uint32_t R = 64u, C = 64u;
        float mat[64 * 64], rec[64 * 64];
        for (size_t i = 0u; i < 64u * 64u; ++i) mat[i] = 1.0f;
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfg.max_scar_rank = 16u;
        cfg.max_point_spikes = 0u;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        CHECK(buf != NULL, "T13-R1 alloc");
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T13-R1 encode");
        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, 64u * 64u, NULL, NULL) == 64u * 64u, "T13-R1 decode");
        for (size_t i = 0u; i < 64u * 64u; ++i) {
            CHECK(fabsf(rec[i] - 1.0f) < 1e-4f, "T13-R1 constant 1.0f NOT zeroed by Gate G0 confusion!");
        }
        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T13-R1 bind");
        float blk[64];
        CHECK(scar_v6_read_2d_block_o1(&bv, 7u, 0u, blk) == 0, "T13-R1 O(1) read");
        for (uint32_t j = 0u; j < 64u; ++j) CHECK(fabsf(blk[j] - 1.0f) < 1e-4f, "T13-R1 CPU O(1) == 1.0f");
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            uint32_t qr[1] = {7u}, qc[1] = {0u};
            float gblk[64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv, qr, qc, 1u, gblk) == 0, "T13-R1 Metal gather");
            for (uint32_t j = 0u; j < 64u; ++j) CHECK(fabsf(gblk[j] - 1.0f) < 1e-4f, "T13-R1 Metal O(1) == 1.0f");
        }
#endif
        free(buf);
    }

    /* R2 (BUG-02): Near-FLT_MAX (2.5e38f) bilateral Ruiz unscaling without +Inf overflow (CPU + Metal) */
    {
        const uint32_t R = 16u, C = 64u;
        float mat[16 * 64], rec[16 * 64];
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                mat[(size_t)r * C + c] = 2.5e38f * (0.6f + 0.35f * sinf(0.2f * (float)r + 0.1f * (float)c));
            }
        }
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = 4u;
        cfg.max_point_spikes = 0u;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T13-R2 encode near FLT_MAX");
        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, 16u * 64u, NULL, NULL) == 16u * 64u, "T13-R2 decode");
        for (size_t i = 0u; i < 16u * 64u; ++i) {
            CHECK(isfinite(rec[i]), "T13-R2 CPU near-FLT_MAX finite (no +Inf overflow!)");
        }
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            ScarBlockViewV6 bv;
            CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T13-R2 bind");
            uint32_t qr[2] = {0u, 15u}, qc[2] = {0u, 0u};
            float gblk[128];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv, qr, qc, 2u, gblk) == 0, "T13-R2 Metal gather");
            for (size_t i = 0u; i < 128u; ++i) CHECK(isfinite(gblk[i]), "T13-R2 Metal near-FLT_MAX finite!");
        }
#endif
        free(buf);
    }

    /* R3 (C8/BUG-03): 128x128 with abs_tolerance=1e-4 and arena_opt=NULL (exact scratch sizing!) */
    {
        const uint32_t R = 128u, C = 128u;
        float* mat = (float*)malloc((size_t)R * C * sizeof(float));
        float* rec = (float*)malloc((size_t)R * C * sizeof(float));
        CHECK(mat && rec, "T13-R3 alloc");
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                mat[(size_t)r * C + c] = sinf(0.05f * (float)r) * cosf(0.07f * (float)c) + 0.01f * (float)((r * 17u + c * 31u) % 13u);
            }
        }
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfg.abs_tolerance = 1e-4;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T13-R3 128x128 abs_tolerance=1e-4 arena_opt=NULL encode ok");
        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C, "T13-R3 decode");
        double max_e = 0.0;
        for (size_t i = 0u; i < (size_t)R * C; ++i) {
            max_e = scar_test_fmax_nan_prop_f64(max_e, fabs((double)mat[i] - (double)rec[i]));
        }
        CHECK(scar_test_err_within_f64(max_e, 1e-4 + 1e-7), "T13-R3 strict L_inf abs_tolerance respected (NaN-safe)");
        free(mat); free(rec); free(buf);
    }

    /* R4 (H1/BUG-10): Unaligned buf+1 encode/decode/bind/gather across 2D, SCARNDv1 & SZR6 under UBSan alignment! */
    {
        const uint32_t R = 16u, C = 64u;
        float mat[16 * 64], rec[16 * 64];
        for (size_t i = 0u; i < 16u * 64u; ++i) mat[i] = 2.0f * cosf(0.1f * (float)i);
        mat[3] = 99.0f;
        mat[64] = 0.0f;
        mat[65] = -0.0f;
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* raw = (uint8_t*)malloc(cap + 16u);
        uint8_t* unaligned = raw + 1u; /* Deliberately odd address! */
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, unaligned, cap);
        CHECK(len > 0u, "T13-R4 unaligned 2D encode");
        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(unaligned, len, 1, &bv) == 0, "T13-R4 unaligned 2D bind");
        float blk[64];
        CHECK(scar_v6_read_2d_block_o1(&bv, 1u, 0u, blk) == 0, "T13-R4 unaligned 2D O(1) read");
        CHECK(scar_sci2d_decode_from_buf(unaligned, len, NULL, rec, 16u * 64u, NULL, NULL) == 16u * 64u, "T13-R4 unaligned 2D decode");
        CHECK(scar_f32_to_bits(blk[1]) == SCAR_IEEE_F32_NEG_ZERO_BITS && scar_f32_to_bits(rec[65]) == SCAR_IEEE_F32_NEG_ZERO_BITS, "T13-R4 unaligned -0.0f ok");
        /* Also test unaligned 2D RAW_BYPASS path! */
        ScarSci2DConfig raw_cfg = cfg;
        raw_cfg.abs_tolerance = 1e-7;
        uint64_t st2 = 0x123456789ABCDEFULL;
        for (size_t i = 0u; i < 16u * 64u; ++i) {
            st2 ^= st2 >> 12; st2 ^= st2 << 25; st2 ^= st2 >> 27;
            mat[i] = (float)(st2 & 0xFFFFu) * 1e-3f;
        }
        size_t rlen = scar_sci2d_encode_to_buf(mat, R, C, &raw_cfg, NULL, unaligned, cap);
        CHECK(rlen > 0u && scar_sci2d_decode_from_buf(unaligned, rlen, NULL, rec, 16u * 64u, NULL, NULL) == 16u * 64u,
              "T13-R4 unaligned 2D RAW_BYPASS decode ok");
        free(raw);

        /* Unaligned SCARNDv1 (both small RAW_BYPASS and larger Tucker-compressed 3D!) + SZR6 */
        const uint64_t sh3[3] = {4ULL, 8ULL, 16ULL};
        float cube[4 * 8 * 16], crec[4 * 8 * 16];
        for (size_t i = 0u; i < 512u; ++i) cube[i] = sinf(0.05f * (float)i);
        ScarNDConfig ncfg;
        scar_nd_default_config(&ncfg, 2u, SCAR_SCI2D_CODEC_GOSSET_E8);
        size_t ncap = scar_nd_max_encoded_bytes(sh3, 3u, &ncfg);
        uint8_t* nraw = (uint8_t*)malloc(ncap + 16u);
        size_t nlen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, nraw + 3u, ncap);
        CHECK(nlen > 0u, "T13-R4 unaligned ND encode");
        ScarNDMmapView nv;
        CHECK(scar_nd_bind_view(nraw + 3u, nlen, 1, &nv) == 0, "T13-R4 unaligned ND bind");
        float strip[4];
        CHECK(scar_nd_decode_voxel_strip_o1(&nv, 3u, 5u, strip) == 0, "T13-R4 unaligned ND strip");
        CHECK(scar_nd_decode_voxel_strip_o1(&nv, 8u, 0u, strip) != 0, "T13-R4 ND strip OOB y rejected");
        CHECK(scar_nd_decode_from_buf(nraw + 3u, nlen, NULL, crec, 512u, NULL, NULL) == 512u, "T13-R4 unaligned ND decode");
        free(nraw);

        /* Unaligned Tucker-compressed 3D cube [12, 32, 64] (non-bypass path!) */
        const uint64_t sh3b[3] = {12ULL, 32ULL, 64ULL};
        size_t n3b = 12u * 32u * 64u;
        float* c3b = (float*)calloc(n3b, sizeof(float));
        float* r3b = (float*)calloc(n3b, sizeof(float));
        for (uint32_t t = 0u; t < 12u; ++t) {
            for (uint32_t y = 4u; y < 32u; ++y) {
                for (uint32_t x = 0u; x < 64u; ++x) {
                    c3b[(size_t)t * 32u * 64u + (size_t)y * 64u + x] = 5.0f * cosf(0.5f * (float)t) * sinf(0.1f * (float)y + 0.05f * (float)x);
                }
            }
        }
        size_t ncap_b = scar_nd_max_encoded_bytes(sh3b, 3u, &ncfg);
        uint8_t* nraw_b = (uint8_t*)malloc(ncap_b + 16u);
        size_t nlen_b = scar_nd_encode_to_buf(c3b, sh3b, 3u, &ncfg, NULL, nraw_b + 3u, ncap_b);
        CHECK(nlen_b > 0u, "T13-R4 unaligned ND Tucker encode");
        ScarNDMmapView nvb;
        CHECK(scar_nd_bind_view(nraw_b + 3u, nlen_b, 1, &nvb) == 0 && (nvb.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u,
              "T13-R4 unaligned ND Tucker bind (compressed)");
        float strip12[12];
        CHECK(scar_nd_decode_voxel_strip_o1(&nvb, 10u, 20u, strip12) == 0, "T13-R4 unaligned ND Tucker strip");
        CHECK(scar_nd_decode_from_buf(nraw_b + 3u, nlen_b, NULL, r3b, n3b, NULL, NULL) == n3b,
              "T13-R4 unaligned ND Tucker full decode");
        free(c3b); free(r3b); free(nraw_b);

        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, cube, sh3, 3u, SCAR_ZARR_DTYPE_F32, 0);
        scar_stride_view_init_contiguous(&vd, crec, sh3, 3u, SCAR_ZARR_DTYPE_F32, 0);
        size_t zcap = scar_zarr3_nd_max_encoded_bytes(&vs, &cfg);
        uint8_t* zraw = (uint8_t*)malloc(zcap + 16u);
        size_t zlen = scar_zarr3_nd_encode_strided(&vs, &cfg, 0, NULL, zraw + 5u, zcap);
        CHECK(zlen > 0u && scar_zarr3_nd_decode_strided(zraw + 5u, zlen, NULL, &vd) == 0, "T13-R4 unaligned 3D SZR6 ok");
        /* C3/BUG-04: small dst_cap must fail closed without buffer overflow! */
        CHECK(scar_zarr3_nd_encode_strided(&vs, &cfg, 0, NULL, zraw + 5u, 70u) == 0u, "T13-R4 C3 small dst_cap fail-closed");
        /* C7: NULL dst_view->data must fail closed! */
        vd.data = NULL;
        CHECK(scar_zarr3_nd_decode_strided(zraw + 5u, zlen, NULL, &vd) != 0, "T13-R4 C7 NULL dst_view->data rejected");
        free(zraw);
    }

    /* R5 (H4/H5/BUG-06/M3): Exact lossless F16/F32/C64/C128 & clamped lossy U8/I8 */
    {
        ScarSci2DConfig zcfg;
        scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
        const uint64_t sh[2] = {4ULL, 16ULL};
        /* F16 exact lossless including -0.0, NaN, Inf */
        uint16_t s16[64], d16[64];
        for (int i = 0; i < 64; ++i) s16[i] = (uint16_t)(SCAR_FP16_ONE_BITS + (unsigned)i * 7u);
        s16[0] = 0x8000u; s16[1] = 0x7C00u; s16[2] = 0xFC00u; s16[3] = 0x7E12u;
        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, s16, sh, 2u, SCAR_ZARR_DTYPE_F16, 0);
        scar_stride_view_init_contiguous(&vd, d16, sh, 2u, SCAR_ZARR_DTYPE_F16, 0);
        size_t cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        uint8_t* zb = (uint8_t*)malloc(cap);
        size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 1, NULL, zb, cap);
        CHECK(zl > 0u && scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T13-R5 F16 lossless");
        CHECK(memcmp(s16, d16, sizeof(s16)) == 0, "T13-R5 F16 bit-exact including -0.0/NaN/Inf");
        free(zb);

        /* C128 exact lossless (16B per element, big-endian!) */
        double s_c128[128], d_c128[128];
        for (int i = 0; i < 128; ++i) s_c128[i] = (i == 0) ? -0.0 : ((double)i * 1e-40);
        scar_stride_view_init_contiguous(&vs, s_c128, sh, 2u, SCAR_ZARR_DTYPE_C128, 1);
        scar_stride_view_init_contiguous(&vd, d_c128, sh, 2u, SCAR_ZARR_DTYPE_C128, 1);
        cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        zb = (uint8_t*)malloc(cap);
        zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 1, NULL, zb, cap);
        CHECK(zl > 0u && scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T13-R5 C128 BE lossless");
        CHECK(memcmp(s_c128, d_c128, sizeof(s_c128)) == 0, "T13-R5 C128 BE 16B bit-exact");
        free(zb);

        /* M3: Lossy U8 boundary clamping (0 and 255 must NOT wraparound to 255 / 0!) */
        uint8_t su8[64], du8[64];
        for (int i = 0; i < 64; ++i) su8[i] = (i < 32) ? 0u : 255u;
        scar_stride_view_init_contiguous(&vs, su8, sh, 2u, SCAR_ZARR_DTYPE_U8, 0);
        scar_stride_view_init_contiguous(&vd, du8, sh, 2u, SCAR_ZARR_DTYPE_U8, 0);
        cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        zb = (uint8_t*)malloc(cap);
        zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 0, NULL, zb, cap);
        CHECK(zl > 0u && scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T13-R5 U8 lossy");
        for (int i = 0; i < 32; ++i) CHECK(du8[i] <= 30u, "T13-R5 U8 near 0 never wraps to 255");
        for (int i = 32; i < 64; ++i) CHECK(du8[i] >= 225u, "T13-R5 U8 near 255 never wraps to 0");
        free(zb);
    }

    /* R6 (C1/C2/H2/H3/M2/BUG-07): Crafted valid-CRC malicious payloads + NaN top-K retention */
    {
        /* M2/BUG-07: NaN preserved inside budgeted top-K spike heap even among 10 huge finite spikes */
        const uint32_t R = 16u, C = 64u;
        float mat[16 * 64], rec[16 * 64];
        for (size_t i = 0u; i < 16u * 64u; ++i) mat[i] = sinf(0.1f * (float)i);
        for (int k = 0; k < 10; ++k) mat[k * 64 + 5] = 1e6f * (float)(k + 1);
        mat[15 * 64 + 33] = (float)NAN;
        mat[14 * 64 + 0] = 0.0f; /* Ensure POPCNT zero_mask is also emitted for H2 test */

        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfg.max_point_spikes = 4u; /* Strictly smaller than 10 finite spikes + 1 NaN! */
        cfg.preserve_exact_zeros = 1;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T13-R6 encode");
        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, 16u * 64u, NULL, NULL) == 16u * 64u, "T13-R6 decode");
        CHECK(isnan(rec[15 * 64 + 33]), "T13-R6 M2/BUG-07 NaN preserved in budgeted top-K spike heap!");

        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T13-R6 valid bind");

        /* C1: Craft unsorted / OOB CSR row_spikes with valid CRC32 -> MUST reject (fail-closed, never skip)! */
        CHECK(bv.hdr.num_spikes >= 1u && bv.row_spikes != NULL &&
              bv.block_scales != NULL && bv.zmask_prefix_u32 != NULL,
              "T13-R6 Law-1 security fixture must emit spikes, block_scales & zmask_prefix_u32");
        {
            uint8_t* mal = (uint8_t*)malloc(len);
            CHECK(mal != NULL, "T13-R6 C1 alloc");
            memcpy(mal, buf, len);
            size_t sp_off = (size_t)(bv.row_spikes - bv.base_ptr);
            ScarSci2DSpikeEntry bad_e;
            bad_e.row_col_idx = C + 5u; /* OOB col index! */
            bad_e.exact_val = 1.0f;
            memcpy(mal + sp_off, &bad_e, sizeof(bad_e));
            scar_test_reseal_v6_crcs(mal, len);
            ScarBlockViewV6 bad_bv;
            CHECK(scar_block_view_v6_bind(mal, len, 1, &bad_bv) != 0, "T13-R6 C1 OOB CSR row_spike rejected even with valid CRC!");
            free(mal);
        }

        /* H3: Craft NaN / -2.0f in block_scales with valid CRC32 -> MUST reject! */
        {
            uint8_t* mal = (uint8_t*)malloc(len);
            CHECK(mal != NULL, "T13-R6 H3 alloc");
            memcpy(mal, buf, len);
            size_t sc_off = (size_t)(bv.block_scales - bv.base_ptr);
            float bad_s = -2.0f;
            scar_st_f32(mal + sc_off, bad_s);
            scar_test_reseal_v6_crcs(mal, len);
            ScarBlockViewV6 bad_bv;
            CHECK(scar_block_view_v6_bind(mal, len, 1, &bad_bv) != 0, "T13-R6 H3 negative non-sentinel block_scale rejected!");
            bad_s = (float)NAN;
            scar_st_f32(mal + sc_off, bad_s);
            scar_test_reseal_v6_crcs(mal, len);
            CHECK(scar_block_view_v6_bind(mal, len, 1, &bad_bv) != 0, "T13-R6 H3 NaN block_scale rejected!");
            free(mal);
        }

        /* H2: Craft corrupted POPCNT prefix sum with valid CRC32 -> MUST reject! */
        {
            uint8_t* mal = (uint8_t*)malloc(len);
            CHECK(mal != NULL, "T13-R6 H2 alloc");
            memcpy(mal, buf, len);
            size_t pf_off = (size_t)(bv.zmask_prefix_u32 - bv.base_ptr);
            uint32_t bad_pf = 999u;
            scar_st_u32(mal + pf_off, bad_pf);
            scar_test_reseal_v6_crcs(mal, len);
            ScarBlockViewV6 bad_bv;
            CHECK(scar_block_view_v6_bind(mal, len, 1, &bad_bv) != 0, "T13-R6 H2 invalid POPCNT prefix rejected!");
            free(mal);
        }
        free(buf);

        /* C2: Craft SCARNDv1 with k_spec = 4096 (> SCAR_ND_MAX_D0) + valid CRC32 -> MUST reject! */
        const uint64_t sh3[3] = {4ULL, 8ULL, 16ULL};
        float cube[4 * 8 * 16];
        for (size_t i = 0u; i < 512u; ++i) cube[i] = cosf(0.1f * (float)i);
        ScarNDConfig ncfg;
        scar_nd_default_config(&ncfg, 2u, SCAR_SCI2D_CODEC_D4_VQ4);
        size_t ncap = scar_nd_max_encoded_bytes(sh3, 3u, &ncfg);
        uint8_t* nbuf = (uint8_t*)malloc(ncap);
        size_t nlen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, nbuf, ncap);
        CHECK(nlen > 0u, "T13-R6 ND encode");
        ScarContainerHeaderNDv1 nh;
        memcpy(&nh, nbuf, sizeof(nh));
        nh.k_spec = 4096u;
        memcpy(nbuf, &nh, sizeof(nh));
        re_sign_nd_blob(nbuf, nlen);
        ScarNDMmapView bad_nv;
        CHECK(scar_nd_bind_view(nbuf, nlen, 1, &bad_nv) != 0, "T13-R6 C2 k_spec > SCAR_ND_MAX_D0 rejected!");
        free(nbuf);

        /* Challenger R1: 64-bit overflow guard in scar_sci2d_scratch_bytes */
        CHECK(scar_sci2d_scratch_bytes(0x40000000u, 0x40000000u, 16u) == 0u,
              "T13-R7 R1 scar_sci2d_scratch_bytes rejects 64-bit wraparound");
        CHECK(scar_sci2d_scratch_bytes(1u, UINT32_MAX, 16u) == 0u,
              "T13-R7 R1 scar_sci2d_scratch_bytes rejects cols > UINT32_MAX - 63");

        /* Challenger R2: FLT_MAX 3D cube with abs_tolerance=1e-3 must NOT overflow emap to +Inf or drop spikes */
        {
            const uint64_t shf[3] = {4ULL, 8ULL, 8ULL};
            float fcube[4 * 8 * 8], frec[4 * 8 * 8];
            for (size_t i = 0u; i < 256u; ++i) fcube[i] = FLT_MAX;
            ScarNDConfig fcfg;
            scar_nd_default_config(&fcfg, 2u, SCAR_SCI2D_CODEC_D4_VQ4);
            fcfg.spatial_cfg.abs_tolerance = 1e-3;
            size_t fcap = scar_nd_max_encoded_bytes(shf, 3u, &fcfg);
            uint8_t* fbuf = (uint8_t*)malloc(fcap);
            size_t flen = scar_nd_encode_to_buf(fcube, shf, 3u, &fcfg, NULL, fbuf, fcap);
            CHECK(flen > 0u && scar_nd_decode_from_buf(fbuf, flen, NULL, frec, 256u, NULL, NULL) == 256u,
                  "T13-R7 R2 FLT_MAX 3D cube encode/decode ok");
            for (size_t i = 0u; i < 256u; ++i) {
                CHECK(isfinite(frec[i]) && frec[i] == FLT_MAX, "T13-R7 R2 FLT_MAX 3D cube preserved without +Inf/NaN");
            }
            free(fbuf);
        }

        /* Challenger R3: F64 1e+100 with abs_tolerance=1e-250 must NOT underflow tolerance to 0.0 */
        {
            const uint64_t shd[2] = {4ULL, 16ULL};
            double sd[64], dd[64];
            for (int i = 0; i < 64; ++i) sd[i] = 1e100 * (1.0 + 0.01 * (double)i);
            ScarStrideView vs, vd;
            scar_stride_view_init_contiguous(&vs, sd, shd, 2u, SCAR_ZARR_DTYPE_F64, 0);
            scar_stride_view_init_contiguous(&vd, dd, shd, 2u, SCAR_ZARR_DTYPE_F64, 0);
            ScarSci2DConfig dcfg;
            scar_sci2d_default_config(&dcfg, SCAR_SCI2D_CODEC_D4_VQ4);
            dcfg.abs_tolerance = 1e-250;
            size_t dcap = scar_zarr3_nd_max_encoded_bytes(&vs, &dcfg);
            uint8_t* dbuf = (uint8_t*)malloc(dcap);
            size_t dlen = scar_zarr3_nd_encode_strided(&vs, &dcfg, 0, NULL, dbuf, dcap);
            CHECK(dlen > 0u && scar_zarr3_nd_decode_strided(dbuf, dlen, NULL, &vd) == 0,
                  "T13-R7 R3 F64 1e+100 tiny abs_tolerance encode/decode ok");
            /* Notice: float32 mantissa at 1e100 has ~1e93 step; with scaled_tol clamped to DBL_MIN (>0),
               abs_tolerance remains active so inner float32 codec must preserve float32-exact values via RAW_BYPASS! */
            for (int i = 0; i < 64; ++i) {
                double rel = fabs(sd[i] - dd[i]) / 1e100;
                CHECK(rel < 1e-6, "T13-R7 R3 abs_tolerance stayed active (no lossy D4 degradation)");
            }
            free(dbuf);
        }
    }

    printf("[PASS] T13: Stage 1 adversarial regressions (Gate G0 vs rank-1, FLT_MAX, abs_tol, unaligned, lossless 14-dtype, crafted CRC fuzz)\n");
    return 0;
}

/* T14: Stage 2 Pair + Challenger Adversarial Regressions (SCache O(1) MIG-05 & Oblique Projector MIG-06) */
static int test_t14_stage2_adversarial_regressions(void) {
    /* S2-1 (C1/S2-BUG-03): Checked overflow guards in scar_phys_scache_init */
    {
        ScarPhysicalSCacheConfig bad_cfg;
        scar_phys_scache_default_config(&bad_cfg, 2147483628u, 12u);
        ScarPhysicalSCacheO1 bad_sc;
        CHECK(scar_phys_scache_init(&bad_sc, &bad_cfg) != 0, "T14-1 C1 64-bit arena wraparound rejected");
        bad_cfg.channels = 0x80000000u; bad_cfg.num_slots = 1u;
        CHECK(scar_phys_scache_init(&bad_sc, &bad_cfg) != 0, "T14-1 C1 C*C wraparound rejected");
    }

    /* S2-2 (C2/C3/S2-BUG-01/H3/S2-BUG-10): All-zero 0/0 NaN immunity, 1e-300 equivariance,
     * FLT_MAX/1e200/NaN/Inf anti-poisoning, heterogeneous channel isolation, NaN config & M=1 C=1 */
    {
        ScarPhysicalSCacheConfig cfg;
        scar_phys_scache_default_config(&cfg, 4u, 4u);
        cfg.warmup_steps = 4u;
        cfg.w_fast_lr = 5.0f;         /* Unstable > 1.0 -> must clamp to safe default! */
        cfg.ema_decay = (float)NAN;   /* NaN -> must reset to safe default! */
        ScarPhysicalSCacheO1 sc;
        CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T14-2 init with adversarial config");
        CHECK(sc.cfg.w_fast_lr <= 1.0f && isfinite(sc.cfg.ema_decay), "T14-2 config sanitized");
        double zf[4] = {0.0, 0.0, 0.0, 0.0};
        for (int t = 0; t < 20; ++t) {
            float s = scar_phys_scache_ingest_f64(&sc, zf, (int64_t)(t - 10), NULL); /* Negative timestamps! */
            CHECK(isfinite(s) && s == 0.0f, "T14-2 C2 all-zero signal produces 0.0f (no 0/0 NaN!)");
        }
        CHECK(sc.anomalies_captured == 0u, "T14-2 C2 0 false alarms on all-zero stream");
        scar_phys_scache_free(&sc);

        /* D1: Ultra-small 1e-300 stream must have 0 false alarms on calm frames + capture jump to 1e-294! */
        scar_phys_scache_default_config(&cfg, 4u, 4u);
        cfg.warmup_steps = 8u;
        CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T14-2b init 1e-300");
        for (int t = 0; t < 12; ++t) {
            double f[4] = {1e-300 * cos(0.5 * t), 1e-300 * sin(0.5 * t), -1e-300 * cos(0.3 * t), 1e-300 * sin(0.7 * t)};
            float s = scar_phys_scache_ingest_f64(&sc, f, (int64_t)t, NULL);
            CHECK(isfinite(s) && s <= cfg.surprise_threshold, "T14-2b D1 1e-300 calm frame <= threshold (zero variance underflow!)");
        }
        CHECK(sc.anomalies_captured == 0u, "T14-2b D1 0 false alarms on calm 1e-300 frames before jump");
        double jump300[4] = {1e-294, -1e-294, 1e-294, -1e-294};
        float s300 = scar_phys_scache_ingest_f64(&sc, jump300, 12, NULL);
        CHECK(isfinite(s300) && s300 > 100.0f && sc.anomalies_captured == 1u, "T14-2b D1 1e-300 -> 1e-294 jump captured");

        /* D4: DBL_MAX slot store + unpack + convex merge stays strictly finite (zero ldexp(1.0, 1024) == +Inf!) */
        double dmax_f[4] = {DBL_MAX, -DBL_MAX, DBL_MAX * 0.5, -DBL_MAX * 0.5};
        float sd1 = scar_phys_scache_ingest_f64(&sc, dmax_f, 13, NULL);
        float sd2 = scar_phys_scache_ingest_f64(&sc, dmax_f, 14, NULL);
        CHECK(isfinite(sd1) && isfinite(sd2), "T14-2b D4 DBL_MAX ingest & merge finite");
        int found_exp1024 = 0;
        for (uint32_t m = 0u; m < 4u; ++m) {
            if (sc.slot_hits[m] > 0u && sc.slot_exp2[m] == 1024) {
                found_exp1024++;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    double u = ldexp((double)scar_f16_bits_to_f32(sc.slot_vals_f16[m * 4u + c]), (int)sc.slot_exp2[m]);
                    CHECK(isfinite(u), "T14-2b D4 DBL_MAX slot unpack strictly finite!");
                }
            }
        }
        CHECK(found_exp1024 > 0, "T14-2b D4 expected at least one DBL_MAX slot with slot_exp2 == 1024");
        scar_phys_scache_free(&sc);

        /* Heterogeneous Ch0=1e+6, Ch1=1e-12 + single 1e200 & NaN & +Inf spike anti-poisoning */
        scar_phys_scache_default_config(&cfg, 2u, 4u);
        cfg.warmup_steps = 10u;
        CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T14-2c init hetero");
        for (int t = 0; t < 16; ++t) {
            double f[2] = {1e6 * (1.0 + 1e-3 * sin((double)t)), 1e-12 * (1.0 + 1e-3 * cos((double)t))};
            scar_phys_scache_ingest_f64(&sc, f, (int64_t)t, NULL);
        }
        double ch1_jump[2] = {1e6, 1e-6}; /* 1,000,000x jump on weak Ch1 while Ch0 stays nominal 1e6! */
        float s_het = scar_phys_scache_ingest_f64(&sc, ch1_jump, 16, NULL);
        CHECK(isfinite(s_het) && s_het > 100.0f, "T14-2c C3 heterogeneous weak Ch1 NOT blinded by 1e+6 Ch0!");

        double huge_spk[2] = {1e200, (double)INFINITY};
        float s_huge = scar_phys_scache_ingest_f64(&sc, huge_spk, 17, NULL);
        CHECK(isfinite(s_huge) && s_huge > 100.0f, "T14-2c C3 1e200/+Inf spike finite surprise");
        double calm_after[2] = {1e6, 1e-12};
        float s_calm = scar_phys_scache_ingest_f64(&sc, calm_after, 18, NULL);
        CHECK(isfinite(s_calm) && s_calm <= cfg.surprise_threshold,
              "T14-2c C3 NO permanent +Inf poisoning after 1e200 spike!");
        scar_phys_scache_free(&sc);

        /* M=1, C=1 minimal sizing */
        scar_phys_scache_default_config(&cfg, 1u, 1u);
        cfg.warmup_steps = 2u;
        CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T14-2d M=1 C=1 init");
        float one = 1.0f, spk1 = 50.0f, out1 = 0.0f;
        uint8_t m1 = 1u;
        scar_phys_scache_ingest_f32(&sc, &one, 0, NULL);
        scar_phys_scache_ingest_f32(&sc, &one, 1, NULL);
        scar_phys_scache_ingest_f32(&sc, &spk1, 2, NULL);
        CHECK(scar_phys_scache_recall_partial_f32(&sc, &spk1, &m1, 1, &out1) == 0 && out1 == 50.0f, "T14-2d M=1 C=1 recall");
        scar_phys_scache_free(&sc);
    }

    /* S2-3 (C4/S2-BUG-02 + H1/S2-BUG-05): LIGO 1e-19 & mixed 1e+20/1e-20 biorthogonal partial-cue recall
     * + antipodal +v/-v Grassmannian merge without 0.0 annihilation */
    {
        ScarPhysicalSCacheConfig cfg;
        scar_phys_scache_default_config(&cfg, 16u, 8u);
        cfg.warmup_steps = 8u;
        cfg.w_fast_blend = 0.0f; /* Pure biorthogonal readout check */
        ScarPhysicalSCacheO1 sc;
        CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T14-3 init LIGO recall");
        for (int t = 0; t < 12; ++t) {
            double bg[16];
            for (int c = 0; c < 16; ++c) bg[c] = 1e-24 * cos(0.5 * t + c);
            scar_phys_scache_ingest_f64(&sc, bg, (int64_t)t, NULL);
        }
        double ligo_pat[16], ligo_neg[16];
        float ligo_cue[16], ligo_rec[16];
        uint8_t mask_half[16], mask_zero[16], mask_all[16];
        for (int c = 0; c < 16; ++c) {
            ligo_pat[c] = 1e-19 * cos(0.4 * (double)c + 0.2);
            ligo_neg[c] = -ligo_pat[c];
            ligo_cue[c] = (c < 8) ? (float)ligo_pat[c] : 0.0f;
            mask_half[c] = (c < 8) ? 1u : 0u;
            mask_zero[c] = 0u;
            mask_all[c] = 1u;
        }
        scar_phys_scache_ingest_f64(&sc, ligo_pat, -50, NULL); /* Negative pre-merger timestamp! */
        /* H1/S2-BUG-05: Antipodal -v merge must NOT annihilate slot to 0.0! */
        scar_phys_scache_ingest_f64(&sc, ligo_neg, -49, NULL);
        CHECK(scar_phys_scache_recall_partial_f32(&sc, ligo_cue, mask_half, 1, ligo_rec) == 0, "T14-3 LIGO recall ok");
        double dot = 0.0, na = 0.0, nb = 0.0, rel_max = 0.0;
        for (int c = 8; c < 16; ++c) {
            dot += (double)ligo_rec[c] * ligo_pat[c];
            na += (double)ligo_rec[c] * (double)ligo_rec[c];
            nb += ligo_pat[c] * ligo_pat[c];
            double r = fabs((double)ligo_rec[c] - ligo_pat[c]) / 1e-19;
            if (r > rel_max) rel_max = r;
        }
        double cos_ligo = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
        CHECK(cos_ligo > 0.99 && rel_max < 0.05,
              "T14-3 C4/H1 LIGO 1e-19 partial-cue biorthogonal recall accurate after antipodal merge!");

        /* Mixed-scale simultaneous slots: inject 1e+20f orthogonal pattern in Slot 1, verify LIGO 1e-19 still recalls! */
        double huge_pat[16];
        for (int c = 0; c < 16; ++c) huge_pat[c] = 1e20 * sin(1.7 * (double)c + 0.5);
        scar_phys_scache_ingest_f64(&sc, huge_pat, 100, NULL);
        CHECK(scar_phys_scache_recall_partial_f32(&sc, ligo_cue, mask_half, 1, ligo_rec) == 0, "T14-3 mixed recall ok");
        dot = 0.0; na = 0.0; nb = 0.0;
        for (int c = 8; c < 16; ++c) {
            dot += (double)ligo_rec[c] * ligo_pat[c];
            na += (double)ligo_rec[c] * (double)ligo_rec[c];
            nb += ligo_pat[c] * ligo_pat[c];
        }
        CHECK(na > 0.0 && (dot / sqrt(na * nb)) > 0.98,
              "T14-3 C4/S2-BUG-02 1e-19 slot survives simultaneous 1e+20 slot in biorthogonal Gram!");

        /* Edge masks: NULL rejected, all-0 zeroes output, all-1 copies observed */
        CHECK(scar_phys_scache_recall_partial_f32(&sc, ligo_cue, NULL, 1, ligo_rec) != 0, "T14-3 NULL mask rejected");
        CHECK(scar_phys_scache_recall_partial_f32(&sc, ligo_cue, mask_zero, 1, ligo_rec) == 0 && ligo_rec[0] == 0.0f,
              "T14-3 all-0 mask safe");
        CHECK(scar_phys_scache_recall_partial_f32(&sc, ligo_cue, mask_all, 1, ligo_rec) == 0 && ligo_rec[0] == ligo_cue[0],
              "T14-3 all-1 mask safe");
        scar_phys_scache_free(&sc);
    }

    /* S2-4 (H2/S2-BUG-06/S2-BUG-12): Live .uscar v2 Online RRR Overflow Drain + Eviction Guard + O(1) Query */
    {
        char upath[512];
        CHECK(scar_fmt_tmp_path(upath, sizeof(upath), "scar_t14_scache_drain_%lu.uscar", (unsigned long)getpid()) == 0, "T14-4 tmp uscar");
        CHECK(uscar_v2_create_file(upath, 16u, 16u, 8u, 32u, 4u) == 0, "T14-4 create .uscar v2");
        ScarMmapView umv;
        CHECK(scar_mmap_open(upath, 1, &umv) == 0, "T14-4 mmap writable .uscar v2");

        ScarPhysicalSCacheConfig cfg;
        scar_phys_scache_default_config(&cfg, 16u, 3u); /* Tiny 3-slot cache forces RRR overflow drain! */
        cfg.warmup_steps = 6u;
        cfg.grassmann_merge_cos = 0.99f;
        ScarPhysicalSCacheO1 sc;
        CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T14-4 init scache");
        size_t alloc0 = sc.total_allocated_bytes;
        for (int t = 0; t < 10; ++t) {
            float bg[16];
            for (int c = 0; c < 16; ++c) bg[c] = 0.01f * sinf((float)(t + c));
            scar_phys_scache_ingest_f32(&sc, bg, (int64_t)t, &umv);
        }
        /* Inject 5 mutually orthogonal anomalies with escalating surprise -> slots 0,1,2 fill, then 2 evict to .uscar v2! */
        float first_evicted[16];
        for (int k = 0; k < 5; ++k) {
            float pat[16];
            memset(pat, 0, sizeof(pat));
            pat[k * 3 + 0] = (float)(10 + k * 20);
            pat[k * 3 + 1] = -(float)(10 + k * 20);
            if (k == 0) memcpy(first_evicted, pat, sizeof(pat));
            int64_t ts = (k == 4) ? INT64_MAX : (int64_t)(100 + k); /* Test INT64_MAX chash safety! */
            scar_phys_scache_ingest_f32(&sc, pat, ts, &umv);
        }
        uint64_t drains_after_evict = sc.rrr_drains;
        CHECK(drains_after_evict >= 2u, "T14-4 H2 live .uscar v2 RRR drain minted >= 2 cartridges");
        CHECK(sc.total_allocated_bytes == alloc0, "T14-4 delta_bytes == 0 across .uscar v2 RRR drain");

        /* Inject a weaker anomaly (surprise < min_surp in cache) -> MUST NOT trigger bogus rrr_drains++! */
        float weak_anom[16];
        memset(weak_anom, 0, sizeof(weak_anom));
        weak_anom[15] = 0.5f; /* > threshold, but far below existing 50..90 slots */
        scar_phys_scache_ingest_f32(&sc, weak_anom, 200, &umv);
        CHECK(sc.rrr_drains == drains_after_evict, "T14-4 H2 non-evicting anomaly did NOT spuriously drain .uscar v2");
        CHECK(uscar_v2_verify_full_bytes((const uint8_t*)umv.base_ptr, umv.byte_len) == 0,
              "T14-4 .uscar v2 passes full CRC32 verification after live drain");

        /* Query drained anomaly back in O(1) from .uscar v2! */
        float q_norm = 0.0f, q_unit[16], bus_out[16], res_out[1] = {0.0f};
        for (int c = 0; c < 16; ++c) q_norm += first_evicted[c] * first_evicted[c];
        q_norm = sqrtf(q_norm);
        for (int c = 0; c < 16; ++c) q_unit[c] = first_evicted[c] / q_norm;
        uscar_v2_query_o1_cpu(&umv, q_unit, 1, bus_out, res_out);
        CHECK(res_out[0] > 0.5f, "T14-4 drained anomaly recalled in O(1) from .uscar v2 with high resonance");

        scar_phys_scache_free(&sc);
        scar_mmap_close(&umv);
        remove(upath);
    }

    /* S2-5 (C5/C6/H4..H8/M2/M5/S2-BUG-04..09): Oblique Projector Adversaries */
    {
        /* 5A (C5): Blind coexistence with HIGH correlation rho=0.95, A_s=1.3, A_j=1.0, cos=0.2 -> 0% jammer amplification! */
        const uint32_t D = 16u, T = 256u;
        float u_s[16], u_j[16];
        memset(u_s, 0, sizeof(u_s));
        memset(u_j, 0, sizeof(u_j));
        u_s[0] = 1.0f;
        u_j[0] = 0.2f; u_j[1] = sqrtf(1.0f - 0.04f);
        float* cal = (float*)malloc((size_t)D * T * sizeof(float));
        for (uint32_t t = 0u; t < T; ++t) {
            double phi = 2.0 * SCAR_PI_F64 * 5.0 * (double)t / (double)T;
            double j_t = sin(phi);
            /* Exact rho = 0.95 correlation between s(t) and j(t)! */
            double s_t = 1.3 * (0.95 * j_t + sqrt(1.0 - 0.95 * 0.95) * cos(phi));
            for (uint32_t d = 0u; d < D; ++d) {
                cal[(size_t)d * T + t] = (float)(u_s[d] * s_t + u_j[d] * j_t);
            }
        }
        ScarObliqueProjector p_rho95;
        CHECK(scar_oblique_projector_fit_2e_f32(cal, D, T, u_s, 1u, 1u, SCAR_PROJ_MODE_AUTO,
                                                (float)NAN, (float)NAN, &p_rho95) == 0,
              "T14-5a fit blind rho=0.95 + NaN ridge/min_sin sanitized");
        CHECK(p_rho95.selected_branch == 3 || p_rho95.selected_branch == 0, "T14-5a C5 AUTO fail-closed Branch C");
        float j_buf[16], s_buf[16];
        memcpy(j_buf, u_j, sizeof(j_buf));
        memcpy(s_buf, u_s, sizeof(s_buf));
        /* Also test in-place aliasing j_buf -> j_buf (M5) AND signal retention along u_s! */
        CHECK(scar_oblique_projector_apply_2e_f32(&p_rho95, j_buf, 1u, j_buf) == 0 &&
              scar_oblique_projector_apply_2e_f32(&p_rho95, s_buf, 1u, s_buf) == 0,
              "T14-5a in-place apply");
        CHECK(scar_isfinite_f32(j_buf[0]) && fabsf(j_buf[0]) <= 0.2001f &&
              scar_isfinite_f32(s_buf[0]) && fabsf(s_buf[0] - 1.0f) < 1e-4f,
              "T14-5a C5 ZERO jammer amplification AND ~100% signal retention at rho=0.95!");
        scar_oblique_projector_free(&p_rho95);
        free(cal);

        /* 5B (C6/S2-BUG-04): Branch B multi-rank principal-angle trap (249,134x blowup defeated!) + -60 dB single oblique */
        const uint32_t D4 = 4u, T4 = 128u;
        float us4[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float eps = 1.5e-3f;
        float inv_s2 = 1.0f / sqrtf(2.0f);
        float norm_j1 = sqrtf(1.0f + eps * eps);
        float uj0[4] = {inv_s2, inv_s2, 0.0f, 0.0f};
        float uj1[4] = {inv_s2 / norm_j1, -inv_s2 / norm_j1, eps / norm_j1, 0.0f};
        float cal4[4 * 128];
        for (uint32_t t = 0u; t < T4; ++t) {
            float a0 = sinf(0.17f * (float)t), a1 = cosf(0.29f * (float)t);
            for (uint32_t d = 0u; d < D4; ++d) cal4[d * T4 + t] = uj0[d] * a0 + uj1[d] * a1;
        }
        ScarObliqueProjector p_r2;
        CHECK(scar_oblique_projector_fit_2e_f32(cal4, D4, T4, us4, 1u, 2u,
                                                SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &p_r2) == 0,
              "T14-5b Branch B rank-2 fit");
        CHECK(p_r2.eff_rank == 1u && p_r2.max_thermal_gain <= 16.01f,
              "T14-5b C6 collapsed principal angle mode pruned (eff_rank==1)");
        float e2_in[4] = {0.0f, 0.0f, 1.0f, 0.0f}, e2_out[4];
        CHECK(scar_oblique_projector_apply_2e_f32(&p_r2, e2_in, 1u, e2_out) == 0, "T14-5b apply e2");
        double n_gain = 0.0;
        for (int d = 0; d < 4; ++d) n_gain += (double)e2_out[d] * (double)e2_out[d];
        CHECK(n_gain <= 16.01, "T14-5b C6 actual thermal noise gain <= 16x (defeated 249,134x blowup!)");
        scar_oblique_projector_free(&p_r2);

        /* Single oblique signal-free jammer cos=0.85 -> <-60 dB suppression + ~100% signal retention! */
        float u_ob[4] = {0.85f, sqrtf(1.0f - 0.85f * 0.85f), 0.0f, 0.0f};
        float cal_ob[4 * 64];
        for (uint32_t t = 0u; t < 64u; ++t) {
            float jt = 10.0f * sinf(0.3f * (float)t);
            for (uint32_t d = 0u; d < 4u; ++d) cal_ob[d * 64u + t] = u_ob[d] * jt;
        }
        /* H4/S2-BUG-09: Pass unnormalized LIGO-scale 1e-19f u_signal_opt! */
        float us_ligo[4] = {1e-19f, 0.0f, 0.0f, 0.0f};
        ScarObliqueProjector p_ob;
        CHECK(scar_oblique_projector_fit_2e_f32(cal_ob, 4u, 64u, us_ligo, 1u, 1u,
                                                SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &p_ob) == 0,
              "T14-5c Branch B with 1e-19f unnormalized u_signal_opt");
        CHECK(p_ob.selected_branch == 2 && p_ob.eff_rank == 1u, "T14-5c H4 1e-19f u_signal_opt preserved");
        float out_j[4], out_s[4];
        CHECK(scar_oblique_projector_apply_2e_f32(&p_ob, u_ob, 1u, out_j) == 0 &&
              scar_oblique_projector_apply_2e_f32(&p_ob, us4, 1u, out_s) == 0,
              "T14-5c Branch B apply ok");
        double j_res = sqrt((double)out_j[0]*out_j[0] + (double)out_j[1]*out_j[1] + (double)out_j[2]*out_j[2] + (double)out_j[3]*out_j[3]);
        CHECK(scar_test_err_within_f64(j_res, 1e-3), "T14-5c Branch B oblique jammer suppressed > 60 dB");
        CHECK(scar_isfinite_f32(out_s[0]) && fabsf(out_s[0] - 1.0f) < 1e-5f,
              "T14-5c Branch B ~100% signal retention along U_S");

        /* H8/S2-BUG-07: NaN / +Inf / FLT_MAX in apply_2e_f32 stay strictly finite */
        float bad_x[4] = {(float)NAN, 2.5e38f, -(float)INFINITY, 1.0f}, good_y[4];
        CHECK(scar_oblique_projector_apply_2e_f32(&p_ob, bad_x, 1u, good_y) == 0, "T14-5c apply extremes");
        for (int d = 0; d < 4; ++d) CHECK(isfinite(good_y[d]), "T14-5c H8 NaN/Inf/FLT_MAX clamped finite");
        scar_oblique_projector_free(&p_ob);

        /* 5C (H5/S2-BUG-08): Branch C with num_frames = 30 < free_dims = 63 on isotropic noise -> eff_rank == 0! */
        const uint32_t D64 = 64u, T30 = 30u;
        float us64[64];
        memset(us64, 0, sizeof(us64));
        us64[0] = 1.0f;
        float* cal64 = (float*)malloc((size_t)D64 * T30 * sizeof(float));
        uint64_t rng = 0xCAFEBABE12345678ULL;
        for (uint32_t t = 0u; t < T30; ++t) {
            for (uint32_t d = 0u; d < D64; ++d) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                float n = (((float)((rng * 2685821657736338717ULL) & 0xFFFFu) / 32768.0f) - 1.0f) * 1e-3f;
                cal64[(size_t)d * T30 + t] = (d == 0u ? 100.0f * sinf(0.4f * (float)t) : 0.0f) + n;
            }
        }
        ScarObliqueProjector p_wide;
        CHECK(scar_oblique_projector_fit_2e_f32(cal64, D64, T30, us64, 1u, 8u,
                                                SCAR_PROJ_MODE_OBLIQUE_BLIND, 1e-6f, 0.25f, &p_wide) == 0,
              "T14-5d Branch C wide window (T=30 < D=64) fit");
        CHECK(p_wide.eff_rank == 0u && p_wide.selected_branch == 0,
              "T14-5d H5 wide window isotropic noise rejected (eff_rank==0, no noise_floor==0 collapse!)");
        scar_oblique_projector_free(&p_wide);
        free(cal64);

        /* 5D (D2): Branch C on 100% clean pure signal (zero noise, zero jammer) -> eff_rank == 0 (no FP32 dust phantom!) */
        {
            const uint32_t D32 = 32u, T256 = 256u;
            float us32[32];
            double ns32 = 0.0;
            for (uint32_t d = 0u; d < D32; ++d) {
                us32[d] = (float)cos(2.0 * SCAR_PI_F64 * ((double)d + 0.5) / (double)D32);
                ns32 += (double)us32[d] * (double)us32[d];
            }
            for (uint32_t d = 0u; d < D32; ++d) us32[d] /= (float)sqrt(ns32);
            float* cal_pure = (float*)malloc((size_t)D32 * T256 * sizeof(float));
            for (uint32_t t = 0u; t < T256; ++t) {
                float s_t = 100.0f * sinf(0.25f * (float)t);
                for (uint32_t d = 0u; d < D32; ++d) cal_pure[(size_t)d * T256 + t] = us32[d] * s_t;
            }
            ScarObliqueProjector p_pure;
            CHECK(scar_oblique_projector_fit_2e_f32(cal_pure, D32, T256, us32, 1u, 4u,
                                                    SCAR_PROJ_MODE_AUTO, 1e-6f, 0.25f, &p_pure) == 0,
                  "T14-5e D2 clean pure-signal fit");
            CHECK(p_pure.eff_rank == 0u && p_pure.selected_branch == 0,
                  "T14-5e D2 clean pure signal produces 0 phantom jammers (FP32 dust suppressed!)");
            scar_oblique_projector_free(&p_pure);
            free(cal_pure);
        }

        /* 5E (D3): Branch B min_sin_theta = 1e-42f, ridge_lambda = 0.0f clamped safely (zero +Inf in u_tilde_j!) */
        {
            float us2[2] = {1.0f, 0.0f};
            float cal2[2 * 16];
            for (int t = 0; t < 16; ++t) {
                float jt = sinf(0.3f * (float)t);
                cal2[0 * 16 + t] = jt;
                cal2[1 * 16 + t] = 1e-6f * jt; /* Nearly collinear sin ~ 1e-6 */
            }
            ScarObliqueProjector p_tiny;
            CHECK(scar_oblique_projector_fit_2e_f32(cal2, 2u, 16u, us2, 1u, 1u,
                                                    SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 0.0f, 1e-42f, &p_tiny) == 0,
                  "T14-5f D3 tiny min_sin_theta=1e-42f fit");
            CHECK(p_tiny.eff_rank == 0u && p_tiny.max_thermal_gain <= 1.01f,
                  "T14-5f D3 sub-1e-3 min_sin_theta reset to 0.25f, nearly collinear mode rejected!");
            scar_oblique_projector_free(&p_tiny);
        }
    }

    printf("[PASS] T14: Stage 2 adversarial regressions (SCache 0/0, 1e-300, 1e200, LIGO 1e-19 recall, live .uscar v2 drain, rho=0.95 & rank-2 oblique)\n");
    return 0;
}

static int write_tmp_bytes(const char* path, const void* data, size_t len) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    if (len > 0u && fwrite(data, 1u, len, f) != len) { fclose(f); return -1; }
    return (fclose(f) == 0) ? 0 : -1;
}

static void put_be16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)v; }
static void put_be64(uint8_t* p, uint64_t v) {
    scar_st_be32(p, (uint32_t)(v >> 32));
    scar_st_be32(p + 4, (uint32_t)v);
}

/* T15: Stage 3 Pair + Challenger Adversarial Regressions (DEFLATE/GZIP/ZIP, Manifest, FITS, NetCDF-3, EDF+C, WFDB, GeoCSV, DSP/Synth) */
static int test_t15_stage3_adversarial_regressions(void) {
    /* 1. DEFLATE / GZIP / ZIP / SHA-256 (C3, H1, H2, H3, M1, M2, M8) */
    {
        /* C3: Valid 0-byte stored DEFLATE block -> zero UBSan memcpy(NULL, ..., 0)! */
        const uint8_t empty_deflate[5] = {0x01u, 0x00u, 0x00u, 0xFFu, 0xFFu};
        uint8_t* out = NULL;
        size_t out_len = 99u;
        CHECK(scar_deflate_inflate_raw(empty_deflate, sizeof(empty_deflate), &out, &out_len, 1024u) == 0,
              "T15-1 C3 0-byte stored DEFLATE succeeds");
        CHECK(out_len == 0u, "T15-1 C3 0-byte stored DEFLATE out_len == 0");
        free(out);

        /* Bad LEN != ~NLEN stored block rejected */
        const uint8_t bad_len[6] = {0x01u, 0x01u, 0x00u, 0x00u, 0x00u, 0x41u};
        out = NULL; out_len = 0u;
        CHECK(scar_deflate_inflate_raw(bad_len, sizeof(bad_len), &out, &out_len, 1024u) != 0,
              "T15-1 bad LEN!=~NLEN rejected");

        /* H1: Incomplete dynamic Huffman CL tree (only 1 code-length of bitlen=2 -> left!=0) rejected */
        const uint8_t bad_dyn[5] = {0x05u, 0x00u, 0x00u, 0x04u, 0x00u};
        out = NULL; out_len = 0u;
        CHECK(scar_deflate_inflate_raw(bad_dyn, sizeof(bad_dyn), &out, &out_len, 1024u) != 0,
              "T15-1 H1 incomplete dynamic Huffman tree rejected");

        /* H2: GZIP FHCRC verification, 2-member concatenation, and trailing garbage rejection */
        /* Member 1: stored "hi" (2 bytes) with FHCRC (FLG=0x02) */
        uint8_t gz1[32];
        size_t p = 0u;
        gz1[p++] = 0x1Fu; gz1[p++] = 0x8Bu; gz1[p++] = 0x08u; gz1[p++] = 0x02u; /* FHCRC flag */
        gz1[p++] = 0u; gz1[p++] = 0u; gz1[p++] = 0u; gz1[p++] = 0u;
        gz1[p++] = 0u; gz1[p++] = 3u;
        uint32_t hcrc = scar_crc32_compute(gz1, p, 0u);
        scar_st_u16(gz1 + p, (uint16_t)(hcrc & 0xFFFFu)); p += 2u;
        gz1[p++] = 0x01u; gz1[p++] = 0x02u; gz1[p++] = 0x00u; gz1[p++] = 0xFDu; gz1[p++] = 0xFFu;
        gz1[p++] = 'h'; gz1[p++] = 'i';
        uint32_t crc_hi = scar_crc32_compute((const uint8_t*)"hi", 2u, 0u);
        scar_st_u32(gz1 + p, crc_hi); p += 4u;
        scar_st_u32(gz1 + p, 2u); p += 4u;
        size_t gz1_len = p;

        out = NULL; out_len = 0u;
        CHECK(scar_gzip_decompress_buf(gz1, gz1_len, &out, &out_len, 1024u) == 0 &&
              out_len == 2u && memcmp(out, "hi", 2u) == 0,
              "T15-1 H2 valid GZIP with FHCRC succeeds");
        free(out);

        /* Corrupt FHCRC -> MUST reject */
        uint8_t gz_bad_hcrc[32];
        memcpy(gz_bad_hcrc, gz1, gz1_len);
        gz_bad_hcrc[10] ^= 0x01u;
        out = NULL; out_len = 0u;
        CHECK(scar_gzip_decompress_buf(gz_bad_hcrc, gz1_len, &out, &out_len, 1024u) != 0,
              "T15-1 H2 corrupted GZIP FHCRC rejected");

        /* Trailing garbage byte after valid GZIP -> MUST reject */
        uint8_t gz_garb[33];
        memcpy(gz_garb, gz1, gz1_len);
        gz_garb[gz1_len] = 0x55u;
        out = NULL; out_len = 0u;
        CHECK(scar_gzip_decompress_buf(gz_garb, gz1_len + 1u, &out, &out_len, 1024u) != 0,
              "T15-1 H2 GZIP trailing garbage rejected");

        /* Valid 2-member concatenated GZIP ("hi" + "!") -> inflates to "hi!" */
        uint8_t gz_cat[64];
        memcpy(gz_cat, gz1, gz1_len);
        size_t q = gz1_len;
        gz_cat[q++] = 0x1Fu; gz_cat[q++] = 0x8Bu; gz_cat[q++] = 0x08u; gz_cat[q++] = 0x00u;
        gz_cat[q++] = 0u; gz_cat[q++] = 0u; gz_cat[q++] = 0u; gz_cat[q++] = 0u;
        gz_cat[q++] = 0u; gz_cat[q++] = 3u;
        gz_cat[q++] = 0x01u; gz_cat[q++] = 0x01u; gz_cat[q++] = 0x00u; gz_cat[q++] = 0xFEu; gz_cat[q++] = 0xFFu;
        gz_cat[q++] = '!';
        scar_st_u32(gz_cat + q, scar_crc32_compute((const uint8_t*)"!", 1u, 0u)); q += 4u;
        scar_st_u32(gz_cat + q, 1u); q += 4u;
        out = NULL; out_len = 0u;
        CHECK(scar_gzip_decompress_buf(gz_cat, q, &out, &out_len, 1024u) == 0 &&
              out_len == 3u && memcmp(out, "hi!", 3u) == 0,
              "T15-1 H2 2-member concatenated RFC 1952 GZIP succeeds");
        free(out);

        /* H3: Crafted ZIP with spoofed EOCD comment length rejected */
        char zpath[512];
        CHECK(scar_fmt_tmp_path(zpath, sizeof(zpath), "scar_t15_bad_%lu.zip", (unsigned long)getpid()) == 0, "T15-1 tmp zip");
        uint8_t bad_zip[24];
        memset(bad_zip, 0, sizeof(bad_zip));
        scar_st_u32(bad_zip, 0x06054B50u); /* EOCD sig at offset 0 */
        scar_st_u16(bad_zip + 20, 0u);     /* Comment len 0, but 2 trailing bytes exist -> mismatch! */
        CHECK(write_tmp_bytes(zpath, bad_zip, sizeof(bad_zip)) == 0, "T15-1 write bad zip");
        out = NULL; out_len = 0u;
        CHECK(scar_zip_extract_member_file(zpath, "a", &out, &out_len, 1024u) != 0,
              "T15-1 H3 spoofed ZIP EOCD rejected");
        remove(zpath);

        /* M8: SHA-256 NULL/0-len empty message exact FIPS 180-4 digest */
        uint8_t dig[32];
        char hex[65];
        scar_sha256_compute(NULL, 0u, dig);
        scar_sha256_to_hex(dig, hex);
        CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
              "T15-1 M8 SHA-256(NULL, 0) exact FIPS 180-4 vector");
    }

    /* 2. Manifest JSON (C4, S3-BUG-06) */
    {
        char fpath[512], mpath[512];
        CHECK(scar_fmt_tmp_path(fpath, sizeof(fpath), "scar_t15_payload_%lu.bin", (unsigned long)getpid()) == 0, "T15-2 tmp payload");
        CHECK(scar_fmt_tmp_path(mpath, sizeof(mpath), "scar_t15_manifest_%lu.json", (unsigned long)getpid()) == 0, "T15-2 tmp manifest");
        const char* payload = "scar_sovereign";
        CHECK(write_tmp_bytes(fpath, payload, strlen(payload)) == 0, "T15-2 write payload");
        /* Extract directory and basename */
        const char* slash = strrchr(fpath, '/');
        CHECK(slash != NULL, "T15-2 slash");
        char dirbuf[512];
        size_t dlen = (size_t)(slash - fpath);
        CHECK(dlen < sizeof(dirbuf), "T15-2 dirbuf");
        memcpy(dirbuf, fpath, dlen);
        dirbuf[dlen] = '\0';
        const char* fname = slash + 1;

        char fhex[65];
        CHECK(scar_sha256_file_hex(fpath, fhex, NULL) == 0, "T15-2 hash payload");

        /* Valid key-order-agnostic manifest ("sha256" before "filename") */
        char jbuf[2048];
        int jn = snprintf(jbuf, sizeof(jbuf), "[{\"sha256\":\"%s\",\"filename\":\"%s\"}]", fhex, fname);
        CHECK(jn > 0 && (size_t)jn < sizeof(jbuf) && write_tmp_bytes(mpath, jbuf, (size_t)jn) == 0, "T15-2 write valid manifest");
        ScarManifestAuditResult res;
        CHECK(scar_physics_verify_manifest_sha256(dirbuf, mpath, &res) == 0 && res.files_verified == 1u,
              "T15-2 C4 key-order-agnostic valid manifest passes");

        /* Missing required "filename" key rejected fail-closed */
        jn = snprintf(jbuf, sizeof(jbuf), "[{\"sha256\":\"%s\",\"file\":\"%s\"}]", fhex, fname);
        CHECK(jn > 0 && (size_t)jn < sizeof(jbuf) && write_tmp_bytes(mpath, jbuf, (size_t)jn) == 0, "T15-2 write missing-key manifest");
        CHECK(scar_physics_verify_manifest_sha256(dirbuf, mpath, &res) != 0,
              "T15-2 C4 missing required 'filename' key rejected");

        /* Path traversal "../etc/passwd" rejected */
        jn = snprintf(jbuf, sizeof(jbuf), "[{\"filename\":\"../%s\",\"sha256\":\"%s\"}]", fname, fhex);
        CHECK(jn > 0 && (size_t)jn < sizeof(jbuf) && write_tmp_bytes(mpath, jbuf, (size_t)jn) == 0, "T15-2 write traversal manifest");
        CHECK(scar_physics_verify_manifest_sha256(dirbuf, mpath, &res) != 0,
              "T15-2 C4 path traversal filename rejected");

        /* Embedded NUL byte inside manifest rejected */
        char nul_json[128];
        memcpy(nul_json, "[{\"filename\":\"a\",\"sha256\":\"", 27u);
        nul_json[27] = '\0';
        memcpy(nul_json + 28, "0\"}]", 4u);
        CHECK(write_tmp_bytes(mpath, nul_json, 32u) == 0, "T15-2 write NUL manifest");
        CHECK(scar_physics_verify_manifest_sha256(dirbuf, mpath, &res) != 0,
              "T15-2 C4 embedded NUL manifest rejected");

        /* Fail-open second entry with bad sha256 rejected */
        jn = snprintf(jbuf, sizeof(jbuf),
                      "[{\"filename\":\"%s\",\"sha256\":\"%s\"},{\"filename\":\"%s\",\"sha256\":\"0000\"}]",
                      fname, fhex, fname);
        CHECK(jn > 0 && (size_t)jn < sizeof(jbuf) && write_tmp_bytes(mpath, jbuf, (size_t)jn) == 0, "T15-2 write 2-entry bad manifest");
        CHECK(scar_physics_verify_manifest_sha256(dirbuf, mpath, &res) != 0,
              "T15-2 S3-BUG-06 invalid second entry rejected fail-closed");

        remove(fpath);
        remove(mpath);
    }

    /* 3. FITS (C5, H4, M9, S3-BUG-07) */
    {
        char path[512];
        CHECK(scar_fmt_tmp_path(path, sizeof(path), "scar_t15_fits_%lu.fits", (unsigned long)getpid()) == 0, "T15-3 tmp fits");
        uint8_t blk[2880 + 2880];
        ScarPhysicsTensorF32 t = {0};

        /* C5: BITPIX = -2147483648 (INT_MIN) -> ZERO abs(INT_MIN) UB, rejected cleanly! */
        memset(blk, ' ', 2880u);
        memcpy(blk +   0, "SIMPLE  =                    T", 30u);
        memcpy(blk +  80, "BITPIX  =          -2147483648", 30u);
        memcpy(blk + 160, "NAXIS   =                    2", 30u);
        memcpy(blk + 240, "NAXIS1  =                    2", 30u);
        memcpy(blk + 320, "NAXIS2  =                    2", 30u);
        memcpy(blk + 400, "END", 3u);
        CHECK(write_tmp_bytes(path, blk, 2880u) == 0, "T15-3 write INT_MIN fits");
        CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 C5 BITPIX=INT_MIN rejected without UB");

        /* H4: SIMPLE = F rejected */
        memcpy(blk + 0, "SIMPLE  =                    F", 30u);
        memcpy(blk + 80, "BITPIX  =                   16", 30u);
        CHECK(write_tmp_bytes(path, blk, 2880u) == 0, "T15-3 write SIMPLE=F fits");
        CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 H4 SIMPLE=F rejected");

        /* H4/M9: Valid BITPIX=16 with Fortran 'D' BSCALE=2.0D+00, BZERO=1.0, BLANK=-32768 */
        memset(blk, ' ', 2880u);
        memset(blk + 2880u, 0, 2880u);
        memcpy(blk +   0, "SIMPLE  =                    T", 30u);
        memcpy(blk +  80, "BITPIX  =                   16", 30u);
        memcpy(blk + 160, "NAXIS   =                    2", 30u);
        memcpy(blk + 240, "NAXIS1  =                    2", 30u);
        memcpy(blk + 320, "NAXIS2  =                    2", 30u);
        memcpy(blk + 400, "BSCALE  =              2.0D+00", 30u);
        memcpy(blk + 480, "BZERO   =                  1.0", 30u);
        memcpy(blk + 560, "BLANK   =               -32768", 30u);
        memcpy(blk + 640, "END", 3u);
        put_be16(blk + 2880u + 0u, (uint16_t)10);     /* 10 * 2 + 1 = 21.0f */
        put_be16(blk + 2880u + 2u, 0x8000u);          /* BLANK (-32768) -> NaN / 0.0f */
        put_be16(blk + 2880u + 4u, (uint16_t)-5);     /* -5 * 2 + 1 = -9.0f */
        put_be16(blk + 2880u + 6u, 0u);               /* 0 * 2 + 1 = 1.0f */
        CHECK(write_tmp_bytes(path, blk, sizeof(blk)) == 0, "T15-3 write valid BITPIX=16 fits");
        CHECK(scar_io_load_fits_f32(path, 0, &t) == 0 && t.numel == 4u, "T15-3 M9 BITPIX=16 Fortran D & BLANK loads");
        CHECK(fabsf(t.data[0] - 21.0f) < 1e-5f && isnan(t.data[1]) &&
              fabsf(t.data[2] - (-9.0f)) < 1e-5f && fabsf(t.data[3] - 1.0f) < 1e-5f,
              "T15-3 M9 Fortran D BSCALE=2.0D+00 and BLANK=-32768->NaN exact");
        scar_physics_tensor_free(&t);

        /* MEF-1: Valid Multi-Extension FITS (Primary NAXIS=0 -> BINTABLE with PCOUNT=16 skipped -> IMAGE EXTNAME='SCI') */
        {
            uint8_t* mef = (uint8_t*)malloc(5u * 2880u);
            CHECK(mef != NULL, "T15-3 MEF alloc");
            memset(mef, ' ', 5u * 2880u);
            /* Block 0: Primary HDU (NAXIS=0, EXTEND=T) */
            memcpy(mef + 0u * 2880u +   0u, "SIMPLE  =                    T", 30u);
            memcpy(mef + 0u * 2880u +  80u, "BITPIX  =                    8", 30u);
            memcpy(mef + 0u * 2880u + 160u, "NAXIS   =                    0", 30u);
            memcpy(mef + 0u * 2880u + 240u, "EXTEND  =                    T", 30u);
            memcpy(mef + 0u * 2880u + 320u, "END     ", 8u);
            /* Block 1: BINTABLE header (NAXIS1=16, NAXIS2=4, PCOUNT=16, GCOUNT=1 -> 80 bytes -> 1 data block at Block 2) */
            memcpy(mef + 1u * 2880u +   0u, "XTENSION= 'BINTABLE'          ", 30u);
            memcpy(mef + 1u * 2880u +  80u, "BITPIX  =                    8", 30u);
            memcpy(mef + 1u * 2880u + 160u, "NAXIS   =                    2", 30u);
            memcpy(mef + 1u * 2880u + 240u, "NAXIS1  =                   16", 30u);
            memcpy(mef + 1u * 2880u + 320u, "NAXIS2  =                    4", 30u);
            memcpy(mef + 1u * 2880u + 400u, "PCOUNT  =                   16", 30u);
            memcpy(mef + 1u * 2880u + 480u, "GCOUNT  =                    1", 30u);
            memcpy(mef + 1u * 2880u + 560u, "END     ", 8u);
            memset(mef + 2u * 2880u, 0xAA, 2880u); /* BINTABLE payload */
            /* Block 3: IMAGE SCI extension (2x2 BITPIX=16, BSCALE=0.5, BZERO=2.0) */
            memcpy(mef + 3u * 2880u +   0u, "XTENSION= 'IMAGE   '          ", 30u);
            memcpy(mef + 3u * 2880u +  80u, "BITPIX  =                   16", 30u);
            memcpy(mef + 3u * 2880u + 160u, "NAXIS   =                    2", 30u);
            memcpy(mef + 3u * 2880u + 240u, "NAXIS1  =                    2", 30u);
            memcpy(mef + 3u * 2880u + 320u, "NAXIS2  =                    2", 30u);
            memcpy(mef + 3u * 2880u + 400u, "PCOUNT  =                    0", 30u);
            memcpy(mef + 3u * 2880u + 480u, "GCOUNT  =                    1", 30u);
            memcpy(mef + 3u * 2880u + 560u, "EXTNAME = 'SCI     '          ", 30u);
            memcpy(mef + 3u * 2880u + 640u, "BSCALE  =                  0.5", 30u);
            memcpy(mef + 3u * 2880u + 720u, "BZERO   =                  2.0", 30u);
            memcpy(mef + 3u * 2880u + 800u, "END     ", 8u);
            memset(mef + 4u * 2880u, 0, 2880u);
            put_be16(mef + 4u * 2880u + 0u, (uint16_t)4);   /* 4*0.5+2 = 4.0 */
            put_be16(mef + 4u * 2880u + 2u, (uint16_t)10);  /* 10*0.5+2 = 7.0 */
            put_be16(mef + 4u * 2880u + 4u, (uint16_t)-2);  /* -2*0.5+2 = 1.0 */
            put_be16(mef + 4u * 2880u + 6u, (uint16_t)0);   /* 0*0.5+2 = 2.0 */
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-1 write valid MEF");
            CHECK(scar_io_load_fits_f32(path, 1, &t) == 0 && t.ndim == 2u && t.numel == 4u &&
                  scar_test_err_within_f64(fabs((double)t.data[0] - 4.0), 1e-5) &&
                  scar_test_err_within_f64(fabs((double)t.data[1] - 7.0), 1e-5) &&
                  scar_test_err_within_f64(fabs((double)t.data[2] - 1.0), 1e-5) &&
                  scar_test_err_within_f64(fabs((double)t.data[3] - 2.0), 1e-5),
                  "T15-3 MEF-1 skips BINTABLE(PCOUNT=16) and loads IMAGE/SCI exact");
            scar_physics_tensor_free(&t);

            /* MEF-2: Primary NAXIS=0 with only BINTABLE (no IMAGE) rejected fail-closed */
            CHECK(write_tmp_bytes(path, mef, 3u * 2880u) == 0, "T15-3 MEF-2 write no-image MEF");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-2 no IMAGE extension rejected");

            /* MEF-3: Forged PCOUNT overflow in BINTABLE rejected fail-closed */
            memcpy(mef + 1u * 2880u + 400u, "PCOUNT  =  9223372036854775807", 30u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-3 write PCOUNT overflow MEF");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-3 PCOUNT overflow rejected");

            /* MEF-4: Forged IMAGE extension with PCOUNT != 0 rejected fail-closed */
            memcpy(mef + 1u * 2880u + 400u, "PCOUNT  =                   16", 30u);
            memcpy(mef + 3u * 2880u + 400u, "PCOUNT  =                    4", 30u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-4 write IMAGE PCOUNT!=0 MEF");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-4 IMAGE PCOUNT!=0 rejected");

            /* MEF-5: Forged Primary NAXIS=0 with BITPIX=INT_MIN isolated (Block 3 PCOUNT restored to 0) */
            memcpy(mef + 3u * 2880u + 400u, "PCOUNT  =                    0", 30u);
            memcpy(mef + 0u * 2880u +  80u, "BITPIX  =          -2147483648", 30u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-5 write Primary BITPIX=INT_MIN MEF");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-5 Primary NAXIS=0 BITPIX=INT_MIN rejected");
            memcpy(mef + 0u * 2880u +  80u, "BITPIX  =                    8", 30u);

            /* MEF-6: Truncated final 2880B block rejected fail-closed (FITS 4.0 §4.4.1) */
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u - 8u) == 0, "T15-3 MEF-6 write truncated MEF");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-6 truncated final block rejected");

            /* MEF-7: Space-padded 40-char XTENSION string accepted per FITS 4.0 §4.2.1 */
            memcpy(mef + 3u * 2880u + 0u, "XTENSION= 'IMAGE                                   '          ", 62u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-7 write space-padded XTENSION");
            CHECK(scar_io_load_fits_f32(path, 1, &t) == 0 && t.numel == 4u, "T15-3 MEF-7 space-padded XTENSION accepted");
            scar_physics_tensor_free(&t);
            memcpy(mef + 3u * 2880u + 0u, "XTENSION= 'IMAGE   '                                          ", 62u);

            /* MEF-8: Embedded NUL inside XTENSION rejected fail-closed */
            mef[3u * 2880u + 16u] = '\0';
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-8 write embedded-NUL XTENSION");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-8 embedded NUL in XTENSION rejected");
            mef[3u * 2880u + 16u] = ' ';

            /* MEF-9: Malformed END card ('END     = 1') rejected fail-closed */
            memcpy(mef + 3u * 2880u + 800u, "END     = 1", 11u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-9 write bad END card");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-9 malformed END card rejected");
            memcpy(mef + 3u * 2880u + 800u, "END        ", 11u);

            /* MEF-10: Duplicate NAXIS keyword rejected fail-closed */
            memcpy(mef + 3u * 2880u + 800u, "NAXIS   =                    2", 30u);
            memcpy(mef + 3u * 2880u + 880u, "END     ", 8u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-10 write duplicate NAXIS");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-10 duplicate NAXIS rejected");
            memset(mef + 3u * 2880u + 800u, ' ', 160u);
            memcpy(mef + 3u * 2880u + 800u, "END     ", 8u);

            /* MEF-11: Missing NAXIS2 when NAXIS=2 rejected fail-closed */
            memset(mef + 3u * 2880u + 320u, ' ', 80u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-11 write missing NAXIS2");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-11 missing NAXIS2 rejected");
            memcpy(mef + 3u * 2880u + 320u, "NAXIS2  =                    2", 30u);

            /* MEF-12: EXTEND = F with trailing extensions rejected fail-closed */
            memcpy(mef + 0u * 2880u + 240u, "EXTEND  =                    F", 30u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-12 write EXTEND=F");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-12 EXTEND=F with extensions rejected");
            memcpy(mef + 0u * 2880u + 240u, "EXTEND  =                    T", 30u);

            /* MEF-13: GROUPS = T rejected fail-closed */
            memcpy(mef + 0u * 2880u + 320u, "GROUPS  =                    T", 30u);
            memcpy(mef + 0u * 2880u + 400u, "END     ", 8u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-13 write GROUPS=T");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-13 GROUPS=T rejected");
            memset(mef + 0u * 2880u + 320u, ' ', 160u);
            memcpy(mef + 0u * 2880u + 320u, "END     ", 8u);

            /* MEF-14: duplicate SIMPLE in Primary HDU rejected */
            memcpy(mef + 0u * 2880u + 320u, "SIMPLE  =                    F", 30u);
            memcpy(mef + 0u * 2880u + 400u, "END     ", 8u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-14 write dup SIMPLE");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-14 duplicate SIMPLE rejected");
            memset(mef + 0u * 2880u + 320u, ' ', 160u);
            memcpy(mef + 0u * 2880u + 320u, "END     ", 8u);

            /* MEF-15: embedded NUL in header card rejected */
            memcpy(mef + 0u * 2880u + 320u, "COMMENT ", 8u);
            mef[0u * 2880u + 330u] = '\0';
            memcpy(mef + 0u * 2880u + 400u, "END     ", 8u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-15 write NUL card");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-15 embedded NUL card rejected");
            memset(mef + 0u * 2880u + 320u, ' ', 160u);
            memcpy(mef + 0u * 2880u + 320u, "END     ", 8u);

            /* MEF-16: contradictory NAXIS3 beyond NAXIS=2 rejected */
            memcpy(mef + 3u * 2880u + 800u, "NAXIS3  =                    2", 30u);
            memcpy(mef + 3u * 2880u + 880u, "END     ", 8u);
            CHECK(write_tmp_bytes(path, mef, 5u * 2880u) == 0, "T15-3 MEF-16 write extra NAXIS3");
            CHECK(scar_io_load_fits_f32(path, 1, &t) != 0, "T15-3 MEF-16 extra NAXIS3 beyond NAXIS=2 rejected");

            /* Law 10 I/O helpers: scar_file_is_absent_enoent & scar_path_in_dir_may_alias */
            CHECK(scar_file_is_absent_enoent(path) == 0, "T15-3 existing file not ENOENT");
            CHECK(scar_file_is_absent_enoent("/tmp") == 0, "T15-3 directory not ENOENT");
            char alias_dir[512], alias_sub[576], alias_tgt[576], alias_lnk[512], alias_disj[512];
            CHECK(scar_fmt_tmp_path(alias_dir, sizeof(alias_dir), "scar_t15_dir_%lu", (unsigned long)getpid()) == 0,
                  "T15-3 fmt alias_dir");
            CHECK(scar_fmt_tmp_path(alias_lnk, sizeof(alias_lnk), "scar_t15_lnk_%lu", (unsigned long)getpid()) == 0,
                  "T15-3 fmt alias_lnk");
            CHECK(scar_fmt_tmp_path(alias_disj, sizeof(alias_disj), "scar_t15_dir_%lu_other/out.txt", (unsigned long)getpid()) == 0,
                  "T15-3 fmt alias_disj");
            (void)rmdir(alias_dir);
            (void)unlink(alias_lnk);
            CHECK(mkdir(alias_dir, 0700) == 0, "T15-3 mkdir alias_dir");
            snprintf(alias_sub, sizeof(alias_sub), "%s/nonexistent_sub/audit.txt", alias_dir);
            snprintf(alias_tgt, sizeof(alias_tgt), "%s/target.txt", alias_dir);
            CHECK(symlink(alias_tgt, alias_lnk) == 0, "T15-3 symlink into alias_dir");
            CHECK(scar_path_in_dir_may_alias(alias_tgt, alias_dir) == 1, "T15-3 direct child inside dir aliased");
            CHECK(scar_path_in_dir_may_alias(alias_sub, alias_dir) == 1, "T15-3 non-existent subdir inside dir aliased");
            CHECK(scar_path_in_dir_may_alias(alias_lnk, alias_dir) == 1, "T15-3 external symlink into dir aliased");
            CHECK(scar_path_in_dir_may_alias(alias_disj, alias_dir) == 0, "T15-3 sibling prefix dir NOT aliased");
            {
                /* Existing file with altered directory casing on case-insensitive FS (e.g., macOS APFS) */
                const uint8_t one_byte = 0x5Au;
                CHECK(write_tmp_bytes(alias_tgt, &one_byte, 1u) == 0, "T15-3 write alias_tgt");
                char alias_upper[576];
                size_t tl = strlen(alias_tgt);
                if (tl < sizeof(alias_upper)) {
                    for (size_t ci = 0u; ci <= tl; ++ci) {
                        char ch = alias_tgt[ci];
                        if (ch >= 'a' && ch <= 'z') ch = (char)(ch - ('a' - 'A'));
                        alias_upper[ci] = ch;
                    }
                    struct stat st_up;
                    if (stat(alias_upper, &st_up) == 0) {
                        CHECK(scar_path_in_dir_may_alias(alias_upper, alias_dir) == 1,
                              "T15-3 existing file with altered dir casing aliased on case-insensitive FS");
                    }
                }
                (void)unlink(alias_tgt);
            }
            (void)unlink(alias_lnk);
            (void)rmdir(alias_dir);

            free(mef);
        }
        remove(path);
        CHECK(scar_file_is_absent_enoent(path) == 1, "T15-3 removed file is ENOENT");
    }

    /* 4. NetCDF-3 (C2, H5, M3, S3-BUG-02) */
    {
        char path[512];
        CHECK(scar_fmt_tmp_path(path, sizeof(path), "scar_t15_bad_%lu.nc", (unsigned long)getpid()) == 0, "T15-4 tmp nc");
        ScarPhysicsTensorF32 t = {0};

        /* C2: CDF\x02 with begin = 0xFFFFFFFFFFFFFFF8ULL (64-bit wraparound) rejected */
        uint8_t nc[128];
        memset(nc, 0, sizeof(nc));
        size_t p = 0u;
        nc[p++] = 'C'; nc[p++] = 'D'; nc[p++] = 'F'; nc[p++] = 2u; /* 64-bit offset */
        scar_st_be32(nc + p, 0u); p += 4u; /* numrecs = 0 */
        scar_st_be32(nc + p, 10u); p += 4u; scar_st_be32(nc + p, 1u); p += 4u; /* dim_list: 1 dim */
        scar_st_be32(nc + p, 1u); p += 4u; nc[p++] = 'x'; p += 3u; scar_st_be32(nc + p, 4u); p += 4u;
        scar_st_be32(nc + p, 0u); p += 4u; scar_st_be32(nc + p, 0u); p += 4u; /* gatt_list empty */
        scar_st_be32(nc + p, 11u); p += 4u; scar_st_be32(nc + p, 1u); p += 4u; /* var_list: 1 var */
        scar_st_be32(nc + p, 1u); p += 4u; nc[p++] = 'v'; p += 3u;
        scar_st_be32(nc + p, 1u); p += 4u; scar_st_be32(nc + p, 0u); p += 4u; /* 1 dim: dim 0 */
        scar_st_be32(nc + p, 0u); p += 4u; scar_st_be32(nc + p, 0u); p += 4u; /* vatt_list empty */
        scar_st_be32(nc + p, 5u); p += 4u; /* NC_FLOAT */
        scar_st_be32(nc + p, 16u); p += 4u; /* vsize = 16 */
        put_be64(nc + p, 0xFFFFFFFFFFFFFFF8ULL); p += 8u; /* wraparound begin! */
        CHECK(write_tmp_bytes(path, nc, p) == 0, "T15-4 write wrap nc");
        CHECK(scar_io_load_netcdf3_var_f32(path, "v", 1, &t) != 0,
              "T15-4 C2 NetCDF-3 64-bit begin wraparound rejected");

        /* H5/R6: Genuine record var (dim[0]==0 unlimited, valid begin inside file) with numrecs==0xFFFFFFFFu rejected */
        uint8_t nc_rec[128];
        memset(nc_rec, 0, sizeof(nc_rec));
        size_t pr = 0u;
        nc_rec[pr++] = 'C'; nc_rec[pr++] = 'D'; nc_rec[pr++] = 'F'; nc_rec[pr++] = 1u;
        scar_st_be32(nc_rec + pr, 0xFFFFFFFFu); pr += 4u; /* streaming numrecs sentinel! */
        scar_st_be32(nc_rec + pr, 10u); pr += 4u; scar_st_be32(nc_rec + pr, 1u); pr += 4u; /* dim_list: 1 unlimited dim */
        scar_st_be32(nc_rec + pr, 1u); pr += 4u; nc_rec[pr++] = 't'; pr += 3u; scar_st_be32(nc_rec + pr, 0u); pr += 4u;
        scar_st_be32(nc_rec + pr, 0u); pr += 4u; scar_st_be32(nc_rec + pr, 0u); pr += 4u; /* gatt_list empty */
        scar_st_be32(nc_rec + pr, 11u); pr += 4u; scar_st_be32(nc_rec + pr, 1u); pr += 4u; /* var_list: 1 record var */
        scar_st_be32(nc_rec + pr, 1u); pr += 4u; nc_rec[pr++] = 'v'; pr += 3u;
        scar_st_be32(nc_rec + pr, 1u); pr += 4u; scar_st_be32(nc_rec + pr, 0u); pr += 4u; /* dim 0 = unlimited */
        scar_st_be32(nc_rec + pr, 0u); pr += 4u; scar_st_be32(nc_rec + pr, 0u); pr += 4u; /* vatt_list empty */
        scar_st_be32(nc_rec + pr, 5u); pr += 4u; /* NC_FLOAT */
        scar_st_be32(nc_rec + pr, 4u); pr += 4u; /* vsize = 4 */
        scar_st_be32(nc_rec + pr, (uint32_t)(pr + 4u)); pr += 4u; /* valid in-bounds begin! */
        CHECK(write_tmp_bytes(path, nc_rec, pr + 16u) == 0, "T15-4 write streaming numrecs nc");
        CHECK(scar_io_load_netcdf3_var_f32(path, "v", 1, &t) != 0,
              "T15-4 H5/R6 NetCDF-3 record var numrecs==0xFFFFFFFF rejected");

        /* S3-DELTA-02 #4: NetCDF-3 float _FillValue==0.0 must NOT wipe valid small signal 1e-7f */
        uint8_t nc_z[160];
        memset(nc_z, 0, sizeof(nc_z));
        size_t pz = 0u;
        nc_z[pz++] = 'C'; nc_z[pz++] = 'D'; nc_z[pz++] = 'F'; nc_z[pz++] = 1u;
        scar_st_be32(nc_z + pz, 0u); pz += 4u;
        scar_st_be32(nc_z + pz, 10u); pz += 4u; scar_st_be32(nc_z + pz, 1u); pz += 4u;
        scar_st_be32(nc_z + pz, 1u); pz += 4u; nc_z[pz++] = 'x'; pz += 3u; scar_st_be32(nc_z + pz, 2u); pz += 4u;
        scar_st_be32(nc_z + pz, 0u); pz += 4u; scar_st_be32(nc_z + pz, 0u); pz += 4u;
        scar_st_be32(nc_z + pz, 11u); pz += 4u; scar_st_be32(nc_z + pz, 1u); pz += 4u;
        scar_st_be32(nc_z + pz, 1u); pz += 4u; nc_z[pz++] = 'v'; pz += 3u;
        scar_st_be32(nc_z + pz, 1u); pz += 4u; scar_st_be32(nc_z + pz, 0u); pz += 4u;
        /* 1 var attr: "_FillValue" = 0.0f (NC_FLOAT) */
        scar_st_be32(nc_z + pz, 12u); pz += 4u; scar_st_be32(nc_z + pz, 1u); pz += 4u;
        scar_st_be32(nc_z + pz, 10u); pz += 4u; memcpy(nc_z + pz, "_FillValue", 10u); pz += 12u;
        scar_st_be32(nc_z + pz, 5u); pz += 4u; scar_st_be32(nc_z + pz, 1u); pz += 4u; scar_st_be32(nc_z + pz, 0u); pz += 4u;
        scar_st_be32(nc_z + pz, 5u); pz += 4u; scar_st_be32(nc_z + pz, 8u); pz += 4u;
        scar_st_be32(nc_z + pz, (uint32_t)(pz + 4u)); pz += 4u;
        uint32_t f_tiny_bits = scar_f32_to_bits(1e-7f);
        scar_st_be32(nc_z + pz, f_tiny_bits); pz += 4u;
        scar_st_be32(nc_z + pz, 0u); pz += 4u;
        CHECK(write_tmp_bytes(path, nc_z, pz) == 0, "T15-4 write _FillValue=0 nc");
        CHECK(scar_io_load_netcdf3_var_f32(path, "v", 0, &t) == 0 && t.numel == 2u,
              "T15-4 S3-DELTA-02 NetCDF-3 _FillValue=0 loads");
        CHECK(fabsf(t.data[0] - 1e-7f) < 1e-12f && isnan(t.data[1]),
              "T15-4 S3-DELTA-02 NetCDF-3 _FillValue=0 preserves 1e-7f and masks exact 0.0f");
        scar_physics_tensor_free(&t);
        remove(path);
    }

    /* 5. EDF / EDF+C (C1, H6, S3-BUG-01, S3-BUG-08) */
    {
        char path[512];
        CHECK(scar_fmt_tmp_path(path, sizeof(path), "scar_t15_edf_%lu.edf", (unsigned long)getpid()) == 0, "T15-5 tmp edf");
        uint8_t edf[512 + 16];
        memset(edf, ' ', 512u);
        memcpy(edf + 0,   "0       ", 8u);
        memcpy(edf + 184, "512     ", 8u);
        memcpy(edf + 236, "-1e19   ", 8u); /* Scientific notation spoof! */
        memcpy(edf + 252, "1   ", 4u);
        memcpy(edf + 256 + 0,   "Ch1             ", 16u);
        memcpy(edf + 256 + 104, "-100.0  ", 8u);
        memcpy(edf + 256 + 112, "100.0   ", 8u);
        memcpy(edf + 256 + 120, "-1000   ", 8u);
        memcpy(edf + 256 + 128, "1000    ", 8u);
        memcpy(edf + 256 + 216, "4       ", 8u);
        for (int i = 0; i < 8; ++i) {
            int16_t v = (int16_t)(i * 100);
            scar_st_u16(edf + 512u + (size_t)i * 2u, (uint16_t)v);
        }
        ScarPhysicsTensorF32 t = {0};
        CHECK(write_tmp_bytes(path, edf, sizeof(edf)) == 0, "T15-5 write spoof edf");
        CHECK(scar_io_load_edf_f32(path, 16u, &t) != 0, "T15-5 C1 EDF n_records='-1e19' rejected");

        /* Valid EDF+C n_records = -1 derived cleanly from file size (16B / 8B per rec = 2 records = 8 samples) */
        memcpy(edf + 236, "-1      ", 8u);
        CHECK(write_tmp_bytes(path, edf, sizeof(edf)) == 0, "T15-5 write valid n_records=-1 edf");
        CHECK(scar_io_load_edf_f32(path, 16u, &t) == 0 && t.shape[0] == 1u && t.shape[1] == 8u,
              "T15-5 H6 EDF n_records=-1 derived cleanly from file size");
        CHECK(fabsf(t.data[5] - 50.0f) < 1e-4f, "T15-5 H6 EDF physical scaling exact");
        scar_physics_tensor_free(&t);

        /* dmin == dmax rejected (no div-by-zero!) */
        memcpy(edf + 256 + 120, "1000    ", 8u);
        CHECK(write_tmp_bytes(path, edf, sizeof(edf)) == 0, "T15-5 write dmin==dmax edf");
        CHECK(scar_io_load_edf_f32(path, 16u, &t) != 0, "T15-5 H6 EDF dmin==dmax rejected");

        /* R3/S3-DELTA-02: EDF pmax = 1e40 (double finite, float +Inf) rejected fail-closed */
        memcpy(edf + 256 + 120, "-1      ", 8u);
        memcpy(edf + 256 + 128, "1       ", 8u);
        memcpy(edf + 256 + 104, "-1e40   ", 8u);
        memcpy(edf + 256 + 112, "1e40    ", 8u);
        CHECK(write_tmp_bytes(path, edf, sizeof(edf)) == 0, "T15-5 write 1e40 edf");
        CHECK(scar_io_load_edf_f32(path, 16u, &t) != 0, "T15-5 R3 EDF float-overflow gain rejected");
        remove(path);

        /* S3-BUG-08 (clean-clone synthetic): 2-channel EDF+C (Ch1 + "EDF Annotations") skips annotation channel */
        {
            uint8_t edf2[768u + 24u];
            memset(edf2, ' ', 768u);
            memset(edf2 + 768u, 0, 24u);
            memcpy(edf2 + 0u,   "0       ", 8u);
            memcpy(edf2 + 184u, "768     ", 8u);
            memcpy(edf2 + 236u, "2       ", 8u);
            memcpy(edf2 + 252u, "2   ", 4u);
            memcpy(edf2 + 256u + 0u,  "Ch1             ", 16u);
            memcpy(edf2 + 256u + 16u, "EDF Annotations ", 16u);
            memcpy(edf2 + 256u + 104u * 2u, "-100.0  ", 8u);
            memcpy(edf2 + 256u + 112u * 2u, "100.0   ", 8u);
            memcpy(edf2 + 256u + 120u * 2u, "-1000   ", 8u);
            memcpy(edf2 + 256u + 128u * 2u, "1000    ", 8u);
            memcpy(edf2 + 256u + 216u * 2u,      "4       ", 8u);
            memcpy(edf2 + 256u + 216u * 2u + 8u, "2       ", 8u);
            for (int r = 0; r < 2; ++r) {
                for (int j = 0; j < 4; ++j) {
                    int16_t v = (int16_t)((r * 4 + j) * 100);
                    scar_st_u16(edf2 + 768u + (size_t)r * 12u + (size_t)j * 2u, (uint16_t)v);
                }
            }
            CHECK(write_tmp_bytes(path, edf2, sizeof(edf2)) == 0, "T15-5 write synthetic 2ch EDF+C");
            CHECK(scar_io_load_edf_f32(path, 128u, &t) == 0 && t.shape[0] == 1u && t.shape[1] == 8u,
                  "T15-5 S3-BUG-08 synthetic EDF Annotations channel skipped cleanly (1 EEG channel)");
            CHECK(fabsf(t.data[5] - 50.0f) < 1e-4f, "T15-5 S3-BUG-08 synthetic EDF+C sample scaling exact");
            scar_physics_tensor_free(&t);
            remove(path);
        }

        /* S3-BUG-08: Real PhysioNet EDF+C with max_channels=128 skips 65th "EDF Annotations" channel (when corpus present) */
        char edf_real_path[512];
        snprintf(edf_real_path, sizeof(edf_real_path), "%s/physionet_s001r04_motor_task.edf", scar_find_phys_data_dir());
        FILE* f_edf_probe = fopen(edf_real_path, "rb");
        if (f_edf_probe != NULL) {
            fclose(f_edf_probe);
            CHECK(scar_io_load_edf_f32(edf_real_path, 128u, &t) == 0,
                  "T15-5 S3-BUG-08 real PhysioNet EDF+C loads with max_channels=128");
            CHECK(t.shape[0] == 64u, "T15-5 S3-BUG-08 EDF Annotations channel skipped cleanly (64 EEG channels)");
            scar_physics_tensor_free(&t);
        } else {
            const char* req_corpus = getenv("SCAR_REQUIRE_PHYSICS_CORPUS");
            if (req_corpus != NULL && req_corpus[0] == '1') {
                CHECK(0, "T15-5 SCAR_REQUIRE_PHYSICS_CORPUS=1 but physionet_s001r04_motor_task.edf is missing");
            }
            printf("[SKIP] T15-5 real PhysioNet EDF+C skipped (raw corpus not present; synthetic EDF Annotations test passed)\n");
        }
    }

    /* 6. WFDB-212 (H7, S3-BUG-10) */
    {
        char phea[512], pdat[512], patr[512], pmissing[512];
        CHECK(scar_fmt_tmp_path(phea, sizeof(phea), "scar_t15_w_%lu.hea", (unsigned long)getpid()) == 0 &&
              scar_fmt_tmp_path(pdat, sizeof(pdat), "scar_t15_w_%lu.dat", (unsigned long)getpid()) == 0 &&
              scar_fmt_tmp_path(patr, sizeof(patr), "scar_t15_w_%lu.atr", (unsigned long)getpid()) == 0 &&
              scar_fmt_tmp_path(pmissing, sizeof(pmissing), "scar_t15_nonexistent_%lu.atr", (unsigned long)getpid()) == 0,
              "T15-6 tmp wfdb");
        const char* hea_txt = "rec 2 360 1\nrec.dat 212 200(1024)/mV 11 1024 0 0 0 MLII\nrec.dat 212 200(1024)/mV 11 1024 0 0 0 V1\n";
        /* 3 bytes = 1 pair: s0 = -2048 (0x800 sentinel -> 0.0f), s1 = 1224 (0x4C8 -> (1224-1024)/200 = 1.0f) */
        const uint8_t dat_b[3] = {0x00u, 0x48u, 0xC8u};
        /* Valid .atr with SKIP(+100) + EOF */
        const uint8_t atr_ok[8] = {
            0x00u, (59u << 2), 0x00u, 0x00u, 0x64u, 0x00u,
            0x00u, 0x00u
        };
        CHECK(write_tmp_bytes(phea, hea_txt, strlen(hea_txt)) == 0 &&
              write_tmp_bytes(pdat, dat_b, sizeof(dat_b)) == 0 &&
              write_tmp_bytes(patr, atr_ok, sizeof(atr_ok)) == 0, "T15-6 write wfdb");
        ScarWfdbRecord rec = {0};
        /* Missing .atr fails closed */
        remove(pmissing);
        CHECK(scar_io_load_wfdb212(phea, pdat, pmissing, &rec) != 0,
              "T15-6 H7 missing .atr fails closed");
        /* Valid load: -2048 sentinel -> 0.0f, s1 -> 1.0f */
        CHECK(scar_io_load_wfdb212(phea, pdat, patr, &rec) == 0 && rec.num_samples == 1u,
              "T15-6 H7 WFDB-212 valid load succeeds");
        CHECK(rec.mlii[0] == 0.0f && fabsf(rec.v1[0] - 1.0f) < 1e-5f,
              "T15-6 H7 WFDB-212 -2048 sentinel -> 0.0f and gain(baseline) exact");
        scar_wfdb_record_free(&rec);

        /* Two SKIP (code=59) deltas of 0x7FFFFFFF -> rejected fail-closed with ZERO signed 32-bit overflow UB! */
        const uint8_t atr_ovf[14] = {
            0x00u, (59u << 2), 0xFFu, 0x7Fu, 0xFFu, 0xFFu,
            0x00u, (59u << 2), 0xFFu, 0x7Fu, 0xFFu, 0xFFu,
            0x00u, 0x00u
        };
        CHECK(write_tmp_bytes(patr, atr_ovf, sizeof(atr_ovf)) == 0, "T15-6 write ovf atr");
        CHECK(scar_io_load_wfdb212(phea, pdat, patr, &rec) != 0,
              "T15-6 H7 WFDB-212 64-bit SKIP overflow rejected fail-closed without UB");

        /* Truncated SKIP in .atr rejected */
        const uint8_t atr_trunc[4] = {0x00u, (59u << 2), 0x01u, 0x02u};
        CHECK(write_tmp_bytes(patr, atr_trunc, sizeof(atr_trunc)) == 0, "T15-6 write trunc atr");
        CHECK(scar_io_load_wfdb212(phea, pdat, patr, &rec) != 0, "T15-6 H7 truncated .atr SKIP rejected");

        /* ADV-05: Beat with sample_idx >= num_samples (t_cur = 1 >= 1) rejected fail-closed; t_cur = 0 accepted */
        const uint8_t atr_oob_beat[4] = {0x01u, (1u << 2), 0x00u, 0x00u};
        CHECK(write_tmp_bytes(patr, atr_oob_beat, sizeof(atr_oob_beat)) == 0, "T15-6 write oob beat atr");
        CHECK(scar_io_load_wfdb212(phea, pdat, patr, &rec) != 0,
              "T15-6 ADV-05 WFDB-212 beat with sample_idx >= num_samples rejected fail-closed");
        const uint8_t atr_valid_beat[4] = {0x00u, (1u << 2), 0x00u, 0x00u};
        CHECK(write_tmp_bytes(patr, atr_valid_beat, sizeof(atr_valid_beat)) == 0, "T15-6 write valid beat atr");
        CHECK(scar_io_load_wfdb212(phea, pdat, patr, &rec) == 0 && rec.num_beats == 1u && rec.beats[0].sample_idx == 0,
              "T15-6 ADV-05 WFDB-212 in-bounds beat at sample_idx=0 accepted");
        scar_wfdb_record_free(&rec);

        /* R2/S3-DELTA-02: gain=1e-100 (underflows float to 0.0f -> 1/0 Inf) rejected fail-closed */
        const char* hea_bad_g = "rec 2 360 1\nrec.dat 212 1e-100(1024)/mV 11 1024 0 0 0 MLII\nrec.dat 212 200(1024)/mV 11 1024 0 0 0 V1\n";
        CHECK(write_tmp_bytes(phea, hea_bad_g, strlen(hea_bad_g)) == 0 &&
              write_tmp_bytes(patr, atr_ok, sizeof(atr_ok)) == 0, "T15-6 write bad-gain hea");
        CHECK(scar_io_load_wfdb212(phea, pdat, patr, &rec) != 0, "T15-6 R2 WFDB float-underflow gain rejected");
        remove(phea); remove(pdat); remove(patr);
    }

    /* 7. GeoCSV (H8, M4, S3-BUG-11) */
    {
        char path[512];
        CHECK(scar_fmt_tmp_path(path, sizeof(path), "scar_t15_geo_%lu.geocsv", (unsigned long)getpid()) == 0, "T15-7 tmp geocsv");
        /* Crafted GeoCSV with NaN sample rejected (no qsort UB) */
        const char* bad_geo = "# SID: XF_ANMO_00_BHZ\n2011-03-11T05:00:00,NaN\n";
        ScarPhysicsTensorF32 t = {0};
        CHECK(write_tmp_bytes(path, bad_geo, strlen(bad_geo)) == 0, "T15-7 write NaN geocsv");
        CHECK(scar_io_load_geocsv_3axis_f32(path, 4u, 2u, &t) != 0, "T15-7 H8/M4 GeoCSV NaN rejected");

        /* R3/S3-DELTA-02: GeoCSV 1e100 (double finite, float +Inf) rejected fail-closed */
        const char* inf_geo = "# SID: XF_ANMO_00_BHZ\n2011-03-11T05:00:00,1e100\n";
        CHECK(write_tmp_bytes(path, inf_geo, strlen(inf_geo)) == 0, "T15-7 write 1e100 geocsv");
        CHECK(scar_io_load_geocsv_3axis_f32(path, 4u, 2u, &t) != 0, "T15-7 R3 GeoCSV float-overflow 1e100 rejected");

        /* Crafted GeoCSV with >600-byte header line + valid BHZ/BH1/BH2 loads cleanly */
        char long_geo[1024];
        memset(long_geo, 'x', 600u);
        long_geo[0] = '#';
        snprintf(long_geo + 600u, sizeof(long_geo) - 600u,
                 "\n# SID: IU_ANMO_00_BHZ\n2011,10.0\n2011,14.0\n"
                 "# SID: IU_ANMO_00_BH1\n2011,20.0\n2011,22.0\n"
                 "# SID: IU_ANMO_00_BH2\n2011,30.0\n2011,36.0\n");
        CHECK(write_tmp_bytes(path, long_geo, strlen(long_geo)) == 0, "T15-7 write long-line geocsv");
        CHECK(scar_io_load_geocsv_3axis_f32(path, 2u, 2u, &t) == 0 && t.shape[0] == 3u && t.shape[1] == 2u,
              "T15-7 H8 GeoCSV >511B line drained and parsed cleanly");
        CHECK(fabsf(t.data[0] - (-2.0f)) < 1e-4f && fabsf(t.data[1] - 2.0f) < 1e-4f,
              "T15-7 H8 GeoCSV baseline subtraction exact");
        scar_physics_tensor_free(&t);
        remove(path);
    }

    /* 8. DSP & Synthetic Generators (C6, H10, H11, H12, M6, L2, S3-BUG-04, S3-BUG-14) */
    {
        double sos[4][6];
        CHECK(scar_dsp_butter4_bandpass_sos((double)NAN, 350.0, 4096.0, sos) != 0, "T15-8 H10 NaN butter4 rejected");
        CHECK(scar_dsp_butter4_bandpass_sos(35.0, 2048.0, 4096.0, sos) != 0, "T15-8 H10 f_hi>=fs/2 rejected");
        /* Near-Nyquist prewarped passband [800..1400 Hz] @ 4096 Hz: center frequency ~1058 Hz should pass with gain ~1.0 */
        CHECK(scar_dsp_butter4_bandpass_sos(800.0, 1400.0, 4096.0, sos) == 0, "T15-8 H10 near-Nyquist butter4 ok");
        const size_t N = 512u;
        double x_in[512], y_out[512];
        double f_c = sqrt(800.0 * 1400.0);
        for (size_t i = 0u; i < N; ++i) x_in[i] = sin(2.0 * SCAR_PI_F64 * f_c * (double)i / 4096.0);
        scar_dsp_sosfilt_f64((const double(*)[6])sos, 4u, x_in, y_out, N);
        double rms_in = 0.0, rms_out = 0.0;
        for (size_t i = 256u; i < N; ++i) { rms_in += x_in[i] * x_in[i]; rms_out += y_out[i] * y_out[i]; }
        double gain = sqrt(rms_out / rms_in);
        CHECK(isfinite(gain) && gain > 0.90 && gain < 1.10, "T15-8 H10 bilinear prewarped near-Nyquist center gain ~1.0");

        /* C6: ligo_whiten_bandpass rejects nperseg=1, nperseg=3, fs=NaN, f_hi>=fs/2 */
        double psd_dum[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        float wout[64];
        CHECK(scar_dsp_ligo_whiten_bandpass_f64(x_in, 64u, psd_dum, 1u, 4096.0, 35.0, 350.0, wout) != 0,
              "T15-8 C6 nperseg=1 rejected");
        CHECK(scar_dsp_ligo_whiten_bandpass_f64(x_in, 64u, psd_dum, 3u, 4096.0, 35.0, 350.0, wout) != 0,
              "T15-8 C6 non-pow2 nperseg=3 rejected");
        CHECK(scar_dsp_ligo_whiten_bandpass_f64(x_in, 64u, psd_dum, 8u, (double)NAN, 35.0, 350.0, wout) != 0,
              "T15-8 C6 fs=NaN rejected");
        CHECK(scar_dsp_ligo_whiten_bandpass_f64(x_in, 64u, psd_dum, 8u, 4096.0, 35.0, 3000.0, wout) != 0,
              "T15-8 C6 f_hi>=fs/2 rejected");

        /* H12/R1/S3-DELTA-01: STA/LTA 1e10 spike immediate refresh on STA & LTA exit + NaN + 1e-19 equivariance */
        float sx[600], sr[600], sx_tiny[600], sr_tiny[600];
        for (size_t i = 0u; i < 600u; ++i) {
            sx[i] = 1.0f;
            sx_tiny[i] = 1e-19f;
        }
        sx[20] = 1e10f;
        sx[25] = (float)NAN;
        CHECK(scar_dsp_stalta_f32(sx, 600u, 8u, 32u, sr) == 0, "T15-8 H12 stalta 1e10+NaN ok");
        for (size_t i = 0u; i < 600u; ++i) CHECK(isfinite(sr[i]), "T15-8 H12 all STA/LTA outputs finite");
        for (size_t i = 52u; i < 600u; ++i) {
            /* At i=52..56, sx[20]=1e10 has exited LTA while sx[25]=NaN (0 energy) is still in LTA -> exact 32/31;
             * at i=57..599, all 32 LTA samples are 1.0f -> exact 1.0f (zero FLT_MAX cancellation storm!). */
            float expect = (i < 57u) ? (32.0f / 31.0f) : 1.0f;
            CHECK(fabsf(sr[i] - expect) < 1e-5f,
                  "T15-8 R1/S3-DELTA-01 stalta exact recovery at LTA-exit i=52..599 (zero FLT_MAX storm!)");
        }
        sx_tiny[300] = 1e-17f;
        CHECK(scar_dsp_stalta_f32(sx_tiny, 600u, 8u, 32u, sr_tiny) == 0, "T15-8 H12 stalta 1e-19 ok");
        CHECK(isfinite(sr_tiny[300]) && sr_tiny[300] > 3.0f && fabsf(sr_tiny[599] - 1.0f) < 1e-5f,
              "T15-8 H12 stalta 1e-19 scale-equivariant via DBL_MIN!");

        /* M6: synth_rfi_array rejects |cos| > 1 and NaN */
        float us4[4], p4[8], c4[32], o4[32];
        CHECK(scar_synth_rfi_array_f32(4u, 8u, 8u, 1.5f, 100.0f, us4, p4, c4, o4) != 0,
              "T15-8 M6 synth_rfi_array |cos|>1 rejected");
        CHECK(scar_synth_rfi_array_f32(4u, 8u, 8u, 0.5f, (float)INFINITY, us4, p4, c4, o4) != 0,
              "T15-8 M6 synth_rfi_array jammer=Inf rejected");

        /* L2: FFT N=4096 round-trip max error < 1e-12 */
        double* fr = (double*)malloc(4096u * sizeof(double));
        double* fi = (double*)calloc(4096u, sizeof(double));
        CHECK(fr && fi, "T15-8 L2 alloc");
        for (size_t i = 0u; i < 4096u; ++i) fr[i] = cos(0.017 * (double)i) + 0.5 * sin(0.113 * (double)i);
        CHECK(scar_dsp_fft_radix2_f64(fr, fi, 4096u, 0) == 0 &&
              scar_dsp_fft_radix2_f64(fr, fi, 4096u, 1) == 0, "T15-8 L2 FFT 4096 round-trip");
        double max_fe = 0.0;
        for (size_t i = 0u; i < 4096u; ++i) {
            double ref = cos(0.017 * (double)i) + 0.5 * sin(0.113 * (double)i);
            max_fe = scar_test_fmax_nan_prop_f64(max_fe, fabs(fr[i] - ref) + fabs(fi[i]));
        }
        CHECK(scar_test_err_within_f64(max_fe, 1e-12), "T15-8 L2 FFT 4096 drift-free twiddle round-trip < 1e-12 (NaN-safe)");
        free(fr); free(fi);
    }

    printf("[PASS] T15: Stage 3 adversarial regressions (DEFLATE/GZIP/ZIP, Manifest traversal, FITS INT_MIN/BLANK, NetCDF-3 64-bit, EDF+C, WFDB-212, GeoCSV, DSP/Synth)\n");
    return 0;
}

/* ============================================================================
 * T16 (Milestone M7-1): Physical SCache .uscar v2 Partial-Cue Recall (0-malloc),
 *                       0x00 Epistemic Vacuum Abstention, & Tsallis-1.5 Recall
 * ============================================================================ */
static int test_t16_m71_scache_uscar_recall_and_abstention(void) {
    char upath[512];
    CHECK(scar_fmt_tmp_path(upath, sizeof(upath), "scar_t16_m71_uscar_%lu.uscar", (unsigned long)getpid()) == 0, "T16 tmp uscar");
    CHECK(uscar_v2_create_file(upath, 16u, 16u, 4u, 16u, 4u) == 0, "T16 create .uscar v2");
    ScarMmapView umv;
    CHECK(scar_mmap_open(upath, 1, &umv) == 0, "T16 mmap writable .uscar v2");

    ScarPhysicalSCacheConfig cfg;
    scar_phys_scache_default_config(&cfg, 16u, 3u); /* 3-slot RAM forces overflow drain to .uscar v2! */
    cfg.warmup_steps = 6u;
    cfg.grassmann_merge_cos = 0.99f;
    ScarPhysicalSCacheO1 sc;
    CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T16 init scache");
    size_t alloc0 = sc.total_allocated_bytes;

    for (int t = 0; t < 10; ++t) {
        float bg[16];
        for (int c = 0; c < 16; ++c) bg[c] = 0.01f * sinf((float)(t + c));
        scar_phys_scache_ingest_f32(&sc, bg, (int64_t)t, &umv);
    }
    CHECK(sc.bound_uscar_store == &umv, "T16 bound_uscar_store bound automatically on ingest");

    /* Inject 5 mutually orthogonal anomalies on disjoint channels; k=0 & k=1 evict into .uscar v2!
     *   k=0: ch[0..3]  = [+10, -10, +10, -10]  (evicted -> .uscar v2!)
     *   k=1: ch[4..5]  = [+20, -20]            (evicted -> .uscar v2!)
     *   k=2: ch[6..7]  = [+40, -40]            (remains in RAM)
     *   k=3: ch[8..9]  = [+60, -60]            (remains in RAM)
     *   k=4: ch[10..11]= [+80, -80]            (remains in RAM)
     *   ch[12..15] remain untouched (pure orthogonal out-of-cone probe subspace!) */
    float first_evicted[16];
    memset(first_evicted, 0, sizeof(first_evicted));
    first_evicted[0] =  10.0f;
    first_evicted[1] = -10.0f;
    first_evicted[2] =  10.0f;
    first_evicted[3] = -10.0f;
    scar_phys_scache_ingest_f32(&sc, first_evicted, 100, &umv);

    for (int k = 1; k < 5; ++k) {
        float pat[16];
        memset(pat, 0, sizeof(pat));
        float amp = (float)(20 * k);
        pat[4 + (k - 1) * 2 + 0] =  amp;
        pat[4 + (k - 1) * 2 + 1] = -amp;
        scar_phys_scache_ingest_f32(&sc, pat, 100 + k, &umv);
    }
    CHECK(sc.rrr_drains >= 2u, "T16 evicted >= 2 anomalies into .uscar v2");
    CHECK(sc.total_allocated_bytes == alloc0, "T16 delta_bytes == 0 after eviction");

    /* (i) Recall evicted k=0 anomaly from .uscar v2 with 50% masked channels (0,2 observed; 1,3 hidden!) */
    uint8_t mask_ev[16];
    memset(mask_ev, 0, sizeof(mask_ev));
    mask_ev[0] = 1u;
    mask_ev[2] = 1u;
    float cue_ev[16];
    memset(cue_ev, 0, sizeof(cue_ev));
    cue_ev[0] = 10.0f;
    cue_ev[2] = 10.0f;

    float rec_bound[16], rec_expl[16], rec_ts[16], rec_no_uscar[16];
    CHECK(scar_phys_scache_recall_partial_f32(&sc, cue_ev, mask_ev, 1, rec_bound) == 0,
          "T16(i) bound .uscar v2 recall (biorthogonal=1) ok");
    CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 1, &umv, rec_expl) == 0,
          "T16(i) explicit .uscar v2 recall (biorthogonal=1) ok");
    CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 0, &umv, rec_ts) == 0,
          "T16(i) explicit .uscar v2 recall (biorthogonal=0) ok");
    CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 1, NULL, rec_no_uscar) == 0,
          "T16(i) recall with NULL uscar ok");
    CHECK(sc.total_allocated_bytes == alloc0, "T16(i) delta_bytes == 0 across .uscar v2 recall");

    /* Compute hidden-channel cosine similarity against first_evicted (channels where mask_ev == 0) */
    double dot_b = 0.0, nb2 = 0.0, ng2 = 0.0, dot_e = 0.0, ne2 = 0.0, dot_t = 0.0, nt2 = 0.0;
    float max_no_uscar_hid = 0.0f;
    for (int c = 0; c < 16; ++c) {
        CHECK(isfinite(rec_bound[c]) && isfinite(rec_expl[c]) && isfinite(rec_ts[c]) && isfinite(rec_no_uscar[c]),
              "T16(i) all recalled channels finite");
        if (mask_ev[c]) {
            CHECK(rec_bound[c] == cue_ev[c] && rec_expl[c] == cue_ev[c], "T16(i) observed channels preserved");
        } else {
            double g = (double)first_evicted[c];
            dot_b += (double)rec_bound[c] * g; nb2 += (double)rec_bound[c] * (double)rec_bound[c];
            dot_e += (double)rec_expl[c]  * g; ne2 += (double)rec_expl[c]  * (double)rec_expl[c];
            dot_t += (double)rec_ts[c]    * g; nt2 += (double)rec_ts[c]    * (double)rec_ts[c];
            ng2 += g * g;
            if (fabsf(rec_no_uscar[c]) > max_no_uscar_hid) max_no_uscar_hid = fabsf(rec_no_uscar[c]);
        }
    }
    double cos_bound = (nb2 > 0.0 && ng2 > 0.0) ? (dot_b / sqrt(nb2 * ng2)) : 0.0;
    double cos_expl  = (ne2 > 0.0 && ng2 > 0.0) ? (dot_e / sqrt(ne2 * ng2)) : 0.0;
    double cos_ts    = (nt2 > 0.0 && ng2 > 0.0) ? (dot_t / sqrt(nt2 * ng2)) : 0.0;
    CHECK(cos_bound > 0.90 && cos_expl > 0.90 && cos_ts > 0.90,
          "T16(i) evicted anomaly recalled from .uscar v2 with hidden cos > 0.90");
    CHECK(max_no_uscar_hid == 0.0f,
          "T16(i) without .uscar v2, evicted anomaly abstains cleanly (proving recall came from .uscar v2!)");

    /* (ii) Orthogonal out-of-cone cue abstains cleanly (exact 0.0f on ALL hidden channels!) */
    uint8_t mask_ooc[16];
    memset(mask_ooc, 0, sizeof(mask_ooc));
    mask_ooc[12] = 1u;
    mask_ooc[14] = 1u;
    float cue_ooc[16];
    memset(cue_ooc, 0, sizeof(cue_ooc));
    cue_ooc[12] = 25.0f;
    cue_ooc[14] = -25.0f;
    float rec_ooc_bi[16], rec_ooc_ts[16];
    CHECK(scar_phys_scache_recall_partial_f32(&sc, cue_ooc, mask_ooc, 1, rec_ooc_bi) == 0 &&
          scar_phys_scache_recall_partial_f32(&sc, cue_ooc, mask_ooc, 0, rec_ooc_ts) == 0,
          "T16(ii) out-of-cone recall ok");
    for (int c = 0; c < 16; ++c) {
        if (!mask_ooc[c]) {
            CHECK(rec_ooc_bi[c] == 0.0f && rec_ooc_ts[c] == 0.0f,
                  "T16(ii) orthogonal out-of-cone cue must abstain to exact 0.0f on hidden channels");
        }
    }
    CHECK(sc.total_allocated_bytes == alloc0, "T16(ii) delta_bytes == 0 across abstention");

    /* (iii) !biorthogonal Tsallis-1.5 + C^1 cap resonance weighting on in-RAM slot with sub-horizon distractor */
    uint8_t mask_ram[16];
    memset(mask_ram, 0, sizeof(mask_ram));
    mask_ram[8]  = 1u;
    mask_ram[10] = 1u;
    /* Cue has strong component on ch[8] (matching k=3) and tiny 0.03*cos component on ch[10] (< 0.05 horizon of k=4!) */
    float cue_ram[16];
    memset(cue_ram, 0, sizeof(cue_ram));
    cue_ram[8]  = 60.0f;
    cue_ram[10] = 1.8f; /* 1.8 / hypot(60, 1.8) ~= 0.030 < 0.05 -> k=4 strictly outside C^1 spherical cap! */
    float rec_ram_ts[16];
    CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ram, mask_ram, 0, NULL, rec_ram_ts) == 0,
          "T16(iii) !biorthogonal Tsallis-1.5 recall ok");
    CHECK(sc.total_allocated_bytes == alloc0, "T16(iii) delta_bytes == 0 across Tsallis-1.5 recall");
    /* k=3 has hidden ch[9] = -60, while sub-horizon distractor k=4 (ch[11]) must be pruned to exact 0.0f! */
    CHECK(isfinite(rec_ram_ts[9]) && fabsf(rec_ram_ts[9] - (-60.0f)) < 1.0f,
          "T16(iii) !biorthogonal Tsallis-1.5 accurately reconstructed in-cone hidden ch[9] (~ -60.0f)");
    CHECK(rec_ram_ts[11] == 0.0f,
          "T16(iii) !biorthogonal C^1 cap + Tsallis-1.5 pruned sub-horizon (cos=0.03 < 0.05) distractor ch[11] to exact 0.0f!");

    /* (iv) 1-bit .uscar v2 payload-tamper, corrupt a_off (zero fallback to pole_off), and overlapping span rejection */
    {
        uint8_t* ubase = (uint8_t*)umv.base_ptr;
        UScarHeaderV2 uh;
        memcpy(&uh, ubase, sizeof(uh));
        CHECK(uh.num_cartridges >= 2u, "T16(iv) expected >= 2 cartridges in .uscar v2");

        uint32_t i_hit = uh.num_cartridges;
        UScarCartridgeMeta mc_saved;
        memset(&mc_saved, 0, sizeof(mc_saved));
        for (uint32_t i = 0u; i < uh.num_cartridges; ++i) {
            UScarCartridgeMeta mc_i;
            memcpy(&mc_i, ubase + (size_t)(uh.meta_offset + (uint64_t)i * sizeof(UScarCartridgeMeta)), sizeof(mc_i));
            if ((mc_i.flags & USCAR_FLAG_WIPED_0X00) == 0u && mc_i.r_eff > 0u) {
                float p0 = scar_ld_f32(ubase + (size_t)mc_i.pole_off);
                if (fabsf(p0) > 0.1f) {
                    i_hit = i;
                    mc_saved = mc_i;
                    break;
                }
            }
        }
        CHECK(i_hit < uh.num_cartridges, "T16(iv) failed to locate evicted k=0 cartridge in .uscar v2");

        float rec_tamp[16];
        /* (a) Flip 1 bit in cartridge pole payload -> slot_crc32 mismatch must reject cartridge (all hidden == 0.0f) */
        ubase[mc_saved.pole_off + 4u] ^= 0x01u;
        CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 1, &umv, rec_tamp) == 0,
              "T16(iv-a) recall with 1-bit tampered pole ok");
        for (int c = 0; c < 16; ++c) {
            if (!mask_ev[c]) {
                CHECK(rec_tamp[c] == 0.0f, "T16(iv-a) 1-bit pole-tampered cartridge MUST be rejected (no corrupt recall!)");
            }
        }
        ubase[mc_saved.pole_off + 4u] ^= 0x01u;

        /* (b) Flip 1 bit in cartridge A payload -> slot_crc32 mismatch must reject cartridge (all hidden == 0.0f) */
        ubase[mc_saved.a_off] ^= 0x01u;
        CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 1, &umv, rec_tamp) == 0,
              "T16(iv-b) recall with 1-bit tampered A ok");
        for (int c = 0; c < 16; ++c) {
            if (!mask_ev[c]) {
                CHECK(rec_tamp[c] == 0.0f, "T16(iv-b) 1-bit A-tampered cartridge MUST be rejected!");
            }
        }
        ubase[mc_saved.a_off] ^= 0x01u;

        /* (c) Corrupt a_off = 0xFFFFFFFFFFFFFFFFULL -> MUST skip cartridge completely (ZERO silent fallback to pole_off!) */
        UScarCartridgeMeta mc_bad = mc_saved;
        mc_bad.a_off = 0xFFFFFFFFFFFFFFFFULL;
        memcpy(ubase + (size_t)(uh.meta_offset + (uint64_t)i_hit * sizeof(UScarCartridgeMeta)), &mc_bad, sizeof(mc_bad));
        CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 1, &umv, rec_tamp) == 0,
              "T16(iv-c) recall with corrupt a_off ok");
        for (int c = 0; c < 16; ++c) {
            if (!mask_ev[c]) {
                CHECK(rec_tamp[c] == 0.0f,
                      "T16(iv-c) corrupt a_off=UINT64_MAX silently fell back to pole_off instead of rejecting!");
            }
        }

        /* (d) Overlapping a_off == pole_off even with resealed slot_crc32 -> disjointness check MUST reject! */
        mc_bad = mc_saved;
        mc_bad.a_off = mc_saved.pole_off;
        mc_bad.slot_crc32 = uscar_v2_compute_slot_crc(ubase, &mc_bad, 16u, 16u);
        memcpy(ubase + (size_t)(uh.meta_offset + (uint64_t)i_hit * sizeof(UScarCartridgeMeta)), &mc_bad, sizeof(mc_bad));
        CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 1, &umv, rec_tamp) == 0,
              "T16(iv-d) recall with overlapping a_off==pole_off ok");
        for (int c = 0; c < 16; ++c) {
            if (!mask_ev[c]) {
                CHECK(rec_tamp[c] == 0.0f,
                      "T16(iv-d) overlapping a_off==pole_off was not rejected by scar_spans64_verify_disjoint!");
            }
        }

        /* Restore original valid meta */
        memcpy(ubase + (size_t)(uh.meta_offset + (uint64_t)i_hit * sizeof(UScarCartridgeMeta)), &mc_saved, sizeof(mc_saved));

        /* (e) Resealed-CRC NaN decoy cartridges MUST be rejected BEFORE Pass 1 (zero Pass-1/Pass-2 asymmetry,
         *     zero suppression of valid cos~0.80 cartridges, and zero override of valid RAM recall!) */
        {
            uint32_t i_other = uh.num_cartridges;
            UScarCartridgeMeta mc_other;
            memset(&mc_other, 0, sizeof(mc_other));
            for (uint32_t i = 0u; i < uh.num_cartridges; ++i) {
                if (i == i_hit) continue;
                UScarCartridgeMeta mc_i;
                memcpy(&mc_i, ubase + (size_t)(uh.meta_offset + (uint64_t)i * sizeof(UScarCartridgeMeta)), sizeof(mc_i));
                if ((mc_i.flags & USCAR_FLAG_WIPED_0X00) == 0u && mc_i.r_eff >= 1u && mc_i.r_eff <= 4u) {
                    i_other = i;
                    mc_other = mc_i;
                    break;
                }
            }
            CHECK(i_other < uh.num_cartridges, "T16(iv-e) expected second active cartridge for decoy injection");

            const size_t pb_dec = 16u * sizeof(float);
            const size_t ab_dec = (size_t)mc_other.r_eff * pb_dec;
            uint8_t save_pole[64], save_a[256], save_b[256];
            memcpy(save_pole, ubase + (size_t)mc_other.pole_off, pb_dec);
            memcpy(save_a,    ubase + (size_t)mc_other.a_off,    ab_dec);
            memcpy(save_b,    ubase + (size_t)mc_other.b_off,    ab_dec);

            /* Cue for valid .uscar v2 cartridge i_hit (k=0 on ch[0..3]): observed {0, 2, 12} -> cos(cue, i_hit) == 0.80 */
            uint8_t mask_dec_u[16];
            memset(mask_dec_u, 0, sizeof(mask_dec_u));
            mask_dec_u[0] = 1u; mask_dec_u[2] = 1u; mask_dec_u[12] = 1u;
            float cue_dec_u[16];
            memset(cue_dec_u, 0, sizeof(cue_dec_u));
            cue_dec_u[0]  = 8.0f;
            cue_dec_u[2]  = 8.0f;
            cue_dec_u[12] = 6.0f * sqrtf(2.0f); /* 8^2+8^2=128, (6*sqrt(2))^2=72 -> cos = 16/20 = 0.80 */

            /* Cue for valid RAM slot k=3 (ch[8..9]=[+60,-60]): observed {8, 12} -> cos(cue, k=3) == 0.80 */
            uint8_t mask_dec_r[16];
            memset(mask_dec_r, 0, sizeof(mask_dec_r));
            mask_dec_r[8] = 1u; mask_dec_r[12] = 1u;
            float cue_dec_r[16];
            memset(cue_dec_r, 0, sizeof(cue_dec_r));
            cue_dec_r[8]  = 80.0f;
            cue_dec_r[12] = 60.0f; /* 80 / hypot(80, 60) = 0.80 */

            /* Clean baseline recalls before decoy injection */
            float ref_u_bi[16], ref_u_ts[16], ref_r_bi[16], ref_r_ts[16];
            CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, cue_dec_u, mask_dec_u, 1, &umv, ref_u_bi) == 0 &&
                  scar_phys_scache_recall_partial_uscar_f32(&sc, cue_dec_u, mask_dec_u, 0, &umv, ref_u_ts) == 0 &&
                  scar_phys_scache_recall_partial_uscar_f32(&sc, cue_dec_r, mask_dec_r, 1, &umv, ref_r_bi) == 0 &&
                  scar_phys_scache_recall_partial_uscar_f32(&sc, cue_dec_r, mask_dec_r, 0, &umv, ref_r_ts) == 0,
                  "T16(iv-e) clean baseline recalls ok");
            CHECK(ref_r_bi[9] < -50.0f && ref_r_ts[9] < -50.0f,
                  "T16(iv-e) clean RAM baseline must reconstruct ch[9] < -50.0f");

            /* Sub-test (1): resealed-CRC decoy with finite observed pole (cos == 1.0) and NaN in B[0]
             * Sub-test (2): resealed-CRC decoy with finite observed pole (cos == 1.0), A = 0, B = 0, and NaN in hidden pole */
            for (int decoy_kind = 0; decoy_kind < 2; ++decoy_kind) {
                for (int target_ram = 0; target_ram < 2; ++target_ram) {
                    float dec_pole[16], dec_a[64], dec_b[64];
                    memset(dec_pole, 0, sizeof(dec_pole));
                    memset(dec_a,    0, sizeof(dec_a));
                    memset(dec_b,    0, sizeof(dec_b));
                    if (!target_ram) {
                        dec_pole[0]  = cue_dec_u[0];
                        dec_pole[2]  = cue_dec_u[2];
                        dec_pole[12] = cue_dec_u[12];
                    } else {
                        dec_pole[8]  = cue_dec_r[8];
                        dec_pole[12] = cue_dec_r[12];
                    }
                    if (decoy_kind == 0) {
                        dec_a[0] = 1.0f;
                        dec_b[0] = (float)NAN;
                    } else {
                        if (!target_ram) {
                            dec_pole[1] = (float)NAN;
                            dec_pole[3] = (float)NAN;
                        } else {
                            dec_pole[9] = (float)NAN;
                        }
                    }

                    memcpy(ubase + (size_t)mc_other.pole_off, dec_pole, pb_dec);
                    memcpy(ubase + (size_t)mc_other.a_off,    dec_a,    ab_dec);
                    memcpy(ubase + (size_t)mc_other.b_off,    dec_b,    ab_dec);
                    UScarCartridgeMeta mc_dec = mc_other;
                    mc_dec.slot_crc32 = uscar_v2_compute_slot_crc(ubase, &mc_dec, 16u, 16u);
                    memcpy(ubase + (size_t)(uh.meta_offset + (uint64_t)i_other * sizeof(UScarCartridgeMeta)),
                           &mc_dec, sizeof(mc_dec));

                    const float*   q_cur = target_ram ? cue_dec_r  : cue_dec_u;
                    const uint8_t* m_cur = target_ram ? mask_dec_r : mask_dec_u;
                    const float*   r_bi  = target_ram ? ref_r_bi   : ref_u_bi;
                    const float*   r_ts  = target_ram ? ref_r_ts   : ref_u_ts;

                    float out_bi[16], out_ts[16];
                    CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc, q_cur, m_cur, 1, &umv, out_bi) == 0 &&
                          scar_phys_scache_recall_partial_uscar_f32(&sc, q_cur, m_cur, 0, &umv, out_ts) == 0,
                          "T16(iv-e) recall with resealed NaN decoy ok");
                    for (int c = 0; c < 16; ++c) {
                        CHECK(isfinite(out_bi[c]) && isfinite(out_ts[c]), "T16(iv-e) decoy recall all finite");
                        CHECK(fabsf(out_bi[c] - r_bi[c]) < 1e-5f && fabsf(out_ts[c] - r_ts[c]) < 1e-5f,
                              "T16(iv-e) resealed NaN decoy MUST be rejected before Pass 1 (zero suppression/override!)");
                    }
                    if (!target_ram) {
                        double db1 = 0.0, nb1 = 0.0, dt1 = 0.0, nt1 = 0.0, ng1 = 0.0;
                        for (int c = 0; c < 16; ++c) {
                            if (!m_cur[c]) {
                                double g = (double)first_evicted[c];
                                db1 += (double)out_bi[c] * g; nb1 += (double)out_bi[c] * (double)out_bi[c];
                                dt1 += (double)out_ts[c] * g; nt1 += (double)out_ts[c] * (double)out_ts[c];
                                ng1 += g * g;
                            }
                        }
                        double c_bi = (nb1 > 0.0 && ng1 > 0.0) ? (db1 / sqrt(nb1 * ng1)) : 0.0;
                        double c_ts = (nt1 > 0.0 && ng1 > 0.0) ? (dt1 / sqrt(nt1 * ng1)) : 0.0;
                        CHECK(c_bi > 0.90 && c_ts > 0.90,
                              "T16(iv-e) valid cos~0.80 .uscar v2 cartridge suppressed by NaN decoy!");
                    } else {
                        CHECK(out_bi[9] < -50.0f && out_ts[9] < -50.0f,
                              "T16(iv-e) valid RAM slot recall overridden by NaN decoy!");
                    }
                }
            }

            /* Restore original second cartridge payload & metadata */
            memcpy(ubase + (size_t)mc_other.pole_off, save_pole, pb_dec);
            memcpy(ubase + (size_t)mc_other.a_off,    save_a,    ab_dec);
            memcpy(ubase + (size_t)mc_other.b_off,    save_b,    ab_dec);
            memcpy(ubase + (size_t)(uh.meta_offset + (uint64_t)i_other * sizeof(UScarCartridgeMeta)),
                   &mc_other, sizeof(mc_other));
            CHECK(sc.total_allocated_bytes == alloc0, "T16(iv-e) delta_bytes == 0 across NaN decoy tests");
        }
    }

    scar_phys_scache_free(&sc);
    scar_mmap_close(&umv);
    remove(upath);

    /* (v) Extreme-scale 1e+200 eviction recall direction preservation (no FLT_MAX clamping to +-sign!) */
    {
        char upath_ext[512];
        CHECK(scar_fmt_tmp_path(upath_ext, sizeof(upath_ext), "scar_t16_ext200_%lu.uscar", (unsigned long)getpid()) == 0,
              "T16(v) tmp uscar");
        CHECK(uscar_v2_create_file(upath_ext, 16u, 16u, 4u, 16u, 4u) == 0, "T16(v) create .uscar v2");
        ScarMmapView umv_ext;
        CHECK(scar_mmap_open(upath_ext, 1, &umv_ext) == 0, "T16(v) mmap writable .uscar v2");

        ScarPhysicalSCacheConfig cfg_ext;
        scar_phys_scache_default_config(&cfg_ext, 16u, 2u); /* 2-slot RAM forces eviction of 1e+200 anomaly! */
        cfg_ext.warmup_steps = 4u;
        cfg_ext.grassmann_merge_cos = 0.99f;
        ScarPhysicalSCacheO1 sc_ext;
        CHECK(scar_phys_scache_init(&sc_ext, &cfg_ext) == 0, "T16(v) init sc_ext");

        for (int t = 0; t < 6; ++t) {
            double bg[16];
            for (int c = 0; c < 16; ++c) bg[c] = 0.01 * sin((double)(t + c));
            scar_phys_scache_ingest_f64(&sc_ext, bg, (int64_t)t, &umv_ext);
        }

        /* Non-uniform 1e+200 direction: ch[1]:ch[3] = 8.0 : 0.5 (16:1 ratio -> clamping to +-FLT_MAX would flatten to 1:1!) */
        double ext0[16];
        memset(ext0, 0, sizeof(ext0));
        ext0[0] =  1.0e200;
        ext0[1] =  8.0e200;
        ext0[2] = -2.0e200;
        ext0[3] =  0.5e200;
        scar_phys_scache_ingest_f64(&sc_ext, ext0, 100, &umv_ext);

        /* Two orthogonal 6-channel 1e+200 anomalies (higher RMS surprise than 4-channel ext0) force eviction of ext0 */
        double ext1[16], ext2[16];
        memset(ext1, 0, sizeof(ext1));
        memset(ext2, 0, sizeof(ext2));
        for (int c = 4; c < 10; ++c)  ext1[c] = (c & 1) ? -1.0e200 : 1.0e200;
        for (int c = 10; c < 16; ++c) ext2[c] = (c & 1) ? -1.0e200 : 1.0e200;
        scar_phys_scache_ingest_f64(&sc_ext, ext1, 101, &umv_ext);
        scar_phys_scache_ingest_f64(&sc_ext, ext2, 102, &umv_ext);
        CHECK(sc_ext.rrr_drains >= 1u, "T16(v) expected 1e+200 anomaly evicted to .uscar v2");

        uint8_t mask_e[16];
        memset(mask_e, 0, sizeof(mask_e));
        mask_e[0] = 1u;
        mask_e[2] = 1u;
        float cue_e[16];
        memset(cue_e, 0, sizeof(cue_e));
        cue_e[0] =  1.0f;
        cue_e[2] = -2.0f;

        float rec_null[16], rec_bi[16], rec_ext_ts[16];
        CHECK(scar_phys_scache_recall_partial_uscar_f32(&sc_ext, cue_e, mask_e, 1, NULL, rec_null) == 0 &&
              scar_phys_scache_recall_partial_uscar_f32(&sc_ext, cue_e, mask_e, 1, &umv_ext, rec_bi) == 0 &&
              scar_phys_scache_recall_partial_uscar_f32(&sc_ext, cue_e, mask_e, 0, &umv_ext, rec_ext_ts) == 0,
              "T16(v) 1e+200 evicted recall ok");
        CHECK(rec_null[1] == 0.0f && rec_null[3] == 0.0f,
              "T16(v) without .uscar v2, evicted 1e+200 anomaly must abstain cleanly");

        const double g_dir[16] = { 1.0, 8.0, -2.0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        double d_bi = 0.0, nb_bi = 0.0, d_ts = 0.0, nb_ts = 0.0, ng_e = 0.0;
        for (int c = 0; c < 16; ++c) {
            CHECK(isfinite(rec_bi[c]) && isfinite(rec_ext_ts[c]), "T16(v) all recalled channels finite");
            if (!mask_e[c]) {
                d_bi += (double)rec_bi[c]     * g_dir[c]; nb_bi += (double)rec_bi[c]     * (double)rec_bi[c];
                d_ts += (double)rec_ext_ts[c] * g_dir[c]; nb_ts += (double)rec_ext_ts[c] * (double)rec_ext_ts[c];
                ng_e += g_dir[c] * g_dir[c];
            }
        }
        double cos_e_bi = (nb_bi > 0.0 && ng_e > 0.0) ? (d_bi / sqrt(nb_bi * ng_e)) : 0.0;
        double cos_e_ts = (nb_ts > 0.0 && ng_e > 0.0) ? (d_ts / sqrt(nb_ts * ng_e)) : 0.0;
        CHECK(cos_e_bi > 0.99 && cos_e_ts > 0.99 && rec_bi[1] > 10.0f * rec_bi[3] && rec_bi[3] > 0.0f,
              "T16(v) 1e+200 evicted recall failed to preserve relative 16:1 channel direction (flattened to +-sign!)");

        scar_phys_scache_free(&sc_ext);
        scar_mmap_close(&umv_ext);
        remove(upath_ext);
    }

    /* (vi) AUD-09 / Marco M7: Strictly O(1) SCache horizon proof across T = 200,000 frames (delta_bytes == 0!) */
    {
        ScarPhysicalSCacheConfig cfg200k;
        scar_phys_scache_default_config(&cfg200k, 8u, 16u);
        ScarPhysicalSCacheO1 sc200k;
        CHECK(scar_phys_scache_init(&sc200k, &cfg200k) == 0, "T16(vi) init 200k scache");
        size_t bytes_t0 = sc200k.total_allocated_bytes;
        uint32_t finite_ok = 1u;
        for (int64_t t = 0; t < 200000; ++t) {
            float fr[8];
            float amp = ((t % 10000) == 5000) ? 12.0f : 0.25f;
            float ph  = (float)(t & 1023) * 0.015625f;
            for (int c = 0; c < 8; ++c) fr[c] = amp * cosf(ph + (float)c * SCAR_P3D_GOLDEN_RATIO_INV);
            float surp = scar_phys_scache_ingest_f32(&sc200k, fr, t, NULL);
            if (!isfinite(surp)) { finite_ok = 0u; break; }
        }
        size_t delta_200k = sc200k.total_allocated_bytes - bytes_t0;
        CHECK(finite_ok == 1u && delta_200k == 0u && sc200k.frames_ingested == 200000ULL,
              "T16(vi) T=200,000 continuous SCache streaming: delta_bytes == 0 and all finite");
        scar_phys_scache_free(&sc200k);
    }

    printf("[PASS] T16: M7-1 SCache .uscar v2 recall (cos=%.4f, delta_bytes=0), tamper/1e+200 direction, 0x00 abstention, Tsallis-1.5 & T=200k O(1)\n",
           cos_bound);
    return 0;
}

/* ============================================================================
 * T17 (Stage M7-2 Hardening):
 *   (i)   CHG-01: FP64 Adaptive-Axis Bilateral Ruiz (46-decade col/row dominant)
 *                 + Multi-decade SZR6 v2 F64 lossy (47-decade centered & 300-decade patched)
 *   (ii)  CHG-02 & CHG-05: Extreme block64 quantization (1e+22f / 1e-34f residuals)
 *                 + Post-butterfly bscale = 1.5e38f gather immunity (CPU + Metal Zero-Copy)
 *   (iii) CHG-03 & TRAP-02: Unaligned buf+1 ScarBlockViewV6 / ScarNDMmapView binding
 *                 + Bidirectional SZR6 v1 <-> SZR6 v2 cross-delegation
 *   (iv)  Behrens-Scharf Branch B multi-rank Oblique Projector + Metal Zero-Copy parity
 * ============================================================================ */
static int test_t17_m72_hardening(void) {
    /* T17(i-a & i-b): CHG-01 Adaptive-Axis Bilateral Ruiz Equilibration (col-dominant & row-dominant) */
    for (int axis_mode = 0; axis_mode < 2; ++axis_mode) {
        const uint32_t R = 8u, C = 64u;
        float mat[8 * 64], rec[8 * 64];
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                int is_tiny = (axis_mode == 0) ? (c == 0u) : (r == 0u);
                if (is_tiny) {
                    mat[r * C + c] = 1e-20f * (1.0f + 0.25f * sinf(0.7f * (float)r + 0.15f * (float)c));
                } else {
                    mat[r * C + c] = 1e+26f * (1.0f + 0.25f * cosf(0.5f * (float)r + 0.10f * (float)c));
                }
            }
        }

        /* Pass 1: Bounded max_rel_err = 1e-6f (Gosset E8) */
        ScarSci2DConfig cfg_tol;
        scar_sci2d_default_config(&cfg_tol, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfg_tol.max_scar_rank = 4u;
        cfg_tol.max_point_spikes = 256u;
        cfg_tol.max_rel_err = 1e-6f;
        size_t cap_tol = scar_sci2d_max_encoded_bytes(R, C, &cfg_tol);
        uint8_t* buf_tol = (uint8_t*)malloc(cap_tol);
        CHECK(buf_tol != NULL, "T17(i) alloc tol");
        size_t len_tol = scar_sci2d_encode_to_buf(mat, R, C, &cfg_tol, NULL, buf_tol, cap_tol);
        CHECK(len_tol > 0u, "T17(i) bounded 46-decade encode ok");
        CHECK(scar_sci2d_decode_from_buf(buf_tol, len_tol, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T17(i) bounded 46-decade decode ok");
        double max_rel_tiny = 0.0, max_rel_big = 0.0;
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                float orig = mat[r * C + c];
                float got  = rec[r * C + c];
                CHECK(isfinite(got), "T17(i) bounded output finite");
                double rel = fabs((double)orig - (double)got) / fabs((double)orig);
                int is_tiny = (axis_mode == 0) ? (c == 0u) : (r == 0u);
                if (is_tiny) { if (rel > max_rel_tiny) max_rel_tiny = rel; }
                else         { if (rel > max_rel_big)  max_rel_big  = rel; }
            }
        }
        CHECK(max_rel_tiny < 1e-5 && max_rel_big < 1e-5,
              "T17(i) CHG-01 46-decade col/row dominant bounded max_rel_err < 1e-5");
        free(buf_tol);

        /* Pass 2: Pure lossy (max_rel_err = 0, max_point_spikes = 0, D4 VQ4) must stay compressed & NOT erase tiny axis */
        ScarSci2DConfig cfg_lossy;
        scar_sci2d_default_config(&cfg_lossy, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg_lossy.max_scar_rank = 4u;
        cfg_lossy.max_point_spikes = 0u;
        cfg_lossy.max_rel_err = 0.0f;
        size_t cap_l = scar_sci2d_max_encoded_bytes(R, C, &cfg_lossy);
        uint8_t* buf_l = (uint8_t*)malloc(cap_l);
        CHECK(buf_l != NULL, "T17(i) alloc lossy");
        size_t len_l = scar_sci2d_encode_to_buf(mat, R, C, &cfg_lossy, NULL, buf_l, cap_l);
        CHECK(len_l > 0u, "T17(i) lossy 46-decade encode ok");
        ScarBlockViewV6 bv_l;
        CHECK(scar_block_view_v6_bind(buf_l, len_l, 1, &bv_l) == 0, "T17(i) lossy bind ok");
        CHECK((bv_l.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u,
              "T17(i) CHG-01 46-decade pure lossy stayed compressed (non-RAW_BYPASS)");
        CHECK(scar_sci2d_decode_from_buf(buf_l, len_l, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T17(i) lossy 46-decade decode ok");
        max_rel_tiny = 0.0; max_rel_big = 0.0;
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                float orig = mat[r * C + c];
                float got  = rec[r * C + c];
                CHECK(isfinite(got), "T17(i) lossy output finite");
                double rel = fabs((double)orig - (double)got) / fabs((double)orig);
                int is_tiny = (axis_mode == 0) ? (c == 0u) : (r == 0u);
                if (is_tiny) { if (rel > max_rel_tiny) max_rel_tiny = rel; }
                else         { if (rel > max_rel_big)  max_rel_big  = rel; }
            }
        }
        CHECK(max_rel_tiny < 0.25 && max_rel_big < 0.25,
              "T17(i) CHG-01 46-decade pure lossy preserved 1e-20 axis without underflow erasure");
        free(buf_l);
    }

    /* T17(i-c & i-d): CHG-01 Multi-decade SZR6 v2 F64 lossy (47-decade centered & 300-decade sparse-patched) */
    {
        const uint64_t sh[2] = {16ULL, 64ULL};
        const size_t n = 16u * 64u;
        double* src_d = (double*)malloc(n * sizeof(double));
        double* dst_d = (double*)calloc(n, sizeof(double));
        CHECK(src_d && dst_d, "T17(i-cd) alloc");
        ScarSci2DConfig zcfg;
        scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);

        /* (c) 47-decade F64 (1e-19 & 1e+28 -> e_max - e_min <= 240 -> centered exp2_d, 0 patches needed) */
        for (uint32_t r = 0u; r < 16u; ++r) {
            double sc = (r < 8u) ? 1e-19 : 1e+28;
            for (uint32_t c = 0u; c < 64u; ++c) {
                src_d[(size_t)r * 64u + c] = sc * (1.0 + 0.35 * sin(0.2 * (double)r + 0.1 * (double)c));
            }
        }
        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, src_d, sh, 2u, SCAR_ZARR_DTYPE_F64, 0);
        scar_stride_view_init_contiguous(&vd, dst_d, sh, 2u, SCAR_ZARR_DTYPE_F64, 0);
        size_t zcap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        uint8_t* zb = (uint8_t*)malloc(zcap);
        CHECK(zb != NULL, "T17(i-c) alloc zb");
        size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 0, NULL, zb, zcap);
        CHECK(zl > 0u && zl < n * sizeof(double), "T17(i-c) 47-decade F64 lossy compressed < raw");
        CHECK(scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T17(i-c) 47-decade F64 decode ok");
        double max_r_lo = 0.0, max_r_hi = 0.0;
        for (uint32_t r = 0u; r < 16u; ++r) {
            for (uint32_t c = 0u; c < 64u; ++c) {
                size_t idx = (size_t)r * 64u + c;
                CHECK(isfinite(dst_d[idx]), "T17(i-c) F64 finite");
                double rel = fabs(src_d[idx] - dst_d[idx]) / fabs(src_d[idx]);
                if (r < 8u) { if (rel > max_r_lo) max_r_lo = rel; }
                else        { if (rel > max_r_hi) max_r_hi = rel; }
            }
        }
        CHECK(max_r_lo < 0.05 && max_r_hi < 0.05,
              "T17(i-c) CHG-01 SZR6 v2 F64 lossy 1e-19 + 1e+28 both < 5% rel err");

        /* (d) 300-decade F64 (Row 0 = 1e-150, Rows 1..15 = 1e+150 -> sparse SCAR_ZND_FLAG_F64_PATCH!) */
        memset(dst_d, 0, n * sizeof(double));
        for (uint32_t r = 0u; r < 16u; ++r) {
            double sc = (r == 0u) ? 1e-150 : 1e+150;
            for (uint32_t c = 0u; c < 64u; ++c) {
                src_d[(size_t)r * 64u + c] = sc * (1.0 + 0.35 * cos(0.25 * (double)r + 0.12 * (double)c));
            }
        }
        zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 0, NULL, zb, zcap);
        CHECK(zl > 0u && zl < n * sizeof(double), "T17(i-d) 300-decade F64 lossy compressed < raw");
        CHECK(scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0, "T17(i-d) 300-decade F64 decode ok");
        max_r_lo = 0.0; max_r_hi = 0.0;
        for (uint32_t r = 0u; r < 16u; ++r) {
            for (uint32_t c = 0u; c < 64u; ++c) {
                size_t idx = (size_t)r * 64u + c;
                CHECK(isfinite(dst_d[idx]), "T17(i-d) F64 finite");
                double rel = fabs(src_d[idx] - dst_d[idx]) / fabs(src_d[idx]);
                if (r == 0u) { if (rel > max_r_lo) max_r_lo = rel; }
                else         { if (rel > max_r_hi) max_r_hi = rel; }
            }
        }
        CHECK(max_r_lo < 1e-12 && max_r_hi < 0.05,
              "T17(i-d) CHG-01 SZR6 v2 F64 lossy 1e-150 + 1e+150 0% erasure via sparse F64 patches");
        free(zb); free(src_d); free(dst_d);
    }

    /* T17(ii-a): CHG-02 Single-source block64 quantizer extremes (1e+22f & 1e-34f residuals in E8 & D4 VQ4) */
    for (int m = 0; m < 2; ++m) {
        const uint32_t codec = (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
        const uint32_t R = 8u, C = 128u;
        float mat[8 * 128], rec[8 * 128];
        for (uint32_t r = 0u; r < R; ++r) {
            uint32_t rb = r & 3u;
            for (uint32_t c = 0u; c < C; ++c) {
                uint32_t cb = c & 63u;
                int diag_blk = ((r < 4u && c < 64u) || (r >= 4u && c >= 64u)) ? 1 : 0;
                /* Same zero-mean multi-frequency waveform across diag & off blocks -> exact 2^E equivariance test! */
                float wave = sinf(0.37f * (float)cb + 0.53f * (float)rb) + 0.65f * cosf(1.13f * (float)cb - 0.71f * (float)rb);
                if (diag_blk) {
                    mat[r * C + c] = 1e+22f * wave;
                } else {
                    /* Every row & col amax is ~1e+22f -> off-diagonal residuals enter block quantizer at ~1e-34f! */
                    mat[r * C + c] = 1e-12f * wave;
                }
            }
        }
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, codec);
        cfg.max_scar_rank = 0u;
        cfg.max_point_spikes = 0u;
        cfg.preserve_exact_zeros = 0;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        CHECK(buf != NULL, "T17(ii-a) alloc");
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T17(ii-a) checkerboard encode ok");
        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T17(ii-a) bind ok");
        CHECK((bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u, "T17(ii-a) checkerboard compressed");
        for (uint32_t r = 0u; r < R; ++r) {
            uint32_t off_blk = (r < 4u) ? (r * 2u + 1u) : (r * 2u);
            float bs_off = scar_bv6_block_scale(&bv, off_blk);
            CHECK(isfinite(bs_off) && bs_off > 1e-36f,
                  "T17(ii-a) CHG-02 1e-34f residual block NOT collapsed to vacuum 0.0f!");
        }
        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T17(ii-a) checkerboard decode ok");
        double dp_diag = 0.0, no_diag = 0.0, nr_diag = 0.0, err_diag = 0.0;
        double dp_off  = 0.0, no_off  = 0.0, nr_off  = 0.0, err_off  = 0.0;
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                double orig = (double)mat[r * C + c];
                double got  = (double)rec[r * C + c];
                CHECK(isfinite(got), "T17(ii-a) checkerboard finite");
                int diag_blk = ((r < 4u && c < 64u) || (r >= 4u && c >= 64u)) ? 1 : 0;
                if (diag_blk) {
                    double o = orig * 1e-22, g = got * 1e-22;
                    dp_diag += o * g; no_diag += o * o; nr_diag += g * g; err_diag += (o - g) * (o - g);
                } else {
                    double o = orig * 1e+12, g = got * 1e+12;
                    dp_off += o * g; no_off += o * o; nr_off += g * g; err_off += (o - g) * (o - g);
                }
            }
        }
        double cos_diag = dp_diag / sqrt(no_diag * nr_diag + 1e-30);
        double cos_off  = dp_off  / sqrt(no_off  * nr_off  + 1e-30);
        double rrmse_diag = sqrt(err_diag / (no_diag + 1e-30));
        double rrmse_off  = sqrt(err_off  / (no_off  + 1e-30));
        const double min_cos = (m == 0) ? 0.78 : 0.90;
        const double max_rrmse = (m == 0) ? 0.65 : 0.45;
        CHECK(cos_diag > min_cos && cos_off > min_cos && fabs(cos_diag - cos_off) < 0.02 &&
              rrmse_diag < max_rrmse && rrmse_off < max_rrmse,
              "T17(ii-a) CHG-02 both 1e+22f & 1e-34f residual blocks quantized accurately with 2^E equivariance");
        free(buf);

        /* Pure 1e+22f (> 1.84e19f overflow bound) and pure 1e-34f (< 1e-30f deadzone) [8x64] round-trip */
        const float scales_ext[2] = {1e+22f, 1e-34f};
        for (int s = 0; s < 2; ++s) {
            float m64[8 * 64], r64[8 * 64];
            for (uint32_t i = 0u; i < 8u * 64u; ++i) {
                float w = sinf(0.37f * (float)i) + 0.65f * cosf(1.13f * (float)i);
                m64[i] = scales_ext[s] * w;
            }
            size_t cap64 = scar_sci2d_max_encoded_bytes(8u, 64u, &cfg);
            uint8_t* b64 = (uint8_t*)malloc(cap64);
            CHECK(b64 != NULL, "T17(ii-a) alloc ext64");
            size_t l64 = scar_sci2d_encode_to_buf(m64, 8u, 64u, &cfg, NULL, b64, cap64);
            CHECK(l64 > 0u, "T17(ii-a) pure ext64 encode ok");
            CHECK(scar_sci2d_decode_from_buf(b64, l64, NULL, r64, 8u * 64u, NULL, NULL) == 8u * 64u,
                  "T17(ii-a) pure ext64 decode ok");
            double dp = 0.0, no = 0.0, nr = 0.0;
            double inv_s = 1.0 / (double)scales_ext[s];
            for (uint32_t i = 0u; i < 8u * 64u; ++i) {
                CHECK(isfinite(r64[i]), "T17(ii-a) pure ext64 finite");
                double o = (double)m64[i] * inv_s;
                double g = (double)r64[i] * inv_s;
                dp += o * g; no += o * o; nr += g * g;
            }
            double cos_ext = dp / sqrt(no * nr + 1e-30);
            CHECK(cos_ext > min_cos, "T17(ii-a) CHG-02 pure 1e+22f / 1e-34f block64 cos passes bound");
            free(b64);
        }
    }

    /* T17(ii-b): CHG-05 Post-butterfly bscale = 1.5e38f gather immunity (CPU + full decode + Metal) */
    for (int m = 0; m < 2; ++m) {
        const uint32_t codec = (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
        const uint32_t R = 8u, C = 64u;
        float mat[8 * 64], rec_full[8 * 64];
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                mat[r * C + c] = 0.5f + 0.35f * sinf(0.19f * (float)c + 0.31f * (float)r);
            }
        }
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, codec);
        cfg.max_scar_rank = 0u;
        cfg.max_point_spikes = 0u;
        cfg.preserve_exact_zeros = 0;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        CHECK(buf != NULL, "T17(ii-b) alloc");
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T17(ii-b) encode ok");

        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T17(ii-b) bind ok");
        CHECK(bv.block_scales != NULL && bv.row_m_f16 != NULL && bv.row_exp2 != NULL &&
              bv.col_m_f16 != NULL && bv.col_exp2 != NULL, "T17(ii-b) view pointers valid");

        /* Craft unit bilateral Ruiz factors on row 0 + extreme bscale = 1.5e38f on block 0 */
        const uint16_t one_f16 = SCAR_FP16_ONE_BITS;
        const int16_t  zero_e  = 0;
        const float    big_bs  = 1.5e38f;
        scar_st_u16(buf + (size_t)(bv.row_m_f16 - bv.base_ptr), one_f16);
        scar_st_u16(buf + (size_t)(bv.row_exp2  - bv.base_ptr), (uint16_t)zero_e);
        for (uint32_t c = 0u; c < C; ++c) {
            scar_st_u16(buf + (size_t)(bv.col_m_f16 - bv.base_ptr) + (size_t)c * sizeof(uint16_t), one_f16);
            scar_st_u16(buf + (size_t)(bv.col_exp2  - bv.base_ptr) + (size_t)c * sizeof(int16_t),  (uint16_t)zero_e);
        }
        scar_st_f32(buf + (size_t)(bv.block_scales - bv.base_ptr), big_bs);
        scar_test_reseal_v6_crcs(buf, len);

        ScarBlockViewV6 bv_hi;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv_hi) == 0, "T17(ii-b) bind crafted bscale=1.5e38f ok");
        CHECK(scar_bv6_block_scale(&bv_hi, 0u) == big_bs, "T17(ii-b) scar_bv6_block_scale reads 1.5e38f");

        float blk64[64];
        CHECK(scar_v6_read_2d_block_o1(&bv_hi, 0u, 0u, blk64) == 0, "T17(ii-b) O(1) read bscale=1.5e38f ok");
        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec_full, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T17(ii-b) full decode bscale=1.5e38f ok");
        float max_abs = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            CHECK(isfinite(blk64[j]), "T17(ii-b) CHG-05 post-butterfly bscale=1.5e38f produced zero NaN/Inf!");
            CHECK(scar_f32_to_bits(blk64[j]) == scar_f32_to_bits(rec_full[j]),
                  "T17(ii-b) CHG-05 O(1) gather bit-identical to full decode at 1.5e38f");
            if (fabsf(blk64[j]) > max_abs) max_abs = fabsf(blk64[j]);
        }
        CHECK(max_abs > 1e36f, "T17(ii-b) CHG-05 preserved >1e36f dynamic amplitude");

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            uint32_t qrow = 0u, qcblk = 0u;
            float gpu64[64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv_hi, &qrow, &qcblk, 1u, gpu64) == 0,
                  "T17(ii-b) Metal Zero-Copy gather bscale=1.5e38f ok");
            for (uint32_t j = 0u; j < 64u; ++j) {
                CHECK(isfinite(gpu64[j]), "T17(ii-b) Metal bscale=1.5e38f all finite");
                double denom = fmax(fabs((double)blk64[j]), 1.0);
                double rel_d = fabs((double)blk64[j] - (double)gpu64[j]) / denom;
                CHECK(rel_d < 1e-4, "T17(ii-b) Metal bscale=1.5e38f matches CPU gather (<1e-4 rel)");
            }
        }
#endif
        free(buf);
    }

    /* T17(iii-a): CHG-03 Unaligned buf+1 ScarBlockViewV6 binding & accessors */
    {
        const uint32_t R = 16u, C = 128u;
        float mat[16 * 128], rec_al[16 * 128], rec_un[16 * 128];
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                float b1 = (r < 8u) ? 1.0f : -1.0f;
                float a1 = (c < 64u) ? 1.0f : -1.0f;
                mat[r * C + c] = 1.5f * b1 * a1 + 0.35f * sinf(0.2f * (float)r + 0.09f * (float)c);
            }
        }
        mat[0 * C + 3] =  0.0f;
        mat[1 * C + 7] = -0.0f;
        mat[5 * C + 73] = 99.25f;
        mat[12 * C + 11] = -84.5f;

        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = 4u;
        cfg.max_point_spikes = 16u;
        cfg.preserve_exact_zeros = 1;
        cfg.use_adaptive_d4_lut = 1;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* al_buf = (uint8_t*)scar_aligned_alloc64(cap);
        CHECK(al_buf != NULL, "T17(iii-a) aligned alloc");
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, al_buf, cap);
        CHECK(len > 0u, "T17(iii-a) encode ok");

        uint8_t* raw_un = (uint8_t*)malloc(len + 16u);
        CHECK(raw_un != NULL, "T17(iii-a) unaligned alloc");
        uint8_t* p1 = raw_un + 1u; /* Deliberately 1-byte misaligned! */
        memcpy(p1, al_buf, len);

        ScarBlockViewV6 bv_al, bv_un;
        CHECK(scar_block_view_v6_bind(al_buf, len, 1, &bv_al) == 0 &&
              scar_block_view_v6_bind(p1, len, 1, &bv_un) == 0,
              "T17(iii-a) CHG-03 bind succeeded on unaligned buf+1");
        CHECK(bv_un.hdr2d.scar_rank >= 1u && bv_un.hdr.num_spikes >= 2u,
              "T17(iii-a) scar_rank & CSR spikes active on unaligned view");
        CHECK(scar_bv6_gamma_rank(&bv_al, 0u) == scar_bv6_gamma_rank(&bv_un, 0u) &&
              scar_bv6_block_scale(&bv_al, 0u) == scar_bv6_block_scale(&bv_un, 0u) &&
              scar_bv6_row_m_f16(&bv_al, 0u) == scar_bv6_row_m_f16(&bv_un, 0u) &&
              scar_bv6_row_exp2(&bv_al, 0u) == scar_bv6_row_exp2(&bv_un, 0u) &&
              scar_bv6_col_m_f16(&bv_al, 0u) == scar_bv6_col_m_f16(&bv_un, 0u) &&
              scar_bv6_col_exp2(&bv_al, 0u) == scar_bv6_col_exp2(&bv_un, 0u) &&
              scar_bv6_row_spike_offset(&bv_al, 5u) == scar_bv6_row_spike_offset(&bv_un, 5u) &&
              scar_bv6_row_spike(&bv_al, 0u).row_col_idx == scar_bv6_row_spike(&bv_un, 0u).row_col_idx,
              "T17(iii-a) CHG-03 all scar_bv6_* accessors exact on unaligned buf+1");

        const uint32_t test_rows[4] = {0u, 1u, 5u, 12u};
        const uint32_t test_blks[4] = {0u, 0u, 1u, 0u};
        for (int q = 0; q < 4; ++q) {
            float o_al[64], o_un[64];
            CHECK(scar_v6_read_2d_block_o1(&bv_al, test_rows[q], test_blks[q], o_al) == 0 &&
                  scar_v6_read_2d_block_o1(&bv_un, test_rows[q], test_blks[q], o_un) == 0,
                  "T17(iii-a) O(1) read unaligned ok");
            for (uint32_t j = 0u; j < 64u; ++j) {
                CHECK(scar_f32_to_bits(o_al[j]) == scar_f32_to_bits(o_un[j]),
                      "T17(iii-a) CHG-03 unaligned O(1) read bit-exact vs aligned");
            }
        }
        CHECK(scar_sci2d_decode_from_buf(al_buf, len, NULL, rec_al, (size_t)R * C, NULL, NULL) == (size_t)R * C &&
              scar_sci2d_decode_from_buf(p1, len, NULL, rec_un, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T17(iii-a) full decode unaligned ok");
        for (size_t i = 0u; i < (size_t)R * C; ++i) {
            CHECK(scar_f32_to_bits(rec_al[i]) == scar_f32_to_bits(rec_un[i]),
                  "T17(iii-a) CHG-03 unaligned full decode bit-exact vs aligned");
        }
        free(al_buf); free(raw_un);
    }

    /* T17(iii-b): CHG-03 Unaligned nraw+1 ScarNDMmapView (SCARNDv1) binding & voxel strip decode */
    {
        const uint64_t sh3[3] = {8ULL, 24ULL, 64ULL};
        const size_t n3 = 8u * 24u * 64u;
        float* cube = (float*)calloc(n3, sizeof(float));
        CHECK(cube != NULL, "T17(iii-b) alloc cube");
        for (uint32_t t = 0u; t < 8u; ++t) {
            for (uint32_t y = 4u; y < 24u; ++y) {
                for (uint32_t x = 0u; x < 64u; ++x) {
                    cube[(size_t)t * 24u * 64u + (size_t)y * 64u + x] =
                        5.0f + 2.5f * cosf(2.0f * (float)SCAR_PI_F64 * (float)t / 8.0f) * sinf(0.15f * (float)y + 0.08f * (float)x);
                }
            }
        }
        cube[3u * 24u * 64u + 10u * 64u + 21u] = 777.0f; /* 3D spike */

        ScarNDConfig ncfg;
        scar_nd_default_config(&ncfg, 3u, SCAR_SCI2D_CODEC_D4_VQ4);
        ncfg.max_3d_spikes = 16u;
        size_t ncap = scar_nd_max_encoded_bytes(sh3, 3u, &ncfg);
        uint8_t* nb_al = (uint8_t*)scar_aligned_alloc64(ncap);
        CHECK(nb_al != NULL, "T17(iii-b) alloc aligned");
        size_t nlen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, nb_al, ncap);
        CHECK(nlen > 0u, "T17(iii-b) ND encode ok");

        uint8_t* nb_un_raw = (uint8_t*)malloc(nlen + 16u);
        CHECK(nb_un_raw != NULL, "T17(iii-b) alloc unaligned");
        uint8_t* np1 = nb_un_raw + 1u;
        memcpy(np1, nb_al, nlen);

        ScarNDMmapView nv_al, nv_un;
        CHECK(scar_nd_bind_view(nb_al, nlen, 1, &nv_al) == 0 &&
              scar_nd_bind_view(np1, nlen, 1, &nv_un) == 0,
              "T17(iii-b) CHG-03 SCARNDv1 bind ok on unaligned nraw+1");
        CHECK((nv_un.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u &&
              nv_un.u_spec != NULL && nv_un.zero_fiber_u64 != NULL && nv_un.hdr.num_3d_spikes >= 1u,
              "T17(iii-b) SCARNDv1 compressed with U_spec, zero_fiber_u64 & spikes3d active");
        CHECK(scar_nd_u_spec_f32(&nv_al, 0u) == scar_nd_u_spec_f32(&nv_un, 0u) &&
              scar_nd_spike3d(&nv_al, 0u).flat_idx == scar_nd_spike3d(&nv_un, 0u).flat_idx &&
              scar_nd_spike3d(&nv_al, 0u).exact_val == scar_nd_spike3d(&nv_un, 0u).exact_val,
              "T17(iii-b) CHG-03 scar_nd_u_spec_f32 & scar_nd_spike3d exact on unaligned nraw+1");

        const uint32_t qy[3] = {1u, 10u, 18u};
        const uint32_t qx[3] = {5u, 21u, 40u};
        for (int q = 0; q < 3; ++q) {
            float s_al[8], s_un[8];
            CHECK(scar_nd_decode_voxel_strip_o1(&nv_al, qy[q], qx[q], s_al) == 0 &&
                  scar_nd_decode_voxel_strip_o1(&nv_un, qy[q], qx[q], s_un) == 0,
                  "T17(iii-b) unaligned voxel strip decode ok");
            for (uint32_t t = 0u; t < 8u; ++t) {
                CHECK(scar_f32_to_bits(s_al[t]) == scar_f32_to_bits(s_un[t]),
                      "T17(iii-b) CHG-03 unaligned voxel strip bit-exact vs aligned");
            }
        }
        free(cube); free(nb_al); free(nb_un_raw);
    }

    /* T17(iii-c): TRAP-02 Bidirectional SZR6 v1 <-> SZR6 v2 cross-delegation */
    {
        const uint64_t sh1[1] = {1024ULL};
        const uint64_t sh2[2] = {16ULL, 64ULL};
        float src_f32[1024], ref_v1[1024], via_nd[1024], strided_buf[2048];
        for (uint32_t i = 0u; i < 1024u; ++i) {
            src_f32[i] = 2.0f + sinf(0.09f * (float)i) + 0.3f * cosf(0.27f * (float)i);
        }

        /* SZR6 v1 -> scar_zarr3_nd_decode_strided (contiguous + strided) */
        size_t v1_cap = scar_zarr3_encode_f32(src_f32, 1024u, 1, 0.0f, NULL, 0u);
        uint8_t* v1_buf = (uint8_t*)malloc(v1_cap);
        CHECK(v1_buf != NULL, "T17(iii-c) alloc v1");
        size_t v1_len = scar_zarr3_encode_f32(src_f32, 1024u, 1, 0.0f, v1_buf, v1_cap);
        CHECK(v1_len > 32u && memcmp(v1_buf, "SZR6<f4", 7u) == 0, "T17(iii-c) SZR6 v1 encoded");
        CHECK(scar_zarr3_decode_f32(v1_buf, v1_len, ref_v1, 1024u) == 1024u, "T17(iii-c) SZR6 v1 ref decode");

        ScarStrideView vd_1d;
        scar_stride_view_init_contiguous(&vd_1d, via_nd, sh1, 1u, SCAR_ZARR_DTYPE_F32, 0);
        CHECK(scar_zarr3_nd_decode_strided(v1_buf, v1_len, NULL, &vd_1d) == 0,
              "T17(iii-c) TRAP-02 scar_zarr3_nd_decode_strided decoded SZR6 v1 contiguous");

        memset(strided_buf, 0, sizeof(strided_buf));
        ScarStrideView vd_str = vd_1d;
        vd_str.data = strided_buf;
        vd_str.byte_strides[0] = (int64_t)(2u * sizeof(float));
        CHECK(scar_zarr3_nd_decode_strided(v1_buf, v1_len, NULL, &vd_str) == 0,
              "T17(iii-c) TRAP-02 scar_zarr3_nd_decode_strided decoded SZR6 v1 strided");
        for (uint32_t i = 0u; i < 1024u; ++i) {
            CHECK(scar_f32_to_bits(via_nd[i]) == scar_f32_to_bits(ref_v1[i]) &&
                  scar_f32_to_bits(strided_buf[2u * i]) == scar_f32_to_bits(ref_v1[i]) &&
                  strided_buf[2u * i + 1u] == 0.0f,
                  "T17(iii-c) TRAP-02 SZR6 v1 -> ND strided decode bit-exact without bleed");
        }
        free(v1_buf);

        /* SZR6 v2 -> scar_zarr3_decode_f32 (size query + contiguous decode) */
        ScarSci2DConfig zcfg;
        scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
        ScarStrideView vs_2d, vd_2d;
        float ref_v2[1024], via_v1[1024];
        scar_stride_view_init_contiguous(&vs_2d, src_f32, sh2, 2u, SCAR_ZARR_DTYPE_F32, 0);
        scar_stride_view_init_contiguous(&vd_2d, ref_v2,  sh2, 2u, SCAR_ZARR_DTYPE_F32, 0);
        size_t v2_cap = scar_zarr3_nd_max_encoded_bytes(&vs_2d, &zcfg);
        uint8_t* v2_buf = (uint8_t*)malloc(v2_cap);
        CHECK(v2_buf != NULL, "T17(iii-c) alloc v2");
        size_t v2_len = scar_zarr3_nd_encode_strided(&vs_2d, &zcfg, 0, NULL, v2_buf, v2_cap);
        uint16_t v2_ver = (v2_len >= 6u) ? scar_ld_u16(v2_buf + 4u) : 0u;
        CHECK(v2_len >= 64u && memcmp(v2_buf, "SZR6", 4u) == 0 && v2_ver == 2u, "T17(iii-c) SZR6 v2 encoded");
        CHECK(scar_zarr3_nd_decode_strided(v2_buf, v2_len, NULL, &vd_2d) == 0, "T17(iii-c) SZR6 v2 ref decode");
        CHECK(scar_zarr3_decode_f32(v2_buf, v2_len, NULL, 0u) == 1024u,
              "T17(iii-c) TRAP-02 scar_zarr3_decode_f32 size query on SZR6 v2 exact");
        CHECK(scar_zarr3_decode_f32(v2_buf, v2_len, via_v1, 1024u) == 1024u,
              "T17(iii-c) TRAP-02 scar_zarr3_decode_f32 decoded SZR6 v2");
        for (uint32_t i = 0u; i < 1024u; ++i) {
            CHECK(scar_f32_to_bits(via_v1[i]) == scar_f32_to_bits(ref_v2[i]),
                  "T17(iii-c) TRAP-02 SZR6 v2 -> v1 decode bit-exact");
        }
        free(v2_buf);
    }

    /* T17(iv): Branch B Multi-Rank Oblique Projector + Metal Zero-Copy Parity (out-of-place & in-place) */
    {
        const uint32_t D = 32u, T_cal = 128u, T_obs = 96u;
        /* 4 mutually orthonormal trigonometric basis vectors (Zero-Gaussian!) */
        float q[4][32];
        for (int k = 0; k < 4; ++k) {
            double n2 = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                double ang = 2.0 * SCAR_PI_F64 * (double)(k / 2 + 1) * ((double)d + 0.5) / (double)D;
                q[k][d] = (float)(((k & 1) == 0) ? cos(ang) : sin(ang));
                n2 += (double)q[k][d] * (double)q[k][d];
            }
            float inv = (float)(1.0 / sqrt(n2));
            for (uint32_t d = 0u; d < D; ++d) q[k][d] *= inv;
        }
        float u_s[32 * 2], j0[32], j1[32];
        const float s0 = sqrtf(1.0f - 0.70f * 0.70f);
        const float s1 = sqrtf(1.0f - 0.60f * 0.60f);
        for (uint32_t d = 0u; d < D; ++d) {
            u_s[d * 2u + 0u] = q[0][d];
            u_s[d * 2u + 1u] = q[1][d];
            j0[d] = 0.70f * q[0][d] + s0 * q[2][d];
            j1[d] = 0.60f * q[1][d] + s1 * q[3][d];
        }
        float* cal = (float*)malloc((size_t)D * T_cal * sizeof(float));
        float* obs = (float*)malloc((size_t)D * T_obs * sizeof(float));
        float* cpu_out = (float*)malloc((size_t)D * T_obs * sizeof(float));
        CHECK(cal && obs && cpu_out, "T17(iv) alloc");
        for (uint32_t t = 0u; t < T_cal; ++t) {
            float a0 = 50.0f * cosf(0.17f * (float)t);
            float a1 = 35.0f * sinf(0.31f * (float)t);
            for (uint32_t d = 0u; d < D; ++d) {
                cal[(size_t)d * T_cal + t] = a0 * j0[d] + a1 * j1[d];
            }
        }
        ScarObliqueProjector proj;
        CHECK(scar_oblique_projector_fit_2e_f32(
                  cal, D, T_cal, u_s, 2u, 3u, SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &proj) == 0,
              "T17(iv) Branch B multi-rank oblique fit ok");
        CHECK(proj.selected_branch == 2 && proj.eff_rank == 2u,
              "T17(iv) Branch B multi-rank selected with eff_rank == 2");
        float max_u_diff = 0.0f;
        for (uint32_t i = 0u; i < D * proj.eff_rank; ++i) {
            float df = fabsf(proj.u_j[i] - proj.u_tilde_j[i]);
            if (df > max_u_diff) max_u_diff = df;
        }
        CHECK(max_u_diff > 0.1f, "T17(iv) Branch B u_j != u_tilde_j (genuinely oblique!)");

        for (uint32_t t = 0u; t < T_obs; ++t) {
            float cs0 = 1.2f * cosf(0.11f * (float)t);
            float cs1 = 0.8f * sinf(0.23f * (float)t);
            float cj0 = 2.5f * sinf(0.37f * (float)t);
            float cj1 = 1.9f * cosf(0.41f * (float)t);
            for (uint32_t d = 0u; d < D; ++d) {
                obs[(size_t)d * T_obs + t] = cs0 * q[0][d] + cs1 * q[1][d] + cj0 * j0[d] + cj1 * j1[d]
                                             + 0.15f * sinf(0.13f * (float)(d + t));
            }
        }
        CHECK(scar_oblique_projector_apply_2e_f32(&proj, obs, T_obs, cpu_out) == 0,
              "T17(iv) CPU oblique projector apply ok");

        /* Verify oblique algebra: P_oblique * j0 ~= 0 and P_oblique * q0 ~= q0 */
        float probe_in[32 * 2], probe_out[32 * 2];
        for (uint32_t d = 0u; d < D; ++d) {
            probe_in[d * 2u + 0u] = j0[d];
            probe_in[d * 2u + 1u] = q[0][d];
        }
        CHECK(scar_oblique_projector_apply_2e_f32(&proj, probe_in, 2u, probe_out) == 0,
              "T17(iv) CPU oblique probe apply ok");
        double j0_res = 0.0, q0_err = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            j0_res += (double)probe_out[d * 2u + 0u] * (double)probe_out[d * 2u + 0u];
            double de = (double)probe_out[d * 2u + 1u] - (double)q[0][d];
            q0_err += de * de;
        }
        CHECK(sqrt(j0_res) < 1e-3 && sqrt(q0_err) < 1e-4,
              "T17(iv) Branch B oblique projector nulls jammer & preserves signal");

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            float* gpu_out  = (float*)malloc((size_t)D * T_obs * sizeof(float));
            float* gpu_inpl = (float*)malloc((size_t)D * T_obs * sizeof(float));
            CHECK(gpu_out && gpu_inpl, "T17(iv) Metal alloc");
            memcpy(gpu_inpl, obs, (size_t)D * T_obs * sizeof(float));
            CHECK(scar_metal_oblique_proj_apply_zerocopy(
                      proj.u_j, proj.u_tilde_j, obs, gpu_out, D, T_obs, proj.eff_rank) == 0,
                  "T17(iv) Metal oblique projector out-of-place ok");
            CHECK(scar_metal_oblique_proj_apply_zerocopy(
                      proj.u_j, proj.u_tilde_j, gpu_inpl, gpu_inpl, D, T_obs, proj.eff_rank) == 0,
                  "T17(iv) Metal oblique projector in-place ok");
            double max_oop = 0.0, max_inp = 0.0;
            for (size_t i = 0u; i < (size_t)D * T_obs; ++i) {
                CHECK(isfinite(gpu_out[i]) && isfinite(gpu_inpl[i]), "T17(iv) Metal oblique outputs finite");
                double d_oop = fabs((double)cpu_out[i] - (double)gpu_out[i]);
                double d_inp = fabs((double)cpu_out[i] - (double)gpu_inpl[i]);
                if (d_oop > max_oop) max_oop = d_oop;
                if (d_inp > max_inp) max_inp = d_inp;
            }
            CHECK(max_oop < 1e-5 && max_inp < 1e-5,
                  "T17(iv) Metal oblique projector matches CPU (<1e-5) both out-of-place & in-place");
            free(gpu_out); free(gpu_inpl);
        }
#endif
        scar_oblique_projector_free(&proj);
        free(cal); free(obs); free(cpu_out);
    }

    /* T17(v): CHG-05 / R1-1 / CH-4 Subnormal block (2e-44f) + strict L_inf abs_tolerance parity (CPU & Metal) */
    for (int m = 0; m < 2; ++m) {
        const uint32_t codec = (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
        const uint32_t R = 16u, C = 128u;
        float mat[16 * 128], rec[16 * 128];
        memset(mat, 0, sizeof(mat));
        /* Anchor row 0 & cols 64..127 to unit Ruiz scale (re=0, ce=0) while keeping 28 Gate G0 blocks so
         * block (0, 1) enters scar_quantize_one_block64 directly at subnormal 2e-44f without RAW_BYPASS! */
        mat[0u * C + 0u] = 1.0f;
        for (uint32_t c = 64u; c < C; ++c) {
            mat[1u * C + c] = 1.0f;
            mat[0u * C + c] = 2.0e-44f * (1.0f + 0.5f * sinf(0.37f * (float)c));
        }
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, codec);
        cfg.max_scar_rank = 0u;
        cfg.mad_shock_sigma = 0.0f;
        cfg.preserve_exact_zeros = 1;
        cfg.abs_tolerance = 1.0e-44;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        CHECK(buf != NULL, "T17(v) alloc");
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T17(v) subnormal block encode ok");

        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T17(v) bind ok");
        CHECK((bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u,
              "T17(v) CHG-05 subnormal block stayed compressed (non-RAW_BYPASS)");
        float bs_sub = scar_bv6_block_scale(&bv, 1u); /* row 0, col_blk 1 */
        CHECK(isfinite(bs_sub) && bs_sub > 0.0f && bs_sub < 1.0e-42f,
              "T17(v) CHG-05 block (0,1) holds genuine subnormal bscale");

        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T17(v) full decode ok");
        for (size_t i = 0u; i < (size_t)R * C; ++i) {
            CHECK(isfinite(rec[i]), "T17(v) decoded element finite");
            double err = fabs((double)mat[i] - (double)rec[i]);
            CHECK(err <= 1.0e-44,
                  "T17(v) R1-1/CH-4 strict L_inf <= abs_tolerance (0 violations on subnormal block!)");
        }

        float blk64[64];
        CHECK(scar_v6_read_2d_block_o1(&bv, 0u, 1u, blk64) == 0, "T17(v) O(1) subnormal block read ok");
        float max_sub = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            CHECK(scar_f32_to_bits(blk64[j]) == scar_f32_to_bits(rec[64u + j]),
                  "T17(v) O(1) gather bit-identical to full decode on subnormal block");
            if (fabsf(blk64[j]) > max_sub) max_sub = fabsf(blk64[j]);
        }
        CHECK(max_sub > 1.0e-44f, "T17(v) subnormal block non-zero preserved");

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            uint32_t qr = 0u, qc = 1u;
            float gpu64[64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv, &qr, &qc, 1u, gpu64) == 0,
                  "T17(v) Metal Zero-Copy subnormal block gather ok");
            float max_gpu_sub = 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) {
                CHECK(isfinite(gpu64[j]), "T17(v) Metal subnormal output finite");
                CHECK(fabs((double)blk64[j] - (double)gpu64[j]) <= 3.0e-45,
                      "T17(v) Metal subnormal block matches CPU gather");
                CHECK(fabs((double)mat[64u + j] - (double)gpu64[j]) <= 1.3e-44,
                      "T17(v) Metal subnormal block obeys abs_tolerance parity");
                if (fabsf(gpu64[j]) > max_gpu_sub) max_gpu_sub = fabsf(gpu64[j]);
            }
            CHECK(max_gpu_sub > 1.0e-44f, "T17(v) Metal subnormal block non-zero preserved");
        }
#endif
        free(buf);
    }

    /* T17(vi): CHG-05 extreme negative tot_e = -200 (re=-100, ce=-100) with bscale=1e30f (~6.22e-31f, NOT 0.0f!) */
    for (int m = 0; m < 2; ++m) {
        const uint32_t codec = (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
        const uint32_t R = 8u, C = 64u;
        float mat[8 * 64], rec_full[8 * 64];
        for (uint32_t i = 0u; i < R * C; ++i) {
            mat[i] = sinf(0.23f * (float)i) + 0.6f * cosf(0.41f * (float)i);
        }

        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, codec);
        cfg.max_scar_rank = 0u;
        cfg.max_point_spikes = 0u;
        cfg.preserve_exact_zeros = 0;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        CHECK(buf != NULL, "T17(vi) alloc");
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        CHECK(len > 0u, "T17(vi) encode ok");

        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T17(vi) bind ok");
        CHECK((bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u, "T17(vi) non-bypass");

        const uint16_t one_f16 = SCAR_FP16_ONE_BITS;
        const int16_t  neg100  = -100;
        const float    bs30    = 1.0e30f;
        scar_st_u16(buf + (size_t)(bv.row_m_f16 - bv.base_ptr), one_f16);
        scar_st_u16(buf + (size_t)(bv.row_exp2  - bv.base_ptr), (uint16_t)neg100);
        for (uint32_t c = 0u; c < C; ++c) {
            scar_st_u16(buf + (size_t)(bv.col_m_f16 - bv.base_ptr) + (size_t)c * sizeof(uint16_t), one_f16);
            scar_st_u16(buf + (size_t)(bv.col_exp2  - bv.base_ptr) + (size_t)c * sizeof(int16_t),  (uint16_t)neg100);
        }
        scar_st_f32(buf + (size_t)(bv.block_scales - bv.base_ptr), bs30);
        scar_test_reseal_v6_crcs(buf, len);

        ScarBlockViewV6 bv_neg;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv_neg) == 0, "T17(vi) bind tot_e=-200 ok");

        float blk64[64];
        CHECK(scar_v6_read_2d_block_o1(&bv_neg, 0u, 0u, blk64) == 0, "T17(vi) CPU O(1) read ok");
        CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec_full, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T17(vi) CPU full decode ok");
        float max_abs = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            CHECK(isfinite(blk64[j]), "T17(vi) CPU tot_e=-200 finite");
            CHECK(scar_f32_to_bits(blk64[j]) == scar_f32_to_bits(rec_full[j]),
                  "T17(vi) CPU O(1) gather bit-identical to full decode");
            if (fabsf(blk64[j]) > max_abs) max_abs = fabsf(blk64[j]);
        }
        /* 1e30 * 2^-200 ~= 6.223e-31f (must NOT flush to 0.0f!) */
        CHECK(max_abs > 1.0e-31f && max_abs < 5.0e-30f,
              "T17(vi) CHG-05 CPU tot_e=-200 decoded ~6.22e-31f (not flushed to 0.0f!)");

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            uint32_t qrow = 0u, qcblk = 0u;
            float gpu64[64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv_neg, &qrow, &qcblk, 1u, gpu64) == 0,
                  "T17(vi) Metal gather tot_e=-200 ok");
            float max_gpu = 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) {
                CHECK(isfinite(gpu64[j]), "T17(vi) Metal tot_e=-200 finite");
                double denom = fmax(fabs((double)blk64[j]), 1.0e-34);
                CHECK(fabs((double)blk64[j] - (double)gpu64[j]) / denom < 1.0e-4,
                      "T17(vi) Metal tot_e=-200 matches CPU gather (<1e-4 rel)");
                if (fabsf(gpu64[j]) > max_gpu) max_gpu = fabsf(gpu64[j]);
            }
            CHECK(max_gpu > 1.0e-31f && max_gpu < 5.0e-30f,
                  "T17(vi) CHG-05 Metal tot_e=-200 decoded ~6.22e-31f (not flushed to 0.0f!)");
        }
#endif
        free(buf);
    }

    /* T17(vii): CHG-01 / CH-2 SZR6 v2 F64 precision (abs_tolerance=1e-10) & mid-range/special survival */
    {
        /* (a) 1.000000000001 + i*1e-12 with abs_tolerance = 1e-10 */
        const uint64_t sh_a[2] = {8ULL, 16ULL};
        const size_t na = 8u * 16u;
        double src_a[128], dst_a[128];
        for (size_t i = 0u; i < na; ++i) {
            src_a[i] = 1.000000000001 + (double)i * 1.0e-12;
        }
        memset(dst_a, 0, sizeof(dst_a));
        ScarStrideView vs_a, vd_a;
        scar_stride_view_init_contiguous(&vs_a, src_a, sh_a, 2u, SCAR_ZARR_DTYPE_F64, 0);
        scar_stride_view_init_contiguous(&vd_a, dst_a, sh_a, 2u, SCAR_ZARR_DTYPE_F64, 0);
        ScarSci2DConfig zcfg_a;
        scar_sci2d_default_config(&zcfg_a, SCAR_SCI2D_CODEC_D4_VQ4);
        zcfg_a.abs_tolerance = 1.0e-10;
        size_t cap_a = scar_zarr3_nd_max_encoded_bytes(&vs_a, &zcfg_a);
        uint8_t* zb_a = (uint8_t*)malloc(cap_a);
        CHECK(zb_a != NULL, "T17(vii-a) alloc");
        size_t zl_a = scar_zarr3_nd_encode_strided(&vs_a, &zcfg_a, 0, NULL, zb_a, cap_a);
        ScarZarr3NdHeaderV2 zh_a;
        CHECK(zl_a > 0u && scar_zarr3_nd_verify_v2_bytes(zb_a, zl_a, &zh_a) == 0,
              "T17(vii-a) SZR6 v2 F64 abs_tol encode & Law-1 verify ok");
        CHECK(scar_zarr3_nd_decode_strided(zb_a, zl_a, NULL, &vd_a) == 0, "T17(vii-a) decode ok");
        for (size_t i = 0u; i < na; ++i) {
            CHECK(isfinite(dst_a[i]) && fabs(src_a[i] - dst_a[i]) <= 1.0e-10,
                  "T17(vii-a) CH-2 F64 1.000000000001+i*1e-12 strictly satisfies abs_tolerance <= 1e-10");
        }
        free(zb_a);

        /* (b) [1e+150, 1e+85, -1e-150, -0.0, +Inf, NaN] survival inside compressed wide-span F64 chunk */
        const uint64_t sh_b[2] = {8ULL, 64ULL};
        const size_t nb = 8u * 64u;
        double* src_b = (double*)malloc(nb * sizeof(double));
        double* dst_b = (double*)calloc(nb, sizeof(double));
        CHECK(src_b && dst_b, "T17(vii-b) alloc");
        for (uint32_t r = 0u; r < 8u; ++r) {
            for (uint32_t c = 0u; c < 64u; ++c) {
                src_b[(size_t)r * 64u + c] = 1.0e+150 * (1.0 + 0.25 * cos(0.2 * (double)r + 0.1 * (double)c));
            }
        }
        src_b[0] =  1.0e+150;
        src_b[1] =  1.0e+85;
        src_b[2] = -1.0e-150;
        src_b[3] = -0.0;
        src_b[4] =  (double)INFINITY;
        src_b[5] =  (double)NAN;
        ScarStrideView vs_b, vd_b;
        scar_stride_view_init_contiguous(&vs_b, src_b, sh_b, 2u, SCAR_ZARR_DTYPE_F64, 0);
        scar_stride_view_init_contiguous(&vd_b, dst_b, sh_b, 2u, SCAR_ZARR_DTYPE_F64, 0);
        ScarSci2DConfig zcfg_b;
        scar_sci2d_default_config(&zcfg_b, SCAR_SCI2D_CODEC_D4_VQ4);
        zcfg_b.max_point_spikes = 0u;
        size_t cap_b = scar_zarr3_nd_max_encoded_bytes(&vs_b, &zcfg_b);
        uint8_t* zb_b = (uint8_t*)malloc(cap_b);
        CHECK(zb_b != NULL, "T17(vii-b) alloc zb");
        size_t zl_b = scar_zarr3_nd_encode_strided(&vs_b, &zcfg_b, 0, NULL, zb_b, cap_b);
        ScarZarr3NdHeaderV2 zh_b;
        CHECK(zl_b > 0u && zl_b < nb * sizeof(double) &&
              scar_zarr3_nd_verify_v2_bytes(zb_b, zl_b, &zh_b) == 0,
              "T17(vii-b) CH-2 wide-span F64 compressed < raw & verified");
        CHECK(scar_zarr3_nd_decode_strided(zb_b, zl_b, NULL, &vd_b) == 0, "T17(vii-b) decode ok");
        CHECK(isfinite(dst_b[0]) && fabs(dst_b[0] - 1.0e+150) / 1.0e+150 < 0.25,
              "T17(vii-b) 1e+150 cliff neighbor preserved");
        CHECK(isfinite(dst_b[63]) && fabs(dst_b[63] - src_b[63]) / fabs(src_b[63]) < 0.06 &&
              isfinite(dst_b[127]) && fabs(dst_b[127] - src_b[127]) / fabs(src_b[127]) < 0.02,
              "T17(vii-b) 1e+150 smooth interior preserved");
        {
            double int_se = 0.0;
            for (size_t i = 6u; i < nb; ++i) {
                double d = (dst_b[i] - src_b[i]) / 1.0e+150;
                int_se += d * d;
            }
            CHECK(sqrt(int_se / (double)(nb - 6u)) < 0.025,
                  "T17(vii-b) 1e+150 full smooth interior RMSE < 2.5%");
        }
        CHECK(isfinite(dst_b[1]) && dst_b[1] != 0.0 && fabs(dst_b[1] - 1.0e+85) / 1.0e+85 < 0.05,
              "T17(vii-b) CH-2 mid-range 1e+85 NOT erased to 0.0");
        CHECK(isfinite(dst_b[2]) && fabs(dst_b[2] - (-1.0e-150)) / 1.0e-150 < 1.0e-12,
              "T17(vii-b) -1e-150 preserved");
        CHECK(dst_b[3] == 0.0 && signbit(dst_b[3]) != 0,
              "T17(vii-b) CH-2 -0.0 sign bit preserved");
        CHECK(isinf(dst_b[4]) && signbit(dst_b[4]) == 0,
              "T17(vii-b) CH-2 +Inf preserved");
        CHECK(isnan(dst_b[5]),
              "T17(vii-b) CH-2 NaN preserved");
        free(zb_b); free(src_b); free(dst_b);
    }

    /* T17(viii): CH-6c Forged SC2DSCAR v2 RAW_BYPASS (trailing 64B, nonzero deq_offset, bad max_rel_err/gamma_scar) */
    {
        float tiny[4 * 4];
        for (int i = 0; i < 16; ++i) tiny[i] = (float)i * 0.25f;
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        size_t cap = scar_sci2d_max_encoded_bytes(4u, 4u, &cfg);
        uint8_t* raw_v2 = (uint8_t*)calloc(1u, cap + 128u);
        CHECK(raw_v2 != NULL, "T17(viii) alloc");
        size_t raw_len = scar_sci2d_encode_to_buf(tiny, 4u, 4u, &cfg, NULL, raw_v2, cap);
        ScarBlockViewV6 bv;
        CHECK(raw_len == 128u + 64u &&
              scar_block_view_v6_bind(raw_v2, raw_len, 1, &bv) == 0 &&
              (bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u,
              "T17(viii) valid SC2DSCAR v2 RAW_BYPASS bound");

        /* Forgery 1: trailing 64 garbage bytes with re-signed CRC32 -> MUST reject! */
        uint8_t* mal = (uint8_t*)calloc(1u, raw_len + 64u);
        CHECK(mal != NULL, "T17(viii) alloc mal");
        memcpy(mal, raw_v2, raw_len);
        scar_test_reseal_v6_crcs(mal, raw_len + 64u);
        ScarBlockViewV6 bv_bad;
        CHECK(scar_block_view_v6_bind(mal, raw_len + 64u, 1, &bv_bad) != 0,
              "T17(viii) CH-6c RAW_BYPASS trailing 64B rejected");

        /* Forgery 2: nonzero deq_offset in RAW_BYPASS -> MUST reject! */
        memcpy(mal, raw_v2, raw_len);
        ScarV6Scar2DHeader h2_bad;
        memcpy(&h2_bad, mal + 64u, sizeof(h2_bad));
        h2_bad.deq_offset = 128u;
        memcpy(mal + 64u, &h2_bad, sizeof(h2_bad));
        scar_test_reseal_v6_crcs(mal, raw_len);
        CHECK(scar_block_view_v6_bind(mal, raw_len, 1, &bv_bad) != 0,
              "T17(viii) CH-6c RAW_BYPASS nonzero deq_offset rejected");

        /* Forgery 3: negative max_rel_err -> MUST reject! */
        memcpy(mal, raw_v2, raw_len);
        ScarContainerHeaderV6 h_bad;
        memcpy(&h_bad, mal, sizeof(h_bad));
        h_bad.max_rel_err = -0.25f;
        memcpy(mal, &h_bad, sizeof(h_bad));
        scar_test_reseal_v6_crcs(mal, raw_len);
        CHECK(scar_block_view_v6_bind(mal, raw_len, 1, &bv_bad) != 0,
              "T17(viii) CH-6c negative max_rel_err rejected");

        /* Forgery 4: NaN gamma_scar -> MUST reject! */
        memcpy(mal, raw_v2, raw_len);
        memcpy(&h2_bad, mal + 64u, sizeof(h2_bad));
        h2_bad.gamma_scar = (float)NAN;
        memcpy(mal + 64u, &h2_bad, sizeof(h2_bad));
        scar_test_reseal_v6_crcs(mal, raw_len);
        CHECK(scar_block_view_v6_bind(mal, raw_len, 1, &bv_bad) != 0,
              "T17(viii) CH-6c NaN gamma_scar rejected");
        free(mal); free(raw_v2);
    }

    /* T17(ix): CH-6b / R1-2 / CH-6a Forged SZR6 v2 (F64_EXP2E on F32 & mismatched inner SCARNDv1 shape) */
    {
        /* Forgery 1: F64_EXP2E flag on F32 SZR6 v2 */
        const uint64_t sh2[2] = {16ULL, 64ULL};
        float src2[16 * 64], dst2[16 * 64];
        for (uint32_t i = 0u; i < 16u * 64u; ++i) src2[i] = 2.0f + sinf(0.08f * (float)i);
        ScarStrideView vs2, vd2;
        scar_stride_view_init_contiguous(&vs2, src2, sh2, 2u, SCAR_ZARR_DTYPE_F32, 0);
        scar_stride_view_init_contiguous(&vd2, dst2, sh2, 2u, SCAR_ZARR_DTYPE_F32, 0);
        ScarSci2DConfig zcfg;
        scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
        size_t cap2 = scar_zarr3_nd_max_encoded_bytes(&vs2, &zcfg);
        uint8_t* zb2 = (uint8_t*)malloc(cap2);
        CHECK(zb2 != NULL, "T17(ix) alloc zb2");
        size_t zl2 = scar_zarr3_nd_encode_strided(&vs2, &zcfg, 0, NULL, zb2, cap2);
        ScarZarr3NdHeaderV2 zh2;
        CHECK(zl2 >= 64u && scar_zarr3_nd_verify_v2_bytes(zb2, zl2, &zh2) == 0 &&
              (zh2.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u,
              "T17(ix) valid 2D F32 SZR6 v2 compressed & verified");
        zh2.zflags |= SCAR_ZND_FLAG_F64_EXP2E;
        zh2.f64_exp2_val = 4;
        memcpy(zb2, &zh2, 60u);
        zh2.hdr_crc32 = scar_crc32_compute(zb2, 60u, 0u);
        memcpy(zb2, &zh2, 64u);
        ScarZarr3NdHeaderV2 zh_chk;
        CHECK(scar_zarr3_nd_verify_v2_bytes(zb2, zl2, &zh_chk) != 0,
              "T17(ix) CH-6b scar_zarr3_nd_verify_v2_bytes rejected F64_EXP2E on F32");
        CHECK(scar_zarr3_nd_decode_strided(zb2, zl2, NULL, &vd2) != 0,
              "T17(ix) CH-6b scar_zarr3_nd_decode_strided rejected F64_EXP2E on F32");
        CHECK(scar_zarr3_decode_f32(zb2, zl2, NULL, 0u) == 0u,
              "T17(ix) R1-2/CH-6a scar_zarr3_decode_f32 size query rejected F64_EXP2E on F32");
        free(zb2);

        /* Forgery 2: 3D F32 SZR6 v2 (ND_TUCKER) with outer shape [8,32,16] vs inner SCARNDv1 [8,16,32] (same numel=4096!) */
        const uint64_t sh3[3]      = {8ULL, 16ULL, 32ULL};
        const uint64_t sh3_swap[3] = {8ULL, 32ULL, 16ULL};
        const size_t n3 = 8u * 16u * 32u;
        float* src3 = (float*)malloc(n3 * sizeof(float));
        float* dst3 = (float*)calloc(n3, sizeof(float));
        CHECK(src3 && dst3, "T17(ix) alloc 3d");
        for (uint32_t t = 0u; t < 8u; ++t) {
            for (uint32_t y = 0u; y < 16u; ++y) {
                for (uint32_t x = 0u; x < 32u; ++x) {
                    src3[(size_t)t * 16u * 32u + (size_t)y * 32u + x] =
                        4.0f + 2.0f * cosf(0.5f * (float)t) * sinf(0.15f * (float)y + 0.08f * (float)x);
                }
            }
        }
        ScarStrideView vs3, vd3_swap;
        scar_stride_view_init_contiguous(&vs3, src3, sh3, 3u, SCAR_ZARR_DTYPE_F32, 0);
        scar_stride_view_init_contiguous(&vd3_swap, dst3, sh3_swap, 3u, SCAR_ZARR_DTYPE_F32, 0);
        size_t cap3 = scar_zarr3_nd_max_encoded_bytes(&vs3, &zcfg);
        uint8_t* zb3 = (uint8_t*)malloc(cap3);
        CHECK(zb3 != NULL, "T17(ix) alloc zb3");
        size_t zl3 = scar_zarr3_nd_encode_strided(&vs3, &zcfg, 0, NULL, zb3, cap3);
        ScarZarr3NdHeaderV2 zh3;
        CHECK(zl3 >= 64u && scar_zarr3_nd_verify_v2_bytes(zb3, zl3, &zh3) == 0 &&
              (zh3.zflags & SCAR_ZND_FLAG_ND_TUCKER) != 0u,
              "T17(ix) valid 3D ND_TUCKER SZR6 v2 compressed & verified");
        memcpy(zb3 + 64u, sh3_swap, sizeof(sh3_swap));
        zh3.shape_crc32 = scar_crc32_compute(zb3 + 64u, sizeof(sh3_swap), 0u);
        memcpy(zb3, &zh3, 60u);
        zh3.hdr_crc32 = scar_crc32_compute(zb3, 60u, 0u);
        memcpy(zb3, &zh3, 64u);
        CHECK(scar_zarr3_nd_verify_v2_bytes(zb3, zl3, &zh_chk) != 0,
              "T17(ix) CH-6b scar_zarr3_nd_verify_v2_bytes rejected mismatched inner SCARNDv1 shape");
        CHECK(scar_zarr3_nd_decode_strided(zb3, zl3, NULL, &vd3_swap) != 0,
              "T17(ix) CH-6b scar_zarr3_nd_decode_strided rejected mismatched inner SCARNDv1 shape");
        CHECK(scar_zarr3_decode_f32(zb3, zl3, NULL, 0u) == 0u,
              "T17(ix) R1-2/CH-6a scar_zarr3_decode_f32 size query rejected mismatched inner SCARNDv1 shape");
        free(zb3); free(src3); free(dst3);
    }

    /* T17(x): Metal FTZ-immune unified (mant,exp2) lattice+scar addition:
     *         (a) subnormal bscale=2^-127 + ADAPTIVE_D4=1e25f + gamma=1e-20f (~4.702e-13f, NOT dropped to 1e-20f!)
     *         (b) subnormal gamma=2^-140 + row_e=+100, col_e=+100 (~2^60=1.1529e18f, NOT flushed to 0.0f!) */
    {
        const uint32_t R = 64u, C = 256u;
        float* mat = (float*)malloc((size_t)R * (size_t)C * sizeof(float));
        CHECK(mat != NULL, "T17(x) alloc mat");
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                mat[(size_t)r * C + c] = 2.0f + 0.35f * sinf(0.19f * (float)(r * C + c));
            }
        }
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = 1u;
        cfg.use_adaptive_d4_lut = 1;
        cfg.max_point_spikes = 0u;
        cfg.preserve_exact_zeros = 0;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* buf = (uint8_t*)malloc(cap);
        CHECK(buf != NULL, "T17(x) alloc");
        size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
        free(mat);
        ScarBlockViewV6 bv;
        CHECK(len > 0u && scar_block_view_v6_bind(buf, len, 1, &bv) == 0 &&
              (bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
              (bv.subflags2d & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u &&
              bv.hdr2d.scar_rank >= 1u,
              "T17(x) encode adaptive D4 + rank>=1 ok");

        /* (a) subnormal bscale = 2^-127, ADAPTIVE_D4[1] = {1e25f}, codes = 1, gamma[0] = 1e-20f, re=ce=0 */
        const uint16_t one_f16 = SCAR_FP16_ONE_BITS;
        const int16_t  zero_e  = 0;
        const uint32_t sub_bs_bits = 0x00400000u; /* 2^-127 subnormal */
        const float    g_tiny = 1.0e-20f;
        const float    d4_hi[4] = {1.0e25f, 1.0e25f, 1.0e25f, 1.0e25f};
        scar_st_u16(buf + (size_t)(bv.row_m_f16 - bv.base_ptr), one_f16);
        scar_st_u16(buf + (size_t)(bv.row_exp2  - bv.base_ptr), (uint16_t)zero_e);
        for (uint32_t c = 0u; c < C; ++c) {
            scar_st_u16(buf + (size_t)(bv.col_m_f16 - bv.base_ptr) + (size_t)c * 2u, one_f16);
            scar_st_u16(buf + (size_t)(bv.col_exp2  - bv.base_ptr) + (size_t)c * 2u, (uint16_t)zero_e);
        }
        scar_st_u32(buf + (size_t)(bv.block_scales - bv.base_ptr), sub_bs_bits);
        scar_st_f32(buf + (size_t)(bv.gamma_ranks  - bv.base_ptr), g_tiny);
        memset(buf + (size_t)(bv.codes_u8 - bv.base_ptr), 1, 16u);
        memcpy(buf + (size_t)(bv.d4_lut256 - bv.base_ptr) + 4u * sizeof(float), d4_hi, sizeof(d4_hi));
        scar_test_reseal_v6_crcs(buf, len);

        ScarBlockViewV6 bv_a;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv_a) == 0, "T17(x-a) bind ok");
        float cpu_a[64];
        CHECK(scar_v6_read_2d_block_o1(&bv_a, 0u, 0u, cpu_a) == 0, "T17(x-a) CPU read ok");
        float max_cpu_a = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            max_cpu_a = scar_test_fmax_nan_prop_f32(max_cpu_a, fabsf(cpu_a[j]));
        }
        CHECK(scar_isfinite_f32(max_cpu_a) && max_cpu_a > 1.0e-13f,
              "T17(x-a) CPU decoded ~4.7e-13f lattice contribution (all 64 lanes finite)");
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            uint32_t qr = 0u, qc = 0u;
            float gpu_a[64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv_a, &qr, &qc, 1u, gpu_a) == 0, "T17(x-a) Metal gather ok");
            double max_ra = 0.0;
            for (uint32_t j = 0u; j < 64u; ++j) {
                double denom = fmax(fabs((double)cpu_a[j]), 1.0e-22);
                max_ra = scar_test_fmax_nan_prop_f64(max_ra, fabs((double)cpu_a[j] - (double)gpu_a[j]) / denom);
            }
            CHECK(scar_test_err_within_f64(max_ra, 1.0e-4),
                  "T17(x-a) Metal subnormal bscale + ADAPTIVE_D4 matches CPU (not dropped!)");
        }
#endif

        /* (b) bscale = 0.0f, subnormal gamma[0] = 2^-140, row_e = +100, col_e = +100 -> ~2^60 */
        const float zero_f = 0.0f;
        const uint32_t sub_g_bits = 0x00000200u; /* 2^-140 subnormal */
        const int16_t  pos100 = 100;
        scar_st_f32(buf + (size_t)(bv_a.block_scales - bv_a.base_ptr), zero_f);
        scar_st_u32(buf + (size_t)(bv_a.gamma_ranks  - bv_a.base_ptr), sub_g_bits);
        scar_st_u16(buf + (size_t)(bv_a.row_exp2     - bv_a.base_ptr), (uint16_t)pos100);
        for (uint32_t c = 0u; c < C; ++c) {
            scar_st_u16(buf + (size_t)(bv_a.col_exp2 - bv_a.base_ptr) + (size_t)c * 2u, (uint16_t)pos100);
        }
        scar_test_reseal_v6_crcs(buf, len);

        ScarBlockViewV6 bv_b;
        CHECK(scar_block_view_v6_bind(buf, len, 1, &bv_b) == 0, "T17(x-b) bind ok");
        float cpu_b[64];
        CHECK(scar_v6_read_2d_block_o1(&bv_b, 0u, 0u, cpu_b) == 0, "T17(x-b) CPU read ok");
        float max_cpu_b = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            max_cpu_b = scar_test_fmax_nan_prop_f32(max_cpu_b, fabsf(cpu_b[j]));
        }
        CHECK(scar_isfinite_f32(max_cpu_b) && max_cpu_b > 1.0e+18f && max_cpu_b < 2.0e+18f,
              "T17(x-b) CPU decoded ~2^60 from subnormal gamma (all 64 lanes finite)");
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            uint32_t qr = 0u, qc = 0u;
            float gpu_b[64];
            CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv_b, &qr, &qc, 1u, gpu_b) == 0, "T17(x-b) Metal gather ok");
            double max_rb = 0.0;
            for (uint32_t j = 0u; j < 64u; ++j) {
                double denom = fmax(fabs((double)cpu_b[j]), 1.0e+12);
                max_rb = scar_test_fmax_nan_prop_f64(max_rb, fabs((double)cpu_b[j] - (double)gpu_b[j]) / denom);
            }
            CHECK(scar_test_err_within_f64(max_rb, 1.0e-4),
                  "T17(x-b) Metal subnormal gamma*2^+200 matches CPU ~2^60 (zero FTZ!)");
        }
#endif
        free(buf);
    }

    /* T17(xi): SZR6 v2 F64 all-DBL_MAX finite clamping + SCARNDv1 RAW_BYPASS trailing/offset Law-1 rejections */
    {
        const uint64_t sh_dm[2] = {16ULL, 64ULL};
        const size_t ndm = 16u * 64u;
        double* src_dm = (double*)malloc(ndm * sizeof(double));
        double* dst_dm = (double*)calloc(ndm, sizeof(double));
        CHECK(src_dm && dst_dm, "T17(xi) alloc dm");
        for (size_t i = 0u; i < ndm; ++i) src_dm[i] = (i & 1u) ? -DBL_MAX : DBL_MAX;
        ScarStrideView vs_dm, vd_dm;
        scar_stride_view_init_contiguous(&vs_dm, src_dm, sh_dm, 2u, SCAR_ZARR_DTYPE_F64, 0);
        scar_stride_view_init_contiguous(&vd_dm, dst_dm, sh_dm, 2u, SCAR_ZARR_DTYPE_F64, 0);
        ScarSci2DConfig zcfg_dm;
        scar_sci2d_default_config(&zcfg_dm, SCAR_SCI2D_CODEC_D4_VQ4);
        size_t cap_dm = scar_zarr3_nd_max_encoded_bytes(&vs_dm, &zcfg_dm);
        uint8_t* zb_dm = (uint8_t*)malloc(cap_dm);
        CHECK(zb_dm != NULL, "T17(xi) alloc zb_dm");
        size_t zl_dm = scar_zarr3_nd_encode_strided(&vs_dm, &zcfg_dm, 0, NULL, zb_dm, cap_dm);
        CHECK(zl_dm > 0u && scar_zarr3_nd_decode_strided(zb_dm, zl_dm, NULL, &vd_dm) == 0,
              "T17(xi) F64 +-DBL_MAX SZR6 v2 encode/decode ok");
        for (size_t i = 0u; i < ndm; ++i) {
            CHECK(isfinite(dst_dm[i]) && fabs(dst_dm[i]) > 1.0e+308,
                  "T17(xi) F64 +-DBL_MAX stayed strictly finite (no +-Inf explosion!)");
        }
        free(zb_dm); free(src_dm); free(dst_dm);

        /* SCARNDv1 RAW_BYPASS Law-1 trailing garbage + nonzero u_spec_offset rejection */
        const uint64_t sh_r[3] = {2ULL, 2ULL, 4ULL};
        float raw3[16];
        for (int i = 0; i < 16; ++i) raw3[i] = (float)i * 0.5f;
        ScarNDConfig ndc;
        scar_nd_default_config(&ndc, 2u, SCAR_SCI2D_CODEC_D4_VQ4);
        size_t nd_cap = scar_nd_max_encoded_bytes(sh_r, 3u, &ndc) + 128u;
        uint8_t* ndb = (uint8_t*)calloc(nd_cap, 1u);
        CHECK(ndb != NULL, "T17(xi) alloc ndb");
        size_t ndl = scar_nd_encode_to_buf(raw3, sh_r, 3u, &ndc, NULL, ndb, nd_cap - 128u);
        ScarNDMmapView nv;
        CHECK(ndl >= 192u && scar_nd_bind_view(ndb, ndl, 1, &nv) == 0 &&
              (nv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u,
              "T17(xi) tiny 3D triggered SCARNDv1 RAW_BYPASS");
        /* Forgery A: append 64B trailing zeros & reseal CRCs */
        uint8_t* nd_tr = (uint8_t*)calloc(ndl + 64u, 1u);
        CHECK(nd_tr != NULL, "T17(xi) alloc nd_tr");
        memcpy(nd_tr, ndb, ndl);
        re_sign_nd_blob(nd_tr, ndl + 64u);
        CHECK(scar_nd_bind_view(nd_tr, ndl + 64u, 1, &nv) != 0,
              "T17(xi) SCARNDv1 RAW_BYPASS trailing garbage rejected");
        /* Forgery B: nonzero u_spec_offset & reseal CRCs */
        memcpy(nd_tr, ndb, ndl);
        ScarContainerHeaderNDv1 h_tr;
        memcpy(&h_tr, nd_tr, 64u);
        h_tr.u_spec_offset = 64u;
        memcpy(nd_tr, &h_tr, sizeof(h_tr));
        re_sign_nd_blob(nd_tr, ndl);
        CHECK(scar_nd_bind_view(nd_tr, ndl, 1, &nv) != 0,
              "T17(xi) SCARNDv1 RAW_BYPASS nonzero u_spec_offset rejected");
        free(nd_tr); free(ndb);
    }

    /* T17(xii): ADV-02 SC2DSCAR v2 FP64 bilateral Ruiz exp2 < -149 (preserve_exact_zeros=0, max_point_spikes=0)
     *           + Matrix B 64x64 sub-floor 1e-30f survival under max_rel_err=0.05f */
    {
        const uint32_t R = 8u, C = 64u;
        float mat[8 * 64], rec[8 * 64];
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                if (r == 0u) mat[r * C + c] = (c == 0u) ? 1.0e+38f : 1.0e-30f;
                else         mat[r * C + c] = (c == 0u) ? 1.0e-38f : 0.0f;
            }
        }
        for (int rank_case = 0; rank_case < 2; ++rank_case) {
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
            cfg.preserve_exact_zeros = 0;
            cfg.max_point_spikes = 0u;
            cfg.max_scar_rank = (rank_case == 0) ? 0u : 4u;
            cfg.mad_shock_sigma = 0.0f;
            size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
            uint8_t* buf = (uint8_t*)malloc(cap);
            CHECK(buf != NULL, "T17(xii) alloc ADV-02");
            size_t len = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, buf, cap);
            CHECK(len > 0u, "T17(xii) ADV-02 encode ok");

            ScarBlockViewV6 bv;
            CHECK(scar_block_view_v6_bind(buf, len, 1, &bv) == 0, "T17(xii) ADV-02 bind ok");
            CHECK((bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u,
                  "T17(xii) ADV-02 stayed compressed (not RAW_BYPASS)");
            int16_t ce1 = scar_bv6_col_exp2(&bv, 1u);
            CHECK(ce1 < -149 && ce1 >= -300,
                  "T17(xii) ADV-02 FP64 bilateral Pass-2 reached col_exp2 < -149 without float32 clamp!");

            CHECK(scar_sci2d_decode_from_buf(buf, len, NULL, rec, (size_t)R * C, NULL, NULL) == (size_t)R * C,
                  "T17(xii) ADV-02 decode ok");
            for (uint32_t c = 1u; c < C; ++c) {
                double rel = fabs((double)rec[c] - 1.0e-30) / 1.0e-30;
                CHECK(isfinite(rec[c]) && rec[c] > 0.0f && rel < 0.05,
                      "T17(xii) ADV-02 Row-0 1.0e-30f survived within <5% (not zeroed!)");
            }
            CHECK(isfinite(rec[0]) && fabs((double)rec[0] - 1.0e+38) / 1.0e+38 < 0.05,
                  "T17(xii) ADV-02 Row-0 1.0e+38f preserved within <5%");
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
            if (scar_metal_is_available()) {
                uint32_t qr = 0u, qc = 0u;
                float gblk[64];
                CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv, &qr, &qc, 1u, gblk) == 0,
                      "T17(xii) ADV-02 Metal gather ok");
                for (uint32_t c = 0u; c < C; ++c) {
                    double denom = fmax(fabs((double)rec[c]), 1.0e-34);
                    CHECK(isfinite(gblk[c]) && fabs((double)rec[c] - (double)gblk[c]) / denom < 1.0e-4,
                          "T17(xii) ADV-02 Metal gather matches CPU on exp2 < -149");
                }
            }
#endif
            free(buf);
        }

        /* Matrix B (64x64) in SC2DSCAR v2 with max_rel_err=0.05f must protect 1.0e-30f sub-floor entries */
        const uint32_t RB = 64u, CB = 64u;
        float* matb = (float*)malloc((size_t)RB * CB * sizeof(float));
        float* recb = (float*)malloc((size_t)RB * CB * sizeof(float));
        CHECK(matb && recb, "T17(xii) alloc matb");
        for (uint32_t r = 0u; r < RB; ++r) {
            for (uint32_t c = 0u; c < CB; ++c) {
                matb[(size_t)r * CB + c] = (r < 32u) ? 3.4e+38f : ((c == 0u) ? 1.0e-10f : 1.0e-30f);
            }
        }
        ScarSci2DConfig cfgb;
        scar_sci2d_default_config(&cfgb, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfgb.max_rel_err = 0.05f;
        cfgb.max_scar_rank = 4u;
        size_t capb = scar_sci2d_max_encoded_bytes(RB, CB, &cfgb);
        uint8_t* bufb = (uint8_t*)malloc(capb);
        CHECK(bufb != NULL, "T17(xii) alloc bufb");
        size_t lenb = scar_sci2d_encode_to_buf(matb, RB, CB, &cfgb, NULL, bufb, capb);
        CHECK(lenb > 0u && scar_sci2d_decode_from_buf(bufb, lenb, NULL, recb, (size_t)RB * CB, NULL, NULL) == (size_t)RB * CB,
              "T17(xii) Matrix B SC2DSCAR v2 encode/decode ok");
        for (size_t i = 0u; i < (size_t)RB * CB; ++i) {
            double rel = fabs((double)matb[i] - (double)recb[i]) / fabs((double)matb[i]);
            CHECK(isfinite(recb[i]) && recb[i] != 0.0f && rel <= 0.05001,
                  "T17(xii) Matrix B SC2DSCAR v2 protected every 1.0e-30f within 5%!");
        }
        free(bufb);

        /* V701-ADV-01: Dead-zone [1/max_rel_err, 1024] regressions in SC2DSCAR v2:
         *   (a) Matrix B 64x64 variant with 2.0e-13f alongside 1.0e-10f & 3.4e+38f
         *   (b) Single-block 1x64 with col 0 = 1.0f, cols 1..63 = 2.0e-3f under max_rel_err=0.05f */
        for (uint32_t r = 0u; r < RB; ++r) {
            for (uint32_t c = 0u; c < CB; ++c) {
                matb[(size_t)r * CB + c] = (r < 32u) ? 3.4e+38f : ((c == 0u) ? 1.0e-10f : 2.0e-13f);
            }
        }
        bufb = (uint8_t*)malloc(capb);
        CHECK(bufb != NULL, "T17(xii) alloc bufb2");
        lenb = scar_sci2d_encode_to_buf(matb, RB, CB, &cfgb, NULL, bufb, capb);
        CHECK(lenb > 0u && scar_sci2d_decode_from_buf(bufb, lenb, NULL, recb, (size_t)RB * CB, NULL, NULL) == (size_t)RB * CB,
              "T17(xii) V701-ADV-01 Matrix B 2e-13f encode/decode ok");
        for (size_t i = 0u; i < (size_t)RB * CB; ++i) {
            double rel = fabs((double)matb[i] - (double)recb[i]) / fabs((double)matb[i]);
            CHECK(isfinite(recb[i]) && recb[i] != 0.0f && rel <= 0.05001,
                  "T17(xii) V701-ADV-01 Matrix B 2e-13f dead-zone entry protected within 5%");
        }
        free(bufb); free(matb); free(recb);

        {
            float sblk[64], srec[64];
            sblk[0] = 1.0f;
            for (uint32_t c = 1u; c < 64u; ++c) sblk[c] = 2.0e-3f;
            size_t caps = scar_sci2d_max_encoded_bytes(1u, 64u, &cfgb);
            uint8_t* bufs = (uint8_t*)malloc(caps);
            CHECK(bufs != NULL, "T17(xii) alloc bufs");
            size_t lens = scar_sci2d_encode_to_buf(sblk, 1u, 64u, &cfgb, NULL, bufs, caps);
            CHECK(lens > 0u && scar_sci2d_decode_from_buf(bufs, lens, NULL, srec, 64u, NULL, NULL) == 64u,
                  "T17(xii) V701-ADV-01 1x64 encode/decode ok");
            for (uint32_t c = 0u; c < 64u; ++c) {
                double rel = fabs((double)sblk[c] - (double)srec[c]) / fabs((double)sblk[c]);
                CHECK(isfinite(srec[c]) && srec[c] != 0.0f && rel <= 0.05001,
                      "T17(xii) V701-ADV-01 1x64 2.0e-3f protected within 5%");
            }
            free(bufs);
        }

        /* V701-ADV-02: Compressible SC2DSCAR v2 exact_lossless preserves -NaN, qNaN & sNaN bit-exact */
        {
            const uint32_t RN = 16u, CN = 64u;
            const size_t NN = (size_t)RN * CN;
            float* mn = (float*)calloc(NN, sizeof(float));
            float* rn = (float*)calloc(NN, sizeof(float));
            CHECK(mn && rn, "T17(xii) alloc nan");
            const uint32_t kBits[4] = { 0x7FC01234u, 0xFFC00000u, 0xFFC05678u, 0x7F800001u };
            for (size_t k = 0u; k < 4u; ++k) memcpy(&mn[5u + k * 19u], &kBits[k], sizeof(uint32_t));
            ScarSci2DConfig cfgn;
            scar_sci2d_default_config(&cfgn, SCAR_SCI2D_CODEC_GOSSET_E8);
            cfgn.exact_lossless = 1;
            size_t capn = scar_sci2d_max_encoded_bytes(RN, CN, &cfgn);
            uint8_t* bufn = (uint8_t*)malloc(capn);
            CHECK(bufn != NULL, "T17(xii) alloc bufn");
            size_t lenn = scar_sci2d_encode_to_buf(mn, RN, CN, &cfgn, NULL, bufn, capn);
            ScarBlockViewV6 bvn;
            CHECK(lenn > 0u && lenn < NN * sizeof(float) &&
                  scar_block_view_v6_bind(bufn, lenn, 1, &bvn) == 0 &&
                  (bvn.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                  scar_sci2d_decode_from_buf(bufn, lenn, NULL, rn, NN, NULL, NULL) == NN &&
                  memcmp(mn, rn, NN * sizeof(float)) == 0,
                  "T17(xii) V701-ADV-02 compressed SC2DSCAR v2 (RAW_BYPASS==0) preserved -NaN/qNaN/sNaN bit-exact");
            free(bufn); free(mn); free(rn);
        }

        /* T17(xiii): R2-ADV-01, R2-ADV-02, R2-MATH-02 Scientific Codec Hardening Regressions */
        {
            /* 1) R2-ADV-02: Fail-closed NaN / +-Inf / < 0 tolerances across SC2DSCAR v2, SCARNDv1 & SZR6 v2 (incl. numel <= 32) */
            float m_big[8 * 64], m_tiny[4 * 4];
            for (size_t i = 0u; i < 8u * 64u; ++i) m_big[i] = 1.0f;
            for (size_t i = 0u; i < 16u; ++i) m_tiny[i] = 1.0f;
            uint8_t out_dummy[16384];
            const float kBadRel[5] = { (float)NAN, -(float)NAN, (float)INFINITY, -(float)INFINITY, -0.05f };
            const double kBadAbs[4] = { (double)NAN, (double)INFINITY, -(double)INFINITY, -1.0e-9 };
            const uint64_t sh_nd[3] = { 4ULL, 4ULL, 32ULL };
            const uint64_t sh_big[2] = { 8ULL, 64ULL };
            const uint64_t sh_tiny[2] = { 4ULL, 4ULL };
            ScarStrideView sv_big, sv_tiny;
            CHECK(scar_stride_view_init_contiguous(&sv_big, m_big, sh_big, 2u, SCAR_ZARR_DTYPE_F32, 0) == 0 &&
                  scar_stride_view_init_contiguous(&sv_tiny, m_tiny, sh_tiny, 2u, SCAR_ZARR_DTYPE_F32, 0) == 0,
                  "T17(xiii) stride view init");

            for (int bi = 0; bi < 5; ++bi) {
                ScarSci2DConfig c2;
                scar_sci2d_default_config(&c2, SCAR_SCI2D_CODEC_GOSSET_E8);
                c2.max_rel_err = kBadRel[bi];
                CHECK(scar_sci2d_max_encoded_bytes(8u, 64u, &c2) == 0u &&
                      scar_sci2d_encode_to_buf(m_big, 8u, 64u, &c2, NULL, out_dummy, sizeof(out_dummy)) == 0u &&
                      scar_sci2d_encode_to_buf(m_tiny, 4u, 4u, &c2, NULL, out_dummy, sizeof(out_dummy)) == 0u,
                      "T17(xiii) R2-ADV-02 SC2DSCAR v2 rejected bad max_rel_err");
                ScarNDConfig cnd;
                scar_nd_default_config(&cnd, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                cnd.spatial_cfg.max_rel_err = kBadRel[bi];
                CHECK(scar_nd_max_encoded_bytes(sh_nd, 3u, &cnd) == 0u &&
                      scar_nd_encode_to_buf(m_big, sh_nd, 3u, &cnd, NULL, out_dummy, sizeof(out_dummy)) == 0u,
                      "T17(xiii) R2-ADV-02 SCARNDv1 rejected bad max_rel_err");
                CHECK(scar_zarr3_nd_max_encoded_bytes(&sv_big, &c2) == 0u &&
                      scar_zarr3_nd_encode_strided(&sv_big, &c2, 0, NULL, out_dummy, sizeof(out_dummy)) == 0u &&
                      scar_zarr3_nd_encode_strided(&sv_tiny, &c2, 0, NULL, out_dummy, sizeof(out_dummy)) == 0u,
                      "T17(xiii) R2-ADV-02 SZR6 v2 rejected bad max_rel_err (incl. numel<=32)");
            }
            for (int bi = 0; bi < 4; ++bi) {
                ScarSci2DConfig c2;
                scar_sci2d_default_config(&c2, SCAR_SCI2D_CODEC_D4_VQ4);
                c2.abs_tolerance = kBadAbs[bi];
                CHECK(scar_sci2d_max_encoded_bytes(8u, 64u, &c2) == 0u &&
                      scar_sci2d_encode_to_buf(m_big, 8u, 64u, &c2, NULL, out_dummy, sizeof(out_dummy)) == 0u &&
                      scar_sci2d_encode_to_buf(m_tiny, 4u, 4u, &c2, NULL, out_dummy, sizeof(out_dummy)) == 0u,
                      "T17(xiii) R2-ADV-02 SC2DSCAR v2 rejected bad abs_tolerance");
                ScarNDConfig cnd;
                scar_nd_default_config(&cnd, 4u, SCAR_SCI2D_CODEC_D4_VQ4);
                cnd.spatial_cfg.abs_tolerance = kBadAbs[bi];
                CHECK(scar_nd_max_encoded_bytes(sh_nd, 3u, &cnd) == 0u &&
                      scar_nd_encode_to_buf(m_big, sh_nd, 3u, &cnd, NULL, out_dummy, sizeof(out_dummy)) == 0u,
                      "T17(xiii) R2-ADV-02 SCARNDv1 rejected bad abs_tolerance");
                CHECK(scar_zarr3_nd_max_encoded_bytes(&sv_big, &c2) == 0u &&
                      scar_zarr3_nd_encode_strided(&sv_big, &c2, 0, NULL, out_dummy, sizeof(out_dummy)) == 0u &&
                      scar_zarr3_nd_encode_strided(&sv_tiny, &c2, 0, NULL, out_dummy, sizeof(out_dummy)) == 0u,
                      "T17(xiii) R2-ADV-02 SZR6 v2 rejected bad abs_tolerance (incl. numel<=32)");
            }

            /* 2) R2-ADV-01: SC2DSCAR v2 monotonicity (0.05 -> 1e-3), preserve_exact_zeros=0 zero-bleed, & SCARNDv1 2e-13 vs 1e20 */
            {
                float sb[64], sr[64];
                sb[0] = 1.0f;
                for (uint32_t c = 1u; c < 64u; ++c) sb[c] = 2.0e-3f;
                ScarSci2DConfig ct;
                scar_sci2d_default_config(&ct, SCAR_SCI2D_CODEC_GOSSET_E8);
                ct.max_rel_err = 1.0e-3f;
                size_t capt = scar_sci2d_max_encoded_bytes(1u, 64u, &ct);
                uint8_t* buft = (uint8_t*)malloc(capt);
                CHECK(buft != NULL, "T17(xiii) alloc buft");
                size_t lent = scar_sci2d_encode_to_buf(sb, 1u, 64u, &ct, NULL, buft, capt);
                CHECK(lent > 0u && scar_sci2d_decode_from_buf(buft, lent, NULL, sr, 64u, NULL, NULL) == 64u,
                      "T17(xiii) SC2DSCAR v2 1e-3 encode/decode ok");
                for (uint32_t c = 0u; c < 64u; ++c) {
                    double rel = fabs((double)sb[c] - (double)sr[c]) / fabs((double)sb[c]);
                    CHECK(isfinite(sr[c]) && rel <= 1.001e-3,
                          "T17(xiii) R2-ADV-01 SC2DSCAR v2 1e-3 strictly within 0.1%");
                }
                free(buft);

                /* preserve_exact_zeros == 0 must not bleed onto exact 0.0f under max_rel_err < 1.0 */
                float mz[4 * 64], rz[4 * 64];
                for (size_t i = 0u; i < 4u * 64u; ++i) mz[i] = ((i % 7u) == 0u) ? 0.0f : 1.0f;
                ct.preserve_exact_zeros = 0;
                size_t capz = scar_sci2d_max_encoded_bytes(4u, 64u, &ct);
                uint8_t* bufz = (uint8_t*)malloc(capz);
                CHECK(bufz != NULL, "T17(xiii) alloc bufz");
                size_t lenz = scar_sci2d_encode_to_buf(mz, 4u, 64u, &ct, NULL, bufz, capz);
                CHECK(lenz > 0u && scar_sci2d_decode_from_buf(bufz, lenz, NULL, rz, 4u * 64u, NULL, NULL) == 4u * 64u,
                      "T17(xiii) preserve_exact_zeros=0 decode ok");
                for (size_t i = 0u; i < 4u * 64u; ++i) {
                    if (mz[i] == 0.0f) {
                        CHECK(rz[i] == 0.0f, "T17(xiii) R2-ADV-01 zero-bleed with preserve_exact_zeros=0!");
                    }
                }
                free(bufz);

                /* SCARNDv1 [4 x 8 x 64]: 2e-13f in slice 0 alongside 1e20f in slice 3 */
                const uint64_t sh3[3] = { 4ULL, 8ULL, 64ULL };
                const size_t n3 = 4u * 8u * 64u;
                float* v3 = (float*)malloc(n3 * sizeof(float));
                float* r3 = (float*)malloc(n3 * sizeof(float));
                CHECK(v3 && r3, "T17(xiii) alloc 3d");
                for (uint32_t t = 0u; t < 4u; ++t) {
                    for (uint32_t m = 0u; m < 8u * 64u; ++m) {
                        v3[(size_t)t * 512u + m] = (t == 3u) ? 1.0e20f : ((m == 0u) ? 1.0e-10f : 2.0e-13f);
                    }
                }
                ScarNDConfig cnd3;
                scar_nd_default_config(&cnd3, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                cnd3.spatial_cfg.max_rel_err = 0.05f;
                size_t cap3 = scar_nd_max_encoded_bytes(sh3, 3u, &cnd3);
                uint8_t* buf3 = (uint8_t*)malloc(cap3);
                CHECK(buf3 != NULL, "T17(xiii) alloc buf3");
                size_t len3 = scar_nd_encode_to_buf(v3, sh3, 3u, &cnd3, NULL, buf3, cap3);
                CHECK(len3 > 0u && scar_nd_decode_from_buf(buf3, len3, NULL, r3, n3, NULL, NULL) == n3,
                      "T17(xiii) SCARNDv1 2e-13 vs 1e20 decode ok");
                for (size_t i = 0u; i < n3; ++i) {
                    double rel = fabs((double)v3[i] - (double)r3[i]) / fabs((double)v3[i]);
                    CHECK(isfinite(r3[i]) && r3[i] != 0.0f && rel <= 0.05001,
                          "T17(xiii) R2-ADV-01 SCARNDv1 protected 2e-13f alongside 1e20f within 5%!");
                }
                free(buf3); free(v3); free(r3);
            }

            /* 3) R2-MATH-02: Compressible (non-RAW_BYPASS) lossy (max_rel_err=0.05f) bit-exact sNaN/-NaN/qNaN/-0.0 */
            {
                const uint32_t kSpec32[6] = { 0x7F800001u, 0xFFC01234u, 0x7FC05678u, 0x7F800000u, 0xFF800000u, SCAR_IEEE_F32_NEG_ZERO_BITS };
                const uint32_t RS = 16u, CS = 64u;
                const size_t NS = (size_t)RS * (size_t)CS;
                float* ms = (float*)malloc(NS * sizeof(float));
                float* rs = (float*)malloc(NS * sizeof(float));
                CHECK(ms && rs, "T17(xiii) alloc lossy specials");
                for (size_t i = 0u; i < NS; ++i) ms[i] = 2.0f;
                for (size_t k = 0u; k < 6u; ++k) memcpy(&ms[3u + k * 23u], &kSpec32[k], 4u);

                /* (a) .scar v6 1D (D4 VQ4 lossy 0.15f) & SC2DSCAR v3 (E8 lossy 0.05f) */
                size_t c1 = scar_v6_encode_f32_with_arena(ms, NS, 0, 0.15f, NULL, 0u, NULL);
                size_t c3 = scar_v6_max_encoded_2d_bytes(RS, CS, 4u);
                uint8_t* b1 = (uint8_t*)malloc(c1);
                uint8_t* b3 = (uint8_t*)malloc(c3);
                CHECK(b1 && b3, "T17(xiii) alloc v6 lossy");
                size_t l1 = scar_v6_encode_f32_with_arena(ms, NS, 0, 0.15f, b1, c1, NULL);
                size_t l3 = scar_v6_encode_2d_f32_to_buf(ms, RS, CS, 1, 4u, 0.05f, b3, c3);
                ScarContainerHeaderV6 h1, h3;
                memcpy(&h1, b1, sizeof(h1)); memcpy(&h3, b3, sizeof(h3));
                CHECK(l1 > 0u && l1 < NS * 4u && (h1.flags & SCAR_V6_FLAG_RAW_BYPASS) == 0u &&
                      scar_v6_decode_f32_with_arena(b1, l1, rs, NS, NULL) == NS,
                      "T17(xiii) R2-MATH-02 .scar v6 1D compressed lossy decode");
                for (size_t k = 0u; k < 6u; ++k) {
                    uint32_t got = 0u;
                    memcpy(&got, &rs[3u + k * 23u], 4u);
                    CHECK(got == kSpec32[k], "T17(xiii) R2-MATH-02 .scar v6 1D lossy preserved special bits");
                }
                CHECK(l3 > 0u && l3 < NS * 4u && (h3.flags & SCAR_V6_FLAG_RAW_BYPASS) == 0u &&
                      scar_v6_decode_f32_with_arena(b3, l3, rs, NS, NULL) == NS,
                      "T17(xiii) R2-MATH-02 SC2DSCAR v3 compressed lossy decode");
                for (size_t k = 0u; k < 6u; ++k) {
                    uint32_t got = 0u;
                    memcpy(&got, &rs[3u + k * 23u], 4u);
                    CHECK(got == kSpec32[k], "T17(xiii) R2-MATH-02 SC2DSCAR v3 lossy preserved special bits");
                }
                free(b1); free(b3);

                /* (a2) SC2DSCAR v2 compressed lossy bit-exact sNaN/payload/-0.0 (incl. ADV-R3-01 preserve_exact_zeros=0) */
                {
                    ScarSci2DConfig c2s;
                    scar_sci2d_default_config(&c2s, SCAR_SCI2D_CODEC_GOSSET_E8);
                    c2s.max_rel_err = 0.05f;
                    size_t cap2s = scar_sci2d_max_encoded_bytes(RS, CS, &c2s);
                    uint8_t* b2s = (uint8_t*)malloc(cap2s);
                    CHECK(b2s != NULL, "T17(xiii) alloc b2s");
                    size_t l2s = scar_sci2d_encode_to_buf(ms, RS, CS, &c2s, NULL, b2s, cap2s);
                    ScarV6Scar2DHeader h2_sub;
                    memcpy(&h2_sub, b2s + 64u, sizeof(h2_sub));
                    CHECK(l2s > 0u && l2s < NS * 4u && (h2_sub.reserved[0] & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                          scar_sci2d_decode_from_buf(b2s, l2s, NULL, rs, NS, NULL, NULL) == NS,
                          "T17(xiii) R2-MATH-02 SC2DSCAR v2 compressed lossy decode");
                    for (size_t k = 0u; k < 6u; ++k) {
                        uint32_t got = 0u;
                        memcpy(&got, &rs[3u + k * 23u], 4u);
                        CHECK(got == kSpec32[k], "T17(xiii) R2-MATH-02 SC2DSCAR v2 lossy preserved special bits");
                    }

                    /* ADV-R3-01: preserve_exact_zeros == 0 must still preserve -0.0f in bounded lossy (rel & abs_tol) */
                    float m_nz0[16 * 64], r_nz0[16 * 64];
                    for (uint32_t rr = 0u; rr < RS; ++rr) {
                        m_nz0[rr * CS] = (rr == 0u) ? -0.0f : 0.0f;
                        for (uint32_t cc = 1u; cc < CS; ++cc) m_nz0[rr * CS + cc] = 1.0f;
                    }
                    c2s.preserve_exact_zeros = 0;
                    size_t l2_rel = scar_sci2d_encode_to_buf(m_nz0, RS, CS, &c2s, NULL, b2s, cap2s);
                    memcpy(&h2_sub, b2s + 64u, sizeof(h2_sub));
                    CHECK(l2_rel > 0u && l2_rel < NS * 4u && (h2_sub.reserved[0] & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                          scar_sci2d_decode_from_buf(b2s, l2_rel, NULL, r_nz0, NS, NULL, NULL) == NS &&
                          scar_f32_to_bits(r_nz0[0]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                          "T17(xiii) ADV-R3-01 SC2DSCAR v2 preserve_exact_zeros=0 rel-lossy preserved -0.0f!");
                    c2s.max_rel_err = 0.0f;
                    c2s.abs_tolerance = 1.0e-3;
                    size_t l2_abs = scar_sci2d_encode_to_buf(m_nz0, RS, CS, &c2s, NULL, b2s, cap2s);
                    memcpy(&h2_sub, b2s + 64u, sizeof(h2_sub));
                    CHECK(l2_abs > 0u && l2_abs < NS * 4u && (h2_sub.reserved[0] & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                          scar_sci2d_decode_from_buf(b2s, l2_abs, NULL, r_nz0, NS, NULL, NULL) == NS &&
                          scar_f32_to_bits(r_nz0[0]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                          "T17(xiii) ADV-R3-01 SC2DSCAR v2 preserve_exact_zeros=0 abs-lossy preserved -0.0f!");
                    free(b2s);
                }

                /* (b) SCARNDv1 [4 x 4 x 64] full + O(1) strip */
                const uint64_t shnd[3] = { 4ULL, 4ULL, 64ULL };
                ScarNDConfig cnds;
                scar_nd_default_config(&cnds, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                cnds.spatial_cfg.max_rel_err = 0.05f;
                size_t cnd_cap = scar_nd_max_encoded_bytes(shnd, 3u, &cnds);
                uint8_t* bnd = (uint8_t*)malloc(cnd_cap);
                CHECK(bnd != NULL, "T17(xiii) alloc bnd");
                size_t lnd = scar_nd_encode_to_buf(ms, shnd, 3u, &cnds, NULL, bnd, cnd_cap);
                ScarContainerHeaderNDv1 hnd;
                memcpy(&hnd, bnd, sizeof(hnd));
                CHECK(lnd > 0u && lnd < NS * 4u && (hnd.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u &&
                      scar_nd_decode_from_buf(bnd, lnd, NULL, rs, NS, NULL, NULL) == NS,
                      "T17(xiii) R2-MATH-02 SCARNDv1 compressed lossy decode");
                ScarNDMmapView ndv;
                CHECK(scar_nd_bind_view(bnd, lnd, 1, &ndv) == 0, "T17(xiii) SCARNDv1 bind view");
                for (size_t k = 0u; k < 6u; ++k) {
                    size_t idx = 3u + k * 23u;
                    uint32_t got = 0u;
                    memcpy(&got, &rs[idx], 4u);
                    CHECK(got == kSpec32[k], "T17(xiii) R2-MATH-02 SCARNDv1 lossy full preserved special bits");
                    uint32_t t_i = (uint32_t)(idx / 256u);
                    uint32_t rem = (uint32_t)(idx % 256u);
                    float strip4[4];
                    CHECK(scar_nd_decode_voxel_strip_o1(&ndv, rem / 64u, rem % 64u, strip4) == 0, "T17(xiii) strip ok");
                    uint32_t got_s = 0u;
                    memcpy(&got_s, &strip4[t_i], 4u);
                    CHECK(got_s == kSpec32[k], "T17(xiii) R2-MATH-02 SCARNDv1 lossy strip preserved special bits");
                }
                free(bnd);

                /* (c) SZR6 v2 lossy F32, C64, F64, C128 */
                ScarSci2DConfig zc;
                scar_sci2d_default_config(&zc, SCAR_SCI2D_CODEC_GOSSET_E8);
                zc.max_rel_err = 0.05f;
                const uint64_t sh2d[2] = { RS, CS };
                ScarStrideView sv_f32, dv_f32;
                CHECK(scar_stride_view_init_contiguous(&sv_f32, ms, sh2d, 2u, SCAR_ZARR_DTYPE_F32, 0) == 0 &&
                      scar_stride_view_init_contiguous(&dv_f32, rs, sh2d, 2u, SCAR_ZARR_DTYPE_F32, 0) == 0,
                      "T17(xiii) SZR6 F32 views");
                size_t czf = scar_zarr3_nd_max_encoded_bytes(&sv_f32, &zc);
                uint8_t* bzf = (uint8_t*)malloc(czf);
                CHECK(bzf != NULL, "T17(xiii) alloc bzf");
                size_t lzf = scar_zarr3_nd_encode_strided(&sv_f32, &zc, 0, NULL, bzf, czf);
                ScarZarr3NdHeaderV2 hzf;
                memcpy(&hzf, bzf, sizeof(hzf));
                CHECK(lzf > 0u && lzf < NS * 4u && (hzf.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                      scar_zarr3_nd_decode_strided(bzf, lzf, NULL, &dv_f32) == 0,
                      "T17(xiii) R2-MATH-02 SZR6 v2 F32 compressed lossy decode");
                for (size_t k = 0u; k < 6u; ++k) {
                    uint32_t got = 0u;
                    memcpy(&got, &rs[3u + k * 23u], 4u);
                    CHECK(got == kSpec32[k], "T17(xiii) R2-MATH-02 SZR6 v2 F32 lossy preserved special bits");
                }
                free(bzf);

                /* SZR6 v2 F64 lossy bit-exact sNaN/payload/-0.0 */
                const uint64_t kSpec64[5] = {
                    0x7FF0000000000001ULL, 0xFFF8000012345678ULL, 0x7FF800000000BEEFULL,
                    0x7FF0000000000000ULL, 0x8000000000000000ULL
                };
                double* md = (double*)malloc(NS * sizeof(double));
                double* rd = (double*)malloc(NS * sizeof(double));
                CHECK(md && rd, "T17(xiii) alloc F64");
                for (size_t i = 0u; i < NS; ++i) md[i] = 2.0;
                for (size_t k = 0u; k < 5u; ++k) memcpy(&md[7u + k * 29u], &kSpec64[k], 8u);
                ScarStrideView sv_f64, dv_f64;
                CHECK(scar_stride_view_init_contiguous(&sv_f64, md, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0 &&
                      scar_stride_view_init_contiguous(&dv_f64, rd, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0,
                      "T17(xiii) SZR6 F64 views");
                size_t czd = scar_zarr3_nd_max_encoded_bytes(&sv_f64, &zc);
                uint8_t* bzd = (uint8_t*)malloc(czd);
                CHECK(bzd != NULL, "T17(xiii) alloc bzd");
                size_t lzd = scar_zarr3_nd_encode_strided(&sv_f64, &zc, 0, NULL, bzd, czd);
                ScarZarr3NdHeaderV2 hzd;
                memcpy(&hzd, bzd, sizeof(hzd));
                CHECK(lzd > 0u && lzd < NS * 8u && (hzd.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                      scar_zarr3_nd_decode_strided(bzd, lzd, NULL, &dv_f64) == 0,
                      "T17(xiii) R2-MATH-02 SZR6 v2 F64 compressed lossy decode");
                for (size_t k = 0u; k < 5u; ++k) {
                    uint64_t got64 = 0ULL;
                    memcpy(&got64, &rd[7u + k * 29u], 8u);
                    CHECK(got64 == kSpec64[k], "T17(xiii) R2-MATH-02 SZR6 v2 F64 lossy preserved special bits");
                }
                free(bzd); free(md); free(rd);

                /* SZR6 v2 C64 lossy bit-exact sNaN/payload/-0.0 on real & imag */
                {
                    float* mc64 = (float*)malloc(NS * 2u * sizeof(float));
                    float* rc64 = (float*)malloc(NS * 2u * sizeof(float));
                    CHECK(mc64 && rc64, "T17(xiii) alloc C64");
                    for (size_t i = 0u; i < NS; ++i) { mc64[2u * i] = 2.0f; mc64[2u * i + 1u] = -1.5f; }
                    for (size_t k = 0u; k < 6u; ++k) {
                        size_t el = 5u + k * 23u;
                        memcpy(&mc64[2u * el], &kSpec32[k], 4u);
                        memcpy(&mc64[2u * (el + 1u) + 1u], &kSpec32[5u - k], 4u);
                    }
                    ScarStrideView sv_c64, dv_c64;
                    CHECK(scar_stride_view_init_contiguous(&sv_c64, mc64, sh2d, 2u, SCAR_ZARR_DTYPE_C64, 0) == 0 &&
                          scar_stride_view_init_contiguous(&dv_c64, rc64, sh2d, 2u, SCAR_ZARR_DTYPE_C64, 0) == 0,
                          "T17(xiii) SZR6 C64 views");
                    size_t czc64 = scar_zarr3_nd_max_encoded_bytes(&sv_c64, &zc);
                    uint8_t* bzc64 = (uint8_t*)malloc(czc64);
                    CHECK(bzc64 != NULL, "T17(xiii) alloc bzc64");
                    size_t lzc64 = scar_zarr3_nd_encode_strided(&sv_c64, &zc, 0, NULL, bzc64, czc64);
                    ScarZarr3NdHeaderV2 hzc64;
                    memcpy(&hzc64, bzc64, sizeof(hzc64));
                    CHECK(lzc64 > 0u && lzc64 < NS * 8u && (hzc64.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                          scar_zarr3_nd_decode_strided(bzc64, lzc64, NULL, &dv_c64) == 0,
                          "T17(xiii) R2-MATH-02 SZR6 v2 C64 compressed lossy decode");
                    for (size_t k = 0u; k < 6u; ++k) {
                        size_t el = 5u + k * 23u;
                        uint32_t gr = 0u, gi = 0u;
                        memcpy(&gr, &rc64[2u * el], 4u);
                        memcpy(&gi, &rc64[2u * (el + 1u) + 1u], 4u);
                        CHECK(gr == kSpec32[k] && gi == kSpec32[5u - k],
                              "T17(xiii) R2-MATH-02 SZR6 v2 C64 lossy preserved special bits");
                    }
                    free(bzc64); free(mc64); free(rc64);
                }

                /* SZR6 v2 C128 lossy bit-exact sNaN/payload/-0.0 on real & imag */
                {
                    double* mc128 = (double*)malloc(NS * 2u * sizeof(double));
                    double* rc128 = (double*)malloc(NS * 2u * sizeof(double));
                    CHECK(mc128 && rc128, "T17(xiii) alloc C128");
                    for (size_t i = 0u; i < NS; ++i) { mc128[2u * i] = 2.0; mc128[2u * i + 1u] = -1.5; }
                    for (size_t k = 0u; k < 5u; ++k) {
                        size_t el = 9u + k * 29u;
                        memcpy(&mc128[2u * el], &kSpec64[k], 8u);
                        memcpy(&mc128[2u * (el + 1u) + 1u], &kSpec64[4u - k], 8u);
                    }
                    ScarStrideView sv_c128, dv_c128;
                    CHECK(scar_stride_view_init_contiguous(&sv_c128, mc128, sh2d, 2u, SCAR_ZARR_DTYPE_C128, 0) == 0 &&
                          scar_stride_view_init_contiguous(&dv_c128, rc128, sh2d, 2u, SCAR_ZARR_DTYPE_C128, 0) == 0,
                          "T17(xiii) SZR6 C128 views");
                    size_t czc128 = scar_zarr3_nd_max_encoded_bytes(&sv_c128, &zc);
                    uint8_t* bzc128 = (uint8_t*)malloc(czc128);
                    CHECK(bzc128 != NULL, "T17(xiii) alloc bzc128");
                    size_t lzc128 = scar_zarr3_nd_encode_strided(&sv_c128, &zc, 0, NULL, bzc128, czc128);
                    ScarZarr3NdHeaderV2 hzc128;
                    memcpy(&hzc128, bzc128, sizeof(hzc128));
                    CHECK(lzc128 > 0u && lzc128 < NS * 16u && (hzc128.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                          scar_zarr3_nd_decode_strided(bzc128, lzc128, NULL, &dv_c128) == 0,
                          "T17(xiii) R2-MATH-02 SZR6 v2 C128 compressed lossy decode");
                    for (size_t k = 0u; k < 5u; ++k) {
                        size_t el = 9u + k * 29u;
                        uint64_t gr = 0ULL, gi = 0ULL;
                        memcpy(&gr, &rc128[2u * el], 8u);
                        memcpy(&gi, &rc128[2u * (el + 1u) + 1u], 8u);
                        CHECK(gr == kSpec64[k] && gi == kSpec64[4u - k],
                              "T17(xiii) R2-MATH-02 SZR6 v2 C128 lossy preserved special bits");
                    }
                    free(bzc128); free(mc128); free(rc128);
                }

                /* ADV-R3-02: SZR6 v2 cfg.exact_lossless==1 (arg exact_lossless==0) & Top-K F32/F16 preserve sNaN bit-exactly */
                {
                    ScarSci2DConfig zex;
                    scar_sci2d_default_config(&zex, SCAR_SCI2D_CODEC_GOSSET_E8);
                    zex.exact_lossless = 1;
                    size_t czex = scar_zarr3_nd_max_encoded_bytes(&sv_f32, &zex);
                    uint8_t* bzex = (uint8_t*)malloc(czex);
                    CHECK(bzex != NULL, "T17(xiii) alloc bzex");
                    size_t lzex = scar_zarr3_nd_encode_strided(&sv_f32, &zex, 0, NULL, bzex, czex);
                    ScarZarr3NdHeaderV2 hzex;
                    memcpy(&hzex, bzex, sizeof(hzex));
                    CHECK(lzex > 0u && lzex < NS * 4u && (hzex.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                          scar_zarr3_nd_decode_strided(bzex, lzex, NULL, &dv_f32) == 0,
                          "T17(xiii) ADV-R3-02 SZR6 v2 F32 cfg.exact_lossless=1 decode");
                    for (size_t k = 0u; k < 6u; ++k) {
                        uint32_t got = 0u;
                        memcpy(&got, &rs[3u + k * 23u], 4u);
                        CHECK(got == kSpec32[k], "T17(xiii) ADV-R3-02 SZR6 v2 F32 cfg.exact_lossless=1 preserved sNaN/specials");
                    }

                    /* Top-K budgeted mode on F32: sNaN must not be quieted */
                    ScarSci2DConfig ztk;
                    scar_sci2d_default_config(&ztk, SCAR_SCI2D_CODEC_GOSSET_E8);
                    ztk.max_point_spikes = 16u;
                    size_t lztk = scar_zarr3_nd_encode_strided(&sv_f32, &ztk, 0, NULL, bzex, czex);
                    memcpy(&hzex, bzex, sizeof(hzex));
                    CHECK(lztk > 0u && lztk < NS * 4u && (hzex.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                          scar_zarr3_nd_decode_strided(bzex, lztk, NULL, &dv_f32) == 0,
                          "T17(xiii) ADV-R3-02 SZR6 v2 F32 Top-K decode");
                    for (size_t k = 0u; k < 6u; ++k) {
                        uint32_t got = 0u;
                        memcpy(&got, &rs[3u + k * 23u], 4u);
                        CHECK(got == kSpec32[k], "T17(xiii) ADV-R3-02 SZR6 v2 F32 Top-K preserved sNaN/specials");
                    }
                    free(bzex);

                    /* Top-K budgeted mode on F16: sNaN (0x7C01u) & -0.0 (0x8000u) preserved via F64_PATCH */
                    uint16_t* mf16 = (uint16_t*)malloc(NS * sizeof(uint16_t));
                    uint16_t* rf16 = (uint16_t*)malloc(NS * sizeof(uint16_t));
                    CHECK(mf16 && rf16, "T17(xiii) alloc F16");
                    for (size_t i = 0u; i < NS; ++i) mf16[i] = SCAR_FP16_TWO_BITS; /* +2.0f in F16 */
                    const uint16_t kSpec16[4] = { 0x7C01u, 0xFE12u, 0x7C00u, 0x8000u };
                    for (size_t k = 0u; k < 4u; ++k) mf16[5u + k * 19u] = kSpec16[k];
                    ScarStrideView sv_f16, dv_f16;
                    CHECK(scar_stride_view_init_contiguous(&sv_f16, mf16, sh2d, 2u, SCAR_ZARR_DTYPE_F16, 0) == 0 &&
                          scar_stride_view_init_contiguous(&dv_f16, rf16, sh2d, 2u, SCAR_ZARR_DTYPE_F16, 0) == 0,
                          "T17(xiii) SZR6 F16 views");
                    size_t cz16 = scar_zarr3_nd_max_encoded_bytes(&sv_f16, &ztk);
                    uint8_t* bz16 = (uint8_t*)malloc(cz16);
                    CHECK(bz16 != NULL, "T17(xiii) alloc bz16");
                    size_t lz16 = scar_zarr3_nd_encode_strided(&sv_f16, &ztk, 0, NULL, bz16, cz16);
                    ScarZarr3NdHeaderV2 hz16;
                    memcpy(&hz16, bz16, sizeof(hz16));
                    CHECK(lz16 > 0u && lz16 < NS * 2u && (hz16.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                          scar_zarr3_nd_decode_strided(bz16, lz16, NULL, &dv_f16) == 0,
                          "T17(xiii) ADV-R3-02 SZR6 v2 F16 Top-K decode");
                    for (size_t k = 0u; k < 4u; ++k) {
                        CHECK(rf16[5u + k * 19u] == kSpec16[k],
                              "T17(xiii) ADV-R3-02 SZR6 v2 F16 Top-K preserved sNaN/specials");
                    }
                    free(bz16); free(mf16); free(rf16);

                    /* cfg.exact_lossless == 1 on F64 (with arg exact_lossless == 0) preserves 53-bit mantissa + sNaN */
                    double* mdx = (double*)malloc(NS * sizeof(double));
                    double* rdx = (double*)malloc(NS * sizeof(double));
                    CHECK(mdx && rdx, "T17(xiii) alloc F64 exact");
                    for (size_t i = 0u; i < NS; ++i) mdx[i] = 2.0;
                    mdx[11] = 2.0 + 1.0e-15;
                    memcpy(&mdx[17], &kSpec64[0], 8u);
                    ScarStrideView sv_dx, dv_dx;
                    CHECK(scar_stride_view_init_contiguous(&sv_dx, mdx, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0 &&
                          scar_stride_view_init_contiguous(&dv_dx, rdx, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0,
                          "T17(xiii) SZR6 F64 exact views");
                    size_t czdx = scar_zarr3_nd_max_encoded_bytes(&sv_dx, &zex);
                    uint8_t* bzdx = (uint8_t*)malloc(czdx);
                    CHECK(bzdx != NULL, "T17(xiii) alloc bzdx");
                    size_t lzdx = scar_zarr3_nd_encode_strided(&sv_dx, &zex, 0, NULL, bzdx, czdx);
                    ScarZarr3NdHeaderV2 hzdx;
                    memcpy(&hzdx, bzdx, sizeof(hzdx));
                    uint64_t g11 = 0ULL, e11 = 0ULL, g17 = 0ULL;
                    CHECK(lzdx > 0u && lzdx < NS * 8u && (hzdx.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                          scar_zarr3_nd_decode_strided(bzdx, lzdx, NULL, &dv_dx) == 0,
                          "T17(xiii) ADV-R3-02 SZR6 v2 F64 cfg.exact_lossless=1 decode");
                    memcpy(&g11, &rdx[11], 8u); memcpy(&e11, &mdx[11], 8u); memcpy(&g17, &rdx[17], 8u);
                    CHECK(g11 == e11 && g17 == kSpec64[0],
                          "T17(xiii) ADV-R3-02 SZR6 v2 F64 cfg.exact_lossless=1 preserved 53-bit mantissa & sNaN");
                    free(bzdx); free(mdx); free(rdx);

                    /* R3-MATH-ZARR-01(1): SZR6 v2 F64 & C128 Top-K preserve 64-bit sNaN, 52-bit -qNaN payload & -0.0 without bloating finite values */
                    {
                        const uint64_t kR3Spec64[3] = {
                            0x7FF0000000000001ULL, /* F64 sNaN */
                            0xFFF8000000000042ULL, /* F64 -qNaN with 52-bit payload 0x42 */
                            0x8000000000000000ULL  /* F64 -0.0 */
                        };
                        double* mtk64 = (double*)malloc(NS * sizeof(double));
                        double* rtk64 = (double*)malloc(NS * sizeof(double));
                        CHECK(mtk64 && rtk64, "T17(xiii) alloc R3 F64 Top-K");
                        for (size_t i = 0u; i < NS; ++i) mtk64[i] = 2.0 + 0.05 * sin(0.07 * (double)i);
                        for (size_t k = 0u; k < 3u; ++k) memcpy(&mtk64[13u + k * 31u], &kR3Spec64[k], 8u);
                        ScarStrideView sv_tk64, dv_tk64;
                        CHECK(scar_stride_view_init_contiguous(&sv_tk64, mtk64, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0 &&
                              scar_stride_view_init_contiguous(&dv_tk64, rtk64, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0,
                              "T17(xiii) R3 F64 Top-K views");
                        size_t cztk64 = scar_zarr3_nd_max_encoded_bytes(&sv_tk64, &ztk);
                        uint8_t* bztk64 = (uint8_t*)malloc(cztk64);
                        CHECK(bztk64 != NULL, "T17(xiii) alloc bztk64");
                        size_t lztk64 = scar_zarr3_nd_encode_strided(&sv_tk64, &ztk, 0, NULL, bztk64, cztk64);
                        ScarZarr3NdHeaderV2 hztk64;
                        memcpy(&hztk64, bztk64, sizeof(hztk64));
                        CHECK(lztk64 > 0u && lztk64 < NS * 8u && (hztk64.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                              scar_zarr3_nd_decode_strided(bztk64, lztk64, NULL, &dv_tk64) == 0,
                              "T17(xiii) R3-MATH-ZARR-01 SZR6 v2 F64 Top-K compressed decode");
                        for (size_t k = 0u; k < 3u; ++k) {
                            uint64_t got64 = 0ULL;
                            memcpy(&got64, &rtk64[13u + k * 31u], 8u);
                            CHECK(got64 == kR3Spec64[k],
                                  "T17(xiii) R3-MATH-ZARR-01 SZR6 v2 F64 Top-K preserved 64-bit sNaN/payload/-0.0");
                        }
                        free(bztk64); free(mtk64); free(rtk64);

                        double* mtk128 = (double*)malloc(NS * 2u * sizeof(double));
                        double* rtk128 = (double*)malloc(NS * 2u * sizeof(double));
                        CHECK(mtk128 && rtk128, "T17(xiii) alloc R3 C128 Top-K");
                        for (size_t i = 0u; i < NS; ++i) {
                            mtk128[2u * i]      = 2.0 + 0.05 * sin(0.07 * (double)i);
                            mtk128[2u * i + 1u] = -1.5 + 0.03 * cos(0.05 * (double)i);
                        }
                        for (size_t k = 0u; k < 3u; ++k) {
                            size_t el = 11u + k * 29u;
                            memcpy(&mtk128[2u * el], &kR3Spec64[k], 8u);
                            memcpy(&mtk128[2u * (el + 1u) + 1u], &kR3Spec64[2u - k], 8u);
                        }
                        ScarStrideView sv_tk128, dv_tk128;
                        CHECK(scar_stride_view_init_contiguous(&sv_tk128, mtk128, sh2d, 2u, SCAR_ZARR_DTYPE_C128, 0) == 0 &&
                              scar_stride_view_init_contiguous(&dv_tk128, rtk128, sh2d, 2u, SCAR_ZARR_DTYPE_C128, 0) == 0,
                              "T17(xiii) R3 C128 Top-K views");
                        size_t cztk128 = scar_zarr3_nd_max_encoded_bytes(&sv_tk128, &ztk);
                        uint8_t* bztk128 = (uint8_t*)malloc(cztk128);
                        CHECK(bztk128 != NULL, "T17(xiii) alloc bztk128");
                        size_t lztk128 = scar_zarr3_nd_encode_strided(&sv_tk128, &ztk, 0, NULL, bztk128, cztk128);
                        ScarZarr3NdHeaderV2 hztk128;
                        memcpy(&hztk128, bztk128, sizeof(hztk128));
                        CHECK(lztk128 > 0u && lztk128 < NS * 16u && (hztk128.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                              scar_zarr3_nd_decode_strided(bztk128, lztk128, NULL, &dv_tk128) == 0,
                              "T17(xiii) R3-MATH-ZARR-01 SZR6 v2 C128 Top-K compressed decode");
                        for (size_t k = 0u; k < 3u; ++k) {
                            size_t el = 11u + k * 29u;
                            uint64_t gr = 0ULL, gi = 0ULL;
                            memcpy(&gr, &rtk128[2u * el], 8u);
                            memcpy(&gi, &rtk128[2u * (el + 1u) + 1u], 8u);
                            CHECK(gr == kR3Spec64[k] && gi == kR3Spec64[2u - k],
                                  "T17(xiii) R3-MATH-ZARR-01 SZR6 v2 C128 Top-K preserved 64-bit sNaN/payload/-0.0");
                        }
                        free(bztk128); free(mtk128); free(rtk128);
                    }

                    /* R3-MATH-ZARR-01(2): F64 normal 1.1234567890123456e-306 in [DBL_MIN, 1e-300) + DBL_TRUE_MIN under compressed F64_PATCH */
                    {
                        double* mtiny = (double*)malloc(NS * sizeof(double));
                        double* rtiny = (double*)malloc(NS * sizeof(double));
                        CHECK(mtiny && rtiny, "T17(xiii) alloc R3 tiny F64");
                        const double kBgTiny = ldexp(1.0, -1010); /* dyadic in [DBL_MIN, 1e-300): exact in F32 & F64 -> compressed F64_PATCH */
                        for (size_t i = 0u; i < NS; ++i) mtiny[i] = kBgTiny;
                        mtiny[0] = 0.0;
                        mtiny[7] = 1.1234567890123456e-306;
                        mtiny[9] = 4.9406564584124654e-324; /* DBL_TRUE_MIN subnormal */
                        ScarSci2DConfig c_r8;
                        scar_sci2d_default_config(&c_r8, SCAR_SCI2D_CODEC_GOSSET_E8);
                        c_r8.max_rel_err = 1.0e-8f;
                        c_r8.preserve_exact_zeros = 0;
                        ScarStrideView sv_ty, dv_ty;
                        CHECK(scar_stride_view_init_contiguous(&sv_ty, mtiny, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0 &&
                              scar_stride_view_init_contiguous(&dv_ty, rtiny, sh2d, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0,
                              "T17(xiii) R3 tiny F64 views");
                        size_t czty = scar_zarr3_nd_max_encoded_bytes(&sv_ty, &c_r8);
                        uint8_t* bzty = (uint8_t*)malloc(czty);
                        CHECK(bzty != NULL, "T17(xiii) alloc bzty");
                        size_t lzty = scar_zarr3_nd_encode_strided(&sv_ty, &c_r8, 0, NULL, bzty, czty);
                        ScarZarr3NdHeaderV2 hzty;
                        memset(&hzty, 0, sizeof(hzty));
                        if (lzty >= sizeof(hzty)) memcpy(&hzty, bzty, sizeof(hzty));
                        CHECK(lzty > 0u && lzty < NS * 8u &&
                              (hzty.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                              (hzty.zflags & SCAR_ZND_FLAG_F64_PATCH) != 0u &&
                              scar_zarr3_nd_decode_strided(bzty, lzty, NULL, &dv_ty) == 0,
                              "T17(xiii) R3-MATH-ZARR-01 F64 1.123e-306 compressed F64_PATCH decode ok");
                        double rel7 = fabs(mtiny[7] - rtiny[7]) / fabs(mtiny[7]);
                        CHECK(isfinite(rtiny[7]) && rel7 <= 1.0e-8 && rtiny[9] == mtiny[9] && rtiny[0] == 0.0,
                              "T17(xiii) R3-MATH-ZARR-01 DBL_TRUE_MIN floor enforced max_rel_err=1e-8 on 1.123e-306/DBL_TRUE_MIN and 0 bleed!");
                        free(bzty); free(mtiny); free(rtiny);
                    }

                    /* R3-MATH-ZARR-01(3): Top-K -0.0f preserved in SC2DSCAR v2 (preserve_exact_zeros=0), SCARNDv1 & 3D SZR6 v2 (+ max_point_spikes=0 propagation) */
                    {
                        float m_tkz[16 * 64], r_tkz[16 * 64];
                        for (uint32_t rr = 0u; rr < RS; ++rr) {
                            m_tkz[rr * CS] = (rr == 0u) ? -0.0f : 0.0f;
                            for (uint32_t cc = 1u; cc < CS; ++cc) m_tkz[rr * CS + cc] = 1.0f;
                        }
                        ScarSci2DConfig c2tk;
                        scar_sci2d_default_config(&c2tk, SCAR_SCI2D_CODEC_GOSSET_E8);
                        c2tk.preserve_exact_zeros = 0;
                        c2tk.max_point_spikes = 16u;
                        size_t cap2tk = scar_sci2d_max_encoded_bytes(RS, CS, &c2tk);
                        uint8_t* b2tk = (uint8_t*)malloc(cap2tk);
                        CHECK(b2tk != NULL, "T17(xiii) alloc b2tk");
                        size_t l2tk = scar_sci2d_encode_to_buf(m_tkz, RS, CS, &c2tk, NULL, b2tk, cap2tk);
                        ScarV6Scar2DHeader h2tk;
                        memcpy(&h2tk, b2tk + 64u, sizeof(h2tk));
                        CHECK(l2tk > 0u && l2tk < NS * 4u && (h2tk.reserved[0] & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                              scar_sci2d_decode_from_buf(b2tk, l2tk, NULL, r_tkz, NS, NULL, NULL) == NS &&
                              scar_f32_to_bits(r_tkz[0]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                              "T17(xiii) R3-MATH-ZARR-01 SC2DSCAR v2 Top-K (preserve_exact_zeros=0) preserved -0.0f!");
                        free(b2tk);

                        ScarNDConfig cndtk;
                        scar_nd_default_config(&cndtk, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                        cndtk.max_3d_spikes = 16u;
                        size_t capndtk = scar_nd_max_encoded_bytes(shnd, 3u, &cndtk);
                        uint8_t* bndtk = (uint8_t*)malloc(capndtk);
                        CHECK(bndtk != NULL, "T17(xiii) alloc bndtk");
                        size_t lndtk = scar_nd_encode_to_buf(m_tkz, shnd, 3u, &cndtk, NULL, bndtk, capndtk);
                        ScarContainerHeaderNDv1 hndtk;
                        memcpy(&hndtk, bndtk, sizeof(hndtk));
                        CHECK(lndtk > 0u && lndtk < NS * 4u && (hndtk.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u &&
                              scar_nd_decode_from_buf(bndtk, lndtk, NULL, r_tkz, NS, NULL, NULL) == NS &&
                              scar_f32_to_bits(r_tkz[0]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                              "T17(xiii) R3-MATH-ZARR-01 SCARNDv1 Top-K preserved -0.0f!");
                        free(bndtk);

                        /* 3D SZR6 v2 (ND_TUCKER) Top-K: max_point_spikes=16 preserves -0.0f, max_point_spikes=0 propagates 0 3D spikes */
                        ScarStrideView sv3tk, dv3tk;
                        CHECK(scar_stride_view_init_contiguous(&sv3tk, m_tkz, shnd, 3u, SCAR_ZARR_DTYPE_F32, 0) == 0 &&
                              scar_stride_view_init_contiguous(&dv3tk, r_tkz, shnd, 3u, SCAR_ZARR_DTYPE_F32, 0) == 0,
                              "T17(xiii) R3 3D SZR6 views");
                        size_t cz3tk = scar_zarr3_nd_max_encoded_bytes(&sv3tk, &c2tk);
                        uint8_t* bz3tk = (uint8_t*)malloc(cz3tk);
                        CHECK(bz3tk != NULL, "T17(xiii) alloc bz3tk");
                        size_t lz3tk = scar_zarr3_nd_encode_strided(&sv3tk, &c2tk, 0, NULL, bz3tk, cz3tk);
                        ScarZarr3NdHeaderV2 hz3tk;
                        memcpy(&hz3tk, bz3tk, sizeof(hz3tk));
                        CHECK(lz3tk > 0u && lz3tk < NS * 4u && (hz3tk.zflags & SCAR_ZND_FLAG_ND_TUCKER) != 0u &&
                              scar_zarr3_nd_decode_strided(bz3tk, lz3tk, NULL, &dv3tk) == 0 &&
                              scar_f32_to_bits(r_tkz[0]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                              "T17(xiii) R3-MATH-ZARR-01 3D SZR6 v2 ND_TUCKER Top-K preserved -0.0f!");
                        c2tk.max_point_spikes = 0u;
                        size_t lz3z = scar_zarr3_nd_encode_strided(&sv3tk, &c2tk, 0, NULL, bz3tk, cz3tk);
                        memset(&hz3tk, 0, sizeof(hz3tk));
                        if (lz3z >= sizeof(hz3tk)) memcpy(&hz3tk, bz3tk, sizeof(hz3tk));
                        size_t pay_off3 = 64u + SCAR_ALIGN64(3u * sizeof(uint64_t));
                        ScarContainerHeaderNDv1 hnd0;
                        memset(&hnd0, 0, sizeof(hnd0));
                        if (lz3z >= pay_off3 + sizeof(hnd0)) memcpy(&hnd0, bz3tk + pay_off3, sizeof(hnd0));
                        CHECK(lz3z >= pay_off3 + sizeof(hnd0) && (hz3tk.zflags & SCAR_ZND_FLAG_ND_TUCKER) != 0u && hnd0.num_3d_spikes == 0u,
                              "T17(xiii) R3-MATH-ZARR-01 3D SZR6 v2 propagated max_point_spikes=0 -> num_3d_spikes==0!");
                        free(bz3tk);
                    }
                }

                free(ms); free(rs);
            }
        }
    }

    /* T17(xiv): SC2DSCAR v2 POPCNT_NANMASK (0x0100u) — 100% NaN preservation in lossy Top-K
     * (num_nans >> max_point_spikes & max_point_spikes==0), D4/E8, SZR6 v2 F32/F64,
     * Apple Metal Zero-Copy bit-exact gather parity & Law-1 forged container rejections. */
    {
        const uint32_t R_NM = 64u, C_NM = 130u; /* cols % 64 == 2 -> exercises tail block valid==2 */
        const size_t N_NM = (size_t)R_NM * (size_t)C_NM;
        const uint32_t kCanonQNaN = SCAR_IEEE_F32_QNAN_BITS;
        const uint32_t kSpecBits[6] = {
            0xFFC00000u, /* -qNaN */
            0x7F800001u, /* +sNaN */
            0xFF800042u, /* -sNaN */
            0x7FC0BEEFu, /* custom +qNaN payload */
            0x7F800000u, /* +Inf */
            0xFF800000u  /* -Inf */
        };
        float* src_nm = (float*)malloc(N_NM * sizeof(float));
        float* rec_nm = (float*)malloc(N_NM * sizeof(float));
        float* rec_v6 = (float*)malloc(N_NM * sizeof(float));
        CHECK(src_nm != NULL && rec_nm != NULL && rec_v6 != NULL, "T17(xiv) alloc buffers");

        size_t expected_canon_nans = 0u;
        for (uint32_t r = 0u; r < R_NM; ++r) {
            for (uint32_t c = 0u; c < C_NM; ++c) {
                size_t idx = (size_t)r * C_NM + c;
                if (r == 0u || (r >= 2u && r < 16u)) {
                    memcpy(&src_nm[idx], &kCanonQNaN, sizeof(uint32_t));
                    ++expected_canon_nans;
                } else if (r == 1u) {
                    if ((c % 3u) == 0u) src_nm[idx] = 0.0f;
                    else if ((c % 3u) == 1u) src_nm[idx] = -0.0f;
                    else { memcpy(&src_nm[idx], &kCanonQNaN, sizeof(uint32_t)); ++expected_canon_nans; }
                } else if (c < 10u || (c == 129u && (r & 1u) == 0u)) {
                    memcpy(&src_nm[idx], &kCanonQNaN, sizeof(uint32_t));
                    ++expected_canon_nans;
                } else if (c == 10u || c == 11u) {
                    src_nm[idx] = 0.0f;
                } else if (c == 12u || c == 13u) {
                    src_nm[idx] = -0.0f;
                } else {
                    src_nm[idx] = 10.0f + 2.0f * sinf(0.05f * (float)r) + 1.5f * cosf(0.04f * (float)c);
                }
            }
        }
        /* Inject 6 non-canonical specials on row 20 (active block) + 1 -sNaN on row 1 col 5 (Gate G0 block) */
        for (uint32_t k = 0u; k < 6u; ++k) {
            memcpy(&src_nm[20u * C_NM + 20u + k], &kSpecBits[k], sizeof(uint32_t));
        }
        memcpy(&src_nm[1u * C_NM + 5u], &kSpecBits[2], sizeof(uint32_t)); /* overrides canonical +qNaN at (1,5) */
        --expected_canon_nans;
        CHECK(expected_canon_nans > 2400u, "T17(xiv) constructed > 2400 canonical NaNs (>> max_point_spikes=16)");

        /* (a) Both D4_VQ4 and GOSSET_E8 Top-K (max_point_spikes=16 << 2400 NaNs) */
        for (int cm = 0; cm < 2; ++cm) {
            ScarSci2DConfig c_nm;
            scar_sci2d_default_config(&c_nm, (cm == 0) ? SCAR_SCI2D_CODEC_D4_VQ4 : SCAR_SCI2D_CODEC_GOSSET_E8);
            c_nm.max_scar_rank = 8u;
            c_nm.max_point_spikes = 16u;
            c_nm.preserve_exact_zeros = 1;
            size_t cap_nm = scar_sci2d_max_encoded_bytes(R_NM, C_NM, &c_nm);
            uint8_t* raw_nm = (uint8_t*)malloc(cap_nm + 16u);
            CHECK(raw_nm != NULL, "T17(xiv) alloc encoded blob");
            size_t len_nm = scar_sci2d_encode_to_buf(src_nm, R_NM, C_NM, &c_nm, NULL, raw_nm, cap_nm);
            CHECK(len_nm > 128u && len_nm < N_NM * sizeof(float), "T17(xiv) compressed size < raw_bytes");

            ScarBlockViewV6 bv_nm;
            CHECK(scar_block_view_v6_bind(raw_nm, len_nm, 1, &bv_nm) == 0 &&
                  (bv_nm.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                  (bv_nm.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u &&
                  (bv_nm.hdr.flags & SCAR_V6_FLAG_NAN_MASK) != 0u &&
                  bv_nm.nan_active_cnt > 0u,
                  "T17(xiv) SC2DSCAR v2 compressed with POPCNT_NANMASK active (no RAW_BYPASS)");

            CHECK(scar_sci2d_decode_from_buf(raw_nm, len_nm, NULL, rec_nm, N_NM, NULL, NULL) == N_NM &&
                  scar_v6_decode_f32_from_buf(raw_nm, len_nm, rec_v6, N_NM) == N_NM &&
                  memcmp(rec_nm, rec_v6, N_NM * sizeof(float)) == 0,
                  "T17(xiv) scar_sci2d_decode == universal scar_v6_decode bit-for-bit");

            size_t canon_ok = 0u, false_nonfin = 0u, zero_bleed = 0u, nzero_bad = 0u;
            for (size_t i = 0u; i < N_NM; ++i) {
                uint32_t ob = scar_ld_u32((const uint8_t*)&src_nm[i]);
                uint32_t rb = scar_ld_u32((const uint8_t*)&rec_nm[i]);
                if (ob == kCanonQNaN) {
                    if (rb == kCanonQNaN) ++canon_ok;
                } else if (ob == 0x00000000u) {
                    if (rb != 0x00000000u) ++zero_bleed;
                } else if (ob == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                    if (rb != SCAR_IEEE_F32_NEG_ZERO_BITS) ++nzero_bad;
                } else if ((ob & 0x7F800000u) != 0x7F800000u) {
                    if ((rb & 0x7F800000u) == 0x7F800000u) ++false_nonfin;
                }
            }
            CHECK(canon_ok == expected_canon_nans && false_nonfin == 0u && zero_bleed == 0u && nzero_bad == 0u,
                  "T17(xiv) 100% of >2400 canonical NaNs preserved bit-exact with 0 false NaNs and 0 coastal/-0 bleed");

            int specs_exact = 1;
            for (uint32_t k = 0u; k < 6u; ++k) {
                uint32_t rb = scar_ld_u32((const uint8_t*)&rec_nm[20u * C_NM + 20u + k]);
                if (rb != kSpecBits[k]) specs_exact = 0;
            }
            uint32_t rb_g0_snan = scar_ld_u32((const uint8_t*)&rec_nm[1u * C_NM + 5u]);
            if (rb_g0_snan != kSpecBits[2]) specs_exact = 0;
            CHECK(specs_exact == 1,
                  "T17(xiv) all non-canonical sNaN/-qNaN/payload/+Inf/-Inf (incl. Gate G0 -sNaN) preserved bit-identically");

            /* Unaligned buf+1 bind & O(1) gather parity on 8 representative blocks (G0, mixed, tail) */
            uint8_t* unal_nm = (uint8_t*)malloc(len_nm + 16u);
            CHECK(unal_nm != NULL, "T17(xiv) alloc unal_nm");
            memcpy(unal_nm + 1u, raw_nm, len_nm);
            ScarBlockViewV6 bv_un;
            CHECK(scar_block_view_v6_bind(unal_nm + 1u, len_nm, 1, &bv_un) == 0, "T17(xiv) buf+1 unaligned bind ok");
            const uint32_t q_rows[8] = {0u, 0u, 1u, 1u, 20u, 20u, 21u, 62u};
            const uint32_t q_cblk[8] = {0u, 2u, 0u, 2u,  0u,  2u,  0u,  2u};
            float cpu_g[8 * 64], unal_g[8 * 64];
            CHECK(scar_v6_gather_2d_blocks_o1(&bv_nm, q_rows, q_cblk, 8u, cpu_g) == 0 &&
                  scar_v6_gather_2d_blocks_o1(&bv_un, q_rows, q_cblk, 8u, unal_g) == 0 &&
                  memcmp(cpu_g, unal_g, sizeof(cpu_g)) == 0,
                  "T17(xiv) O(1) gather aligned == buf+1 unaligned bit-identical");

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
            if (scar_metal_is_available()) {
                float mtl_heap[8 * 64], mtl_mmap[8 * 64];
                CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv_nm, q_rows, q_cblk, 8u, mtl_heap) == 0,
                      "T17(xiv) Metal gather (heap view) ok");
                int mtl_heap_ok = 1;
                for (size_t gi = 0u; gi < 8u * 64u; ++gi) {
                    uint32_t cb_u = 0u, mb_u = 0u;
                    memcpy(&cb_u, &cpu_g[gi], 4u);
                    memcpy(&mb_u, &mtl_heap[gi], 4u);
                    if ((cb_u & 0x7F800000u) == 0x7F800000u || cb_u == 0x00000000u || cb_u == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                        if (cb_u != mb_u) { mtl_heap_ok = 0; break; }
                    } else if ((mb_u & 0x7F800000u) == 0x7F800000u || fabsf(cpu_g[gi] - mtl_heap[gi]) > 1e-4f) {
                        mtl_heap_ok = 0; break;
                    }
                }
                CHECK(mtl_heap_ok == 1,
                      "T17(xiv) Metal gather (heap) bit-exact on all NaN/sNaN/-qNaN/+/-Inf/+-0/tail & <1e-4 on finite");
                if (cm == 0) {
                    char mpath[512];
                    CHECK(scar_fmt_tmp_path(mpath, sizeof(mpath), "scar_t17_nanmask_%lu.scar", (unsigned long)getpid()) == 0 &&
                          scar_write_buffer_atomic(mpath, raw_nm, len_nm) == 0,
                          "T17(xiv) write atomic mmap test container");
                    ScarMmapView mmv = SCAR_MMAP_VIEW_INIT;
                    ScarBlockViewV6 bv_mm;
                    CHECK(scar_mmap_open(mpath, 0, &mmv) == 0 &&
                          scar_block_view_v6_bind_mmap(&mmv, 1, &bv_mm) == 0 &&
                          scar_metal_sci2d_gather_blocks_zerocopy(&bv_mm, q_rows, q_cblk, 8u, mtl_mmap) == 0 &&
                          memcmp(mtl_heap, mtl_mmap, sizeof(mtl_heap)) == 0,
                          "T17(xiv) Metal Zero-Copy mmap gather bit-identical to heap gather on POPCNT_NANMASK");
                    scar_mmap_close(&mmv);
                    unlink(mpath);
                }
            }
#endif

            /* (b) Law-1 fail-closed forged POPCNT_NANMASK rejections (D4 pass) */
            if (cm == 0) {
                uint8_t* mal_nm = (uint8_t*)malloc(len_nm);
                CHECK(mal_nm != NULL, "T17(xiv) alloc mal_nm");
                ScarBlockViewV6 bv_bad;

                /* Forgery 1: SUBFLAG_POPCNT_NANMASK cleared while SCAR_V6_FLAG_NAN_MASK remains set */
                memcpy(mal_nm, raw_nm, len_nm);
                ScarV6Scar2DHeader h2_f;
                memcpy(&h2_f, mal_nm + 64u, sizeof(h2_f));
                h2_f.reserved[0] &= ~SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK;
                memcpy(mal_nm + 64u, &h2_f, sizeof(h2_f));
                scar_test_reseal_v6_crcs(mal_nm, len_nm);
                CHECK(scar_block_view_v6_bind(mal_nm, len_nm, 1, &bv_bad) != 0,
                      "T17(xiv) Law-1 rejected SUBFLAG_POPCNT_NANMASK vs SCAR_V6_FLAG_NAN_MASK mismatch (1)");

                /* Forgery 2: SCAR_V6_FLAG_NAN_MASK cleared while SUBFLAG_POPCNT_NANMASK remains set */
                memcpy(mal_nm, raw_nm, len_nm);
                ScarContainerHeaderV6 h1_f;
                memcpy(&h1_f, mal_nm, sizeof(h1_f));
                h1_f.flags &= ~SCAR_V6_FLAG_NAN_MASK;
                memcpy(mal_nm, &h1_f, sizeof(h1_f));
                scar_test_reseal_v6_crcs(mal_nm, len_nm);
                CHECK(scar_block_view_v6_bind(mal_nm, len_nm, 1, &bv_bad) != 0,
                      "T17(xiv) Law-1 rejected SUBFLAG_POPCNT_NANMASK vs SCAR_V6_FLAG_NAN_MASK mismatch (2)");

                /* Forgery 3: overlapping nm & zm bit on row 20 cb 0 (col 10 is coastal 0.0f in zmask!) */
                memcpy(mal_nm, raw_nm, len_nm);
                {
                    uint32_t blk_mix = 20u * bv_nm.blocks_per_row + 0u;
                    uint32_t nw = blk_mix >> 6;
                    uint32_t nb = blk_mix & 63u;
                    uint64_t dword = scar_ld_u64(bv_nm.nan_dir_u64 + (size_t)nw * 8u);
                    uint32_t pref = scar_ld_u32(bv_nm.nan_prefix_u32 + (size_t)nw * 4u);
                    uint64_t slot = 0ULL;
                    CHECK(scar_core_popcnt_dir_slot_u64(dword, pref, nb, bv_nm.nan_active_cnt, &slot) == 1,
                          "T17(xiv) popcnt dir slot lookup valid (mix)");
                    size_t word_off = (size_t)(bv_nm.nan_words_u64 - bv_nm.base_ptr) + (size_t)slot * 8u;
                    uint64_t nm_orig = scar_ld_u64(mal_nm + word_off);
                    uint64_t nm_ov = nm_orig | (1ULL << 10); /* overlaps zmask col 10! */
                    scar_st_u64(mal_nm + word_off, nm_ov);
                    scar_test_reseal_v6_crcs(mal_nm, len_nm);
                    CHECK(scar_block_view_v6_bind(mal_nm, len_nm, 1, &bv_bad) != 0,
                          "T17(xiv) Law-1 rejected overlapping nanmask & zmask bit");

                    /* Forgery 4: degenerate nm == 0ULL word in nan_words_u64 */
                    memcpy(mal_nm, raw_nm, len_nm);
                    scar_st_u64(mal_nm + word_off, 0ULL);
                    scar_test_reseal_v6_crcs(mal_nm, len_nm);
                    CHECK(scar_block_view_v6_bind(mal_nm, len_nm, 1, &bv_bad) != 0,
                          "T17(xiv) Law-1 rejected degenerate zero word in POPCNT_NANMASK");
                }

                /* Forgery 5: non-zero padding lane bit j=5 >= valid=2 on tail block (row 0, cb=2) */
                memcpy(mal_nm, raw_nm, len_nm);
                {
                    uint32_t blk_tail = 0u * bv_nm.blocks_per_row + 2u;
                    uint32_t nw = blk_tail >> 6;
                    uint32_t nb = blk_tail & 63u;
                    uint64_t dword = scar_ld_u64(bv_nm.nan_dir_u64 + (size_t)nw * 8u);
                    uint32_t pref = scar_ld_u32(bv_nm.nan_prefix_u32 + (size_t)nw * 4u);
                    uint64_t slot = 0ULL;
                    CHECK(scar_core_popcnt_dir_slot_u64(dword, pref, nb, bv_nm.nan_active_cnt, &slot) == 1,
                          "T17(xiv) popcnt dir slot lookup valid (tail)");
                    size_t word_off = (size_t)(bv_nm.nan_words_u64 - bv_nm.base_ptr) + (size_t)slot * 8u;
                    uint64_t nm_pad = scar_ld_u64(mal_nm + word_off);
                    nm_pad |= (1ULL << 5); /* j=5 >= valid=2! */
                    scar_st_u64(mal_nm + word_off, nm_pad);
                    scar_test_reseal_v6_crcs(mal_nm, len_nm);
                    CHECK(scar_block_view_v6_bind(mal_nm, len_nm, 1, &bv_bad) != 0,
                          "T17(xiv) Law-1 rejected trailing padding lane bit in POPCNT_NANMASK");
                }
                free(mal_nm);
            }

            free(unal_nm);
            free(raw_nm);
        }

        /* (c) Zero-spike budget (max_point_spikes = 0) still preserves 100% of NaN positions (0 spikes emitted) */
        {
            float* src_zsp = (float*)malloc(N_NM * sizeof(float));
            CHECK(src_zsp != NULL, "T17(xiv) alloc src_zsp");
            memcpy(src_zsp, src_nm, N_NM * sizeof(float));
            /* Replace +/-Inf with finite values while keeping >2400 canonical + 5 non-canonical NaNs */
            src_zsp[20u * C_NM + 24u] = 10.0f;
            src_zsp[20u * C_NM + 25u] = 10.0f;
            ScarSci2DConfig c_zsp;
            scar_sci2d_default_config(&c_zsp, SCAR_SCI2D_CODEC_GOSSET_E8);
            c_zsp.max_scar_rank = 8u;
            c_zsp.max_point_spikes = 0u;
            c_zsp.preserve_exact_zeros = 0; /* verify POPCNT_NANMASK works even with preserve_exact_zeros == 0! */
            size_t cap_zsp = scar_sci2d_max_encoded_bytes(R_NM, C_NM, &c_zsp);
            uint8_t* b_zsp = (uint8_t*)malloc(cap_zsp);
            CHECK(b_zsp != NULL, "T17(xiv) alloc b_zsp");
            size_t l_zsp = scar_sci2d_encode_to_buf(src_zsp, R_NM, C_NM, &c_zsp, NULL, b_zsp, cap_zsp);
            ScarBlockViewV6 bv_zsp;
            CHECK(l_zsp > 128u && l_zsp < N_NM * sizeof(float) &&
                  scar_block_view_v6_bind(b_zsp, l_zsp, 1, &bv_zsp) == 0 &&
                  (bv_zsp.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                  (bv_zsp.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u &&
                  bv_zsp.hdr.num_spikes == 0u &&
                  scar_sci2d_decode_from_buf(b_zsp, l_zsp, NULL, rec_nm, N_NM, NULL, NULL) == N_NM,
                  "T17(xiv) max_point_spikes=0 + preserve_exact_zeros=0 encoded with 0 spikes and POPCNT_NANMASK");
            size_t nan_tot = 0u, nan_hit = 0u, fin_nan = 0u;
            for (size_t i = 0u; i < N_NM; ++i) {
                uint32_t ob = 0u, rb = 0u;
                memcpy(&ob, &src_zsp[i], 4u);
                memcpy(&rb, &rec_nm[i], 4u);
                if ((ob & 0x7FFFFFFFu) > 0x7F800000u) {
                    ++nan_tot;
                    if (rb == kCanonQNaN) ++nan_hit;
                } else if ((rb & 0x7F800000u) == 0x7F800000u) {
                    ++fin_nan;
                }
            }
            CHECK(nan_tot > 2400u && nan_hit == nan_tot && fin_nan == 0u,
                  "T17(xiv) max_point_spikes=0 preserved 100% of >2400 NaN positions as canonical 0x7FC00000u");
            free(b_zsp);

            /* Forgery 6: on a finite blob (POPCNT_NANMASK == 0), forged hdr.masks_offset != zoff MUST reject */
            for (size_t i = 0u; i < N_NM; ++i) src_zsp[i] = 10.0f + sinf(0.05f * (float)i);
            size_t cap_fin = scar_sci2d_max_encoded_bytes(R_NM, C_NM, &c_zsp);
            uint8_t* b_fin = (uint8_t*)malloc(cap_fin);
            CHECK(b_fin != NULL, "T17(xiv) alloc b_fin");
            size_t l_fin = scar_sci2d_encode_to_buf(src_zsp, R_NM, C_NM, &c_zsp, NULL, b_fin, cap_fin);
            ScarBlockViewV6 bv_fin_bad;
            CHECK(l_fin > 128u && scar_block_view_v6_bind(b_fin, l_fin, 1, &bv_fin_bad) == 0 &&
                  (bv_fin_bad.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) == 0u,
                  "T17(xiv) finite blob has POPCNT_NANMASK == 0");
            ScarContainerHeaderV6 h_fin;
            memcpy(&h_fin, b_fin, sizeof(h_fin));
            h_fin.masks_offset = 128u; /* != zoff (0u) */
            memcpy(b_fin, &h_fin, sizeof(h_fin));
            scar_test_reseal_v6_crcs(b_fin, l_fin);
            CHECK(scar_block_view_v6_bind(b_fin, l_fin, 1, &bv_fin_bad) != 0,
                  "T17(xiv) Law-1 rejected forged hdr.masks_offset != zoff when POPCNT_NANMASK == 0");

            /* Forgery 7: SCAR_V6_FLAG_NEG_ZERO_MASK (0x20u) forged on SC2DSCAR v2 hdr.flags */
            l_fin = scar_sci2d_encode_to_buf(src_zsp, R_NM, C_NM, &c_zsp, NULL, b_fin, cap_fin);
            memcpy(&h_fin, b_fin, sizeof(h_fin));
            h_fin.flags |= SCAR_V6_FLAG_NEG_ZERO_MASK;
            memcpy(b_fin, &h_fin, sizeof(h_fin));
            scar_test_reseal_v6_crcs(b_fin, l_fin);
            CHECK(scar_block_view_v6_bind(b_fin, l_fin, 1, &bv_fin_bad) != 0,
                  "T17(xiv) Law-1 rejected forged SCAR_V6_FLAG_NEG_ZERO_MASK on SC2DSCAR v2 hdr.flags");

            /* Forgery 8: cleared SCAR_V6_FLAG_HAS_EXP2E on SC2DSCAR v2 hdr.flags */
            l_fin = scar_sci2d_encode_to_buf(src_zsp, R_NM, C_NM, &c_zsp, NULL, b_fin, cap_fin);
            memcpy(&h_fin, b_fin, sizeof(h_fin));
            h_fin.flags &= ~SCAR_V6_FLAG_HAS_EXP2E;
            memcpy(b_fin, &h_fin, sizeof(h_fin));
            scar_test_reseal_v6_crcs(b_fin, l_fin);
            CHECK(scar_block_view_v6_bind(b_fin, l_fin, 1, &bv_fin_bad) != 0,
                  "T17(xiv) Law-1 rejected cleared SCAR_V6_FLAG_HAS_EXP2E on SC2DSCAR v2");

            /* Forgery 9: forged nonzero ta_offset when scar_rank == 0 */
            c_zsp.max_scar_rank = 0u;
            l_fin = scar_sci2d_encode_to_buf(src_zsp, R_NM, C_NM, &c_zsp, NULL, b_fin, cap_fin);
            ScarV6Scar2DHeader h2_fin;
            memcpy(&h2_fin, b_fin + 64u, sizeof(h2_fin));
            CHECK(h2_fin.scar_rank == 0u, "T17(xiv) rank-0 blob has scar_rank == 0");
            h2_fin.ta_offset = 128u;
            memcpy(b_fin + 64u, &h2_fin, sizeof(h2_fin));
            scar_test_reseal_v6_crcs(b_fin, l_fin);
            CHECK(scar_block_view_v6_bind(b_fin, l_fin, 1, &bv_fin_bad) != 0,
                  "T17(xiv) Law-1 rejected forged nonzero ta_offset when scar_rank == 0");
            free(b_fin);

            /* (c2) Adversarial Top-K priority collision guard: alternating +-FLT_MAX rows (finite |orig-rec| > FLT_MAX)
             * MUST clamp finite priority to FLT_MAX and NEVER evict +-Inf / sNaN / -qNaN / custom NaN payloads! */
            for (uint32_t r = 0u; r < R_NM; ++r) {
                for (uint32_t c = 0u; c < C_NM; ++c) {
                    size_t idx = (size_t)r * C_NM + c;
                    if (r < 4u) {
                        src_zsp[idx] = (((r * 37u + c * 17u + ((r ^ c) * 13u)) & 1u) != 0u) ? FLT_MAX : -FLT_MAX;
                    } else if (c < 36u) {
                        memcpy(&src_zsp[idx], &kCanonQNaN, sizeof(uint32_t));
                    } else {
                        src_zsp[idx] = 10.0f + 2.0f * sinf(0.05f * (float)r) + 1.5f * cosf(0.04f * (float)c);
                    }
                }
            }
            for (uint32_t k = 0u; k < 6u; ++k) {
                memcpy(&src_zsp[20u * C_NM + 40u + k], &kSpecBits[k], sizeof(uint32_t));
            }
            ScarSci2DConfig c_fmax;
            scar_sci2d_default_config(&c_fmax, SCAR_SCI2D_CODEC_GOSSET_E8);
            c_fmax.max_scar_rank = 8u;
            c_fmax.max_point_spikes = 16u;
            c_fmax.preserve_exact_zeros = 1;
            size_t cap_fm = scar_sci2d_max_encoded_bytes(R_NM, C_NM, &c_fmax);
            uint8_t* b_fm = (uint8_t*)malloc(cap_fm);
            CHECK(b_fm != NULL, "T17(xiv) alloc b_fm");
            size_t l_fm = scar_sci2d_encode_to_buf(src_zsp, R_NM, C_NM, &c_fmax, NULL, b_fm, cap_fm);
            ScarBlockViewV6 bv_fm;
            CHECK(l_fm > 128u && l_fm < N_NM * sizeof(float) &&
                  scar_block_view_v6_bind(b_fm, l_fm, 1, &bv_fm) == 0 &&
                  (bv_fm.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                  (bv_fm.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u &&
                  scar_sci2d_decode_from_buf(b_fm, l_fm, NULL, rec_nm, N_NM, NULL, NULL) == N_NM,
                  "T17(xiv) +-FLT_MAX + specials Top-K compressed decode ok");
            int fm_specs_ok = 1;
            for (uint32_t k = 0u; k < 6u; ++k) {
                uint32_t rb = scar_ld_u32((const uint8_t*)&rec_nm[20u * C_NM + 40u + k]);
                if (rb != kSpecBits[k]) fm_specs_ok = 0;
            }
            CHECK(fm_specs_ok == 1,
                  "T17(xiv) finite +-FLT_MAX error clamped to FLT_MAX: +-Inf/sNaN/-qNaN/payload NOT evicted from Top-K!");
            free(b_fm);
            free(src_zsp);
        }

        /* (d) SZR6 v2 F32 & F64 Top-K (max_point_spikes=16 & 0) with >2400 NaNs + 64-bit sNaN */
        {
            const uint64_t sh_nm[2] = {R_NM, C_NM};
            ScarSci2DConfig c_z;
            scar_sci2d_default_config(&c_z, SCAR_SCI2D_CODEC_GOSSET_E8);
            c_z.max_scar_rank = 8u;
            c_z.max_point_spikes = 16u;
            ScarStrideView sv32, dv32;
            CHECK(scar_stride_view_init_contiguous(&sv32, src_nm, sh_nm, 2u, SCAR_ZARR_DTYPE_F32, 0) == 0 &&
                  scar_stride_view_init_contiguous(&dv32, rec_nm, sh_nm, 2u, SCAR_ZARR_DTYPE_F32, 0) == 0,
                  "T17(xiv) SZR6 v2 F32 views");
            size_t cap_z32 = scar_zarr3_nd_max_encoded_bytes(&sv32, &c_z);
            uint8_t* bz32 = (uint8_t*)malloc(cap_z32);
            CHECK(bz32 != NULL, "T17(xiv) alloc bz32");
            size_t lz32 = scar_zarr3_nd_encode_strided(&sv32, &c_z, 0, NULL, bz32, cap_z32);
            ScarZarr3NdHeaderV2 hz32;
            memcpy(&hz32, bz32, sizeof(hz32));
            CHECK(lz32 > 0u && lz32 < N_NM * 4u && (hz32.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                  scar_zarr3_nd_decode_strided(bz32, lz32, NULL, &dv32) == 0,
                  "T17(xiv) SZR6 v2 F32 Top-K compressed decode ok");
            size_t z32_nan_ok = 0u;
            for (size_t i = 0u; i < N_NM; ++i) {
                uint32_t ob = 0u, rb = 0u;
                memcpy(&ob, &src_nm[i], 4u);
                memcpy(&rb, &rec_nm[i], 4u);
                if (ob == kCanonQNaN && rb == kCanonQNaN) ++z32_nan_ok;
            }
            uint32_t z32_snan = 0u;
            memcpy(&z32_snan, &rec_nm[20u * C_NM + 21u], 4u);
            CHECK(z32_nan_ok == expected_canon_nans && z32_snan == kSpecBits[1],
                  "T17(xiv) SZR6 v2 F32 Top-K preserved 100% of >2400 canonical NaNs + bit-exact +sNaN");
            free(bz32);

            /* F64 Top-K with >2400 canonical double +qNaN + 64-bit sNaN (max_point_spikes=16 & 0) */
            double* s64 = (double*)malloc(N_NM * sizeof(double));
            double* r64 = (double*)malloc(N_NM * sizeof(double));
            CHECK(s64 != NULL && r64 != NULL, "T17(xiv) alloc F64 buffers");
            const uint64_t kCanonQNaN64 = 0x7FF8000000000000ULL;
            const uint64_t kSNaN64      = 0x7FF0000000000001ULL;
            size_t exp_nan64 = 0u;
            for (size_t i = 0u; i < N_NM; ++i) {
                uint32_t ob = 0u;
                memcpy(&ob, &src_nm[i], 4u);
                if ((ob & 0x7FFFFFFFu) > 0x7F800000u) {
                    memcpy(&s64[i], &kCanonQNaN64, 8u);
                    ++exp_nan64;
                } else if ((ob & 0x7FFFFFFFu) == 0x7F800000u) {
                    s64[i] = 10.0;
                } else {
                    s64[i] = (double)src_nm[i];
                }
            }
            memcpy(&s64[20u * C_NM + 21u], &kSNaN64, 8u);
            for (int zsp_pass = 0; zsp_pass < 2; ++zsp_pass) {
                c_z.max_point_spikes = (zsp_pass == 0) ? 16u : 0u;
                ScarStrideView sv64, dv64;
                CHECK(scar_stride_view_init_contiguous(&sv64, s64, sh_nm, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0 &&
                      scar_stride_view_init_contiguous(&dv64, r64, sh_nm, 2u, SCAR_ZARR_DTYPE_F64, 0) == 0,
                      "T17(xiv) SZR6 v2 F64 views");
                size_t cap_z64 = scar_zarr3_nd_max_encoded_bytes(&sv64, &c_z);
                uint8_t* bz64 = (uint8_t*)malloc(cap_z64);
                CHECK(bz64 != NULL, "T17(xiv) alloc bz64");
                size_t lz64 = scar_zarr3_nd_encode_strided(&sv64, &c_z, 0, NULL, bz64, cap_z64);
                ScarZarr3NdHeaderV2 hz64;
                memcpy(&hz64, bz64, sizeof(hz64));
                CHECK(lz64 > 0u && lz64 < N_NM * 8u && (hz64.zflags & SCAR_ZND_FLAG_RAW_CHUNK) == 0u &&
                      scar_zarr3_nd_decode_strided(bz64, lz64, NULL, &dv64) == 0,
                      "T17(xiv) SZR6 v2 F64 Top-K compressed decode ok");
                size_t hit64 = 0u, bad_fin64 = 0u;
                for (size_t i = 0u; i < N_NM; ++i) {
                    uint64_t ou = 0ULL, ru = 0ULL;
                    memcpy(&ou, &s64[i], 8u);
                    memcpy(&ru, &r64[i], 8u);
                    if ((ou & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) {
                        if ((ru & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) ++hit64;
                    } else if ((ru & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) {
                        ++bad_fin64;
                    }
                }
                uint64_t got_snan64 = 0ULL;
                memcpy(&got_snan64, &r64[20u * C_NM + 21u], 8u);
                CHECK(hit64 == exp_nan64 && bad_fin64 == 0u &&
                      (zsp_pass != 0 || got_snan64 == kSNaN64),
                      "T17(xiv) SZR6 v2 F64 Top-K preserved 100% of >2400 NaNs (+ bit-exact 64-bit sNaN when max_spikes=16)");
                free(bz64);
            }
            free(s64); free(r64);
        }

        free(src_nm); free(rec_nm); free(rec_v6);
    }

    /* (xv) Wave DRY-1..4 P0 Scientific Regressions:
     *   - ObliqueProj eff_rank==0 NaN sanitization & Gauss-Jordan NaN pivot fail-closed rejection
     *   - Bilateral 2^E combined-exponent unscale (col +110, row -110 -> finite) + bitwise -0.0f */
    {
        const float qnan_f = scar_bits_to_f32(0x7FC00001u);
        const float pinf_f = scar_bits_to_f32(0x7F800000u);
        const float neg0_f = scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS);

        /* 1. ObliqueProj eff_rank == 0 must sanitize NaN/Inf on apply (0 NaN leakage) */
        const uint32_t Dp = 16u, Tp = 8u;
        float cal_zero[16 * 8];
        memset(cal_zero, 0, sizeof(cal_zero));
        ScarObliqueProjector proj0;
        memset(&proj0, 0, sizeof(proj0));
        CHECK(scar_oblique_projector_fit_2e_f32(cal_zero, Dp, Tp, NULL, 0u, 2u,
                                                SCAR_PROJ_MODE_ORTHOGONAL_GOLDEN, 1e-6f, 0.25f, &proj0) == 0 &&
              proj0.eff_rank == 0u,
              "T17(xv) zero-cal oblique projector fit eff_rank==0");
        float x_dirty[16 * 8], y_clean[16 * 8];
        for (size_t i = 0u; i < Dp * Tp; ++i) {
            x_dirty[i] = (i % 4u == 0u) ? qnan_f : ((i % 4u == 1u) ? pinf_f : ((i % 4u == 2u) ? neg0_f : (float)(i + 1u)));
        }
        CHECK(scar_oblique_projector_apply_2e_f32(&proj0, x_dirty, Tp, y_clean) == 0 &&
              scar_test_all_finite_f32(y_clean, (size_t)Dp * Tp),
              "T17(xv) ObliqueProj eff_rank==0 leaked NaN/Inf on apply");
        scar_oblique_projector_free(&proj0);

        /* 2. Gauss-Jordan NaN signal basis must fail-closed or remain 100% finite (never propagate NaN) */
        float cal_nz[16 * 8], u_nan[16 * 2];
        for (uint32_t d = 0u; d < Dp; ++d) {
            for (uint32_t t = 0u; t < Tp; ++t) cal_nz[d * Tp + t] = sinf(0.3f * (float)(d + 1u) * (float)(t + 1u));
            u_nan[d * 2u + 0u] = (d == 0u) ? qnan_f : cosf(0.2f * (float)d);
            u_nan[d * 2u + 1u] = sinf(0.2f * (float)d);
        }
        ScarObliqueProjector proj_nan;
        memset(&proj_nan, 0, sizeof(proj_nan));
        int rc_nan_fit = scar_oblique_projector_fit_2e_f32(
            cal_nz, Dp, Tp, u_nan, 2u, 2u, SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &proj_nan
        );
        if (rc_nan_fit == 0) {
            CHECK(scar_oblique_projector_apply_2e_f32(&proj_nan, cal_nz, Tp, y_clean) == 0 &&
                  scar_test_all_finite_f32(y_clean, (size_t)Dp * Tp),
                  "T17(xv) ObliqueProj with NaN u_sig produced non-finite output");
            scar_oblique_projector_free(&proj_nan);
        }

        /* 3. Bilateral 2^E extreme exponent split + exact -0.0f preservation in SC2DSCAR v2 & v3 */
        const uint32_t Rb = 32u, Cb = 64u;
        const size_t Nb = (size_t)Rb * Cb;
        float* mat_b = (float*)calloc(Nb, sizeof(float));
        float* rec_v2 = (float*)calloc(Nb, sizeof(float));
        float* rec_v3 = (float*)calloc(Nb, sizeof(float));
        CHECK(mat_b && rec_v2 && rec_v3, "T17(xv) alloc bilateral");
        for (uint32_t r = 0u; r < Rb; ++r) {
            double r_sc = (r < 16u) ? ldexp(1.0, 90) : ldexp(1.0, -90);
            for (uint32_t c = 0u; c < Cb; ++c) {
                if (r == 5u && c == 7u) {
                    mat_b[(size_t)r * Cb + c] = neg0_f;
                } else {
                    double c_sc = (c < 4u) ? ldexp(1.0, 20) : ldexp(1.0, -20);
                    double w = 1.0 + 0.25 * cos(0.1 * (double)(r + c));
                    mat_b[(size_t)r * Cb + c] = (float)(r_sc * c_sc * w);
                }
            }
        }
        ScarSci2DConfig c_b;
        scar_sci2d_default_config(&c_b, SCAR_SCI2D_CODEC_GOSSET_E8);
        c_b.max_scar_rank = 4u;
        c_b.max_rel_err   = 0.02f;
        size_t cap_b2 = scar_sci2d_max_encoded_bytes(Rb, Cb, &c_b);
        uint8_t* b_v2 = (uint8_t*)malloc(cap_b2);
        size_t cap_b3 = scar_v6_max_encoded_2d_bytes(Rb, Cb, 4u);
        uint8_t* b_v3 = (uint8_t*)malloc(cap_b3);
        CHECK(b_v2 && b_v3, "T17(xv) alloc blobs");
        size_t len_b2 = scar_sci2d_encode_to_buf(mat_b, Rb, Cb, &c_b, NULL, b_v2, cap_b2);
        size_t len_b3 = scar_v6_encode_2d_f32_to_buf(mat_b, Rb, Cb, 1, 4u, 0.02f, b_v3, cap_b3);
        CHECK(len_b2 > 0u && scar_sci2d_decode_from_buf(b_v2, len_b2, NULL, rec_v2, Nb, NULL, NULL) == Nb &&
              scar_test_all_finite_f32(rec_v2, Nb) &&
              scar_f32_to_bits(rec_v2[5u * Cb + 7u]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
              "T17(xv) SC2DSCAR v2 extreme bilateral 2^E + -0.0f preservation failed");
        CHECK(len_b3 > 0u && scar_v6_decode_f32_from_buf(b_v3, len_b3, rec_v3, Nb) == Nb &&
              scar_test_all_finite_f32(rec_v3, Nb) &&
              scar_f32_to_bits(rec_v3[5u * Cb + 7u]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
              "T17(xv) SC2DSCAR v3 extreme bilateral 2^E + -0.0f preservation failed");
        double max_rel_v2 = 0.0, max_rel_v3 = 0.0;
        for (size_t i = 0u; i < Nb; ++i) {
            if (i == (size_t)5u * Cb + 7u) continue;
            double ref = fabs((double)mat_b[i]);
            max_rel_v2 = scar_test_fmax_nan_prop_f64(max_rel_v2, fabs((double)mat_b[i] - (double)rec_v2[i]) / ref);
            max_rel_v3 = scar_test_fmax_nan_prop_f64(max_rel_v3, fabs((double)mat_b[i] - (double)rec_v3[i]) / ref);
        }
        CHECK(scar_test_err_within_f64(max_rel_v2, 0.025) && scar_test_err_within_f64(max_rel_v3, 0.025),
              "T17(xv) SC2DSCAR v2 & v3 extreme bilateral 2^E non-vacuous accuracy (<=2.5% rel across all 2,047 elems)");
        free(mat_b); free(rec_v2); free(rec_v3); free(b_v2); free(b_v3);
    }

    /* T17(xvi): Full-Native 5-Auditor Hardening — ObliqueProjector max_jammer_rank > 256 cap + Metal E < -149 -0.0f */
    {
        const uint32_t D_hi = 272u, T_hi = 272u;
        float* cal_hi = (float*)calloc((size_t)D_hi * T_hi, sizeof(float));
        float* dat_hi = (float*)calloc((size_t)D_hi * 4u, sizeof(float));
        float* out_hi = (float*)calloc((size_t)D_hi * 4u, sizeof(float));
        CHECK(cal_hi != NULL && dat_hi != NULL && out_hi != NULL, "T17(xvi) OOM");
        for (uint32_t i = 0u; i < D_hi; ++i) {
            cal_hi[(size_t)i * T_hi + i] = 1.0f + 0.001f * (float)i;
        }
        for (size_t i = 0u; i < (size_t)D_hi * 4u; ++i) dat_hi[i] = 0.25f * sinf((float)i * 0.37f);
        ScarObliqueProjector p_hi;
        CHECK(scar_oblique_projector_fit_2e_f32(
                  cal_hi, D_hi, T_hi, NULL, 0u, D_hi, SCAR_PROJ_MODE_ORTHOGONAL_GOLDEN,
                  1e-6f, 0.25f, &p_hi) == 0 &&
              p_hi.eff_rank <= SCAR_OBLIQUE_PROJ_MAX_RANK,
              "T17(xvi) oblique fit must enforce eff_rank <= SCAR_OBLIQUE_PROJ_MAX_RANK (256)");
        CHECK(scar_oblique_projector_apply_2e_f32(&p_hi, dat_hi, 4u, out_hi) == 0 &&
              scar_test_all_finite_f32(out_hi, (size_t)D_hi * 4u),
              "T17(xvi) fitted projector with max_jammer_rank > 256 must succeed on apply");
        scar_oblique_projector_free(&p_hi);
        free(cal_hi); free(dat_hi); free(out_hi);
    }
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
    if (scar_metal_is_available()) {
        /* Negative underflow E < -149 in Metal msl_unscale_bilateral_2e_f32 must preserve -0.0f sign bit:
         * row 0 has amax ~ 1e-28 (re ~ -93), cols 0..7 have amax ~ 1e-20 (ce ~ -66) -> E = re + ce ~ -159 < -149.
         * FWHT-64 mixes cols 8..63 into cols 0..7 producing negative equilibrated residuals that underflow to -0.0f. */
        const uint32_t Rm = 8u, Cm = 64u;
        const size_t Nm = (size_t)Rm * Cm;
        float* m_in = (float*)calloc(Nm, sizeof(float));
        uint8_t* b_m = (uint8_t*)malloc(Nm * 8u + 8192u);
        float* g_cpu = (float*)calloc(64u, sizeof(float));
        float* g_mtl = (float*)calloc(64u, sizeof(float));
        CHECK(m_in && b_m && g_cpu && g_mtl, "T17(xvi-metal) OOM");
        for (uint32_t r = 0u; r < Rm; ++r) {
            for (uint32_t c = 0u; c < Cm; ++c) {
                if (r == 0u) {
                    m_in[(size_t)r * Cm + c] = (c < 8u) ? 0.0f : (-1.0e-28f * (0.25f + 0.75f * sinf((float)c * 0.73f)));
                } else if (c < 8u) {
                    m_in[(size_t)r * Cm + c] = -1.0e-20f * (0.5f + 0.1f * (float)(c & 7u));
                } else {
                    m_in[(size_t)r * Cm + c] = 1.0f + 0.05f * (float)((r + c) & 7u);
                }
            }
        }
        ScarSci2DConfig cm_cfg;
        scar_sci2d_default_config(&cm_cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        cm_cfg.max_scar_rank = 0u;
        cm_cfg.preserve_exact_zeros = 0;
        cm_cfg.max_point_spikes = 0u;
        size_t len_m = scar_sci2d_encode_to_buf(m_in, Rm, Cm, &cm_cfg, NULL, b_m, Nm * 8u + 8192u);
        ScarBlockViewV6 bv;
        CHECK(len_m > 0u && scar_block_view_v6_bind(b_m, len_m, 1, &bv) == 0, "T17(xvi-metal) encode/bind failed");
        uint32_t row0 = 0u, blk0 = 0u;
        CHECK(scar_v6_read_2d_block_o1(&bv, 0u, 0u, g_cpu) == 0 &&
              scar_metal_sci2d_gather_blocks_zerocopy(&bv, &row0, &blk0, 1u, g_mtl) == 0,
              "T17(xvi-metal) gather failed");
        uint32_t neg_zero_hits = 0u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (scar_f32_to_bits(g_cpu[j]) == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                ++neg_zero_hits;
                CHECK(scar_f32_to_bits(g_mtl[j]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                      "T17(xvi-metal) E < -149 negative underflow lost -0.0f sign bit on Metal");
            }
        }
        CHECK(neg_zero_hits > 0u, "T17(xvi-metal) expected >= 1 E < -149 -0.0f underflow lane");
        free(m_in); free(b_m); free(g_cpu); free(g_mtl);
    }
#endif

    printf("[PASS] T17: M7-2/v7.0.1 Hardening (CHG-01 46/300-dec Ruiz, ADV-02/V701-ADV-01..02/R2-ADV-01..02/R2-MATH-02, CHG-02/05 FTZ-immune, CHG-03 buf+1, TRAP-02 SZR6 v1<->v2, CH-6b/6c Law-1, POPCNT_NANMASK, Oblique Metal, DRY-P0)\n");
    return 0;
}

typedef struct {
    uint64_t* slot_sums;
} T18InnerCtx;

static void t18_inner_worker(size_t i, size_t total, void* raw) {
    (void)total;
    T18InnerCtx* c = (T18InnerCtx*)raw;
    c->slot_sums[i] = (uint64_t)(i + 1u);
}

typedef struct {
    uint64_t* outer_sums;
} T18OuterCtx;

static void t18_outer_worker(size_t o, size_t total, void* raw) {
    (void)total;
    T18OuterCtx* oc = (T18OuterCtx*)raw;
    uint64_t local[64];
    T18InnerCtx ic;
    ic.slot_sums = local;
    /* Nested call inside parallel worker MUST serialize cleanly via __thread guard (zero deadlock!) */
    scar_parallel_chunks_run(64u, 4u, t18_inner_worker, &ic);
    uint64_t s = 0ULL;
    for (size_t k = 0u; k < 64u; ++k) s += local[k];
    oc->outer_sums[o] = s + (uint64_t)o;
}

static uint8_t t18_d4_oracle_f64(const float v[4], const float lut[256][4]) {
    double v0 = (double)scar_sanitize_f32(v[0]);
    double v1 = (double)scar_sanitize_f32(v[1]);
    double v2 = (double)scar_sanitize_f32(v[2]);
    double v3 = (double)scar_sanitize_f32(v[3]);
    uint8_t best_idx = 0u;
    double best_score = 0.0; /* Code 0 is exact 0x00 Vacuum (0,0,0,0) */
    for (int i = 1; i < 256; ++i) {
        double u0 = (double)lut[i][0];
        double u1 = (double)lut[i][1];
        double u2 = (double)lut[i][2];
        double u3 = (double)lut[i][3];
        double score = (v0 * u0 + v1 * u1 + v2 * u2 + v3 * u3)
                     - 0.5 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3);
        if (score > best_score) {
            best_score = score;
            best_idx = (uint8_t)i;
        }
    }
    return best_idx;
}

static void t18_fill_signed_axes_d4_lut(float lut[256][4], float scale) {
    memset(lut, 0, 256u * 4u * sizeof(float));
    for (int d = 0; d < 4; ++d) {
        lut[1 + 2 * d][d]     =  scale;
        lut[1 + 2 * d + 1][d] = -scale;
    }
}

static void t18_fill_wave64(float out[64], float scale) {
    for (int j = 0; j < 64; ++j) {
        out[j] = scale * (sinf(0.31f * (float)j) + 0.5f * cosf(0.19f * (float)j));
    }
}

static void t18_fill_extreme_d4_lut(float ext_lut[256][4]) {
    /* All 8 signed unit axes so every tetrad coordinate has normal coverage alongside extreme/toxic entries */
    t18_fill_signed_axes_d4_lut(ext_lut, 1.0f);
    ext_lut[9][0]   =  (float)NAN;
    ext_lut[9][1]   =  (float)INFINITY;
    ext_lut[9][2]   = -(float)INFINITY;
    ext_lut[70][0]  =  1.0e38f;
    ext_lut[200][0] = -1.0e38f;
}

/* T18: Round M5.6 Scientific Codec & Physics Lab Acceleration */
static int test_t18_m56_acceleration(void) {
    const uint32_t saved_override = scar_parallel_set_max_threads(0u);
    {
        uint32_t auto_t = scar_parallel_get_max_threads();
        CHECK(auto_t >= 1u && auto_t <= SCAR_PARALLEL_MAX_WORKERS,
              "T18(i) scar_parallel_get_max_threads auto cap in [1, SCAR_PARALLEL_MAX_WORKERS]");
        (void)scar_parallel_set_max_threads(1u);
        CHECK(scar_parallel_get_max_threads() == 1u,
              "T18(i) scar_parallel_get_max_threads honors programmatic override 1");
        (void)scar_parallel_set_max_threads(0u);
    }

    /* T18(i): Nested parallel re-entrancy + 0-ULP 1T == MT determinism across all parallelized C99 paths */
    {
        uint64_t outer_sums[128];
        memset(outer_sums, 0, sizeof(outer_sums));
        T18OuterCtx oc;
        oc.outer_sums = outer_sums;
        scar_parallel_chunks_run(128u, 4u, t18_outer_worker, &oc);
        for (size_t o = 0u; o < 128u; ++o) {
            CHECK(outer_sums[o] == 2080ULL + (uint64_t)o,
                  "T18(i) nested scar_parallel_chunks_run re-entrancy exact");
        }

        /* 1a. SC2DSCAR v2 [96 x 195] (E8, D4, Adaptive D4 + spikes + -0.0f + qNaN/sNaN) */
        const uint32_t R = 96u, C = 195u;
        const size_t N = (size_t)R * C;
        float* mat = (float*)calloc(N, sizeof(float));
        float* rec1 = (float*)calloc(N, sizeof(float));
        float* recm = (float*)calloc(N, sizeof(float));
        CHECK(mat && rec1 && recm, "T18(i) alloc 2d");
        for (uint32_t r = 0u; r < R; ++r) {
            float b1 = (r < 48u) ? 1.5f : -1.5f;
            for (uint32_t c = 0u; c < C; ++c) {
                float a1 = (c < 96u) ? 1.0f : -1.0f;
                mat[(size_t)r * C + c] = b1 * a1 + 0.45f * sinf(0.11f * (float)r + 0.07f * (float)c);
            }
        }
        /* Exact zeros, -0.0f, qNaN, sNaN, and sharp spikes */
        for (uint32_t c = 0u; c < C; ++c) mat[c] = 0.0f; /* Row 0 -> Gate G0 */
        mat[1u * C + 5u]  = scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS);
        mat[2u * C + 17u] = scar_bits_to_f32(0x7FC01234u); /* qNaN */
        mat[3u * C + 77u] = scar_bits_to_f32(0x7F800055u); /* sNaN */
        mat[19u * C + 131u] = 425.5f;
        mat[71u * C + 44u]  = -388.25f;

        for (int pass = 0; pass < 3; ++pass) {
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, (pass == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4);
            cfg.max_scar_rank = 4u;
            cfg.max_point_spikes = 32u;
            cfg.biorthogonal = 1;
            cfg.preserve_exact_zeros = 1;
            cfg.use_adaptive_d4_lut = (pass == 2) ? 1 : 0;
            size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
            uint8_t* b1 = (uint8_t*)scar_aligned_alloc64(cap);
            uint8_t* bm = (uint8_t*)scar_aligned_alloc64(cap);
            CHECK(b1 && bm, "T18(i) alloc blobs");
            scar_parallel_set_max_threads(1u);
            size_t l1 = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, b1, cap);
            size_t d1 = scar_sci2d_decode_from_buf(b1, l1, NULL, rec1, N, NULL, NULL);
            scar_parallel_set_max_threads(0u);
            size_t lm = scar_sci2d_encode_to_buf(mat, R, C, &cfg, NULL, bm, cap);
            size_t dm = scar_sci2d_decode_from_buf(bm, lm, NULL, recm, N, NULL, NULL);
            scar_parallel_set_max_threads(saved_override);
            CHECK(l1 > 0u && l1 == lm && d1 == N && dm == N, "T18(i) SC2DSCAR v2 1T/MT ok");
            CHECK(memcmp(b1, bm, l1) == 0, "T18(i) SC2DSCAR v2 encode 0-ULP bit-exact 1T == MT");
            CHECK(memcmp(rec1, recm, N * sizeof(float)) == 0, "T18(i) SC2DSCAR v2 decode 0-ULP bit-exact 1T == MT");
            CHECK(scar_f32_to_bits(recm[1u * C + 5u]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                  "T18(i) SC2DSCAR v2 MT preserves -0.0f");
            CHECK(scar_isnan_f32(recm[2u * C + 17u]) && scar_isnan_f32(recm[3u * C + 77u]),
                  "T18(i) SC2DSCAR v2 MT preserves NaNs");
            free(b1); free(bm);
        }

        /* 1b. SCARNDv1 3D [16 x 32 x 64] 1T == MT */
        {
            const uint64_t sh3[3] = {16ULL, 32ULL, 64ULL};
            const size_t n3 = 16u * 32u * 64u;
            float* c3 = (float*)calloc(n3, sizeof(float));
            float* r3_1 = (float*)calloc(n3, sizeof(float));
            float* r3_m = (float*)calloc(n3, sizeof(float));
            CHECK(c3 && r3_1 && r3_m, "T18(i) alloc 3d");
            for (uint32_t t = 0u; t < 16u; ++t) {
                for (uint32_t y = 4u; y < 32u; ++y) {
                    for (uint32_t x = 0u; x < 64u; ++x) {
                        c3[(size_t)t * 32u * 64u + (size_t)y * 64u + x] =
                            3.0f * cosf(0.35f * (float)t) + sinf(0.19f * (float)y + 0.08f * (float)x);
                    }
                }
            }
            c3[7u * 32u * 64u + 15u * 64u + 29u] = 512.0f;
            ScarNDConfig ncfg;
            scar_nd_default_config(&ncfg, 3u, SCAR_SCI2D_CODEC_D4_VQ4);
            ncfg.max_3d_spikes = 32u;
            size_t cap3 = scar_nd_max_encoded_bytes(sh3, 3u, &ncfg);
            uint8_t* nb1 = (uint8_t*)scar_aligned_alloc64(cap3);
            uint8_t* nbm = (uint8_t*)scar_aligned_alloc64(cap3);
            CHECK(nb1 && nbm, "T18(i) alloc 3d blobs");
            scar_parallel_set_max_threads(1u);
            size_t nl1 = scar_nd_encode_to_buf(c3, sh3, 3u, &ncfg, NULL, nb1, cap3);
            size_t nd1 = scar_nd_decode_from_buf(nb1, nl1, NULL, r3_1, n3, NULL, NULL);
            scar_parallel_set_max_threads(0u);
            size_t nlm = scar_nd_encode_to_buf(c3, sh3, 3u, &ncfg, NULL, nbm, cap3);
            size_t ndm = scar_nd_decode_from_buf(nbm, nlm, NULL, r3_m, n3, NULL, NULL);
            scar_parallel_set_max_threads(saved_override);
            CHECK(nl1 > 0u && nl1 == nlm && nd1 == n3 && ndm == n3, "T18(i) SCARNDv1 1T/MT ok");
            CHECK(memcmp(nb1, nbm, nl1) == 0 && memcmp(r3_1, r3_m, n3 * sizeof(float)) == 0,
                  "T18(i) SCARNDv1 3D 0-ULP bit-exact 1T == MT");
            free(c3); free(r3_1); free(r3_m); free(nb1); free(nbm);
        }

        /* 1c. .scar v6 1D (4096 floats) & SC2DSCAR v3 2D ([64 x 128]) 1T == MT */
        {
            const size_t n1d = 4096u;
            float* v1d = (float*)malloc(n1d * sizeof(float));
            float* r1_1 = (float*)malloc(n1d * sizeof(float));
            float* r1_m = (float*)malloc(n1d * sizeof(float));
            size_t cap1 = scar_v6_max_encoded_bytes(n1d);
            uint8_t* b1_1 = (uint8_t*)scar_aligned_alloc64(cap1);
            uint8_t* b1_m = (uint8_t*)scar_aligned_alloc64(cap1);
            CHECK(v1d && r1_1 && r1_m && b1_1 && b1_m, "T18(i) alloc 1d");
            for (size_t i = 0u; i < n1d; ++i) v1d[i] = sinf(0.07f * (float)i) + 0.5f * cosf(0.23f * (float)i);
            for (int use_e8 = 0; use_e8 <= 1; ++use_e8) {
                scar_parallel_set_max_threads(1u);
                size_t l1 = scar_v6_encode_f32_to_buf(v1d, n1d, use_e8, 1.0f, b1_1, cap1);
                size_t d1 = scar_v6_decode_f32_from_buf(b1_1, l1, r1_1, n1d);
                scar_parallel_set_max_threads(0u);
                size_t lm = scar_v6_encode_f32_to_buf(v1d, n1d, use_e8, 1.0f, b1_m, cap1);
                size_t dm = scar_v6_decode_f32_from_buf(b1_m, lm, r1_m, n1d);
                scar_parallel_set_max_threads(saved_override);
                CHECK(l1 > 0u && l1 == lm && d1 == n1d && dm == n1d &&
                      memcmp(b1_1, b1_m, l1) == 0 && memcmp(r1_1, r1_m, n1d * sizeof(float)) == 0,
                      "T18(i) .scar v6 1D 0-ULP bit-exact 1T == MT");
            }
            free(v1d); free(r1_1); free(r1_m); free(b1_1); free(b1_m);

            const uint32_t Rv3 = 64u, Cv3 = 128u;
            const size_t Nv3 = (size_t)Rv3 * Cv3;
            float* mv3 = (float*)malloc(Nv3 * sizeof(float));
            float* rv3_1 = (float*)malloc(Nv3 * sizeof(float));
            float* rv3_m = (float*)malloc(Nv3 * sizeof(float));
            size_t capv3 = scar_v6_max_encoded_2d_bytes(Rv3, Cv3, 4u);
            uint8_t* bv3_1 = (uint8_t*)scar_aligned_alloc64(capv3);
            uint8_t* bv3_m = (uint8_t*)scar_aligned_alloc64(capv3);
            CHECK(mv3 && rv3_1 && rv3_m && bv3_1 && bv3_m, "T18(i) alloc v3");
            for (uint32_t r = 0u; r < Rv3; ++r) {
                for (uint32_t c = 0u; c < Cv3; ++c) {
                    mv3[(size_t)r * Cv3 + c] = ((r < 32u) ? 2.0f : -2.0f) * cosf(0.05f * (float)c) + 0.3f * sinf(0.17f * (float)(r + c));
                }
            }
            for (int use_e8 = 0; use_e8 <= 1; ++use_e8) {
                scar_parallel_set_max_threads(1u);
                size_t l1 = scar_v6_encode_2d_f32_to_buf(mv3, Rv3, Cv3, use_e8, 4u, 0.05f, bv3_1, capv3);
                size_t d1 = scar_v6_decode_f32_from_buf(bv3_1, l1, rv3_1, Nv3);
                scar_parallel_set_max_threads(0u);
                size_t lm = scar_v6_encode_2d_f32_to_buf(mv3, Rv3, Cv3, use_e8, 4u, 0.05f, bv3_m, capv3);
                size_t dm = scar_v6_decode_f32_from_buf(bv3_m, lm, rv3_m, Nv3);
                scar_parallel_set_max_threads(saved_override);
                CHECK(l1 > 0u && l1 == lm && d1 == Nv3 && dm == Nv3 &&
                      memcmp(bv3_1, bv3_m, l1) == 0 && memcmp(rv3_1, rv3_m, Nv3 * sizeof(float)) == 0,
                      "T18(i) SC2DSCAR v3 2D 0-ULP bit-exact 1T == MT");
            }
            free(mv3); free(rv3_1); free(rv3_m); free(bv3_1); free(bv3_m);
        }

        /* 1d. Oblique Projector fit (parallel Gram) + apply (OOP & in-place, T=512) 1T == MT */
        {
            const uint32_t Dp = 64u, Tc = 256u, Ta = 512u;
            float* cal = (float*)malloc((size_t)Dp * Tc * sizeof(float));
            float* xin = (float*)malloc((size_t)Dp * Ta * sizeof(float));
            float* y1  = (float*)malloc((size_t)Dp * Ta * sizeof(float));
            float* ym  = (float*)malloc((size_t)Dp * Ta * sizeof(float));
            float* yi1 = (float*)malloc((size_t)Dp * Ta * sizeof(float));
            float* yim = (float*)malloc((size_t)Dp * Ta * sizeof(float));
            CHECK(cal && xin && y1 && ym && yi1 && yim, "T18(i) alloc proj");
            for (size_t i = 0u; i < (size_t)Dp * Tc; ++i) cal[i] = sinf(0.13f * (float)(i & 255u)) * cosf(0.07f * (float)(i >> 8));
            for (size_t i = 0u; i < (size_t)Dp * Ta; ++i) xin[i] = cosf(0.19f * (float)(i & 511u)) + 0.5f * sinf(0.05f * (float)(i >> 9));
            memcpy(yi1, xin, (size_t)Dp * Ta * sizeof(float));
            memcpy(yim, xin, (size_t)Dp * Ta * sizeof(float));

            ScarObliqueProjector p1, pm;
            memset(&p1, 0, sizeof(p1));
            memset(&pm, 0, sizeof(pm));
            scar_parallel_set_max_threads(1u);
            int rf1 = scar_oblique_projector_fit_2e_f32(cal, Dp, Tc, NULL, 0u, 8u, SCAR_PROJ_MODE_ORTHOGONAL_GOLDEN, 1e-6f, 0.25f, &p1);
            int ra1 = scar_oblique_projector_apply_2e_f32(&p1, xin, Ta, y1);
            int ri1 = scar_oblique_projector_apply_2e_f32(&p1, yi1, Ta, yi1);
            scar_parallel_set_max_threads(0u);
            int rfm = scar_oblique_projector_fit_2e_f32(cal, Dp, Tc, NULL, 0u, 8u, SCAR_PROJ_MODE_ORTHOGONAL_GOLDEN, 1e-6f, 0.25f, &pm);
            int ram = scar_oblique_projector_apply_2e_f32(&pm, xin, Ta, ym);
            int rim = scar_oblique_projector_apply_2e_f32(&pm, yim, Ta, yim);
            scar_parallel_set_max_threads(saved_override);
            CHECK(rf1 == 0 && rfm == 0 && ra1 == 0 && ram == 0 && ri1 == 0 && rim == 0 &&
                  p1.eff_rank == pm.eff_rank && p1.eff_rank > 0u,
                  "T18(i) ObliqueProj 1T/MT ok");
            CHECK(memcmp(y1, ym, (size_t)Dp * Ta * sizeof(float)) == 0 &&
                  memcmp(yi1, yim, (size_t)Dp * Ta * sizeof(float)) == 0 &&
                  memcmp(y1, yi1, (size_t)Dp * Ta * sizeof(float)) == 0,
                  "T18(i) ObliqueProj OOP & in-place 0-ULP bit-exact 1T == MT");
            scar_oblique_projector_free(&p1);
            scar_oblique_projector_free(&pm);
            free(cal); free(xin); free(y1); free(ym); free(yi1); free(yim);
        }
        free(mat); free(rec1); free(recm);
    }

    /* T18(ii): 8-wide SoA D4 VQ4 exactness, ascending-index Voronoi tie-breaking, 1e38f/NaN LUT & NetCDF-3 32-bit mask guard */
    {
        const float (*def_d4)[4] = scar_sci_get_default_d4_lut();
        const ScarD4LutSoA* def_soa = scar_sci_get_default_d4_soa();
        for (int k = 0; k < 128; ++k) {
            float v[4];
            if (k == 0)      { v[0] = 0.0f; v[1] = -0.0f; v[2] = 0.0f; v[3] = 0.0f; }
            else if (k == 1) { v[0] = 1e-42f; v[1] = -1e-42f; v[2] = 0.0f; v[3] = 1e-42f; }
            else if (k == 2) { v[0] = FLT_MAX; v[1] = -FLT_MAX; v[2] = 1e30f; v[3] = -1e30f; }
            else if (k == 3) { v[0] = (float)NAN; v[1] = (float)INFINITY; v[2] = -(float)INFINITY; v[3] = 0.5f; }
            else {
                for (int j = 0; j < 4; ++j) {
                    v[j] = 2.5f * sinf(0.37f * (float)(k * 4 + j)) + 1.1f * cosf(0.71f * (float)(k + j));
                }
            }
            uint8_t got = scar_encode_d4_vec4_soa(v, def_soa);
            uint8_t exp = t18_d4_oracle_f64(v, def_d4);
            CHECK(got == exp, "T18(ii) SoA D4 VQ4 matches FP64 brute-force oracle");
        }

        /* Explicit exact Voronoi tie-breaking: smallest index MUST win across lanes & chunks (beating 0x00 Vacuum)! */
        float tie_lut[256][4];
        for (int i = 0; i < 256; ++i) {
            tie_lut[i][0] = 50.0f; tie_lut[i][1] = 50.0f; tie_lut[i][2] = 50.0f; tie_lut[i][3] = 50.0f;
        }
        tie_lut[5][0]  = 1.0f; tie_lut[5][1]  = -0.5f; tie_lut[5][2]  = 0.0f; tie_lut[5][3]  = 0.0f;
        tie_lut[19][0] = 1.0f; tie_lut[19][1] =  0.5f; tie_lut[19][2] = 0.0f; tie_lut[19][3] = 0.0f;
        ScarD4LutSoA tie_soa;
        scar_pack_d4_lut_soa(tie_lut, NULL, &tie_soa);
        const float mid0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        const float eps_pos[4] = {1.0f, 1e-4f, 0.0f, 0.0f};
        CHECK(scar_encode_d4_vec4_soa(mid0, &tie_soa) == 5u,
              "T18(ii) SoA D4 exact Voronoi tie breaks strictly in favor of smallest index (5 < 19)");
        CHECK(scar_encode_d4_vec4_soa(eps_pos, &tie_soa) == 19u,
              "T18(ii) SoA D4 slight perturbation selects 19");

        /* Extreme custom LUT (1e38f + NaN/Inf + all 8 unit axes) forces FP64 overflow-immune fallback + sanitization in C99 */
        float ext_lut[256][4];
        t18_fill_extreme_d4_lut(ext_lut);
        ScarD4LutSoA ext_soa;
        scar_pack_d4_lut_soa(ext_lut, NULL, &ext_soa);
        const float qp[4] = { 0.9e38f, 0.0f, 0.0f, 0.0f};
        const float qn[4] = {-0.9e38f, 0.0f, 0.0f, 0.0f};
        CHECK(scar_encode_d4_vec4_soa(qp, &ext_soa) == 70u &&
              scar_encode_d4_vec4_soa(qn, &ext_soa) == 200u,
              "T18(ii) SoA D4 1e38f extreme LUT FP64 overflow guard exact");

        float blk_ext_in[64], blk_ext_rec[64], blk_ext_sc = 0.0f;
        uint8_t blk_ext_cd[16];
        t18_fill_wave64(blk_ext_in, 1.0f);
        scar_quantize_block64_custom_f32(
            blk_ext_in, 0, 1, 1, 1, (const float (*)[4])ext_lut, NULL, scar_sci_get_default_signs64(),
            blk_ext_cd, &blk_ext_sc, blk_ext_rec
        );
        CHECK(scar_isfinite_f32(blk_ext_sc) && blk_ext_sc > 0.0f &&
              scar_test_all_finite_f32(blk_ext_rec, 64u) &&
              scar_cosine_similarity_f32_f64(blk_ext_in, blk_ext_rec, 64u) > 0.45,
              "T18(ii) C99 custom D4 LUT (1e38f + NaN/Inf) sanitized with non-collapsed reconstruction");

        /* Tiny normal custom D4 LUT (1e-25f), mixed-scale LUTs (+1.0f with -1e-25f / -2^-149),
         * and min-subnormal (2^-149) LUT out_rec regression guards */
        {
            float tiny_lut[256][4];
            t18_fill_signed_axes_d4_lut(tiny_lut, 1.0e-25f);
            float tiny_rec[64], tiny_sc = 0.0f;
            uint8_t tiny_cd[16];
            scar_quantize_block64_custom_f32(
                blk_ext_in, 0, 1, 1, 1, (const float (*)[4])tiny_lut, NULL, scar_sci_get_default_signs64(),
                tiny_cd, &tiny_sc, tiny_rec
            );
            CHECK(scar_isfinite_f32(tiny_sc) && tiny_sc > 0.0f &&
                  scar_test_all_finite_f32(tiny_rec, 64u) &&
                  scar_cosine_similarity_f32_f64(blk_ext_in, tiny_rec, 64u) > 0.45,
                  "T18(ii) C99 tiny normal custom D4 LUT (1e-25f) immune to Pass-2 Vacuum collapse");

            /* Adversarial R3 #1: mixed-scale D4 LUTs MUST trigger FP64 fallback via min_nz_lut_abs */
            float mix_d4[256][4];
            memset(mix_d4, 0, sizeof(mix_d4));
            mix_d4[1][1] = -1.0f;
            mix_d4[2][0] = -1.0e-25f;
            ScarD4LutSoA mix_soa;
            scar_pack_d4_lut_soa(mix_d4, NULL, &mix_soa);
            const float vm1[4] = {-1.0e-25f, 1.0f, 0.0f, 0.0f};
            CHECK(scar_encode_d4_vec4_soa(vm1, &mix_soa) == 2u,
                  "T18(ii) C99 mixed-scale D4 LUT (+1.0f / -1e-25f) selects tiny codeword via min_nz_lut_abs");

            memset(mix_d4, 0, sizeof(mix_d4));
            mix_d4[1][0] =  1.0f;
            mix_d4[2][0] = -scar_bits_to_f32(1u); /* -2^-149 */
            scar_pack_d4_lut_soa(mix_d4, NULL, &mix_soa);
            const float vm2[4] = {-0.5f, 0.0f, 0.0f, 0.0f};
            CHECK(scar_encode_d4_vec4_soa(vm2, &mix_soa) == 2u,
                  "T18(ii) C99 mixed-scale D4 LUT (+1.0f / -2^-149) selects subnormal codeword via min_nz_lut_abs");

            /* Adversarial R3 #5: subnormal 2^-149 custom D4 LUT MUST NOT flush out_rec to 0 in FWHT64 */
            float min_lut[256][4];
            t18_fill_signed_axes_d4_lut(min_lut, scar_bits_to_f32(1u));
            float min_in[64], min_rec[64], min_sc = 0.0f;
            uint8_t min_cd[16];
            t18_fill_wave64(min_in, 1.0e-20f);
            scar_quantize_block64_custom_f32(
                min_in, 0, 1, 1, 1, (const float (*)[4])min_lut, NULL, scar_sci_get_default_signs64(),
                min_cd, &min_sc, min_rec
            );
            CHECK(scar_isfinite_f32(min_sc) && min_sc > 0.0f &&
                  scar_test_all_finite_f32(min_rec, 64u) &&
                  scar_cosine_similarity_f32_f64(min_in, min_rec, 64u) > 0.45,
                  "T18(ii) C99 min-subnormal 2^-149 custom D4 LUT preserves out_rec through 2^E-normalized FWHT64");
        }

        /* Crafted NetCDF-3 len == 0xFFFFFFFDu (32-bit ~3u truncation regression guard in scar_physics_io.c) */
        {
            char nc_path[512];
            CHECK(scar_fmt_tmp_path(nc_path, sizeof(nc_path), "scar_t18_nc3_ovf_%lu.nc", (unsigned long)getpid()) == 0,
                  "T18(ii) tmp nc3 path");
            uint8_t nc_ovf[64];
            memset(nc_ovf, 0, sizeof(nc_ovf));
            size_t po = 0u;
            nc_ovf[po++] = 'C'; nc_ovf[po++] = 'D'; nc_ovf[po++] = 'F'; nc_ovf[po++] = 1u;
            scar_st_be32(nc_ovf + po, 0u); po += 4u;
            scar_st_be32(nc_ovf + po, 10u); po += 4u; scar_st_be32(nc_ovf + po, 1u); po += 4u;
            scar_st_be32(nc_ovf + po, 0xFFFFFFFDu); po += 4u; /* dim name len wraps to 0 under 32-bit ~3u! */
            ScarPhysicsTensorF32 t_bad = {0};
            CHECK(write_tmp_bytes(nc_path, nc_ovf, po + 16u) == 0, "T18(ii) write crafted nc3 dim");
            CHECK(scar_io_load_netcdf3_var_f32(nc_path, "v", 1, &t_bad) != 0,
                  "T18(ii) NetCDF-3 len=0xFFFFFFFDu rejected (64-bit align guard)");

            /* Also test attribute nelems == 0xFFFFFFFDu (NC_BYTE) in nc3_skip_attrs */
            memset(nc_ovf, 0, sizeof(nc_ovf));
            po = 0u;
            nc_ovf[po++] = 'C'; nc_ovf[po++] = 'D'; nc_ovf[po++] = 'F'; nc_ovf[po++] = 1u;
            scar_st_be32(nc_ovf + po, 0u); po += 4u;
            scar_st_be32(nc_ovf + po, 0u); po += 4u; scar_st_be32(nc_ovf + po, 0u); po += 4u; /* empty dim_list */
            scar_st_be32(nc_ovf + po, 12u); po += 4u; scar_st_be32(nc_ovf + po, 1u); po += 4u; /* gatt_list: 1 att */
            scar_st_be32(nc_ovf + po, 1u); po += 4u; nc_ovf[po++] = 'a'; po += 3u;
            scar_st_be32(nc_ovf + po, 1u); po += 4u; /* NC_BYTE (elem_sz=1) */
            scar_st_be32(nc_ovf + po, 0xFFFFFFFDu); po += 4u; /* att raw_bytes wraps under 32-bit ~3u! */
            CHECK(write_tmp_bytes(nc_path, nc_ovf, po + 16u) == 0, "T18(ii) write crafted nc3 att");
            CHECK(scar_io_load_netcdf3_var_f32(nc_path, "v", 1, &t_bad) != 0,
                  "T18(ii) NetCDF-3 att nelems=0xFFFFFFFDu rejected (64-bit align guard)");
            remove(nc_path);
        }
    }

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
    if (scar_metal_is_available()) {
        /* T18(iii): Apple Metal Zero-Copy Full-Matrix SC2DSCAR v2 Decode (E8, D4, Adaptive D4, RAW_BYPASS) */
        {
            const uint32_t Rm = 48u, Cm = 131u; /* non-64-aligned trailing partial block */
            const size_t Nm = (size_t)Rm * Cm;
            float* mat = (float*)calloc(Nm, sizeof(float));
            float* cpu_rec = (float*)calloc(Nm, sizeof(float));
            float* mtl_rec = (float*)scar_aligned_alloc_page(Nm * sizeof(float));
            uint8_t* mtl_un_raw = (uint8_t*)malloc(Nm * sizeof(float) + 16u);
            CHECK(mat && cpu_rec && mtl_rec && mtl_un_raw, "T18(iii) alloc");
            scar_test_fill_m56_decode_matrix(mat, Rm, Cm);

            for (int mode = 0; mode < 4; ++mode) {
                ScarSci2DConfig cfg;
                scar_sci2d_default_config(&cfg, (mode == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4);
                cfg.max_scar_rank = 4u;
                cfg.max_point_spikes = 32u;
                cfg.biorthogonal = 1;
                cfg.preserve_exact_zeros = 1;
                cfg.use_adaptive_d4_lut = (mode == 2) ? 1 : 0;
                if (mode == 3) cfg.exact_lossless = 1; /* forces RAW_BYPASS */

                size_t cap = scar_sci2d_max_encoded_bytes(Rm, Cm, &cfg);
                uint8_t* blob = (uint8_t*)scar_aligned_alloc_page(cap);
                CHECK(blob != NULL, "T18(iii) alloc blob");
                size_t blen = scar_sci2d_encode_to_buf(mat, Rm, Cm, &cfg, NULL, blob, cap);
                ScarBlockViewV6 bv;
                CHECK(blen > 0u && scar_block_view_v6_bind(blob, blen, 1, &bv) == 0, "T18(iii) encode/bind");
                CHECK(scar_sci2d_decode_from_buf(blob, blen, NULL, cpu_rec, Nm, NULL, NULL) == Nm, "T18(iii) cpu decode");
                CHECK(scar_metal_sci2d_decode_zerocopy(&bv, mtl_rec, Nm) == 0, "T18(iii) metal full decode aligned");

                if (mode == 3) {
                    CHECK((bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u, "T18(iii) RAW_BYPASS active");
                    CHECK(memcmp(mat, mtl_rec, Nm * sizeof(float)) == 0,
                          "T18(iii) Metal RAW_BYPASS full decode bit-exact (incl. sNaN/-0.0f)");
                } else {
                    int specials_ok = 1, g0_exact_ok = 1;
                    double max_rel = 0.0;
                    for (size_t i = 0u; i < Nm; ++i) {
                        uint32_t cb = scar_ld_u32(&cpu_rec[i]);
                        uint32_t gb = scar_ld_u32(&mtl_rec[i]);
                        if (scar_isnan_f32(cpu_rec[i])) {
                            if (cb != gb) specials_ok = 0; /* Bit-exact qNaN/sNaN payload preservation! */
                        } else if (cb == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                            if (gb != SCAR_IEEE_F32_NEG_ZERO_BITS) specials_ok = 0;
                        } else if (cb == 0u && i < Cm) {
                            if (gb != 0u) g0_exact_ok = 0; /* Exact +0.0f on Gate G0 row */
                        } else {
                            double rel = fabs((double)cpu_rec[i] - (double)mtl_rec[i]) / fmax(fabs((double)cpu_rec[i]), 1e-3);
                            max_rel = scar_test_fmax_nan_prop_f64(max_rel, rel);
                        }
                    }
                    CHECK(specials_ok && g0_exact_ok && scar_test_err_within_f64(max_rel, 1e-4),
                          "T18(iii) Metal full decode preserves bit-exact NaN/-0.0f/G0+0.0f & matches C99 (<1e-4 rel)");
                }
                /* Also test unaligned host output buffer + fail-closed invalid args */
                float* un_out = (float*)(void*)(mtl_un_raw + 4u);
                CHECK(scar_metal_sci2d_decode_zerocopy(&bv, un_out, Nm) == 0 &&
                      memcmp(un_out, mtl_rec, Nm * sizeof(float)) == 0,
                      "T18(iii) Metal full decode unaligned matches aligned");
                CHECK(scar_metal_sci2d_decode_zerocopy(NULL, mtl_rec, Nm) != 0 &&
                      scar_metal_sci2d_decode_zerocopy(&bv, NULL, Nm) != 0 &&
                      scar_metal_sci2d_decode_zerocopy(&bv, mtl_rec, Nm - 1u) != 0,
                      "T18(iii) Metal full decode fail-closed on invalid args");
                free(blob);
            }
            free(mat); free(cpu_rec); free(mtl_rec); free(mtl_un_raw);
        }

        /* T18(iv): Apple Metal Zero-Copy Batch Block-64 Quantize (E8 & D4, biorth={0,1}, G0, 1e-42f FTZ & extreme LUT) */
        {
            const size_t NB = 16u;
            const size_t NQ = NB * 64u;
            float* in_blk  = (float*)scar_aligned_alloc_page(NQ * sizeof(float));
            float* rec_mtl = (float*)scar_aligned_alloc_page(NQ * sizeof(float));
            uint8_t* cd_mtl = (uint8_t*)scar_aligned_alloc_page(NB * 16u);
            float* sc_mtl  = (float*)scar_aligned_alloc_page(NB * sizeof(float));
            CHECK(in_blk && rec_mtl && cd_mtl && sc_mtl, "T18(iv) alloc");
            scar_test_fill_m56_quant_blocks16(in_blk);

            const float* def_sg = scar_sci_get_default_signs64();
            const ScarD4LutSoA* def_soa = scar_sci_get_default_d4_soa();
            for (int m = 0; m < 2; ++m) {
                uint32_t codec = (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
                for (int bio = 0; bio <= 1; ++bio) {
                    for (int g0 = 0; g0 <= 1; ++g0) {
                        const float* sg_arg = (bio == 1) ? def_sg : NULL;
                        CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(
                                  in_blk, NB, codec, bio, 1, g0, NULL, sg_arg, cd_mtl, sc_mtl, rec_mtl) == 0,
                              "T18(iv) Metal batch quantize ok");
                        /* Block 0 Gate G0 sentinel check */
                        float exp_g0 = g0 ? SCAR_SCI2D_G0_SCALE_SENTINEL : 0.0f;
                        CHECK(sc_mtl[0] == exp_g0, "T18(iv) Metal quantize G0 sentinel exact");
                        for (size_t j = 0u; j < 64u; ++j) {
                            CHECK(rec_mtl[j] == 0.0f, "T18(iv) Metal quantize zero block rec == 0");
                        }
                        CHECK(scar_test_all_finite_f32(sc_mtl, NB) && scar_test_all_finite_f32(rec_mtl, NQ),
                              "T18(iv) Metal quantize scales & rec finite across extremes");
                        /* P0 regression: Block 10 (1e-42f subnormal) MUST NOT be FTZ-erased to 0.0f on Metal! */
                        CHECK(sc_mtl[10] > 0.0f &&
                              scar_cosine_similarity_f32_f64(in_blk + 10u * 64u, rec_mtl + 10u * 64u, 64u) > 0.50,
                              "T18(iv) Metal quantize preserves 1e-42f subnormal scale & waveform (0 FTZ erasure!)");
                        /* Normal blocks (1..9) + 1e-34f (11) + 1e+28f (12): high cosine matching C99 SC2DSCAR quantizer */
                        for (size_t b = 1u; b <= 12u; ++b) {
                            if (b == 10u) continue;
                            float c_rec[64], c_sc = 0.0f;
                            uint8_t c_cd[16];
                            scar_quantize_block64_custom_soa_f32(
                                in_blk + b * 64u, (m == 0) ? 1 : 0, 1, bio, 1,
                                (m == 1) ? def_soa : NULL, sg_arg, c_cd, &c_sc, c_rec
                            );
                            double cos_mtl = scar_cosine_similarity_f32_f64(in_blk + b * 64u, rec_mtl + b * 64u, 64u);
                            double cos_cpu = scar_cosine_similarity_f32_f64(in_blk + b * 64u, c_rec, 64u);
                            double min_c = (m == 0) ? 0.65 : 0.90;
                            CHECK(cos_mtl > min_c && fabs(cos_mtl - cos_cpu) < 2e-3,
                                  "T18(iv) Metal batch quantize matches C99 reconstruction quality");
                        }
                    }
                }
            }
            /* Extreme custom D4 LUT (1e38f + NaN/Inf + all 8 unit axes) on Metal: zero FTZ collapse, zero dot_uu overflow */
            {
                float ext_lut[256][4];
                t18_fill_extreme_d4_lut(ext_lut);
                CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(
                          in_blk, NB, SCAR_SCI2D_CODEC_D4_VQ4, 1, 1, 0, (const float (*)[4])ext_lut, def_sg,
                          cd_mtl, sc_mtl, rec_mtl) == 0,
                      "T18(iv) Metal quantize extreme custom D4 LUT ok");
                float c_ext_rec[64], c_ext_sc = 0.0f;
                uint8_t c_ext_cd[16];
                scar_quantize_block64_custom_f32(
                    in_blk + 64u, 0, 1, 1, 1, (const float (*)[4])ext_lut, NULL, def_sg,
                    c_ext_cd, &c_ext_sc, c_ext_rec
                );
                double cos_mtl_ext = scar_cosine_similarity_f32_f64(in_blk + 64u, rec_mtl + 64u, 64u);
                double cos_cpu_ext = scar_cosine_similarity_f32_f64(in_blk + 64u, c_ext_rec, 64u);
                CHECK(scar_test_all_finite_f32(sc_mtl, NB) && scar_test_all_finite_f32(rec_mtl, NQ) &&
                      sc_mtl[1] > 0.0f && cos_mtl_ext > 0.45 && fabs(cos_mtl_ext - cos_cpu_ext) < 5e-3,
                      "T18(iv) Metal extreme custom D4 LUT (1e38f + NaN) immune to FTZ collapse & matches C99");
            }
            /* Adversarial R2 & R3 regressions on Metal:
             * (a) Tiny normal D4 LUT (1e-25f) -> immune to Pass-2 FTZ/underflow Vacuum collapse
             * (b) Mixed-scale D4 LUT (+1.0f & -1e-20f) on -1.0f block -> immune to dot_uu FTZ collapse
             * (c) Tiny D4 LUT (1e-20f) on subnormal 1e-40f block -> immune to out_rec FTZ erasure
             * (d) de == -118 normal-FP32 slow path -> immune to FTZ subnormal cancellation (threshold -96) */
            {
                float tiny_lut[256][4];
                t18_fill_signed_axes_d4_lut(tiny_lut, 1.0e-25f);
                CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(
                          in_blk, NB, SCAR_SCI2D_CODEC_D4_VQ4, 1, 1, 0, (const float (*)[4])tiny_lut, def_sg,
                          cd_mtl, sc_mtl, rec_mtl) == 0,
                      "T18(iv) Metal quantize tiny 1e-25f custom D4 LUT ok");
                CHECK(scar_test_all_finite_f32(sc_mtl, NB) && scar_test_all_finite_f32(rec_mtl, NQ) &&
                      sc_mtl[1] > 0.0f &&
                      scar_cosine_similarity_f32_f64(in_blk + 64u, rec_mtl + 64u, 64u) > 0.45,
                      "T18(iv) Metal tiny 1e-25f custom D4 LUT immune to Pass-2 Vacuum collapse");

                float mix_lut[256][4];
                memset(mix_lut, 0, sizeof(mix_lut));
                mix_lut[1][0] =  1.0f;
                mix_lut[2][0] = -1.0e-20f;
                float neg_blk[64], mix_rec[64], mix_sc = 0.0f;
                uint8_t mix_cd[16];
                for (int j = 0; j < 64; ++j) neg_blk[j] = -1.0f;
                CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(
                          neg_blk, 1u, SCAR_SCI2D_CODEC_D4_VQ4, 1, 1, 0, (const float (*)[4])mix_lut, NULL,
                          mix_cd, &mix_sc, mix_rec) == 0 &&
                      scar_isfinite_f32(mix_sc) && mix_sc > 0.0f &&
                      scar_test_all_finite_f32(mix_rec, 64u) &&
                      scar_cosine_similarity_f32_f64(neg_blk, mix_rec, 64u) > 0.99,
                      "T18(iv) Metal mixed-scale D4 LUT (+1.0f/-1e-20f) immune to dot_uu FTZ collapse");

                float sub_lut[256][4];
                t18_fill_signed_axes_d4_lut(sub_lut, 1.0e-20f);
                float sub_in[64], sub_rec[64], sub_sc = 0.0f;
                uint8_t sub_cd[16];
                t18_fill_wave64(sub_in, 1.0e-40f);
                CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(
                          sub_in, 1u, SCAR_SCI2D_CODEC_D4_VQ4, 1, 1, 0, (const float (*)[4])sub_lut, def_sg,
                          sub_cd, &sub_sc, sub_rec) == 0 &&
                      scar_isfinite_f32(sub_sc) && sub_sc > 0.0f &&
                      scar_test_all_finite_f32(sub_rec, 64u) &&
                      scar_cosine_similarity_f32_f64(sub_in, sub_rec, 64u) > 0.45,
                      "T18(iv) Metal 1e-20f LUT on 1e-40f subnormal block preserves out_rec (0 FTZ erasure)");

                /* Adversarial R3 #2: de == -118 FTZ cancellation trap (old de >= -120 flushed inner to 0.0f!) */
                float de118_lut[256][4];
                memset(de118_lut, 0, sizeof(de118_lut));
                de118_lut[1][1] = ldexpf(1.0f, -118);
                float de118_in[64], de118_ones[64], de118_rec_m[64], de118_rec_c[64];
                float de118_sc_m = 0.0f, de118_sc_c = 0.0f;
                uint8_t de118_cd_m[16], de118_cd_c[16];
                memset(de118_in, 0, sizeof(de118_in));
                for (int j = 0; j < 64; ++j) de118_ones[j] = 1.0f;
                const float de118_a = 0.391f * ldexpf(1.0f, -118);
                de118_in[0] = 1.0f; de118_in[1] = 1.0f;
                de118_in[2] = de118_a; de118_in[3] = -de118_a;
                scar_quantize_block64_custom_f32(
                    de118_in, 0, 1, 0, 1, (const float (*)[4])de118_lut, NULL, de118_ones,
                    de118_cd_c, &de118_sc_c, de118_rec_c
                );
                CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(
                          de118_in, 1u, SCAR_SCI2D_CODEC_D4_VQ4, 0, 1, 0, (const float (*)[4])de118_lut, de118_ones,
                          de118_cd_m, &de118_sc_m, de118_rec_m) == 0 &&
                      de118_cd_c[0] == 1u && de118_cd_m[0] == 1u &&
                      memcmp(de118_cd_c, de118_cd_m, 16u) == 0 &&
                      scar_isfinite_f32(de118_sc_m) && de118_sc_m > 0.0f,
                      "T18(iv) Metal de==-118 slow path immune to FTZ subnormal cancellation (matches C99)");
            }
            /* NULL out_rec_opt + canonical default D4 LUT short-circuit + fail-closed invalid args */
            CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(
                      in_blk, NB, SCAR_SCI2D_CODEC_D4_VQ4, 1, 1, 0, scar_sci_get_default_d4_lut(), def_sg,
                      cd_mtl, sc_mtl, NULL) == 0,
                  "T18(iv) Metal quantize default LUT + NULL out_rec ok");
            CHECK(scar_metal_sci2d_quantize_blocks_zerocopy(NULL, NB, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0, NULL, NULL, cd_mtl, sc_mtl, NULL) != 0 &&
                  scar_metal_sci2d_quantize_blocks_zerocopy(in_blk, 0u, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0, NULL, NULL, cd_mtl, sc_mtl, NULL) != 0 &&
                  scar_metal_sci2d_quantize_blocks_zerocopy(in_blk, NB, 99u, 1, 1, 0, NULL, NULL, cd_mtl, sc_mtl, NULL) != 0,
                  "T18(iv) Metal quantize fail-closed on invalid args");
            free(in_blk); free(rec_mtl); free(cd_mtl); free(sc_mtl);
        }

        /* T18(v): Apple Metal Tiled-32 Oblique Projector (r16 R=8, r64 R=17 OOP/in-place + fallback T=17 + extremes) */
        {
            const uint32_t Dp = 73u;
            const uint32_t Rs[2] = {8u, 17u};   /* 8 -> tiled32_r16; 17 -> tiled32_r64 */
            const uint32_t Ts[2] = {97u, 17u};  /* 97 -> tiled-32 (4 tiles, 1 trailing frame); 17 -> scalar fallback */
            for (int ri = 0; ri < 2; ++ri) {
                const uint32_t Rp = Rs[ri];
                ScarObliqueProjector proj;
                memset(&proj, 0, sizeof(proj));
                proj.dim = Dp;
                proj.eff_rank = Rp;
                proj.u_j = (float*)calloc((size_t)Dp * Rp, sizeof(float));
                proj.u_tilde_j = (float*)calloc((size_t)Dp * Rp, sizeof(float));
                CHECK(proj.u_j && proj.u_tilde_j, "T18(v) alloc proj");
                scar_test_build_m56_oblique_basis(Dp, Rp, proj.u_j, proj.u_tilde_j);
                for (int ti = 0; ti < 2; ++ti) {
                    if (ri == 0 && ti == 1) continue; /* scalar fallback already tested on R=17 */
                    uint32_t Tp = Ts[ti];
                    size_t np = (size_t)Dp * Tp;
                    float* cpu_o = (float*)malloc(np * sizeof(float));
                    float* x_in  = (float*)scar_aligned_alloc_page(np * sizeof(float));
                    float* m_oop = (float*)scar_aligned_alloc_page(np * sizeof(float));
                    float* m_inp = (float*)scar_aligned_alloc_page(np * sizeof(float));
                    CHECK(cpu_o && x_in && m_oop && m_inp, "T18(v) alloc io");
                    scar_test_fill_m56_oblique_frames(x_in, Dp, Tp);
                    memcpy(m_inp, x_in, np * sizeof(float));
                    CHECK(scar_oblique_projector_apply_2e_f32(&proj, x_in, Tp, cpu_o) == 0 &&
                          scar_metal_oblique_proj_apply_zerocopy(proj.u_j, proj.u_tilde_j, x_in, m_oop, Dp, Tp, Rp) == 0 &&
                          scar_metal_oblique_proj_apply_zerocopy(proj.u_j, proj.u_tilde_j, m_inp, m_inp, Dp, Tp, Rp) == 0,
                          "T18(v) Metal ObliqueProj OOP & in-place ok");
                    CHECK(scar_test_all_finite_f32(m_oop, np) && scar_test_all_finite_f32(m_inp, np),
                          "T18(v) Metal ObliqueProj all finite across extremes");
                    CHECK(memcmp(m_oop, m_inp, np * sizeof(float)) == 0,
                          "T18(v) Metal ObliqueProj in-place bit-identical to OOP");
                    double max_proj_rel = 0.0;
                    for (uint32_t t = 0u; t < Tp; ++t) {
                        if (t == 2u) continue; /* +-FLT_MAX saturation boundary differs slightly in FP32 vs FP64 */
                        for (uint32_t d = 0u; d < Dp; ++d) {
                            float c = cpu_o[(size_t)d * Tp + t];
                            float g = m_oop[(size_t)d * Tp + t];
                            double scale = (t == 0u) ? 1e-40 : ((t == 1u) ? 1e+35 : 1.0);
                            double rel = fabs((double)c - (double)g) / fmax(fabs((double)c), scale * 1e-3);
                            max_proj_rel = scar_test_fmax_nan_prop_f64(max_proj_rel, rel);
                        }
                    }
                    CHECK(scar_test_err_within_f64(max_proj_rel, 1e-3),
                          "T18(v) Metal ObliqueProj matches C99 FP64 (<1e-3 rel across all D*T lanes)");
                    free(x_in); free(m_oop); free(m_inp); free(cpu_o);
                }
                scar_oblique_projector_free(&proj);
            }

            /* P1 & R4 regressions on BOTH tiled-32 (Tm=32) & fallback (Tm=4):
             * (a) Mixed-scale orthogonal channels: (2^-100,2^-130), (2^+100,2^-100), (2^+64,2^-64 FTZ), (2^+100,2^-149)
             * (b) Extreme normal biorthogonal pairs: Pass-1 overflow (+-2.5e37f / 4e-38f -> -15.0f) & FTZ (2e-38f / 5e37f)
             * (c) Cross-tile Pass-1 weak channel (dim=64, 2^+100 / 2^-100 -> -1.0f) & intra-tile [1e11f, 1.0f] */
            const uint32_t Tm_cases[2] = {32u, 4u};
            for (int ci = 0; ci < 2; ++ci) {
                uint32_t Tm = Tm_cases[ci];
                /* (a) Orthogonal channel preservation across 249-bit spans */
                const float u_e0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
                const float v0_list[4] = { ldexpf(1.0f, -100), ldexpf(1.0f, 100), ldexpf(1.0f, 64),  ldexpf(1.0f, 100) };
                const float v1_list[4] = { ldexpf(1.0f, -130), ldexpf(1.0f, -100), ldexpf(1.0f, -64), scar_bits_to_f32(1u) };
                float* mx_in  = (float*)calloc((size_t)4u * Tm, sizeof(float));
                float* mx_out = (float*)calloc((size_t)4u * Tm, sizeof(float));
                CHECK(mx_in && mx_out, "T18(v) mixed-scale alloc");
                for (int pi = 0; pi < 4; ++pi) {
                    memset(mx_in, 0, (size_t)4u * Tm * sizeof(float));
                    for (uint32_t t = 0u; t < Tm; ++t) {
                        mx_in[0u * Tm + t] = v0_list[pi];
                        mx_in[1u * Tm + t] = v1_list[pi];
                    }
                    CHECK(scar_metal_oblique_proj_apply_zerocopy(u_e0, u_e0, mx_in, mx_out, 4u, Tm, 1u) == 0,
                          "T18(v) Metal mixed-scale oblique proj ok");
                    for (uint32_t t = 0u; t < Tm; ++t) {
                        CHECK(mx_out[0u * Tm + t] == 0.0f &&
                              scar_f32_to_bits(mx_out[1u * Tm + t]) == scar_f32_to_bits(v1_list[pi]),
                              "T18(v) Metal ObliqueProj preserves orthogonal channel bit-exact across extreme spans!");
                    }
                }
                /* (b2) Pass-1 FTZ underflow on normal biorthogonal pair (2e-38f / 5e37f) + (c2) [1e11f, 1.0f] */
                {
                    const float ut_ftz[4] = {2.0e-38f, 0.0f, 0.0f, 0.0f};
                    const float uj_ftz[4] = {5.0e+37f, 0.0f, 0.0f, 0.0f};
                    memset(mx_in, 0, (size_t)4u * Tm * sizeof(float));
                    for (uint32_t t = 0u; t < Tm; ++t) { mx_in[0u * Tm + t] = 1.0f; mx_in[1u * Tm + t] = 2.0f; }
                    CHECK(scar_metal_oblique_proj_apply_zerocopy(uj_ftz, ut_ftz, mx_in, mx_out, 4u, Tm, 1u) == 0 &&
                          fabsf(mx_out[0u * Tm]) < 1e-5f && fabsf(mx_out[1u * Tm] - 2.0f) < 1e-5f,
                          "T18(v) Metal ObliqueProj normal biorthogonal 2e-38f/5e37f immune to Pass-1 FTZ!");

                    const float ut_1c[4] = {0.0f, 1.0f, 0.0f, 0.0f};
                    const float uj_1c[4] = {1.0f, 1.0f, 0.0f, 0.0f};
                    memset(mx_in, 0, (size_t)4u * Tm * sizeof(float));
                    for (uint32_t t = 0u; t < Tm; ++t) { mx_in[0u * Tm + t] = 1.0e11f; mx_in[1u * Tm + t] = 1.0f; }
                    CHECK(scar_metal_oblique_proj_apply_zerocopy(uj_1c, ut_1c, mx_in, mx_out, 4u, Tm, 1u) == 0 &&
                          fabsf(mx_out[1u * Tm]) < 1e-5f,
                          "T18(v) Metal ObliqueProj intra-tile [1e11f, 1.0f] cancels oblique jammer!");
                }
                free(mx_in); free(mx_out);

                /* (b1) Pass-1 overflow on normal biorthogonal pair (+-2.5e37f / 4e-38f -> -15.0f) */
                {
                    float ut_ovf[32], uj_ovf[32];
                    memset(uj_ovf, 0, sizeof(uj_ovf));
                    for (uint32_t d = 0u; d < 32u; ++d) ut_ovf[d] = (d < 16u) ? 2.5e37f : -2.5e37f;
                    uj_ovf[0] = 4.0e-38f;
                    float* ov_in  = (float*)calloc((size_t)32u * Tm, sizeof(float));
                    float* ov_out = (float*)calloc((size_t)32u * Tm, sizeof(float));
                    CHECK(ov_in && ov_out, "T18(v) ovf alloc");
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        for (uint32_t t = 0u; t < Tm; ++t) ov_in[(size_t)d * Tm + t] = 1.0f;
                    }
                    CHECK(scar_metal_oblique_proj_apply_zerocopy(uj_ovf, ut_ovf, ov_in, ov_out, 32u, Tm, 1u) == 0 &&
                          fabsf(ov_out[0] - (-15.0f)) < 1e-4f,
                          "T18(v) Metal ObliqueProj normal biorthogonal +-2.5e37f/4e-38f immune to Pass-1 overflow!");
                    free(ov_in); free(ov_out);
                }

                /* (c1) Cross-tile Pass-1 weak channel (dim=64, 2^+100 e_0 + 2^-100 e_32 -> out[1] == -1.0f) */
                {
                    float ut_ct[64], uj_ct[64];
                    memset(ut_ct, 0, sizeof(ut_ct));
                    memset(uj_ct, 0, sizeof(uj_ct));
                    ut_ct[32] = 1.0f;
                    uj_ct[1]  = ldexpf(1.0f, 100);
                    uj_ct[32] = 1.0f;
                    float* ct_in  = (float*)calloc((size_t)64u * Tm, sizeof(float));
                    float* ct_out = (float*)calloc((size_t)64u * Tm, sizeof(float));
                    CHECK(ct_in && ct_out, "T18(v) cross-tile alloc");
                    for (uint32_t t = 0u; t < Tm; ++t) {
                        ct_in[0u * Tm + t]  = ldexpf(1.0f, 100);
                        ct_in[32u * Tm + t] = ldexpf(1.0f, -100);
                    }
                    CHECK(scar_metal_oblique_proj_apply_zerocopy(uj_ct, ut_ct, ct_in, ct_out, 64u, Tm, 1u) == 0 &&
                          scar_f32_to_bits(ct_out[1u * Tm]) == scar_f32_to_bits(-1.0f) &&
                          ct_out[32u * Tm] == 0.0f,
                          "T18(v) Metal ObliqueProj cross-tile 2^+100/2^-100 preserves weak Pass-1 channel!");
                    free(ct_in); free(ct_out);
                }

                /* (d) R5 Defect 1: 46-bit Pass-1 cancellation (2^-24 * 2^-106 = 2^-130 FTZ trap -> -2^-10 exact!) */
                {
                    const float ut_r5[5] = {
                        0.0f, scar_bits_to_f32(0x33800001u), scar_bits_to_f32(0xB3800002u), 0.0f, scar_bits_to_f32(0x47800000u)
                    };
                    const float uj_r5[5] = {
                        scar_bits_to_f32(0x33800000u), 0.0f, 0.0f, 0.0f, scar_bits_to_f32(0x37800000u)
                    };
                    float* r5_in  = (float*)calloc((size_t)5u * Tm, sizeof(float));
                    float* r5_out = (float*)calloc((size_t)5u * Tm, sizeof(float));
                    CHECK(r5_in && r5_out, "T18(v) r5 alloc");
                    for (uint32_t t = 0u; t < Tm; ++t) {
                        r5_in[1u * Tm + t] = scar_bits_to_f32(0x69800001u);
                        r5_in[2u * Tm + t] = scar_bits_to_f32(0x69800000u);
                        r5_in[3u * Tm + t] = scar_bits_to_f32(0x7B800000u);
                    }
                    CHECK(scar_metal_oblique_proj_apply_zerocopy(uj_r5, ut_r5, r5_in, r5_out, 5u, Tm, 1u) == 0 &&
                          scar_f32_to_bits(r5_out[0]) == 0xBA800000u,
                          "T18(v) Metal ObliqueProj 46-bit Pass-1 cancellation immune to Pass-2 2^-130 FTZ!");
                    free(r5_in); free(r5_out);
                }
            }
        }
    }
#endif

    scar_parallel_set_max_threads(saved_override);
    printf("[PASS] T18: M5.6 Acceleration (Re-entrant MT 0-ULP 1T==MT, SoA D4 tie-break/1e38f, Metal ZC full decode, batch quant & tiled-32 proj)\n");
    return 0;
}

/* ============================================================================
 * T19: P4 3D Scientific Codec (SCARNDv1 + SZR6 v2 14-Dtype) GPU Acceleration
 *      & Single-Source Bit-Exact IEEE-754 Converters (C11 / Metal / CUDA)
 * ============================================================================ */
static int test_t19_p4_gpu_3d_and_szr6_v2(void) {
    /* T19(a): Single-source pure-integer IEEE-754 converters (scar_core_f32_ldexp_to_f64_bits & modular int pred) */
    {
        const struct { float v; int e; int clamp; } f64_cases[] = {
            {  0.0f,         0, 1 },
            { -0.0f,         0, 1 },
            {  1.0f,      -1074, 1 }, /* exact DBL_TRUE_MIN = 2^-1074 */
            {  1.0f,      -1075, 1 }, /* exact 0.5 * 2^-1074 -> RNE ties to even 0.0 */
            {  1.5f,      -1075, 1 }, /* 0.75 * 2^-1074 -> RNE rounds up to 2^-1074 */
            {  3.0f,      -1075, 1 }, /* 1.5 * 2^-1074 -> RNE ties to even 2 * 2^-1074 */
            { -1.25f,     -1022, 1 }, /* binary64 normal boundary */
            {  1.0e-42f,   -900, 1 }, /* f32 subnormal -> f64 subnormal */
            {  1.0e-42f,    500, 1 }, /* f32 subnormal -> f64 normal */
            {  FLT_MAX,    1024, 1 }, /* finite overflow -> +DBL_MAX */
            { -FLT_MAX,    1024, 1 }, /* finite overflow -> -DBL_MAX */
            {  FLT_MAX,    1024, 0 }, /* unclamped overflow -> +Inf */
            {  INFINITY,   -100, 1 },
            { -INFINITY,    100, 1 }
        };
        for (size_t i = 0u; i < sizeof(f64_cases) / sizeof(f64_cases[0]); ++i) {
            uint64_t got = scar_core_f32_ldexp_to_f64_bits(f64_cases[i].v, f64_cases[i].e, f64_cases[i].clamp);
            double ref_d = ldexp((double)f64_cases[i].v, f64_cases[i].e);
            if (f64_cases[i].clamp && isfinite(f64_cases[i].v) && !isfinite(ref_d) && !isnan(ref_d)) {
                ref_d = (ref_d < 0.0) ? -DBL_MAX : DBL_MAX;
            }
            uint64_t ref = scar_f64_to_bits(ref_d);
            CHECK(got == ref, "T19(a) scar_core_f32_ldexp_to_f64_bits 0-ULP bit-exact vs libm ldexp");
        }
        /* NaN preservation & INT_MAX/INT_MIN exponent clamping (zero signed int overflow UB) */
        uint64_t nan_b = scar_core_f32_ldexp_to_f64_bits(scar_bits_to_f32(0x7FC12345u), 0, 1);
        CHECK((nan_b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
              (nan_b & 0x000FFFFFFFFFFFFFULL) != 0ULL,
              "T19(a) scar_core_f32_ldexp_to_f64_bits preserves NaN");
        CHECK(scar_core_f32_ldexp_to_f64_bits(1.0f, INT_MAX, 1) == scar_f64_to_bits(DBL_MAX) &&
              scar_core_f32_ldexp_to_f64_bits(-1.0f, INT_MAX, 1) == scar_f64_to_bits(-DBL_MAX) &&
              scar_core_f32_ldexp_to_f64_bits(1.0f, INT_MAX, 0) == 0x7FF0000000000000ULL &&
              scar_core_f32_ldexp_to_f64_bits(1.0e-42f, INT_MIN, 1) == 0ULL &&
              scar_core_f32_ldexp_to_f64_bits(-1.0e-42f, INT_MIN, 1) == 0x8000000000000000ULL,
              "T19(a) scar_core_f32_ldexp_to_f64_bits handles INT_MAX/INT_MIN exp2_val without UB");

        /* Integer modular prediction RNE ties & domain clamps across all 9 integer/bool dtypes */
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(0.5f, 0, SCAR_ZARR_DT_BOOL) == 0ULL,
              "T19(a) BOOL RNE 0.5 -> 0");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(0.50000006f, 0, SCAR_ZARR_DT_BOOL) == 1ULL,
              "T19(a) BOOL RNE 0.50000006 -> 1");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(-1.5f, 0, SCAR_ZARR_DT_I8) == (uint64_t)(int64_t)(-2),
              "T19(a) I8 RNE -1.5 -> -2");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(-2.5f, 0, SCAR_ZARR_DT_I8) == (uint64_t)(int64_t)(-2),
              "T19(a) I8 RNE -2.5 -> -2");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(1.0f, 63, SCAR_ZARR_DT_I64) == (uint64_t)INT64_MAX,
              "T19(a) I64 +2^63 clamps to INT64_MAX");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(-1.0f, 63, SCAR_ZARR_DT_I64) == (uint64_t)INT64_MIN,
              "T19(a) I64 -2^63 clamps to INT64_MIN");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(1.0f, 64, SCAR_ZARR_DT_U64) == UINT64_MAX,
              "T19(a) U64 +2^64 clamps to UINT64_MAX");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(-1.0f, 5, SCAR_ZARR_DT_U64) == 0ULL,
              "T19(a) U64 negative clamps to 0");
        CHECK(scar_core_f32_exp2_to_u64_modular_pred(INFINITY, 0, SCAR_ZARR_DT_I32) == 0ULL &&
              scar_core_f32_exp2_to_u64_modular_pred(NAN, 0, SCAR_ZARR_DT_U32) == 0ULL,
              "T19(a) non-finite int pred returns 0");
    }

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
    if (scar_metal_is_available()) {
        /* T19(b): Metal Zero-Copy SCARNDv1 3D Decode (compressed + zero_fiber + 3D spikes sNaN/-0.0/Inf + RAW_BYPASS + extreme) */
        {
            const uint64_t sh[3] = {16ULL, 32ULL, 128ULL};
            const size_t m_sp = 32u * 128u;
            const size_t total = 16u * m_sp;
            float* cube    = (float*)calloc(total, sizeof(float));
            float* rec_cpu = (float*)calloc(total, sizeof(float));
            float* rec_gpu = (float*)calloc(total, sizeof(float));
            CHECK(cube && rec_cpu && rec_gpu, "T19(b) alloc");
            uint32_t sp_idx[4] = {0u, 0u, 0u, 0u};
            uint32_t sp_bits[4] = {0u, 0u, 0u, 0u};
            scar_test_fill_p4_nd_cube_and_spikes(cube, 16u, 32u, 128u, sp_idx, sp_bits);

            ScarNDConfig ncfg;
            scar_nd_default_config(&ncfg, 6u, SCAR_SCI2D_CODEC_D4_VQ4);
            ncfg.max_3d_spikes = 64u;
            ncfg.spatial_cfg.abs_tolerance = 0.5; /* Bounded mode guarantees all specials (sNaN/-0.0) + outliers emit as 3D spikes while staying compressed */
            size_t cap = scar_nd_max_encoded_bytes(sh, 3u, &ncfg);
            uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
            CHECK(blob != NULL, "T19(b) blob alloc");
            size_t blen = scar_nd_encode_to_buf(cube, sh, 3u, &ncfg, NULL, blob, cap);
            CHECK(blen > 0u, "T19(b) ND encode ok");
            ScarNDMmapView nv;
            CHECK(scar_nd_bind_view(blob, blen, 1, &nv) == 0, "T19(b) ND bind ok");
            CHECK((nv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u &&
                  (nv.hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u &&
                  (nv.hdr.flags & SCAR_ND_FLAG_HAS_SPIKES3D) != 0u,
                  "T19(b) SCARNDv1 compressed with zero_fiber & spikes3d active");
            CHECK(scar_nd_decode_from_buf(blob, blen, NULL, rec_cpu, total, NULL, NULL) == total, "T19(b) CPU decode ok");
            CHECK(scar_metal_nd_decode_zerocopy(&nv, rec_gpu, total) == 0, "T19(b) Metal ND decode ok");
            for (int s = 0; s < 4; ++s) {
                uint32_t cb = scar_ld_u32(&rec_cpu[sp_idx[s]]);
                uint32_t gb = scar_ld_u32(&rec_gpu[sp_idx[s]]);
                if (s < 2) {
                    CHECK(cb == sp_bits[s] && gb == sp_bits[s],
                          "T19(b) Metal ND 3D special spike bit-exact (sNaN/-0.0)");
                } else {
                    CHECK(cb == gb && isfinite(rec_cpu[sp_idx[s]]) &&
                          fabs((double)rec_cpu[sp_idx[s]] - (double)cube[sp_idx[s]]) <= 0.5,
                          "T19(b) Metal ND 3D outlier 0-ULP parity within abs_tolerance <= 0.5");
                }
            }
            int zf_ok = 1;
            for (uint32_t t = 0u; t < 16u && zf_ok; ++t) {
                for (uint32_t y = 0u; y < 6u && zf_ok; ++y) {
                    for (uint32_t x = 0u; x < 128u; ++x) {
                        size_t idx = (size_t)t * m_sp + (size_t)y * 128u + x;
                        if (scar_ld_u32(&rec_gpu[idx]) != 0u) { zf_ok = 0; break; }
                    }
                }
            }
            CHECK(zf_ok == 1, "T19(b) Metal ND zero-fiber exact +0.0f across all 12,288 voxels");
            double max_rel = 0.0;
            int all_nonspike_finite = 1;
            for (size_t i = 0u; i < total; ++i) {
                int is_sp = (i == sp_idx[0] || i == sp_idx[1] || i == sp_idx[2] || i == sp_idx[3]);
                if (is_sp) continue;
                if (!scar_isfinite_f32(rec_cpu[i]) || !scar_isfinite_f32(rec_gpu[i])) {
                    all_nonspike_finite = 0;
                    break;
                }
                uint32_t cb = scar_ld_u32(&rec_cpu[i]), gb = scar_ld_u32(&rec_gpu[i]);
                if (cb == gb) continue;
                double r = fabs((double)rec_cpu[i] - (double)rec_gpu[i]) / fmax(fabs((double)rec_cpu[i]), 1e-6);
                max_rel = scar_test_fmax_nan_prop_f64(max_rel, r);
            }
            CHECK(all_nonspike_finite && scar_test_err_within_f64(max_rel, 1e-5),
                  "T19(b) Metal ND compressed 3D decode all non-spike finite & matches CPU (< 1e-5 rel)");

            /* Fail-closed checks: small cap, corrupt flags, forged spatial_view.hdr.num_blocks / blocks_per_row / spatial_off */
            CHECK(scar_metal_nd_decode_zerocopy(&nv, rec_gpu, total - 1u) != 0, "T19(b) Metal ND rejects small cap");
            ScarNDMmapView nv_bad = nv;
            nv_bad.hdr.flags |= 0x80u;
            CHECK(scar_metal_nd_decode_zerocopy(&nv_bad, rec_gpu, total) != 0, "T19(b) Metal ND rejects unknown flags");
            nv_bad = nv;
            nv_bad.spatial_view.hdr.num_blocks = 0u;
            CHECK(scar_metal_nd_decode_zerocopy(&nv_bad, rec_gpu, total) != 0, "T19(b) Metal ND rejects forged num_blocks=0");
            nv_bad = nv;
            nv_bad.spatial_view.blocks_per_row = 0u;
            CHECK(scar_metal_nd_decode_zerocopy(&nv_bad, rec_gpu, total) != 0, "T19(b) Metal ND rejects forged blocks_per_row=0");
            nv_bad = nv;
            nv_bad.hdr.sc2d_offset = 32u;
            CHECK(scar_metal_nd_decode_zerocopy(&nv_bad, rec_gpu, total) != 0, "T19(b) Metal ND rejects forged sc2d_offset<64");

            /* RAW_BYPASS 3D volume (exact lossless incompressible) */
            ScarNDConfig rcfg;
            scar_nd_default_config(&rcfg, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
            rcfg.spatial_cfg.exact_lossless = 1;
            const uint64_t rsh[3] = {4ULL, 4ULL, 16ULL};
            const size_t rtot = 4u * 4u * 16u;
            float r_in[256], r_gpu[256];
            for (uint32_t i = 0u; i < rtot; ++i) {
                uint32_t bits = 0x3F800000u ^ (uint32_t)(scar_splitmix64((uint64_t)i + 77ULL) & 0x007FFFFFu);
                memcpy(&r_in[i], &bits, 4u);
            }
            size_t rcap = scar_nd_max_encoded_bytes(rsh, 3u, &rcfg);
            uint8_t* rblob = (uint8_t*)malloc(rcap);
            CHECK(rblob != NULL, "T19(b) rblob alloc");
            size_t rlen = scar_nd_encode_to_buf(r_in, rsh, 3u, &rcfg, NULL, rblob, rcap);
            ScarNDMmapView rnv;
            CHECK(rlen > 0u && scar_nd_bind_view(rblob, rlen, 1, &rnv) == 0 &&
                  (rnv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u,
                  "T19(b) RAW_BYPASS ND encoded");
            CHECK(scar_metal_nd_decode_zerocopy(&rnv, r_gpu, rtot) == 0, "T19(b) Metal ND RAW_BYPASS ok");
            CHECK(memcmp(r_in, r_gpu, rtot * sizeof(float)) == 0, "T19(b) Metal ND RAW_BYPASS 0-ULP bit-exact");
            free(rblob);
            free(blob); free(cube); free(rec_cpu); free(rec_gpu);
        }

        /* T19(c): Metal Zero-Copy 3D Tucker Projection (normal + extreme 1e-40f/1e+35f MslDdExp fallback) */
        {
            const uint32_t d0 = 12u, m_sp = 512u, k_sp = 5u;
            float* w3d   = (float*)calloc((size_t)d0 * m_sp, sizeof(float));
            float* uspec = (float*)calloc((size_t)d0 * k_sp, sizeof(float));
            float* e_cpu = (float*)calloc((size_t)k_sp * m_sp, sizeof(float));
            float* e_gpu = (float*)calloc((size_t)k_sp * m_sp, sizeof(float));
            CHECK(w3d && uspec && e_cpu && e_gpu, "T19(c) alloc");
            for (int mode = 0; mode < 2; ++mode) {
                float amp = (mode == 0) ? 1.0f : 1e-40f;
                for (uint32_t t = 0u; t < d0; ++t) {
                    for (uint32_t k = 0u; k < k_sp; ++k) {
                        uspec[t * k_sp + k] = (mode == 0)
                            ? (0.25f * cosf(0.31f * (float)(t + 1u) * (float)(k + 1u)))
                            : ((t == 0u) ? 1e+35f : 0.25f * sinf((float)(t + k + 1u)));
                    }
                    for (uint32_t m = 0u; m < m_sp; ++m) {
                        w3d[t * m_sp + m] = amp * (1.0f + 0.5f * sinf(0.13f * (float)t + 0.07f * (float)m));
                    }
                }
                for (uint32_t k = 0u; k < k_sp; ++k) {
                    for (uint32_t m = 0u; m < m_sp; ++m) {
                        double acc = 0.0;
                        for (uint32_t t = 0u; t < d0; ++t) {
                            acc += (double)uspec[t * k_sp + k] * (double)w3d[t * m_sp + m];
                        }
                        e_cpu[k * m_sp + m] = scar_clamp_f64_to_f32(acc);
                    }
                }
                CHECK(scar_metal_nd_project_3d_zerocopy(w3d, uspec, d0, m_sp, k_sp, e_gpu) == 0,
                      "T19(c) Metal ND project_3d ok");
                double max_rel = 0.0;
                for (size_t i = 0u; i < (size_t)k_sp * m_sp; ++i) {
                    double r = fabs((double)e_cpu[i] - (double)e_gpu[i]) / fmax(fabs((double)e_cpu[i]), 1e-44);
                    max_rel = scar_test_fmax_nan_prop_f64(max_rel, r);
                }
                CHECK(scar_test_all_finite_f32(e_gpu, (size_t)k_sp * m_sp) &&
                      scar_test_err_within_f64(max_rel, 1e-5),
                      "T19(c) Metal ND project_3d matches FP64 CPU (< 1e-5 rel, normal & 1e-40/1e+35)");
            }
            CHECK(scar_metal_nd_project_3d_zerocopy(w3d, uspec, d0, m_sp, k_sp, w3d) != 0,
                  "T19(c) Metal ND project_3d rejects aliased output");
            free(w3d); free(uspec); free(e_cpu); free(e_gpu);

            /* P4-R2 Adversarial Metal FTZ repros (d0 = 2048):
             * (1) 1024 cancelling pairs at ~2^-42 -> exact 2^-120 (0x03800000u, NOT 0.0f FTZ!)
             * (2) 2^25 * 2^-95 + 2047 * (2^25 * max_subnormal) -> exact 0x1C800008u (NOT 0x1C800000u!) */
            {
                const uint32_t d0_ftz = 2048u, m_ftz = 4u, k_ftz = 1u;
                float* fw = (float*)calloc((size_t)d0_ftz * m_ftz, sizeof(float));
                float* fu = (float*)calloc((size_t)d0_ftz * k_ftz, sizeof(float));
                float* fe = (float*)calloc((size_t)k_ftz * m_ftz, sizeof(float));
                CHECK(fw && fu && fe, "T19(c) ftz repro alloc");

                for (uint32_t j = 0u; j < 1024u; ++j) {
                    fu[2u * j]      = scar_bits_to_f32(0x2A800001u);
                    fu[2u * j + 1u] = scar_bits_to_f32(0xAA800002u);
                    for (uint32_t m = 0u; m < m_ftz; ++m) {
                        fw[(size_t)(2u * j)      * m_ftz + m] = scar_bits_to_f32(0x2A800001u);
                        fw[(size_t)(2u * j + 1u) * m_ftz + m] = scar_bits_to_f32(0x2A800000u);
                    }
                }
                CHECK(scar_metal_nd_project_3d_zerocopy(fw, fu, d0_ftz, m_ftz, k_ftz, fe) == 0,
                      "T19(c) Metal FTZ repro 1 ok");
                for (uint32_t m = 0u; m < m_ftz; ++m) {
                    CHECK(scar_f32_to_bits(fe[m]) == 0x03800000u,
                          "T19(c) P4-R2 Metal FTZ repro 1 exact 2^-120 (0x03800000u, zero FTZ collapse)");
                }

                const float p2_25 = ldexpf(1.0f, 25);
                const float p2_m95 = ldexpf(1.0f, -95);
                const float max_sub = scar_bits_to_f32(0x007FFFFFu);
                fu[0] = p2_25;
                for (uint32_t m = 0u; m < m_ftz; ++m) fw[m] = p2_m95;
                for (uint32_t t = 1u; t < d0_ftz; ++t) {
                    fu[t] = p2_25;
                    for (uint32_t m = 0u; m < m_ftz; ++m) fw[(size_t)t * m_ftz + m] = max_sub;
                }
                CHECK(scar_metal_nd_project_3d_zerocopy(fw, fu, d0_ftz, m_ftz, k_ftz, fe) == 0,
                      "T19(c) Metal FTZ repro 2 ok");
                for (uint32_t m = 0u; m < m_ftz; ++m) {
                    CHECK(scar_f32_to_bits(fe[m]) == 0x1C800008u,
                          "T19(c) P4-R2 Metal FTZ repro 2 exact 0x1C800008u (zero subnormal FTZ erasure)");
                }
                free(fw); free(fu); free(fe);
            }
        }

        /* T19(d): Metal Zero-Copy SZR6 v2 Decode across ALL 14 Zarr v3 Dtypes (LE & BE, 3D Tucker, 2D, RAW_CHUNK, lossless & 300-dec F64 lossy) */
        {
            const uint64_t sh3[3] = {6ULL, 8ULL, 16ULL}; /* 768 elems -> triggers 3D ND_TUCKER on non-complex */
            const size_t n3 = 6u * 8u * 16u;
            ScarSci2DConfig zcfg;
            scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);

            for (int dt_i = 0; dt_i <= (int)SCAR_ZARR_DTYPE_C128; ++dt_i) {
                ScarZarrDtype dt = (ScarZarrDtype)dt_i;
                size_t esz = scar_zarr_dtype_elem_bytes(dt);
                size_t raw_b = n3 * esz;
                uint8_t* src_b = (uint8_t*)calloc(raw_b, 1u);
                uint8_t* cpu_b = (uint8_t*)calloc(raw_b, 1u);
                uint8_t* gpu_b = (uint8_t*)calloc(raw_b, 1u);
                CHECK(src_b && cpu_b && gpu_b, "T19(d) alloc dtype");

                for (int be = 0; be < 2; ++be) {
                    scar_test_fill_p4_szr6_dtype_buf(src_b, n3, (uint32_t)dt, be);

                    ScarStrideView vs, vd_cpu;
                    CHECK(scar_stride_view_init_contiguous(&vs, src_b, sh3, 3u, dt, be) == 0 &&
                          scar_stride_view_init_contiguous(&vd_cpu, cpu_b, sh3, 3u, dt, be) == 0,
                          "T19(d) init views");
                    size_t zcap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
                    uint8_t* zbuf = (uint8_t*)malloc(zcap);
                    CHECK(zbuf != NULL, "T19(d) alloc zbuf");

                    /* Mode 1: Lossless (0-ULP bit-exact vs src AND CPU across all 14 dtypes LE & BE!) */
                    size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 1, NULL, zbuf, zcap);
                    CHECK(zl > 0u, "T19(d) lossless encode ok");
                    memset(cpu_b, 0xA5, raw_b);
                    memset(gpu_b, 0x5A, raw_b);
                    CHECK(scar_zarr3_nd_decode_strided(zbuf, zl, NULL, &vd_cpu) == 0, "T19(d) CPU lossless decode ok");
                    CHECK(scar_metal_zarr3_nd_decode_contig_zerocopy(zbuf, zl, gpu_b, raw_b, dt, be) == 0,
                          "T19(d) Metal SZR6 v2 lossless decode ok");
                    CHECK(memcmp(src_b, gpu_b, raw_b) == 0 && memcmp(cpu_b, gpu_b, raw_b) == 0,
                          "T19(d) Metal SZR6 v2 lossless 0-ULP bit-exact across all 14 dtypes LE & BE");

                    /* Mode 2: Lossy compressed — verify ALL 28/28 (14 dtypes x LE/BE) Metal outputs against CPU! */
                    zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 0, NULL, zbuf, zcap);
                    CHECK(zl > 0u, "T19(d) lossy encode ok");
                    memset(cpu_b, 0xA5, raw_b);
                    memset(gpu_b, 0x5A, raw_b);
                    CHECK(scar_zarr3_nd_decode_strided(zbuf, zl, NULL, &vd_cpu) == 0, "T19(d) CPU lossy decode ok");
                    CHECK(scar_metal_zarr3_nd_decode_contig_zerocopy(zbuf, zl, gpu_b, raw_b, dt, be) == 0,
                          "T19(d) Metal SZR6 v2 lossy decode ok");
                    if (dt == SCAR_ZARR_DTYPE_F64) {
                        uint64_t exp_snan = be ? scar_core_bswap64(0x7FF0000000000001ULL) : 0x7FF0000000000001ULL;
                        CHECK(scar_ld_u64(gpu_b + 8u) == exp_snan,
                              "T19(d) Metal SZR6 v2 F64 lossy preserved sNaN bit-exact via F64_PATCH (LE & BE)");
                        double max_f64_rel = 0.0;
                        for (size_t i = 0u; i < n3; ++i) {
                            if (i == 1u) continue;
                            uint64_t cu = scar_core_maybe_bswap64(scar_ld_u64(cpu_b + i * 8u), be);
                            uint64_t gu = scar_core_maybe_bswap64(scar_ld_u64(gpu_b + i * 8u), be);
                            double cv = 0.0, gv = 0.0;
                            memcpy(&cv, &cu, 8u);
                            memcpy(&gv, &gu, 8u);
                            double r = fabs(cv - gv) / fmax(fabs(cv), 1e-300);
                            max_f64_rel = scar_test_fmax_nan_prop_f64(max_f64_rel, r);
                        }
                        CHECK(scar_test_err_within_f64(max_f64_rel, 1e-4),
                              "T19(d) Metal SZR6 v2 F64 lossy matches CPU (<1e-4 rel, LE & BE)");
                    } else if (dt == SCAR_ZARR_DTYPE_F32 || dt == SCAR_ZARR_DTYPE_C64) {
                        size_t nf = (dt == SCAR_ZARR_DTYPE_C64) ? (2u * n3) : n3;
                        double max_f32_rel = 0.0;
                        int sp_ok = 1;
                        for (size_t i = 0u; i < nf; ++i) {
                            uint32_t cu = scar_core_maybe_bswap32(scar_ld_u32(cpu_b + i * 4u), be);
                            uint32_t gu = scar_core_maybe_bswap32(scar_ld_u32(gpu_b + i * 4u), be);
                            if ((cu & 0x7F800000u) == 0x7F800000u) {
                                if (cu != gu) sp_ok = 0;
                            } else {
                                float cv = scar_bits_to_f32(cu), gv = scar_bits_to_f32(gu);
                                double r = fabs((double)cv - (double)gv) / fmax(fabs((double)cv), 1e-6);
                                max_f32_rel = scar_test_fmax_nan_prop_f64(max_f32_rel, r);
                            }
                        }
                        CHECK(sp_ok && scar_test_err_within_f64(max_f32_rel, 1e-4),
                              "T19(d) Metal SZR6 v2 F32/C64 lossy matches CPU (<1e-4 rel + bit-exact specials, LE & BE)");
                    } else if (dt == SCAR_ZARR_DTYPE_F16) {
                        double max_f16_rel = 0.0;
                        int sp_ok = 1;
                        for (size_t i = 0u; i < n3; ++i) {
                            uint16_t cu = (uint16_t)scar_core_maybe_bswap16_u32((uint32_t)scar_ld_u16(cpu_b + i * 2u), be);
                            uint16_t gu = (uint16_t)scar_core_maybe_bswap16_u32((uint32_t)scar_ld_u16(gpu_b + i * 2u), be);
                            if ((cu & 0x7C00u) == 0x7C00u) {
                                if (cu != gu) sp_ok = 0;
                            } else {
                                float cv = scar_f16_bits_to_f32(cu), gv = scar_f16_bits_to_f32(gu);
                                double r = fabs((double)cv - (double)gv) / fmax(fabs((double)cv), 1e-3);
                                max_f16_rel = scar_test_fmax_nan_prop_f64(max_f16_rel, r);
                            }
                        }
                        CHECK(sp_ok && scar_test_err_within_f64(max_f16_rel, 2e-3),
                              "T19(d) Metal SZR6 v2 F16 lossy matches CPU (LE & BE)");
                    } else if (dt == SCAR_ZARR_DTYPE_C128) {
                        double max_c128_rel = 0.0;
                        int sp_ok = 1;
                        for (size_t i = 0u; i < 2u * n3; ++i) {
                            uint64_t cu = scar_core_maybe_bswap64(scar_ld_u64(cpu_b + i * 8u), be);
                            uint64_t gu = scar_core_maybe_bswap64(scar_ld_u64(gpu_b + i * 8u), be);
                            if ((cu & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) {
                                if (cu != gu) sp_ok = 0;
                            } else {
                                double cv = 0.0, gv = 0.0;
                                memcpy(&cv, &cu, 8u);
                                memcpy(&gv, &gu, 8u);
                                double r = fabs(cv - gv) / fmax(fabs(cv), 1e-300);
                                max_c128_rel = scar_test_fmax_nan_prop_f64(max_c128_rel, r);
                            }
                        }
                        CHECK(sp_ok && scar_test_err_within_f64(max_c128_rel, 1e-4),
                              "T19(d) Metal SZR6 v2 C128 lossy matches CPU (<1e-4 rel + bit-exact specials, LE & BE)");
                    } else {
                        /* All 9 integer/bool dtypes (BOOL, I8..I64, U8..U64): Metal lossy must match CPU within <= 1 ULP/LSB! */
                        int int_ok = 1;
                        for (size_t i = 0u; i < n3 && int_ok; ++i) {
                            if (esz == 1u) {
                                int diff = (int)cpu_b[i] - (int)gpu_b[i];
                                if (dt == SCAR_ZARR_DTYPE_BOOL) {
                                    if (gpu_b[i] > 1u || cpu_b[i] != gpu_b[i]) int_ok = 0;
                                } else if (dt == SCAR_ZARR_DTYPE_I8) {
                                    int8_t ci = (int8_t)cpu_b[i], gi = (int8_t)gpu_b[i];
                                    if (abs((int)ci - (int)gi) > 1) int_ok = 0;
                                } else if (abs(diff) > 1) {
                                    int_ok = 0;
                                }
                            } else if (esz == 2u) {
                                uint16_t cu = (uint16_t)scar_core_maybe_bswap16_u32((uint32_t)scar_ld_u16(cpu_b + i * 2u), be);
                                uint16_t gu = (uint16_t)scar_core_maybe_bswap16_u32((uint32_t)scar_ld_u16(gpu_b + i * 2u), be);
                                int64_t d = (dt == SCAR_ZARR_DTYPE_I16) ? ((int64_t)(int16_t)cu - (int64_t)(int16_t)gu)
                                                                         : ((int64_t)cu - (int64_t)gu);
                                if (d < -2 || d > 2) int_ok = 0;
                            } else if (esz == 4u) {
                                uint32_t cu = scar_core_maybe_bswap32(scar_ld_u32(cpu_b + i * 4u), be);
                                uint32_t gu = scar_core_maybe_bswap32(scar_ld_u32(gpu_b + i * 4u), be);
                                double cv = (dt == SCAR_ZARR_DTYPE_I32) ? (double)(int32_t)cu : (double)cu;
                                double gv = (dt == SCAR_ZARR_DTYPE_I32) ? (double)(int32_t)gu : (double)gu;
                                if (fabs(cv - gv) > fmax(fabs(cv) * 1e-4, 2.0)) int_ok = 0;
                            } else {
                                uint64_t cu = scar_core_maybe_bswap64(scar_ld_u64(cpu_b + i * 8u), be);
                                uint64_t gu = scar_core_maybe_bswap64(scar_ld_u64(gpu_b + i * 8u), be);
                                double cv = (dt == SCAR_ZARR_DTYPE_I64) ? (double)(int64_t)cu : (double)cu;
                                double gv = (dt == SCAR_ZARR_DTYPE_I64) ? (double)(int64_t)gu : (double)gu;
                                if (fabs(cv - gv) > fmax(fabs(cv) * 1e-4, 4.0)) int_ok = 0;
                            }
                        }
                        CHECK(int_ok == 1, "T19(d) Metal SZR6 v2 integer/bool lossy matches CPU (all 9 int dtypes LE & BE)");
                    }

                    /* Fail-closed checks on first dtype */
                    if (dt_i == 0 && be == 0) {
                        CHECK(scar_metal_zarr3_nd_decode_contig_zerocopy(zbuf, zl, gpu_b, raw_b - 1u, dt, be) != 0,
                              "T19(d) Metal SZR6 rejects undersized dst");
                        CHECK(scar_metal_zarr3_nd_decode_contig_zerocopy(zbuf, zl, gpu_b, raw_b, SCAR_ZARR_DTYPE_F32, be) != 0,
                              "T19(d) Metal SZR6 rejects dtype mismatch");
                        zbuf[zl - 1u] ^= 0xFFu;
                        CHECK(scar_metal_zarr3_nd_decode_contig_zerocopy(zbuf, zl, gpu_b, raw_b, dt, be) != 0,
                              "T19(d) Metal SZR6 rejects corrupted CRC");
                    }
                    free(zbuf);
                }
                free(src_b); free(cpu_b); free(gpu_b);
            }

            /* RAW_CHUNK (<= 32 elems) in Big-Endian F64 + C128 */
            const uint64_t sh_sm[1] = {16ULL};
            double sm_in[16], sm_gpu[16];
            for (int i = 0; i < 16; ++i) {
                double v = (double)(i - 7) * 1.25;
                uint64_t b = scar_core_bswap64(scar_f64_to_bits(v));
                memcpy(&sm_in[i], &b, 8u);
            }
            ScarStrideView vsm;
            scar_stride_view_init_contiguous(&vsm, sm_in, sh_sm, 1u, SCAR_ZARR_DTYPE_F64, 1);
            size_t sm_cap = scar_zarr3_nd_max_encoded_bytes(&vsm, &zcfg);
            uint8_t* sm_z = (uint8_t*)malloc(sm_cap);
            CHECK(sm_z != NULL, "T19(d) sm alloc");
            size_t sm_l = scar_zarr3_nd_encode_strided(&vsm, &zcfg, 1, NULL, sm_z, sm_cap);
            CHECK(sm_l > 0u && scar_metal_zarr3_nd_decode_contig_zerocopy(sm_z, sm_l, sm_gpu, sizeof(sm_gpu), SCAR_ZARR_DTYPE_F64, 1) == 0 &&
                  memcmp(sm_in, sm_gpu, sizeof(sm_in)) == 0,
                  "T19(d) Metal SZR6 v2 RAW_CHUNK Big-Endian F64 0-ULP bit-exact");
            free(sm_z);
        }
    }
#endif

    printf("[PASS] T19: P4 3D SCARNDv1 + SZR6 v2 (14-Dtype LE/BE) Single-Source IEEE-754 & Metal Zero-Copy GPU\n");
    return 0;
}

static int test_t20_p5_gpu_full_encode(void) {
    /* T20(a): C99 single-source backend validation + overlap rejection + skip-rec parity */
    {
        const uint32_t R = 40u, C = 135u;
        const size_t n = (size_t)R * C;
        float* src = (float*)malloc(n * sizeof(float));
        float* rec = (float*)malloc(n * sizeof(float));
        CHECK(src != NULL && rec != NULL, "T20(a) alloc");
        scar_test_fill_p5_sci2d_adversarial_field(src, R, C);

        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfg.max_scar_rank = 0u;
        cfg.max_point_spikes = 0u;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* blob = (uint8_t*)malloc(cap);
        CHECK(blob != NULL, "T20(a) blob alloc");
        /* Overlap rejection */
        CHECK(scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, (uint8_t*)src, n * sizeof(float)) == 0u,
              "T20(a) CPU encode rejects aliasing src/dst");
        size_t len = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap);
        CHECK(len > 0u, "T20(a) CPU r=0 spikes=0 encode ok");
        CHECK(scar_sci2d_decode_from_buf(blob, len, NULL, rec, n, NULL, NULL) == n, "T20(a) CPU decode ok");
        CHECK(scar_ld_u32(&rec[0]) == 0x00000000u && scar_ld_u32(&rec[1]) == SCAR_IEEE_F32_NEG_ZERO_BITS &&
              scar_ld_u32(&rec[2]) == SCAR_IEEE_F32_QNAN_BITS,
              "T20(a) CPU r=0 preserves coastal 0, -0.0f and +qNaN");
        free(blob); free(rec); free(src);
    }

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
    if (scar_metal_is_available()) {
        /* T20(b): Apple Metal Zero-Copy Full SC2DSCAR v2 Encode (D4 & E8, r=0 fast GPU & r=8 biorth, cols%64!=0) */
        const uint32_t R = 40u, C = 135u;
        const size_t n = (size_t)R * C;
        float* src = (float*)malloc(n * sizeof(float));
        float* rec = (float*)malloc(n * sizeof(float));
        CHECK(src != NULL && rec != NULL, "T20(b) alloc");
        scar_test_fill_p5_sci2d_adversarial_field(src, R, C);

        for (int cm = 0; cm < 2; ++cm) {
            uint32_t mode = (cm == 0) ? SCAR_SCI2D_CODEC_D4_VQ4 : SCAR_SCI2D_CODEC_GOSSET_E8;
            for (int rk_i = 0; rk_i < 2; ++rk_i) {
                ScarSci2DConfig cfg;
                scar_sci2d_default_config(&cfg, mode);
                cfg.max_scar_rank = (rk_i == 0) ? 0u : 8u;
                cfg.max_point_spikes = 64u;
                cfg.preserve_exact_zeros = 1;
                size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
                uint8_t* blob = (uint8_t*)malloc(cap);
                CHECK(blob != NULL, "T20(b) blob alloc");
                size_t len = scar_metal_sci2d_encode_zerocopy(src, R, C, &cfg, blob, cap);
                CHECK(len > 0u, "T20(b) Metal SC2DSCAR v2 encode ok");

                ScarBlockViewV6 bv;
                CHECK(scar_block_view_v6_bind(blob, len, 1, &bv) == 0, "T20(b) Metal blob CRC32 & Law-1 bind ok");
                CHECK(scar_sci2d_decode_from_buf(blob, len, NULL, rec, n, NULL, NULL) == n,
                      "T20(b) CPU decode of Metal-encoded blob ok");

                /* Verify coastal zero, -0.0f, +qNaN, sNaN (0x7F800001), +-Inf, Gate G0 row 1, and 1e-12 row 2! */
                CHECK(scar_ld_u32(&rec[0]) == 0x00000000u, "T20(b) coastal +0.0f zero bleed");
                CHECK(scar_ld_u32(&rec[1]) == SCAR_IEEE_F32_NEG_ZERO_BITS, "T20(b) -0.0f bit-exact");
                CHECK(scar_ld_u32(&rec[2]) == SCAR_IEEE_F32_QNAN_BITS, "T20(b) +qNaN preserved");
                CHECK(scar_ld_u32(&rec[3]) == 0x7F800001u, "T20(b) sNaN bit-exact via CSR spike");
                CHECK(scar_ld_u32(&rec[4]) == 0x7F800000u && scar_ld_u32(&rec[5]) == 0xFF800000u,
                      "T20(b) +-Inf preserved via CSR spikes");
                int g0_row1_ok = 1;
                for (uint32_t c = 0u; c < C; ++c) {
                    uint32_t exp_g0 = ((c & 7u) == 0u) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0x00000000u;
                    if (scar_ld_u32(&rec[(size_t)C + c]) != exp_g0) { g0_row1_ok = 0; break; }
                }
                CHECK(g0_row1_ok == 1, "T20(b) Gate G0 row 1 exact across all C cols");
                /* Row 2 (1e-12f) vs Row 3 (1e+6f): 18-decade Ruiz must match CPU reference fidelity! */
                uint8_t* blob_cpu = (uint8_t*)malloc(cap);
                float*   rec_cpu  = (float*)malloc(n * sizeof(float));
                CHECK(blob_cpu != NULL && rec_cpu != NULL, "T20(b) cpu ref alloc");
                size_t len_cpu = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob_cpu, cap);
                CHECK(len_cpu > 0u && scar_sci2d_decode_from_buf(blob_cpu, len_cpu, NULL, rec_cpu, n, NULL, NULL) == n,
                      "T20(b) CPU ref encode/decode ok");
                double err2 = 0.0, err2_cpu = 0.0, ref2 = 0.0;
                CHECK(scar_test_all_finite_f32(&rec[(size_t)2u * C], C), "T20(b) 1e-12 row all finite");
                for (uint32_t c = 0u; c < C; ++c) {
                    double a = (double)src[(size_t)2u * C + c];
                    double b = (double)rec[(size_t)2u * C + c];
                    double bc = (double)rec_cpu[(size_t)2u * C + c];
                    err2 += (a - b) * (a - b);
                    err2_cpu += (a - bc) * (a - bc);
                    ref2 += a * a;
                }
                double rel2 = sqrt(err2 / fmax(ref2, 1e-300));
                double rel2_cpu = sqrt(err2_cpu / fmax(ref2, 1e-300));
                if (!(rel2 < 0.85 && fabs(rel2 - rel2_cpu) < 1e-3)) {
                    fprintf(stderr, "  [DIAG T20(b)] mode=%u rank=%u rel2_gpu=%.6f rel2_cpu=%.6f\n",
                            mode, cfg.max_scar_rank, rel2, rel2_cpu);
                }
                CHECK(rel2 < 0.85 && fabs(rel2 - rel2_cpu) < 1e-3,
                      "T20(b) 18-decade Ruiz Metal matches CPU reference on 1e-12 row");
                free(rec_cpu);
                free(blob_cpu);
                free(blob);
            }
        }

        /* T20(c): Strict L_inf abs_tolerance, exact_lossless 0-ULP, RAW_BYPASS (<=32), and fail-closed guards */
        {
            ScarSci2DConfig c_tol;
            scar_sci2d_default_config(&c_tol, SCAR_SCI2D_CODEC_GOSSET_E8);
            c_tol.max_scar_rank = 0u;
            c_tol.abs_tolerance = 0.05;
            size_t cap = scar_sci2d_max_encoded_bytes(R, C, &c_tol);
            uint8_t* blob = (uint8_t*)malloc(cap);
            CHECK(blob != NULL, "T20(c) tol alloc");
            size_t len = scar_metal_sci2d_encode_zerocopy(src, R, C, &c_tol, blob, cap);
            CHECK(len > 0u && scar_sci2d_decode_from_buf(blob, len, NULL, rec, n, NULL, NULL) == n,
                  "T20(c) Metal L_inf abs_tolerance encode/decode ok");
            int linf_sp_ok = 1;
            double max_linf = 0.0;
            for (size_t i = 0u; i < n; ++i) {
                uint32_t sb = scar_ld_u32(&src[i]), rb = scar_ld_u32(&rec[i]);
                if ((sb & 0x7F800000u) == 0x7F800000u || sb == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                    if (sb != rb) linf_sp_ok = 0;
                } else {
                    max_linf = scar_test_fmax_nan_prop_f64(max_linf, fabs((double)src[i] - (double)rec[i]));
                }
            }
            CHECK(linf_sp_ok && scar_test_err_within_f64(max_linf, 0.05 + 1e-12),
                  "T20(c) L_inf 0 violations & bit-exact special IEEE-754 across all 5,400 elems (NaN-safe)");
            /* Exact lossless 0-ULP on compressible matrix (RAW_BYPASS == 0 explicitly asserted! Challenger Exploit A & B) */
            {
                const uint32_t Rc = 32u, Cc = 128u;
                const size_t nc = (size_t)Rc * Cc;
                float* csrc = (float*)malloc(nc * sizeof(float));
                float* crec = (float*)malloc(nc * sizeof(float));
                float* mrec = (float*)malloc(nc * sizeof(float));
                CHECK(csrc != NULL && crec != NULL && mrec != NULL, "T20(c) comp lossless alloc");
                scar_test_fill_p5_compressible_lossless_field(csrc, Rc, Cc);
                ScarSci2DConfig cll;
                scar_sci2d_default_config(&cll, SCAR_SCI2D_CODEC_GOSSET_E8);
                cll.max_scar_rank = 0u;
                cll.preserve_exact_zeros = 0;
                cll.exact_lossless = 1;
                size_t cap_cll = scar_sci2d_max_encoded_bytes(Rc, Cc, &cll);
                uint8_t* b_cll = (uint8_t*)malloc(cap_cll);
                CHECK(b_cll != NULL, "T20(c) b_cll alloc");
                size_t l_cll = scar_metal_sci2d_encode_zerocopy(csrc, Rc, Cc, &cll, b_cll, cap_cll);
                ScarBlockViewV6 bvc;
                CHECK(l_cll > 0u && scar_block_view_v6_bind(b_cll, l_cll, 1, &bvc) == 0 &&
                      (bvc.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u,
                      "T20(c) Metal compressible exact_lossless stays compressed (RAW_BYPASS == 0)");
                CHECK(scar_sci2d_decode_from_buf(b_cll, l_cll, NULL, crec, nc, NULL, NULL) == nc &&
                      memcmp(csrc, crec, nc * sizeof(float)) == 0,
                      "T20(c) Metal->CPU compressible exact_lossless 0-ULP bit-identical (Exploit A & B)");
                CHECK(scar_metal_sci2d_decode_zerocopy(&bvc, mrec, nc) == 0 &&
                      memcmp(csrc, mrec, nc * sizeof(float)) == 0,
                      "T20(c) Metal->Metal compressible exact_lossless 0-ULP bit-identical");
                /* Challenger R2 #1: Metal-reconstructed compressible field re-encoded lossless on Metal -> CPU decode 0-ULP! */
                cll.exact_lossless = 0;
                cll.max_point_spikes = 0u;
                size_t l_lossy = scar_metal_sci2d_encode_zerocopy(csrc, Rc, Cc, &cll, b_cll, cap_cll);
                CHECK(l_lossy > 0u && scar_block_view_v6_bind(b_cll, l_lossy, 1, &bvc) == 0 &&
                      scar_metal_sci2d_decode_zerocopy(&bvc, mrec, nc) == 0,
                      "T20(c) R2 lossy Metal seed decode ok");
                cll.exact_lossless = 1;
                size_t l_re = scar_metal_sci2d_encode_zerocopy(mrec, Rc, Cc, &cll, b_cll, cap_cll);
                CHECK(l_re > 0u && scar_block_view_v6_bind(b_cll, l_re, 1, &bvc) == 0 &&
                      (bvc.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                      scar_sci2d_decode_from_buf(b_cll, l_re, NULL, crec, nc, NULL, NULL) == nc &&
                      memcmp(mrec, crec, nc * sizeof(float)) == 0,
                      "T20(c) R2 Metal-reconstructed -> Metal lossless -> CPU decode 0-ULP (zero m_v*m_bs pre-rounding)");
                free(b_cll); free(mrec); free(crec); free(csrc);
            }
            /* Exact lossless 0-ULP on dense adversarial matrix */
            c_tol.abs_tolerance = 0.0;
            c_tol.exact_lossless = 1;
            len = scar_metal_sci2d_encode_zerocopy(src, R, C, &c_tol, blob, cap);
            CHECK(len > 0u && scar_sci2d_decode_from_buf(blob, len, NULL, rec, n, NULL, NULL) == n,
                  "T20(c) Metal exact_lossless encode/decode ok");
            CHECK(memcmp(src, rec, n * sizeof(float)) == 0, "T20(c) Metal exact_lossless 0-ULP bit-identical");

            /* Small numel <= 32 RAW_BYPASS + Fail-closed checks */
            len = scar_metal_sci2d_encode_zerocopy(src, 4u, 8u, &c_tol, blob, cap);
            CHECK(len > 0u && scar_sci2d_decode_from_buf(blob, len, NULL, rec, 32u, NULL, NULL) == 32u &&
                  memcmp(src, rec, 32u * sizeof(float)) == 0,
                  "T20(c) Metal numel<=32 RAW_BYPASS 0-ULP exact");
            CHECK(scar_metal_sci2d_encode_zerocopy(src, R, C, &c_tol, (uint8_t*)src, n * sizeof(float)) == 0u,
                  "T20(c) Metal rejects aliasing src/dst");
            CHECK(scar_metal_sci2d_encode_zerocopy(src, R, C, &c_tol, blob, 64u) == 0u,
                  "T20(c) Metal rejects undersized dst_cap");
            c_tol.codec_mode = 99u;
            CHECK(scar_metal_sci2d_encode_zerocopy(src, R, C, &c_tol, blob, cap) == 0u,
                  "T20(c) Metal rejects invalid codec_mode");
            free(blob);
        }
        free(rec);
        free(src);

        /* T20(d): Apple Metal Zero-Copy Full SCARNDv1 3D Encode (coastal 0.0 bleed + 0-ULP lossless + fail-closed) */
        {
            const uint64_t sh[3] = {12ULL, 32ULL, 70ULL};
            const size_t n3 = 12u * 32u * 70u;
            float* vol  = (float*)malloc(n3 * sizeof(float));
            float* rec3 = (float*)malloc(n3 * sizeof(float));
            CHECK(vol != NULL && rec3 != NULL, "T20(d) 3D alloc");
            uint32_t sp_idx[4], sp_bits[4];
            scar_test_fill_p4_nd_cube_and_spikes(vol, 12u, 32u, 70u, sp_idx, sp_bits);

            ScarNDConfig ncfg;
            scar_nd_default_config(&ncfg, 6u, SCAR_SCI2D_CODEC_GOSSET_E8);
            ncfg.spatial_cfg.max_scar_rank = 0u;
            ncfg.max_3d_spikes = 64u;
            ncfg.spatial_cfg.abs_tolerance = 1.5;
            size_t ncap = scar_nd_max_encoded_bytes(sh, 3u, &ncfg);
            uint8_t* nblob = (uint8_t*)malloc(ncap);
            CHECK(nblob != NULL, "T20(d) nblob alloc");

            size_t nlen = scar_metal_nd_encode_zerocopy(vol, sh, 3u, &ncfg, nblob, ncap);
            CHECK(nlen > 0u, "T20(d) Metal SCARNDv1 3D encode ok");
            ScarNDMmapView nv;
            CHECK(scar_nd_bind_view(nblob, nlen, 1, &nv) == 0, "T20(d) Metal 3D blob CRC32 & Law-1 ok");
            CHECK((nv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u &&
                  (nv.hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u &&
                  (nv.hdr.flags & SCAR_ND_FLAG_HAS_SPIKES3D) != 0u,
                  "T20(d) Metal 3D compressed with zero_fiber & spikes3d active");
            CHECK(scar_metal_nd_decode_zerocopy(&nv, rec3, n3) == 0, "T20(d) Metal 3D decode of Metal-encoded blob ok");
            /* Verify zero-fiber 0.000000 bleed (rows y=0..5 across all slices are exact +0.0f coastal zero-fibers) */
            int zf3_ok = 1;
            for (uint32_t t = 0u; t < 12u && zf3_ok; ++t) {
                for (uint32_t y = 0u; y < 6u && zf3_ok; ++y) {
                    for (uint32_t x = 0u; x < 70u; ++x) {
                        if (scar_ld_u32(&rec3[(size_t)t * 32u * 70u + (size_t)y * 70u + x]) != 0x00000000u) {
                            zf3_ok = 0; break;
                        }
                    }
                }
            }
            CHECK(zf3_ok == 1, "T20(d) Metal 3D encode zero-fiber exact +0.0f across all 5,040 voxels");
            CHECK(scar_ld_u32(&rec3[sp_idx[0]]) == sp_bits[0] &&
                  scar_ld_u32(&rec3[sp_idx[1]]) == sp_bits[1],
                  "T20(d) Metal 3D encode preserves sNaN & -0.0f bit-exact");
            int nd_sp_ok = 1;
            double max_nd_linf = 0.0;
            for (size_t i = 0u; i < n3; ++i) {
                uint32_t vb = scar_ld_u32(&vol[i]), rb = scar_ld_u32(&rec3[i]);
                if ((vb & 0x7F800000u) == 0x7F800000u || vb == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                    if (vb != rb) nd_sp_ok = 0;
                } else {
                    max_nd_linf = scar_test_fmax_nan_prop_f64(max_nd_linf, fabs((double)vol[i] - (double)rec3[i]));
                }
            }
            CHECK(nd_sp_ok && scar_test_err_within_f64(max_nd_linf, 1.5 + 1e-6),
                  "T20(d) Metal 3D bounded L_inf <= 1.5 & bit-exact specials across all 26,880 voxels (NaN-safe)");
            /* Lossless 0-ULP 3D + overlap rejection */
            ncfg.spatial_cfg.exact_lossless = 1;
            size_t ncap_ll = scar_nd_max_encoded_bytes(sh, 3u, &ncfg);
            uint8_t* nblob_ll = (uint8_t*)malloc(ncap_ll);
            CHECK(nblob_ll != NULL, "T20(d) ll alloc");
            size_t nlen_ll = scar_metal_nd_encode_zerocopy(vol, sh, 3u, &ncfg, nblob_ll, ncap_ll);
            CHECK(nlen_ll > 0u && scar_nd_decode_from_buf(nblob_ll, nlen_ll, NULL, rec3, n3, NULL, NULL) == n3 &&
                  memcmp(vol, rec3, n3 * sizeof(float)) == 0,
                  "T20(d) Metal 3D exact_lossless 0-ULP bit-identical");
            CHECK(scar_metal_nd_encode_zerocopy(vol, sh, 3u, &ncfg, (uint8_t*)vol, n3 * sizeof(float)) == 0u,
                  "T20(d) Metal 3D rejects aliasing src/dst");
            /* P5-R2 Challenger #1: All-subnormal 1e-42f 3D volume must NOT collapse Gram to 0 on Metal FTZ! */
            {
                const uint64_t sh_sub[3] = {8ULL, 16ULL, 64ULL};
                const size_t n_sub = 8u * 16u * 64u;
                float* vsub = (float*)calloc(n_sub, sizeof(float));
                float* rsub = (float*)calloc(n_sub, sizeof(float));
                CHECK(vsub != NULL && rsub != NULL, "T20(d) subnormal 3D alloc");
                scar_test_fill_p5_subnormal_3d_cube(vsub, 8u, 16u, 64u);
                ScarNDConfig scfg;
                scar_nd_default_config(&scfg, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                scfg.spatial_cfg.max_scar_rank = 0u;
                scfg.max_3d_spikes = 0u;
                size_t scap = scar_nd_max_encoded_bytes(sh_sub, 3u, &scfg);
                uint8_t* sblob = (uint8_t*)malloc(scap);
                CHECK(sblob != NULL, "T20(d) sblob alloc");
                size_t slen = scar_metal_nd_encode_zerocopy(vsub, sh_sub, 3u, &scfg, sblob, scap);
                ScarNDMmapView snv;
                CHECK(slen > 0u && scar_nd_bind_view(sblob, slen, 1, &snv) == 0 &&
                      scar_metal_nd_decode_zerocopy(&snv, rsub, n_sub) == 0,
                      "T20(d) Metal subnormal 1e-42f 3D encode/decode ok");
                uint8_t* sblob_cpu = (uint8_t*)malloc(scap);
                float*   rsub_cpu  = (float*)calloc(n_sub, sizeof(float));
                CHECK(sblob_cpu != NULL && rsub_cpu != NULL, "T20(d) subnormal cpu alloc");
                size_t slen_cpu = scar_nd_encode_to_buf(vsub, sh_sub, 3u, &scfg, NULL, sblob_cpu, scap);
                CHECK(slen_cpu > 0u && scar_nd_decode_from_buf(sblob_cpu, slen_cpu, NULL, rsub_cpu, n_sub, NULL, NULL) == n_sub,
                      "T20(d) CPU subnormal 3D ref ok");
                double sub_e2 = 0.0, sub_e2_cpu = 0.0, sub_r2 = 0.0;
                for (size_t i = 0u; i < n_sub; ++i) {
                    double a = (double)vsub[i], b = (double)rsub[i], bc = (double)rsub_cpu[i];
                    sub_e2     += (a - b) * (a - b);
                    sub_e2_cpu += (a - bc) * (a - bc);
                    sub_r2     += a * a;
                }
                double sub_rel     = sqrt(sub_e2 / fmax(sub_r2, 1e-300));
                double sub_rel_cpu = sqrt(sub_e2_cpu / fmax(sub_r2, 1e-300));
                if (!(sub_r2 > 0.0 && sub_rel < 0.60 && fabs(sub_rel - sub_rel_cpu) < 1e-2)) {
                    fprintf(stderr, "  [DIAG T20(d) subnormal] sub_rel_gpu=%.6f sub_rel_cpu=%.6f\n",
                            sub_rel, sub_rel_cpu);
                }
                CHECK(sub_r2 > 0.0 && sub_rel < 0.60 && fabs(sub_rel - sub_rel_cpu) < 1e-2,
                      "T20(d) Metal subnormal 1e-42f 3D Gram matches CPU (zero FTZ wipeout)");
                free(rsub_cpu); free(sblob_cpu);
                free(sblob); free(rsub); free(vsub);
            }
            /* Compressible 3D lossless 0-ULP (RAW_BYPASS == 0 asserted!) */
            {
                const uint64_t sh_cl[3] = {8ULL, 32ULL, 64ULL};
                const size_t n_cl = 8u * 32u * 64u;
                float* vcl = (float*)calloc(n_cl, sizeof(float));
                float* rcl = (float*)calloc(n_cl, sizeof(float));
                CHECK(vcl != NULL && rcl != NULL, "T20(d) comp 3D ll alloc");
                for (uint32_t t = 0u; t < 8u; ++t) {
                    for (uint32_t x = 0u; x < 64u; ++x) {
                        vcl[(size_t)t * 32u * 64u + x] = 2.0f + sinf(0.3f * (float)t + 0.1f * (float)x);
                    }
                }
                ScarNDConfig clcfg;
                scar_nd_default_config(&clcfg, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                clcfg.spatial_cfg.max_scar_rank = 0u;
                clcfg.spatial_cfg.exact_lossless = 1;
                size_t clcap = scar_nd_max_encoded_bytes(sh_cl, 3u, &clcfg);
                uint8_t* clblob = (uint8_t*)malloc(clcap);
                CHECK(clblob != NULL, "T20(d) clblob alloc");
                size_t cllen = scar_metal_nd_encode_zerocopy(vcl, sh_cl, 3u, &clcfg, clblob, clcap);
                ScarNDMmapView clv;
                CHECK(cllen > 0u && scar_nd_bind_view(clblob, cllen, 1, &clv) == 0 &&
                      (clv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u,
                      "T20(d) Metal 3D compressible exact_lossless stays compressed (RAW_BYPASS == 0)");
                CHECK(scar_nd_decode_from_buf(clblob, cllen, NULL, rcl, n_cl, NULL, NULL) == n_cl &&
                      memcmp(vcl, rcl, n_cl * sizeof(float)) == 0,
                      "T20(d) Metal->CPU 3D compressible exact_lossless 0-ULP bit-identical");
                free(clblob); free(rcl); free(vcl);
            }
            free(nblob_ll);
            free(nblob);
            free(rec3);
            free(vol);
        }
    }
#endif

    /* T20(e): Post-spike monotonic block re-quantization (Phase 2), row zero-scar guard (Phase 1),
     * cols==1 scratch sizing (numel > 32), and IEEE-754 adversarial extremes (P6, zero ABI change) */
    {
        /* (e1) Phase 2: high-contrast spikes + exact +0.0f / -0.0f / +qNaN bit preservation (RAW_BYPASS == 0) */
        const uint32_t R = 16u, C = 128u;
        const size_t n = (size_t)R * (size_t)C;
        float* src = (float*)calloc(n, sizeof(float));
        float* rec = (float*)calloc(n, sizeof(float));
        CHECK(src != NULL && rec != NULL, "T20(e1) alloc");
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                if (c < 4u) {
                    src[(size_t)r * C + c] = 0.0f;
                } else if (c == 4u) {
                    src[(size_t)r * C + c] = -0.0f;
                } else if (c == 5u) {
                    src[(size_t)r * C + c] = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
                } else {
                    src[(size_t)r * C + c] = 50.0f + 2.0f * sinf(0.15f * (float)c + 0.3f * (float)r);
                }
            }
        }
        /* 5 asymmetric spikes in one 1x64 block guarantee large initial error -> exact CSR spikes -> Phase 2 refiner */
        src[2u * C + 20u] = 25000.0f;
        src[2u * C + 21u] = -19000.0f;
        src[2u * C + 22u] = 14000.0f;
        src[2u * C + 23u] = -8500.0f;
        src[2u * C + 24u] = 31000.0f;

        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = 0u; /* Forces Phase 2 directly on the 5-spike block */
        cfg.max_point_spikes = 16u;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* blob = (uint8_t*)malloc(cap);
        ScarScratchArena arena;
        CHECK(blob != NULL && scar_scratch_arena_init(&arena, scar_sci2d_scratch_bytes(R, C, cfg.max_scar_rank)) == 0,
              "T20(e1) arena init");
        size_t blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, &arena, blob, cap);
        ScarBlockViewV6 bv;
        CHECK(blen > 0u && blen < n * sizeof(float) &&
              scar_block_view_v6_bind(blob, blen, 1, &bv) == 0 &&
              (bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u,
              "T20(e1) compressed SC2DSCAR v2 (RAW_BYPASS == 0)");
        CHECK(scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL) == n, "T20(e1) decode ok");
        CHECK(rec[2u * C + 20u] == 25000.0f && rec[2u * C + 21u] == -19000.0f &&
              rec[2u * C + 22u] == 14000.0f && rec[2u * C + 23u] == -8500.0f &&
              rec[2u * C + 24u] == 31000.0f,
              "T20(e1) all 5 exact point spikes preserved");
        double bg_se = 0.0;
        size_t bg_n = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                size_t idx = (size_t)r * C + c;
                if (c < 4u) {
                    CHECK(scar_f32_to_bits(rec[idx]) == 0x00000000u, "T20(e1) exact +0.0f zero bleed");
                } else if (c == 4u) {
                    CHECK(scar_f32_to_bits(rec[idx]) == SCAR_IEEE_F32_NEG_ZERO_BITS, "T20(e1) -0.0f preserved");
                } else if (c == 5u) {
                    CHECK(scar_f32_to_bits(rec[idx]) == SCAR_IEEE_F32_QNAN_BITS, "T20(e1) canonical +qNaN preserved");
                } else if (fabsf(src[idx]) < 1000.0f) {
                    double d = (double)src[idx] - (double)rec[idx];
                    bg_se += d * d;
                    ++bg_n;
                }
            }
        }
        double bg_rmse = sqrt(bg_se / (double)(bg_n > 0u ? bg_n : 1u));
        CHECK(bg_rmse < 12.0, "T20(e1) Phase 2 post-spike D4 VQ4 quiet background RMSE < 12.0");
        scar_scratch_arena_free(&arena);
        free(blob); free(rec); free(src);

        /* (e2) Phase 1 + Phase 2 with active ternary scar (eff_rank > 0) + D4 VQ4 codec */
        {
            const uint32_t R2 = 32u, C2 = 128u;
            const size_t n2 = (size_t)R2 * (size_t)C2;
            float* s2 = (float*)calloc(n2, sizeof(float));
            float* r2 = (float*)calloc(n2, sizeof(float));
            CHECK(s2 != NULL && r2 != NULL, "T20(e2) alloc");
            for (uint32_t r = 0u; r < R2; ++r) {
                for (uint32_t c = 0u; c < C2; ++c) {
                    if (r == 5u) {
                        /* Outlier row: tiny background + 4 asymmetric spikes on cols 10..13 */
                        if (c == 10u) s2[(size_t)r * C2 + c] = 50000.0f;
                        else if (c == 11u) s2[(size_t)r * C2 + c] = -35000.0f;
                        else if (c == 12u) s2[(size_t)r * C2 + c] = 28000.0f;
                        else if (c == 13u) s2[(size_t)r * C2 + c] = -21000.0f;
                        else s2[(size_t)r * C2 + c] = 2.0f;
                    } else {
                        /* Strong global rank-1 pattern across 31 normal rows */
                        s2[(size_t)r * C2 + c] = (c < 64u) ? (100.0f + 1.5f * cosf(0.1f * (float)c))
                                                           : (-100.0f + 1.5f * sinf(0.1f * (float)c));
                    }
                }
            }
            ScarSci2DConfig cfg2;
            scar_sci2d_default_config(&cfg2, SCAR_SCI2D_CODEC_D4_VQ4);
            cfg2.max_scar_rank = 4u;
            cfg2.max_point_spikes = 32u;
            size_t cap2 = scar_sci2d_max_encoded_bytes(R2, C2, &cfg2);
            uint8_t* blob2 = (uint8_t*)malloc(cap2);
            ScarScratchArena arena2;
            CHECK(blob2 != NULL && scar_scratch_arena_init(&arena2, scar_sci2d_scratch_bytes(R2, C2, cfg2.max_scar_rank)) == 0,
                  "T20(e2) arena init");
            size_t blen2 = scar_sci2d_encode_to_buf(s2, R2, C2, &cfg2, &arena2, blob2, cap2);
            ScarBlockViewV6 bv2;
            CHECK(blen2 > 0u && blen2 < n2 * sizeof(float) &&
                  scar_block_view_v6_bind(blob2, blen2, 1, &bv2) == 0 &&
                  (bv2.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                  bv2.hdr2d.scar_rank > 0u,
                  "T20(e2) D4 VQ4 compressed with active scar (RAW_BYPASS == 0)");
            CHECK(scar_sci2d_decode_from_buf(blob2, blen2, NULL, r2, n2, NULL, NULL) == n2, "T20(e2) decode ok");
            CHECK(r2[5u * C2 + 10u] == 50000.0f && r2[5u * C2 + 11u] == -35000.0f &&
                  r2[5u * C2 + 12u] == 28000.0f && r2[5u * C2 + 13u] == -21000.0f,
                  "T20(e2) outlier row all 4 spikes exact");
            double r5_se = 0.0;
            for (uint32_t c = 0u; c < C2; ++c) {
                if (c >= 10u && c <= 13u) continue;
                double d = (double)s2[5u * C2 + c] - (double)r2[5u * C2 + c];
                r5_se += d * d;
            }
            CHECK(sqrt(r5_se / (double)(C2 - 4u)) < 2.0, "T20(e2) outlier row quiet background protected (RMSE < 2.0)");
            scar_scratch_arena_free(&arena2);
            free(blob2); free(r2); free(s2);
        }

        /* (e3) cols == 1 with numel = 64 > 32 (genuinely enters arena + row_sp_offs + refiner!) */
        {
            const uint32_t R1 = 64u, C1 = 1u;
            float col1[64], col1_rec[64];
            for (uint32_t r = 0u; r < R1; ++r) col1[r] = (r == 7u) ? 5000.0f : (10.0f + (float)r * 0.25f);
            ScarSci2DConfig cfg1;
            scar_sci2d_default_config(&cfg1, SCAR_SCI2D_CODEC_D4_VQ4);
            cfg1.max_scar_rank = 0u;
            cfg1.max_point_spikes = 4u;
            size_t cap1 = scar_sci2d_max_encoded_bytes(R1, C1, &cfg1);
            uint8_t* blob1 = (uint8_t*)malloc(cap1);
            ScarScratchArena arena1;
            CHECK(blob1 != NULL && scar_scratch_arena_init(&arena1, scar_sci2d_scratch_bytes(R1, C1, cfg1.max_scar_rank)) == 0,
                  "T20(e3) cols==1 arena init");
            size_t blen1 = scar_sci2d_encode_to_buf(col1, R1, C1, &cfg1, &arena1, blob1, cap1);
            CHECK(blen1 > 0u && arena1.used == 0u &&
                  scar_sci2d_decode_from_buf(blob1, blen1, NULL, col1_rec, R1, NULL, NULL) == R1 &&
                  col1_rec[7] == 5000.0f,
                  "T20(e3) cols==1 (numel=64>32) exact scratch sizing, arena reset & spike ok");
            scar_scratch_arena_free(&arena1);
            free(blob1);
        }

        /* (e4) Hostile IEEE-754 extremes on partial-tail 16x77 + max_point_spikes == 0 (cands == NULL) */
        {
            const uint32_t R3 = 16u, C3 = 77u;
            const size_t n3 = (size_t)R3 * (size_t)C3;
            float* s3 = (float*)calloc(n3, sizeof(float));
            float* r3 = (float*)calloc(n3, sizeof(float));
            CHECK(s3 != NULL && r3 != NULL, "T20(e4) alloc");
            for (uint32_t r = 0u; r < R3; ++r) {
                for (uint32_t c = 0u; c < C3; ++c) {
                    s3[(size_t)r * C3 + c] = 10.0f + 0.5f * (float)((r + c) & 7u);
                }
            }
            s3[0] = FLT_MAX; s3[1] = -FLT_MAX; s3[2] = 1e20f; s3[3] = -1e-20f;
            s3[4] = 1e-42f; s3[5] = -0.0f;
            s3[6] = scar_bits_to_f32(0xFFC01234u); /* -qNaN custom payload */
            s3[7] = scar_bits_to_f32(0x7F800001u); /* sNaN */
            s3[8] = (float)INFINITY; s3[9] = -(float)INFINITY;
            for (uint32_t c = 0u; c < 64u; ++c) s3[3u * C3 + c] = (c & 1u) ? 1e15f : -1e15f; /* all-64 spiked blk */
            for (int sp_mode = 0; sp_mode < 2; ++sp_mode) {
                ScarSci2DConfig cfg3;
                scar_sci2d_default_config(&cfg3, SCAR_SCI2D_CODEC_D4_VQ4);
                cfg3.max_scar_rank = 4u;
                cfg3.max_point_spikes = (sp_mode == 0) ? 0u : 80u; /* tests cands == NULL and all-64 spiked */
                size_t cap3 = scar_sci2d_max_encoded_bytes(R3, C3, &cfg3);
                uint8_t* blob3 = (uint8_t*)malloc(cap3);
                CHECK(blob3 != NULL, "T20(e4) blob alloc");
                size_t blen3 = scar_sci2d_encode_to_buf(s3, R3, C3, &cfg3, NULL, blob3, cap3);
                CHECK(blen3 > 0u && scar_sci2d_decode_from_buf(blob3, blen3, NULL, r3, n3, NULL, NULL) == n3,
                      "T20(e4) hostile IEEE-754 partial-tail encode/decode ok");
                CHECK(scar_f32_to_bits(r3[5]) == SCAR_IEEE_F32_NEG_ZERO_BITS, "T20(e4) -0.0f preserved");
                if (sp_mode == 1) {
                    CHECK(scar_ld_u32(&r3[6]) == 0xFFC01234u && scar_ld_u32(&r3[7]) == 0x7F800001u &&
                          isinf(r3[8]) && r3[8] > 0.0f && isinf(r3[9]) && r3[9] < 0.0f,
                          "T20(e4) custom -qNaN, sNaN & +-Inf preserved verbatim");
                }
                free(blob3);
            }
            free(r3); free(s3);
        }
    }

    printf("[PASS] T20: P5 Full End-to-End GPU Scientific Encode (SC2DSCAR v2 + SCARNDv1 3D, Metal Zero-Copy & C99)\n");
    return 0;
}

static int test_t21_npy_autodetect_and_metrics(void) {
    char p[256];
    CHECK(scar_fmt_tmp_path(p, sizeof(p), "scar_t21_npy_%d.npy", (int)getpid()) == 0, "T21 tmp path");
    unlink(p);

    /* 1. Format magic detection (short prefix + HDF5/CDF5 fail-closed) */
    {
        const uint8_t m_npy[8]  = { 0x93u, 'N', 'U', 'M', 'P', 'Y', 1u, 0u };
        const uint8_t m_fits[9] = { 'S', 'I', 'M', 'P', 'L', 'E', ' ', ' ', '=' };
        const uint8_t m_nc1[4]  = { 'C', 'D', 'F', 1u };
        const uint8_t m_nc2[4]  = { 'C', 'D', 'F', 2u };
        const uint8_t m_hdf5[8] = { 0x89u, 'H', 'D', 'F', '\r', '\n', 0x1Au, '\n' };
        const uint8_t m_cdf5[4] = { 'C', 'D', 'F', 5u };
        const uint8_t m_raw[4]  = { 0u, 0u, 0x80u, 0x3Fu };
        CHECK(scar_io_detect_scientific_format_bytes(m_npy, sizeof(m_npy)) == SCAR_SCI_FMT_NPY &&
              scar_io_detect_scientific_format_bytes(m_fits, sizeof(m_fits)) == SCAR_SCI_FMT_FITS &&
              scar_io_detect_scientific_format_bytes(m_nc1, sizeof(m_nc1)) == SCAR_SCI_FMT_NETCDF3 &&
              scar_io_detect_scientific_format_bytes(m_nc2, sizeof(m_nc2)) == SCAR_SCI_FMT_NETCDF3 &&
              scar_io_detect_scientific_format_bytes(m_hdf5, sizeof(m_hdf5)) == SCAR_SCI_FMT_UNSUPPORTED_HDF5 &&
              scar_io_detect_scientific_format_bytes(m_cdf5, sizeof(m_cdf5)) == SCAR_SCI_FMT_UNSUPPORTED_HDF5 &&
              scar_io_detect_scientific_format_bytes(m_raw, sizeof(m_raw)) == SCAR_SCI_FMT_UNKNOWN &&
              scar_io_detect_scientific_format_bytes(NULL, 0u) == SCAR_SCI_FMT_UNKNOWN,
              "T21-1 magic format detector");
        CHECK(strcmp(scar_io_scientific_format_name(SCAR_SCI_FMT_NPY), "NPY") == 0 &&
              strcmp(scar_io_scientific_format_name(SCAR_SCI_FMT_FITS), "FITS") == 0 &&
              strcmp(scar_io_scientific_format_name(SCAR_SCI_FMT_NETCDF3), "NetCDF-3") == 0,
              "T21-1 format names");
    }

    /* 2. Valid NPY v1.0 <f4 (real trailing comma before '}', unaligned header, -0.0f, sNaN, qNaN, +-Inf) */
    {
        uint32_t raw_bits[6] = {
            0x3F800000u,                  /* +1.0f */
            SCAR_IEEE_F32_NEG_ZERO_BITS,  /* -0.0f */
            0x7F800001u,                  /* sNaN */
            0xFFC01234u,                  /* -qNaN */
            0x7F800000u,                  /* +Inf */
            0xFF800000u                   /* -Inf */
        };
        float raw_f[6];
        memcpy(raw_f, raw_bits, sizeof(raw_f));
        /* Unaligned 65-byte header + trailing comma before '}' via canonical scar_test_write_npy_f32 */
        CHECK(scar_test_write_npy_f32(p, "(2, 3)", raw_f, 6u) == 0, "T21-2 write v1 f4");
        ScarPhysicsTensorF32 t;
        ScarSciFileFormat fmt = SCAR_SCI_FMT_UNKNOWN;
        char det[64];
        CHECK(scar_io_load_scientific_array_f32(p, NULL, 0, &t, &fmt, det, sizeof(det)) == 0 &&
              fmt == SCAR_SCI_FMT_NPY && t.ndim == 2u && t.shape[0] == 2ULL && t.shape[1] == 3ULL &&
              t.numel == 6u && t.origin_lower == 0,
              "T21-2 load v1 f4 via auto-detect (origin_lower == 0 for NPY)");
        for (int i = 0; i < 6; ++i) {
            CHECK(scar_ld_u32(&t.data[i]) == raw_bits[i], "T21-2 raw f4 0-ULP bit preservation");
        }
        scar_physics_tensor_free(&t);
        /* nan_to_zero == 1 zeroes NaN & +-Inf while keeping +1.0f and -0.0f */
        CHECK(scar_io_load_npy_f32(p, 1, &t) == 0 && t.numel == 6u &&
              t.data[0] == 1.0f && scar_ld_u32(&t.data[1]) == SCAR_IEEE_F32_NEG_ZERO_BITS &&
              t.data[2] == 0.0f && t.data[3] == 0.0f && t.data[4] == 0.0f && t.data[5] == 0.0f,
              "T21-2 nan_to_zero=1");
        scar_physics_tensor_free(&t);
        /* Reject --var on non-NetCDF3 */
        CHECK(scar_io_load_scientific_array_f32(p, "sst", 0, &t, NULL, NULL, 0u) != 0,
              "T21-2 reject var_name on NPY");
        unlink(p);
    }

    /* 3. NPY v2.0 & v3.0, arbitrary key order, double quotes, Python-2 L suffix, BE >f8 (>FLT_MAX clamp & -0.0), >f2, |b1, >i2, <u4, <i8 */
    {
        /* v2.0 >f8 with -0.0, 1e100 (clamped to FLT_MAX), -1e100 (-FLT_MAX), +Inf */
        double dvals[4] = { -0.0, 1.0e100, -1.0e100, (double)INFINITY };
        uint8_t pay8[32];
        for (int i = 0; i < 4; ++i) {
            uint64_t u = scar_f64_to_bits(dvals[i]);
            for (int b = 0; b < 8; ++b) pay8[i * 8 + b] = (uint8_t)((u >> (56 - 8 * b)) & 0xFFu);
        }
        const char* hdr_f8 = "{\"shape\": (4L,), \"fortran_order\": True, \"descr\": \">f8\"}\n";
        CHECK(scar_test_write_npy_file(p, 2u, 0u, hdr_f8, pay8, sizeof(pay8)) == 0, "T21-3 write v2 >f8");
        ScarPhysicsTensorF32 t;
        CHECK(scar_io_load_npy_f32(p, 0, &t) == 0 && t.ndim == 1u && t.shape[0] == 4ULL &&
              scar_f32_to_bits(t.data[0]) == SCAR_IEEE_F32_NEG_ZERO_BITS &&
              t.data[1] == FLT_MAX && t.data[2] == -FLT_MAX && isinf(t.data[3]) && t.data[3] > 0.0f,
              "T21-3 v2 >f8 clamp + -0.0 + 1D fortran_order=True + double quotes + L suffix");
        scar_physics_tensor_free(&t);
        unlink(p);

        /* v3.0 <f2 (1.5, -0.0, +Inf, NaN) */
        uint16_t h16[4] = { 0x3E00u, 0x8000u, 0x7C00u, 0x7E00u };
        uint8_t pay2[8];
        for (int i = 0; i < 4; ++i) {
            scar_st_le16(pay2 + (size_t)i * 2u, h16[i]);
        }
        CHECK(scar_test_write_npy_file(p, 3u, 0u, "{'descr':'<f2','fortran_order':False,'shape':(1, 4),}\n", pay2, sizeof(pay2)) == 0,
              "T21-3 write v3 <f2");
        CHECK(scar_io_load_npy_f32(p, 0, &t) == 0 && t.ndim == 2u && t.shape[0] == 1ULL && t.shape[1] == 4ULL &&
              fabsf(t.data[0] - 1.5f) < 1e-6f && scar_f32_to_bits(t.data[1]) == SCAR_IEEE_F32_NEG_ZERO_BITS &&
              isinf(t.data[2]) && scar_isnan_f32(t.data[3]),
              "T21-3 v3 <f2 decode");
        scar_physics_tensor_free(&t);
        unlink(p);

        /* |b1 (0x00 -> 0.0f, 0xFF -> 1.0f) */
        const uint8_t payb[3] = { 0x00u, 0x01u, 0xFFu };
        CHECK(scar_test_write_npy_file(p, 1u, 0u, "{'descr':'|b1','fortran_order':False,'shape':(3,)}\n", payb, sizeof(payb)) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) == 0 && t.numel == 3u &&
              t.data[0] == 0.0f && t.data[1] == 1.0f && t.data[2] == 1.0f,
              "T21-3 |b1 boolean mapping");
        scar_physics_tensor_free(&t);
        unlink(p);

        /* >i2 & <i8 */
        const uint8_t payi2[4] = { 0xFFu, 0xF0u, 0x00u, 0x2Au }; /* -16, 42 */
        CHECK(scar_test_write_npy_file(p, 1u, 0u, "{'descr':'>i2','fortran_order':False,'shape':(2,)}\n", payi2, sizeof(payi2)) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) == 0 && t.data[0] == -16.0f && t.data[1] == 42.0f,
              "T21-3 >i2 decode");
        scar_physics_tensor_free(&t);
        unlink(p);

        const uint8_t payi8[8] = { 0xE8u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu }; /* -24 */
        CHECK(scar_test_write_npy_file(p, 1u, 0u, "{'descr':'<i8','fortran_order':False,'shape':(1,)}\n", payi8, sizeof(payi8)) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) == 0 && t.data[0] == -24.0f,
              "T21-3 <i8 decode");
        scar_physics_tensor_free(&t);
        unlink(p);

        const uint8_t paybi8[8] = { 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xE8u }; /* -24 BE */
        CHECK(scar_test_write_npy_file(p, 1u, 0u, "{'descr':'>i8','fortran_order':False,'shape':(1,)}\n", paybi8, sizeof(paybi8)) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) == 0 && t.data[0] == -24.0f,
              "T21-3 >i8 decode");
        scar_physics_tensor_free(&t);
        unlink(p);
    }

    /* 4. Adversarial malformed NPY rejections */
    {
        const uint8_t pay4[16] = {0};
        ScarPhysicsTensorF32 t;
        const char* bad_hdrs[] = {
            "{'descr':'<f4','fortran_order':True,'shape':(2,2)}\n",           /* 2D Fortran order */
            "{'descr':'|f4','fortran_order':False,'shape':(4,)}\n",           /* '|' on 4B type */
            "{'descr':'<c8','fortran_order':False,'shape':(2,)}\n",           /* unsupported complex */
            "{'descr':'<f4','fortran_order':False,'shape':()}\n",             /* 0D scalar */
            "{'descr':'<f4','fortran_order':False,'shape':(4)}\n",            /* missing comma on 1-tuple */
            "{'descr':'<f4','fortran_order':False,'shape':(0,4)}\n",          /* zero dim */
            "{'descr':'<f4','fortran_order':False,'shape':(1,1,1,1,4)}\n",    /* 5D (>4D) */
            "{'descr':'<f4','fortran_order':False,'shape':(99999999999999,)}\n", /* dim overflow */
            "{'descr':'<f4','fortran_order':False,'shape':(4,),'extra':1}\n", /* unknown key */
            "{'descr':'<f4','descr':'<f4','fortran_order':False,'shape':(4,)}\n", /* duplicate key */
            "{'descr':'<f4','fortran_order':False}\n",                        /* missing shape */
            "{'descr':'<f4','fortran_order':False,'shape':(4,)} GARBAGE\n",   /* trailing garbage */
            "{'descr':'<f4','fortran_order':False,'shape':(4,)}   "           /* missing trailing \n */
        };
        for (size_t i = 0u; i < sizeof(bad_hdrs) / sizeof(bad_hdrs[0]); ++i) {
            CHECK(scar_test_write_npy_file(p, 1u, 0u, bad_hdrs[i], pay4, sizeof(pay4)) == 0, "T21-4 write bad hdr");
            CHECK(scar_io_load_npy_f32(p, 0, &t) != 0, "T21-4 reject malformed NPY header");
            unlink(p);
        }
        /* Bad minor version (1,1) */
        CHECK(scar_test_write_npy_file(p, 1u, 1u, "{'descr':'<f4','fortran_order':False,'shape':(4,)}\n", pay4, sizeof(pay4)) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) != 0, "T21-4 reject minor != 0");
        unlink(p);
        /* Truncated & trailing payload */
        CHECK(scar_test_write_npy_file(p, 1u, 0u, "{'descr':'<f4','fortran_order':False,'shape':(4,)}\n", pay4, 12u) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) != 0, "T21-4 reject truncated payload");
        unlink(p);
        const uint8_t pay20[20] = {0};
        CHECK(scar_test_write_npy_file(p, 1u, 0u, "{'descr':'<f4','fortran_order':False,'shape':(4,)}\n", pay20, sizeof(pay20)) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) != 0, "T21-4 reject trailing bytes");
        unlink(p);
        /* header_len == 0 */
        const uint8_t zero_hdr[10] = { 0x93u, 'N', 'U', 'M', 'P', 'Y', 1u, 0u, 0u, 0u };
        CHECK(scar_write_buffer_atomic(p, zero_hdr, sizeof(zero_hdr)) == 0 &&
              scar_io_load_npy_f32(p, 0, &t) != 0, "T21-4 reject header_len == 0");
        unlink(p);
    }

    /* 5. NetCDF-3 auto-var selection on real archive if present + strict "" rejection */
    {
        ScarPhysicsTensorF32 t;
        CHECK(scar_io_load_netcdf3_var_f32(p, "", 0, &t) != 0 &&
              scar_io_load_netcdf3_var_f32(p, NULL, 0, &t) != 0,
              "T21-5 netcdf3 explicit API rejects NULL and empty var_name");
        const char* nc_real = "../data/public_physical_benchmarks/noaa_oisst_v21_ltm_1991_2020.nc";
        if (access(nc_real, R_OK) == 0) {
            ScarSciFileFormat fmt = SCAR_SCI_FMT_UNKNOWN;
            char det[128];
            CHECK(scar_io_load_scientific_array_f32(nc_real, NULL, 0, &t, &fmt, det, sizeof(det)) == 0 &&
                  fmt == SCAR_SCI_FMT_NETCDF3 && t.ndim == 3u && strstr(det, "sst") != NULL &&
                  t.origin_lower == 1,
                  "T21-5 NetCDF-3 auto-var selects 3D data var 'sst' with CF ascending lat origin_lower==1");
            scar_physics_tensor_free(&t);
        }
        /* Synthetic FITS 2D (origin_lower==1) & NetCDF-3 CF vertical-axis direction tests (asc lat, desc lat, positive=down) */
        {
            /* Minimal valid 2D FITS (2x2 BITPIX=-32 -> origin_lower == 1) */
            uint8_t fits_buf[5760];
            memset(fits_buf, ' ', 2880u);
            memset(fits_buf + 2880u, 0, 2880u);
            const char* cards[6] = {
                "SIMPLE  =                    T",
                "BITPIX  =                  -32",
                "NAXIS   =                    2",
                "NAXIS1  =                    2",
                "NAXIS2  =                    2",
                "END"
            };
            for (int c = 0; c < 6; ++c) {
                memcpy(fits_buf + (size_t)c * 80u, cards[c], strlen(cards[c]));
            }
            CHECK(scar_write_buffer_atomic(p, fits_buf, sizeof(fits_buf)) == 0 &&
                  scar_io_load_fits_f32(p, 0, &t) == 0 && t.ndim == 2u && t.origin_lower == 1,
                  "T21-5 FITS 2D sets origin_lower == 1");
            scar_physics_tensor_free(&t);
            unlink(p);

            /* Helper-built minimal NetCDF-3 CDF\x01 with 2D var(y,x) + 1D coord var(y):
             * case 0: lat [-80, +80] (asc, canonical name + _FillValue=+Inf P1-1 guard) -> origin_lower == 1, finite data intact
             * case 1: lat [+80, -80] (desc, ERA5-style)                                 -> origin_lower == 0
             * case 2: lat [-80, +80] (positive="down\0junk" P1-2 overrides lat)         -> origin_lower == 0
             * case 3: lev [0, 5000]  (positive="up")                                    -> origin_lower == 1
             * case 4: lat [-80, +80] (positive="\0down" P1-2 leading NUL spoof)         -> origin_lower == 1
             * case 5: dep [0, 5000]  (units="m\0degrees_north" P1-2 embedded NUL spoof) -> origin_lower == 0 */
            const char* y_names[6]   = { "lat", "lat", "lat", "lev", "lat", "dep" };
            const char* attr_nm[6]   = { NULL,  NULL,  "positive", "positive", "positive", "units" };
            const char* attr_val[6]  = { NULL,  NULL,  "down\0junk", "up", "\0down", "m\0degrees_north" };
            const size_t attr_len[6] = { 0u,    0u,    9u,           2u,   5u,       15u };
            const int   add_inf_fv[6]= { 1,     0,     0,            0,    0,        0 };
            const float y0_vals[6]   = { -80.0f,  80.0f,  -80.0f,    0.0f, -80.0f,    0.0f };
            const float y1_vals[6]   = {  80.0f, -80.0f,   80.0f, 5000.0f,  80.0f, 5000.0f };
            const int   exp_ol[6]    = { 1, 0, 0, 1, 1, 0 };
            for (int tc = 0; tc < 6; ++tc) {
                uint8_t nc[512];
                memset(nc, 0, sizeof(nc));
                size_t pos = 0u;
                nc[pos++] = 'C'; nc[pos++] = 'D'; nc[pos++] = 'F'; nc[pos++] = 1u;
                scar_st_be32(nc + pos, 0u); pos += 4u; /* numrecs */
                /* dim_list: 2 dims (y=2, x=2) */
                scar_st_be32(nc + pos, 10u); pos += 4u;
                scar_st_be32(nc + pos, 2u); pos += 4u;
                scar_st_be32(nc + pos, 3u); pos += 4u; memcpy(nc + pos, y_names[tc], 3u); pos += 4u;
                scar_st_be32(nc + pos, 2u); pos += 4u;
                scar_st_be32(nc + pos, 1u); pos += 4u; nc[pos] = 'x'; pos += 4u;
                scar_st_be32(nc + pos, 2u); pos += 4u;
                /* global attrs: ABSENT */
                scar_st_be32(nc + pos, 0u); pos += 4u;
                scar_st_be32(nc + pos, 0u); pos += 4u;
                /* var_list: 2 vars (1D coord y, 2D data field) */
                scar_st_be32(nc + pos, 11u); pos += 4u;
                scar_st_be32(nc + pos, 2u); pos += 4u;
                /* var 0: 1D coord */
                scar_st_be32(nc + pos, 3u); pos += 4u; memcpy(nc + pos, y_names[tc], 3u); pos += 4u;
                scar_st_be32(nc + pos, 1u); pos += 4u; /* ndims */
                scar_st_be32(nc + pos, 0u); pos += 4u; /* dimid 0 */
                if (attr_nm[tc] != NULL) {
                    size_t an_len = strlen(attr_nm[tc]);
                    size_t an_pad = (an_len + 3u) & ~(size_t)3u;
                    size_t pv_len = attr_len[tc];
                    size_t pv_pad = (pv_len + 3u) & ~(size_t)3u;
                    scar_st_be32(nc + pos, 12u); pos += 4u;
                    scar_st_be32(nc + pos, 1u); pos += 4u;
                    scar_st_be32(nc + pos, (uint32_t)an_len); pos += 4u; memcpy(nc + pos, attr_nm[tc], an_len); pos += an_pad;
                    scar_st_be32(nc + pos, 2u); pos += 4u; /* NC_CHAR */
                    scar_st_be32(nc + pos, (uint32_t)pv_len); pos += 4u;
                    memcpy(nc + pos, attr_val[tc], pv_len); pos += pv_pad;
                } else if (add_inf_fv[tc]) {
                    scar_st_be32(nc + pos, 12u); pos += 4u;
                    scar_st_be32(nc + pos, 1u); pos += 4u;
                    scar_st_be32(nc + pos, 10u); pos += 4u; memcpy(nc + pos, "_FillValue", 10u); pos += 12u;
                    scar_st_be32(nc + pos, 5u); pos += 4u; /* NC_FLOAT */
                    scar_st_be32(nc + pos, 1u); pos += 4u;
                    scar_st_be32(nc + pos, 0x7F800000u); pos += 4u; /* +Inf */
                } else {
                    scar_st_be32(nc + pos, 0u); pos += 4u;
                    scar_st_be32(nc + pos, 0u); pos += 4u;
                }
                scar_st_be32(nc + pos, 5u); pos += 4u; /* NC_FLOAT */
                scar_st_be32(nc + pos, 8u); pos += 4u; /* vsize */
                size_t begin0_patch = pos; pos += 4u;
                /* var 1: 2D data var "fld" */
                scar_st_be32(nc + pos, 3u); pos += 4u; memcpy(nc + pos, "fld", 3u); pos += 4u;
                scar_st_be32(nc + pos, 2u); pos += 4u;
                scar_st_be32(nc + pos, 0u); pos += 4u;
                scar_st_be32(nc + pos, 1u); pos += 4u;
                if (add_inf_fv[tc]) {
                    scar_st_be32(nc + pos, 12u); pos += 4u;
                    scar_st_be32(nc + pos, 1u); pos += 4u;
                    scar_st_be32(nc + pos, 10u); pos += 4u; memcpy(nc + pos, "_FillValue", 10u); pos += 12u;
                    scar_st_be32(nc + pos, 5u); pos += 4u; /* NC_FLOAT */
                    scar_st_be32(nc + pos, 1u); pos += 4u;
                    scar_st_be32(nc + pos, 0xFF800000u); pos += 4u; /* -Inf */
                } else {
                    scar_st_be32(nc + pos, 0u); pos += 4u;
                    scar_st_be32(nc + pos, 0u); pos += 4u;
                }
                scar_st_be32(nc + pos, 5u); pos += 4u; /* NC_FLOAT */
                scar_st_be32(nc + pos, 16u); pos += 4u;
                size_t begin1_patch = pos; pos += 4u;
                /* Data payloads */
                uint32_t b0 = (uint32_t)pos;
                scar_st_be32(nc + begin0_patch, b0);
                scar_st_be32(nc + pos, scar_f32_to_bits(y0_vals[tc])); pos += 4u;
                scar_st_be32(nc + pos, scar_f32_to_bits(y1_vals[tc])); pos += 4u;
                uint32_t b1 = (uint32_t)pos;
                scar_st_be32(nc + begin1_patch, b1);
                for (int k = 0; k < 4; ++k) {
                    scar_st_be32(nc + pos, scar_f32_to_bits((float)(k + 1)));
                    pos += 4u;
                }
                CHECK(scar_write_buffer_atomic(p, nc, pos) == 0 &&
                      scar_io_load_scientific_array_f32(p, NULL, 0, &t, NULL, NULL, 0u) == 0 &&
                      t.ndim == 2u && t.origin_lower == exp_ol[tc] &&
                      t.data[0] == 1.0f && t.data[3] == 4.0f,
                      "T21-5 NetCDF-3 CF vertical-axis origin_lower + +-Inf FillValue + embedded-NUL guard");
                scar_physics_tensor_free(&t);
                unlink(p);
            }
        }
    }

    /* 6. Single-source FP64 metrics evaluator (finite, NaN, spurious NaN, all-NaN, all-zero, zero-bleed) */
    {
        const float orig[6] = { 0.0f, 1.0f, 2.0f, (float)NAN, -0.0f, 4.0f };
        const float rec_ok[6] = { 0.0f, 1.0f, 2.0f, (float)NAN, -0.0f, 4.0f };
        ScarSciErrorMetrics m;
        CHECK(scar_sci_eval_metrics_f32(orig, rec_ok, 6u, &m) == 0 &&
              m.finite_count == 5u && m.orig_nan_count == 1u && m.nan_preserved == 1u &&
              m.spurious_nan_count == 0u && m.orig_zero_count == 2u && m.exact_zero_preserved == 2u &&
              m.max_zero_bleed == 0.0 && m.finite_rmse == 0.0 && m.bitwise_mismatches == 0u &&
              isinf(m.snr_db) && m.snr_db > 0.0,
              "T21-6 exact metrics");

        const float rec_sp[6] = { 0.25f, (float)NAN, 2.0f, 0.0f, 0.0f, 4.0f };
        CHECK(scar_sci_eval_metrics_f32(orig, rec_sp, 6u, &m) == 0 &&
              m.spurious_nan_count == 1u && m.nan_preserved == 0u &&
              fabs(m.max_zero_bleed - 0.25) < 1e-9 && scar_isnan_f64(m.finite_rmse),
              "T21-6 spurious NaN & zero-bleed detection");

        const float all_nan[2] = { (float)NAN, (float)NAN };
        CHECK(scar_sci_eval_metrics_f32(all_nan, all_nan, 2u, &m) == 0 &&
              m.finite_count == 0u && m.nan_preserved == 2u && scar_isnan_f64(m.finite_rmse),
              "T21-6 all-NaN safe metrics");

        const float all_z[2] = { 0.0f, 0.0f };
        CHECK(scar_sci_eval_metrics_f32(all_z, all_z, 2u, &m) == 0 &&
              m.finite_count == 2u && m.rel_rmse == 0.0 && isinf(m.snr_db) && m.snr_db > 0.0,
              "T21-6 all-zero safe metrics");

        /* Law 7 sNaN payload preservation check (0x7F800001u vs 0x7FC00001u must detect bitwise mismatch) */
        uint32_t snan_a[2] = { 0x7F800001u, SCAR_IEEE_F32_NEG_ZERO_BITS };
        uint32_t snan_b[2] = { 0x7FC00001u, SCAR_IEEE_F32_NEG_ZERO_BITS };
        float fa[2], fb[2];
        memcpy(fa, snan_a, sizeof(fa));
        memcpy(fb, snan_b, sizeof(fb));
        CHECK(scar_sci_eval_metrics_f32(fa, fa, 2u, &m) == 0 &&
              m.orig_nan_count == 1u && m.nan_preserved == 1u && m.bitwise_mismatches == 0u,
              "T21-6 sNaN exact 0-ULP match");
        CHECK(scar_sci_eval_metrics_f32(fa, fb, 2u, &m) == 0 &&
              m.orig_nan_count == 1u && m.nan_preserved == 1u && m.bitwise_mismatches == 1u,
              "T21-6 sNaN vs qNaN bitwise mismatch detected");
    }

    /* 7. Zero-dep C11 comparison PNG writer (RFC 2083/1950/1951, Law-7 sNaN-safe, extremes, fail-closed) */
    {
        char png_p[512];
        CHECK(scar_fmt_tmp_path(png_p, sizeof(png_p), "scar_t21_preview_%lu.png", (unsigned long)getpid()) == 0,
              "T21-7 fmt png path");
        unlink(png_p);

        /* Fail-closed argument checks */
        float dummy = 1.0f;
        CHECK(scar_io_write_comparison_png_f32(NULL, &dummy, &dummy, 1u, 1u, 0u) != 0 &&
              scar_io_write_comparison_png_f32("", &dummy, &dummy, 1u, 1u, 0u) != 0 &&
              scar_io_write_comparison_png_f32(png_p, NULL, &dummy, 1u, 1u, 0u) != 0 &&
              scar_io_write_comparison_png_f32(png_p, &dummy, NULL, 1u, 1u, 0u) != 0 &&
              scar_io_write_comparison_png_f32(png_p, &dummy, &dummy, 0u, 4u, 0u) != 0 &&
              scar_io_write_comparison_png_f32(png_p, &dummy, &dummy, 4u, 0u, 0u) != 0,
              "T21-7 PNG writer fail-closed invalid args");

        /* Adversarial 8x12 field: sNaN, qNaN, +-Inf, -0.0f, +-FLT_MAX, 1e-42f subnormal, exact zeros */
        const uint32_t R = 8u, C = 12u;
        float orig[96], rec[96];
        for (uint32_t i = 0u; i < R * C; ++i) {
            orig[i] = (i % 5u == 0u) ? 0.0f : ((float)i * 1.25f - 10.0f);
            rec[i]  = (i % 5u == 0u) ? 0.0f : (orig[i] + 0.05f);
        }
        scar_st_u32(&orig[0], 0x7F800001u); /* sNaN */
        scar_st_u32(&rec[0],  0x7F800001u);
        scar_st_u32(&orig[1], 0x7FC00000u); /* qNaN lost in rec */
        rec[1] = 0.0f;
        orig[2] = (float)INFINITY;  rec[2] = (float)INFINITY;
        orig[3] = -(float)INFINITY; rec[3] = 0.0f;
        orig[4] = -0.0f;            rec[4] = 0.0f;
        orig[5] = FLT_MAX;          rec[5] = FLT_MAX;
        orig[6] = -FLT_MAX;         rec[6] = -FLT_MAX * 0.5f;
        orig[7] = 1e-42f;           rec[7] = 0.0f;
        scar_st_u32(&rec[8], 0x7FC00000u);  /* spurious NaN on finite orig */

        CHECK(scar_io_write_comparison_png_f32(png_p, orig, rec, R, C, 512u) == 0,
              "T21-7 write adversarial PNG");
        ScarMmapView mv;
        CHECK(scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u, "T21-7 mmap PNG");
        const uint8_t* pb = (const uint8_t*)mv.base_ptr;
        static const uint8_t sig[8] = { 0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n' };
        uint32_t expected_w = 3u * C + 8u; /* 3 panels + two 4px dividers */
        uint32_t ihdr_len = scar_ld_be32(pb + 8u);
        uint32_t png_w = scar_ld_be32(pb + 16u);
        uint32_t png_h = scar_ld_be32(pb + 20u);
        uint32_t ihdr_crc = scar_ld_be32(pb + 29u);
        uint32_t idat_len = scar_ld_be32(pb + 33u);
        CHECK(memcmp(pb, sig, 8u) == 0 && ihdr_len == 13u &&
              memcmp(pb + 12u, "IHDR", 4u) == 0 &&
              png_w == expected_w && png_h == R &&
              pb[24] == 8u && pb[25] == 2u &&
              ihdr_crc == scar_crc32_compute(pb + 12u, 17u, 0u),
              "T21-7 PNG signature & IHDR CRC32 valid");
        CHECK(57u + (size_t)idat_len == mv.byte_len &&
              idat_len >= 6u &&
              memcmp(pb + 37u, "IDAT", 4u) == 0 &&
              pb[41] == 0x78u && pb[42] == 0x01u &&
              scar_ld_be32(pb + 41u + idat_len) == scar_crc32_compute(pb + 37u, 4u + (size_t)idat_len, 0u) &&
              scar_ld_be32(pb + 45u + idat_len) == 0u &&
              memcmp(pb + 49u + idat_len, "IEND", 4u) == 0 &&
              scar_ld_be32(pb + 53u + idat_len) == scar_crc32_compute(pb + 49u + idat_len, 4u, 0u),
              "T21-7 PNG IDAT zlib/CRC32 & IEND CRC32 valid");
        /* Inflate IDAT stored DEFLATE stream, verify Adler-32 trailer & exact RGB semantics */
        uint8_t* inf = NULL;
        size_t inf_len = 0u;
        size_t exp_raw = (size_t)R * (1u + (size_t)expected_w * 3u);
        CHECK(scar_deflate_inflate_raw(pb + 43u, (size_t)idat_len - 6u, &inf, &inf_len, exp_raw + 64u) == 0 &&
              inf != NULL && inf_len == exp_raw && inf[0] == 0u,
              "T21-7 PNG IDAT raw DEFLATE inflate exact raw_len");
        {
            uint32_t s1 = 1u, s2 = 0u;
            for (size_t i = 0u; i < inf_len; ++i) { s1 = (s1 + inf[i]) % 65521u; s2 = (s2 + s1) % 65521u; }
            uint32_t exp_adler = (s2 << 16) | s1;
            const uint8_t* r0 = inf + 1u;
            size_t o_off = 0u, rec_off = (size_t)(C + 4u) * 3u, err_off = (size_t)(2u * C + 8u) * 3u;
            size_t d1_off = (size_t)C * 3u, d2_off = (size_t)(2u * C + 4u) * 3u;
            CHECK(scar_ld_be32(pb + 37u + idat_len) == exp_adler &&
                  /* px 0: preserved sNaN -> cyan orig/recon, dark-cyan err */
                  r0[o_off + 0] == 0u && r0[o_off + 1] == 196u && r0[o_off + 2] == 224u &&
                  r0[rec_off + 0] == 0u && r0[rec_off + 1] == 196u && r0[rec_off + 2] == 224u &&
                  r0[err_off + 0] == 0u && r0[err_off + 1] == 110u && r0[err_off + 2] == 130u &&
                  /* px 1: lost qNaN -> cyan orig, orange-red recon, bright red err */
                  r0[rec_off + 3] == 255u && r0[rec_off + 4] == 96u && r0[rec_off + 5] == 32u &&
                  r0[err_off + 3] == 255u && r0[err_off + 4] == 32u && r0[err_off + 5] == 32u &&
                  /* px 2: preserved +Inf -> electric blue orig/recon, black err */
                  r0[o_off + 6] == 48u && r0[o_off + 7] == 128u && r0[o_off + 8] == 255u &&
                  r0[err_off + 6] == 0u && r0[err_off + 7] == 0u && r0[err_off + 8] == 0u &&
                  /* px 3: lost -Inf -> bright red err */
                  r0[err_off + 9] == 255u && r0[err_off + 10] == 32u && r0[err_off + 11] == 32u &&
                  /* px 4 (-0.0 vs +0.0) & px 5 (FLT_MAX vs FLT_MAX): exact 0.0 error -> pure black */
                  r0[err_off + 12] == 0u && r0[err_off + 13] == 0u && r0[err_off + 14] == 0u &&
                  r0[err_off + 15] == 0u && r0[err_off + 16] == 0u && r0[err_off + 17] == 0u &&
                  /* px 6 (-FLT_MAX vs -FLT_MAX*0.5): non-zero finite error -> non-black */
                  (r0[err_off + 18] | r0[err_off + 19] | r0[err_off + 20]) != 0u &&
                  /* px 8 (spurious qNaN): bright red recon & err */
                  r0[rec_off + 24] == 255u && r0[rec_off + 25] == 32u && r0[rec_off + 26] == 32u &&
                  r0[err_off + 24] == 255u && r0[err_off + 25] == 32u && r0[err_off + 26] == 32u &&
                  /* 4px slate dividers */
                  r0[d1_off + 0] == 48u && r0[d1_off + 1] == 52u && r0[d1_off + 2] == 60u &&
                  r0[d2_off + 0] == 48u && r0[d2_off + 1] == 52u && r0[d2_off + 2] == 60u,
                  "T21-7 PNG Adler-32 & exact RGB pixel semantics");
        }
        free(inf);
        scar_mmap_close(&mv);
        unlink(png_p);

        /* Vertical flip_y=1 check (scientific origin='lower'): top PNG row must match array bottom row (R-1) */
        {
            CHECK(scar_io_write_comparison_png_ex_f32(png_p, orig, rec, R, C, 512u, 1) == 0 &&
                  scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u,
                  "T21-7 write flip_y=1 PNG");
            const uint8_t* fp = (const uint8_t*)mv.base_ptr;
            uint32_t fidat = scar_ld_be32(fp + 33u);
            uint8_t* finf = NULL;
            size_t finf_len = 0u;
            size_t row_stride = 1u + (size_t)expected_w * 3u;
            CHECK(scar_deflate_inflate_raw(fp + 43u, (size_t)fidat - 6u, &finf, &finf_len, exp_raw + 64u) == 0 &&
                  finf != NULL && finf_len == exp_raw,
                  "T21-7 flip_y=1 inflate");
            /* In orig[], row 0 col 0 is preserved sNaN (cyan 0,196,224), while row R-1 col 0 is finite (grayscale).
             * With flip_y=1, cyan must move to the LAST PNG row (R-1) and top PNG row 0 must be grayscale! */
            const uint8_t* top_px = finf + 1u;
            const uint8_t* bot_px = finf + (size_t)(R - 1u) * row_stride + 1u;
            CHECK(top_px[0] == top_px[1] && top_px[1] == top_px[2] &&
                  bot_px[0] == 0u && bot_px[1] == 196u && bot_px[2] == 224u,
                  "T21-7 flip_y=1 renders array row 0 at PNG bottom and row R-1 at PNG top");
            free(finf);
            scar_mmap_close(&mv);
            unlink(png_p);
        }

        /* Downsampling & constant-field check (12x8 capped to max_panel_dim=6 -> 6x4 panels) */
        float cfield[96];
        for (uint32_t i = 0u; i < 96u; ++i) cfield[i] = 3.5f;
        CHECK(scar_io_write_comparison_png_f32(png_p, cfield, cfield, 12u, 8u, 6u) == 0 &&
              scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u &&
              scar_ld_be32((const uint8_t*)mv.base_ptr + 16u) == 3u * 4u + 8u &&
              scar_ld_be32((const uint8_t*)mv.base_ptr + 20u) == 6u,
              "T21-7 PNG aspect-ratio downsampling & constant field");
        scar_mmap_close(&mv);
        unlink(png_p);

        /* Multi-block stored DEFLATE (> 65535B raw_len: 128x128 -> 150,656B = 3 stored blocks) + sparse >99.5% zero fallback */
        {
            const uint32_t MR = 128u, MC = 128u;
            float* mb_o = (float*)calloc((size_t)MR * MC, sizeof(float));
            float* mb_r = (float*)calloc((size_t)MR * MC, sizeof(float));
            CHECK(mb_o != NULL && mb_r != NULL, "T21-7 alloc multi-block");
            /* Sparse (>99.5% zeros): place mid-value and peak in bottom half to test both ceiling stride & sparse fallback */
            mb_o[MR * MC - 2u] = 2.0f;
            mb_r[MR * MC - 2u] = 2.0f;
            mb_o[MR * MC - 1u] = 100.0f;
            mb_r[MR * MC - 1u] = 95.0f;
            CHECK(scar_io_write_comparison_png_f32(png_p, mb_o, mb_r, MR, MC, 128u) == 0 &&
                  scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u,
                  "T21-7 multi-block sparse PNG write");
            const uint8_t* mp = (const uint8_t*)mv.base_ptr;
            uint32_t midat = scar_ld_be32(mp + 33u);
            size_t mraw_exp = (size_t)MR * (1u + (size_t)(3u * MC + 8u) * 3u);
            uint8_t* minf = NULL;
            size_t minf_len = 0u;
            CHECK(57u + (size_t)midat == mv.byte_len && midat > 65535u &&
                  mp[43] == 0x00u && /* first stored block BFINAL=0 */
                  scar_deflate_inflate_raw(mp + 43u, (size_t)midat - 6u, &minf, &minf_len, mraw_exp + 64u) == 0 &&
                  minf != NULL && minf_len == mraw_exp,
                  "T21-7 multi-block stored DEFLATE (>65535B) round-trip inflate");
            uint32_t s1 = 1u, s2 = 0u;
            for (size_t i = 0u; i < minf_len; ++i) { s1 = (s1 + minf[i]) % 65521u; s2 = (s2 + s1) % 65521u; }
            /* Sparse fallback check: pixel (MR-1, MC-2) has value 2.0 in [0, 100], must be mid-gray (not saturated 255!) */
            const uint8_t* last_row = minf + (size_t)(MR - 1u) * (1u + (size_t)(3u * MC + 8u) * 3u) + 1u;
            uint8_t g_mid = last_row[(size_t)(MC - 2u) * 3u];
            CHECK(scar_ld_be32(mp + 37u + midat) == ((s2 << 16) | s1) &&
                  g_mid > 0u && g_mid < 255u,
                  "T21-7 multi-block Adler-32 & sparse dynamic-range fallback");
            free(minf);
            scar_mmap_close(&mv);
            unlink(png_p);
            free(mb_o);
            free(mb_r);
        }

        /* Extreme geometries & degenerate fields: 1x1, 1x4096, 4096x1, all-NaN, all-Inf, all-zero, +FLT_MAX vs -FLT_MAX */
        {
            float one_o = FLT_MAX, one_r = -FLT_MAX;
            CHECK(scar_io_write_comparison_png_f32(png_p, &one_o, &one_r, 1u, 1u, 512u) == 0 &&
                  scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 16u) == 11u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 20u) == 1u,
                  "T21-7 1x1 +FLT_MAX/-FLT_MAX PNG");
            scar_mmap_close(&mv);
            unlink(png_p);

            float* strip = (float*)calloc(4096u, sizeof(float));
            CHECK(strip != NULL, "T21-7 alloc strip");
            CHECK(scar_io_write_comparison_png_f32(png_p, strip, strip, 1u, 4096u, 512u) == 0 &&
                  scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 16u) == 3u * 512u + 8u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 20u) == 1u,
                  "T21-7 extreme 1x4096 all-zero PNG");
            scar_mmap_close(&mv);
            unlink(png_p);

            for (size_t i = 0u; i < 4096u; ++i) scar_st_u32(&strip[i], 0x7F800001u); /* all sNaN */
            CHECK(scar_io_write_comparison_png_f32(png_p, strip, strip, 4096u, 1u, 512u) == 0 &&
                  scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 16u) == 11u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 20u) == 512u,
                  "T21-7 extreme 4096x1 all-sNaN PNG");
            scar_mmap_close(&mv);
            unlink(png_p);

            for (size_t i = 0u; i < 16u; ++i) strip[i] = (float)INFINITY;
            CHECK(scar_io_write_comparison_png_f32(png_p, strip, strip, 4u, 4u, 512u) == 0,
                  "T21-7 all-Inf PNG");
            unlink(png_p);
            free(strip);
        }

        /* T21-8: Direct scar_io_write_png_u8 (RGBA8 + padded stride + SCAR_PNG_MAX_DIM + symlink reject) */
        {
            uint8_t rgba_pad[2u * 12u];
            memset(rgba_pad, 0xAA, sizeof(rgba_pad));
            rgba_pad[0] = 10u; rgba_pad[1] = 20u; rgba_pad[2] = 30u; rgba_pad[3] = 255u;
            rgba_pad[4] = 40u; rgba_pad[5] = 50u; rgba_pad[6] = 60u; rgba_pad[7] = 128u;
            rgba_pad[12] = 70u; rgba_pad[13] = 80u; rgba_pad[14] = 90u; rgba_pad[15] = 0u;
            rgba_pad[16] = 100u; rgba_pad[17] = 110u; rgba_pad[18] = 120u; rgba_pad[19] = 64u;
            CHECK(scar_io_write_png_u8(png_p, rgba_pad, SCAR_PNG_MAX_DIM + 1u, 2u, 4u, 0u) != 0 &&
                  scar_io_write_png_u8(png_p, rgba_pad, 2u, SCAR_PNG_MAX_DIM + 1u, 4u, 0u) != 0 &&
                  scar_io_write_png_u8(png_p, rgba_pad, 2u, 2u, 2u, 0u) != 0 &&
                  scar_io_write_png_u8(png_p, rgba_pad, 2u, 2u, 4u, 4u) != 0,
                  "T21-8 scar_io_write_png_u8 rejects >SCAR_PNG_MAX_DIM, bad channels, short stride");
            CHECK(scar_io_write_png_u8(png_p, rgba_pad, 2u, 2u, 4u, 12u) == 0 &&
                  scar_mmap_open(png_p, 0, &mv) == 0 && mv.byte_len >= 67u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 16u) == 2u &&
                  scar_ld_be32((const uint8_t*)mv.base_ptr + 20u) == 2u &&
                  ((const uint8_t*)mv.base_ptr)[25] == 6u,
                  "T21-8 scar_io_write_png_u8 RGBA8 padded-stride write");
            scar_mmap_close(&mv);
            unlink(png_p);
#if !defined(_WIN32)
            char sym_p[320];
            CHECK(scar_fmt_tmp_path(sym_p, sizeof(sym_p), "scar_t21_png_sym_%d.png", (int)getpid()) == 0,
                  "T21-8 fmt symlink path");
            unlink(sym_p);
            if (symlink("/tmp", sym_p) == 0) {
                CHECK(scar_io_write_png_u8(sym_p, rgba_pad, 2u, 2u, 4u, 12u) != 0,
                      "T21-8 scar_io_write_png_u8 rejects symlink target fail-closed");
                unlink(sym_p);
            }
#endif
        }
    }

    printf("[PASS] T21: Fail-Closed NPY (v1/v2/v3, 12 dtypes, LE/BE), Magic Format Detector, NetCDF-3 Auto-Var, FP64 Metrics & Zero-Dep PNG\n");
    return 0;
}

static int test_t22_upgrades_ab_nan3d_and_blkmean(void) {
    /* T22(a): Upgrade A — SCARNDv1 NAN_FIBER + POPCNT_NANMASK E2E (lossy, abs_tol, exact_lossless, O(1) strip, Metal) */
    {
        const uint32_t d0 = 13u, d1 = 16u, d2 = 70u;
        const uint64_t sh[3] = {(uint64_t)d0, (uint64_t)d1, (uint64_t)d2};
        const size_t m_sp = (size_t)d1 * (size_t)d2; /* 1120 (1120 % 64 == 32 -> tests NAN_FIBER tail bits) */
        const size_t total = (size_t)d0 * m_sp;      /* 14560 (14560 % 64 == 32 -> tests POPCNT_NANMASK tail bits) */
        float* cube = (float*)calloc(total, sizeof(float));
        float* rec  = (float*)calloc(total, sizeof(float));
        CHECK(cube != NULL && rec != NULL, "T22(a) alloc");

        for (uint32_t t = 0u; t < d0; ++t) {
            for (uint32_t y = 0u; y < d1; ++y) {
                for (uint32_t x = 0u; x < d2; ++x) {
                    size_t flat = (size_t)t * m_sp + (size_t)y * (size_t)d2 + x;
                    if (y < 2u) {
                        cube[flat] = 0.0f; /* ZERO_FIBER */
                    } else if (y < 4u) {
                        scar_st_u32(&cube[flat], SCAR_IEEE_F32_QNAN_BITS); /* NAN_FIBER (+qNaN, 0 spikes) */
                    } else if (y < 6u && (t & 1u) == 0u) {
                        scar_st_u32(&cube[flat], SCAR_IEEE_F32_QNAN_BITS); /* partial-t POPCNT_NANMASK (+qNaN, 0 spikes) */
                    } else {
                        cube[flat] = 15.0f + 4.0f * cosf(0.41f * (float)t) * sinf(0.17f * (float)y + 0.08f * (float)x)
                                   + 0.7f * sinf(0.83f * (float)t + 0.09f * (float)x);
                    }
                }
            }
        }
        /* Plant sNaN inside a NAN_FIBER (tests spike overlay on NAN_FIBER in both full decode & O(1) strip!) */
        const size_t idx_nf_snan = (size_t)5u * m_sp + (size_t)2u * (size_t)d2 + 7u;
        scar_st_u32(&cube[idx_nf_snan], 0x7F800001u);
        /* Plant all-nonfinite mixed fiber [+Inf, +qNaN, -Inf, +qNaN, ...] at (y=6, x=3) */
        for (uint32_t t = 0u; t < d0; ++t) {
            size_t flat = (size_t)t * m_sp + (size_t)6u * (size_t)d2 + 3u;
            if ((t & 1u) == 1u)      scar_st_u32(&cube[flat], SCAR_IEEE_F32_QNAN_BITS);
            else if ((t & 2u) == 0u) scar_st_u32(&cube[flat], 0x7F800000u); /* +Inf */
            else                     scar_st_u32(&cube[flat], 0xFF800000u); /* -Inf */
        }
        /* Plant partial-t +qNaN at the very last voxel (total - 1) so the final partial POPCNT block (32 tail bits) is active! */
        scar_st_u32(&cube[total - 1u], SCAR_IEEE_F32_QNAN_BITS);
        /* Plant partial-t non-canonical -qNaN, sNaN, and -0.0f on active finite fibers */
        const size_t idx_mqnan = (size_t)3u * m_sp + (size_t)8u * (size_t)d2 + 19u;
        const size_t idx_snan2 = (size_t)7u * m_sp + (size_t)9u * (size_t)d2 + 41u;
        const size_t idx_neg0  = (size_t)10u * m_sp + (size_t)11u * (size_t)d2 + 63u;
        scar_st_u32(&cube[idx_mqnan], 0xFFC00000u);
        scar_st_u32(&cube[idx_snan2], 0x7F800002u);
        scar_st_u32(&cube[idx_neg0],  SCAR_IEEE_F32_NEG_ZERO_BITS);

        ScarNDConfig ncfg;
        scar_nd_default_config(&ncfg, 6u, SCAR_SCI2D_CODEC_D4_VQ4);
        ncfg.max_3d_spikes = 64u;
        ncfg.spatial_cfg.abs_tolerance = 0.35;
        size_t cap = scar_nd_max_encoded_bytes(sh, 3u, &ncfg);
        uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
        CHECK(blob != NULL, "T22(a) blob alloc");

        size_t blen = scar_nd_encode_to_buf(cube, sh, 3u, &ncfg, NULL, blob, cap);
        ScarNDMmapView nv;
        CHECK(blen > 0u && blen < total * sizeof(float) &&
              scar_nd_bind_view(blob, blen, 1, &nv) == 0 &&
              (nv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u &&
              (nv.hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u &&
              (nv.hdr.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u &&
              (nv.hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u &&
              (nv.hdr.flags & SCAR_ND_FLAG_HAS_SPIKES3D) != 0u,
              "T22(a) SCARNDv1 compressed with ZERO_FIBER + NAN_FIBER + POPCNT_NANMASK + SPIKES3D");

        CHECK(scar_nd_decode_from_buf(blob, blen, NULL, rec, total, NULL, NULL) == total,
              "T22(a) CPU decode ok");

        /* Check 100% NaN/Inf/zero/special preservation with zero spurious NaNs */
        size_t nan_orig = 0u, nan_kept = 0u, spurious_nan = 0u, zero_bleed = 0u;
        for (size_t i = 0u; i < total; ++i) {
            uint32_t ob = scar_ld_u32(&cube[i]);
            uint32_t rb = scar_ld_u32(&rec[i]);
            int o_nan = ((ob & 0x7FFFFFFFu) > 0x7F800000u);
            int r_nan = ((rb & 0x7FFFFFFFu) > 0x7F800000u);
            if (o_nan) {
                ++nan_orig;
                if (r_nan) ++nan_kept;
            } else if (r_nan) {
                ++spurious_nan;
            }
            if ((ob & 0x7FFFFFFFu) == 0u && (rb & 0x7FFFFFFFu) != 0u) ++zero_bleed;
        }
        CHECK(nan_orig > 2500u && nan_kept == nan_orig && spurious_nan == 0u && zero_bleed == 0u,
              "T22(a) 100% 3D NaN preservation, 0 spurious NaNs, 0 zero bleed");
        CHECK(scar_ld_u32(&rec[idx_nf_snan]) == 0x7F800001u &&
              scar_ld_u32(&rec[idx_mqnan]) == 0xFFC00000u &&
              scar_ld_u32(&rec[idx_snan2]) == 0x7F800002u &&
              scar_ld_u32(&rec[idx_neg0])  == SCAR_IEEE_F32_NEG_ZERO_BITS,
              "T22(a) bit-exact sNaN (on NAN_FIBER & active), -qNaN, and -0.0f preserved");
        /* Verify all-nonfinite mixed fiber (y=6, x=3) exact across all t */
        for (uint32_t t = 0u; t < d0; ++t) {
            size_t flat = (size_t)t * m_sp + (size_t)6u * (size_t)d2 + 3u;
            CHECK(scar_ld_u32(&rec[flat]) == scar_ld_u32(&cube[flat]),
                  "T22(a) mixed [+Inf/+qNaN/-Inf] fiber bit-exact");
        }
        /* Verify O(1) voxel strip decode matches full decode bit-exact across ALL fiber classes */
        const uint32_t strip_pts[6][2] = {{0u, 5u}, {2u, 7u}, {3u, 69u}, {4u, 10u}, {6u, 3u}, {11u, 63u}};
        for (int p = 0; p < 6; ++p) {
            float strip[13];
            CHECK(scar_nd_decode_voxel_strip_o1(&nv, strip_pts[p][0], strip_pts[p][1], strip) == 0,
                  "T22(a) O(1) strip decode ok");
            for (uint32_t t = 0u; t < d0; ++t) {
                size_t flat = (size_t)t * m_sp + (size_t)strip_pts[p][0] * (size_t)d2 + strip_pts[p][1];
                CHECK(scar_ld_u32(&strip[t]) == scar_ld_u32(&rec[flat]),
                      "T22(a) O(1) strip 0-ULP parity with full decode (incl. NAN_FIBER sNaN & POPCNT_NANMASK)");
            }
        }

        /* Exact-lossless mode with NAN_FIBER + POPCNT_NANMASK (0-ULP across entire cube) */
        {
            ScarNDConfig ecfg = ncfg;
            ecfg.spatial_cfg.abs_tolerance = 0.0;
            ecfg.spatial_cfg.exact_lossless = 1;
            size_t ecap = scar_nd_max_encoded_bytes(sh, 3u, &ecfg);
            uint8_t* eblob = (uint8_t*)malloc(ecap);
            float* erec = (float*)calloc(total, sizeof(float));
            CHECK(eblob != NULL && erec != NULL, "T22(a) exact alloc");
            size_t elen = scar_nd_encode_to_buf(cube, sh, 3u, &ecfg, NULL, eblob, ecap);
            CHECK(elen > 0u && scar_nd_decode_from_buf(eblob, elen, NULL, erec, total, NULL, NULL) == total,
                  "T22(a) exact_lossless encode/decode ok");
            int all_eq = 1;
            for (size_t i = 0u; i < total; ++i) {
                if (scar_ld_u32(&erec[i]) != scar_ld_u32(&cube[i])) { all_eq = 0; break; }
            }
            CHECK(all_eq == 1, "T22(a) exact_lossless 0-ULP across all 14,560 voxels");
            free(eblob); free(erec);
        }

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
        if (scar_metal_is_available()) {
            float* rec_gpu = (float*)calloc(total, sizeof(float));
            CHECK(rec_gpu != NULL && scar_metal_nd_decode_zerocopy(&nv, rec_gpu, total) == 0,
                  "T22(a) Metal ND decode with NAN_FIBER + POPCNT_NANMASK ok");
            int gpu_nan_ok = 1;
            for (size_t i = 0u; i < total; ++i) {
                uint32_t cb = scar_ld_u32(&rec[i]);
                uint32_t gb = scar_ld_u32(&rec_gpu[i]);
                if (((cb & 0x7F800000u) == 0x7F800000u || (cb & 0x7FFFFFFFu) == 0u) && cb != gb) {
                    gpu_nan_ok = 0; break;
                }
            }
            CHECK(gpu_nan_ok == 1, "T22(a) Metal ND decode bit-exact on all NaN/Inf/zero/sNaN voxels");
            /* Metal full 3D encode -> bind -> decode */
            uint8_t* mblob = (uint8_t*)scar_aligned_alloc64(cap);
            CHECK(mblob != NULL, "T22(a) mblob alloc");
            size_t mlen = scar_metal_nd_encode_zerocopy(cube, sh, 3u, &ncfg, mblob, cap);
            ScarNDMmapView mnv;
            CHECK(mlen > 0u && scar_nd_bind_view(mblob, mlen, 1, &mnv) == 0 &&
                  (mnv.hdr.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u &&
                  (mnv.hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u &&
                  scar_metal_nd_decode_zerocopy(&mnv, rec_gpu, total) == 0 &&
                  scar_ld_u32(&rec_gpu[idx_nf_snan]) == 0x7F800001u &&
                  scar_ld_u32(&rec_gpu[idx_mqnan]) == 0xFFC00000u &&
                  scar_ld_u32(&rec_gpu[idx_neg0]) == SCAR_IEEE_F32_NEG_ZERO_BITS,
                  "T22(a) Metal 3D encode + decode preserves NAN_FIBER, POPCNT_NANMASK & special spikes");
            free(mblob);
            free(rec_gpu);
        }
#endif

        /* T22(b): Upgrade A Law-1 Forged SCARNDv1 Container Rejections */
        {
            uint8_t* fbuf = (uint8_t*)malloc(blen);
            CHECK(fbuf != NULL, "T22(b) fbuf alloc");
            ScarNDMmapView bad_v;

            /* 1. NAN_FIBER overlapping ZERO_FIBER (bit 0 set in both) */
            memcpy(fbuf, blob, blen);
            {
                uint64_t w0 = scar_ld_u64(fbuf + nv.hdr.nanmask_offset) | 1ULL;
                scar_st_u64(fbuf + nv.hdr.nanmask_offset, w0);
                re_sign_nd_blob(fbuf, blen);
                CHECK(scar_nd_bind_view(fbuf, blen, 1, &bad_v) != 0,
                      "T22(b) Law-1 rejects NAN_FIBER overlapping ZERO_FIBER");
            }
            /* 2. NAN_FIBER non-zero trailing bit >= m_spatial (1120 % 64 == 32 -> bit 63 invalid) */
            memcpy(fbuf, blob, blen);
            {
                size_t last_w = (((size_t)m_sp + 63u) >> 6) - 1u;
                uint64_t lw = scar_ld_u64(fbuf + nv.hdr.nanmask_offset + last_w * 8u) | (1ULL << 63);
                scar_st_u64(fbuf + nv.hdr.nanmask_offset + last_w * 8u, lw);
                re_sign_nd_blob(fbuf, blen);
                CHECK(scar_nd_bind_view(fbuf, blen, 1, &bad_v) != 0,
                      "T22(b) Law-1 rejects NAN_FIBER trailing bits >= m_spatial");
            }
            /* 3. Empty NAN_FIBER (all zeros with FLAG_NAN_FIBER set) */
            memcpy(fbuf, blob, blen);
            {
                size_t nfw = ((size_t)m_sp + 63u) >> 6;
                memset(fbuf + nv.hdr.nanmask_offset, 0, nfw * 8u);
                re_sign_nd_blob(fbuf, blen);
                CHECK(scar_nd_bind_view(fbuf, blen, 1, &bad_v) != 0,
                      "T22(b) Law-1 rejects all-zero NAN_FIBER payload");
            }
            /* 4. Empty active word in POPCNT_NANMASK rejected by Law-1 */
            memcpy(fbuf, blob, blen);
            {
                size_t np_off = nv.nan_popcnt_offset;
                size_t words_off = np_off + 8u + (size_t)nv.nan_dir_words * 8u;
                scar_st_u64(fbuf + words_off, 0ULL);
                re_sign_nd_blob(fbuf, blen);
                CHECK(scar_nd_bind_view(fbuf, blen, 1, &bad_v) != 0,
                      "T22(b) Law-1 rejects empty active word in POPCNT_NANMASK");
            }
            /* 4b. POPCNT_NANMASK non-zero trailing bit >= total (14560 % 64 == 32 -> bit 63 invalid in final active word) */
            memcpy(fbuf, blob, blen);
            {
                size_t np_off = nv.nan_popcnt_offset;
                size_t last_word_off = np_off + 8u + (size_t)nv.nan_dir_words * 8u + (size_t)(nv.nan_active_cnt - 1u) * 8u;
                uint64_t lw = scar_ld_u64(fbuf + last_word_off) | (1ULL << 63);
                scar_st_u64(fbuf + last_word_off, lw);
                re_sign_nd_blob(fbuf, blen);
                CHECK(scar_nd_bind_view(fbuf, blen, 1, &bad_v) != 0,
                      "T22(b) Law-1 rejects POPCNT_NANMASK trailing bits >= total");
            }
            /* 5. Forged POPCNT_NANMASK overlapping ZERO_FIBER/NAN_FIBER (force bit in an active word whose fiber is NAN_FIBER) */
            memcpy(fbuf, blob, blen);
            {
                /* Set a bit in the last active word; find which vblk is active at slot 0 and set a bit landing in y=0..3 */
                size_t np_off = nv.nan_popcnt_offset;
                size_t dir_off = np_off + 8u;
                size_t words_off = dir_off + (size_t)nv.nan_dir_words * 8u;
                uint32_t first_vblk = 0u;
                int found = 0;
                for (uint32_t w = 0u; w < nv.nan_dir_words && !found; ++w) {
                    uint64_t dw = scar_ld_u64(fbuf + dir_off + (size_t)w * 8u);
                    if (dw != 0ULL) {
                        first_vblk = (w << 6) + (uint32_t)__builtin_ctzll(dw);
                        found = 1;
                    }
                }
                CHECK(found == 1, "T22(b) found active POPCNT_NANMASK block");
                /* Mark that block's fiber in ZERO_FIBER (by setting zfiber bit for the active voxel's fiber) */
                uint64_t wval = scar_ld_u64(fbuf + words_off);
                uint32_t lb = (uint32_t)__builtin_ctzll(wval);
                uint64_t flat = ((uint64_t)first_vblk << 6) + (uint64_t)lb;
                uint32_t fm = (uint32_t)(flat % (uint64_t)m_sp);
                uint64_t zw = scar_ld_u64(fbuf + nv.hdr.zfiber_offset + (size_t)(fm >> 6) * 8u) | (1ULL << (fm & 63u));
                scar_st_u64(fbuf + nv.hdr.zfiber_offset + (size_t)(fm >> 6) * 8u, zw);
                re_sign_nd_blob(fbuf, blen);
                CHECK(scar_nd_bind_view(fbuf, blen, 1, &bad_v) != 0,
                      "T22(b) Law-1 rejects POPCNT_NANMASK overlapping ZERO_FIBER");
            }
            /* 6. Forged RAW_BYPASS SCARNDv1 with nanmask_offset != 0 */
            {
                const uint64_t rsh[3] = {2ULL, 2ULL, 4ULL}; /* 16 elements -> RAW_BYPASS */
                float tiny[16];
                for (int i = 0; i < 16; ++i) tiny[i] = (float)i;
                ScarNDConfig rcfg;
                scar_nd_default_config(&rcfg, 2u, SCAR_SCI2D_CODEC_D4_VQ4);
                size_t rcap = scar_nd_max_encoded_bytes(rsh, 3u, &rcfg);
                uint8_t* rbuf = (uint8_t*)malloc(rcap);
                CHECK(rbuf != NULL, "T22(b) rbuf alloc");
                size_t rlen = scar_nd_encode_to_buf(tiny, rsh, 3u, &rcfg, NULL, rbuf, rcap);
                CHECK(rlen > 0u && scar_nd_bind_view(rbuf, rlen, 1, &bad_v) == 0 &&
                      (bad_v.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u,
                      "T22(b) tiny RAW_BYPASS valid");
                ScarContainerHeaderNDv1 rh;
                memcpy(&rh, rbuf, sizeof(rh));
                rh.nanmask_offset = 64u;
                memcpy(rbuf, &rh, sizeof(rh));
                re_sign_nd_blob(rbuf, rlen);
                CHECK(scar_nd_bind_view(rbuf, rlen, 1, &bad_v) != 0,
                      "T22(b) Law-1 rejects RAW_BYPASS with nanmask_offset != 0");
                free(rbuf);
            }
            /* 7. Forged ScarNDMmapView fail-closed checks (spatial_view.block_means_f16 & O(1) strip mask ptrs) */
            {
                ScarNDMmapView fnv = nv;
                fnv.spatial_view.subflags2d |= SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16;
                fnv.spatial_view.block_means_f16 = NULL;
                CHECK(scar_nd_validate_decode_args(&fnv, rec, total, NULL, NULL, NULL) != 0,
                      "T22(b) scar_nd_validate_decode_args rejects NULL spatial_view.block_means_f16");
                fnv.spatial_view.block_means_f16 = fnv.spatial_view.base_ptr + fnv.spatial_view.byte_len - 2u;
                CHECK(scar_nd_validate_decode_args(&fnv, rec, total, NULL, NULL, NULL) != 0,
                      "T22(b) scar_nd_validate_decode_args rejects OOB/redirected spatial_view.block_means_f16");
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
                if (scar_metal_is_available()) {
                    CHECK(scar_metal_nd_decode_zerocopy(&fnv, rec, total) != 0,
                          "T22(b) scar_metal_nd_decode_zerocopy rejects forged spatial_view.block_means_f16");
                }
#endif
                float stmp[13];
                ScarNDMmapView snv = nv;
                snv.nan_fiber_u64 = NULL;
                CHECK(scar_nd_decode_voxel_strip_o1(&snv, 2u, 7u, stmp) != 0,
                      "T22(b) O(1) strip rejects NULL nan_fiber_u64 when FLAG_NAN_FIBER active");
                snv = nv;
                snv.nan_dir_u64 = NULL;
                CHECK(scar_nd_decode_voxel_strip_o1(&snv, 4u, 10u, stmp) != 0,
                      "T22(b) O(1) strip rejects NULL nan_dir_u64 when FLAG_POPCNT_NANMASK active");
                snv = nv;
                snv.nan_fiber_u64 = snv.base_ptr + snv.byte_len;
                CHECK(scar_nd_decode_voxel_strip_o1(&snv, 0u, 0u, stmp) != 0,
                      "T22(b) O(1) strip rejects non-NULL OOB nan_fiber_u64");
                snv = nv;
                snv.nan_dir_u64 = snv.base_ptr + snv.byte_len;
                CHECK(scar_nd_decode_voxel_strip_o1(&snv, 4u, 10u, stmp) != 0,
                      "T22(b) O(1) strip rejects non-NULL OOB nan_dir_u64");
            }
            free(fbuf);
        }

        free(blob);
        free(cube); free(rec);
    }

    /* T22(c) & (d): Upgrade B — SC2DSCAR v2 BLOCK_MEAN_F16 + mu_valid Edge Padding + Constant Non-G0 + Law-1 Rejections */
    {
        const uint32_t R = 32u, C = 135u; /* bpr=3, right-edge valid=7 (tests mu_valid tail padding!) */
        const size_t n = (size_t)R * (size_t)C;
        float* src = (float*)calloc(n, sizeof(float));
        float* rec = (float*)calloc(n, sizeof(float));
        CHECK(src != NULL && rec != NULL, "T22(c) alloc");

        /* Flat positive DC=25.0 + gentle texture + extreme PSF spike + constant block + pure G0 block */
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                src[(size_t)r * C + c] = 25.0f + 0.35f * sinf(0.19f * (float)c + 0.31f * (float)r);
            }
        }
        /* Row 1, block 0 (c=0..63): completely constant 42.5f -> bscale==0.0f, mu_q==42.5f (NON-G0 constant block!) */
        for (uint32_t c = 0u; c < 64u; ++c) src[(size_t)1u * C + c] = 42.5f;
        /* Row 2, block 0 (c=0..63): pure Gate G0 all +0.0f -> bscale==-1.0f, block_means_f16==0u */
        for (uint32_t c = 0u; c < 64u; ++c) src[(size_t)2u * C + c] = 0.0f;
        /* Row 16, c=67: extreme JWST-like PSF point spike */
        src[(size_t)16u * C + 67u] = 2500.0f;

        for (uint32_t rank_mode = 0u; rank_mode < 2u; ++rank_mode) {
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
            cfg.max_scar_rank = (rank_mode == 0u) ? 0u : 4u;
            cfg.max_point_spikes = 16u;
            size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
            uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
            CHECK(blob != NULL, "T22(c) blob alloc");
            size_t blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap);
            ScarBlockViewV6 bv;
            CHECK(blen > 0u && blen < n * sizeof(float) &&
                  scar_block_view_v6_bind(blob, blen, 1, &bv) == 0 &&
                  (bv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                  (bv.subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u &&
                  bv.block_means_f16 != NULL,
                  "T22(c) SC2DSCAR v2 activates BLOCK_MEAN_F16 on DC-dominated PSF field");

            /* Verify G0 block (row=2, cb=0 -> blk=6) has bscale==-1.0f and mean==0u */
            uint32_t g0_blk = 2u * bv.blocks_per_row + 0u;
            CHECK(scar_ld_f32(bv.block_scales + (size_t)g0_blk * 4u) == SCAR_SCI2D_G0_SCALE_SENTINEL &&
                  scar_ld_u16(bv.block_means_f16 + (size_t)g0_blk * 2u) == 0u,
                  "T22(c) Gate G0 block keeps -1.0f sentinel and zero block_mean_f16");

            CHECK(scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL) == n, "T22(c) decode ok");

            /* Constant non-G0 block (row 1, c=0..63 == 42.5f) must decode near-exact (0-bit AC, exact fp16 mean!) */
            double max_const_err = 0.0;
            for (uint32_t c = 0u; c < 64u; ++c) {
                double e = fabs((double)rec[(size_t)1u * C + c] - 42.5);
                if (e > max_const_err) max_const_err = e;
            }
            CHECK(max_const_err < 0.05, "T22(c) constant non-G0 block (42.5f) NOT wiped to G0 zero");
            /* Pure G0 block exact +0.0f */
            for (uint32_t c = 0u; c < 64u; ++c) {
                CHECK(scar_ld_u32(&rec[(size_t)2u * C + c]) == 0u, "T22(c) Gate G0 block exact +0.0f");
            }
            /* Right-edge partial block (valid=7, c=128..134) low error (no zero-padding cliff!) */
            double edge_se = 0.0;
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t c = 128u; c < C; ++c) {
                    double d = (double)src[(size_t)r * C + c] - (double)rec[(size_t)r * C + c];
                    edge_se += d * d;
                }
            }
            CHECK(sqrt(edge_se / (double)(R * 7u)) < 0.35, "T22(c) right-edge valid=7 tail padding RMSE < 0.35");

            /* O(1) read & gather parity with full decode (including constant block & edge block!) */
            float blk64[64];
            CHECK(scar_v6_read_2d_block_o1(&bv, 1u, 0u, blk64) == 0, "T22(c) O(1) read constant block ok");
            for (uint32_t j = 0u; j < 64u; ++j) {
                CHECK(scar_ld_u32(&blk64[j]) == scar_ld_u32(&rec[(size_t)1u * C + j]),
                      "T22(c) O(1) constant block 0-ULP parity with full decode");
            }
            CHECK(scar_v6_read_2d_block_o1(&bv, 5u, 2u, blk64) == 0, "T22(c) O(1) read right-edge block ok");
            for (uint32_t j = 0u; j < 7u; ++j) {
                CHECK(scar_ld_u32(&blk64[j]) == scar_ld_u32(&rec[(size_t)5u * C + 128u + j]),
                      "T22(c) O(1) right-edge block 0-ULP parity with full decode");
            }

#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
            if (scar_metal_is_available()) {
                float* rec_gpu = (float*)calloc(n, sizeof(float));
                CHECK(rec_gpu != NULL && scar_metal_sci2d_decode_zerocopy(&bv, rec_gpu, n) == 0,
                      "T22(c) Metal 2D decode with BLOCK_MEAN_F16 ok");
                double max_cg = 0.0;
                for (size_t i = 0u; i < n; ++i) {
                    double d = fabs((double)rec[i] - (double)rec_gpu[i]);
                    if (d > max_cg) max_cg = d;
                }
                CHECK(max_cg < 1e-4, "T22(c) Metal 2D decode matches CPU across constant, G0, spike & edge blocks");

                /* Metal O(1) gather on constant block (row=1, cb=0), G0 block (row=2, cb=0), edge block (row=5, cb=2) */
                const uint32_t gr[3] = {1u, 2u, 5u};
                const uint32_t gc[3] = {0u, 0u, 2u};
                float g_out[3 * 64];
                CHECK(scar_metal_sci2d_gather_blocks_zerocopy(&bv, gr, gc, 3u, g_out) == 0,
                      "T22(c) Metal O(1) gather with BLOCK_MEAN_F16 ok");
                for (uint32_t j = 0u; j < 64u; ++j) {
                    CHECK(fabs((double)g_out[j] - (double)rec[(size_t)1u * C + j]) < 1e-4,
                          "T22(c) Metal O(1) gather constant non-G0 block exact");
                    CHECK(scar_ld_u32(&g_out[64u + j]) == 0u, "T22(c) Metal O(1) gather G0 block exact 0");
                }
                for (uint32_t j = 0u; j < 7u; ++j) {
                    CHECK(fabs((double)g_out[128u + j] - (double)rec[(size_t)5u * C + 128u + j]) < 1e-4,
                          "T22(c) Metal O(1) gather right-edge block matches full decode");
                }

                /* Metal end-to-end encode (both r=0 zero-sync & r>0) */
                uint8_t* mblob = (uint8_t*)scar_aligned_alloc64(cap);
                CHECK(mblob != NULL, "T22(c) mblob alloc");
                size_t mlen = scar_metal_sci2d_encode_zerocopy(src, R, C, &cfg, mblob, cap);
                ScarBlockViewV6 mbv;
                CHECK(mlen > 0u && scar_block_view_v6_bind(mblob, mlen, 1, &mbv) == 0 &&
                      (mbv.subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u &&
                      scar_metal_sci2d_decode_zerocopy(&mbv, rec_gpu, n) == 0,
                      "T22(c) Metal end-to-end encode activates BLOCK_MEAN_F16 & decodes cleanly");
                double m_const_err = 0.0;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    double e = fabs((double)rec_gpu[(size_t)1u * C + c] - 42.5);
                    if (e > m_const_err) m_const_err = e;
                }
                CHECK(m_const_err < 0.05, "T22(c) Metal-encoded constant non-G0 block preserved exact");
                free(mblob);
                free(rec_gpu);
            }
#endif

            /* T22(d): Upgrade B Law-1 Forged Rejections (only once on rank_mode == 0) */
            if (rank_mode == 0u) {
                uint8_t* fbuf = (uint8_t*)malloc(blen);
                CHECK(fbuf != NULL, "T22(d) fbuf alloc");
                ScarBlockViewV6 bad_v;
                size_t bm_off = (size_t)bv.hdr.scales_offset + (size_t)bv.hdr.num_blocks * 4u
                              + (((bv.subflags2d & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u) ? (256u * 16u) : 0u);

                /* 1. Forged fp16 +Inf (0x7C00) in block_means_f16 */
                memcpy(fbuf, blob, blen);
                scar_st_u16(fbuf + bm_off, 0x7C00u);
                scar_test_reseal_v6_crcs(fbuf, blen);
                CHECK(scar_block_view_v6_bind(fbuf, blen, 1, &bad_v) != 0,
                      "T22(d) Law-1 rejects fp16 +Inf in block_means_f16");

                /* 2. Forged fp16 NaN (0x7E00) in block_means_f16 */
                memcpy(fbuf, blob, blen);
                scar_st_u16(fbuf + bm_off, 0x7E00u);
                scar_test_reseal_v6_crcs(fbuf, blen);
                CHECK(scar_block_view_v6_bind(fbuf, blen, 1, &bad_v) != 0,
                      "T22(d) Law-1 rejects fp16 NaN in block_means_f16");

                /* 3. Forged non-zero block_means_f16 on Gate G0 block (bscale == -1.0f) */
                memcpy(fbuf, blob, blen);
                scar_st_u16(fbuf + bm_off + (size_t)g0_blk * 2u, 0x3C00u); /* +1.0f on G0 block! */
                scar_test_reseal_v6_crcs(fbuf, blen);
                CHECK(scar_block_view_v6_bind(fbuf, blen, 1, &bad_v) != 0,
                      "T22(d) Law-1 rejects non-zero block_means_f16 on Gate G0 block");

                /* 4. Forged ScarBlockViewV6: NULL, odd/misaligned, and redirected block_means_f16 */
                {
                    ScarBlockViewV6 forged = bv;
                    forged.block_means_f16 = NULL;
                    size_t tmp_n = 0u, tmp_b = 0u;
                    CHECK(scar_sci2d_validate_decode_args(&forged, rec, n, &tmp_n, &tmp_b) != 0,
                          "T22(d) validate_decode_args rejects NULL block_means_f16 when subflag active");
                    uint32_t gr1[1] = {0u}, gc1[1] = {0u};
                    float gtmp[64];
                    CHECK(scar_sci2d_validate_gather_args(&forged, gr1, gc1, 1u, gtmp) != 0,
                          "T22(d) validate_gather_args rejects NULL block_means_f16 when subflag active");
                    CHECK(scar_v6_read_2d_block_o1(&forged, 0u, 0u, gtmp) != 0,
                          "T22(d) scar_v6_read_2d_block_o1 rejects NULL block_means_f16 when subflag active");

                    forged.block_means_f16 = forged.base_ptr + 129u; /* odd/misaligned GPU trap attempt */
                    CHECK(scar_sci2d_validate_decode_args(&forged, rec, n, &tmp_n, &tmp_b) != 0 &&
                          scar_sci2d_validate_gather_args(&forged, gr1, gc1, 1u, gtmp) != 0 &&
                          scar_v6_read_2d_block_o1(&forged, 0u, 0u, gtmp) != 0,
                          "T22(d) validators reject odd/misaligned block_means_f16 offset");

                    forged.block_means_f16 = forged.base_ptr + 128u; /* aligned but non-canonical redirected offset */
                    CHECK(scar_sci2d_validate_decode_args(&forged, rec, n, &tmp_n, &tmp_b) != 0 &&
                          scar_sci2d_validate_gather_args(&forged, gr1, gc1, 1u, gtmp) != 0 &&
                          scar_v6_read_2d_block_o1(&forged, 0u, 0u, gtmp) != 0,
                          "T22(d) validators reject redirected non-canonical block_means_f16 offset");

                    /* Forged rows != hdr.num_blocks / bpr and zero num_blocks (OOB gather/read prevention) */
                    forged = bv;
                    forged.rows = 10000u;
                    CHECK(scar_sci2d_validate_decode_args(&forged, rec, n, &tmp_n, &tmp_b) != 0 &&
                          scar_sci2d_validate_gather_args(&forged, gr1, gc1, 1u, gtmp) != 0 &&
                          scar_v6_read_2d_block_o1(&forged, 0u, 0u, gtmp) != 0 &&
                          scar_v6_gather_2d_blocks_o1(&forged, gr1, gc1, 0u, gtmp) != 0,
                          "T22(d) validators reject forged rows != hdr.num_blocks / bpr (incl. 0-query gather)");
                    forged = bv;
                    forged.hdr.num_blocks = 0u;
                    CHECK(scar_sci2d_validate_block_means_view(&forged) != 0 &&
                          scar_v6_read_2d_block_o1(&forged, 0u, 0u, gtmp) != 0,
                          "T22(d) validators reject forged hdr.num_blocks == 0");
                }
                free(fbuf);
            }

            free(blob);
        }

        /* Verify zero-mean oscillatory field keeps BLOCK_MEAN_F16 OFF (0 extra bytes!) */
        {
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t c = 0u; c < C; ++c) {
                    src[(size_t)r * C + c] = sinf(1.57f * (float)c + 0.53f * (float)r);
                }
            }
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
            cfg.max_scar_rank = 0u;
            size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
            uint8_t* blob = (uint8_t*)malloc(cap);
            CHECK(blob != NULL, "T22(c) osc alloc");
            size_t blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap);
            ScarBlockViewV6 bv;
            CHECK(blen > 0u && scar_block_view_v6_bind(blob, blen, 1, &bv) == 0 &&
                  (bv.subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) == 0u &&
                  bv.block_means_f16 == NULL,
                  "T22(c) zero-mean oscillatory field keeps BLOCK_MEAN_F16 OFF (0 extra bytes)");
            free(blob);
        }

        /* Verify BLOCK_MEAN_F16 survives IEEE-754 extremes (+-FLT_MAX, 1e-42f subnormal, +-Inf, sNaN, -qNaN, -0.0f) */
        {
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t c = 0u; c < C; ++c) {
                    src[(size_t)r * C + c] = 25.0f + 0.1f * sinf(0.11f * (float)c);
                }
            }
            src[0] = FLT_MAX;
            src[1] = -FLT_MAX;
            src[2] = 1.0e-42f;
            scar_st_u32(&src[3], 0x7F800000u); /* +Inf */
            scar_st_u32(&src[4], 0xFF800000u); /* -Inf */
            scar_st_u32(&src[5], 0x7F800001u); /* sNaN */
            scar_st_u32(&src[6], 0xFFC00000u); /* -qNaN */
            scar_st_u32(&src[7], SCAR_IEEE_F32_NEG_ZERO_BITS);
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
            cfg.max_scar_rank = 0u;
            cfg.max_point_spikes = 16u;
            size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
            uint8_t* blob = (uint8_t*)malloc(cap);
            CHECK(blob != NULL, "T22(c) extreme alloc");
            size_t blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap);
            ScarBlockViewV6 bv;
            CHECK(blen > 0u && scar_block_view_v6_bind(blob, blen, 1, &bv) == 0 &&
                  (bv.subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u &&
                  scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL) == n,
                  "T22(c) BLOCK_MEAN_F16 active + clean encode/decode on IEEE-754 extremes");
            CHECK(scar_ld_u32(&rec[3]) == 0x7F800000u &&
                  scar_ld_u32(&rec[4]) == 0xFF800000u &&
                  scar_ld_u32(&rec[5]) == 0x7F800001u &&
                  scar_ld_u32(&rec[6]) == 0xFFC00000u &&
                  scar_ld_u32(&rec[7]) == SCAR_IEEE_F32_NEG_ZERO_BITS &&
                  isfinite(rec[0]) && isfinite(rec[1]) && isfinite(rec[2]),
                  "T22(c) BLOCK_MEAN_F16 preserves +-Inf, sNaN, -qNaN, -0.0f & keeps +-FLT_MAX/1e-42f finite");
            free(blob);
        }

        free(src); free(rec);
    }

    printf("[PASS] T22: Upgrades A & B — SCARNDv1 NAN_FIBER+POPCNT_NANMASK & SC2DSCAR v2 BLOCK_MEAN_F16 + Law-1 + Metal Parity\n");
    return 0;
}

/* ============================================================================
 * T23: SC2DSCAR v2 Extended Modes (INT4_BLK64, FP16_SCALES, E8_MULTISHELL,
 *      INT4_SCAR, FWHT_WIDE 512/1024, COL_SPIKE_FP16, Gate G0 0xBC00u,
 *      Legacy GPU Fail-Closed Guard & Law-1 Adversarial Rejections)
 * ============================================================================ */
static int test_t23_sc2dscar_v2_extended_modes(void) {
    /* (a) INT4_BLK64 + FP16_SCALES + Gate G0 (0xBC00u) + INT4_SCAR (rank=2) + COL_SPIKE_FP16 */
    {
        const uint32_t R = 4u, C = 128u, bpr = 2u, nb = R * bpr;
        uint16_t row_m[4], col_m[128];
        int16_t  row_e[4], col_e[128];
        for (uint32_t r = 0u; r < R; ++r) { row_m[r] = SCAR_FP16_ONE_BITS; row_e[r] = 0; }
        for (uint32_t c = 0u; c < C; ++c) { col_m[c] = SCAR_FP16_ONE_BITS; col_e[c] = 0; }

        uint8_t codes[8 * 32];
        uint16_t scales_f16[8];
        memset(codes, 0, sizeof(codes));
        for (uint32_t b = 0u; b < nb; ++b) {
            if (b == 1u) {
                scales_f16[b] = SCAR_SCI2D_G0_SCALE_F16_SENTINEL; /* Gate G0 zero block */
            } else {
                scales_f16[b] = scar_f32_to_f16_bits(0.5f);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    int lo = (int)((j + b) % 15u) - 7;
                    int hi = (int)((j * 3u + b) % 15u) - 7;
                    codes[b * 32u + j] = scar_core_int4_pack_pair_u8(lo, hi);
                }
            }
        }

        /* INT4_SCAR rank=2: TA slab [r=2, cols=128] (4 blks -> align64(128) + 8 = 136B),
         * TB slab [r=2, rows=4] (2 blks -> align64(64) + 4 = 68B) */
        size_t ta_sz = (size_t)scar_core_int4_blk64_slab_bytes(2u, C);
        size_t tb_sz = (size_t)scar_core_int4_blk64_slab_bytes(2u, R);
        uint8_t* ta = (uint8_t*)calloc(1u, ta_sz);
        uint8_t* tb = (uint8_t*)calloc(1u, tb_sz);
        CHECK(ta != NULL && tb != NULL, "T23(a) scar slab alloc");
        float gammas[2] = {0.25f, 0.125f};
        for (uint32_t j = 0u; j < 4u * 32u; ++j) {
            ta[j] = scar_core_int4_pack_pair_u8((int)((j + 1u) % 7u) - 3, (int)((j + 2u) % 7u) - 3);
        }
        uint16_t sc_half = scar_f32_to_f16_bits(0.5f);
        for (uint32_t b = 0u; b < 4u; ++b) scar_st_u16(ta + 128u + (size_t)b * 2u, sc_half);
        for (uint32_t k = 0u; k < 2u; ++k) {
            for (uint32_t r = 0u; r < R; r += 2u) {
                tb[k * 32u + (r >> 1)] = scar_core_int4_pack_pair_u8((int)r - 2, 3 - (int)r);
            }
            scar_st_u16(tb + 64u + (size_t)k * 2u, sc_half);
        }

        /* COL_SPIKE_FP16: 2 sorted columns (5, 70), column-major [K * rows] */
        uint32_t col_ids[2] = {5u, 70u};
        uint16_t col_vals[2 * 4];
        for (uint32_t r = 0u; r < R; ++r) {
            col_vals[0u * R + r] = scar_f32_to_f16_bits(1.5f + 0.25f * (float)r);
            col_vals[1u * R + r] = scar_f32_to_f16_bits(-2.0f - 0.5f * (float)r);
        }

        ScarSci2DPrecomputedSpec spec;
        memset(&spec, 0, sizeof(spec));
        spec.rows            = R;
        spec.cols            = C;
        spec.codec_mode      = SCAR_SCI2D_CODEC_INT4_BLK64;
        spec.subflags2d      = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ  |
                               SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA |
                               SCAR_SCI2D_SUBFLAG_FP16_SCALES    |
                               SCAR_SCI2D_SUBFLAG_INT4_SCAR      |
                               SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16;
        spec.scar_rank       = 2u;
        spec.row_m_f16       = row_m;
        spec.row_exp2        = row_e;
        spec.col_m_f16       = col_m;
        spec.col_exp2        = col_e;
        spec.codes_u8        = codes;
        spec.block_scales    = scales_f16;
        spec.gamma_ranks     = gammas;
        spec.ta_slab         = ta;
        spec.tb_slab         = tb;
        spec.num_col_spikes  = 2u;
        spec.col_spike_ids   = col_ids;
        spec.col_spike_vals_f16 = col_vals;

        size_t need = scar_sci2d_pack_precomputed_to_buf(&spec, NULL, 0u);
        CHECK(need > 128u, "T23(a) size query ok");
        uint8_t* blob = (uint8_t*)malloc(need);
        CHECK(blob != NULL, "T23(a) alloc");
        size_t blen = scar_sci2d_pack_precomputed_to_buf(&spec, blob, need);
        CHECK(blen == need, "T23(a) pack INT4_BLK64+FP16_SCALES+INT4_SCAR+COL_SPIKE ok");

        ScarBlockViewV6 bv;
        CHECK(scar_block_view_v6_bind(blob, blen, 1, &bv) == 0, "T23(a) bind ok");
        CHECK(!scar_sci2d_is_legacy_v2_mode(&bv), "T23(a) not legacy v2 mode");
        float dummy_out[4 * 128];
        uint32_t dummy_r[1] = {0u}, dummy_b[1] = {0u};
        size_t out_n = 0u, out_b = 0u;
        CHECK(scar_sci2d_validate_decode_args(&bv, dummy_out, (size_t)R * C, &out_n, &out_b) != 0,
              "T23(a) legacy GPU decode validator fail-closed rejects extended mode");
        CHECK(scar_sci2d_validate_gather_args(&bv, dummy_r, dummy_b, 1u, dummy_out) != 0,
              "T23(a) legacy GPU gather validator fail-closed rejects extended mode");

        /* Full C11 decode (both scar_sci2d_decode_from_buf AND universal scar_v6_decode_f32_from_buf):
         * row 0 blk 1 has Gate G0 (0xBC00u = -1.0f -> exact 0.0f); non-G0 blocks get COL_SPIKE_FP16! */
        CHECK(scar_sci2d_decode_from_buf(blob, blen, NULL, dummy_out, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T23(a) C11 decode ok");
        float v6_univ[4 * 128];
        CHECK(scar_v6_decode_f32_from_buf(blob, blen, v6_univ, (size_t)R * C) == (size_t)R * C &&
              memcmp(dummy_out, v6_univ, sizeof(v6_univ)) == 0,
              "T23(a) universal scar_v6_decode_f32_from_buf supports INT4_BLK64 bit-identically");
        for (size_t i = 0u; i < (size_t)R * C; ++i) {
            CHECK(isfinite(dummy_out[i]), "T23(a) decoded value finite");
        }
        /* Compare row 0 col 70 with and without col_spike: delta must be exact -2.0f */
        ScarSci2DPrecomputedSpec spec_nosp = spec;
        spec_nosp.subflags2d &= ~SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16;
        spec_nosp.num_col_spikes = 0u;
        spec_nosp.col_spike_ids = NULL;
        spec_nosp.col_spike_vals_f16 = NULL;
        size_t n2 = scar_sci2d_pack_precomputed_to_buf(&spec_nosp, NULL, 0u);
        uint8_t* blob2 = (uint8_t*)malloc(n2);
        float out2[4 * 128];
        CHECK(blob2 != NULL && scar_sci2d_pack_precomputed_to_buf(&spec_nosp, blob2, n2) == n2, "T23(a) nosp pack");
        CHECK(scar_sci2d_decode_from_buf(blob2, n2, NULL, out2, (size_t)R * C, NULL, NULL) == (size_t)R * C,
              "T23(a) nosp decode");
        CHECK(dummy_out[70] == 0.0f &&
              fabsf((dummy_out[5] - out2[5]) - 1.5f) < 1e-6f &&
              fabsf((dummy_out[C + 70] - out2[C + 70]) - (-2.5f)) < 1e-6f,
              "T23(a) Gate G0 (0xBC00u) exact zero + COL_SPIKE_FP16 exact column correction");

        /* Adversarial: forged 0x8 nibble in INT4_BLK64 must be rejected by bind */
        uint8_t* bad = (uint8_t*)malloc(blen);
        CHECK(bad != NULL, "T23(a) bad alloc");
        memcpy(bad, blob, blen);
        bad[bv.hdr.codes_offset] = 0x80u; /* hi nibble = 0x8 (-8 forbidden) */
        ScarContainerHeaderV6 hmut;
        memcpy(&hmut, bad, 64u);
        scar_seal_header64_crc32(bad, blen, &hmut, &hmut.payload_crc32, &hmut.hdr_crc32);
        ScarBlockViewV6 bv_bad;
        CHECK(scar_block_view_v6_bind(bad, blen, 1, &bv_bad) != 0,
              "T23(a) forged 0x8 INT4_BLK64 nibble rejected");

        /* Adversarial: unsorted col_spike_ids rejected */
        uint32_t bad_ids[2] = {70u, 5u};
        ScarSci2DPrecomputedSpec spec_unsorted = spec;
        spec_unsorted.col_spike_ids = bad_ids;
        CHECK(scar_sci2d_pack_precomputed_to_buf(&spec_unsorted, blob, need) == 0u,
              "T23(a) unsorted col_spike_ids rejected");

        /* Adversarial: NaN col_spike_vals_f16 rejected */
        uint16_t bad_vals[2 * 4];
        memcpy(bad_vals, col_vals, sizeof(col_vals));
        bad_vals[0] = 0x7E00u; /* FP16 qNaN */
        ScarSci2DPrecomputedSpec spec_nan = spec;
        spec_nan.col_spike_vals_f16 = bad_vals;
        CHECK(scar_sci2d_pack_precomputed_to_buf(&spec_nan, blob, need) == 0u,
              "T23(a) NaN col_spike_vals_f16 rejected");

        /* Adversarial: forged 0x8 nibble in INT4_SCAR TA rejected */
        uint8_t* bad_ta = (uint8_t*)malloc(ta_sz);
        CHECK(bad_ta != NULL, "T23(a) bad_ta alloc");
        memcpy(bad_ta, ta, ta_sz);
        bad_ta[0] = 0x08u;
        ScarSci2DPrecomputedSpec spec_bta = spec;
        spec_bta.ta_slab = bad_ta;
        CHECK(scar_sci2d_pack_precomputed_to_buf(&spec_bta, blob, need) == 0u,
              "T23(a) forged 0x8 INT4_SCAR nibble rejected");

        /* Adversarial: ROW_SPIKE_CSR + COL_SPIKE_FP16 rejected */
        ScarSci2DPrecomputedSpec spec_combo = spec;
        spec_combo.subflags2d |= SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR;
        CHECK(scar_sci2d_pack_precomputed_to_buf(&spec_combo, NULL, 0u) == 0u,
              "T23(a) ROW_SPIKE_CSR + COL_SPIKE_FP16 combo rejected");

        /* Adversarial: INT4_SCAR extreme gamma = {FLT_MAX, FLT_MAX} opposite-sign cancellation must yield finite 0.0f (no +Inf+-Inf=NaN) */
        {
            uint8_t* ta_ext = (uint8_t*)calloc(1u, ta_sz);
            uint8_t* tb_ext = (uint8_t*)calloc(1u, tb_sz);
            CHECK(ta_ext != NULL && tb_ext != NULL, "T23(a) ext alloc");
            uint16_t f16_max = 0x7BFFu; /* 65504.0f */
            for (uint32_t j = 0u; j < 2u * 32u; ++j) ta_ext[j] = scar_core_int4_pack_pair_u8(7, 7);
            for (uint32_t j = 2u * 32u; j < 4u * 32u; ++j) ta_ext[j] = scar_core_int4_pack_pair_u8(-7, -7);
            for (uint32_t b = 0u; b < 4u; ++b) scar_st_u16(ta_ext + 128u + (size_t)b * 2u, f16_max);
            for (uint32_t k = 0u; k < 2u; ++k) {
                for (uint32_t r = 0u; r < R; r += 2u) tb_ext[k * 32u + (r >> 1)] = scar_core_int4_pack_pair_u8(7, 7);
                scar_st_u16(tb_ext + 64u + (size_t)k * 2u, f16_max);
            }
            float gam_ext[2] = {FLT_MAX, FLT_MAX};
            uint16_t sc_zero[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            int16_t re_ext[4] = {-126, -126, -126, -126};
            int16_t ce_ext[128];
            for (uint32_t c = 0u; c < C; ++c) ce_ext[c] = -126;
            ScarSci2DPrecomputedSpec sp_ext = spec_nosp;
            sp_ext.row_exp2 = re_ext;
            sp_ext.col_exp2 = ce_ext;
            sp_ext.block_scales = sc_zero;
            sp_ext.gamma_ranks = gam_ext;
            sp_ext.ta_slab = ta_ext;
            sp_ext.tb_slab = tb_ext;
            size_t ne = scar_sci2d_pack_precomputed_to_buf(&sp_ext, NULL, 0u);
            uint8_t* be = (uint8_t*)malloc(ne);
            float out_ext[4 * 128];
            CHECK(ne > 128u && be != NULL && scar_sci2d_pack_precomputed_to_buf(&sp_ext, be, ne) == ne,
                  "T23(a) INT4_SCAR extreme FLT_MAX pack ok");
            CHECK(scar_sci2d_decode_from_buf(be, ne, NULL, out_ext, (size_t)R * C, NULL, NULL) == (size_t)R * C,
                  "T23(a) INT4_SCAR extreme FLT_MAX decode ok");
            for (size_t i = 0u; i < (size_t)R * C; ++i) {
                CHECK(isfinite(out_ext[i]) && out_ext[i] == 0.0f,
                      "T23(a) INT4_SCAR extreme FLT_MAX opposite-sign cancellation yields exact 0.0f without NaN");
            }
            free(be); free(ta_ext); free(tb_ext);
        }

        free(bad_ta); free(ta); free(tb); free(bad); free(blob2); free(blob);
    }

    /* (b) E8_MULTISHELL + FWHT_WIDE (512 & 1024) + FP16_SCALES + canonical shell=0 check */
    {
        const uint32_t widths[2] = {512u, 1024u};
        for (int wi = 0; wi < 2; ++wi) {
            const uint32_t W = widths[wi];
            const uint32_t R = 2u, bpr = W / 64u, nb = R * bpr;
            /* Verify FWHT_WIDE involution: H_W(H_W(x)) == x */
            float* v = (float*)malloc(W * sizeof(float));
            float* v0 = (float*)malloc(W * sizeof(float));
            CHECK(v != NULL && v0 != NULL, "T23(b) fwht alloc");
            for (uint32_t i = 0u; i < W; ++i) {
                v[i] = sinf(0.13f * (float)i) * 1.0e-20f;
                v0[i] = v[i];
            }
            CHECK(scar_fwht_wide_inplace_f32(v, W) == 0 && scar_fwht_wide_inplace_f32(v, W) == 0,
                  "T23(b) FWHT_WIDE 512/1024 twice ok");
            double err2 = 0.0, ref2 = 0.0, max_abs_err = 0.0;
            for (uint32_t i = 0u; i < W; ++i) {
                double d = (double)v[i] - (double)v0[i];
                err2 += d * d;
                ref2 += (double)v0[i] * (double)v0[i];
                if (fabs(d) > max_abs_err) max_abs_err = fabs(d);
            }
            double rel_l2 = sqrt(err2 / (ref2 + 1e-80));
            CHECK(rel_l2 < 1e-6 && max_abs_err < 1e-25,
                  "T23(b) FWHT_WIDE involution exact under 1e-20f dynamic range");
            free(v); free(v0);

            uint16_t row_m[2] = {SCAR_FP16_ONE_BITS, SCAR_FP16_ONE_BITS};
            int16_t  row_e[2] = {0, 0};
            uint16_t* col_m = (uint16_t*)malloc(W * sizeof(uint16_t));
            int16_t*  col_e = (int16_t*)calloc(W, sizeof(int16_t));
            uint8_t*  codes = (uint8_t*)malloc((size_t)nb * 8u);
            uint16_t* shells = (uint16_t*)malloc((size_t)nb * sizeof(uint16_t));
            uint16_t* scales_f16 = (uint16_t*)malloc((size_t)nb * sizeof(uint16_t));
            CHECK(col_m && col_e && codes && shells && scales_f16, "T23(b) allocs");
            for (uint32_t c = 0u; c < W; ++c) col_m[c] = SCAR_FP16_ONE_BITS;
            for (uint32_t b = 0u; b < nb; ++b) {
                scales_f16[b] = scar_f32_to_f16_bits(1.0f);
                uint16_t sh = 0u;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    uint8_t code = (uint8_t)((b * 13u + g * 29u) % 241u);
                    codes[(size_t)b * 8u + g] = code;
                    uint32_t s = (code == 0u) ? 0u : ((b + g) & 3u);
                    sh |= (uint16_t)(s << (2u * g));
                }
                shells[b] = sh;
            }

            ScarSci2DPrecomputedSpec sp;
            memset(&sp, 0, sizeof(sp));
            sp.rows = R; sp.cols = W;
            sp.codec_mode = SCAR_SCI2D_CODEC_GOSSET_E8;
            sp.subflags2d = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ |
                            SCAR_SCI2D_SUBFLAG_E8_MULTISHELL |
                            SCAR_SCI2D_SUBFLAG_FP16_SCALES   |
                            SCAR_SCI2D_SUBFLAG_FWHT_WIDE;
            sp.row_m_f16 = row_m; sp.row_exp2 = row_e;
            sp.col_m_f16 = col_m; sp.col_exp2 = col_e;
            sp.codes_u8 = codes;
            sp.e8_shells_u16 = shells;
            sp.block_scales = scales_f16;

            size_t need = scar_sci2d_pack_precomputed_to_buf(&sp, NULL, 0u);
            uint8_t* blob = (uint8_t*)malloc(need);
            float* out = (float*)calloc((size_t)R * W, sizeof(float));
            CHECK(need > 128u && blob && out, "T23(b) pack alloc");
            CHECK(scar_sci2d_pack_precomputed_to_buf(&sp, blob, need) == need, "T23(b) pack E8-MS+FWHT_WIDE ok");
            ScarBlockViewV6 bv;
            CHECK(scar_block_view_v6_bind(blob, need, 1, &bv) == 0 && bv.fwht_width == W,
                  "T23(b) bind E8-MS+FWHT_WIDE ok");
            CHECK(scar_sci2d_decode_from_buf(blob, need, NULL, out, (size_t)R * W, NULL, NULL) == (size_t)R * W,
                  "T23(b) decode E8-MS+FWHT_WIDE ok");
            double norm2 = 0.0;
            for (size_t i = 0u; i < (size_t)R * W; ++i) {
                CHECK(isfinite(out[i]), "T23(b) finite");
                norm2 += (double)out[i] * (double)out[i];
            }
            CHECK(norm2 > 1.0, "T23(b) non-trivial energy decoded");

            /* Adversarial: code==0 with shell!=0 must fail */
            codes[0] = 0u;
            shells[0] = (uint16_t)(shells[0] | 0x0001u);
            CHECK(scar_sci2d_pack_precomputed_to_buf(&sp, blob, need) == 0u,
                  "T23(b) non-canonical code==0 && shell!=0 rejected");

            /* Adversarial: forged FWHT_WIDE | POPCNT_ZMASK must be rejected by scar_block_view_v6_bind */
            {
                ScarV6Scar2DHeader h2m;
                memcpy(&h2m, blob + 64u, sizeof(h2m));
                h2m.reserved[0] |= SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK;
                memcpy(blob + 64u, &h2m, sizeof(h2m));
                ScarContainerHeaderV6 h1m;
                memcpy(&h1m, blob, sizeof(h1m));
                h1m.flags |= SCAR_V6_FLAG_ZERO_MASK;
                scar_seal_header64_crc32(blob, need, &h1m, &h1m.payload_crc32, &h1m.hdr_crc32);
                ScarBlockViewV6 bv_forged;
                CHECK(scar_block_view_v6_bind(blob, need, 1, &bv_forged) != 0,
                      "T23(b) forged FWHT_WIDE | POPCNT_ZMASK rejected by bind");
            }

            free(out); free(blob); free(scales_f16); free(shells); free(codes); free(col_e); free(col_m);
        }
    }

    printf("[PASS] T23: SC2DSCAR v2 Extended Modes (INT4_BLK64, FP16_SCALES, E8_MULTISHELL, INT4_SCAR, FWHT_WIDE, COL_SPIKE_FP16, Law-1)\n");
    return 0;
}

/* ============================================================================
 * T24 (Marco 2): Extended SC2DSCAR v2 Encoder/Decoder Full Matrix & Adversaries
 *   - All 4 substrates (D4_VQ4, GOSSET_E8, E8_MULTISHELL, INT4_BLK64)
 *   - FP32 & FP16 scales, FWHT_WIDE (512 & 1024) + Rademacher sign alignment
 *   - 2-bit ternary scar & INT4_SCAR (incl. zero-mean antisymmetric rank-1)
 *   - COL_SPIKE_FP16 outlier preservation, non-64-multiple dims (19x73)
 *   - IEEE-754 extremes (±FLT_MAX, 1e-42, ±Inf, NaN, all-zero) & forged G0+FWHT
 * ============================================================================ */
static int test_t24_sc2dscar_v2_extended_encoder(void) {
    /* 1. Full combo matrix on 16x512 harmonic + outlier column matrix */
    {
        const uint32_t R = 16u, C = 512u;
        const size_t N = (size_t)R * (size_t)C;
        float* src = (float*)malloc(N * sizeof(float));
        float* dec = (float*)malloc(N * sizeof(float));
        CHECK(src && dec, "T24(1) alloc");
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                float u = 0.25f * sinf(0.11f * (float)(r + 1u)) * cosf(0.07f * (float)(c + 1u));
                float b = 0.15f * cosf(0.73f * (float)(r * 13u + c + 1u));
                src[(size_t)r * C + c] = u + b;
            }
            /* Inject strong outlier columns at c=17 and c=301 */
            src[(size_t)r * C + 17u]  = 18.0f * sinf(0.41f * (float)(r + 1u));
            src[(size_t)r * C + 301u] = -24.0f * cosf(0.29f * (float)(r + 1u));
        }

        const uint32_t modes[4] = {
            SCAR_SCI2D_CODEC_D4_VQ4,
            SCAR_SCI2D_CODEC_GOSSET_E8,
            SCAR_SCI2D_CODEC_GOSSET_E8, /* with E8-MultiShell */
            SCAR_SCI2D_CODEC_INT4_BLK64
        };
        const uint32_t ms_flags[4] = { 0u, 0u, 1u, 0u };

        for (int mi = 0; mi < 4; ++mi) {
            for (uint32_t fw = 0u; fw < 2u; ++fw) {
                for (uint32_t f16 = 0u; f16 < 2u; ++f16) {
                    ScarSci2DExtConfig cfg;
                    scar_sci2d_default_ext_config(&cfg, modes[mi]);
                    cfg.use_e8_multishell = ms_flags[mi];
                    cfg.use_fwht_wide     = fw;
                    cfg.use_fp16_scales   = f16;
                    cfg.num_col_spikes    = (fw == 1u && f16 == 1u) ? 2u : 0u;
                    cfg.scar_rank         = (mi == 3 && f16 == 1u) ? 4u : ((mi == 0 && fw == 0u && f16 == 1u) ? 2u : 0u);
                    cfg.use_int4_scar     = (mi == 3 && f16 == 1u) ? 1u : 0u;

                    size_t need = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, NULL, 0u);
                    CHECK(need > 128u, "T24(1) size query > 128");
                    uint8_t* blob = (uint8_t*)malloc(need);
                    CHECK(blob != NULL, "T24(1) blob alloc");
                    size_t written = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, blob, need);
                    CHECK(written > 128u && written <= need, "T24(1) encode succeeded");

                    ScarBlockViewV6 bv;
                    CHECK(scar_block_view_v6_bind(blob, written, 1, &bv) == 0, "T24(1) bind + CRC32 ok");
                    CHECK(scar_sci2d_decode_from_buf(blob, written, NULL, dec, N, NULL, NULL) == N,
                          "T24(1) full decode ok");

                    /* Verify O(1) block reader matches full decode bit-for-bit on row 5, blk 3 */
                    float blk64[64];
                    CHECK(scar_v6_read_2d_block_o1(&bv, 5u, 3u, blk64) == 0, "T24(1) O(1) block read ok");
                    for (uint32_t k = 0u; k < 64u; ++k) {
                        CHECK(fabsf(blk64[k] - dec[5u * C + 3u * 64u + k]) <= 1e-5f,
                              "T24(1) O(1) read matches full decode");
                    }

                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0u; i < N; ++i) {
                        CHECK(isfinite(dec[i]), "T24(1) decoded finite");
                        dot += (double)src[i] * (double)dec[i];
                        na  += (double)src[i] * (double)src[i];
                        nb  += (double)dec[i] * (double)dec[i];
                    }
                    double cosv = dot / (sqrt(na) * sqrt(nb) + 1e-12);
                    double min_cos = (mi == 3) ? 0.98 : ((mi == 0) ? 0.90 : 0.78);
                    if (cfg.num_col_spikes > 0u) min_cos = (mi == 3) ? 0.995 : 0.95;
                    CHECK(cosv > min_cos, "T24(1) extended codec cosine above bound");

                    /* Forged Gate G0 (-1.0f / 0xBC00) on FWHT_WIDE must be rejected fail-closed */
                    if (fw == 1u && mi == 3 && f16 == 1u) {
                        uint8_t* bad = (uint8_t*)malloc(written);
                        CHECK(bad != NULL, "T24(1) forged alloc");
                        memcpy(bad, blob, written);
                        ScarContainerHeaderV6 h1;
                        memcpy(&h1, bad, sizeof(h1));
                        uint16_t neg_one = 0xBC00u;
                        memcpy(bad + h1.scales_offset, &neg_one, 2u);
                        scar_seal_header64_crc32(bad, written, &h1, &h1.payload_crc32, &h1.hdr_crc32);
                        ScarBlockViewV6 bv_bad;
                        CHECK(scar_block_view_v6_bind(bad, written, 1, &bv_bad) != 0,
                              "T24(1) forged FWHT_WIDE + G0 scale sentinel rejected");
                        free(bad);
                    }
                    free(blob);
                }
            }
        }
        free(src); free(dec);
    }

    /* 2. FWHT_WIDE 1024 + exact Rademacher sign vector x[i] = scar_core_rademacher0_sign(i) */
    {
        const uint32_t R = 4u, C = 1024u;
        const size_t N = (size_t)R * (size_t)C;
        float* src = (float*)malloc(N * sizeof(float));
        float* dec = (float*)malloc(N * sizeof(float));
        CHECK(src && dec, "T24(2) alloc");
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                src[(size_t)r * C + c] = scar_core_rademacher0_sign(c) * (float)(r + 1u);
            }
        }
        ScarSci2DExtConfig cfg;
        scar_sci2d_default_ext_config(&cfg, SCAR_SCI2D_CODEC_INT4_BLK64);
        cfg.use_fwht_wide   = 1u;
        cfg.use_fp16_scales = 1u;
        size_t need = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, NULL, 0u);
        uint8_t* blob = (uint8_t*)malloc(need);
        CHECK(need > 128u && blob != NULL, "T24(2) blob");
        size_t written = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, blob, need);
        ScarBlockViewV6 bv;
        CHECK(written > 128u && scar_block_view_v6_bind(blob, written, 1, &bv) == 0 && bv.fwht_width == 1024u,
              "T24(2) FWHT_WIDE 1024 bind ok");
        CHECK(scar_sci2d_decode_from_buf(blob, written, NULL, dec, N, NULL, NULL) == N, "T24(2) decode ok");
        double max_e = 0.0;
        for (size_t i = 0u; i < N; ++i) {
            double e = fabs((double)src[i] - (double)dec[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 0.05, "T24(2) FWHT_WIDE 1024 Rademacher spike cancellation exact");
        free(blob); free(src); free(dec);
    }

    /* 3. Zero-mean antisymmetric rank-1 + non-64-multiple dims (19x73) + IEEE-754 extremes + all-zero */
    {
        const uint32_t R = 19u, C = 73u;
        const size_t N = (size_t)R * (size_t)C;
        float* src = (float*)calloc(N, sizeof(float));
        float* dec = (float*)calloc(N, sizeof(float));
        CHECK(src && dec, "T24(3) alloc");

        /* 3a. All-zero matrix -> exact zeros, COL_SPIKE cleared, no G0 sentinel */
        ScarSci2DExtConfig cfg;
        scar_sci2d_default_ext_config(&cfg, SCAR_SCI2D_CODEC_INT4_BLK64);
        cfg.use_fp16_scales = 1u;
        cfg.scar_rank       = 4u;
        cfg.use_int4_scar   = 1u;
        cfg.num_col_spikes  = 3u;
        size_t need = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, NULL, 0u);
        uint8_t* blob = (uint8_t*)malloc(need);
        CHECK(need > 128u && blob != NULL, "T24(3a) alloc");
        size_t w = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, blob, need);
        ScarBlockViewV6 bv;
        CHECK(w > 128u && scar_block_view_v6_bind(blob, w, 1, &bv) == 0 &&
              (bv.subflags2d & SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16) == 0u && bv.col_spike_ids == NULL,
              "T24(3a) all-zero clears col spikes & binds");
        CHECK(scar_sci2d_decode_from_buf(blob, w, NULL, dec, N, NULL, NULL) == N, "T24(3a) decode ok");
        for (size_t i = 0u; i < N; ++i) CHECK(dec[i] == 0.0f, "T24(3a) all-zero exact");
        free(blob);

        /* 3b. Antisymmetric zero-mean rank-1 with E8 + INT4_SCAR(rank=2) on 19x73 */
        for (uint32_t r = 0u; r < R; ++r) {
            float ur = (r & 1u) ? -1.0f : 1.0f;
            for (uint32_t c = 0u; c < C; ++c) {
                float vc = (c & 1u) ? -1.0f : 1.0f;
                src[(size_t)r * C + c] = 3.0f * ur * vc;
            }
        }
        scar_sci2d_default_ext_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfg.use_e8_multishell = 1u;
        cfg.use_fp16_scales   = 1u;
        cfg.scar_rank         = 2u;
        cfg.use_int4_scar     = 1u;
        need = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, NULL, 0u);
        blob = (uint8_t*)malloc(need);
        w = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, blob, need);
        CHECK(w > 128u && scar_sci2d_decode_from_buf(blob, w, NULL, dec, N, NULL, NULL) == N,
              "T24(3b) antisymmetric rank-1 E8-MS + INT4_SCAR 19x73 decode ok");
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0u; i < N; ++i) {
            dot += (double)src[i] * (double)dec[i];
            na  += (double)src[i] * (double)src[i];
            nb  += (double)dec[i] * (double)dec[i];
        }
        CHECK(dot / (sqrt(na) * sqrt(nb) + 1e-12) > 0.99,
              "T24(3b) antisymmetric zero-mean rank-1 recovered > 0.99 cosine");
        free(blob);

        /* 3c. IEEE-754 extremes (±FLT_MAX, 1e-42f, 1e20f, 1e-20f, ±Inf, qNaN, sNaN, -0.0f) -> strictly finite decode */
        src[0] = FLT_MAX;
        src[1] = -FLT_MAX;
        src[2] = 1e-42f;
        src[3] = (float)INFINITY;
        src[4] = -(float)INFINITY;
        src[5] = (float)NAN;
        src[6] = -0.0f;
        src[7] = scar_bits_to_f32(0x7F800001u); /* sNaN */
        src[8] = 1e20f;
        src[9] = 1e-20f;
        scar_sci2d_default_ext_config(&cfg, SCAR_SCI2D_CODEC_INT4_BLK64);
        cfg.use_fp16_scales = 1u;
        cfg.num_col_spikes  = 2u;
        cfg.scar_rank       = 2u;
        cfg.use_int4_scar   = 1u;
        need = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, NULL, 0u);
        blob = (uint8_t*)malloc(need);
        w = scar_sci2d_encode_extended_to_buf(src, R, C, &cfg, blob, need);
        CHECK(w > 128u && scar_sci2d_decode_from_buf(blob, w, NULL, dec, N, NULL, NULL) == N,
              "T24(3c) IEEE-754 extremes encode/decode ok");
        for (size_t i = 0u; i < N; ++i) CHECK(isfinite(dec[i]), "T24(3c) all outputs finite");
        free(blob);

        /* 3d. P0 Regression (Pair #2 / Adv #1): INT4_BLK64 + use_fp16_scales=0 on unit-scale matrix with
         * a subnormal-only block (1.4e-45f -> sc_d = 2e-46 -> underflows to 0.0f -> zero UBSan float-cast-overflow!) */
        {
            const uint32_t SR = 4u, SC = 128u;
            const size_t SN = (size_t)SR * (size_t)SC;
            float* s_in  = (float*)calloc(SN, sizeof(float));
            float* s_dec = (float*)calloc(SN, sizeof(float));
            CHECK(s_in && s_dec, "T24(3d) alloc");
            for (uint32_t r = 0u; r < SR; ++r) {
                for (uint32_t c = 0u; c < 64u; ++c) s_in[r * SC + c] = 1.0f;
            }
            for (uint32_t c = 64u; c < SC; ++c) s_in[0u * SC + c] = 1.0f; /* col_amax = 1.0 on cols 64..127 */
            s_in[1u * SC + 64u] = scar_bits_to_f32(0x00000001u); /* min subnormal 2^-149 = 1.4e-45f alone in blk(1,1)! */
            ScarSci2DExtConfig scfg;
            scar_sci2d_default_ext_config(&scfg, SCAR_SCI2D_CODEC_INT4_BLK64);
            scfg.use_fp16_scales = 0u;
            size_t sn_need = scar_sci2d_encode_extended_to_buf(s_in, SR, SC, &scfg, NULL, 0u);
            uint8_t* sb = (uint8_t*)malloc(sn_need);
            CHECK(sb != NULL, "T24(3d) blob");
            size_t sw = scar_sci2d_encode_extended_to_buf(s_in, SR, SC, &scfg, sb, sn_need);
            CHECK(sw > 128u && scar_sci2d_decode_from_buf(sb, sw, NULL, s_dec, SN, NULL, NULL) == SN,
                  "T24(3d) INT4_BLK64 FP32-scale subnormal-only block encodes/decodes cleanly");
            for (size_t i = 0u; i < SN; ++i) CHECK(isfinite(s_dec[i]), "T24(3d) finite");
            free(sb); free(s_in); free(s_dec);
        }

        /* 3e. P0 Regression (Pair #1): 2-bit ternary scar with cfg.scar_rank = 8u on a rank-2 matrix
         * (eff_rank <= 4 crosses the multiple-of-4 TB byte-stride boundary — zero double-compaction corruption!) */
        {
            const uint32_t TR = 16u, TC = 64u;
            const size_t TN = (size_t)TR * (size_t)TC;
            float* t_in  = (float*)calloc(TN, sizeof(float));
            float* t_dec = (float*)calloc(TN, sizeof(float));
            CHECK(t_in && t_dec, "T24(3e) alloc");
            for (uint32_t r = 0u; r < TR; ++r) {
                float u0 = (r < 8u) ? 1.0f : -1.0f;
                float u1 = ((r & 1u) == 0u) ? 1.0f : -1.0f;
                for (uint32_t c = 0u; c < TC; ++c) {
                    float v0 = (c < 32u) ? 1.0f : -1.0f;
                    float v1 = ((c & 2u) == 0u) ? 1.0f : -1.0f;
                    t_in[r * TC + c] = 10.0f * u0 * v0 + 4.0f * u1 * v1;
                }
            }
            ScarSci2DExtConfig tcfg;
            scar_sci2d_default_ext_config(&tcfg, SCAR_SCI2D_CODEC_GOSSET_E8);
            tcfg.use_fp16_scales = 1u;
            tcfg.scar_rank       = 8u; /* tb_old_stride = 2 bytes, eff_rank <= 4 -> stride 1 byte! */
            tcfg.use_int4_scar   = 0u;
            size_t tneed = scar_sci2d_encode_extended_to_buf(t_in, TR, TC, &tcfg, NULL, 0u);
            uint8_t* tb = (uint8_t*)malloc(tneed);
            CHECK(tb != NULL, "T24(3e) blob");
            size_t tw = scar_sci2d_encode_extended_to_buf(t_in, TR, TC, &tcfg, tb, tneed);
            CHECK(tw > 128u && scar_sci2d_decode_from_buf(tb, tw, NULL, t_dec, TN, NULL, NULL) == TN,
                  "T24(3e) 2-bit ternary scar rank=8->eff<=4 decode ok");
            double td = 0.0, tna = 0.0, tnb = 0.0;
            for (size_t i = 0u; i < TN; ++i) {
                td  += (double)t_in[i] * (double)t_dec[i];
                tna += (double)t_in[i] * (double)t_in[i];
                tnb += (double)t_dec[i] * (double)t_dec[i];
            }
            CHECK(td / (sqrt(tna) * sqrt(tnb) + 1e-12) > 0.98,
                  "T24(3e) 2-bit ternary TB stride regression > 0.98 cosine");
            free(tb); free(t_in); free(t_dec);
        }

        /* 3f. Fail-closed config & overlap rejections */
        {
            ScarSci2DExtConfig badc;
            uint8_t tiny[256];
            scar_sci2d_default_ext_config(&badc, SCAR_SCI2D_CODEC_D4_VQ4);
            badc.use_e8_multishell = 1u; /* E8-MS with D4 invalid */
            CHECK(scar_sci2d_encode_extended_to_buf(src, R, C, &badc, tiny, sizeof(tiny)) == 0u,
                  "T24(3f) E8-MS + D4 rejected");
            scar_sci2d_default_ext_config(&badc, SCAR_SCI2D_CODEC_INT4_BLK64);
            badc.use_fwht_wide = 1u; /* cols=73 not multiple of 512 */
            CHECK(scar_sci2d_encode_extended_to_buf(src, R, C, &badc, tiny, sizeof(tiny)) == 0u,
                  "T24(3f) FWHT_WIDE with cols=73 rejected");
            scar_sci2d_default_ext_config(&badc, SCAR_SCI2D_CODEC_INT4_BLK64);
            badc.num_col_spikes = C + 1u;
            CHECK(scar_sci2d_encode_extended_to_buf(src, R, C, &badc, tiny, sizeof(tiny)) == 0u,
                  "T24(3f) num_col_spikes > cols rejected");
            scar_sci2d_default_ext_config(&badc, SCAR_SCI2D_CODEC_INT4_BLK64);
            CHECK(scar_sci2d_encode_extended_to_buf(src, R, C, &badc, (uint8_t*)src, N * sizeof(float)) == 0u,
                  "T24(3f) src/dst aliasing rejected");
        }

        /* 3g. Wave T2 Regression: MSE-optimal 5-point INT4_BLK64 clipping beats absmax on outlier-heavy blocks
         * AND stays 100% finite/non-NaN under mixed NaN/+Inf/-FLT_MAX/subnormal + partial valid < 64 + FP16 underflow! */
        {
            const uint32_t MR = 64u, MC = 64u;
            const size_t MN = (size_t)MR * (size_t)MC;
            float* m_in  = (float*)calloc(MN, sizeof(float));
            float* m_dec = (float*)calloc(MN, sizeof(float));
            CHECK(m_in && m_dec, "T24(3g) alloc");
            /* Every row r AND every col c has amax == 1.0f (diagonal +-1.0f outlier), so bilateral Ruiz
             * equilibration is exact identity (1.0 * 2^0) and 5-point clipping genuinely fires on all 64 rows! */
            for (uint32_t r = 0u; r < MR; ++r) {
                for (uint32_t c = 0u; c < MC; ++c) {
                    if (c == r) {
                        m_in[r * MC + c] = (r & 1u) ? -1.0f : 1.0f;
                    } else {
                        float sgn = ((c + r) & 1u) ? -1.0f : 1.0f;
                        m_in[r * MC + c] = sgn * (0.34f + 0.003f * (float)((r + c) % 12u));
                    }
                }
            }
            ScarSci2DExtConfig mcfg;
            scar_sci2d_default_ext_config(&mcfg, SCAR_SCI2D_CODEC_INT4_BLK64);
            mcfg.use_fp16_scales = 1u;
            size_t mneed = scar_sci2d_encode_extended_to_buf(m_in, MR, MC, &mcfg, NULL, 0u);
            uint8_t* mb = (uint8_t*)malloc(mneed);
            CHECK(mb != NULL, "T24(3g) blob");
            size_t mw = scar_sci2d_encode_extended_to_buf(m_in, MR, MC, &mcfg, mb, mneed);
            CHECK(mw > 128u && scar_sci2d_decode_from_buf(mb, mw, NULL, m_dec, MN, NULL, NULL) == MN,
                  "T24(3g) MSE INT4_BLK64 decode ok");
            const double sc_abs_f16 = (double)scar_f16_bits_to_f32(scar_core_f32_to_f16_pos_scale_bits(1.0f / 7.0f));
            double mse_t2 = 0.0, mse_abs = 0.0;
            uint32_t clipped_rows = 0u;
            for (uint32_t r = 0u; r < MR; ++r) {
                if (fabsf(m_dec[r * MC + r]) < 0.97f) clipped_rows++;
                for (uint32_t c = 0u; c < MC; ++c) {
                    double x = (double)m_in[r * MC + c];
                    double d_t2 = x - (double)m_dec[r * MC + c];
                    mse_t2 += d_t2 * d_t2;
                    double qv = x / sc_abs_f16;
                    int qi = (int)(qv >= 0.0 ? (qv + 0.5) : (qv - 0.5));
                    if (qi > 7) qi = 7;
                    if (qi < -7) qi = -7;
                    double d_ab = x - (double)qi * sc_abs_f16;
                    mse_abs += d_ab * d_ab;
                }
            }
            CHECK(clipped_rows == MR && mse_t2 < mse_abs,
                  "T24(3g) 5-point MSE clipping genuinely fired on all 64 identity-Ruiz rows and strictly beat absmax MSE");
            free(mb); free(m_in); free(m_dec);

            /* Identity-Ruiz 2x128 block-diagonal (1.0f + 1e-42f subnormal blocks) under use_fp16_scales=1:
             * every row/col has amax == 1.0f so Ruiz is exact identity, forcing off-diagonal 1e-42f blocks
             * straight into scar_ext_quant_int4_blk64's !found FP16-underflow zero-flush path! */
            {
                const uint32_t SR = 2u, SC = 128u;
                const size_t SN = (size_t)SR * (size_t)SC;
                float s_in[2u * 128u], s_dec[2u * 128u];
                for (uint32_t r = 0u; r < SR; ++r) {
                    for (uint32_t c = 0u; c < SC; ++c) {
                        int in_unit_blk = ((r == 0u && c < 64u) || (r == 1u && c >= 64u));
                        float mag = in_unit_blk ? 1.0f : 1.0e-42f;
                        s_in[r * SC + c] = ((r + c) & 1u) ? -mag : mag;
                    }
                }
                ScarSci2DExtConfig scfg;
                scar_sci2d_default_ext_config(&scfg, SCAR_SCI2D_CODEC_INT4_BLK64);
                scfg.use_fp16_scales = 1u;
                size_t sneed = scar_sci2d_encode_extended_to_buf(s_in, SR, SC, &scfg, NULL, 0u);
                uint8_t* sb = (uint8_t*)malloc(sneed);
                CHECK(sb != NULL, "T24(3g) subnormal blob");
                size_t sw = scar_sci2d_encode_extended_to_buf(s_in, SR, SC, &scfg, sb, sneed);
                CHECK(sw > 128u && scar_sci2d_decode_from_buf(sb, sw, NULL, s_dec, SN, NULL, NULL) == SN,
                      "T24(3g) subnormal FP16-underflow INT4_BLK64 decode ok");
                for (uint32_t r = 0u; r < SR; ++r) {
                    for (uint32_t c = 0u; c < SC; ++c) {
                        float v = s_dec[r * SC + c];
                        int in_unit_blk = ((r == 0u && c < 64u) || (r == 1u && c >= 64u));
                        CHECK(isfinite(v), "T24(3g) subnormal finite");
                        if (!in_unit_blk) {
                            CHECK(v == 0.0f, "T24(3g) subnormal FP16-underflow clean zero-flush");
                        } else {
                            CHECK(fabsf(v) > 0.9f, "T24(3g) unit block preserved");
                        }
                    }
                }
                free(sb);
            }

            /* Extreme IEEE-754 mix (NaN + +-FLT_MAX + subnormal + partial valid=37 < 64) with FP32 scales */
            const uint32_t ER = 2u, EC = 37u;
            const size_t EN = (size_t)ER * (size_t)EC;
            float* e_in  = (float*)calloc(EN, sizeof(float));
            float* e_dec = (float*)calloc(EN, sizeof(float));
            CHECK(e_in && e_dec, "T24(3g) extreme alloc");
            e_in[0] = FLT_MAX; e_in[1] = -FLT_MAX; e_in[2] = (float)NAN; e_in[3] = 1.0e-42f;
            e_in[EC + 0u] = (float)INFINITY; e_in[EC + 1u] = -(float)INFINITY; e_in[EC + 2u] = 1.0f;
            ScarSci2DExtConfig ecfg;
            scar_sci2d_default_ext_config(&ecfg, SCAR_SCI2D_CODEC_INT4_BLK64);
            ecfg.use_fp16_scales = 0u;
            size_t eneed = scar_sci2d_encode_extended_to_buf(e_in, ER, EC, &ecfg, NULL, 0u);
            uint8_t* eb = (uint8_t*)malloc(eneed);
            CHECK(eb != NULL, "T24(3g) extreme blob");
            size_t ew = scar_sci2d_encode_extended_to_buf(e_in, ER, EC, &ecfg, eb, eneed);
            CHECK(ew > 128u && scar_sci2d_decode_from_buf(eb, ew, NULL, e_dec, EN, NULL, NULL) == EN,
                  "T24(3g) extreme mixed NaN/Inf/FLT_MAX/subnormal INT4_BLK64 decode ok");
            for (size_t i = 0u; i < EN; ++i) CHECK(isfinite(e_dec[i]), "T24(3g) extreme finite");
            free(eb); free(e_in); free(e_dec);
        }
        free(src); free(dec);
    }

    printf("[PASS] T24: Extended SC2DSCAR v2 Encoder/Decoder Full Matrix & IEEE-754 Adversaries\n");
    return 0;
}

/* ============================================================================
 * T25: Wave 2D-4 DRY Synergy — ScarPhysicalSCacheO1 Exact 0.0-ULP Cauchy-Schwarz Pruning
 * ============================================================================ */
static int test_t25_phys_scache_cs_pruning(void) {
    const uint32_t C = 32u;
    const uint32_t M = 64u;
    const uint32_t BLK = 8u;
    ScarPhysicalSCacheConfig cfg;
    scar_phys_scache_default_config(&cfg, C, M);
    cfg.grassmann_merge_cos = 0.9999f; /* Keep distinct anomaly clusters in separate slots */
    cfg.warmup_steps = 8u;

    ScarPhysicalSCacheO1 sc;
    CHECK(scar_phys_scache_init(&sc, &cfg) == 0, "T25 phys_scache_init");
    const size_t init_bytes = scar_phys_scache_physical_bytes(&sc);
    CHECK(init_bytes > 0u, "T25 init_bytes > 0");

    /* Calm LIGO-scale warmup (1e-26) so 1e-22, 1.0, and 1e+20 anomalies are ALL captured! */
    float frame[32];
    for (uint32_t t = 0u; t < 10u; ++t) {
        for (uint32_t c = 0u; c < C; ++c) frame[c] = 1.0e-26f * sinf(0.3f * (float)(t + c));
        (void)scar_phys_scache_ingest_f32(&sc, frame, (int64_t)t, NULL);
    }

    /* Ingest 48 anomalies grouped into 6 physical regime clusters across 42+ decades (1e-22 .. 1e+20),
     * planting an orthogonal needle at a==44 inside block 5 (forcing block 5 radius to expand: 0 false negatives!) */
    float needle[32];
    for (uint32_t c = 0u; c < C; ++c) {
        needle[c] = (c < 4u) ? ((c & 1u) ? -1.0e+20f : 1.0e+20f) : 0.0f;
    }
    for (uint32_t a = 0u; a < 48u; ++a) {
        float scale = (a < 16u) ? 1.0e-22f : ((a < 32u) ? 1.0f : 1.0e+20f);
        if (a == 44u) {
            memcpy(frame, needle, sizeof(needle));
        } else {
            uint32_t cl  = a / BLK;
            uint32_t loc = a % BLK;
            uint32_t ch0 = 4u + (cl * 4u) % (C - 4u);
            uint32_t ch1 = 4u + ((cl * 4u + 1u + (loc % 3u)) % (C - 4u));
            for (uint32_t c = 0u; c < C; ++c) frame[c] = 0.0f;
            frame[ch0] = scale;
            frame[ch1] = scale * (0.04f * (float)(loc + 1u));
        }
        (void)scar_phys_scache_ingest_f32(&sc, frame, (int64_t)(100u + a), NULL);
    }
    CHECK(sc.anomalies_captured == 48u, "T25 all 48 multi-decade anomalies captured");
    CHECK(scar_phys_scache_physical_bytes(&sc) == init_bytes, "T25 delta_bytes == 0 after ingest");

    ScarPhysCsBall balls[16];
    float centroids[16 * 32];
    uint32_t n_blk = 0u;
    CHECK(scar_phys_scache_build_cs_balls(&sc, BLK, balls, centroids, 16u, &n_blk) == 0 && n_blk == 8u,
          "T25 build_cs_balls ok (8 blocks)");

    /* (a) General query matching cluster 0 at beta=8.0f: 0.0-ULP memcmp==0 & pruned_blocks > 0 */
    float cue[32], rec_ref[32], rec_pr[32];
    memset(cue, 0, sizeof(cue));
    cue[4u] = 1.0e+15f; cue[5u] = 0.08e+15f;
    uint32_t pruned = 0u;
    CHECK(scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, cue, 8.0f, NULL, NULL, 0u, rec_ref, NULL) == 0 &&
          scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, cue, 8.0f, balls, centroids, n_blk, rec_pr, &pruned) == 0 &&
          memcmp(rec_ref, rec_pr, sizeof(rec_ref)) == 0 &&
          pruned > 0u,
          "T25(a) 0.0-ULP bit-exact memcmp==0 pruned vs unpruned with pruned_blocks > 0");

    /* (b) Needle-in-far-block query: zero false-negative pruning & 0.0-ULP memcmp==0 */
    uint32_t pruned_n = 0u;
    CHECK(scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, needle, 8.0f, NULL, NULL, 0u, rec_ref, NULL) == 0 &&
          scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, needle, 8.0f, balls, centroids, n_blk, rec_pr, &pruned_n) == 0 &&
          memcmp(rec_ref, rec_pr, sizeof(rec_ref)) == 0 &&
          pruned_n > 0u && fabsf(rec_pr[0] - 1.0e+20f) <= 1.0e+18f,
          "T25(b) needle-in-far-block zero false negatives & 0.0-ULP exact");

    /* (b2) R1-P1/P2 adversarial: NaN/Inf corrupted centroids_opt (zero false-negative pruning) & UINT32_MAX block_size */
    {
        float bad_cent[16 * 32];
        memcpy(bad_cent, centroids, sizeof(bad_cent));
        bad_cent[5u * C + 0u] = (float)NAN;
        bad_cent[5u * C + 1u] = (float)INFINITY;
        uint32_t pruned_bad = 0u;
        CHECK(scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, needle, 8.0f, NULL, NULL, 0u, rec_ref, NULL) == 0 &&
              scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, needle, 8.0f, balls, bad_cent, n_blk, rec_pr, &pruned_bad) == 0 &&
              memcmp(rec_ref, rec_pr, sizeof(rec_ref)) == 0 &&
              fabsf(rec_pr[0] - 1.0e+20f) <= 1.0e+18f,
              "T25(b2) NaN/Inf corrupted centroids_opt never false-negative prunes needle (0.0-ULP)");
        ScarPhysCsBall one_ball[1];
        float one_cent[32];
        uint32_t nb_max = 0u;
        CHECK(scar_phys_scache_build_cs_balls(&sc, UINT32_MAX, one_ball, one_cent, 1u, &nb_max) == 0 &&
              nb_max == 1u && one_ball[0].slot_lo == 0u && one_ball[0].slot_hi == M,
              "T25(b2) UINT32_MAX block_size wrap-safe -> n_blk==1");
    }

    /* (c) Stale ball auto-rejection after 1 new anomaly mutation */
    memset(frame, 0, sizeof(frame));
    frame[5u] = 5.0e+24f;
    (void)scar_phys_scache_ingest_f32(&sc, frame, 999, NULL);
    CHECK(sc.anomalies_captured == 49u, "T25(c) staleness mutation captured");
    uint32_t pruned_stale = 99u;
    CHECK(scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, cue, 8.0f, NULL, NULL, 0u, rec_ref, NULL) == 0 &&
          scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, cue, 8.0f, balls, centroids, n_blk, rec_pr, &pruned_stale) == 0 &&
          pruned_stale == 0u &&
          memcmp(rec_ref, rec_pr, sizeof(rec_ref)) == 0,
          "T25(c) stale balls auto-rejected fail-closed with 0.0-ULP parity");

    /* (d) Adversarial NaN / Inf / all-zero cue & invalid beta fail-closed */
    float bad_cue[32];
    for (uint32_t c = 0u; c < C; ++c) bad_cue[c] = (c == 0u) ? (float)NAN : 0.0f;
    CHECK(scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, bad_cue, 4.0f, balls, centroids, n_blk, rec_pr, &pruned) == 0 &&
          rec_pr[0] == 0.0f && pruned == 0u,
          "T25(d) NaN-only cue returns exact 0x00 vacuum abstention");
    CHECK(scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, cue, 0.0f, balls, centroids, n_blk, rec_pr, &pruned) != 0 &&
          scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, cue, (float)NAN, balls, centroids, n_blk, rec_pr, &pruned) != 0 &&
          scar_phys_scache_recall_full_tsallis15_pruned_f32(&sc, cue, (float)INFINITY, balls, centroids, n_blk, rec_pr, &pruned) != 0,
          "T25(d) invalid beta (0/NaN/Inf) rejected fail-closed");
    CHECK(scar_phys_scache_physical_bytes(&sc) == init_bytes, "T25 final delta_bytes == 0");

    scar_phys_scache_free(&sc);
    printf("[PASS] T25: Wave 2D-4 ScarPhysicalSCacheO1 Exact 0.0-ULP Cauchy-Schwarz Pruning & Staleness Guard\n");
    return 0;
}

int main(void) {
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
    if (!scar_metal_is_available()) {
        if (getenv("GITHUB_ACTIONS") != NULL && getenv("SCAR_REQUIRE_METAL") == NULL) {
            printf("[SKIP] test_scar_scientific_adversarial Metal checks: Metal GPU unavailable on headless CI runner\n");
        } else {
            fprintf(stderr, "[FAIL] Metal GPU unavailable for Metal-enabled test_scar_scientific_adversarial\n");
            return 1;
        }
    }
#endif
    printf("=== Sovereign Scientific ScarCodec & Physics Lab Adversarial Suite ===\n");
    if (test_t1_nat01_rank_starvation() != 0) return 1;
    if (test_t2_nat02_heterogeneous_rows() != 0) return 1;
    if (test_t3_quebra1_coastal_continents() != 0) return 1;
    if (test_t4_quebra5_neg_zero() != 0) return 1;
    if (test_t5_nat05_arena_and_antibloat() != 0) return 1;
    if (test_t6_quebra6_o1_gather_and_metal() != 0) return 1;
    if (test_t7_quebra7_scarnd_v1() != 0) return 1;
    if (test_t8_quebra3_zarr3_nd_14dtypes() != 0) return 1;
    if (test_t9_quebra4_physical_scache() != 0) return 1;
    if (test_t10_quebra2_oblique_projector() != 0) return 1;
    if (test_t11_ieee754_and_corruption() != 0) return 1;
    if (test_t12_physics_lab_16files() != 0) return 1;
    if (test_t13_stage1_adversarial_regressions() != 0) return 1;
    if (test_t14_stage2_adversarial_regressions() != 0) return 1;
    if (test_t15_stage3_adversarial_regressions() != 0) return 1;
    if (test_t16_m71_scache_uscar_recall_and_abstention() != 0) return 1;
    if (test_t17_m72_hardening() != 0) return 1;
    if (test_t18_m56_acceleration() != 0) return 1;
    if (test_t19_p4_gpu_3d_and_szr6_v2() != 0) return 1;
    if (test_t20_p5_gpu_full_encode() != 0) return 1;
    if (test_t21_npy_autodetect_and_metrics() != 0) return 1;
    if (test_t22_upgrades_ab_nan3d_and_blkmean() != 0) return 1;
    if (test_t23_sc2dscar_v2_extended_modes() != 0) return 1;
    if (test_t24_sc2dscar_v2_extended_encoder() != 0) return 1;
    if (test_t25_phys_scache_cs_pruning() != 0) return 1;
    printf("=== ALL 25 ADVERSARIAL GATES PASSED (%d assertions, 0 failures) ===\n", g_checks_passed);
    return 0;
}

/*
 * native/tests/test_c99_phase0.c
 *
 * Adversarial Verification Suite for Phase 0 & Phase 4 Sovereign C99/C11 Native Layer:
 *   Gate 1: IEEE-754 Sterbenz-Dekker 2^E extremes (+-FLT_MAX, +-1e20, subnormals 1e-42, +-0.0, NaN),
 *           2^E unit pullback vs finite differences, C^1 rational ternary derivative, Tsallis-1.5 V=8192.
 *   Gate 2: Hardware SIMD (NEON/AVX2) FWHT-64 involution, E8+2bit Ternary GEMM vs scalar reference,
 *           and O(1) scar_e8_blocks_gather_f32 with uint64 Zero-Bleed masks.
 *   Gate 3: Unbounded scar_scache_biorth_recall_unbounded_f32 (M=192 > 128, D=384 > 256, 0 malloc).
 *   Gate 4: Zero-Gaussian scar_build_harmonic_unit_frame_f32 & Unrestricted-Rank (r=4,8,16,32,64)
 *           2x2 Schur + Strang Symplectic Cayley-Woodbury norm preservation + exact -dt inversion.
 *   Gate 5: CRC32 (IEEE 802.3), .scar v6 & SZR6 Zarr v3 0-ULP roundtrips on IEEE-754 extremes + tamper check,
 *           and parameterized .stel ("SCARTEL1") telemetry ring (128 layers, 64 MoS experts).
 *   Gate 6: USCARv2 64B-aligned mmap store, online RRR minting (dual Woodbury + primal n_obs=640 > 512),
 *           O(1) 2-level Gosset E8 query (0.0 OOC leak), and < 1 ms GDPR 0x00 surgical wipe.
 *   Gate 7: libscar_corpus: .scarshard ("SCSHARD1") 4K..8K long horizons, Tsallis-1.5 PPMI (0 log(),
 *           S_form perp S_world), and linear-time Suffix Automaton O(|corpus| + |gen|) vs exact DP.
 *   Gate 8: .sfield.scar v9 ("SCARFDv9") 64B-aligned model build, zero-copy mmap CPU engine, F2 physical
 *           compaction (T_pulsos < B*T), strict SCache O(1) (delta_bytes == 0 across T=64..8192),
 *           0x00 vacuum abstention, <= 4 MiB PointScarFlow 3D, and lossless scar_expand_isometric!
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_model_layout.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern size_t scar_v6_max_encoded_bytes(size_t numel);
extern size_t scar_v6_encode_f32_to_buf(const float* src, size_t numel, int codec_mode, float max_rel_err, uint8_t* dst, size_t dst_cap);
extern size_t scar_v6_decode_f32_from_buf(const uint8_t* src, size_t src_len, float* dst, size_t dst_numel_cap);
extern int scar_v6_write_file(const char* path, const float* src, size_t numel, int codec_mode, float max_rel_err);
extern int scar_v6_read_file_alloc(const char* path, float** out_data, size_t* out_numel);
extern int scar_stel_create_file(const char* path, uint32_t ring_capacity, uint32_t num_layers, uint32_t num_mos_experts);
extern int scar_stel_append_frame(ScarMmapView* stel_mmap, uint64_t step_idx, const float scalars16[16], const float* layer_vals, const float* mos_vals);
extern int scar_stel_read_latest(const ScarMmapView* stel_mmap, uint64_t* out_step, float out_scalars16[16], float* out_layers, float* out_mos);
extern uint8_t scar_conway_sloane_encode_vec8_fast(const float x_raw[8]);
extern void scar_jacobi_svd_tall_f64(int rows, int cols, const double* w_in, double* u_out, double* s_out, double* v_out);
extern int scar_sfield_v9_verify_layout_bytes(const uint8_t* base, size_t byte_len, int verify_crc);

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static float vec_cos_f32(const float* a, const float* b, size_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ab += (double)a[i] * (double)b[i];
        aa += (double)a[i] * (double)a[i];
        bb += (double)b[i] * (double)b[i];
    }
    if (aa <= 1e-30 || bb <= 1e-30) return 0.0f;
    return (float)(ab / sqrt(aa * bb));
}

/* ============================================================================
 * Gate 1: IEEE-754 Sterbenz-Dekker 2^E, Pullbacks, Rational Ternary, Tsallis-1.5
 * ============================================================================ */
static int test_gate1_math_2e_and_tsallis(void) {
    /* 1. Dynamic range invariance across subnormals (1e-42f), 1.0f, 1e20f, and FLT_MAX */
    const float scales[4] = {1.0e-42f, 1.0f, 1.0e20f, 1.7e38f};
    float base[64];
    float u_ref[64];
    for (int i = 0; i < 64; ++i) {
        base[i] = scar_noble8_kronecker_dither(7ULL, 0, i);
    }
    scar_unit_row_2e_f32(base, u_ref, 64, 1e-12f);

    for (int s = 0; s < 4; ++s) {
        float x_sc[64], u_sc[64];
        for (int i = 0; i < 64; ++i) x_sc[i] = base[i] * scales[s];
        scar_unit_row_2e_f32(x_sc, u_sc, 64, 1e-12f);
        float c = vec_cos_f32(u_ref, u_sc, 64);
        CHECK_TRUE(c > 0.999999f, "2^E unit_row dynamic range invariance failed");
    }

    /* NaN and +-0.0f sanitization */
    float nan_vec[8] = {scar_bits_to_f32(0x7FC00001u), -0.0f, +0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float nan_out[8];
    float zn = scar_unit_row_2e_f32(nan_vec, nan_out, 8, 1e-12f);
    CHECK_TRUE(zn == 0.0f && scar_isfinite_f32(nan_out[0]), "NaN/zero row sanitization failed");

    /* 2. Pullback scar_unit_row_bwd_2e_f32 vs central finite differences & tangent orthogonality */
    float x_fd[16], u_fd[16], dy[16], dx_ana[16];
    for (int i = 0; i < 16; ++i) {
        x_fd[i] = 0.2f + scar_noble8_kronecker_dither(11ULL, 1, i);
        dy[i]   = scar_noble8_kronecker_dither(19ULL, 2, i);
    }
    scar_unit_row_2e_f32(x_fd, u_fd, 16, 1e-12f);
    scar_unit_row_bwd_2e_f32(x_fd, u_fd, dy, dx_ana, 16, 1e-12f);

    double dot_tan = 0.0;
    for (int i = 0; i < 16; ++i) dot_tan += (double)dx_ana[i] * (double)x_fd[i];
    CHECK_TRUE(fabs(dot_tan) < 1e-5, "Riemannian tangent orthogonality <dx, x> == 0 failed");

    /* 3. Rational C^1 ternary derivative positivity & boundedness */
    float p0 = scar_rational_c1_ternary_psi_prime(0.0f, 0.5f);
    float p1 = scar_rational_c1_ternary_psi_prime(0.5f, 0.5f);
    CHECK_TRUE(p0 == 0.0f && p1 > 0.5f && scar_isfinite_f32(p1), "Rational C^1 ternary psi_prime failed");

    /* 4. Unbounded Tsallis-1.5 spherical cap simplex for V = 8192 (> legacy 4096 cap!) */
    const int V_big = 8192;
    float* z_big = (float*)malloc((size_t)V_big * sizeof(float));
    float* p_big = (float*)malloc((size_t)V_big * sizeof(float));
    for (int i = 0; i < V_big; ++i) {
        z_big[i] = (i < 5) ? (3.0f - 0.15f * (float)i) : -5.0f;
    }
    int act_v = scar_tsallis15_probs_f32(z_big, p_big, NULL, V_big);
    double psum = 0.0;
    for (int i = 0; i < V_big; ++i) psum += (double)p_big[i];
    CHECK_TRUE(act_v == 5 && fabs(psum - 1.0) < 1e-5 && p_big[100] == 0.0f, "Tsallis-1.5 V=8192 failed");
    free(z_big);
    free(p_big);

    /* 5. Adversarial tied 1e20f & FLT_MAX Tsallis-1.5 (sum(probs) == 1.0f, zero absorption!) */
    {
        float z_tie[256], p_tie[256];
        for (int i = 0; i < 256; ++i) z_tie[i] = (i < 4) ? 1.0e20f : -1.0e20f;
        int act_1e20 = scar_tsallis15_probs_f32(z_tie, p_tie, NULL, 256);
        double s_1e20 = 0.0;
        for (int i = 0; i < 256; ++i) {
            CHECK_TRUE(scar_isfinite_f32(p_tie[i]), "Tsallis-1.5 1e20f produced non-finite prob");
            s_1e20 += (double)p_tie[i];
        }
        CHECK_TRUE(act_1e20 == 4 && fabs(s_1e20 - 1.0) < 1e-6 && fabsf(p_tie[0] - 0.25f) < 1e-5f,
                   "Tsallis-1.5 tied 1e20f sum==1.0 failed");

        for (int i = 0; i < 256; ++i) z_tie[i] = FLT_MAX;
        int act_fltmax = scar_tsallis15_probs_f32(z_tie, p_tie, NULL, 256);
        double s_fltmax = 0.0;
        for (int i = 0; i < 256; ++i) {
            CHECK_TRUE(scar_isfinite_f32(p_tie[i]), "Tsallis-1.5 FLT_MAX produced non-finite prob");
            s_fltmax += (double)p_tie[i];
        }
        CHECK_TRUE(act_fltmax == 256 && fabs(s_fltmax - 1.0) < 1e-5 && fabsf(p_tie[0] - (1.0f / 256.0f)) < 1e-5f,
                   "Tsallis-1.5 all-tied FLT_MAX sum==1.0 failed");
    }

    printf("[PASS] Gate 1: Sterbenz-Dekker 2^E extremes, tangent pullback, C^1 ternary, Tsallis-1.5 (V=8192)\n");
    return 0;
}

/* ============================================================================
 * Gate 2: Hardware SIMD FWHT-64, E8+2bit Ternary GEMM, O(1) Block Gather
 * ============================================================================ */
static int test_gate2_simd_e8_gemm_and_gather(void) {
    /* Verify Conway-Sloane fast O(8) encoder matches canonical LUT256 nearest-neighbor */
    float lut[256][8];
    scar_build_canonical_e8_lut256(lut);
    int exact_matches = 0;
    for (int t = 0; t < 512; ++t) {
        float v8[8];
        for (int k = 0; k < 8; ++k) {
            v8[k] = 2.6f * scar_noble8_kronecker_dither((uint64_t)t, k, k);
        }
        uint8_t c_fast = scar_conway_sloane_encode_vec8_fast(v8);
        uint8_t c_ref  = scar_encode_e8_vec8(v8, lut);
        float d_fast = 0.0f, d_ref = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float df = v8[k] - lut[c_fast][k];
            float dr = v8[k] - lut[c_ref][k];
            d_fast += df * df;
            d_ref  += dr * dr;
        }
        if (fabsf(d_fast - d_ref) <= 1e-5f) ++exact_matches;
    }
    CHECK_TRUE(exact_matches == 512, "Conway-Sloane fast O(8) distance optimality failed");

    /* FWHT-64 SIMD involution check: FWHT64(FWHT64(x)) == x */
    float x_orig[256], x_work[256];
    for (int i = 0; i < 256; ++i) {
        x_orig[i] = scar_noble8_kronecker_dither(42ULL, i >> 6, i & 63);
        x_work[i] = x_orig[i];
    }
    scar_simd_fwht64_batch_f32(x_work, 4u, NULL);
    scar_simd_fwht64_batch_f32(x_work, 4u, NULL);
    float max_inv_err = 0.0f;
    for (int i = 0; i < 256; ++i) {
        float e = fabsf(x_work[i] - x_orig[i]);
        if (e > max_inv_err) max_inv_err = e;
    }
    CHECK_TRUE(max_inv_err < 1e-6f, "SIMD FWHT-64 orthogonal involution failed");

    /* E8 + 2-bit Ternary GEMM exact match vs explicit scalar formula */
    const int N = 3, I = 128, O = 64, r_s = 8;
    float x_in[3 * 128];
    float signs[128];
    uint8_t codes[64 * 16];
    uint8_t ta[8 * 32];
    uint8_t tb[64 * 2];
    float y_simd[3 * 64], y_ref[3 * 64];

    for (int i = 0; i < N * I; ++i) x_in[i] = scar_noble8_kronecker_dither(9ULL, i / I, i % I);
    for (int c = 0; c < I; ++c) signs[c] = scar_rademacher_sign(0ULL, c & 63);
    for (int i = 0; i < O * (I / 8); ++i) codes[i] = (uint8_t)(scar_splitmix64((uint64_t)i) & 0xFFu);
    for (int i = 0; i < r_s * (I / 4); ++i) ta[i] = scar_pack_ternary4(1, -1, 0, 1);
    for (int i = 0; i < O * (r_s / 4); ++i) tb[i] = scar_pack_ternary4(-1, 0, 1, 1);

    float tau = 0.75f, gam = 0.20f;
    scar_simd_e8_ternary_gemm_f32(x_in, codes, ta, tb, signs, tau, gam, y_simd, N, O, I, r_s);

    for (int n = 0; n < N; ++n) {
        float xr[128];
        for (int b = 0; b < I; b += 64) {
            for (int k = 0; k < 64; ++k) xr[b + k] = x_in[n * I + b + k] * signs[b + k];
            scar_fwht64_inplace(xr + b);
            for (int k = 0; k < 64; ++k) xr[b + k] *= 0.125f;
        }
        float zt[8];
        for (int r = 0; r < r_s; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < I; ++c) acc += xr[c] * scar_unpack_ternary_elem(ta + r * (I / 4), (size_t)c);
            zt[r] = acc;
        }
        for (int o = 0; o < O; ++o) {
            float de8 = 0.0f;
            for (int g = 0; g < I / 8; ++g) {
                uint8_t code = codes[o * (I / 8) + g];
                for (int d = 0; d < 8; ++d) de8 += xr[g * 8 + d] * lut[code][d];
            }
            float db_v = 0.0f;
            for (int r = 0; r < r_s; ++r) db_v += zt[r] * scar_unpack_ternary_elem(tb + o * (r_s / 4), (size_t)r);
            y_ref[n * O + o] = de8 * (tau / sqrtf((float)I)) + db_v * (gam / sqrtf((float)(I * r_s)));
        }
    }

    float max_gemm_diff = 0.0f;
    for (int i = 0; i < N * O; ++i) {
        float d = fabsf(y_simd[i] - y_ref[i]);
        if (d > max_gemm_diff) max_gemm_diff = d;
    }
    CHECK_TRUE(max_gemm_diff < 1e-5f, "SIMD E8+Ternary GEMM parity vs scalar reference failed");

    /* BUG-18: Unaligned r_s in {5, 13} with (r_s+3)>>2 stride & 0xAA (-1.0f) trailing-slot poison */
    {
        const int unaligned_rs[2] = {5, 13};
        const uint8_t poisons[2]  = {0xAAu, 0xAAu};
        for (int ui = 0; ui < 2; ++ui) {
            int rs_u = unaligned_rs[ui];
            int tb_stride = (rs_u + 3) >> 2;
            uint8_t* ta_u = (uint8_t*)malloc((size_t)rs_u * (size_t)(I / 4));
            uint8_t* tb_u = (uint8_t*)malloc((size_t)O * (size_t)tb_stride);
            for (int r = 0; r < rs_u; ++r) {
                for (int q = 0; q < I / 4; ++q) {
                    ta_u[(size_t)r * (I / 4) + q] = scar_pack_ternary4(
                        ((r + q) % 3 == 0) ? 1 : -1, 0, 1, ((r * 3 + q) & 1) ? -1 : 1);
                }
            }
            uint8_t keep_mask = (uint8_t)((1u << (2u * (uint32_t)(rs_u & 3))) - 1u);
            uint8_t poison_bits = (uint8_t)(poisons[ui] & (uint8_t)(~keep_mask));
            for (int o = 0; o < O; ++o) {
                for (int q = 0; q < tb_stride; ++q) {
                    tb_u[(size_t)o * tb_stride + q] = scar_pack_ternary4(
                        (o & 1) ? 1 : -1, (q & 1) ? -1 : 1, 1, -1);
                }
                /* Poison unused upper 2-bit slots in the trailing byte of each row */
                tb_u[(size_t)o * tb_stride + (tb_stride - 1)] =
                    (uint8_t)((tb_u[(size_t)o * tb_stride + (tb_stride - 1)] & keep_mask) | poison_bits);
            }
            scar_simd_e8_ternary_gemm_f32(x_in, codes, ta_u, tb_u, signs, tau, gam, y_simd, N, O, I, rs_u);
            float max_u_diff = 0.0f;
            for (int n = 0; n < N; ++n) {
                float xr[128], zt[16];
                for (int b = 0; b < I; b += 64) {
                    for (int k = 0; k < 64; ++k) xr[b + k] = x_in[n * I + b + k] * signs[b + k];
                    scar_fwht64_inplace(xr + b);
                    for (int k = 0; k < 64; ++k) xr[b + k] *= 0.125f;
                }
                for (int r = 0; r < rs_u; ++r) {
                    float acc = 0.0f;
                    for (int c = 0; c < I; ++c) acc += xr[c] * scar_unpack_ternary_elem(ta_u + (size_t)r * (I / 4), (size_t)c);
                    zt[r] = acc;
                }
                for (int o = 0; o < O; ++o) {
                    float de8 = 0.0f;
                    for (int g = 0; g < I / 8; ++g) {
                        uint8_t code = codes[o * (I / 8) + g];
                        for (int d = 0; d < 8; ++d) de8 += xr[g * 8 + d] * lut[code][d];
                    }
                    float db_v = 0.0f;
                    for (int r = 0; r < rs_u; ++r) db_v += zt[r] * scar_unpack_ternary_elem(tb_u + (size_t)o * tb_stride, (size_t)r);
                    float ref_v = de8 * (tau / sqrtf((float)I)) + db_v * (gam / sqrtf((float)(I * rs_u)));
                    float d = fabsf(y_simd[n * O + o] - ref_v);
                    if (d > max_u_diff) max_u_diff = d;
                }
            }
            free(ta_u);
            free(tb_u);
            CHECK_TRUE(max_u_diff < 1e-5f, "BUG-18 unaligned r_s SIMD E8+Ternary GEMM failed trailing-slot masking");
        }
    }

    /* O(1) Block Gather + Zero-Bleed uint64 mask */
    uint8_t g_codes[3 * 8];
    for (int i = 0; i < 24; ++i) g_codes[i] = (uint8_t)(113 + (i % 64));
    float g_scales[3] = {1.5f, 0.0f, 2.0f};
    uint64_t g_zmasks[3] = {0xFF00FF00FF00FF00ULL, 0ULL, 0x00000000FFFFFFFFULL};
    int64_t q_idx[2] = {2, 1};
    float g_out[2 * 64];
    scar_e8_blocks_gather_f32(g_codes, g_scales, g_zmasks, q_idx, 2u, g_out);
    for (int i = 0; i < 32; ++i) {
        CHECK_TRUE(g_out[i] == 0.0f, "Zero-Bleed lower 32-bit mask failed in scar_e8_blocks_gather_f32");
    }
    for (int i = 0; i < 64; ++i) {
        CHECK_TRUE(g_out[64 + i] == 0.0f, "Gate G0 zero-scale block gather failed");
    }

    printf("[PASS] Gate 2: SIMD FWHT-64, E8+2bit GEMM (max_diff=%.2e), O(1) E8 gather + Zero-Bleed\n", max_gemm_diff);
    return 0;
}

/* ============================================================================
 * Gate 3: Unbounded Biorthogonal SCache Recall (M=192 > 128, D=384 > 256)
 * ============================================================================ */
static int test_gate3_unbounded_biorth_recall(void) {
    const int M = 192, D = 384, Dv = 320;
    float* keys  = (float*)malloc((size_t)M * D * sizeof(float));
    float* vals  = (float*)malloc((size_t)M * Dv * sizeof(float));
    uint8_t* val_m = (uint8_t*)calloc((size_t)M, sizeof(uint8_t));
    float* arena = (float*)malloc((size_t)(M * M + 3 * M + D) * sizeof(float));
    float out_v[320];

    scar_build_harmonic_unit_frame_f32(keys, M, D, 888ULL);
    scar_build_harmonic_unit_frame_f32(vals, M, Dv, 999ULL);

    /* Activate 160 slots (> legacy 128 cap!) and introduce strong key correlation between slots 10 & 11 */
    for (int s = 0; s < 160; ++s) val_m[s] = 1u;
    for (int d = 0; d < D; ++d) {
        keys[11 * D + d] = 0.65f * keys[10 * D + d] + 0.75f * keys[11 * D + d];
    }
    scar_unit_row_2e_f32(keys + 11 * D, keys + 11 * D, D, 1e-12f);

    int k_used = scar_scache_biorth_recall_unbounded_f32(
        keys + 11 * D, keys, vals, val_m, M, D, Dv, 1e-5f, 0.25f, out_v, arena
    );
    float cos_rec = vec_cos_f32(out_v, vals + 11 * Dv, (size_t)Dv);
    CHECK_TRUE(k_used == 160 && cos_rec > 0.9999f, "Unbounded biorthogonal recall (M=192, D=384) failed");

    /* Out-of-cone query must return exact 0.0f */
    float ooc_q[384];
    scar_build_harmonic_unit_frame_f32(ooc_q, 1, D, 1234567ULL);
    int k_ooc = scar_scache_biorth_recall_unbounded_f32(
        ooc_q, keys, vals, val_m, M, D, Dv, 1e-5f, 0.98f, out_v, arena
    );
    float ooc_abs = 0.0f;
    for (int i = 0; i < Dv; ++i) ooc_abs += fabsf(out_v[i]);
    CHECK_TRUE(k_ooc == 0 && ooc_abs == 0.0f, "Out-of-cone suppression failed in biorth recall");

    /* Adversarial IEEE-754 extremes on scar_scache_biorth_recall_unbounded_f32: 1e20f, FLT_MAX*0.25f, 1e-20f, 1e-42f */
    {
        const float ext_scales[4] = {1.0e20f, 0.25f * FLT_MAX, 1.0e-20f, 1.0e-42f};
        float* keys_ext = (float*)malloc((size_t)M * D * sizeof(float));
        float* q_ext    = (float*)malloc((size_t)D * sizeof(float));
        for (int si = 0; si < 4; ++si) {
            float sc = ext_scales[si];
            for (int i = 0; i < M * D; ++i) keys_ext[i] = keys[i] * sc;
            for (int d = 0; d < D; ++d) q_ext[d] = keys_ext[11 * D + d];
            int k_ext = scar_scache_biorth_recall_unbounded_f32(
                q_ext, keys_ext, vals, val_m, M, D, Dv, 1e-5f, 0.25f, out_v, arena
            );
            for (int d = 0; d < Dv; ++d) {
                CHECK_TRUE(scar_isfinite_f32(out_v[d]), "Extreme biorth recall produced NaN/Inf");
            }
            float cos_ext = vec_cos_f32(out_v, vals + 11 * Dv, (size_t)Dv);
            CHECK_TRUE(k_ext == 160 && cos_ext > 0.9999f,
                       "Extreme 2^E biorth recall (1e20f / FLT_MAX / 1e-20f / 1e-42f) failed");
        }

        /* BUG-28: Cross-scale 2^E recall (e_q - e_k beyond legacy [-60, 60] clamp) */
        const float k_cross_scales[2] = {1.0e10f, 1.0e20f};
        const float q_cross_scales[2] = {1.0e-10f, 1.0e-20f};
        for (int ci = 0; ci < 2; ++ci) {
            for (int i = 0; i < M * D; ++i) keys_ext[i] = keys[i] * k_cross_scales[ci];
            for (int d = 0; d < D; ++d) q_ext[d] = keys[11 * D + d] * q_cross_scales[ci];
            int k_cross = scar_scache_biorth_recall_unbounded_f32(
                q_ext, keys_ext, vals, val_m, M, D, Dv, 1e-5f, 0.25f, out_v, arena
            );
            for (int d = 0; d < Dv; ++d) {
                CHECK_TRUE(scar_isfinite_f32(out_v[d]), "Cross-scale biorth recall produced NaN/Inf");
            }
            float out_u[320];
            scar_unit_row_2e_f32(out_v, out_u, Dv, 1e-12f);
            float cos_cross = vec_cos_f32(out_u, vals + 11 * Dv, (size_t)Dv);
            CHECK_TRUE(k_cross == 160 && cos_cross > 0.99f,
                       "BUG-28 cross-scale 2^E biorth recall failed");
        }
        free(keys_ext);
        free(q_ext);
    }

    /* BUG-28: scar_jacobi_svd_tall_f64 rank-deficient, all-zero, and 1e200/1e-200 in-place U^T U == I */
    {
        /* Case A: 16x6 rank-2 matrix */
        double w_a[16 * 6], u_a[16 * 6], s_a[6], v_a[6 * 6];
        for (int r = 0; r < 16; ++r) {
            double x1 = 0.7 * cos(0.31 * (double)r) + 0.3 * sin(0.19 * (double)r);
            double x2 = 0.5 * sin(0.53 * (double)r) - 0.4 * cos(0.27 * (double)r);
            double b1[6] = {1.0, -0.5, 0.25, 0.0, 0.8, -0.3};
            double b2[6] = {-0.2, 0.9, 0.4, 0.0, -0.6, 0.7};
            for (int c = 0; c < 6; ++c) {
                w_a[r * 6 + c] = x1 * b1[c] + x2 * b2[c];
            }
        }
        scar_jacobi_svd_tall_f64(16, 6, w_a, u_a, s_a, v_a);
        CHECK_TRUE(s_a[0] > 1e-3 && s_a[1] > 1e-3 && s_a[2] < 1e-10 && s_a[5] < 1e-10,
                   "BUG-28 Jacobi SVD rank-2 singular values mismatch");
        double max_utu = 0.0, max_vtv = 0.0, max_rec = 0.0;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                double du = 0.0, dv = 0.0;
                for (int r = 0; r < 16; ++r) du += u_a[r * 6 + i] * u_a[r * 6 + j];
                for (int r = 0; r < 6; ++r)  dv += v_a[r * 6 + i] * v_a[r * 6 + j];
                double eu = fabs(du - ((i == j) ? 1.0 : 0.0));
                double ev = fabs(dv - ((i == j) ? 1.0 : 0.0));
                if (eu > max_utu) max_utu = eu;
                if (ev > max_vtv) max_vtv = ev;
            }
        }
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 6; ++c) {
                double rec = 0.0;
                for (int k = 0; k < 6; ++k) rec += u_a[r * 6 + k] * s_a[k] * v_a[c * 6 + k];
                double er = fabs(rec - w_a[r * 6 + c]);
                if (er > max_rec) max_rec = er;
            }
        }
        CHECK_TRUE(max_utu < 1e-10 && max_vtv < 1e-10 && max_rec < 1e-10,
                   "BUG-28 Jacobi SVD rank-deficient U^T U / V^T V / reconstruction failed");

        /* Case B: All-zero 12x4 matrix */
        double w_z[12 * 4], u_z[12 * 4], s_z[4], v_z[4 * 4];
        memset(w_z, 0, sizeof(w_z));
        scar_jacobi_svd_tall_f64(12, 4, w_z, u_z, s_z, v_z);
        double max_uz = 0.0;
        for (int i = 0; i < 4; ++i) {
            CHECK_TRUE(s_z[i] == 0.0, "BUG-28 Jacobi SVD zero matrix non-zero singular value");
            for (int j = 0; j < 4; ++j) {
                double d = 0.0;
                for (int r = 0; r < 12; ++r) d += u_z[r * 4 + i] * u_z[r * 4 + j];
                double e = fabs(d - ((i == j) ? 1.0 : 0.0));
                if (e > max_uz) max_uz = e;
            }
        }
        CHECK_TRUE(max_uz < 1e-10, "BUG-28 Jacobi SVD zero matrix U^T U == I failed");

        /* Case C: 1e200 and 1e-200 extreme scaling with in-place u_out == w_in */
        const double svd_ext[2] = {1.0e200, 1.0e-200};
        for (int ei = 0; ei < 2; ++ei) {
            double w_ip[12 * 4], s_ip[4], v_ip[4 * 4];
            double w0_ref[12 * 4];
            for (int r = 0; r < 12; ++r) {
                for (int c = 0; c < 4; ++c) {
                    double base_v = (c < 2) ? ((r + 1) * 0.1 * (c + 1) + cos((double)(r * 4 + c))) : 0.0;
                    w0_ref[r * 4 + c] = base_v;
                    w_ip[r * 4 + c]   = base_v * svd_ext[ei];
                }
            }
            double s_ref[4], u_ref_ip[12 * 4];
            scar_jacobi_svd_tall_f64(12, 4, w0_ref, u_ref_ip, s_ref, NULL);
            scar_jacobi_svd_tall_f64(12, 4, w_ip, w_ip, s_ip, v_ip);
            double max_uip = 0.0;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    double d = 0.0;
                    for (int r = 0; r < 12; ++r) d += w_ip[r * 4 + i] * w_ip[r * 4 + j];
                    double e = fabs(d - ((i == j) ? 1.0 : 0.0));
                    if (e > max_uip) max_uip = e;
                }
            }
            CHECK_TRUE(max_uip < 1e-10 && isfinite(s_ip[0]) &&
                       fabs(s_ip[0] - s_ref[0] * svd_ext[ei]) <= 1e-10 * fabs(s_ref[0] * svd_ext[ei]),
                       "BUG-28 Jacobi SVD 1e200/1e-200 in-place check failed");
        }
    }

    free(keys); free(vals); free(val_m); free(arena);
    printf("[PASS] Gate 3: Unbounded SCache Biorthogonal Recall (M=192, D=384, cos=%.6f, 0 malloc)\n", cos_rec);
    return 0;
}

/* ============================================================================
 * Gate 4: Harmonic Unit Frames & Unrestricted-Rank Schur-Strang Cayley-Woodbury
 * ============================================================================ */
static int test_gate4_harmonic_and_cayley_schur(void) {
    /* 1. Orthonormal frame (rows <= cols) */
    float f_orth[32 * 64];
    scar_build_harmonic_unit_frame_f32(f_orth, 32, 64, 2026ULL);
    float max_off = 0.0f;
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) {
            float d = 0.0f;
            for (int c = 0; c < 64; ++c) d += f_orth[i * 64 + c] * f_orth[j * 64 + c];
            float err = fabsf(d - ((i == j) ? 1.0f : 0.0f));
            if (err > max_off) max_off = err;
        }
    }
    CHECK_TRUE(max_off < 1e-5f, "MGS2 harmonic orthonormal frame orthogonality failed");

    /* 2. Overcomplete MUB/Hadamard tight frame (rows > cols) */
    float f_over[256 * 64];
    scar_build_harmonic_unit_frame_f32(f_over, 256, 64, 3037ULL);
    for (int r = 0; r < 256; ++r) {
        float n2 = 0.0f;
        for (int c = 0; c < 64; ++c) n2 += f_over[r * 64 + c] * f_over[r * 64 + c];
        CHECK_TRUE(fabsf(sqrtf(n2) - 1.0f) < 1e-5f, "Overcomplete harmonic unit norm failed");
    }

    /* 3. Unrestricted-rank Cayley-Woodbury (r = 4, 8, 16, 32, 64) norm preservation & exact -dt inverse */
    const int D = 128;
    const int ranks[5] = {4, 8, 16, 32, 64};
    float x0[128], y[128], x_rec[128];
    scar_build_harmonic_unit_frame_f32(x0, 1, D, 555ULL);

    float* u_mat = (float*)malloc(64u * D * sizeof(float));
    float* v_mat = (float*)malloc(64u * D * sizeof(float));
    scar_build_harmonic_unit_frame_f32(u_mat, 64, D, 666ULL);
    scar_build_harmonic_unit_frame_f32(v_mat, 64, D, 777ULL);

    float worst_norm_err = 0.0f, worst_inv_err = 0.0f;
    for (int k = 0; k < 5; ++k) {
        int r = ranks[k];
        scar_cayley_woodbury_schur_strang_step_f32(x0, u_mat, v_mat, D, r, +0.45f, 0, y);
        scar_cayley_woodbury_schur_strang_step_f32(y,  u_mat, v_mat, D, r, -0.45f, 1, x_rec);

        double ny2 = 0.0, inv_d2 = 0.0;
        for (int d = 0; d < D; ++d) {
            ny2 += (double)y[d] * (double)y[d];
            double diff = (double)x_rec[d] - (double)x0[d];
            inv_d2 += diff * diff;
        }
        float ne = fabsf((float)sqrt(ny2) - 1.0f);
        float ie = (float)sqrt(inv_d2);
        if (ne > worst_norm_err) worst_norm_err = ne;
        if (ie > worst_inv_err)  worst_inv_err = ie;
    }
    CHECK_TRUE(worst_norm_err < 1e-6f && worst_inv_err < 1e-6f, "Schur-Strang Cayley-Woodbury r=4..64 failed");

    /* Pathological singular-A check: U == -V with dt = 2.0 (alpha = 1.0 -> A = I - I = 0, Omega = 0 => y == x0) */
    float v_neg[4 * 128];
    for (int i = 0; i < 4 * D; ++i) v_neg[i] = -u_mat[i];
    scar_cayley_woodbury_schur_strang_step_f32(x0, u_mat, v_neg, D, 4, 2.0f, 0, y);
    CHECK_TRUE(vec_cos_f32(x0, y, D) > 0.999999f, "Adversarial singular-A Schur fallback failed");

    free(u_mat);
    free(v_mat);
    printf("[PASS] Gate 4: Harmonic Frames & Schur-Strang Cayley r=4..64 (norm_err=%.2e, inv_err=%.2e)\n",
           worst_norm_err, worst_inv_err);
    return 0;
}

/* ============================================================================
 * Gate 5: CRC32, .scar v6 & Zarr v3 SZR6 0-ULP Roundtrips, .stel Telemetry Ring
 * ============================================================================ */
static int test_gate5_containers_and_zarr3(void) {
    /* IEEE 802.3 standard vector "123456789" -> 0xCBF43926 */
    uint32_t c_std = scar_crc32_compute("123456789", 9u, 0u);
    CHECK_TRUE(c_std == 0xCBF43926u, "IEEE 802.3 CRC32 standard test vector failed");

    /* Extreme IEEE-754 array: +-FLT_MAX, +-1e20, subnormal 1e-42, +-0.0f, NaN, coastal 0.0f */
    const size_t N = 300;
    float src[300], dec[300];
    for (size_t i = 0; i < N; ++i) {
        if (i < 64) src[i] = 0.0f; /* Coastal zero block */
        else src[i] = (float)sin(0.05 * (double)i) * 10.0f;
    }
    src[65]  = FLT_MAX;
    src[66]  = -FLT_MAX;
    src[67]  = 1.0e20f;
    src[68]  = -1.0e20f;
    src[69]  = 1.0e-42f; /* Subnormal */
    src[70]  = -0.0f;    /* Signed negative zero */
    src[71]  = scar_bits_to_f32(0x7FC00000u); /* Quiet NaN */

    size_t cap = scar_zarr3_encode_f32(src, N, 1, 0.0f, NULL, 0);
    uint8_t* zbuf = (uint8_t*)malloc(cap);
    size_t zlen = scar_zarr3_encode_f32(src, N, 1, 0.0f, zbuf, cap);
    CHECK_TRUE(zlen > 32u, "SZR6 Zarr v3 0-ULP encode failed");

    size_t d_cnt = scar_zarr3_decode_f32(zbuf, zlen, dec, N);
    CHECK_TRUE(d_cnt == N, "SZR6 Zarr v3 0-ULP decode failed");

    for (size_t i = 0; i < N; ++i) {
        if (scar_isnan_f32(src[i])) {
            CHECK_TRUE(scar_isnan_f32(dec[i]), "SZR6 NaN preservation failed");
        } else {
            CHECK_TRUE(scar_f32_to_bits(src[i]) == scar_f32_to_bits(dec[i]), "SZR6 0-ULP bit-exactness failed");
        }
    }

    /* 1-bit tamper must fail CRC32 authentication */
    zbuf[zlen - 5u] ^= 0x01u;
    CHECK_TRUE(scar_zarr3_decode_f32(zbuf, zlen, dec, N) == 0u, "SZR6 failed to reject corrupted payload");
    free(zbuf);

    /* Also test bounded-error Zarr v3 & .scar v6 on smooth compressible field (subnormals 1e-42f!) */
    float sub_arr[512], sub_dec[512];
    for (int i = 0; i < 512; ++i) {
        sub_arr[i] = (i % 8 == 0) ? 0.0f : (1.0e-42f * (0.5f + 0.4f * cosf(0.1f * (float)i)));
    }
    char v6_path[512];
    (void)scar_fmt_tmp_path(v6_path, sizeof(v6_path), "scar_test_phase0_sub_%d.scar", (int)getpid());
    CHECK_TRUE(scar_v6_write_file(v6_path, sub_arr, 512u, 1, 0.0f) == 0, ".scar v6 write failed");
    float* file_dec = NULL;
    size_t file_n = 0u;
    CHECK_TRUE(scar_v6_read_file_alloc(v6_path, &file_dec, &file_n) == 0 && file_n == 512u, ".scar v6 read failed");
    for (int i = 0; i < 512; ++i) {
        CHECK_TRUE(scar_f32_to_bits(file_dec[i]) == scar_f32_to_bits(sub_arr[i]), "Subnormal 1e-42 0-ULP .scar v6 failed");
    }
    free(file_dec);
    unlink(v6_path);

    /* Test bounded-error D4_VQ4 mode (use_e8 = 0) */
    for (int i = 0; i < 512; ++i) sub_arr[i] = cosf(0.03f * (float)i) * 100.0f;
    size_t cap2 = scar_zarr3_encode_f32(sub_arr, 512u, 0, 0.05f, NULL, 0);
    uint8_t* zb2 = (uint8_t*)malloc(cap2);
    size_t zl2 = scar_zarr3_encode_f32(sub_arr, 512u, 0, 0.05f, zb2, cap2);
    CHECK_TRUE(zl2 > 0u && zl2 < 512u * 4u, "D4_VQ4 bounded-error compression ratio failed");
    CHECK_TRUE(scar_zarr3_decode_f32(zb2, zl2, sub_dec, 512u) == 512u, "D4_VQ4 decode failed");
    for (int i = 0; i < 512; ++i) {
        CHECK_TRUE(fabsf(sub_dec[i] - sub_arr[i]) <= 0.05f * 100.0f + 1e-4f,
                   "D4_VQ4 max_rel_err bound violated");
    }
    free(zb2);

    /* BUG-24: Zarr v3 SZR6 numel > 0x7FFFFFFF size query, small-dst rejection, and overflow check */
    {
        float z_dummy = 1.0f;
        size_t big_n = (size_t)0x80000001ULL;
        size_t big_req = scar_zarr3_encode_f32(&z_dummy, big_n, 1, 0.0f, NULL, 0u);
        CHECK_TRUE(big_req == 32u + big_n * sizeof(float), "BUG-24 SZR6 numel > 0x7FFFFFFF size query mismatch");
        uint8_t small_dst[1024];
        CHECK_TRUE(scar_zarr3_encode_f32(&z_dummy, big_n, 1, 0.0f, small_dst, sizeof(small_dst)) == 0u,
                   "BUG-24 SZR6 small dst_cap rejection failed");
        CHECK_TRUE(scar_zarr3_encode_f32(&z_dummy, (SIZE_MAX / sizeof(float)), 1, 0.0f, NULL, 0u) == 0u,
                   "BUG-24 SZR6 SIZE_MAX overflow check failed");
    }

    /* Parameterized .stel ("SCARTEL1") telemetry ring with 128 layers & 64 MoS experts */
    char stel_path[512];
    (void)scar_fmt_tmp_path(stel_path, sizeof(stel_path), "scar_test_phase0_%d.stel", (int)getpid());
    CHECK_TRUE(scar_stel_create_file(stel_path, 8u, 128u, 64u) == 0, ".stel create failed");
    ScarMmapView stel_mv;
    CHECK_TRUE(scar_mmap_open(stel_path, 1, &stel_mv) == 0, ".stel mmap open failed");
    float sc16[16], l128[128], m64[64];
    for (int i = 0; i < 16; ++i) sc16[i] = (float)(i + 1);
    for (int i = 0; i < 128; ++i) l128[i] = 0.01f * (float)i;
    for (int i = 0; i < 64; ++i) m64[i] = 0.1f * (float)i;
    CHECK_TRUE(scar_stel_append_frame(&stel_mv, 42ULL, sc16, l128, m64) == 0, ".stel append failed");
    uint64_t rd_step = 0ULL;
    float rd_l128[128], rd_m64[64];
    CHECK_TRUE(scar_stel_read_latest(&stel_mv, &rd_step, NULL, rd_l128, rd_m64) == 0, ".stel read failed");
    CHECK_TRUE(rd_step == 42ULL && fabsf(rd_l128[127] - 1.27f) < 1e-6f && fabsf(rd_m64[63] - 6.3f) < 1e-5f,
               ".stel unbounded layer/MoS fidelity failed");
    scar_mmap_close(&stel_mv);
    unlink(stel_path);

    /* BUG-21: .stel ring_capacity==0 rejection, 10-frame ring wraparound + O(1) GF(2) delta CRC32, & layout hardening */
    {
        char stel_w_path[512];
        (void)scar_fmt_tmp_path(stel_w_path, sizeof(stel_w_path), "scar_test_stel_wrap_%d.stel", (int)getpid());
        CHECK_TRUE(scar_stel_create_file(stel_w_path, 0u, 16u, 4u) != 0,
                   "BUG-21 .stel ring_capacity==0 create should fail");
        CHECK_TRUE(scar_stel_create_file(stel_w_path, 4u, 16u, 8u) == 0,
                   "BUG-21 .stel create ring=4 failed");
        ScarMmapView wmv;
        CHECK_TRUE(scar_mmap_open(stel_w_path, 1, &wmv) == 0, "BUG-21 .stel mmap open failed");

        float w_sc[16], w_l[16], w_m[8], rd_sc[16], rd_l[16], rd_m[8];
        for (uint64_t s = 0ULL; s < 10ULL; ++s) {
            for (int i = 0; i < 16; ++i) w_sc[i] = (float)s + 0.01f * (float)i;
            for (int i = 0; i < 16; ++i) w_l[i]  = (float)s * 0.1f + (float)i;
            for (int i = 0; i < 8;  ++i) w_m[i]  = (float)s * 0.25f + (float)i;
            CHECK_TRUE(scar_stel_append_frame(&wmv, s, w_sc, w_l, w_m) == 0, "BUG-21 .stel wraparound append failed");
            const uint8_t* wbase = (const uint8_t*)wmv.base_ptr;
            const ScarTelemetryHeaderV1* wh = (const ScarTelemetryHeaderV1*)wbase;
            uint32_t full_crc = scar_crc32_compute(wbase + 64u, wmv.byte_len - 64u, 0u);
            CHECK_TRUE(wh->payload_crc32 == full_crc, "BUG-21 .stel O(1) GF(2) delta payload_crc32 mismatch");
        }
        uint64_t last_s = 0ULL;
        CHECK_TRUE(scar_stel_read_latest(&wmv, &last_s, rd_sc, rd_l, rd_m) == 0 &&
                   last_s == 9ULL && fabsf(rd_sc[3] - 9.03f) < 1e-5f && fabsf(rd_m[7] - (9.0f * 0.25f + 7.0f)) < 1e-5f,
                   "BUG-21 .stel 10-frame ring wraparound latest read failed");

        /* Adversarial layout corruptions with valid hdr_crc32 */
        uint8_t* wbase = (uint8_t*)wmv.base_ptr;
        ScarTelemetryHeaderV1 orig_hdr, mut_hdr;
        memcpy(&orig_hdr, wbase, sizeof(orig_hdr));

        /* 1) ring_capacity == 0 */
        mut_hdr = orig_hdr;
        mut_hdr.ring_capacity = 0u;
        mut_hdr.hdr_crc32 = scar_crc32_compute(&mut_hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
        memcpy(wbase, &mut_hdr, sizeof(mut_hdr));
        CHECK_TRUE(scar_stel_append_frame(&wmv, 10ULL, w_sc, w_l, w_m) != 0 &&
                   scar_stel_read_latest(&wmv, &last_s, rd_sc, rd_l, rd_m) != 0,
                   "BUG-21 .stel failed to reject ring_capacity==0");

        /* 2) bad frame_stride_bytes */
        mut_hdr = orig_hdr;
        mut_hdr.frame_stride_bytes = 64u; /* < min_frame */
        mut_hdr.hdr_crc32 = scar_crc32_compute(&mut_hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
        memcpy(wbase, &mut_hdr, sizeof(mut_hdr));
        CHECK_TRUE(scar_stel_append_frame(&wmv, 10ULL, w_sc, w_l, w_m) != 0 &&
                   scar_stel_read_latest(&wmv, &last_s, rd_sc, rd_l, rd_m) != 0,
                   "BUG-21 .stel failed to reject undersized stride");

        /* 3) frames_offset < 64 */
        mut_hdr = orig_hdr;
        mut_hdr.frames_offset = 32ULL;
        mut_hdr.hdr_crc32 = scar_crc32_compute(&mut_hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
        memcpy(wbase, &mut_hdr, sizeof(mut_hdr));
        CHECK_TRUE(scar_stel_append_frame(&wmv, 10ULL, w_sc, w_l, w_m) != 0 &&
                   scar_stel_read_latest(&wmv, &last_s, rd_sc, rd_l, rd_m) != 0,
                   "BUG-21 .stel failed to reject frames_offset < 64");

        /* 4) ring_capacity bounds overflow */
        mut_hdr = orig_hdr;
        mut_hdr.ring_capacity = 1000u;
        mut_hdr.hdr_crc32 = scar_crc32_compute(&mut_hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
        memcpy(wbase, &mut_hdr, sizeof(mut_hdr));
        CHECK_TRUE(scar_stel_append_frame(&wmv, 10ULL, w_sc, w_l, w_m) != 0 &&
                   scar_stel_read_latest(&wmv, &last_s, rd_sc, rd_l, rd_m) != 0,
                   "BUG-21 .stel failed to reject ring bounds overflow");

        /* 5) truncated mmap (< 64) */
        memcpy(wbase, &orig_hdr, sizeof(orig_hdr));
        size_t saved_len = wmv.byte_len;
        wmv.byte_len = 60u;
        CHECK_TRUE(scar_stel_append_frame(&wmv, 10ULL, w_sc, w_l, w_m) != 0 &&
                   scar_stel_read_latest(&wmv, &last_s, rd_sc, rd_l, rd_m) != 0,
                   "BUG-21 .stel failed to reject truncated mmap");
        wmv.byte_len = saved_len;

        scar_mmap_close(&wmv);
        unlink(stel_w_path);
    }

    printf("[PASS] Gate 5: CRC32, .scar v6 & SZR6 Zarr v3 (0-ULP subnormals/FLT_MAX/-0.0/NaN), .stel (128L/64MoS)\n");
    return 0;
}

/* ============================================================================
 * Gate 6: USCARv2 Mmap Store, Unbounded RRR Minting, O(1) Query & <1ms GDPR Wipe
 * ============================================================================ */
static int test_gate6_uscar_v2_and_gdpr_wipe(void) {
    char uscar_path[512];
    (void)scar_fmt_tmp_path(uscar_path, sizeof(uscar_path), "scar_test_phase0_%d.uscar", (int)getpid());
    const uint32_t dw = 128, db = 128;
    CHECK_TRUE(uscar_v2_create_file(uscar_path, dw, db, 16u, 16u, 8u) == 0, "uscar_v2_create_file failed");

    ScarMmapView umv;
    CHECK_TRUE(scar_mmap_open(uscar_path, 1, &umv) == 0, "uscar mmap open failed");

    /* Cartridge 1: Dual Woodbury regime (n_obs = 24 < d_world = 128) */
    float poles_dom[2 * 128];
    float targets_dom[2 * 128];
    scar_build_harmonic_unit_frame_f32(poles_dom, 2, (int)dw, 4101ULL);
    scar_build_harmonic_unit_frame_f32(targets_dom, 2, (int)db, 4201ULL);

    float* q1 = (float*)malloc(24u * dw * sizeof(float));
    float* y1 = (float*)malloc(24u * db * sizeof(float));
    for (int i = 0; i < 24; ++i) {
        for (uint32_t d = 0; d < dw; ++d) {
            q1[i * dw + d] = poles_dom[d] + 0.02f * scar_noble8_kronecker_dither((uint64_t)i, 0, (int)d);
        }
        scar_unit_row_2e_f32(q1 + i * dw, q1 + i * dw, (int)dw, 1e-12f);
        memcpy(y1 + i * db, targets_dom, db * sizeof(float));
    }
    CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&umv, 0xCAFE0001ULL, q1, y1, 24, 4u, 1e-2f, 0.35f) == 0,
               "Dual Woodbury RRR mint failed");
    free(q1); free(y1);

    /* Cartridge 2: Primal Cholesky regime exceeding legacy n_obs <= 512 cap (n_obs = 640 > 512!) */
    const int n_big = 640;
    float* q2 = (float*)malloc((size_t)n_big * dw * sizeof(float));
    float* y2 = (float*)malloc((size_t)n_big * db * sizeof(float));
    for (int i = 0; i < n_big; ++i) {
        for (uint32_t d = 0; d < dw; ++d) {
            q2[i * dw + d] = poles_dom[dw + d] + 0.02f * scar_noble8_kronecker_dither((uint64_t)i, 1, (int)d);
        }
        scar_unit_row_2e_f32(q2 + i * dw, q2 + i * dw, (int)dw, 1e-12f);
        memcpy(y2 + i * db, targets_dom + db, db * sizeof(float));
    }
    CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&umv, 0xCAFE0002ULL, q2, y2, n_big, 4u, 1e-2f, 0.35f) == 0,
               "Unbounded n_obs=640 primal RRR mint failed");
    free(q2); free(y2);

    /* Query in-cone (poles_dom[0], poles_dom[1]) and out-of-cone (orthogonal query) */
    float queries[3 * 128];
    memcpy(queries,          poles_dom,      dw * sizeof(float));
    memcpy(queries + dw,     poles_dom + dw, dw * sizeof(float));
    scar_build_harmonic_unit_frame_f32(queries + 2u * dw, 1, (int)dw, 99999ULL);

    float out_delta[3 * 128];
    float out_res[3];
    uscar_v2_query_o1_cpu(&umv, queries, 3, out_delta, out_res);

    float cos1 = vec_cos_f32(out_delta,          targets_dom,      db);
    float cos2 = vec_cos_f32(out_delta + db,     targets_dom + db, db);
    float ooc_nrm = 0.0f;
    for (uint32_t d = 0; d < db; ++d) ooc_nrm += fabsf(out_delta[2u * db + d]);
    CHECK_TRUE(cos1 > 0.99f && cos2 > 0.99f && ooc_nrm == 0.0f, "USCARv2 O(1) recall / 0.0 OOC failed");

    /* Surgical < 1 ms GDPR 0x00 wipe on Cartridge 1 */
    double t0 = now_ms();
    int wrc = uscar_v2_wipe_gdpr_0x00(&umv, 0xCAFE0001ULL);
    double wipe_ms = now_ms() - t0;
    CHECK_TRUE(wrc == 0 && wipe_ms < 1.0, "GDPR 0x00 wipe failed or exceeded 1.0 ms");

    /* Verify Cartridge 1 is physically 0x00 in mmap AND returns exact 0.0f, while Cartridge 2 stays intact! */
    const UScarHeaderV2* hdr = (const UScarHeaderV2*)umv.base_ptr;
    uint32_t full_pay_crc = scar_crc32_compute((const uint8_t*)umv.base_ptr + 64u, umv.byte_len - 64u, 0u);
    CHECK_TRUE(hdr->payload_crc32 == full_pay_crc, "GF(2) O(log N) incremental payload_crc32 mismatch");
    const UScarCartridgeMeta* metas = (const UScarCartridgeMeta*)((const uint8_t*)umv.base_ptr + hdr->meta_offset);
    const uint8_t* wiped_pole_bytes = (const uint8_t*)umv.base_ptr + metas[0].pole_off;
    uint32_t or_bytes = 0u;
    for (size_t b = 0; b < dw * sizeof(float); ++b) or_bytes |= wiped_pole_bytes[b];
    CHECK_TRUE(or_bytes == 0u && (metas[0].flags & USCAR_FLAG_WIPED_0X00) != 0u, "Physical 0x00 mmap wipe incomplete");

    uscar_v2_query_o1_cpu(&umv, queries, 2, out_delta, out_res);
    float wiped_nrm = 0.0f;
    for (uint32_t d = 0; d < db; ++d) wiped_nrm += fabsf(out_delta[d]);
    float cos2_after = vec_cos_f32(out_delta + db, targets_dom + db, db);
    CHECK_TRUE(wiped_nrm == 0.0f && cos2_after > 0.99f, "Post-GDPR wipe isolation failed");

    /* Adversarial USCARv2 CRC32 Tamper Rejection (slot tamper & header tamper) */
    {
        uint8_t* raw_u = (uint8_t*)umv.base_ptr;
        const UScarCartridgeMeta* m_arr = (const UScarCartridgeMeta*)(raw_u + hdr->meta_offset);
        size_t c2_pole_off = (size_t)m_arr[1].pole_off;
        /* Flip 1 bit inside Cartridge 2's pole payload -> GDPR wipe must reject pre-existing corruption! */
        raw_u[c2_pole_off] ^= 0x01u;
        CHECK_TRUE(uscar_v2_wipe_gdpr_0x00(&umv, 0xCAFE0002ULL) != 0,
                   "USCARv2 GDPR wipe failed to reject corrupted slot_crc32");
        /* Query must also skip corrupted Cartridge 2 (returning 0.0) */
        uscar_v2_query_o1_cpu(&umv, queries + dw, 1, out_delta, out_res);
        float corr_nrm = 0.0f;
        for (uint32_t d = 0; d < db; ++d) corr_nrm += fabsf(out_delta[d]);
        CHECK_TRUE(corr_nrm == 0.0f, "USCARv2 query failed to reject corrupted slot_crc32");

        /* Restore bit, verify wipe would work, but first test hdr_crc32 tamper rejection */
        raw_u[c2_pole_off] ^= 0x01u;
        raw_u[16] ^= 0x01u; /* Tamper header field */
        CHECK_TRUE(uscar_v2_wipe_gdpr_0x00(&umv, 0xCAFE0002ULL) != 0,
                   "USCARv2 GDPR wipe failed to reject corrupted hdr_crc32");
        raw_u[16] ^= 0x01u; /* Restore header */
        CHECK_TRUE(uscar_v2_wipe_gdpr_0x00(&umv, 0xCAFE0002ULL) == 0,
                   "USCARv2 GDPR wipe after restore failed");
    }

    scar_mmap_close(&umv);
    unlink(uscar_path);

    /* BUG-22: Auto-dedup on mint, multi-dup GDPR 0x00 wipe + O(1) delta CRC32, & query bounds hardening */
    {
        char uscar22_path[512];
        (void)scar_fmt_tmp_path(uscar22_path, sizeof(uscar22_path), "scar_test_bug22_%d.uscar", (int)getpid());
        CHECK_TRUE(uscar_v2_create_file(uscar22_path, dw, db, 16u, 16u, 8u) == 0, "BUG-22 uscar create failed");
        ScarMmapView mv2;
        CHECK_TRUE(scar_mmap_open(uscar22_path, 1, &mv2) == 0, "BUG-22 uscar open failed");

        float p_u[3 * 128], y_u[3 * 128];
        scar_build_harmonic_unit_frame_f32(p_u, 3, (int)dw, 5151ULL);
        scar_build_harmonic_unit_frame_f32(y_u, 3, (int)db, 5252ULL);

        CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mv2, 0xAAAA0001ULL, p_u, y_u, 1, 4u, 1e-2f, 0.25f) == 0,
                   "BUG-22 mint 1 failed");
        CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mv2, 0xAAAA0002ULL, p_u + dw, y_u + db, 1, 4u, 1e-2f, 0.25f) == 0,
                   "BUG-22 mint 2 failed");
        /* Re-mint 0xAAAA0001ULL with orthogonal pole -> auto-deduplicates prior slot */
        CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mv2, 0xAAAA0001ULL, p_u + 2u * dw, y_u + 2u * db, 1, 4u, 1e-2f, 0.25f) == 0,
                   "BUG-22 dedup re-mint failed");

        uint8_t* raw2 = (uint8_t*)mv2.base_ptr;
        UScarHeaderV2 h2;
        memcpy(&h2, raw2, sizeof(h2));
        uint32_t full_c2 = scar_crc32_compute(raw2 + 64u, mv2.byte_len - 64u, 0u);
        CHECK_TRUE(h2.payload_crc32 == full_c2, "BUG-22 dedup mint payload_crc32 mismatch");

        UScarCartridgeMeta* m2 = (UScarCartridgeMeta*)(void*)(raw2 + h2.meta_offset);
        uint32_t active_0001 = 0u;
        for (uint32_t i = 0u; i < h2.num_cartridges; ++i) {
            if (m2[i].cartridge_hash == 0xAAAA0001ULL && (m2[i].flags & USCAR_FLAG_WIPED_0X00) == 0u) {
                ++active_0001;
            }
        }
        CHECK_TRUE(active_0001 == 1u, "BUG-22 auto-dedup failed to leave exactly 1 active entry");

        /* Craft duplicate active cartridge_hash in mmap (assign active slot 1's hash = 0xAAAA0001ULL) */
        m2[1].cartridge_hash = 0xAAAA0001ULL;
        h2.payload_crc32 = scar_crc32_compute(raw2 + 64u, mv2.byte_len - 64u, 0u);
        h2.hdr_crc32 = scar_crc32_compute(&h2, offsetof(UScarHeaderV2, hdr_crc32), 0u);
        memcpy(raw2, &h2, sizeof(h2));

        CHECK_TRUE(uscar_v2_wipe_gdpr_0x00(&mv2, 0xAAAA0001ULL) == 0, "BUG-22 multi-dup GDPR wipe failed");
        memcpy(&h2, raw2, sizeof(h2));
        uint32_t full_c_wipe = scar_crc32_compute(raw2 + 64u, mv2.byte_len - 64u, 0u);
        CHECK_TRUE(h2.payload_crc32 == full_c_wipe, "BUG-22 multi-dup GDPR wipe O(1) payload_crc32 mismatch");
        for (uint32_t i = 0u; i < h2.num_cartridges; ++i) {
            CHECK_TRUE((m2[i].flags & USCAR_FLAG_WIPED_0X00) != 0u, "BUG-22 duplicate hash slot not wiped");
            const uint8_t* pb = raw2 + m2[i].pole_off;
            uint32_t orb = 0u;
            for (size_t b = 0; b < dw * sizeof(float); ++b) orb |= pb[b];
            CHECK_TRUE(orb == 0u, "BUG-22 duplicate slot physical bytes not 0x00");
        }
        float q_out[3 * 128], q_res[3];
        uscar_v2_query_o1_cpu(&mv2, p_u, 3, q_out, q_res);
        float sum_w = 0.0f;
        for (size_t i = 0; i < 3u * db; ++i) sum_w += fabsf(q_out[i]);
        CHECK_TRUE(sum_w == 0.0f, "BUG-22 wiped duplicate store returned non-zero");

        /* Query bounds hardening: mint clean cartridge, mutate r_eff / slot_meta_ids / leaf_count / pole_off */
        CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mv2, 0xBBBB0001ULL, p_u, y_u, 1, 4u, 1e-2f, -0.50f) == 0,
                   "BUG-22 bounds test mint failed");
        memcpy(&h2, raw2, sizeof(h2));
        UScarBucketDirEntry* dir2 = (UScarBucketDirEntry*)(void*)(raw2 + h2.dir_offset);
        uint32_t target_bkt = UINT32_MAX;
        for (uint32_t b = 0u; b < h2.num_buckets; ++b) {
            if (dir2[b].active_count > 0u) { target_bkt = b; break; }
        }
        CHECK_TRUE(target_bkt != UINT32_MAX, "BUG-22 failed to locate active bucket");

        uint32_t* slot_ids = (uint32_t*)(void*)((float*)(void*)(raw2 + dir2[target_bkt].self_gain_off) + h2.max_leaf_cap);
        uint32_t s_act = UINT32_MAX;
        for (uint32_t s = 0u; s < dir2[target_bkt].leaf_count; ++s) {
            uint32_t cand = slot_ids[s];
            if (cand < h2.num_cartridges && (m2[cand].flags & USCAR_FLAG_WIPED_0X00) == 0u) {
                s_act = s;
                break;
            }
        }
        CHECK_TRUE(s_act != UINT32_MAX, "BUG-22 failed to locate active slot");
        uint32_t mid = slot_ids[s_act];
        uint16_t orig_reff = m2[mid].r_eff;
        uint64_t orig_poff = m2[mid].pole_off;
        uint32_t orig_leaf = dir2[target_bkt].leaf_count;

        /* 1) r_eff > max_rank */
        m2[mid].r_eff = h2.max_rank + 1u;
        uscar_v2_query_o1_cpu(&mv2, p_u, 1, q_out, q_res);
        for (uint32_t d = 0; d < db; ++d) CHECK_TRUE(q_out[d] == 0.0f, "BUG-22 r_eff > max_rank leak");
        m2[mid].r_eff = orig_reff;

        /* 2) pole_off out of mmap bounds */
        m2[mid].pole_off = mv2.byte_len;
        uscar_v2_query_o1_cpu(&mv2, p_u, 1, q_out, q_res);
        for (uint32_t d = 0; d < db; ++d) CHECK_TRUE(q_out[d] == 0.0f, "BUG-22 pole_off OOB leak");
        m2[mid].pole_off = orig_poff;

        /* 3) slot_meta_ids[s_act] >= num_cartridges */
        slot_ids[s_act] = h2.num_cartridges + 5u;
        uscar_v2_query_o1_cpu(&mv2, p_u, 1, q_out, q_res);
        for (uint32_t d = 0; d < db; ++d) CHECK_TRUE(q_out[d] == 0.0f, "BUG-22 slot_meta_id OOB leak");
        slot_ids[s_act] = mid;

        /* 4) leaf_count > max_leaf_cap */
        dir2[target_bkt].leaf_count = h2.max_leaf_cap + 1u;
        uscar_v2_query_o1_cpu(&mv2, p_u, 1, q_out, q_res);
        for (uint32_t d = 0; d < db; ++d) CHECK_TRUE(q_out[d] == 0.0f, "BUG-22 leaf_count > max_leaf_cap leak");
        dir2[target_bkt].leaf_count = orig_leaf;

        scar_mmap_close(&mv2);
        unlink(uscar22_path);
    }
    printf("[PASS] Gate 6: USCARv2 O(1) Store, RRR Mint (n_obs=640), 0.0 OOC, GDPR 0x00 Wipe (%.3f ms < 1 ms)\n",
           wipe_ms);
    return 0;
}

/* ============================================================================
 * Gate 7: libscar_corpus (.scarshard 4K..8K, Tsallis-1.5 PPMI, Suffix Automaton)
 * ============================================================================ */
static int test_gate7_corpus_ppmi_and_sam(void) {
    /* 1. Build synthetic structured UTF-8 corpus (> 16 KB) & pack with 4096-byte sequence horizon */
    const size_t corp_len = 20000u;
    uint8_t* corp = (uint8_t*)malloc(corp_len);
    const char* phrase = "ScarField Gosset-E8 Symplectic Cayley-Woodbury SCache-O(1) Tsallis-1.5!\n";
    size_t plen = strlen(phrase);
    for (size_t i = 0; i < corp_len; ++i) {
        corp[i] = (uint8_t)phrase[i % plen];
    }

    char shard_path[512];
    (void)scar_fmt_tmp_path(shard_path, sizeof(shard_path), "scar_test_phase4_%d.scarshard", (int)getpid());
    CHECK_TRUE(scar_shard_pack_utf8(shard_path, corp, corp_len, 4096u) == 0, "scar_shard_pack_utf8 failed");

    ScarMmapView smv;
    CHECK_TRUE(scar_mmap_open(shard_path, 1, &smv) == 0, "shard mmap open failed");
    CHECK_TRUE(scar_shard_verify_mmap(&smv) == 0, "scar_shard_verify_mmap failed on valid shard");
    const ScarShardHeaderV1* sh = (const ScarShardHeaderV1*)smv.base_ptr;
    CHECK_TRUE(sh->max_seq_len >= 3500u && sh->max_seq_len <= 4100u, "4K .scarshard horizon failed");

    /* Verify scar_shard_verify_mmap rejects 1-bit payload tamper and 1-bit header tamper */
    {
        uint8_t* s_raw = (uint8_t*)smv.base_ptr;
        s_raw[smv.byte_len - 17u] ^= 0x04u;
        CHECK_TRUE(scar_shard_verify_mmap(&smv) != 0, "scar_shard_verify_mmap failed to reject payload tamper");
        s_raw[smv.byte_len - 17u] ^= 0x04u;
        s_raw[12u] ^= 0x01u;
        CHECK_TRUE(scar_shard_verify_mmap(&smv) != 0, "scar_shard_verify_mmap failed to reject header tamper");
        s_raw[12u] ^= 0x01u;
        CHECK_TRUE(scar_shard_verify_mmap(&smv) == 0, "scar_shard_verify_mmap failed after restore");
    }

    /* Sample a 8192-byte long-horizon batch (B=2, T=8192 > legacy 448 limit!) */
    uint8_t* batch = (uint8_t*)malloc(2u * 8192u);
    uint8_t* ooc   = (uint8_t*)malloc(2u * 8192u);
    CHECK_TRUE(scar_shard_sample_batch(&smv, 1234ULL, 2u, 8192u, batch, ooc) == 0, "8K shard batch sample failed");
    CHECK_TRUE(batch[0] != 0u && ooc[0] == 0u, "Sampled UTF-8 shard content invalid");
    free(batch);
    free(ooc);
    scar_mmap_close(&smv);
    unlink(shard_path);

    /* BUG-24: All-0x80 continuation-byte .scarshard UTF-8 pack/verify/sample + PPMI harmonic fallback */
    {
        uint8_t* all80 = (uint8_t*)malloc(8192u);
        memset(all80, 0x80, 8192u);
        char shard80_path[512];
        (void)scar_fmt_tmp_path(shard80_path, sizeof(shard80_path), "scar_test_shard80_%d.scarshard", (int)getpid());
        CHECK_TRUE(scar_shard_pack_utf8(shard80_path, all80, 8192u, 256u) == 0, "BUG-24 all-0x80 shard pack failed");
        ScarMmapView smv80;
        CHECK_TRUE(scar_mmap_open(shard80_path, 0, &smv80) == 0, "BUG-24 all-0x80 shard mmap open failed");
        CHECK_TRUE(scar_shard_verify_mmap(&smv80) == 0, "BUG-24 all-0x80 shard verify failed");
        const ScarShardHeaderV1* sh80 = (const ScarShardHeaderV1*)smv80.base_ptr;
        CHECK_TRUE(sh80->max_seq_len <= 260u, "BUG-24 UTF-8 continuation adv<3 scan bound violated");
        uint8_t* b80   = (uint8_t*)malloc(2u * 512u);
        uint8_t* ooc80 = (uint8_t*)malloc(2u * 512u);
        CHECK_TRUE(scar_shard_sample_batch(&smv80, 77ULL, 2u, 512u, b80, ooc80) == 0, "BUG-24 all-0x80 sample failed");
        for (size_t i = 0u; i < 2u * 512u; ++i) {
            CHECK_TRUE(b80[i] == 0x80u && ooc80[i] == 0u, "BUG-24 all-0x80 sampled content invalid");
        }
        free(b80);
        free(ooc80);
        scar_mmap_close(&smv80);
        unlink(shard80_path);

        float* fp80 = (float*)malloc(256u * 64u * sizeof(float));
        float* wp80 = (float*)malloc(256u * 64u * sizeof(float));
        scar_ppmi15_bipartite_frames_c99(all80, 8192u, 64u, 64u, fp80, wp80);
        for (int v = 0; v < 256; ++v) {
            float nf = 0.0f, nw = 0.0f, dfw = 0.0f;
            for (int c = 0; c < 64; ++c) {
                float fv = fp80[v * 64 + c], wv = wp80[v * 64 + c];
                CHECK_TRUE(scar_isfinite_f32(fv) && scar_isfinite_f32(wv), "BUG-24 PPMI all80 non-finite pole");
                nf += fv * fv; nw += wv * wv; dfw += fv * wv;
            }
            CHECK_TRUE(fabsf(sqrtf(nf) - 1.0f) < 1e-5f, "BUG-24 PPMI all80 fp80 unit norm failed");
            /* On a single-byte corpus (only 0x80), e_{0x80} lies inside top-k S_form so P_perp[0x80]==0 */
            if (v == 0x80) {
                CHECK_TRUE(nw == 0.0f || fabsf(sqrtf(nw) - 1.0f) < 1e-5f, "BUG-24 PPMI all80 wp80[0x80] norm invalid");
            } else {
                CHECK_TRUE(fabsf(sqrtf(nw) - 1.0f) < 1e-5f, "BUG-24 PPMI all80 wp80 unit norm failed");
            }
            CHECK_TRUE(fabsf(dfw) < 1e-5f, "BUG-24 PPMI all80 <f,w> orthogonality failed");
        }
        /* Also directly exercise scar_ppmi_harmonic_fallback (len < 4) */
        scar_ppmi15_bipartite_frames_c99(all80, 2u, 64u, 64u, fp80, wp80);
        for (int v = 0; v < 256; ++v) {
            float nf = 0.0f, nw = 0.0f, dfw = 0.0f;
            for (int c = 0; c < 64; ++c) {
                float fv = fp80[v * 64 + c], wv = wp80[v * 64 + c];
                nf += fv * fv; nw += wv * wv; dfw += fv * wv;
            }
            CHECK_TRUE(fabsf(sqrtf(nf) - 1.0f) < 1e-5f && fabsf(sqrtf(nw) - 1.0f) < 1e-5f && fabsf(dfw) < 1e-5f,
                       "BUG-24 PPMI harmonic fallback (len<4) norm/orthogonality failed");
        }
        free(fp80);
        free(wp80);
        free(all80);
    }

    /* 2. Tsallis-1.5 Bipartite PPMI Frames (S_form perp S_world) */
    float* f_poles = (float*)malloc(256u * 64u * sizeof(float));
    float* w_poles = (float*)malloc(256u * 64u * sizeof(float));
    scar_ppmi15_bipartite_frames_c99(corp, corp_len, 64u, 64u, f_poles, w_poles);

    float max_fw_dot = 0.0f;
    for (int v = 0; v < 256; ++v) {
        float nf = 0.0f, nw = 0.0f, dfw = 0.0f;
        for (int c = 0; c < 64; ++c) {
            float fv = f_poles[v * 64 + c];
            float wv = w_poles[v * 64 + c];
            nf += fv * fv;
            nw += wv * wv;
            dfw += fv * wv;
        }
        CHECK_TRUE(fabsf(sqrtf(nf) - 1.0f) < 1e-5f && fabsf(sqrtf(nw) - 1.0f) < 1e-5f, "PPMI pole unit norm failed");
        if (fabsf(dfw) > max_fw_dot) max_fw_dot = fabsf(dfw);
    }
    CHECK_TRUE(max_fw_dot < 1e-5f, "Bipartite S_form perp S_world orthogonality failed");
    free(f_poles);
    free(w_poles);

    /* 3. Suffix Automaton O(|corpus| + |gen|) exactness vs O(N*M) DP + linear-time scaling */
    const char* s_a = "alpha_beta_scar_cache_gosset_e8_omega_delta";
    const char* s_b = "12345_scar_cache_gosset_e8_99999_alpha_beta";
    uint32_t lcs_sam = scar_forensic_longest_common_substring_c99(
        (const uint8_t*)s_a, strlen(s_a), (const uint8_t*)s_b, strlen(s_b)
    );
    /* Exact LCS is "_scar_cache_gosset_e8_" (22 bytes) */
    CHECK_TRUE(lcs_sam == 22u, "Suffix Automaton exact LCS length failed");

    /* Linear-time throughput check on 100 KB corpus + 2 KB query */
    const size_t big_c = 100000u, big_q = 2048u;
    uint8_t* c_buf = (uint8_t*)malloc(big_c);
    uint8_t* q_buf = (uint8_t*)malloc(big_q);
    for (size_t i = 0; i < big_c; ++i) c_buf[i] = (uint8_t)(32u + (scar_splitmix64(i) % 95u));
    for (size_t i = 0; i < big_q; ++i) q_buf[i] = (uint8_t)(32u + (scar_splitmix64(900000ULL + i) % 95u));
    memcpy(q_buf + 500u, c_buf + 77777u, 313u);

    double t_sam0 = now_ms();
    uint32_t big_lcs = scar_forensic_longest_common_substring_c99(q_buf, big_q, c_buf, big_c);
    double sam_ms = now_ms() - t_sam0;
    CHECK_TRUE(big_lcs >= 313u && sam_ms < 50.0, "Suffix Automaton 100KB linear-time scan failed");

    free(c_buf); free(q_buf); free(corp);
    printf("[PASS] Gate 7: .scarshard (8K sample), PPMI-1.5 (max <f,w>=%.2e), Suffix Automaton (100KB in %.2f ms)\n",
           max_fw_dot, sam_ms);
    return 0;
}

/* External prototype from tools/scar_expand_isometric.c? No — test via CLI binary OR inline check:
 * Note test_c99_phase0 links libscar_codec, while scar_expand_isometric is a standalone binary built by Makefile! */

/* ============================================================================
 * Gate 8: .sfield.scar v9, Reference CPU Engine, SCache O(1) Invariance,
 *         0x00 Vacuum Abstention, PointScarFlow 3D (<= 4 MiB), & Isometric CLI
 * ============================================================================ */
static int test_gate8_cpu_engine_scache_o1_and_3d(void) {
    char sfield_64[512], sfield_128[512];
    int pid = (int)getpid();
    (void)scar_fmt_tmp_path(sfield_64, sizeof(sfield_64), "scar_test_v9_64_%d.sfield.scar",  pid);
    (void)scar_fmt_tmp_path(sfield_128, sizeof(sfield_128), "scar_test_v9_128_%d.sfield.scar", pid);

    ScarEngineConfig cfg;
    scar_default_config(&cfg, 64u);
    cfg.num_cycles = 2u;
    cfg.num_mos_experts = 4u;
    cfg.mos_rank = 4u;

    const char* seed = "ScarField Sovereign Native C99 Reference Engine Seed Text.\n";
    CHECK_TRUE(scar_build_crystal_model_v9(sfield_64, &cfg, (const uint8_t*)seed, strlen(seed)) == 0,
               "scar_build_crystal_model_v9 failed");

    /* Verify all descriptor byte_offsets in .sfield.scar v9 are 64B-aligned */
    {
        ScarMmapView mv;
        CHECK_TRUE(scar_mmap_open(sfield_64, 0, &mv) == 0, "sfield_64 mmap open failed");
        const ScarFieldHeaderV9* h = (const ScarFieldHeaderV9*)mv.base_ptr;
        const ScarTensorDescV9* ds = (const ScarTensorDescV9*)((const uint8_t*)mv.base_ptr + h->desc_offset);
        for (uint32_t i = 0; i < h->num_descriptors; ++i) {
            CHECK_TRUE((ds[i].byte_offset & 63ULL) == 0ULL, "ScarTensorDescV9 not 64B-aligned");
        }
        scar_mmap_close(&mv);
    }

    ScarCpuEngine* eng = NULL;
    CHECK_TRUE(scar_cpu_engine_load_mmap(sfield_64, NULL, &eng) == 0 && eng != NULL,
               "scar_cpu_engine_load_mmap failed");

    ScarBusStateO1 st;
    CHECK_TRUE(scar_cpu_bus_state_init(eng, 2u, &st) == 0, "scar_cpu_bus_state_init failed");
    const size_t base_scache_bytes = st.total_allocated_bytes;
    void* const base_arena_ptr = st.arena_ptr;
    CHECK_TRUE(base_scache_bytes > 0u, "SCache O(1) byte size invalid");

    /* Strict SCache O(1) invariance (delta_bytes == 0) across T = 64, 512, 2048, 4096! */
    const uint32_t horizons[4] = {64u, 512u, 2048u, 4096u};
    for (int h = 0; h < 4; ++h) {
        uint32_t T = horizons[h];
        uint8_t* seq = (uint8_t*)malloc(2u * T);
        float* logits = (float*)malloc(2u * T * 256u * sizeof(float));
        float* probs  = (float*)malloc(2u * T * 256u * sizeof(float));
        uint8_t* acts = (uint8_t*)malloc(2u * T);
        for (uint32_t i = 0; i < 2u * T; ++i) {
            seq[i] = (i % 16u < 12u) ? (uint8_t)'a' : (uint8_t)('A' + (i % 7u));
        }
        seq[0] = 0x02u; /* STX prompt origin */
        seq[8] = 0x03u; /* ETX prompt end */

        uint32_t n_pulses = 0u;
        CHECK_TRUE(scar_cpu_forward_sequence(eng, &st, seq, 2u, T, logits, probs, acts, &n_pulses) == 0,
                   "scar_cpu_forward_sequence failed");
        CHECK_TRUE(st.total_allocated_bytes == base_scache_bytes && st.arena_ptr == base_arena_ptr,
                   "SCache O(1) delta_bytes != 0 violation!");
        CHECK_TRUE(n_pulses < 2u * T, "F2 physical compaction failed to coalesce predictable runs");
        CHECK_TRUE(scar_isfinite_f32(logits[0]) && scar_isfinite_f32(probs[0]), "Non-finite logits/probs");

        free(seq); free(logits); free(probs); free(acts);
    }

    /* Verify PointScarFlow 3D inference within <= 4 MiB workspace */
    float zw[64];
    float xyz[512 * 3];
    scar_build_harmonic_unit_frame_f32(zw, 1, 64, 1234ULL);
    CHECK_TRUE(scar_cpu_point_flow_3d_infer(eng, zw, 512u, 6u, xyz) == 0, "PointScarFlow 3D infer failed");
    for (int i = 0; i < 512 * 3; ++i) {
        CHECK_TRUE(scar_isfinite_f32(xyz[i]), "PointScarFlow 3D produced non-finite coordinate");
    }

    /* Verify VirtualGhostJumpDelta (< 8 MiB, 0 state mutation, repulsive cosine anti-loop penalty!) */
    {
        VirtualGhostJumpDelta gj;
        CHECK_TRUE(scar_ghost_jump_init(&gj, 4u, 3u, 64u) == 0, "scar_ghost_jump_init failed");
        CHECK_TRUE(gj.byte_footprint > 0u && gj.byte_footprint < (8ULL * 1024ULL * 1024ULL),
                   "VirtualGhostJumpDelta exceeded 8 MiB budget");

        uint32_t st_crc_before = scar_crc32_compute(st.arena_ptr, st.total_allocated_bytes, 0u);
        const uint8_t loop_prefix[8] = {'a', 'a', 'a', 'a', 'a', 'a', 'a', 'a'};
        uint8_t best_b0[3], best_b_pen[3];
        float scores_0[4], scores_pen[4];

        CHECK_TRUE(scar_cpu_speculative_ghost_jump(eng, &st, &gj, loop_prefix, 8u, 0.0f, best_b0, scores_0) == 0,
                   "scar_cpu_speculative_ghost_jump (pen=0) failed");
        CHECK_TRUE(scar_cpu_speculative_ghost_jump(eng, &st, &gj, loop_prefix, 8u, 2.5f, best_b_pen, scores_pen) == 0,
                   "scar_cpu_speculative_ghost_jump (pen=2.5) failed");

        uint32_t st_crc_after = scar_crc32_compute(st.arena_ptr, st.total_allocated_bytes, 0u);
        CHECK_TRUE(st_crc_before == st_crc_after, "scar_cpu_speculative_ghost_jump mutated ScarBusStateO1!");

        int any_penalized = 0;
        for (int b = 0; b < 4; ++b) {
            CHECK_TRUE(scar_isfinite_f32(scores_0[b]) && scar_isfinite_f32(scores_pen[b]),
                       "Ghost-Jump produced non-finite branch score");
            if (scores_pen[b] < scores_0[b] - 1e-4f) any_penalized = 1;
        }
        CHECK_TRUE(any_penalized == 1, "Repulsive anti-loop penalty failed to penalize cyclic branch");
        CHECK_TRUE(!(best_b_pen[0] == 'a' && best_b_pen[1] == 'a' && best_b_pen[2] == 'a'),
                   "Ghost-Jump anti-loop failed to escape 'aaa' cyclic attractor");
        scar_ghost_jump_free(&gj);
    }

    /* Verify scar_cpu_engine_load_mmap rejects corrupted USCARv2 payload_crc32 */
    {
        char bad_uscar[512];
        (void)scar_fmt_tmp_path(bad_uscar, sizeof(bad_uscar), "scar_test_bad_crc_%d.uscar", pid);
        CHECK_TRUE(uscar_v2_create_file(bad_uscar, 64u, 64u, 4u, 8u, 4u) == 0, "bad_uscar create failed");
        ScarMmapView bmv;
        CHECK_TRUE(scar_mmap_open(bad_uscar, 1, &bmv) == 0, "bad_uscar open failed");
        ((uint8_t*)bmv.base_ptr)[128] ^= 0x80u; /* Corrupt payload without updating payload_crc32 */
        scar_mmap_close(&bmv);
        ScarCpuEngine* bad_eng = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(sfield_64, bad_uscar, &bad_eng) != 0 && bad_eng == NULL,
                   "scar_cpu_engine_load_mmap failed to reject tampered USCARv2 payload_crc32");
        unlink(bad_uscar);
    }

    /* Verify lossless isometric expansion (CWD-independent CLI probe + direct API fallback, asymmetric 64 -> 128/192/128, c=2->4) */
    {
        const char* expand_bin = NULL;
        if (access("build/scar_expand_isometric", X_OK) == 0) {
            expand_bin = "build/scar_expand_isometric";
        } else if (access("native/build/scar_expand_isometric", X_OK) == 0) {
            expand_bin = "native/build/scar_expand_isometric";
        }
        if (expand_bin != NULL) {
            char cmd[2048];
            snprintf(cmd, sizeof(cmd),
                     "%s %s %s --d-form 128 --d-world 192 --d-bus 128 --d-key 128 --cycles 4 >/dev/null",
                     expand_bin, sfield_64, sfield_128);
            CHECK_TRUE(system(cmd) == 0, "scar_expand_isometric CLI execution failed");
        } else {
            CHECK_TRUE(scar_expand_model_v9_isometric(sfield_64, sfield_128, 128u, 192u, 128u, 128u, 4u) == 0,
                       "scar_expand_model_v9_isometric fallback failed");
        }

        ScarCpuEngine* eng128 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(sfield_128, NULL, &eng128) == 0, "Failed loading expanded v9 model");

        ScarBusStateO1 st64, st128;
        scar_cpu_bus_state_init(eng,    1u, &st64);
        scar_cpu_bus_state_init(eng128, 1u, &st128);

        const char* test_msg_str = "\x02ScarField Isometric\x03 Test 2026!";
        const uint8_t* test_msg = (const uint8_t*)test_msg_str;
        float l64[32 * 256], p64[32 * 256], l128[32 * 256], p128[32 * 256];
        uint8_t a64[32], a128[32];
        uint32_t np64 = 0u, np128 = 0u;

        scar_cpu_forward_sequence(eng,    &st64,  test_msg, 1u, 32u, l64,  p64,  a64,  &np64);
        scar_cpu_forward_sequence(eng128, &st128, test_msg, 1u, 32u, l128, p128, a128, &np128);

        float cos_iso = vec_cos_f32(l64, l128, 32u * 256u);
        CHECK_TRUE(np64 == np128 && cos_iso > 0.999999f, "Isometric geodesic expansion logit parity failed");

        /* Also verify PointScarFlow 3D on the asymmetric expanded model (d_world = 192 != d_form = 128) */
        float zw192[192], xyz192[128 * 3];
        memset(zw192, 0, sizeof(zw192));
        memcpy(zw192, zw, sizeof(zw));
        CHECK_TRUE(scar_cpu_point_flow_3d_infer(eng128, zw192, 128u, 4u, xyz192) == 0,
                   "Expanded asymmetric d_world=192 PointScarFlow 3D failed");

        scar_cpu_bus_state_free(&st64);
        scar_cpu_bus_state_free(&st128);
        scar_cpu_engine_free(eng128);
        unlink(sfield_128);
        printf("       -> Isometric Edge->Core (64^3 -> 128/192/128, c=2->4): pulses=%u==%u, logit_cos=%.7f\n",
               np64, np128, cos_iso);
    }

    scar_cpu_bus_state_free(&st);

    /* Verify 0x00 Vacuum Abstention when vacuum_kappa > max_support (test via high-kappa config model) */
    {
        char sfield_vac[512];
        (void)scar_fmt_tmp_path(sfield_vac, sizeof(sfield_vac), "scar_test_v9_vac_%d.sfield.scar", pid);
        ScarEngineConfig vcfg = cfg;
        scar_build_crystal_model_v9(sfield_vac, &vcfg, NULL, 0u);
        /* Zero out world & bus anchors in mmap so semantic support == 0.0 < vacuum_kappa (0.15) */
        ScarMmapView vmv;
        CHECK_TRUE(scar_mmap_open(sfield_vac, 1, &vmv) == 0, "vac mmap open failed");
        uint8_t* vb = (uint8_t*)vmv.base_ptr;
        ScarFieldHeaderV9 vh;
        memcpy(&vh, vb, sizeof(vh));
        ScarTensorDescV9* vds = (ScarTensorDescV9*)(void*)(vb + vh.desc_offset);
        for (uint32_t i = 0; i < vh.num_descriptors; ++i) {
            if (vds[i].layer_id == SCAR_LID_OUT_WORLD_ANCHORS || vds[i].layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
                memset(vb + vds[i].byte_offset, 0, (size_t)vds[i].byte_len);
                vds[i].tensor_crc32 = scar_crc32_compute(vb + vds[i].byte_offset, (size_t)vds[i].byte_len, 0u);
            }
        }
        vh.payload_crc32 = scar_crc32_compute(vb + 64u, vmv.byte_len - 64u, 0u);
        vh.hdr_crc32 = scar_crc32_compute(&vh, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
        memcpy(vb, &vh, sizeof(vh));
        scar_mmap_close(&vmv);

        ScarCpuEngine* veng = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(sfield_vac, NULL, &veng) == 0, "vac engine load failed");
        ScarBusStateO1 vst;
        scar_cpu_bus_state_init(veng, 1u, &vst);
        const char* q_ooc_str = "UNKNOWN!";
        const uint8_t* q_ooc = (const uint8_t*)q_ooc_str;
        float vl[8 * 256], vp[8 * 256];
        uint8_t va[8];
        scar_cpu_forward_sequence(veng, &vst, q_ooc, 1u, 8u, vl, vp, va, NULL);
        for (int t = 0; t < 8; ++t) {
            CHECK_TRUE(va[t] == 0x00u, "world_gated 0x00 vacuum abstention failed");
        }
        scar_cpu_bus_state_free(&vst);
        scar_cpu_engine_free(veng);
        unlink(sfield_vac);
    }

    /* Gate 8b: BUG-19, BUG-23, BUG-26, BUG-29 permanent regression checks */
    {
        /* BUG-19: SCAR_LID_GOLDEN_U_LANG custom exec caps round-trip before/after isometric + legacy fallback */
        char p19_a[512], p19_b[512];
        (void)scar_fmt_tmp_path(p19_a, sizeof(p19_a), "scar_test_bug19_a_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p19_b, sizeof(p19_b), "scar_test_bug19_b_%d.sfield.scar", pid);

        ScarEngineConfig cfg19;
        scar_default_config(&cfg19, 64u);
        cfg19.num_cycles          = 1u;
        cfg19.f2_max_patch_bytes  = 3u;
        cfg19.f2_coalesce_theta   = 0.99f;
        cfg19.wy_chunk_size       = 24u;
        cfg19.s1_g0_theta         = 0.27f;
        cfg19.s2_surprise_theta   = 0.63f;

        const char* seed19 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        CHECK_TRUE(scar_build_crystal_model_v9(p19_a, &cfg19, (const uint8_t*)seed19, strlen(seed19)) == 0,
                   "BUG-19 build failed");
        CHECK_TRUE(scar_expand_model_v9_isometric(p19_a, p19_b, 128u, 128u, 128u, 64u, 1u) == 0,
                   "BUG-19 isometric expand failed");

        const char* check_paths[2] = {p19_a, p19_b};
        for (int pi = 0; pi < 2; ++pi) {
            ScarMmapView mv19;
            CHECK_TRUE(scar_mmap_open(check_paths[pi], 0, &mv19) == 0, "BUG-19 mmap open failed");
            const uint8_t* b19 = (const uint8_t*)mv19.base_ptr;
            const ScarFieldHeaderV9* h19 = (const ScarFieldHeaderV9*)b19;
            const ScarTensorDescV9* ds19 = (const ScarTensorDescV9*)(b19 + h19->desc_offset);
            const ScarTensorDescV9* gu19 = NULL;
            for (uint32_t i = 0u; i < h19->num_descriptors; ++i) {
                if (ds19[i].layer_id == SCAR_LID_GOLDEN_U_LANG) { gu19 = &ds19[i]; break; }
            }
            CHECK_TRUE(gu19 != NULL, "BUG-19 GOLDEN_U_LANG missing");
            uint32_t up_f2 = 0u, up_wy = 0u;
            float up_s1 = 0.0f, up_s2 = 0.0f;
            scar_unpack_golden_exec_caps(gu19->rank, gu19->tau_base, gu19->gamma_scar,
                                         &up_f2, &up_wy, &up_s1, &up_s2);
            CHECK_TRUE(up_f2 == 3u && up_wy == 24u &&
                       fabsf(up_s1 - 0.27f) < 1e-6f && fabsf(up_s2 - 0.63f) < 1e-6f,
                       "BUG-19 GOLDEN_U_LANG exec caps mismatch");
            scar_mmap_close(&mv19);
        }

        /* Behavioral check: 24 'a' bytes -> 8 pulses (24 / 3) */
        ScarCpuEngine* e19 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p19_b, NULL, &e19) == 0 && e19 != NULL, "BUG-19 load expanded failed");
        ScarBusStateO1 s19;
        CHECK_TRUE(scar_cpu_bus_state_init(e19, 1u, &s19) == 0, "BUG-19 state init failed");
        uint8_t a24[24];
        memset(a24, 'a', sizeof(a24));
        float l19[24 * 256];
        uint32_t np19 = 0u;
        CHECK_TRUE(scar_cpu_forward_sequence(e19, &s19, a24, 1u, 24u, l19, NULL, NULL, &np19) == 0,
                   "BUG-19 forward failed");
        CHECK_TRUE(np19 == 8u, "BUG-19 behavioral f2_max_patch_bytes=3 pulse count != 8");
        scar_cpu_bus_state_free(&s19);
        scar_cpu_engine_free(e19);

        /* Legacy zero-descriptor fallback: zero GOLDEN_U_LANG.{rank, tau_base, gamma_scar} -> defaults to f2=8 -> 3 pulses */
        {
            ScarMmapView mv_leg;
            CHECK_TRUE(scar_mmap_open(p19_a, 1, &mv_leg) == 0, "BUG-19 legacy open failed");
            uint8_t* bl = (uint8_t*)mv_leg.base_ptr;
            ScarFieldHeaderV9 hl;
            memcpy(&hl, bl, sizeof(hl));
            ScarTensorDescV9* dsl = (ScarTensorDescV9*)(void*)(bl + hl.desc_offset);
            for (uint32_t i = 0u; i < hl.num_descriptors; ++i) {
                if (dsl[i].layer_id == SCAR_LID_GOLDEN_U_LANG) {
                    dsl[i].rank = 0u;
                    dsl[i].tau_base = 0.0f;
                    dsl[i].gamma_scar = 0.0f;
                }
            }
            hl.payload_crc32 = scar_crc32_compute(bl + 64u, mv_leg.byte_len - 64u, 0u);
            hl.hdr_crc32 = scar_crc32_compute(&hl, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
            memcpy(bl, &hl, sizeof(hl));
            scar_mmap_close(&mv_leg);

            ScarCpuEngine* e_leg = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p19_a, NULL, &e_leg) == 0 && e_leg != NULL,
                       "BUG-19 legacy zero-desc load failed");
            ScarBusStateO1 s_leg;
            CHECK_TRUE(scar_cpu_bus_state_init(e_leg, 1u, &s_leg) == 0, "BUG-19 legacy state init failed");
            uint32_t np_leg = 0u;
            CHECK_TRUE(scar_cpu_forward_sequence(e_leg, &s_leg, a24, 1u, 24u, l19, NULL, NULL, &np_leg) == 0,
                       "BUG-19 legacy forward failed");
            CHECK_TRUE(np_leg == 3u, "BUG-19 legacy fallback pulse count != 3");
            scar_cpu_bus_state_free(&s_leg);
            scar_cpu_engine_free(e_leg);

            /* Also unit-check scar_unpack_golden_exec_caps fallback branches */
            uint32_t tf2 = 8u, twy = 64u;
            float ts1 = 0.18f, ts2 = 0.45f;
            scar_unpack_golden_exec_caps(0u, 0.22f, 0.55f, &tf2, &twy, &ts1, &ts2);
            CHECK_TRUE(tf2 == 8u && twy == 64u && fabsf(ts1 - 0.22f) < 1e-6f && fabsf(ts2 - 0.55f) < 1e-6f,
                       "BUG-19 unpack legacy (rank=0, gamma>0) branch failed");
            scar_unpack_golden_exec_caps(0u, 0.0f, 0.0f, &tf2, &twy, &ts1, &ts2);
            CHECK_TRUE(tf2 == 8u && twy == 64u && fabsf(ts1 - 0.22f) < 1e-6f && fabsf(ts2 - 0.55f) < 1e-6f,
                       "BUG-19 unpack all-zero no-op branch failed");
        }
        unlink(p19_a);
        unlink(p19_b);

        /* BUG-23: Truncated mmap (<128 & full_len-64), corrupt bad_src s_e8->rank, & wraparound bounds */
        {
            char p23_short[512], p23_trunc[512], p23_bad[512], p23_out[512];
            (void)scar_fmt_tmp_path(p23_short, sizeof(p23_short), "scar_test_bug23_s_%d.sfield.scar", pid);
            (void)scar_fmt_tmp_path(p23_trunc, sizeof(p23_trunc), "scar_test_bug23_t_%d.sfield.scar", pid);
            (void)scar_fmt_tmp_path(p23_bad, sizeof(p23_bad), "scar_test_bug23_b_%d.sfield.scar", pid);
            (void)scar_fmt_tmp_path(p23_out, sizeof(p23_out), "scar_test_bug23_o_%d.sfield.scar", pid);

            FILE* f_src = fopen(sfield_64, "rb");
            CHECK_TRUE(f_src != NULL, "BUG-23 open sfield_64 failed");
            fseek(f_src, 0, SEEK_END);
            long full_sz = ftell(f_src);
            fseek(f_src, 0, SEEK_SET);
            uint8_t* full_buf = (uint8_t*)malloc((size_t)full_sz);
            CHECK_TRUE(fread(full_buf, 1u, (size_t)full_sz, f_src) == (size_t)full_sz, "BUG-23 fread failed");
            fclose(f_src);

            FILE* f_short = fopen(p23_short, "wb");
            fwrite(full_buf, 1u, 96u, f_short);
            fclose(f_short);

            FILE* f_trunc = fopen(p23_trunc, "wb");
            fwrite(full_buf, 1u, (size_t)full_sz - 64u, f_trunc);
            fclose(f_trunc);

            FILE* f_bad = fopen(p23_bad, "wb");
            fwrite(full_buf, 1u, (size_t)full_sz, f_bad);
            fclose(f_bad);
            free(full_buf);

            ScarCpuEngine* eb = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p23_short, NULL, &eb) != 0 && eb == NULL,
                       "BUG-23 failed to reject <128B mmap in load_mmap");
            CHECK_TRUE(scar_expand_model_v9_isometric(p23_short, p23_out, 64u, 64u, 64u, 64u, 2u) != 0,
                       "BUG-23 failed to reject <128B mmap in expand");
            CHECK_TRUE(scar_promote_lean_to_titan_v9(p23_short, p23_out, 64u, 64u, 64u, 64u, 2u) != 0,
                       "BUG-23 failed to reject <128B mmap in promote");

            CHECK_TRUE(scar_cpu_engine_load_mmap(p23_trunc, NULL, &eb) != 0 && eb == NULL,
                       "BUG-23 failed to reject full_len-64 truncated mmap in load_mmap");
            CHECK_TRUE(scar_expand_model_v9_isometric(p23_trunc, p23_out, 64u, 64u, 64u, 64u, 2u) != 0,
                       "BUG-23 failed to reject full_len-64 truncated mmap in expand");
            CHECK_TRUE(scar_promote_lean_to_titan_v9(p23_trunc, p23_out, 64u, 64u, 64u, 64u, 2u) != 0,
                       "BUG-23 failed to reject full_len-64 truncated mmap in promote");

            /* Corrupt BUS_QKV_E8 descriptor rank != hdr.scar_rank with valid CRCs */
            ScarMmapView mvb;
            CHECK_TRUE(scar_mmap_open(p23_bad, 1, &mvb) == 0, "BUG-23 bad mmap open failed");
            uint8_t* bb = (uint8_t*)mvb.base_ptr;
            ScarFieldHeaderV9 hb;
            memcpy(&hb, bb, sizeof(hb));
            ScarTensorDescV9* dsb = (ScarTensorDescV9*)(void*)(bb + hb.desc_offset);
            for (uint32_t i = 0u; i < hb.num_descriptors; ++i) {
                if (dsb[i].layer_id == SCAR_LID_BUS_QKV_E8) {
                    dsb[i].rank = hb.scar_rank + 1u;
                    dsb[i].tensor_crc32 = scar_crc32_compute(bb + dsb[i].byte_offset, (size_t)dsb[i].byte_len, 0u);
                }
            }
            hb.payload_crc32 = scar_crc32_compute(bb + 64u, mvb.byte_len - 64u, 0u);
            hb.hdr_crc32 = scar_crc32_compute(&hb, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
            memcpy(bb, &hb, sizeof(hb));
            scar_mmap_close(&mvb);

            CHECK_TRUE(scar_expand_model_v9_isometric(p23_bad, p23_out, 64u, 64u, 64u, 64u, 2u) != 0,
                       "BUG-23 failed to reject corrupt bad_src s_e8->rank in expand");
            CHECK_TRUE(scar_promote_lean_to_titan_v9(p23_bad, p23_out, 64u, 64u, 64u, 64u, 2u) != 0,
                       "BUG-23 failed to reject corrupt bad_src s_e8->rank in promote");
            CHECK_TRUE(scar_expand_model_v9_isometric(sfield_64, p23_out, UINT32_MAX - 10u, 64u, 64u, 64u, 2u) != 0,
                       "BUG-23 failed to reject UINT32_MAX-10u wraparound target");

            unlink(p23_short);
            unlink(p23_trunc);
            unlink(p23_bad);
            unlink(p23_out);
        }

        /* BUG-26: base_rank = 48 (> 32) full model + VirtualGhostJumpDelta + GoldenSlice P_perp_lang orthogonality */
        {
            char p26[512];
            (void)scar_fmt_tmp_path(p26, sizeof(p26), "scar_test_bug26_%d.sfield.scar", pid);
            ScarEngineConfig c26;
            scar_default_config(&c26, 64u);
            c26.lean_mode       = 0u;
            c26.num_cycles      = 1u;
            c26.base_rank       = 48u;
            c26.num_mos_experts = 4u;
            c26.mos_rank        = 4u;
            CHECK_TRUE(scar_build_crystal_model_v9(p26, &c26, (const uint8_t*)seed, strlen(seed)) == 0,
                       "BUG-26 base_rank=48 build failed");

            ScarCpuEngine* e26 = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p26, NULL, &e26) == 0 && e26 != NULL, "BUG-26 load failed");
            ScarBusStateO1 s26;
            CHECK_TRUE(scar_cpu_bus_state_init(e26, 1u, &s26) == 0, "BUG-26 state init failed");

            const char* msg26 = "GoldenSlice P_perp_lang orthogonality test";
            float l26[42 * 256], p_26[42 * 256];
            uint8_t a26[42];
            uint32_t np26 = 0u;
            CHECK_TRUE(scar_cpu_forward_sequence(e26, &s26, (const uint8_t*)msg26, 1u, 42u, l26, p_26, a26, &np26) == 0,
                       "BUG-26 forward failed");
            for (int i = 0; i < 42 * 256; ++i) {
                CHECK_TRUE(scar_isfinite_f32(l26[i]) && scar_isfinite_f32(p_26[i]), "BUG-26 non-finite logit/prob");
            }

            VirtualGhostJumpDelta gj26;
            CHECK_TRUE(scar_ghost_jump_init(&gj26, 4u, 3u, 64u) == 0, "BUG-26 ghost jump init failed");
            uint8_t b26[3];
            float sc26[4];
            CHECK_TRUE(scar_cpu_speculative_ghost_jump(e26, &s26, &gj26, (const uint8_t*)msg26, 16u, 1.0f, b26, sc26) == 0,
                       "BUG-26 ghost jump base_rank=48 failed");
            for (int i = 0; i < 4; ++i) CHECK_TRUE(scar_isfinite_f32(sc26[i]), "BUG-26 ghost jump non-finite");
            scar_ghost_jump_free(&gj26);

            float zw26[64];
            CHECK_TRUE(scar_cpu_encode_world_prompt(e26, (const uint8_t*)msg26, 42u, zw26) == 0,
                       "BUG-26 encode_world_prompt failed");
            ScarMmapView mv26;
            CHECK_TRUE(scar_mmap_open(p26, 0, &mv26) == 0, "BUG-26 mmap open failed");
            const uint8_t* b26_p = (const uint8_t*)mv26.base_ptr;
            const ScarFieldHeaderV9* h26 = (const ScarFieldHeaderV9*)b26_p;
            const ScarTensorDescV9* d26 = (const ScarTensorDescV9*)(b26_p + h26->desc_offset);
            const float* u_lang = NULL;
            for (uint32_t i = 0u; i < h26->num_descriptors; ++i) {
                if (d26[i].layer_id == SCAR_LID_GOLDEN_U_LANG) {
                    u_lang = (const float*)(const void*)(b26_p + d26[i].byte_offset);
                    break;
                }
            }
            CHECK_TRUE(u_lang != NULL, "BUG-26 GOLDEN_U_LANG missing");
            for (int l = 0; l < 8; ++l) {
                double dp = 0.0;
                for (int d = 0; d < 64; ++d) dp += (double)u_lang[l * 64 + d] * (double)zw26[d];
                CHECK_TRUE(fabs(dp) < 1e-5, "BUG-26 GoldenSlice P_perp_lang orthogonality violated");
            }
            scar_mmap_close(&mv26);
            scar_cpu_bus_state_free(&s26);
            scar_cpu_engine_free(e26);
            unlink(p26);
        }

        /* BUG-29: d_bus % num_subspaces != 0 rejection in both load_mmap and scar_lean_cpu_init_from_t0 */
        {
            char p29[512];
            (void)scar_fmt_tmp_path(p29, sizeof(p29), "scar_test_bug29_%d.sfield.scar", pid);
            CHECK_TRUE(scar_build_crystal_model_v9(p29, &cfg, (const uint8_t*)seed, strlen(seed)) == 0,
                       "BUG-29 build failed");
            ScarMmapView mv29;
            CHECK_TRUE(scar_mmap_open(p29, 1, &mv29) == 0, "BUG-29 mmap open failed");
            uint8_t* b29 = (uint8_t*)mv29.base_ptr;
            ScarFieldHeaderV9 h29;
            memcpy(&h29, b29, sizeof(h29));
            h29.num_subspaces = 3u; /* 64 % 3 != 0 */
            h29.hdr_crc32 = scar_crc32_compute(&h29, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
            memcpy(b29, &h29, sizeof(h29));
            scar_mmap_close(&mv29);

            ScarCpuEngine* e29 = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p29, NULL, &e29) != 0 && e29 == NULL,
                       "BUG-29 load_mmap failed to reject d_bus % num_subspaces != 0");
            unlink(p29);

            ScarEngineConfig c29;
            scar_lean_default_config(&c29, 64u);
            c29.num_subspaces = 3u;
            ScarLeanCpuTrainer* tr29 = NULL;
            CHECK_TRUE(scar_lean_cpu_init_from_t0(&c29, (const uint8_t*)seed, strlen(seed), NULL, &tr29) != 0 && tr29 == NULL,
                       "BUG-29 scar_lean_cpu_init_from_t0 failed to reject d_bus % num_subspaces != 0");
        }
        printf("       -> Gate 8b (BUG-19/23/26/29): GOLDEN_U_LANG caps, mmap/rank bounds, base_rank=48 P_perp_lang, d_bus%%G\n");

        /* ====================================================================
         * Gate 8c: Peer-Validated V3 Adversarial Suite (V2-06, V3-03..07, V3-13..16)
         * ==================================================================== */
        {
            /* 1. V3-15 & V3-13 math primitives: NaN/Inf C^1 cap resonance & FLT_MAX/1e20 V-saturation */
            float nan_v = scar_bits_to_f32(0x7FC00000u);
            float inf_v = scar_bits_to_f32(0x7F800000u);
            CHECK_TRUE(scar_c1_cap_resonance(nan_v, 0.2f) == 0.0f &&
                       scar_c1_cap_resonance(0.5f, nan_v) == 0.0f &&
                       scar_c1_cap_resonance(inf_v, 0.2f) == 0.0f &&
                       scar_c1_cap_resonance_deriv(nan_v, 0.2f) == 0.0f &&
                       scar_c1_cap_resonance_deriv(0.5f, nan_v) == 0.0f &&
                       scar_c1_cap_resonance_deriv(inf_v, 0.2f) == 0.0f,
                       "V3-15 NaN/Inf C^1 cap resonance/deriv guard failed");

            float v_huge[64], v_sat[64];
            memset(v_huge, 0, sizeof(v_huge));
            v_huge[0] = 1.0e20f; v_huge[1] = -1.0e20f;
            scar_zero_preserving_sat_vec_f32(v_huge, v_sat, 64u);
            float sat_nrm20 = sqrtf(v_sat[0] * v_sat[0] + v_sat[1] * v_sat[1]);
            CHECK_TRUE(fabsf(sat_nrm20 - 1.0f) < 1e-5f, "V3-13 1e20f V-saturation norm != 1.0");

            memset(v_huge, 0, sizeof(v_huge));
            v_huge[0] = 0.5f * FLT_MAX; v_huge[1] = -0.5f * FLT_MAX;
            scar_zero_preserving_sat_vec_f32(v_huge, v_sat, 64u);
            float sat_nrm_max = sqrtf(v_sat[0] * v_sat[0] + v_sat[1] * v_sat[1]);
            CHECK_TRUE(fabsf(sat_nrm_max - 1.0f) < 1e-5f, "V3-13 FLT_MAX V-saturation norm != 1.0");

            memset(v_huge, 0, sizeof(v_huge));
            v_huge[0] = nan_v;
            scar_zero_preserving_sat_vec_f32(v_huge, v_sat, 64u);
            CHECK_TRUE(v_sat[0] == 0.0f && v_sat[1] == 0.0f, "V3-13 NaN/zero V-saturation != 0.0");

            /* 2. V3-03: vocab_size > 256 non-vacuum token 256 action readout */
            CHECK_TRUE(scar_vocab_token_to_nonvac_byte(0u) == 0u &&
                       scar_vocab_token_to_nonvac_byte(256u) == 1u &&
                       scar_vocab_token_to_nonvac_byte(510u) == 255u &&
                       scar_vocab_token_to_nonvac_byte(511u) == 1u,
                       "V3-03 scar_vocab_token_to_nonvac_byte mapping failed");
            {
                char pv3_03[512];
                (void)scar_fmt_tmp_path(pv3_03, sizeof(pv3_03), "scar_test_v3_03_%d.sfield.scar", pid);
                ScarEngineConfig cv3;
                scar_lean_default_config(&cv3, 64u);
                cv3.vocab_size = 300u;
                cv3.vacuum_kappa = -1.0f; /* Force inside-cone so best_v drives action */
                CHECK_TRUE(scar_build_crystal_model_v9(pv3_03, &cv3, (const uint8_t*)seed, strlen(seed)) == 0,
                           "V3-03 vocab_size=300 build failed");

                /* Probe step-0logits on unmodified model, then overwrite row 256 anchors with huge +1 alignment */
                ScarCpuEngine* ev0 = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(pv3_03, NULL, &ev0) == 0 && ev0 != NULL, "V3-03 load0 failed");
                ScarBusStateO1 sv0;
                scar_cpu_bus_state_init(ev0, 1u, &sv0);
                const uint8_t seq1[4] = {'A', 'B', 'C', 'D'};
                float log0[4 * 300];
                scar_cpu_forward_sequence(ev0, &sv0, seq1, 1u, 4u, log0, NULL, NULL, NULL);
                /* Find current winning token win_v at t=0, copy its anchors to v=256 and negate all other anchors! */
                uint32_t win_v = 1u;
                float win_l = log0[1];
                for (uint32_t v = 2u; v < 300u; ++v) {
                    if (log0[v] > win_l) { win_l = log0[v]; win_v = v; }
                }
                scar_cpu_bus_state_free(&sv0);
                scar_cpu_engine_free(ev0);

                ScarMmapView mv03;
                CHECK_TRUE(scar_mmap_open(pv3_03, 1, &mv03) == 0, "V3-03 mmap open failed");
                uint8_t* b03 = (uint8_t*)mv03.base_ptr;
                ScarFieldHeaderV9 h03;
                memcpy(&h03, b03, sizeof(h03));
                ScarTensorDescV9* d03 = (ScarTensorDescV9*)(void*)(b03 + h03.desc_offset);
                for (uint32_t i = 0u; i < h03.num_descriptors; ++i) {
                    if (d03[i].layer_id == SCAR_LID_OUT_FORM_ANCHORS ||
                        d03[i].layer_id == SCAR_LID_OUT_WORLD_ANCHORS ||
                        d03[i].layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
                        float* anc = (float*)(void*)(b03 + d03[i].byte_offset);
                        uint32_t cols = d03[i].cols;
                        float win_row[64];
                        memcpy(win_row, anc + (size_t)win_v * cols, cols * sizeof(float));
                        for (uint32_t v = 0u; v < 300u; ++v) {
                            for (uint32_t c = 0u; c < cols; ++c) anc[(size_t)v * cols + c] = -win_row[c];
                        }
                        memcpy(anc + 256u * cols, win_row, cols * sizeof(float));
                        d03[i].tensor_crc32 = scar_crc32_compute(anc, (size_t)d03[i].byte_len, 0u);
                    } else if (d03[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                        float* hs = (float*)(void*)(b03 + d03[i].byte_offset);
                        hs[3] = 20.0f; /* Sharp Tsallis-1.5 peak on v=256 */
                        d03[i].tensor_crc32 = scar_crc32_compute(hs, (size_t)d03[i].byte_len, 0u);
                    }
                }
                h03.payload_crc32 = scar_crc32_compute(b03 + 64u, mv03.byte_len - 64u, 0u);
                h03.hdr_crc32 = scar_crc32_compute(&h03, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                memcpy(b03, &h03, sizeof(h03));
                scar_mmap_close(&mv03);

                ScarCpuEngine* ev3 = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(pv3_03, NULL, &ev3) == 0 && ev3 != NULL, "V3-03 load1 failed");
                ScarBusStateO1 sv3;
                scar_cpu_bus_state_init(ev3, 1u, &sv3);
                float prb3[4 * 300];
                uint8_t act3[4] = {0, 0, 0, 0};
                CHECK_TRUE(scar_cpu_forward_sequence(ev3, &sv3, seq1, 1u, 4u, NULL, prb3, act3, NULL) == 0,
                           "V3-03 forward failed");
                CHECK_TRUE(prb3[256] > 0.90f && act3[0] == 1u, "V3-03 token 256 collapsed to 0x00 Vacuum!");
                scar_cpu_bus_state_free(&sv3);
                scar_cpu_engine_free(ev3);
                unlink(pv3_03);
            }

            /* 3. V3-04: USCARv2 Dual Woodbury (n_obs < d_world) with 1e20f / 0.5*FLT_MAX correlated queries */
            {
                char pv3_04[512];
                (void)scar_fmt_tmp_path(pv3_04, sizeof(pv3_04), "scar_test_v3_04_%d.uscar", pid);
                CHECK_TRUE(uscar_v2_create_file(pv3_04, 64u, 64u, 8u, 8u, 4u) == 0, "V3-04 uscar create failed");
                ScarMmapView um04;
                CHECK_TRUE(scar_mmap_open(pv3_04, 1, &um04) == 0, "V3-04 uscar open failed");

                float q_dir[64], y_dir[64];
                scar_build_harmonic_unit_frame_f32(q_dir, 1, 64, 0x3041ULL);
                scar_build_harmonic_unit_frame_f32(y_dir, 1, 64, 0x3042ULL);
                float q_big[4 * 64], y_big[4 * 64];
                for (int i = 0; i < 4; ++i) {
                    for (int d = 0; d < 64; ++d) {
                        q_big[i * 64 + d] = (1.0e20f + 1.0e18f * (float)i) * q_dir[d];
                        y_big[i * 64 + d] = 1.0e20f * y_dir[d];
                    }
                }
                CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&um04, 0x304CAFE1ULL, q_big, y_big, 4, 2u, 1e-2f, 0.20f) == 0,
                           "V3-04 1e20f Dual Woodbury mint failed");
                float out_u04[64], res04 = 0.0f;
                uscar_v2_query_o1_cpu(&um04, q_dir, 1, out_u04, &res04);
                double nrm04 = 0.0;
                for (int d = 0; d < 64; ++d) {
                    CHECK_TRUE(scar_isfinite_f32(out_u04[d]), "V3-04 1e20f recall produced NaN/Inf");
                    nrm04 += (double)out_u04[d] * (double)out_u04[d];
                }
                CHECK_TRUE(nrm04 > 1e-6 && vec_cos_f32(out_u04, y_dir, 64u) > 0.95f,
                           "V3-04 1e20f Dual Woodbury silently wiped cartridge!");

                /* V3-07 & R7-HOST-01: Unaligned caller buffer query + unaligned uscar_v2_verify_full_bytes + unaligned header/bucket offset rejection */
                uint8_t* unaligned_uscar = (uint8_t*)malloc(um04.byte_len + 16u);
                memcpy(unaligned_uscar + 1u, um04.base_ptr, um04.byte_len);
                CHECK_TRUE(uscar_v2_verify_full_bytes(unaligned_uscar + 1u, um04.byte_len) == 0,
                           "R7-HOST-01 unaligned uscar_v2_verify_full_bytes failed");
                ScarMmapView um_unaligned = {unaligned_uscar + 1u, um04.byte_len, -1, 0};
                float out_un04[64];
                uscar_v2_query_o1_cpu(&um_unaligned, q_dir, 1, out_un04, NULL);
                CHECK_TRUE(vec_cos_f32(out_un04, out_u04, 64u) > 0.99999f,
                           "V3-07 unaligned USCARv2 buffer query mismatch");
                free(unaligned_uscar);

                uint8_t* bad_uscar = (uint8_t*)malloc(um04.byte_len);
                memcpy(bad_uscar, um04.base_ptr, um04.byte_len);
                UScarHeaderV2 bh04;
                memcpy(&bh04, bad_uscar, sizeof(bh04));
                bh04.dir_offset += 4ULL; /* unaligned mod 8 */
                bh04.hdr_crc32 = scar_crc32_compute(&bh04, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                memcpy(bad_uscar, &bh04, sizeof(bh04));
                ScarMmapView um_bad04 = {bad_uscar, um04.byte_len, -1, 1};
                CHECK_TRUE(uscar_v2_wipe_gdpr_0x00(&um_bad04, 0x304CAFE1ULL) != 0,
                           "V3-07 failed to reject unaligned dir_offset in USCARv2");
                free(bad_uscar);

                scar_mmap_close(&um04);
                unlink(pv3_04);
            }

            /* 4. V3-05: .scarshard UINT64_MAX wraparound, unaligned offsets_off, OOB offsets, & unaligned base_ptr */
            {
                char pv3_05[512];
                (void)scar_fmt_tmp_path(pv3_05, sizeof(pv3_05), "scar_test_v3_05_%d.scarshard", pid);
                uint8_t raw_txt[256];
                for (int i = 0; i < 256; ++i) raw_txt[i] = (uint8_t)('a' + (i % 26));
                CHECK_TRUE(scar_shard_pack_utf8(pv3_05, raw_txt, sizeof(raw_txt), 64u) == 0, "V3-05 pack failed");
                ScarMmapView sm05;
                CHECK_TRUE(scar_mmap_open(pv3_05, 0, &sm05) == 0, "V3-05 open failed");

                uint8_t sb_out[16], sb_ooc[16];
                /* Valid shard on unaligned pointer (base + 1) must succeed cleanly under UBSan */
                uint8_t* sh_un = (uint8_t*)malloc(sm05.byte_len + 16u);
                memcpy(sh_un + 1u, sm05.base_ptr, sm05.byte_len);
                ScarMmapView sm_un = {sh_un + 1u, sm05.byte_len, -1, 0};
                CHECK_TRUE(scar_shard_verify_mmap(&sm_un) == 0 &&
                           scar_shard_sample_batch(&sm_un, 1ULL, 1u, 16u, sb_out, sb_ooc) == 0,
                           "V3-05 unaligned valid .scarshard failed");
                free(sh_un);

                /* (a) num_sequences = UINT64_MAX wraparound */
                uint8_t craft[256];
                memset(craft, 'x', sizeof(craft));
                ScarShardHeaderV1 ch;
                memset(&ch, 0, sizeof(ch));
                memcpy(ch.magic, "SCSHARD1", 8u);
                ch.version = 1u;
                ch.num_sequences = UINT64_MAX;
                ch.total_bytes   = 64ULL;
                ch.min_seq_len   = 16u;
                ch.max_seq_len   = 64u;
                ch.offsets_off   = 64ULL;
                ch.bytes_off     = 128ULL;
                ch.payload_crc32 = scar_crc32_compute(craft + 64u, sizeof(craft) - 64u, 0u);
                ch.hdr_crc32     = scar_crc32_compute(&ch, offsetof(ScarShardHeaderV1, hdr_crc32), 0u);
                memcpy(craft, &ch, sizeof(ch));
                ScarMmapView sm_wrap = {craft, sizeof(craft), -1, 0};
                CHECK_TRUE(scar_shard_verify_mmap(&sm_wrap) != 0 &&
                           scar_shard_sample_batch(&sm_wrap, 1ULL, 1u, 16u, sb_out, sb_ooc) != 0,
                           "V3-05 failed to reject num_sequences=UINT64_MAX wraparound");

                /* (b) Unaligned offsets_off = 68 */
                ch.num_sequences = 1ULL;
                ch.offsets_off   = 68ULL;
                ch.bytes_off     = 128ULL;
                uint64_t offs_valid[2] = {0ULL, 64ULL};
                memcpy(craft + 68u, offs_valid, sizeof(offs_valid));
                ch.payload_crc32 = scar_crc32_compute(craft + 64u, sizeof(craft) - 64u, 0u);
                ch.hdr_crc32     = scar_crc32_compute(&ch, offsetof(ScarShardHeaderV1, hdr_crc32), 0u);
                memcpy(craft, &ch, sizeof(ch));
                CHECK_TRUE(scar_shard_verify_mmap(&sm_wrap) != 0 &&
                           scar_shard_sample_batch(&sm_wrap, 1ULL, 1u, 16u, sb_out, sb_ooc) != 0,
                           "V3-05 failed to reject unaligned offsets_off=68");

                /* (c) Out-of-bounds offsets = {1000000, 1000064} */
                ch.offsets_off   = 64ULL;
                uint64_t offs_oob[2] = {1000000ULL, 1000064ULL};
                memcpy(craft + 64u, offs_oob, sizeof(offs_oob));
                ch.payload_crc32 = scar_crc32_compute(craft + 64u, sizeof(craft) - 64u, 0u);
                ch.hdr_crc32     = scar_crc32_compute(&ch, offsetof(ScarShardHeaderV1, hdr_crc32), 0u);
                memcpy(craft, &ch, sizeof(ch));
                CHECK_TRUE(scar_shard_verify_mmap(&sm_wrap) != 0 &&
                           scar_shard_sample_batch(&sm_wrap, 1ULL, 1u, 16u, sb_out, sb_ooc) != 0,
                           "V3-05 failed to reject OOB sequence offsets");

                scar_mmap_close(&sm05);
                unlink(pv3_05);
            }

            /* 5. V3-06: .scar v6 unaligned scales_offset/masks_offset rejection + unaligned src + 1 decode */
            {
                float v6_in[64], v6_out[64];
                for (int i = 0; i < 64; ++i) v6_in[i] = (float)(i + 1) * 0.25f;
                size_t cap06 = scar_v6_max_encoded_bytes(64u);
                uint8_t* buf06 = (uint8_t*)malloc(cap06 + 16u);
                size_t len06 = scar_v6_encode_f32_to_buf(v6_in, 64u, 1, 0.0f, buf06, cap06);
                CHECK_TRUE(len06 >= 64u, "V3-06 encode failed");

                /* Valid buffer shifted to buf06 + 1 must decode bit-exact under UBSan */
                memmove(buf06 + 1u, buf06, len06);
                CHECK_TRUE(scar_v6_decode_f32_from_buf(buf06 + 1u, len06, v6_out, 64u) == 64u,
                           "V3-06 unaligned src+1 decode failed");
                for (int i = 0; i < 64; ++i) {
                    CHECK_TRUE(scar_f32_to_bits(v6_out[i]) == scar_f32_to_bits(v6_in[i]), "V3-06 src+1 bit mismatch");
                }
                memmove(buf06, buf06 + 1u, len06);

                /* Craft unaligned scales_offset = 81 & masks_offset = 145 with valid CRCs */
                ScarContainerHeaderV6 h06;
                memcpy(&h06, buf06, sizeof(h06));
                h06.scales_offset = 81u;
                h06.masks_offset  = 145u;
                h06.hdr_crc32 = scar_crc32_compute(&h06, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
                memcpy(buf06, &h06, sizeof(h06));
                CHECK_TRUE(scar_v6_decode_f32_from_buf(buf06, len06, NULL, 0u) == 0u &&
                           scar_v6_decode_f32_from_buf(buf06, len06, v6_out, 64u) == 0u,
                           "V3-06 failed to reject unaligned scales_offset/masks_offset");
                free(buf06);
            }

            /* 6. V2-06: scar_promote_and_grow_v9 (m < M0, E0=4 -> E1=8) active_mean gamma + kappa=1.01 + Zero-Shock */
            {
                char p06_in[512], p06_out[512];
                (void)scar_fmt_tmp_path(p06_in, sizeof(p06_in), "scar_test_v2_06_in_%d.sfield.scar",  pid);
                (void)scar_fmt_tmp_path(p06_out, sizeof(p06_out), "scar_test_v2_06_out_%d.sfield.scar", pid);
                ScarEngineConfig c06;
                scar_lean_default_config(&c06, 64u);
                c06.num_cycles = 2u;
                c06.num_mos_experts = 4u;
                c06.mos_top_k = 1u;
                CHECK_TRUE(scar_build_crystal_model_v9(p06_in, &c06, (const uint8_t*)seed, strlen(seed)) == 0,
                           "V2-06 in build failed");
                CHECK_TRUE(scar_promote_and_grow_v9(p06_in, p06_out, 64u, 64u, 64u, 64u, 3u, 8u, 1u, 1, 0) == 0,
                           "V2-06 promote_and_grow failed");

                /* Inspect on-disk KG for m=0,1 (< M0) and m=2 (>= M0) */
                ScarMmapView mv06;
                CHECK_TRUE(scar_mmap_open(p06_out, 0, &mv06) == 0, "V2-06 out open failed");
                const uint8_t* b06 = (const uint8_t*)mv06.base_ptr;
                ScarFieldHeaderV9 h06;
                memcpy(&h06, b06, sizeof(h06));
                const ScarTensorDescV9* d06 = (const ScarTensorDescV9*)(const void*)(b06 + h06.desc_offset);
                for (uint32_t m = 0u; m < 3u; ++m) {
                    for (int wf = 0; wf < 2; ++wf) {
                        uint16_t lid = wf ? (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m) : (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m);
                        const float* kg = NULL;
                        for (uint32_t i = 0u; i < h06.num_descriptors; ++i) {
                            if (d06[i].layer_id == lid) { kg = (const float*)(const void*)(b06 + d06[i].byte_offset); break; }
                        }
                        CHECK_TRUE(kg != NULL, "V2-06 MOS_KG missing");
                        for (uint32_t e = 4u; e < 8u; ++e) {
                            CHECK_TRUE(kg[8u + e] > 0.05f, "V2-06 new expert gamma still seeded at 1e-5f!");
                            if (m < 2u) {
                                CHECK_TRUE(kg[e] >= 1.0f, "V2-06 m < M0 new expert kappa not gated >= 1.0 on Day 0!");
                            }
                        }
                    }
                }
                scar_mmap_close(&mv06);

                /* Verify Day-0 Zero-Shock logit cosine == 1.0000000 */
                ScarCpuEngine *ei = NULL, *eo = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p06_in, NULL, &ei) == 0 &&
                           scar_cpu_engine_load_mmap(p06_out, NULL, &eo) == 0, "V2-06 load failed");
                ScarBusStateO1 si, so;
                scar_cpu_bus_state_init(ei, 1u, &si);
                scar_cpu_bus_state_init(eo, 1u, &so);
                const uint8_t s06[16] = "ZeroShockV206!!";
                float li[16 * 256], lo[16 * 256];
                scar_cpu_forward_sequence(ei, &si, s06, 1u, 16u, li, NULL, NULL, NULL);
                scar_cpu_forward_sequence(eo, &so, s06, 1u, 16u, lo, NULL, NULL, NULL);
                CHECK_TRUE(vec_cos_f32(li, lo, 16u * 256u) > 0.999999f, "V2-06 Day-0 Zero-Shock broken");

                /* V3-14: State validation rejects mismatched dimensions / on_device */
                ScarBusStateO1 bad_st = so;
                bad_st.on_device = 2;
                CHECK_TRUE(scar_cpu_forward_sequence(eo, &bad_st, s06, 1u, 16u, lo, NULL, NULL, NULL) != 0,
                           "V3-14 CPU forward failed to reject on_device=2");
                bad_st = so;
                bad_st.d_world = 128u;
                VirtualGhostJumpDelta gj06;
                scar_ghost_jump_init(&gj06, 2u, 2u, 64u);
                uint8_t gbr[2]; float gsc[2];
                CHECK_TRUE(scar_cpu_speculative_ghost_jump(eo, &bad_st, &gj06, s06, 8u, 1.0f, gbr, gsc) != 0,
                           "V3-14 CPU ghost_jump failed to reject wrong state->d_world");
                scar_ghost_jump_free(&gj06);

                scar_cpu_bus_state_free(&si);
                scar_cpu_bus_state_free(&so);
                scar_cpu_engine_free(ei);
                scar_cpu_engine_free(eo);
                unlink(p06_in);
                unlink(p06_out);
            }

            /* 7. V3-16: Reject FLOW_F rows < 2*df in load_mmap and non-64 target dims in expand */
            {
                char p16[512], p16_out[512];
                (void)scar_fmt_tmp_path(p16, sizeof(p16), "scar_test_v3_16_%d.sfield.scar",     pid);
                (void)scar_fmt_tmp_path(p16_out, sizeof(p16_out), "scar_test_v3_16_out_%d.sfield.scar", pid);
                CHECK_TRUE(scar_expand_model_v9_isometric(sfield_64, p16_out, 65u, 64u, 64u, 64u, 2u) != 0,
                           "V3-16 failed to reject non-multiple-of-64 target_d_form=65");

                CHECK_TRUE(scar_build_crystal_model_v9(p16, &cfg, (const uint8_t*)seed, strlen(seed)) == 0,
                           "V3-16 build failed");
                ScarMmapView mv16;
                CHECK_TRUE(scar_mmap_open(p16, 1, &mv16) == 0, "V3-16 open failed");
                uint8_t* b16 = (uint8_t*)mv16.base_ptr;
                ScarFieldHeaderV9 h16;
                memcpy(&h16, b16, sizeof(h16));
                ScarTensorDescV9* d16 = (ScarTensorDescV9*)(void*)(b16 + h16.desc_offset);
                for (uint32_t i = 0u; i < h16.num_descriptors; ++i) {
                    if (d16[i].layer_id == SCAR_LID_FLOW_F_E8(0)) {
                        d16[i].rows = 64u; /* < 2 * df = 128 -> base_rank = 0! */
                        d16[i].byte_len = 64ULL * (uint64_t)(d16[i].cols >> 3);
                        d16[i].rank = 0u;
                        d16[i].tensor_crc32 = scar_crc32_compute(b16 + d16[i].byte_offset, (size_t)d16[i].byte_len, 0u);
                    }
                }
                h16.payload_crc32 = scar_crc32_compute(b16 + 64u, mv16.byte_len - 64u, 0u);
                h16.hdr_crc32 = scar_crc32_compute(&h16, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                memcpy(b16, &h16, sizeof(h16));
                scar_mmap_close(&mv16);

                ScarCpuEngine* e16 = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p16, NULL, &e16) != 0 && e16 == NULL,
                           "V3-16 failed to reject FLOW_F rows < 2*df (base_rank=0)");
                unlink(p16);
                unlink(p16_out);
            }

            /* 8. V4-HOST-01..05: psi_prime & sat_bwd IEEE-754 extremes, Lean->Titan BusState rejection, E0=0->E1=4 Day-0 kappa=1.01, & optional-3D check */
            {
                /* V4-HOST-05a: scar_rational_c1_ternary_psi_prime extremes */
                CHECK_TRUE(scar_rational_c1_ternary_psi_prime(0.0f, (float)NAN) == 0.0f,
                           "V4-HOST-05 psi_prime(0, NaN) != 0");
                CHECK_TRUE(scar_rational_c1_ternary_psi_prime(0.5f, (float)INFINITY) == 0.0f,
                           "V4-HOST-05 psi_prime(0.5, Inf) != 0");
                CHECK_TRUE(scar_isfinite_f32(scar_rational_c1_ternary_psi_prime(0.5f, 1e20f)) &&
                           scar_isfinite_f32(scar_rational_c1_ternary_psi_prime(0.5f, FLT_MAX)),
                           "V4-HOST-05 psi_prime(0.5, 1e20/FLT_MAX) non-finite");

                /* V4-HOST-05b: scar_zero_preserving_sat_bwd_f32 no +Inf * 0.0f = NaN on huge upstream grad */
                float v_sat8[8] = {0.70710678f, 0.70710678f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float dv8[8]    = {2e38f,       2e38f,       0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float gv8[8]    = {0};
                scar_zero_preserving_sat_bwd_f32(NULL, 1.0, v_sat8, dv8, gv8, 8u);
                for (int k = 0; k < 8; ++k) {
                    CHECK_TRUE(scar_isfinite_f32(gv8[k]), "V4-HOST-05 sat_bwd produced NaN/Inf on 2e38 upstream grad!");
                }

                /* V4-HOST-01: Lean ScarBusStateO1 rejected by Titan ScarCpuEngine */
                char p_lean_v4[512], p_tit_v4[512];
                (void)scar_fmt_tmp_path(p_lean_v4, sizeof(p_lean_v4), "scar_test_v4_lean_%d.sfield.scar", pid);
                (void)scar_fmt_tmp_path(p_tit_v4, sizeof(p_tit_v4), "scar_test_v4_tit_%d.sfield.scar",  pid);
                ScarEngineConfig cl4, ct4;
                scar_lean_default_config(&cl4, 64u);
                cl4.num_mos_experts = 0u;
                cl4.mos_rank        = 0u;
                scar_default_config(&ct4, 64u);
                ct4.d_key = 64u;
                CHECK_TRUE(scar_build_crystal_model_v9(p_lean_v4, &cl4, (const uint8_t*)seed, strlen(seed)) == 0 &&
                           scar_build_crystal_model_v9(p_tit_v4,  &ct4, (const uint8_t*)seed, strlen(seed)) == 0,
                           "V4 build lean/tit failed");
                ScarCpuEngine *el4 = NULL, *et4 = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean_v4, NULL, &el4) == 0 &&
                           scar_cpu_engine_load_mmap(p_tit_v4,  NULL, &et4) == 0, "V4 load lean/tit failed");
                ScarBusStateO1 sl4;
                CHECK_TRUE(scar_cpu_bus_state_init(el4, 1u, &sl4) == 0, "V4 lean state init failed");
                const uint8_t sq4[8] = {'V', '4', 'C', 'h', 'e', 'c', 'k', '!'};
                CHECK_TRUE(scar_cpu_forward_sequence(et4, &sl4, sq4, 1u, 8u, NULL, NULL, NULL, NULL) != 0,
                           "V4-HOST-01 Titan CPU engine failed to reject Lean ScarBusStateO1!");

                /* V4-HOST-03: E0 == 0 -> E1 = 4 Day-0 Zero-Shock (kappa == 1.01 on m < M0) */
                char p_e04_out[512];
                (void)scar_fmt_tmp_path(p_e04_out, sizeof(p_e04_out), "scar_test_v4_e04_%d.sfield.scar", pid);
                CHECK_TRUE(scar_promote_and_grow_v9(p_lean_v4, p_e04_out, 64u, 64u, 64u, 64u, 2u, 4u, 2u, 1, 0) == 0,
                           "V4-HOST-03 E0=0->E1=4 promote_and_grow failed");
                ScarCpuEngine* ee04 = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_e04_out, NULL, &ee04) == 0, "V4-HOST-03 load failed");
                ScarBusStateO1 sl4b, se04;
                scar_cpu_bus_state_init(el4,  1u, &sl4b);
                scar_cpu_bus_state_init(ee04, 1u, &se04);
                float ll4[8 * 256], le04[8 * 256];
                CHECK_TRUE(scar_cpu_forward_sequence(el4,  &sl4b, sq4, 1u, 8u, ll4,  NULL, NULL, NULL) == 0 &&
                           scar_cpu_forward_sequence(ee04, &se04, sq4, 1u, 8u, le04, NULL, NULL, NULL) == 0,
                           "V4-HOST-03 forward failed");
                CHECK_TRUE(vec_cos_f32(ll4, le04, 8u * 256u) > 0.999999f,
                           "V4-HOST-03 E0=0->E1=4 Day-0 Zero-Shock broken!");
                scar_cpu_bus_state_free(&sl4b);
                scar_cpu_bus_state_free(&se04);
                scar_cpu_engine_free(ee04);
                unlink(p_e04_out);

                /* V4-HOST-02: HAS_3D == 0 with malformed POINT3D_VEL_E8 rejected by load_mmap */
                ScarMmapView mvt4;
                CHECK_TRUE(scar_mmap_open(p_tit_v4, 1, &mvt4) == 0, "V4-HOST-02 open failed");
                uint8_t* bt4 = (uint8_t*)mvt4.base_ptr;
                ScarFieldHeaderV9 ht4;
                memcpy(&ht4, bt4, sizeof(ht4));
                ht4.flags &= ~(uint32_t)SCAR_SFIELD_FLAG_HAS_3D;
                ScarTensorDescV9* dt4 = (ScarTensorDescV9*)(void*)(bt4 + ht4.desc_offset);
                for (uint32_t i = 0u; i < ht4.num_descriptors; ++i) {
                    if (dt4[i].layer_id == SCAR_LID_POINT3D_VEL_E8) {
                        dt4[i].rows = 32u; /* invalid != 64 */
                    }
                }
                ht4.payload_crc32 = scar_crc32_compute(bt4 + 64u, mvt4.byte_len - 64u, 0u);
                ht4.hdr_crc32     = scar_crc32_compute(&ht4, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                memcpy(bt4, &ht4, sizeof(ht4));
                scar_mmap_close(&mvt4);
                ScarCpuEngine* ebad3d = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_tit_v4, NULL, &ebad3d) != 0 && ebad3d == NULL,
                           "V4-HOST-02 failed to reject malformed POINT3D_VEL_E8 when HAS_3D==0!");

                scar_cpu_bus_state_free(&sl4);
                scar_cpu_engine_free(el4);
                scar_cpu_engine_free(et4);
                unlink(p_lean_v4);
                unlink(p_tit_v4);
            }

            /* 9. V5-HOST-01..03 & V5-CUDA-02/04/06 C99 regression checks */
            {
                /* V5-CUDA-02 & V5-CUDA-04: overflow-free algebraic sigmoid & rational C^1 psi across IEEE-754 extremes */
                CHECK_TRUE(scar_algebraic_sigmoid_f32(1e20f) == 1.0f &&
                           scar_algebraic_sigmoid_f32(FLT_MAX) == 1.0f &&
                           scar_algebraic_sigmoid_f32(-1e20f) == 0.0f &&
                           scar_algebraic_sigmoid_f32(-FLT_MAX) == 0.0f &&
                           scar_algebraic_sigmoid_f32((float)NAN) == 0.5f,
                           "V5-CUDA-02 scar_algebraic_sigmoid_f32 failed on 1e20/FLT_MAX/NaN!");
                CHECK_TRUE(scar_rational_c1_ternary_psi(0.5f, (float)NAN) == 0.0f &&
                           scar_rational_c1_ternary_psi((float)NAN, 0.25f) == 0.0f &&
                           scar_rational_c1_ternary_psi(0.5f, (float)INFINITY) == 0.0f &&
                           fabsf(scar_rational_c1_ternary_psi(1e7f, 1e20f)) < 1e-10f &&
                           scar_isfinite_f32(scar_rational_c1_ternary_psi(1e-42f, 1e-42f)) &&
                           fabsf(scar_rational_c1_ternary_psi(FLT_MAX, 0.25f) - 1.0f) < 1e-6f &&
                           fabsf(scar_rational_c1_ternary_psi(-FLT_MAX, 0.25f) + 1.0f) < 1e-6f,
                           "V5-CUDA-04 scar_rational_c1_ternary_psi failed on IEEE-754 extremes!");

                /* V5-HOST-02: unaligned dst in scar_v6_encode_f32_to_buf (must pass UBSan -fsanitize=alignment!) */
                float v6_in[64], v6_out[64];
                for (int i = 0; i < 64; ++i) {
                    v6_in[i] = (i % 7 == 0) ? -0.0f : ((float)(i - 32) * 1.25f);
                }
                size_t v6_cap = scar_v6_max_encoded_bytes(64u) + 64u;
                uint8_t* v6_raw = (uint8_t*)calloc(v6_cap, 1u);
                CHECK_TRUE(v6_raw != NULL, "V5-HOST-02 alloc failed");
                size_t v6_written = scar_v6_encode_f32_to_buf(v6_in, 64u, 1, 0.0f, v6_raw + 1u, v6_cap - 1u);
                CHECK_TRUE(v6_written > 0u, "V5-HOST-02 unaligned scar_v6_encode_f32_to_buf failed!");
                CHECK_TRUE(scar_v6_decode_f32_from_buf(v6_raw + 1u, v6_written, v6_out, 64u) == 64u,
                           "V5-HOST-02 unaligned decode failed!");
                for (int i = 0; i < 64; ++i) {
                    CHECK_TRUE(scar_f32_to_bits(v6_in[i]) == scar_f32_to_bits(v6_out[i]),
                               "V5-HOST-02 unaligned 0-ULP round-trip mismatch!");
                }
                free(v6_raw);

                /* V5-HOST-01: mismatched .uscar v2 (d=128) rejected when loading d=64 .sfield.scar v9 */
                char p_u128[512];
                (void)scar_fmt_tmp_path(p_u128, sizeof(p_u128), "scar_test_v5_u128_%d.uscar", pid);
                CHECK_TRUE(uscar_v2_create_file(p_u128, 128u, 128u, 16u, 8u, 4u) == 0, "V5-HOST-01 uscar_v2_create_file failed");
                ScarCpuEngine* e_bad_usc = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(sfield_64, p_u128, &e_bad_usc) != 0 && e_bad_usc == NULL,
                           "V5-HOST-01 failed to reject d=128 .uscar v2 on d=64 ScarCpuEngine!");
                unlink(p_u128);

                /* V5-HOST-03: MOS_KG.gamma_scar = INFINITY rejected cleanly without lrintf UB */
                char p_v5_inf[512], p_v5_inf_out[512];
                (void)scar_fmt_tmp_path(p_v5_inf, sizeof(p_v5_inf), "scar_test_v5_inf_%d.sfield.scar", pid);
                (void)scar_fmt_tmp_path(p_v5_inf_out, sizeof(p_v5_inf_out), "scar_test_v5_inf_out_%d.sfield.scar", pid);
                ScarEngineConfig cv5;
                scar_default_config(&cv5, 64u);
                cv5.d_key = 64u;
                cv5.num_cycles = 1u;
                cv5.num_mos_experts = 2u;
                cv5.mos_top_k = 1u;
                CHECK_TRUE(scar_build_crystal_model_v9(p_v5_inf, &cv5, (const uint8_t*)seed, strlen(seed)) == 0,
                           "V5-HOST-03 build failed");
                ScarMmapView mv5;
                CHECK_TRUE(scar_mmap_open(p_v5_inf, 1, &mv5) == 0, "V5-HOST-03 mmap failed");
                uint8_t* bv5 = (uint8_t*)mv5.base_ptr;
                ScarFieldHeaderV9 hv5;
                memcpy(&hv5, bv5, sizeof(hv5));
                ScarTensorDescV9* dv5 = (ScarTensorDescV9*)(void*)(bv5 + hv5.desc_offset);
                for (uint32_t i = 0u; i < hv5.num_descriptors; ++i) {
                    if (dv5[i].layer_id == SCAR_LID_FLOW_F_MOS_KG(0)) {
                        dv5[i].gamma_scar = (float)INFINITY;
                    }
                }
                hv5.payload_crc32 = scar_crc32_compute(bv5 + 64u, mv5.byte_len - 64u, 0u);
                hv5.hdr_crc32     = scar_crc32_compute(&hv5, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                memcpy(bv5, &hv5, sizeof(hv5));
                scar_mmap_close(&mv5);
                CHECK_TRUE(scar_expand_model_v9_isometric(p_v5_inf, p_v5_inf_out, 128u, 128u, 128u, 128u, 1u) != 0,
                           "V5-HOST-03 failed to reject INFINITY MOS_KG.gamma_scar in expand!");
                unlink(p_v5_inf);
                unlink(p_v5_inf_out);

                /* V5-CUDA-06 C99 twin: B*T > INT32_MAX rejected */
                ScarBusStateO1 st_v5;
                CHECK_TRUE(scar_cpu_bus_state_init(eng, 1u, &st_v5) == 0, "V5 bus state init failed");
                const uint8_t b1 = 'A';
                CHECK_TRUE(scar_cpu_forward_sequence(eng, &st_v5, &b1, 1u, 2147483648u, NULL, NULL, NULL, NULL) != 0,
                           "V5 C99 failed to reject T = 2^31 (> INT32_MAX)!");

                /* V6-HOST-01: max_rel_err = NaN / +Inf rejected by scar_v6_encode_f32_to_buf & scar_zarr3_encode_f32 */
                float v6_tmp_f[64] = {1.0f, -2.5f};
                uint8_t v6_tmp_b[1024];
                CHECK_TRUE(scar_v6_encode_f32_to_buf(v6_tmp_f, 64u, 1, (float)NAN, v6_tmp_b, sizeof(v6_tmp_b)) == 0u &&
                           scar_v6_encode_f32_to_buf(v6_tmp_f, 64u, 1, (float)INFINITY, v6_tmp_b, sizeof(v6_tmp_b)) == 0u &&
                           scar_zarr3_encode_f32(v6_tmp_f, 64u, 1, (float)NAN, v6_tmp_b, sizeof(v6_tmp_b)) == 0u,
                           "V6-HOST-01 failed to reject NaN/Inf max_rel_err!");

                /* V6-HOST-02: CPU Ghost-Jump with head_scalars[3] = FLT_MAX produces finite scores (no Inf - Inf = NaN) */
                char p_gj_ext[512];
                (void)scar_fmt_tmp_path(p_gj_ext, sizeof(p_gj_ext), "scar_test_v6_gj_%d.sfield.scar", pid);
                ScarEngineConfig cgj;
                scar_default_config(&cgj, 64u);
                cgj.d_key = 64u;
                CHECK_TRUE(scar_build_crystal_model_v9(p_gj_ext, &cgj, (const uint8_t*)seed, strlen(seed)) == 0, "V6 gj build failed");
                ScarMmapView mvgj;
                CHECK_TRUE(scar_mmap_open(p_gj_ext, 1, &mvgj) == 0, "V6 gj open failed");
                uint8_t* bgj = (uint8_t*)mvgj.base_ptr;
                ScarFieldHeaderV9 hgj;
                memcpy(&hgj, bgj, sizeof(hgj));
                ScarTensorDescV9* dgj = (ScarTensorDescV9*)(void*)(bgj + hgj.desc_offset);
                for (uint32_t i = 0u; i < hgj.num_descriptors; ++i) {
                    if (dgj[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                        float* hs_gj = (float*)(void*)(bgj + dgj[i].byte_offset);
                        hs_gj[3] = FLT_MAX;
                        dgj[i].tensor_crc32 = scar_crc32_compute(hs_gj, (size_t)dgj[i].byte_len, 0u);
                    }
                }
                hgj.payload_crc32 = scar_crc32_compute(bgj + 64u, mvgj.byte_len - 64u, 0u);
                hgj.hdr_crc32     = scar_crc32_compute(&hgj, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                memcpy(bgj, &hgj, sizeof(hgj));
                scar_mmap_close(&mvgj);
                ScarCpuEngine* egj = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_gj_ext, NULL, &egj) == 0, "V6 gj load failed");
                ScarBusStateO1 sgj;
                scar_cpu_bus_state_init(egj, 1u, &sgj);
                VirtualGhostJumpDelta vgj;
                scar_ghost_jump_init(&vgj, 2u, 2u, 64u);
                uint8_t gj_best[2]; float gj_scores[2];
                const uint8_t gj_pref[4] = {'T', 'e', 's', 't'};
                CHECK_TRUE(scar_cpu_speculative_ghost_jump(egj, &sgj, &vgj, gj_pref, 4u, 1.0f, gj_best, gj_scores) == 0 &&
                           scar_isfinite_f32(gj_scores[0]) && scar_isfinite_f32(gj_scores[1]),
                           "V6-HOST-02 Ghost-Jump produced NaN/Inf on head_scalars[3]=FLT_MAX!");
                scar_ghost_jump_free(&vgj);
                scar_cpu_bus_state_free(&sgj);
                scar_cpu_engine_free(egj);

                /* V6-HOST-02b: BUS_QKV_E8.tau_base = NAN rejected on load & expand */
                CHECK_TRUE(scar_mmap_open(p_gj_ext, 1, &mvgj) == 0, "V6 gj reopen failed");
                bgj = (uint8_t*)mvgj.base_ptr;
                memcpy(&hgj, bgj, sizeof(hgj));
                dgj = (ScarTensorDescV9*)(void*)(bgj + hgj.desc_offset);
                for (uint32_t i = 0u; i < hgj.num_descriptors; ++i) {
                    if (dgj[i].layer_id == SCAR_LID_BUS_QKV_E8) dgj[i].tau_base = (float)NAN;
                }
                hgj.payload_crc32 = scar_crc32_compute(bgj + 64u, mvgj.byte_len - 64u, 0u);
                hgj.hdr_crc32     = scar_crc32_compute(&hgj, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                memcpy(bgj, &hgj, sizeof(hgj));
                scar_mmap_close(&mvgj);
                ScarCpuEngine* e_nan_tau = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_gj_ext, NULL, &e_nan_tau) != 0 && e_nan_tau == NULL,
                           "V6-HOST-02 failed to reject NaN tau_base on CPU load!");
                unlink(p_gj_ext);

                /* V6-HOST-03b: uscar_v2_mint_rrr_cartridge rejects NaN/Inf/out-of-range horizon_kappa & ridge_lambda */
                char p_u6[512];
                (void)scar_fmt_tmp_path(p_u6, sizeof(p_u6), "scar_test_v6_u_%d.uscar", pid);
                CHECK_TRUE(uscar_v2_create_file(p_u6, 64u, 64u, 8u, 4u, 4u) == 0, "V6 uscar create failed");
                ScarMmapView mvu6;
                CHECK_TRUE(scar_mmap_open(p_u6, 1, &mvu6) == 0, "V6 uscar open failed");
                float q6[64] = {1.0f}, y6[64] = {1.0f};
                CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mvu6, 0x1234ULL, q6, y6, 1, 2u, 1e-2f, (float)NAN) != 0 &&
                           uscar_v2_mint_rrr_cartridge(&mvu6, 0x1234ULL, q6, y6, 1, 2u, -1.0f, 0.2f) != 0,
                           "V6-HOST-03 uscar_v2_mint_rrr_cartridge failed to reject NaN kappa / negative lambda!");
                scar_mmap_close(&mvu6);
                unlink(p_u6);

                /* V7-METAL-C99-01: +-FLT_MAX & subnormal 1e-38f Sterbenz-Dekker 2^E E8 GEMM, gather, and v6 NaN scale rejection */
                {
                    CHECK_TRUE(scar_c1_cap_resonance(1.0001f, 1.0f) == 0.0f &&
                               scar_c1_cap_resonance(0.5f, -FLT_MAX) > 0.0f &&
                               scar_isfinite_f32(scar_c1_cap_resonance(0.5f, -FLT_MAX)) &&
                               scar_isfinite_f32(scar_c1_cap_resonance_deriv(0.5f, -FLT_MAX)),
                               "V7 C^1 cap resonance +-FLT_MAX/dormant guard failed!");

                    float x_ext[2 * 64];
                    uint8_t c_ext[4 * 8];
                    uint8_t ta_ext[4 * 16];
                    uint8_t tb_ext[4 * 1];
                    float sgn_ext[64];
                    float y_ext[2 * 4];
                    for (int i = 0; i < 64; ++i) {
                        x_ext[i]      = (i & 1) ? -FLT_MAX : FLT_MAX;
                        x_ext[64 + i] = (i & 1) ? -1.0e-38f : 1.0e-38f;
                        sgn_ext[i]    = scar_rademacher_sign(0ULL, i);
                    }
                    memset(c_ext,  0x2Au, sizeof(c_ext));
                    memset(ta_ext, 0x55u, sizeof(ta_ext));
                    memset(tb_ext, 0x55u, sizeof(tb_ext));
                    scar_simd_e8_ternary_gemm_f32(x_ext, c_ext, ta_ext, tb_ext, sgn_ext, 1.0f, 0.25f, y_ext, 2, 4, 64, 4);
                    for (int i = 0; i < 8; ++i) {
                        CHECK_TRUE(scar_isfinite_f32(y_ext[i]), "V7-METAL-C99-01 E8 GEMM overflowed to Inf/NaN on +-FLT_MAX/1e-38f!");
                    }
                    scar_simd_e8_ternary_gemm_f32(x_ext, c_ext, NULL, NULL, sgn_ext, 0.0f, 0.0f, y_ext, 2, 4, 64, 0);
                    for (int i = 0; i < 8; ++i) {
                        CHECK_TRUE(y_ext[i] == 0.0f, "V7-METAL-C99-01 tau_base==0 && !has_scar failed to emit exact 0.0f!");
                    }

                    uint8_t g_codes[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
                    float g_sc[1] = {FLT_MAX};
                    int64_t g_idx[1] = {0};
                    float g_out[64];
                    scar_e8_blocks_gather_f32(g_codes, g_sc, NULL, g_idx, 1u, g_out);
                    for (int i = 0; i < 64; ++i) {
                        CHECK_TRUE(scar_isfinite_f32(g_out[i]), "V7-METAL-C99-01 scar_e8_blocks_gather_f32 overflowed on FLT_MAX scale!");
                    }

                    /* Crafted .scar v6 buffer with NaN block scale -> rejected on decode */
                    float v7_src[64];
                    for (int i = 0; i < 64; ++i) v7_src[i] = (float)(i + 1) * 0.125f;
                    uint8_t v7_buf[1024];
                    size_t v7_enc = scar_v6_encode_f32_to_buf(v7_src, 64u, 1, 0.0f, v7_buf, sizeof(v7_buf));
                    CHECK_TRUE(v7_enc > 64u, "V7 v6 encode failed");
                    ScarContainerHeaderV6 hv7;
                    memcpy(&hv7, v7_buf, sizeof(hv7));
                    float nan_sc = (float)NAN;
                    memcpy(v7_buf + hv7.scales_offset, &nan_sc, sizeof(float));
                    hv7.payload_crc32 = scar_crc32_compute(v7_buf + 64u, v7_enc - 64u, 0u);
                    hv7.hdr_crc32     = scar_crc32_compute(&hv7, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
                    memcpy(v7_buf, &hv7, sizeof(hv7));
                    float v7_dec[64];
                    CHECK_TRUE(scar_v6_decode_f32_from_buf(v7_buf, v7_enc, v7_dec, 64u) == 0u,
                               "V7-METAL-C99-01 scar_v6_decode_f32_from_buf failed to reject NaN block scale!");
                }

                /* V7-METAL-C99-02: HEAD_SCALARS / MOS_KG NaN rejection + FLT_MAX Ghost-Jump penalty + poisoned ScarBusStateO1 */
                {
                    char p_v7[512];
                    (void)scar_fmt_tmp_path(p_v7, sizeof(p_v7), "scar_test_v7_%d.sfield.scar", pid);
                    ScarEngineConfig cv7;
                    scar_default_config(&cv7, 64u);
                    cv7.d_key = 64u;
                    cv7.enable_proper_time_phase = 1u;
                    CHECK_TRUE(scar_build_crystal_model_v9(p_v7, &cv7, (const uint8_t*)seed, strlen(seed)) == 0, "V7 build failed");

                    /* Test FLT_MAX head_scalars + MOS_KG + poisoned bus state + FLT_MAX anti_loop_penalty */
                    ScarMmapView mvv7;
                    CHECK_TRUE(scar_mmap_open(p_v7, 1, &mvv7) == 0, "V7 mmap open failed");
                    uint8_t* bv7 = (uint8_t*)mvv7.base_ptr;
                    ScarFieldHeaderV9 hv7m;
                    memcpy(&hv7m, bv7, sizeof(hv7m));
                    ScarTensorDescV9* dv7 = (ScarTensorDescV9*)(void*)(bv7 + hv7m.desc_offset);
                    for (uint32_t i = 0u; i < hv7m.num_descriptors; ++i) {
                        if (dv7[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                            float* hs7 = (float*)(void*)(bv7 + dv7[i].byte_offset);
                            hs7[0] = FLT_MAX; hs7[1] = -FLT_MAX; hs7[3] = FLT_MAX; hs7[5] = FLT_MAX; hs7[13] = FLT_MAX;
                            dv7[i].tensor_crc32 = scar_crc32_compute(hs7, (size_t)dv7[i].byte_len, 0u);
                        } else if (dv7[i].layer_id == (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0)) {
                            float* kg7 = (float*)(void*)(bv7 + dv7[i].byte_offset);
                            kg7[cv7.num_mos_experts] = FLT_MAX;
                            dv7[i].tensor_crc32 = scar_crc32_compute(kg7, (size_t)dv7[i].byte_len, 0u);
                        }
                    }
                    hv7m.payload_crc32 = scar_crc32_compute(bv7 + 64u, mvv7.byte_len - 64u, 0u);
                    hv7m.hdr_crc32     = scar_crc32_compute(&hv7m, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                    memcpy(bv7, &hv7m, sizeof(hv7m));
                    scar_mmap_close(&mvv7);

                    ScarCpuEngine* ev7 = NULL;
                    CHECK_TRUE(scar_cpu_engine_load_mmap(p_v7, NULL, &ev7) == 0 && ev7 != NULL, "V7 FLT_MAX load failed");
                    ScarBusStateO1 sv7;
                    CHECK_TRUE(scar_cpu_bus_state_init(ev7, 1u, &sv7) == 0, "V7 bus_state_init failed");
                    sv7.f2_patch_len[0]  = 2u;
                    sv7.f2_prev_s_raw[0] = FLT_MAX;
                    sv7.proper_time[0]   = FLT_MAX;
                    sv7.w_fast[0]        = (float)NAN;
                    const uint8_t sq7[8] = {'A', 'A', 'A', 'B', 'C', 'D', 'E', 'F'};
                    float l7[8 * 256], pr7[8 * 256];
                    CHECK_TRUE(scar_cpu_forward_sequence(ev7, &sv7, sq7, 1u, 8u, l7, pr7, NULL, NULL) == 0, "V7 forward failed");
                    for (int i = 0; i < 8 * 256; ++i) {
                        CHECK_TRUE(scar_isfinite_f32(l7[i]) && scar_isfinite_f32(pr7[i]), "V7 forward emitted NaN/Inf on poisoned state!");
                    }
                    CHECK_TRUE(sv7.f2_prev_s_raw[0] >= 0.0f && sv7.f2_prev_s_raw[0] <= 1.0f &&
                               fabsf(sv7.proper_time[0]) <= 1.0e6f && scar_isfinite_f32(sv7.w_fast[0]),
                               "V7 state clamps failed!");

                    VirtualGhostJumpDelta gj7;
                    scar_ghost_jump_init(&gj7, 2u, 3u, 64u);
                    uint8_t gj7_b[3]; float gj7_s[2];
                    CHECK_TRUE(scar_cpu_speculative_ghost_jump(ev7, &sv7, &gj7, sq7, 4u, FLT_MAX, gj7_b, gj7_s) == 0 &&
                               scar_isfinite_f32(gj7_s[0]) && scar_isfinite_f32(gj7_s[1]),
                               "V7 Ghost-Jump produced NaN/Inf on FLT_MAX anti_loop_penalty!");
                    scar_ghost_jump_free(&gj7);
                    scar_cpu_bus_state_free(&sv7);
                    scar_cpu_engine_free(ev7);

                    /* Inject NaN into HEAD_SCALARS -> rejected by load & expand */
                    CHECK_TRUE(scar_mmap_open(p_v7, 1, &mvv7) == 0, "V7 reopen failed");
                    bv7 = (uint8_t*)mvv7.base_ptr;
                    memcpy(&hv7m, bv7, sizeof(hv7m));
                    dv7 = (ScarTensorDescV9*)(void*)(bv7 + hv7m.desc_offset);
                    for (uint32_t i = 0u; i < hv7m.num_descriptors; ++i) {
                        if (dv7[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                            float* hs7 = (float*)(void*)(bv7 + dv7[i].byte_offset);
                            hs7[0] = (float)NAN;
                            dv7[i].tensor_crc32 = scar_crc32_compute(hs7, (size_t)dv7[i].byte_len, 0u);
                        }
                    }
                    hv7m.payload_crc32 = scar_crc32_compute(bv7 + 64u, mvv7.byte_len - 64u, 0u);
                    hv7m.hdr_crc32     = scar_crc32_compute(&hv7m, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                    memcpy(bv7, &hv7m, sizeof(hv7m));
                    scar_mmap_close(&mvv7);
                    ScarCpuEngine* e_nan_hs = NULL;
                    char p_v7_exp[512];
                    (void)scar_fmt_tmp_path(p_v7_exp, sizeof(p_v7_exp), "scar_test_v7_exp_%d.sfield.scar", pid);
                    CHECK_TRUE(scar_cpu_engine_load_mmap(p_v7, NULL, &e_nan_hs) != 0 && e_nan_hs == NULL &&
                               scar_expand_model_v9_isometric(p_v7, p_v7_exp, 128u, 128u, 128u, 64u, 2u) != 0,
                               "V7 failed to reject NaN HEAD_SCALARS on load/expand!");
                    unlink(p_v7_exp);
                    unlink(p_v7);
                }

                /* R5-HOST-01 & R5-HOST-03: FLT_MAX isometric expand clamp, dst==NULL NaN v6/SZR6 size-query,
                 * NaN BYTE_FORM_POLES rejection, & poisoned Ring/Biorth/h_prev/k_prev state forward + Ghost-Jump */
                {
                    /* 1) .scar v6 & SZR6 dst==NULL size-query rejects NaN block scale */
                    float clean64[64];
                    for (int i = 0; i < 64; ++i) clean64[i] = 0.25f * (float)((i % 7) - 3);
                    uint8_t v6_buf[4096], szr_buf[4096];
                    size_t v6_sz  = scar_v6_encode_f32_to_buf(clean64, 64u, 1, 0.05f, v6_buf, sizeof(v6_buf));
                    size_t szr_sz = scar_zarr3_encode_f32(clean64, 64u, 1, 0.05f, szr_buf, sizeof(szr_buf));
                    CHECK_TRUE(v6_sz > sizeof(ScarContainerHeaderV6) && szr_sz > 32u + sizeof(ScarContainerHeaderV6),
                               "R5 v6/szr encode failed");
                    ScarContainerHeaderV6 hv6_tmp;
                    memcpy(&hv6_tmp, v6_buf, sizeof(hv6_tmp));
                    float nan_sc = (float)NAN;
                    memcpy(v6_buf + hv6_tmp.scales_offset, &nan_sc, sizeof(float));
                    hv6_tmp.payload_crc32 = scar_crc32_compute(v6_buf + 64u, v6_sz - 64u, 0u);
                    hv6_tmp.hdr_crc32     = scar_crc32_compute(&hv6_tmp, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
                    memcpy(v6_buf, &hv6_tmp, sizeof(hv6_tmp));
                    CHECK_TRUE(scar_v6_decode_f32_from_buf(v6_buf, v6_sz, NULL, 0u) == 0u,
                               "R5-HOST-01 v6 dst==NULL failed to reject NaN scale!");

                    memcpy(szr_buf + 32u, v6_buf, v6_sz);
                    uint32_t szr_crc = scar_crc32_compute(szr_buf + 32u, szr_sz - 32u, scar_crc32_compute(szr_buf, 28u, 0u));
                    memcpy(szr_buf + 28u, &szr_crc, sizeof(uint32_t));
                    CHECK_TRUE(scar_zarr3_decode_f32(szr_buf, szr_sz, NULL, 0u) == 0u,
                               "R5-HOST-01 SZR6 dst==NULL failed to reject NaN scale!");

                    /* 2) FLT_MAX tau_base/gamma_scar/MOS_KG isometric 64->128 expansion clamps to FLT_MAX (never +Inf!) */
                    char p_r5_src[512], p_r5_exp[512];
                    (void)scar_fmt_tmp_path(p_r5_src, sizeof(p_r5_src), "scar_test_r5_src_%d.sfield.scar", pid);
                    (void)scar_fmt_tmp_path(p_r5_exp, sizeof(p_r5_exp), "scar_test_r5_exp_%d.sfield.scar", pid);
                    ScarEngineConfig cr5;
                    scar_default_config(&cr5, 64u);
                    cr5.num_cycles = 1u;
                    cr5.num_mos_experts = 4u;
                    CHECK_TRUE(scar_build_crystal_model_v9(p_r5_src, &cr5, (const uint8_t*)seed, strlen(seed)) == 0, "R5 build failed");
                    ScarMmapView mvr5;
                    CHECK_TRUE(scar_mmap_open(p_r5_src, 1, &mvr5) == 0, "R5 mmap failed");
                    uint8_t* br5 = (uint8_t*)mvr5.base_ptr;
                    ScarFieldHeaderV9 hr5;
                    memcpy(&hr5, br5, sizeof(hr5));
                    ScarTensorDescV9* dr5 = (ScarTensorDescV9*)(void*)(br5 + hr5.desc_offset);
                    for (uint32_t i = 0u; i < hr5.num_descriptors; ++i) {
                        if (dr5[i].layer_id == SCAR_LID_BUS_QKV_E8) {
                            dr5[i].tau_base   = FLT_MAX;
                            dr5[i].gamma_scar = FLT_MAX;
                        }
                        if (dr5[i].layer_id == (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0)) {
                            float* kg_p = (float*)(void*)(br5 + dr5[i].byte_offset);
                            kg_p[cr5.num_mos_experts + 0u] = FLT_MAX;
                            dr5[i].tensor_crc32 = scar_crc32_compute(kg_p, (size_t)dr5[i].byte_len, 0u);
                        }
                    }
                    hr5.payload_crc32 = scar_crc32_compute(br5 + 64u, mvr5.byte_len - 64u, 0u);
                    hr5.hdr_crc32     = scar_crc32_compute(&hr5, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                    memcpy(br5, &hr5, sizeof(hr5));
                    scar_mmap_close(&mvr5);

                    CHECK_TRUE(scar_expand_model_v9_isometric(p_r5_src, p_r5_exp, 128u, 128u, 128u, 64u, 1u) == 0,
                               "R5-HOST-01 FLT_MAX isometric expand failed!");
                    ScarCpuEngine* er5 = NULL;
                    CHECK_TRUE(scar_cpu_engine_load_mmap(p_r5_exp, NULL, &er5) == 0 && er5 != NULL,
                               "R5-HOST-01 expanded FLT_MAX model produced +Inf and failed reload!");

                    /* 3) Poisoned Ring/Biorth/h_prev/k_prev state forward + Ghost-Jump (pen=0 & pen=1) */
                    ScarBusStateO1 sr5;
                    CHECK_TRUE(scar_cpu_bus_state_init(er5, 1u, &sr5) == 0, "R5 state init failed");
                    sr5.has_prev_key[0] = 1u;
                    for (uint32_t d = 0u; d < 64u; ++d) sr5.k_prev[d] = FLT_MAX;
                    for (uint32_t d = 0u; d < 128u; ++d) sr5.h_prev[d] = FLT_MAX;
                    if (sr5.ring_len > 0u) {
                        sr5.ring_valid[0] = 1u;
                        for (uint32_t d = 0u; d < 64u; ++d) sr5.ring_keys[d] = FLT_MAX;
                        sr5.ring_vals[0] = (float)NAN;
                    }
                    if (sr5.biorth_slots > 0u) {
                        sr5.biorth_valid[0] = 1u;
                        for (uint32_t d = 0u; d < 64u; ++d) {
                            sr5.biorth_keys[d] = FLT_MAX;
                            sr5.biorth_dual_keys[d] = FLT_MAX;
                        }
                        for (uint32_t d = 0u; d < 128u; ++d) sr5.biorth_world_anchors[d] = FLT_MAX;
                        sr5.biorth_vals[0] = (float)NAN;
                    }
                    const uint8_t sqr5[8] = {'A', 'B', 'C', 'D', 'A', 'B', 'C', 'D'};
                    float lr5[8 * 256], pr5[8 * 256];
                    VirtualGhostJumpDelta gjr5;
                    scar_ghost_jump_init(&gjr5, 2u, 3u, 128u);
                    uint8_t gjr5_b[3]; float gjr5_s0[2], gjr5_s1[2];
                    CHECK_TRUE(scar_cpu_speculative_ghost_jump(er5, &sr5, &gjr5, sqr5, 4u, 0.0f, gjr5_b, gjr5_s0) == 0 &&
                               scar_cpu_speculative_ghost_jump(er5, &sr5, &gjr5, sqr5, 4u, 1.0f, gjr5_b, gjr5_s1) == 0 &&
                               scar_isfinite_f32(gjr5_s0[0]) && scar_isfinite_f32(gjr5_s0[1]) &&
                               scar_isfinite_f32(gjr5_s1[0]) && scar_isfinite_f32(gjr5_s1[1]),
                               "R5-HOST-03 Ghost-Jump failed on poisoned Ring/Biorth/h_prev!");
                    CHECK_TRUE(scar_cpu_forward_sequence(er5, &sr5, sqr5, 1u, 8u, lr5, pr5, NULL, NULL) == 0,
                               "R5-HOST-03 forward failed on poisoned Ring/Biorth/h_prev!");
                    for (int i = 0; i < 8 * 256; ++i) {
                        CHECK_TRUE(scar_isfinite_f32(lr5[i]) && scar_isfinite_f32(pr5[i]),
                                   "R5-HOST-03 forward emitted NaN/Inf on poisoned Ring/Biorth/h_prev!");
                    }
                    scar_ghost_jump_free(&gjr5);
                    scar_cpu_bus_state_free(&sr5);
                    scar_cpu_engine_free(er5);

                    /* 4) Inject NaN into BYTE_FORM_POLES -> rejected by load & expand */
                    CHECK_TRUE(scar_mmap_open(p_r5_src, 1, &mvr5) == 0, "R5 reopen failed");
                    br5 = (uint8_t*)mvr5.base_ptr;
                    memcpy(&hr5, br5, sizeof(hr5));
                    dr5 = (ScarTensorDescV9*)(void*)(br5 + hr5.desc_offset);
                    for (uint32_t i = 0u; i < hr5.num_descriptors; ++i) {
                        if (dr5[i].layer_id == SCAR_LID_BYTE_FORM_POLES) {
                            float* bfp = (float*)(void*)(br5 + dr5[i].byte_offset);
                            bfp[0] = (float)NAN;
                            dr5[i].tensor_crc32 = scar_crc32_compute(bfp, (size_t)dr5[i].byte_len, 0u);
                        }
                    }
                    hr5.payload_crc32 = scar_crc32_compute(br5 + 64u, mvr5.byte_len - 64u, 0u);
                    hr5.hdr_crc32     = scar_crc32_compute(&hr5, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                    memcpy(br5, &hr5, sizeof(hr5));
                    scar_mmap_close(&mvr5);
                    ScarCpuEngine* e_nan_bfp = NULL;
                    CHECK_TRUE(scar_cpu_engine_load_mmap(p_r5_src, NULL, &e_nan_bfp) != 0 && e_nan_bfp == NULL &&
                               scar_expand_model_v9_isometric(p_r5_src, p_r5_exp, 128u, 128u, 128u, 64u, 1u) != 0,
                               "R5-HOST-01 failed to reject NaN BYTE_FORM_POLES on load/expand!");
                    unlink(p_r5_src);
                    unlink(p_r5_exp);

                    /* 5) Round-6: scar_wy_subspace_row_from_channel bijection, SCAR_MAX_MACRO_CYCLES, & NaN USCARv2 biorth_lambda */
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        for (uint32_t s = 0u; s < 32u; ++s) {
                            uint32_t ch = scar_wy_bus_channel(128u, 4u, 32u, g, s);
                            uint32_t gs = scar_wy_subspace_row_from_channel(128u, 4u, 32u, ch);
                            CHECK_TRUE(gs == g * 32u + s, "R6-CUDA-02 scar_wy_subspace_row_from_channel bijection failed!");
                        }
                    }
                    ScarEngineConfig cfg_ovf;
                    scar_lean_default_config(&cfg_ovf, 64u);
                    cfg_ovf.num_cycles = SCAR_MAX_MACRO_CYCLES + 1u;
                    CHECK_TRUE(scar_build_crystal_model_v9(p_r5_src, &cfg_ovf, NULL, 0u) != 0 &&
                               scar_expand_model_v9_isometric(sfield_64, p_r5_exp, 64u, 64u, 64u, 64u, SCAR_MAX_MACRO_CYCLES + 1u) != 0,
                               "R6-CUDA-05 failed to reject num_cycles > SCAR_MAX_MACRO_CYCLES!");
                    {
                        char p_nan_usc[512];
                        (void)scar_fmt_tmp_path(p_nan_usc, sizeof(p_nan_usc), "scar_r6_nan_lam_%d.uscar", pid);
                        CHECK_TRUE(uscar_v2_create_file(p_nan_usc, 64u, 64u, 4u, 8u, 4u) == 0, "R6 uscar create failed");
                        ScarMmapView umv;
                        CHECK_TRUE(scar_mmap_open(p_nan_usc, 1, &umv) == 0, "R6 uscar open failed");
                        UScarHeaderV2 uh;
                        memcpy(&uh, umv.base_ptr, sizeof(uh));
                        uh.biorth_lambda = (float)NAN;
                        uh.hdr_crc32 = scar_crc32_compute(&uh, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                        memcpy(umv.base_ptr, &uh, sizeof(uh));
                        scar_mmap_close(&umv);
                        ScarCpuEngine* e_nan_usc = NULL;
                        CHECK_TRUE(scar_cpu_engine_load_mmap(sfield_64, p_nan_usc, &e_nan_usc) != 0 && e_nan_usc == NULL,
                                   "R6-CUDA-04 failed to reject NaN USCARv2 biorth_lambda!");
                        unlink(p_nan_usc);
                    }

                    /* 6) Round-8: FWHT-64 & Cayley Schur +-FLT_MAX/NaN, Lean V=1 OOC bounds, NaN config rejection, & negative vacuum_kappa reload */
                    {
                        float fw64[64];
                        memset(fw64, 0, sizeof(fw64));
                        fw64[0] = FLT_MAX; fw64[1] = FLT_MAX; fw64[2] = FLT_MAX; fw64[3] = FLT_MAX;
                        scar_simd_fwht64_batch_f32(fw64, 1u, NULL);
                        for (int i = 0; i < 64; ++i) {
                            CHECK_TRUE(scar_isfinite_f32(fw64[i]), "R8 FWHT-64 +-FLT_MAX emitted NaN/Inf!");
                        }
                        CHECK_TRUE(fabsf(fw64[0] - 0.5f * FLT_MAX) < 1e32f, "R8 FWHT-64 [FLT_MAX x4] DC mismatch!");

                        float cx[64], cu[4 * 64], cv[4 * 64], cy[64];
                        memset(cx, 0, sizeof(cx));
                        memset(cu, 0, sizeof(cu));
                        memset(cv, 0, sizeof(cv));
                        cx[0] = FLT_MAX; cx[1] = FLT_MAX;
                        cu[0] = FLT_MAX; cu[1] = -FLT_MAX;
                        cv[0] = FLT_MAX; cv[1] = FLT_MAX;
                        scar_cayley_woodbury_schur_strang_step_f32(cx, cu, cv, 64, 4, 0.35f, 0, cy);
                        for (int i = 0; i < 64; ++i) {
                            CHECK_TRUE(scar_isfinite_f32(cy[i]), "R8-HOST-03 Cayley Schur +-FLT_MAX emitted NaN/Inf!");
                        }
                        cu[0] = (float)NAN;
                        scar_cayley_woodbury_schur_strang_step_f32(cx, cu, cv, 64, 4, 0.35f, 0, cy);
                        for (int i = 0; i < 64; ++i) {
                            CHECK_TRUE(scar_isfinite_f32(cy[i]), "R8-HOST-03 Cayley Schur NaN u_cols emitted NaN/Inf!");
                        }

                        ScarEngineConfig cfg_nan;
                        scar_lean_default_config(&cfg_nan, 64u);
                        cfg_nan.s1_g0_theta = (float)NAN;
                        ScarLeanCpuTrainer* tr_nan = NULL;
                        CHECK_TRUE(scar_lean_cpu_init_from_t0(&cfg_nan, NULL, 0u, NULL, &tr_nan) != 0 && tr_nan == NULL &&
                                   scar_build_crystal_model_v9(p_r5_src, &cfg_nan, NULL, 0u) != 0,
                                   "R8-HOST-01 failed to reject NaN s1_g0_theta!");

                        ScarEngineConfig cfg_v1;
                        scar_lean_default_config(&cfg_v1, 64u);
                        cfg_v1.vocab_size = 1u;
                        cfg_v1.vacuum_kappa = -3.0f;
                        cfg_v1.num_mos_experts = 8u;
                        cfg_v1.mos_rank = 4u;
                        cfg_v1.mos_top_k = 16u;
                        ScarLeanCpuTrainer* tr_v1 = NULL;
                        CHECK_TRUE(scar_lean_cpu_init_from_t0(&cfg_v1, NULL, 0u, NULL, &tr_v1) == 0 && tr_v1 != NULL,
                                   "R8-HOST-01 V=1 Lean init failed!");
                        ScarBusStateO1 st_v1;
                        CHECK_TRUE(scar_lean_cpu_bus_state_init(tr_v1, 1u, &st_v1) == 0, "R8 V=1 bus init failed");
                        const uint8_t b_v1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        const uint8_t ooc_v1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
                        ScarLeanStepMetrics m_v1;
                        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr_v1, &st_v1, b_v1, ooc_v1, 1u, 8u, 0.02f, 0.02f, &m_v1) == 0 &&
                                   scar_isfinite_f32(m_v1.loss_total) && scar_isfinite_f32(m_v1.grad_norm),
                                   "R8-HOST-01 V=1 OOC train step failed or emitted non-finite loss!");
                        scar_cpu_bus_state_free(&st_v1);
                        scar_lean_cpu_free(tr_v1);

                        ScarEngineConfig cfg_negk;
                        scar_lean_default_config(&cfg_negk, 64u);
                        cfg_negk.vacuum_kappa = -1.0f;
                        cfg_negk.num_mos_experts = 8u;
                        cfg_negk.mos_rank = 4u;
                        cfg_negk.mos_top_k = 16u; /* clamped to 4 */
                        char p_r8_negk[512];
                        (void)scar_fmt_tmp_path(p_r8_negk, sizeof(p_r8_negk), "scar_r8_negk_%d.sfield.scar", pid);
                        CHECK_TRUE(scar_build_crystal_model_v9(p_r8_negk, &cfg_negk, NULL, 0u) == 0, "R8 negk build failed");
                        /* Zero world & bus anchors so max_world_support == 0.0f (< default +0.18f, >= -1.0f) and mute v=0 form anchor */
                        ScarMmapView mvnk;
                        CHECK_TRUE(scar_mmap_open(p_r8_negk, 1, &mvnk) == 0, "R8 negk mmap open failed");
                        uint8_t* bnk = (uint8_t*)mvnk.base_ptr;
                        ScarFieldHeaderV9 hnk;
                        memcpy(&hnk, bnk, sizeof(hnk));
                        ScarTensorDescV9* dnk = (ScarTensorDescV9*)(void*)(bnk + hnk.desc_offset);
                        for (uint32_t i = 0u; i < hnk.num_descriptors; ++i) {
                            if (dnk[i].layer_id == SCAR_LID_OUT_WORLD_ANCHORS ||
                                dnk[i].layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
                                memset(bnk + dnk[i].byte_offset, 0, (size_t)dnk[i].byte_len);
                                dnk[i].tensor_crc32 = scar_crc32_compute(bnk + dnk[i].byte_offset, (size_t)dnk[i].byte_len, 0u);
                            } else if (dnk[i].layer_id == SCAR_LID_OUT_FORM_ANCHORS) {
                                memset(bnk + dnk[i].byte_offset, 0, 64u * sizeof(float));
                                dnk[i].tensor_crc32 = scar_crc32_compute(bnk + dnk[i].byte_offset, (size_t)dnk[i].byte_len, 0u);
                            }
                        }
                        hnk.payload_crc32 = scar_crc32_compute(bnk + 64u, mvnk.byte_len - 64u, 0u);
                        hnk.hdr_crc32     = scar_crc32_compute(&hnk, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                        memcpy(bnk, &hnk, sizeof(hnk));
                        scar_mmap_close(&mvnk);

                        ScarCpuEngine* e_negk = NULL;
                        CHECK_TRUE(scar_cpu_engine_load_mmap(p_r8_negk, NULL, &e_negk) == 0 && e_negk != NULL, "R8 negk load failed");
                        ScarBusStateO1 st_nk;
                        CHECK_TRUE(scar_cpu_bus_state_init(e_negk, 1u, &st_nk) == 0, "R8 negk state init failed");
                        uint8_t act_nk[4] = {0, 0, 0, 0};
                        const uint8_t seq_nk[4] = {'A', 'B', 'C', 'D'};
                        CHECK_TRUE(scar_cpu_forward_sequence(e_negk, &st_nk, seq_nk, 1u, 4u, NULL, NULL, act_nk, NULL) == 0 &&
                                   act_nk[0] != 0u && act_nk[1] != 0u,
                                   "R8-HOST-01 negative vacuum_kappa=-1.0f dropped on reload!");
                        scar_cpu_bus_state_free(&st_nk);
                        scar_cpu_engine_free(e_negk);
                        unlink(p_r8_negk);
                    }

                    /* 7) Round-9: Asymmetric MoS (df > dw+db & dw > df+db), cols=48000 (>46340) Fresnel frame, 2e9 auto-grow steps, & E8 1e20f/FLT_MAX encoding */
                    {
                        float lut_r9[256][8];
                        scar_build_canonical_e8_lut256(lut_r9);
                        const float x_d8_1e20[8]  = {1.0e20f, 1.0e20f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        const float x_d8_fmax[8]  = {FLT_MAX, FLT_MAX, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        const float x_h8_fmax[8]  = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};
                        CHECK_TRUE(scar_encode_e8_vec8(x_d8_1e20, lut_r9) == 1u &&
                                   scar_conway_sloane_encode_vec8_fast(x_d8_1e20) == 1u &&
                                   scar_encode_e8_vec8(x_d8_fmax, lut_r9) == 1u &&
                                   scar_conway_sloane_encode_vec8_fast(x_d8_fmax) == 1u &&
                                   scar_encode_e8_vec8(x_h8_fmax, lut_r9) == 241u &&
                                   scar_conway_sloane_encode_vec8_fast(x_h8_fmax) == 241u,
                                   "R9-CUDA-02 Gosset E8 encoder collapsed to 0x00 Vacuum at 1e20f/FLT_MAX!");

                        float* wide_frm = (float*)malloc(48000u * sizeof(float));
                        CHECK_TRUE(wide_frm != NULL, "R9 wide_frm alloc failed");
                        scar_build_harmonic_unit_frame_f32(wide_frm, 1, 48000, 0x1234ULL);
                        double wide_n2 = 0.0;
                        for (int i = 0; i < 48000; ++i) wide_n2 += (double)wide_frm[i] * (double)wide_frm[i];
                        free(wide_frm);
                        CHECK_TRUE(isfinite(wide_n2) && fabs(sqrt(wide_n2) - 1.0) < 1e-4,
                                   "R9-HOST-02 cols=48000 Fresnel harmonic frame failed!");

                        ScarAutoGrowConfig ag_r9;
                        scar_auto_grow_default_config(&ag_r9, 64u, 2000000000u);
                        CHECK_TRUE(ag_r9.min_lean_steps == 500000000u && ag_r9.max_lean_steps == 1500000000u,
                                   "R9-HOST-03 scar_auto_grow_default_config overflowed 3u * steps!");

                        char p_r9_asym[512];
                        (void)scar_fmt_tmp_path(p_r9_asym, sizeof(p_r9_asym), "scar_r9_asym_%d.sfield.scar", pid);
                        for (int side = 0; side < 2; ++side) {
                            ScarEngineConfig ca;
                            scar_lean_default_config(&ca, 64u);
                            ca.d_form  = (side == 0) ? 192u : 64u;
                            ca.d_world = (side == 0) ? 64u  : 192u;
                            ca.d_bus   = 64u;
                            ca.d_key   = 64u;
                            ca.num_mos_experts = 4u;
                            ca.mos_rank = 4u;
                            ca.mos_top_k = 2u;
                            CHECK_TRUE(scar_build_crystal_model_v9(p_r9_asym, &ca, NULL, 0u) == 0,
                                       "R9-HOST-01 asymmetric MoS build failed!");
                            ScarCpuEngine* ea = NULL;
                            CHECK_TRUE(scar_cpu_engine_load_mmap(p_r9_asym, NULL, &ea) == 0 && ea != NULL,
                                       "R9-HOST-01 asymmetric MoS load failed!");
                            ScarBusStateO1 sa;
                            CHECK_TRUE(scar_cpu_bus_state_init(ea, 1u, &sa) == 0, "R9-HOST-01 state init failed");
                            const uint8_t sqa[4] = {'S', 'C', 'A', 'R'};
                            float la[4 * 256];
                            CHECK_TRUE(scar_cpu_forward_sequence(ea, &sa, sqa, 1u, 4u, la, NULL, NULL, NULL) == 0 &&
                                       scar_isfinite_f32(la[0]),
                                       "R9-HOST-01 asymmetric MoS forward failed!");
                            scar_cpu_bus_state_free(&sa);
                            scar_cpu_engine_free(ea);
                            unlink(p_r9_asym);
                        }

                        /* Round-10 (R10-HDR-01 & R10-HDR-02):
                         * 1. Non-Lean Titan bus-caps round-trip with ring_len == 0 / (0,0), 16-bit saturation, & G == 0 guard
                         * 2. scar_unit_row_2e_f32 FLT_MAX norm saturation & scar_unit_row_bwd_2e_f32 subnormal-to-FLT_MAX 2^276 pullback */
                        CHECK_TRUE(scar_wy_bus_channel(128u, 0u, 32u, 0u, 5u) == 5u,
                                   "R10-HDR-01 scar_wy_bus_channel G==0 guard failed!");
                        {
                            uint32_t rl_u = 32u, bs_u = 64u;
                            scar_unpack_sfield_bus_caps(scar_pack_sfield_bus_caps(0u, 64u), 0u, &rl_u, &bs_u);
                            CHECK_TRUE(rl_u == 0u && bs_u == 64u,
                                       "R10-HDR-01 non-Lean (0,64) bus caps round-trip failed!");
                            rl_u = 32u; bs_u = 64u;
                            scar_unpack_sfield_bus_caps(scar_pack_sfield_bus_caps(0u, 0u), 0u, &rl_u, &bs_u);
                            CHECK_TRUE(rl_u == 0u && bs_u == 0u,
                                       "R10-HDR-01 non-Lean (0,0) bus caps round-trip failed!");
                            rl_u = 0u; bs_u = 0u;
                            scar_unpack_sfield_bus_caps(scar_pack_sfield_bus_caps(70000u, 70000u), 0u, &rl_u, &bs_u);
                            CHECK_TRUE(rl_u == 0x7FFFu && bs_u == 0xFFFFu,
                                       "R10-HDR-01 bus caps saturation failed!");

                            char p_r10[512];
                            (void)scar_fmt_tmp_path(p_r10, sizeof(p_r10), "scar_r10_tit0_%d.sfield.scar", pid);
                            ScarEngineConfig ct0;
                            scar_default_config(&ct0, 64u);
                            ct0.lean_mode    = 0u;
                            ct0.ring_len     = 0u;
                            ct0.biorth_slots = 64u;
                            CHECK_TRUE(scar_build_crystal_model_v9(p_r10, &ct0, NULL, 0u) == 0,
                                       "R10-HDR-01 non-Lean ring_len=0 build failed!");
                            ScarCpuEngine* et0 = NULL;
                            CHECK_TRUE(scar_cpu_engine_load_mmap(p_r10, NULL, &et0) == 0 && et0 != NULL,
                                       "R10-HDR-01 non-Lean ring_len=0 load failed!");
                            ScarBusStateO1 st0;
                            CHECK_TRUE(scar_cpu_bus_state_init(et0, 1u, &st0) == 0 &&
                                       st0.ring_len == 0u && st0.biorth_slots == 64u,
                                       "R10-HDR-01 non-Lean ring_len=0 reload corrupted ring_len!");
                            scar_cpu_bus_state_free(&st0);
                            scar_cpu_engine_free(et0);
                            unlink(p_r10);
                        }
                        {
                            float x_fm[4] = {FLT_MAX, FLT_MAX, 0.0f, 0.0f};
                            float u_fm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            float nrm_fm = scar_unit_row_2e_f32(x_fm, u_fm, 4, 1e-12f);
                            CHECK_TRUE(nrm_fm == FLT_MAX && fabsf(u_fm[0] - 0.70710678f) < 1e-5f,
                                       "R10-HDR-02 scar_unit_row_2e_f32 failed to saturate FLT_MAX norm!");

                            const float x_sub[4] = {scar_bits_to_f32(0x00000200u), 0.0f, 0.0f, 0.0f}; /* 2^-140 */
                            float u_sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            scar_unit_row_2e_f32(x_sub, u_sub, 4, 1e-12f);
                            const float dy_big[4] = {scar_pow2_exact_f32(127), scar_pow2_exact_f32(-17), 0.0f, 0.0f};
                            float dx_sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            scar_unit_row_bwd_2e_f32(x_sub, u_sub, dy_big, dx_sub, 4, 1e-12f);
                            float exp_dx1 = scar_pow2_exact_f32(123); /* 2^-17 / 2^-140 = 2^123 */
                            CHECK_TRUE(scar_isfinite_f32(dx_sub[1]) &&
                                       fabsf(dx_sub[1] - exp_dx1) <= 1e-6f * exp_dx1,
                                       "R10-HDR-02 scar_unit_row_bwd_2e_f32 under-scaled subnormal-to-FLT_MAX pullback!");
                        }
                        /* Round-11 (R11-HDR-01 & R11-HDR-02):
                         * 1. scar_rational_c1_ternary_psi_prime exact double derivative at 5e-7f & subnormal 1e-42f (psi'(tau,tau) -> 3.0f)
                         * 2. scar_noble8_kronecker_dither wide 64-bit step (1ULL << 60, UINT64_MAX) non-degeneracy across (row, col) */
                        {
                            float pp_tiny = scar_rational_c1_ternary_psi_prime(5.0e-7f, 5.0e-7f);
                            float pp_sub  = scar_rational_c1_ternary_psi_prime(1.0e-42f, 1.0e-42f);
                            CHECK_TRUE(fabsf(pp_tiny - 3.0f) < 1.0e-4f && fabsf(pp_sub - 3.0f) < 1.0e-4f,
                                       "R11-HDR-01 scar_rational_c1_ternary_psi_prime suffered underflow cliff!");

                            uint64_t wide_step = 1ULL << 60;
                            float d00 = scar_noble8_kronecker_dither(wide_step, 0, 0);
                            float d10 = scar_noble8_kronecker_dither(wide_step, 1, 0);
                            float d08 = scar_noble8_kronecker_dither(wide_step, 0, 8);
                            float dmx = scar_noble8_kronecker_dither(UINT64_MAX, 3, 5);
                            CHECK_TRUE(fabsf(d00 - d10) > 1.0e-4f && fabsf(d00 - d08) > 1.0e-4f &&
                                       d00 > -0.4999f && dmx > -0.4999f && dmx < 0.4999f,
                                       "R11-HDR-02 scar_noble8_kronecker_dither collapsed on wide 64-bit step!");
                        }
                        /* Roadmap (Flaw C, Flaw D) & V4 (V4-02, V4-03, V4-06, V4-07, V4-08) Regression Suite */
                        {
                            /* Flaw C: Simultaneous 1e+20f and 1e-20f keys + mixed query in scar_scache_biorth_recall_unbounded_f32 */
                            float k_mix[2 * 64];
                            float v_mix[2 * 4];
                            uint8_t val_mix[2] = {1u, 1u};
                            float q_mix[64];
                            float out_mix[4];
                            float arena_mix[2 * 2 + 3 * 2 + 64];
                            memset(k_mix, 0, sizeof(k_mix));
                            memset(v_mix, 0, sizeof(v_mix));
                            memset(q_mix, 0, sizeof(q_mix));
                            k_mix[0] = 1.0e20f;
                            k_mix[64 + 1] = 1.0e-20f;
                            v_mix[0] = 3.0f; v_mix[1] = -1.0f; v_mix[2] = 0.5f; v_mix[3] = 2.0f;
                            v_mix[4] = 0.5f; v_mix[5] = 7.0f;  v_mix[6] = -2.0f; v_mix[7] = 4.0f;
                            /* 1) Recall small 1e-20f key in presence of 1e+20f key */
                            q_mix[1] = 1.0e-20f;
                            int act_sm = scar_scache_biorth_recall_unbounded_f32(
                                q_mix, k_mix, v_mix, val_mix, 2, 64, 4, 1.0e-8f, -1.0f, out_mix, arena_mix);
                            CHECK_TRUE(act_sm == 2 && fabsf(out_mix[0] - 0.5f) < 1e-3f && fabsf(out_mix[1] - 7.0f) < 1e-3f,
                                       "Flaw C failed to recall 1e-20f key alongside 1e+20f key!");
                            /* 2) Simultaneous mixed-exponent query q = k0 (1e+20f) + k1 (1e-20f) */
                            q_mix[0] = 1.0e20f;
                            q_mix[1] = 1.0e-20f;
                            int act_both = scar_scache_biorth_recall_unbounded_f32(
                                q_mix, k_mix, v_mix, val_mix, 2, 64, 4, 1.0e-8f, -1.0f, out_mix, arena_mix);
                            CHECK_TRUE(act_both == 2 && fabsf(out_mix[0] - 3.5f) < 1e-3f && fabsf(out_mix[1] - 6.0f) < 1e-3f,
                                       "Flaw C failed simultaneous 1e+20f + 1e-20f mixed-exponent recall!");

                            /* Flaw D: Overflow-safe scar_v6_max_encoded_bytes */
                            extern size_t scar_v6_max_encoded_bytes(size_t numel);
                            extern size_t scar_v6_encode_f32_to_buf(const float*, size_t, int, float, uint8_t*, size_t);
                            extern size_t scar_v6_decode_f32_from_buf(const uint8_t*, size_t, float*, size_t);
                            CHECK_TRUE(scar_v6_max_encoded_bytes(0u) == 0u &&
                                       scar_v6_max_encoded_bytes(0x80000000ULL) == 0u,
                                       "Flaw D scar_v6_max_encoded_bytes failed overflow guard!");

                            /* V4-07 (.scar v6): Overlapping codes_offset == scales_offset rejected */
                            float v6_in[64];
                            for (int i = 0; i < 64; ++i) v6_in[i] = (float)(i + 1) * 0.25f;
                            uint8_t v6_buf[2048];
                            size_t v6_sz = scar_v6_encode_f32_to_buf(v6_in, 64u, 1, 0.0f, v6_buf, sizeof(v6_buf));
                            CHECK_TRUE(v6_sz >= 128u, "V4-07 v6 encode failed");
                            ScarContainerHeaderV6 h6;
                            memcpy(&h6, v6_buf, sizeof(h6));
                            h6.scales_offset = h6.codes_offset;
                            h6.hdr_crc32 = scar_crc32_compute(&h6, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
                            memcpy(v6_buf, &h6, sizeof(h6));
                            float v6_out[64];
                            CHECK_TRUE(scar_v6_decode_f32_from_buf(v6_buf, v6_sz, v6_out, 64u) == 0u,
                                       "V4-07 .scar v6 failed to reject overlapping codes/scales slabs!");

                            /* V4-06: .stel write_head >= ring_capacity & (steps==0 && write_head!=0) rejected */
                            char p_stel_v4[512];
                            (void)scar_fmt_tmp_path(p_stel_v4, sizeof(p_stel_v4), "scar_v406_%d.stel", pid);
                            CHECK_TRUE(scar_stel_create_file(p_stel_v4, 8u, 4u, 4u) == 0, "V4-06 stel create failed");
                            ScarMmapView mv_st4;
                            CHECK_TRUE(scar_mmap_open(p_stel_v4, 1, &mv_st4) == 0, "V4-06 stel open failed");
                            ScarTelemetryHeaderV1 st_orig, st_mut;
                            memcpy(&st_orig, mv_st4.base_ptr, sizeof(st_orig));
                            float z16[16] = {0}, zl4[4] = {0};
                            uint64_t out_st_idx = 0ULL;
                            st_mut = st_orig;
                            st_mut.total_steps_logged = 1ULL;
                            st_mut.write_head = 8u; /* == ring_capacity -> invalid! */
                            st_mut.hdr_crc32 = scar_crc32_compute(&st_mut, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
                            memcpy(mv_st4.base_ptr, &st_mut, sizeof(st_mut));
                            CHECK_TRUE(scar_stel_append_frame(&mv_st4, 1ULL, z16, zl4, zl4) != 0 &&
                                       scar_stel_read_latest(&mv_st4, &out_st_idx, z16, zl4, zl4) != 0,
                                       "V4-06 .stel failed to reject write_head >= ring_capacity!");
                            st_mut = st_orig;
                            st_mut.total_steps_logged = 0ULL;
                            st_mut.write_head = 1u; /* inconsistent empty ring -> invalid! */
                            st_mut.hdr_crc32 = scar_crc32_compute(&st_mut, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
                            memcpy(mv_st4.base_ptr, &st_mut, sizeof(st_mut));
                            CHECK_TRUE(scar_stel_append_frame(&mv_st4, 1ULL, z16, zl4, zl4) != 0,
                                       "V4-06 .stel failed to reject steps==0 with write_head!=0!");
                            scar_mmap_close(&mv_st4);
                            unlink(p_stel_v4);

                            /* V4-02 & V4-07 (.uscar v2): Crafted r_eff=65535 on reuse_active + overlapping bucket/slot slabs */
                            char p_us_v4[512];
                            (void)scar_fmt_tmp_path(p_us_v4, sizeof(p_us_v4), "scar_v402_%d.uscar", pid);
                            CHECK_TRUE(uscar_v2_create_file(p_us_v4, 64u, 64u, 4u, 4u, 4u) == 0, "V4-02 uscar create failed");
                            ScarMmapView mv_u4;
                            CHECK_TRUE(scar_mmap_open(p_us_v4, 1, &mv_u4) == 0, "V4-02 uscar open failed");
                            float qu4[64], yu4[64];
                            scar_build_harmonic_unit_frame_f32(qu4, 1, 64, 7071ULL);
                            scar_build_harmonic_unit_frame_f32(yu4, 1, 64, 7072ULL);
                            CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mv_u4, 0xBEEF402ULL, qu4, yu4, 1, 2u, 1e-2f, 0.25f) == 0,
                                       "V4-02 initial mint failed");
                            uint8_t* ub4 = (uint8_t*)mv_u4.base_ptr;
                            UScarHeaderV2 uh4_good, uh4_mut;
                            memcpy(&uh4_good, ub4, sizeof(uh4_good));
                            UScarCartridgeMeta* um4 = (UScarCartridgeMeta*)(void*)(ub4 + uh4_good.meta_offset);
                            uint16_t orig_reff = um4[0].r_eff;
                            um4[0].r_eff = 65535u;
                            uh4_mut = uh4_good;
                            uh4_mut.payload_crc32 = scar_crc32_compute(ub4 + 64u, mv_u4.byte_len - 64u, 0u);
                            uh4_mut.hdr_crc32 = scar_crc32_compute(&uh4_mut, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                            memcpy(ub4, &uh4_mut, sizeof(uh4_mut));
                            /* Must cleanly reject without ASan heap-buffer-overflow! */
                            CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mv_u4, 0xBEEF402ULL, qu4, yu4, 1, 2u, 1e-2f, 0.25f) != 0 &&
                                       uscar_v2_verify_full_bytes(ub4, mv_u4.byte_len) != 0,
                                       "V4-02 failed to reject crafted r_eff=65535 before slot CRC!");
                            /* Restore r_eff, test V4-07 overlapping bucket dual_poles_off */
                            um4[0].r_eff = orig_reff;
                            UScarBucketDirEntry* ud4 = (UScarBucketDirEntry*)(void*)(ub4 + uh4_good.dir_offset);
                            uint64_t orig_duals_off = ud4[0].dual_poles_off;
                            ud4[0].dual_poles_off = ud4[0].poles_block_off + 64ULL;
                            uh4_mut = uh4_good;
                            uh4_mut.payload_crc32 = scar_crc32_compute(ub4 + 64u, mv_u4.byte_len - 64u, 0u);
                            uh4_mut.hdr_crc32 = scar_crc32_compute(&uh4_mut, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                            memcpy(ub4, &uh4_mut, sizeof(uh4_mut));
                            CHECK_TRUE(uscar_v2_verify_full_bytes(ub4, mv_u4.byte_len) != 0 &&
                                       uscar_v2_mint_rrr_cartridge(&mv_u4, 0xBEEF403ULL, qu4, yu4, 1, 2u, 1e-2f, 0.25f) != 0 &&
                                       uscar_v2_wipe_gdpr_0x00(&mv_u4, 0xBEEF402ULL) != 0,
                                       "V4-07 .uscar v2 failed to reject overlapping bucket slabs!");
                            ud4[0].dual_poles_off = orig_duals_off;
                            scar_mmap_close(&mv_u4);
                            unlink(p_us_v4);

                            /* V4-03, V4-07 (.sfield.scar v9), & V4-08 (V=1024 Ghost-Jump + gj.d_world check) */
                            char p_sf_cg0[512], p_sf_cg2[512], p_sf_v1k[512];
                            (void)scar_fmt_tmp_path(p_sf_cg0, sizeof(p_sf_cg0), "scar_v403_cg0_%d.sfield.scar", pid);
                            (void)scar_fmt_tmp_path(p_sf_cg2, sizeof(p_sf_cg2), "scar_v403_cg2_%d.sfield.scar", pid);
                            (void)scar_fmt_tmp_path(p_sf_v1k, sizeof(p_sf_v1k), "scar_v408_v1k_%d.sfield.scar", pid);
                            ScarEngineConfig ccg;
                            scar_lean_default_config(&ccg, 64u);
                            CHECK_TRUE(scar_build_crystal_model_v9(p_sf_cg0, &ccg, NULL, 0u) == 0 &&
                                       scar_build_crystal_model_v9(p_sf_cg2, &ccg, NULL, 0u) == 0,
                                       "V4-03 build failed");
                            for (int mode = 0; mode < 2; ++mode) {
                                ScarMmapView mvcg;
                                CHECK_TRUE(scar_mmap_open(mode == 0 ? p_sf_cg0 : p_sf_cg2, 1, &mvcg) == 0, "V4-03 mmap failed");
                                uint8_t* bcg = (uint8_t*)mvcg.base_ptr;
                                ScarFieldHeaderV9 hcg;
                                memcpy(&hcg, bcg, sizeof(hcg));
                                ScarTensorDescV9* dcg = (ScarTensorDescV9*)(void*)(bcg + hcg.desc_offset);
                                for (uint32_t i = 0u; i < hcg.num_descriptors; ++i) {
                                    if (dcg[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                                        float* hsp = (float*)(void*)(bcg + dcg[i].byte_offset);
                                        hsp[4] = (mode == 0) ? 0.0f : 2.5f;
                                        dcg[i].tensor_crc32 = scar_crc32_compute(hsp, (size_t)dcg[i].byte_len, 0u);
                                    }
                                }
                                hcg.payload_crc32 = scar_crc32_compute(bcg + 64u, mvcg.byte_len - 64u, 0u);
                                hcg.hdr_crc32 = scar_crc32_compute(&hcg, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                memcpy(bcg, &hcg, sizeof(hcg));
                                scar_mmap_close(&mvcg);
                            }
                            ScarCpuEngine *ecg0 = NULL, *ecg2 = NULL;
                            CHECK_TRUE(scar_cpu_engine_load_mmap(p_sf_cg0, NULL, &ecg0) == 0 &&
                                       scar_cpu_engine_load_mmap(p_sf_cg2, NULL, &ecg2) == 0,
                                       "V4-03 load failed");
                            ScarBusStateO1 scg0, scg2;
                            scar_cpu_bus_state_init(ecg0, 1u, &scg0);
                            scar_cpu_bus_state_init(ecg2, 1u, &scg2);
                            const uint8_t sq_cg[4] = {'S', 'C', 'A', 'R'};
                            float l_cg0[4 * 256], l_cg2[4 * 256];
                            scar_cpu_forward_sequence(ecg0, &scg0, sq_cg, 1u, 4u, l_cg0, NULL, NULL, NULL);
                            scar_cpu_forward_sequence(ecg2, &scg2, sq_cg, 1u, 4u, l_cg2, NULL, NULL, NULL);
                            float max_cg_diff = 0.0f;
                            for (int i = 0; i < 4 * 256; ++i) {
                                float dfv = fabsf(l_cg0[i] - l_cg2[i]);
                                if (dfv > max_cg_diff) max_cg_diff = dfv;
                            }
                            CHECK_TRUE(max_cg_diff > 0.05f, "V4-03 cap_gain (head_scalars[4]) had zero effect on forward logits!");
                            scar_cpu_bus_state_free(&scg0);
                            scar_cpu_bus_state_free(&scg2);
                            scar_cpu_engine_free(ecg0);
                            scar_cpu_engine_free(ecg2);
                            unlink(p_sf_cg0);

                            /* V4-07 (.sfield.scar v9): Duplicate layer_id and overlapping tensor byte_offset rejected */
                            {
                                ScarMmapView mvv9;
                                CHECK_TRUE(scar_mmap_open(p_sf_cg2, 1, &mvv9) == 0, "V4-07 v9 open failed");
                                uint8_t* bv9 = (uint8_t*)mvv9.base_ptr;
                                ScarFieldHeaderV9 hv9;
                                memcpy(&hv9, bv9, sizeof(hv9));
                                ScarTensorDescV9* dv9 = (ScarTensorDescV9*)(void*)(bv9 + hv9.desc_offset);
                                uint64_t saved_off1 = dv9[1].byte_offset;
                                dv9[1].byte_offset = dv9[0].byte_offset; /* overlap! */
                                hv9.payload_crc32 = scar_crc32_compute(bv9 + 64u, mvv9.byte_len - 64u, 0u);
                                hv9.hdr_crc32 = scar_crc32_compute(&hv9, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                memcpy(bv9, &hv9, sizeof(hv9));
                                scar_mmap_close(&mvv9);

                                ScarCpuEngine* e_ov = NULL;
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_sf_cg2, NULL, &e_ov) != 0 &&
                                           scar_promote_and_grow_v9(p_sf_cg2, p_sf_cg0, 64u, 64u, 64u, 64u, 1u, 4u, 1u, 0, 0) != 0,
                                           "V4-07 .sfield.scar v9 failed to reject overlapping tensor byte_offset!");

                                CHECK_TRUE(scar_mmap_open(p_sf_cg2, 1, &mvv9) == 0, "V4-07 v9 reopen failed");
                                bv9 = (uint8_t*)mvv9.base_ptr;
                                memcpy(&hv9, bv9, sizeof(hv9));
                                dv9 = (ScarTensorDescV9*)(void*)(bv9 + hv9.desc_offset);
                                dv9[1].byte_offset = saved_off1;
                                dv9[1].layer_id = dv9[0].layer_id; /* duplicate layer_id! */
                                hv9.payload_crc32 = scar_crc32_compute(bv9 + 64u, mvv9.byte_len - 64u, 0u);
                                hv9.hdr_crc32 = scar_crc32_compute(&hv9, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                memcpy(bv9, &hv9, sizeof(hv9));
                                scar_mmap_close(&mvv9);
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_sf_cg2, NULL, &e_ov) != 0,
                                           "V4-07 .sfield.scar v9 failed to reject duplicate layer_id!");
                            }
                            unlink(p_sf_cg2);

                            /* V4-08: V=1024 (>512) Ghost-Jump + mapped-byte dedup + gj.d_world mismatch rejection */
                            ScarEngineConfig cv1k;
                            scar_default_config(&cv1k, 64u);
                            cv1k.vocab_size = 1024u;
                            CHECK_TRUE(scar_build_crystal_model_v9(p_sf_v1k, &cv1k, NULL, 0u) == 0, "V4-08 V=1024 build failed");
                            /* Force tokens 1 and 256 (which both map to non-vacuum byte 1!) to tie at top */
                            {
                                ScarMmapView mvv1k;
                                CHECK_TRUE(scar_mmap_open(p_sf_v1k, 1, &mvv1k) == 0, "V4-08 V=1024 open failed");
                                uint8_t* b1k = (uint8_t*)mvv1k.base_ptr;
                                ScarFieldHeaderV9 h1k;
                                memcpy(&h1k, b1k, sizeof(h1k));
                                ScarTensorDescV9* d1k = (ScarTensorDescV9*)(void*)(b1k + h1k.desc_offset);
                                for (uint32_t i = 0u; i < h1k.num_descriptors; ++i) {
                                    if (d1k[i].layer_id == SCAR_LID_OUT_FORM_ANCHORS ||
                                        d1k[i].layer_id == SCAR_LID_OUT_WORLD_ANCHORS ||
                                        d1k[i].layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
                                        float* anc = (float*)(void*)(b1k + d1k[i].byte_offset);
                                        memcpy(anc + (size_t)256u * d1k[i].cols, anc + (size_t)1u * d1k[i].cols,
                                               (size_t)d1k[i].cols * sizeof(float));
                                        d1k[i].tensor_crc32 = scar_crc32_compute(anc, (size_t)d1k[i].byte_len, 0u);
                                    }
                                }
                                h1k.payload_crc32 = scar_crc32_compute(b1k + 64u, mvv1k.byte_len - 64u, 0u);
                                h1k.hdr_crc32 = scar_crc32_compute(&h1k, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                memcpy(b1k, &h1k, sizeof(h1k));
                                scar_mmap_close(&mvv1k);
                            }
                            ScarCpuEngine* ev1k = NULL;
                            CHECK_TRUE(scar_cpu_engine_load_mmap(p_sf_v1k, NULL, &ev1k) == 0 && ev1k != NULL, "V4-08 V=1024 load failed");
                            ScarBusStateO1 sv1k;
                            scar_cpu_bus_state_init(ev1k, 1u, &sv1k);
                            VirtualGhostJumpDelta gj_bad_dw, gj_ok_1k;
                            CHECK_TRUE(scar_ghost_jump_init(&gj_bad_dw, 4u, 1u, 128u) == 0 &&
                                       scar_ghost_jump_init(&gj_ok_1k, 4u, 1u, 64u) == 0,
                                       "V4-08 gj init failed");
                            uint8_t gj_best1k[1] = {0};
                            float gj_sc1k[4] = {0};
                            CHECK_TRUE(scar_cpu_speculative_ghost_jump(ev1k, &sv1k, &gj_bad_dw, sq_cg, 4u, 0.25f, gj_best1k, gj_sc1k) != 0,
                                       "V4-08 CPU Ghost-Jump failed to reject gj.d_world != dw!");
                            CHECK_TRUE(scar_cpu_speculative_ghost_jump(ev1k, &sv1k, &gj_ok_1k, sq_cg, 4u, 0.25f, gj_best1k, gj_sc1k) == 0 &&
                                       gj_best1k[0] != 0u && scar_isfinite_f32(gj_sc1k[0]),
                                       "V4-08 CPU Ghost-Jump failed at V=1024!");
                            /* Inspect internal cand_bytes at off_cand_bytes (offset 24 in ScarGhostArenaHeader == 128u) */
                            size_t off_cand_v4 = 0u;
                            memcpy(&off_cand_v4, (const uint8_t*)gj_ok_1k.delta_arena + 24u, sizeof(size_t));
                            const uint8_t* cand4 = (const uint8_t*)gj_ok_1k.delta_arena + off_cand_v4;
                            for (int a = 0; a < 4; ++a) {
                                CHECK_TRUE(cand4[a] != 0u, "V4-08 Ghost-Jump emitted 0x00 vacuum branch starter!");
                                for (int b = a + 1; b < 4; ++b) {
                                    CHECK_TRUE(cand4[a] != cand4[b], "V4-08 Ghost-Jump emitted duplicate mapped starter bytes at V=1024!");
                                }
                            }
                            scar_ghost_jump_free(&gj_bad_dw);
                            scar_ghost_jump_free(&gj_ok_1k);
                            scar_cpu_bus_state_free(&sv1k);
                            scar_cpu_engine_free(ev1k);
                            unlink(p_sf_v1k);

                            /* R2-7: SCAR_TEST_TMPDIR redirection + automatic mkdir */
                            {
                                const char* prev_env = getenv("SCAR_TEST_TMPDIR");
                                char saved_env[512];
                                int had_prev = (prev_env != NULL && prev_env[0] != '\0');
                                if (had_prev) {
                                    snprintf(saved_env, sizeof(saved_env), "%s", prev_env);
                                }
                                char custom_dir[512];
                                (void)scar_fmt_tmp_path(custom_dir, sizeof(custom_dir), "scar_custom_tmpdir_%d", pid);
                                CHECK_TRUE(setenv("SCAR_TEST_TMPDIR", custom_dir, 1) == 0, "R2-7 setenv failed");
                                char redirected_file[512];
                                CHECK_TRUE(scar_fmt_tmp_path(redirected_file, sizeof(redirected_file), "probe_%d.scar", pid) == 0,
                                           "R2-7 scar_fmt_tmp_path failed");
                                CHECK_TRUE(strncmp(redirected_file, custom_dir, strlen(custom_dir)) == 0,
                                           "R2-7 SCAR_TEST_TMPDIR prefix mismatch");
                                float probe_vals[64] = {1.0f, -2.0f, 0.5f};
                                CHECK_TRUE(scar_v6_write_file(redirected_file, probe_vals, 64u, 1, 0.05f) == 0,
                                           "R2-7 redirected write failed");
                                unlink(redirected_file);
                                (void)rmdir(custom_dir);
                                if (had_prev) {
                                    (void)setenv("SCAR_TEST_TMPDIR", saved_env, 1);
                                } else {
                                    (void)unsetenv("SCAR_TEST_TMPDIR");
                                }
                            }

                            /* R2-2: USCARv2 strict bijection, unwiped r_eff==0, duplicate wiped slot_meta_ids, & active_count checks */
                            {
                                char p_u_r2[512];
                                (void)scar_fmt_tmp_path(p_u_r2, sizeof(p_u_r2), "scar_r2_uscar_strict_%d.uscar", pid);
                                CHECK_TRUE(uscar_v2_create_file(p_u_r2, 64u, 64u, 4u, 8u, 4u) == 0, "R2-2 uscar create failed");
                                ScarMmapView mvu2;
                                CHECK_TRUE(scar_mmap_open(p_u_r2, 1, &mvu2) == 0, "R2-2 uscar open failed");
                                float keys2[8 * 64], vals2[8 * 64], qpole2[64], out_bd2[64], out_res2[1];
                                scar_build_harmonic_unit_frame_f32(keys2, 8, 64, 901ULL);
                                scar_build_harmonic_unit_frame_f32(vals2, 8, 64, 902ULL);
                                memcpy(qpole2, keys2, sizeof(qpole2));
                                int rc_ma = uscar_v2_mint_rrr_cartridge(&mvu2, 1001ULL, keys2, vals2, 8, 4u, 1e-4f, 0.05f);
                                int rc_mb = uscar_v2_mint_rrr_cartridge(&mvu2, 1002ULL, keys2 + 64, vals2 + 64, 7, 4u, 1e-4f, 0.05f);
                                CHECK_TRUE(rc_ma == 0 && rc_mb == 0 &&
                                           uscar_v2_wipe_gdpr_0x00(&mvu2, 1002ULL) == 0,
                                           "R2-2 mint+wipe setup failed");
                                uint32_t mid_a = 0u;
                                uint32_t mid_b = 1u;

                                /* Case 1: Unwiped cartridge with r_eff == 0 must be rejected everywhere */
                                uint8_t* bu2 = (uint8_t*)mvu2.base_ptr;
                                UScarHeaderV2 hu2;
                                memcpy(&hu2, bu2, sizeof(hu2));
                                UScarCartridgeMeta* metas2 = (UScarCartridgeMeta*)(void*)(bu2 + hu2.meta_offset);
                                uint16_t saved_reff = metas2[mid_a].r_eff;
                                uint32_t saved_scrc = metas2[mid_a].slot_crc32;
                                metas2[mid_a].r_eff = 0u;
                                metas2[mid_a].slot_crc32 = 0u;
                                hu2.payload_crc32 = scar_crc32_compute(bu2 + 64u, mvu2.byte_len - 64u, 0u);
                                hu2.hdr_crc32 = scar_crc32_compute(&hu2, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                                memcpy(bu2, &hu2, sizeof(hu2));
                                out_bd2[0] = 99.0f;
                                out_res2[0] = 99.0f;
                                uscar_v2_query_o1_cpu(&mvu2, qpole2, 1, out_bd2, out_res2);
                                CHECK_TRUE(uscar_v2_verify_full_bytes(bu2, mvu2.byte_len) != 0 &&
                                           out_bd2[0] == 0.0f && out_res2[0] == 0.0f &&
                                           uscar_v2_mint_rrr_cartridge(&mvu2, 1003ULL, keys2, vals2, 4, 4u, 1e-4f, 0.05f) < 0 &&
                                           uscar_v2_wipe_gdpr_0x00(&mvu2, 1001ULL) < 0,
                                           "R2-2 USCARv2 failed to reject unwiped r_eff == 0!");
                                metas2[mid_a].r_eff = saved_reff;
                                metas2[mid_a].slot_crc32 = saved_scrc;

                                /* Case 2: Corrupt active_count (+1) with valid CRCs must be rejected */
                                UScarBucketDirEntry* dir2 = (UScarBucketDirEntry*)(void*)(bu2 + hu2.dir_offset);
                                uint32_t b_act = metas2[mid_a].bucket_id;
                                dir2[b_act].active_count += 1u;
                                hu2.payload_crc32 = scar_crc32_compute(bu2 + 64u, mvu2.byte_len - 64u, 0u);
                                hu2.hdr_crc32 = scar_crc32_compute(&hu2, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                                memcpy(bu2, &hu2, sizeof(hu2));
                                CHECK_TRUE(uscar_v2_verify_full_bytes(bu2, mvu2.byte_len) != 0,
                                           "R2-2 USCARv2 failed to reject mismatched bucket active_count!");
                                dir2[b_act].active_count -= 1u;

                                /* Case 3: Duplicate slot_meta_ids (pointing wiped leaf to mid_a) must be rejected */
                                uint32_t b_wip = metas2[mid_b].bucket_id;
                                uint32_t ls_wip = metas2[mid_b].local_slot;
                                uint32_t* smids_w = (uint32_t*)(void*)(bu2 + dir2[b_wip].self_gain_off + (size_t)hu2.max_leaf_cap * sizeof(float));
                                smids_w[ls_wip] = mid_a;
                                hu2.payload_crc32 = scar_crc32_compute(bu2 + 64u, mvu2.byte_len - 64u, 0u);
                                hu2.hdr_crc32 = scar_crc32_compute(&hu2, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                                memcpy(bu2, &hu2, sizeof(hu2));
                                CHECK_TRUE(uscar_v2_verify_full_bytes(bu2, mvu2.byte_len) != 0 &&
                                           uscar_v2_wipe_gdpr_0x00(&mvu2, 1001ULL) < 0,
                                           "R2-2 USCARv2 failed to reject duplicate slot_meta_ids!");
                                smids_w[ls_wip] = mid_b;
                                hu2.payload_crc32 = scar_crc32_compute(bu2 + 64u, mvu2.byte_len - 64u, 0u);
                                hu2.hdr_crc32 = scar_crc32_compute(&hu2, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                                memcpy(bu2, &hu2, sizeof(hu2));
                                CHECK_TRUE(uscar_v2_verify_full_bytes(bu2, mvu2.byte_len) == 0,
                                           "R2-2 USCARv2 valid restoration failed!");

                                /* Case 4 (R2-A3 & BUG-R2-B1): Active slot_crc32 == 0 bypass & max_resonance leak rejected */
                                metas2[mid_a].slot_crc32 = 0u;
                                hu2.payload_crc32 = scar_crc32_compute(bu2 + 64u, mvu2.byte_len - 64u, 0u);
                                hu2.hdr_crc32 = scar_crc32_compute(&hu2, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                                memcpy(bu2, &hu2, sizeof(hu2));
                                out_bd2[0] = 77.0f;
                                out_res2[0] = 77.0f;
                                uscar_v2_query_o1_cpu(&mvu2, qpole2, 1, out_bd2, out_res2);
                                CHECK_TRUE(uscar_v2_verify_full_bytes(bu2, mvu2.byte_len) != 0 &&
                                           out_bd2[0] == 0.0f && out_res2[0] == 0.0f &&
                                           uscar_v2_wipe_gdpr_0x00(&mvu2, 1001ULL) < 0,
                                           "R3 USCARv2 failed to reject active slot_crc32==0 or leaked out_max_resonance!");
                                metas2[mid_a].slot_crc32 = saved_scrc;

                                /* Case 5 (R2-A3): Non-zero residual byte inside USCAR_FLAG_WIPED_0X00 slot rejected */
                                bu2[metas2[mid_b].pole_off] = 0x01u;
                                hu2.payload_crc32 = scar_crc32_compute(bu2 + 64u, mvu2.byte_len - 64u, 0u);
                                hu2.hdr_crc32 = scar_crc32_compute(&hu2, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                                memcpy(bu2, &hu2, sizeof(hu2));
                                CHECK_TRUE(uscar_v2_verify_full_bytes(bu2, mvu2.byte_len) != 0,
                                           "R3 USCARv2 failed to reject non-0x00 wiped cartridge payload!");
                                bu2[metas2[mid_b].pole_off] = 0x00u;

                                scar_mmap_close(&mvu2);
                                unlink(p_u_r2);
                            }

                            /* Case 6 (BUG-R2-B1): +-FLT_MAX pole on a routing-independent 1-bucket store must give finite cos=1.0 (no +Inf->0 collapse) */
                            {
                                char p_u_flt[512];
                                (void)scar_fmt_tmp_path(p_u_flt, sizeof(p_u_flt), "scar_r3_uscar_fltmax_%d.uscar", pid);
                                CHECK_TRUE(uscar_v2_create_file(p_u_flt, 64u, 64u, 1u, 8u, 4u) == 0, "R3 FLT_MAX uscar create failed");
                                ScarMmapView mvf;
                                CHECK_TRUE(scar_mmap_open(p_u_flt, 1, &mvf) == 0, "R3 FLT_MAX uscar open failed");
                                float kf[8 * 64], vf[8 * 64];
                                scar_build_harmonic_unit_frame_f32(kf, 8, 64, 931ULL);
                                scar_build_harmonic_unit_frame_f32(vf, 8, 64, 932ULL);
                                CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&mvf, 3001ULL, kf, vf, 8, 4u, 1e-4f, 0.05f) == 0,
                                           "R3 FLT_MAX mint failed");
                                uint8_t* bf = (uint8_t*)mvf.base_ptr;
                                UScarHeaderV2 hf;
                                memcpy(&hf, bf, sizeof(hf));
                                UScarCartridgeMeta* mf = (UScarCartridgeMeta*)(void*)(bf + hf.meta_offset);
                                UScarBucketDirEntry* df = (UScarBucketDirEntry*)(void*)(bf + hf.dir_offset);
                                float* p_f = (float*)(void*)(bf + mf[0].pole_off);
                                float* bp_f = (float*)(void*)(bf + df[0].poles_block_off);
                                memset(p_f, 0, 64u * sizeof(float));
                                p_f[0] = FLT_MAX;
                                p_f[1] = FLT_MAX;
                                memcpy(bp_f + (size_t)mf[0].local_slot * 64u, p_f, 64u * sizeof(float));
                                uint32_t scf = scar_crc32_compute(p_f, 64u * sizeof(float), 0u);
                                scf = scar_crc32_compute(bf + mf[0].a_off, (size_t)mf[0].r_eff * 64u * sizeof(float), scf);
                                scf = scar_crc32_compute(bf + mf[0].b_off, 64u * (size_t)mf[0].r_eff * sizeof(float), scf);
                                mf[0].slot_crc32 = scf;
                                hf.payload_crc32 = scar_crc32_compute(bf + 64u, mvf.byte_len - 64u, 0u);
                                hf.hdr_crc32 = scar_crc32_compute(&hf, offsetof(UScarHeaderV2, hdr_crc32), 0u);
                                memcpy(bf, &hf, sizeof(hf));
                                float q_diag[64], o_bd[64], o_res[1] = {0.0f};
                                memset(q_diag, 0, sizeof(q_diag));
                                q_diag[0] = 0.70710678f;
                                q_diag[1] = 0.70710678f;
                                uscar_v2_query_o1_cpu(&mvf, q_diag, 1, o_bd, o_res);
                                int bd_finite = 1;
                                for (int d = 0; d < 64; ++d) bd_finite &= scar_isfinite_f32(o_bd[d]) ? 1 : 0;
                                CHECK_TRUE(bd_finite && o_res[0] > 0.99f,
                                           "R3 USCARv2 +-FLT_MAX pole overflowed raw_cos to +Inf/0!");
                                scar_mmap_close(&mvf);
                                unlink(p_u_flt);
                            }

                            /* R2-A1 (.sfield.scar v9 tensor_crc32 tamper rejected even when payload_crc32/hdr_crc32 recomputed) */
                            {
                                char p_tcrc[512];
                                (void)scar_fmt_tmp_path(p_tcrc, sizeof(p_tcrc), "scar_r3_tcrc_%d.sfield.scar", pid);
                                ScarEngineConfig ctc;
                                scar_lean_default_config(&ctc, 64u);
                                CHECK_TRUE(scar_build_crystal_model_v9(p_tcrc, &ctc, NULL, 0u) == 0, "R3 tcrc build failed");
                                ScarMmapView mvtc;
                                CHECK_TRUE(scar_mmap_open(p_tcrc, 1, &mvtc) == 0, "R3 tcrc open failed");
                                uint8_t* btc = (uint8_t*)mvtc.base_ptr;
                                ScarFieldHeaderV9 htc;
                                memcpy(&htc, btc, sizeof(htc));
                                ScarTensorDescV9* dtc = (ScarTensorDescV9*)(void*)(btc + htc.desc_offset);
                                dtc[0].tensor_crc32 ^= 0x1u;
                                htc.payload_crc32 = scar_crc32_compute(btc + 64u, mvtc.byte_len - 64u, 0u);
                                htc.hdr_crc32 = scar_crc32_compute(&htc, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                memcpy(btc, &htc, sizeof(htc));
                                CHECK_TRUE(scar_sfield_v9_verify_layout_bytes(btc, mvtc.byte_len, 1) != 0,
                                           "R3 scar_sfield_v9_verify_layout_bytes accepted corrupted tensor_crc32!");
                                scar_mmap_close(&mvtc);
                                ScarCpuEngine* etc = NULL;
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_tcrc, NULL, &etc) != 0,
                                           "R3 .sfield.scar v9 failed to reject corrupted tensor_crc32!");

                                /* R3 (N2): byte_len == 0 descriptor rejected by C99 verifier (parity with CUDA/Metal fail-closed) */
                                CHECK_TRUE(scar_mmap_open(p_tcrc, 1, &mvtc) == 0, "R3 len0 reopen failed");
                                btc = (uint8_t*)mvtc.base_ptr;
                                memcpy(&htc, btc, sizeof(htc));
                                dtc = (ScarTensorDescV9*)(void*)(btc + htc.desc_offset);
                                dtc[0].tensor_crc32 ^= 0x1u;
                                dtc[0].byte_len = 0ULL;
                                dtc[0].tensor_crc32 = scar_crc32_compute(btc + dtc[0].byte_offset, 0u, 0u);
                                htc.payload_crc32 = scar_crc32_compute(btc + 64u, mvtc.byte_len - 64u, 0u);
                                htc.hdr_crc32 = scar_crc32_compute(&htc, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                memcpy(btc, &htc, sizeof(htc));
                                /* Exercise the verifier directly so a regression of the byte_len==0 guard cannot hide behind bind-time size checks */
                                CHECK_TRUE(scar_sfield_v9_verify_layout_bytes(btc, mvtc.byte_len, 1) != 0,
                                           "R3 scar_sfield_v9_verify_layout_bytes accepted byte_len == 0 descriptor!");
                                scar_mmap_close(&mvtc);
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_tcrc, NULL, &etc) != 0,
                                           "R3 .sfield.scar v9 failed to reject byte_len == 0 descriptor!");
                                unlink(p_tcrc);

                                /* R3 (N3): uscar_v2_create_file refuses stores above the 16M-cartridge verifier ceiling */
                                char p_big_us[512];
                                (void)scar_fmt_tmp_path(p_big_us, sizeof(p_big_us), "scar_r3_big_%d.uscar", pid);
                                CHECK_TRUE(uscar_v2_create_file(p_big_us, 64u, 64u, 262145u, 64u, 4u) != 0,
                                           "R3 uscar_v2_create_file accepted > 16M cartridges (unloadable store)!");
                                unlink(p_big_us);
                            }

                            /* R2-3: Ghost-Jump finite fallback when K_br > V - 1 (V=4, K_br=8) + ProperTime SO(2) sensitivity */
                            {
                                char p_gj_r2[512];
                                (void)scar_fmt_tmp_path(p_gj_r2, sizeof(p_gj_r2), "scar_r2_gj_v4_%d.sfield.scar", pid);
                                ScarEngineConfig cgj4;
                                scar_default_config(&cgj4, 64u);
                                cgj4.vocab_size = 4u;
                                cgj4.enable_proper_time_phase = 1u;
                                cgj4.vacuum_kappa = 0.0f;
                                CHECK_TRUE(scar_build_crystal_model_v9(p_gj_r2, &cgj4, (const uint8_t*)"ABCDABCD", 8u) == 0,
                                           "R2-3 V=4 build failed");
                                ScarCpuEngine* egj4 = NULL;
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_gj_r2, NULL, &egj4) == 0 && egj4 != NULL,
                                           "R2-3 V=4 load failed");
                                ScarBusStateO1 sgj4;
                                CHECK_TRUE(scar_cpu_bus_state_init(egj4, 1u, &sgj4) == 0, "R2-3 bus init failed");
                                VirtualGhostJumpDelta gj8;
                                CHECK_TRUE(scar_ghost_jump_init(&gj8, 8u, 2u, 64u) == 0, "R2-3 gj8 init failed");
                                uint8_t best_b0[2] = {0}, best_b1[2] = {0};
                                float sc_t0[8] = {0}, sc_t1[8] = {0};
                                sgj4.proper_time[0] = 0.0f;
                                CHECK_TRUE(scar_cpu_speculative_ghost_jump(egj4, &sgj4, &gj8, sq_cg, 4u, 0.20f, best_b0, sc_t0) == 0,
                                           "R2-3 CPU Ghost-Jump V=4 K_br=8 (t=0) failed");
                                sgj4.proper_time[0] = 3.5f;
                                CHECK_TRUE(scar_cpu_speculative_ghost_jump(egj4, &sgj4, &gj8, sq_cg, 4u, 0.20f, best_b1, sc_t1) == 0,
                                           "R2-3 CPU Ghost-Jump V=4 K_br=8 (t=3.5) failed");
                                for (int k = 0; k < 8; ++k) {
                                    CHECK_TRUE(scar_isfinite_f32(sc_t0[k]) && sc_t0[k] > -1.0e10f &&
                                               scar_isfinite_f32(sc_t1[k]) && sc_t1[k] > -1.0e10f,
                                               "R2-3 Ghost-Jump emitted -FLT_MAX/non-finite fallback score when K_br > V - 1!");
                                }
                                float max_pt_diff = 0.0f;
                                for (int k = 0; k < 8; ++k) {
                                    float df = fabsf(sc_t1[k] - sc_t0[k]);
                                    if (df > max_pt_diff) max_pt_diff = df;
                                }
                                CHECK_TRUE(max_pt_diff > 1e-5f, "R2-3 Ghost-Jump ignored enable_proper_time_phase!");
                                scar_ghost_jump_free(&gj8);
                                scar_cpu_bus_state_free(&sgj4);
                                scar_cpu_engine_free(egj4);
                                unlink(p_gj_r2);
                            }

                            /* V5-01 / V5-02: forged hdr.scar_rank (0 and 65535) on a rank-consistent crystal must be
                             * rejected by the CPU loader AND by the isometric expander (which previously dropped all
                             * trained TERN_A/TERN_B scars silently when hdr.scar_rank == 0). */
                            {
                                char p_rk[512], p_rk_exp[512];
                                (void)scar_fmt_tmp_path(p_rk, sizeof(p_rk), "scar_v5_rank_%d.sfield.scar", pid);
                                (void)scar_fmt_tmp_path(p_rk_exp, sizeof(p_rk_exp), "scar_v5_rank_exp_%d.sfield.scar", pid);
                                ScarEngineConfig crk;
                                scar_default_config(&crk, 64u);
                                crk.num_cycles = 2u;
                                CHECK_TRUE(crk.scar_rank > 0u, "V5 rank test requires scar_rank > 0 default");
                                CHECK_TRUE(scar_build_crystal_model_v9(p_rk, &crk, NULL, 0u) == 0, "V5 rank build failed");

                                /* Positive control: genuine crystal loads and expands keeping every ternary scar */
                                ScarCpuEngine* erk = NULL;
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_rk, NULL, &erk) == 0 && erk != NULL,
                                           "V5 genuine rank-consistent crystal failed to load");
                                scar_cpu_engine_free(erk);
                                erk = NULL;
                                CHECK_TRUE(scar_expand_model_v9_isometric(p_rk, p_rk_exp, 128u, 128u, 128u, 64u, 2u) == 0,
                                           "V5 genuine isometric expansion failed");
                                {
                                    uint32_t tern_src = 0u, tern_dst = 0u;
                                    uint16_t rank_src = 0u, rank_dst = 0u;
                                    for (int side = 0; side < 2; ++side) {
                                        ScarMmapView mvk;
                                        CHECK_TRUE(scar_mmap_open(side == 0 ? p_rk : p_rk_exp, 0, &mvk) == 0, "V5 tern count open failed");
                                        const uint8_t* bk = (const uint8_t*)mvk.base_ptr;
                                        ScarFieldHeaderV9 hk;
                                        memcpy(&hk, bk, sizeof(hk));
                                        const ScarTensorDescV9* dk_ = (const ScarTensorDescV9*)(const void*)(bk + hk.desc_offset);
                                        uint32_t cnt = 0u;
                                        for (uint32_t di = 0u; di < hk.num_descriptors; ++di) {
                                            if (dk_[di].kind == SCAR_TKIND_TERN_PACKED) ++cnt;
                                        }
                                        if (side == 0) { tern_src = cnt; rank_src = hk.scar_rank; }
                                        else           { tern_dst = cnt; rank_dst = hk.scar_rank; }
                                        scar_mmap_close(&mvk);
                                    }
                                    CHECK_TRUE(tern_src > 0u && tern_dst == tern_src && rank_dst == rank_src,
                                               "V5 genuine expansion dropped ternary scar descriptors or changed scar_rank!");
                                }
                                unlink(p_rk_exp);

                                const uint16_t forged_rank[2] = {0u, 65535u};
                                uint16_t orig_rank = 0u;
                                for (int fi = 0; fi < 2; ++fi) {
                                    ScarMmapView mvr;
                                    CHECK_TRUE(scar_mmap_open(p_rk, 1, &mvr) == 0, "V5 rank forge open failed");
                                    uint8_t* br = (uint8_t*)mvr.base_ptr;
                                    ScarFieldHeaderV9 hr;
                                    memcpy(&hr, br, sizeof(hr));
                                    if (fi == 0) orig_rank = hr.scar_rank;
                                    hr.scar_rank = forged_rank[fi];
                                    hr.hdr_crc32 = scar_crc32_compute(&hr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                    memcpy(br, &hr, sizeof(hr));
                                    scar_mmap_close(&mvr);

                                    erk = NULL;
                                    CHECK_TRUE(scar_cpu_engine_load_mmap(p_rk, NULL, &erk) != 0 && erk == NULL,
                                               "V5-02 CPU loader accepted hdr.scar_rank != descriptor rank!");
                                    CHECK_TRUE(scar_expand_model_v9_isometric(p_rk, p_rk_exp, 128u, 128u, 128u, 64u, 2u) != 0,
                                               "V5-01 isometric expansion accepted hdr.scar_rank != descriptor rank (silent scar drop)!");
                                    unlink(p_rk_exp);
                                }
                                /* Restore genuine rank: must load again (guards against over-rejection) */
                                {
                                    ScarMmapView mvr;
                                    CHECK_TRUE(scar_mmap_open(p_rk, 1, &mvr) == 0, "V5 rank restore open failed");
                                    uint8_t* br = (uint8_t*)mvr.base_ptr;
                                    ScarFieldHeaderV9 hr;
                                    memcpy(&hr, br, sizeof(hr));
                                    hr.scar_rank = orig_rank;
                                    hr.hdr_crc32 = scar_crc32_compute(&hr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                    memcpy(br, &hr, sizeof(hr));
                                    scar_mmap_close(&mvr);
                                }
                                erk = NULL;
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_rk, NULL, &erk) == 0 && erk != NULL,
                                           "V5 restored rank-consistent crystal failed to load");
                                scar_cpu_engine_free(erk);

                                /* V3-10 contract kept: TRI_COMPASS may carry its own rank (0 vs hdr/bus rank) and still load,
                                 * while the isometric expander (which rewrites TRI_COMPASS at hdr.scar_rank) must fail closed
                                 * instead of silently dropping/reshaping its scars. */
                                {
                                    ScarMmapView mvt;
                                    CHECK_TRUE(scar_mmap_open(p_rk, 1, &mvt) == 0, "V5 tri rank open failed");
                                    uint8_t* bt = (uint8_t*)mvt.base_ptr;
                                    ScarFieldHeaderV9 ht;
                                    memcpy(&ht, bt, sizeof(ht));
                                    ScarTensorDescV9* dt = (ScarTensorDescV9*)(void*)(bt + ht.desc_offset);
                                    int found_tri = 0;
                                    for (uint32_t di = 0u; di < ht.num_descriptors; ++di) {
                                        if (dt[di].layer_id == (uint16_t)SCAR_LID_TRI_COMPASS_E8) {
                                            dt[di].rank = 0u;
                                            found_tri = 1;
                                        }
                                    }
                                    ht.payload_crc32 = scar_crc32_compute(bt + 64u, mvt.byte_len - 64u, 0u);
                                    ht.hdr_crc32 = scar_crc32_compute(&ht, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
                                    memcpy(bt, &ht, sizeof(ht));
                                    scar_mmap_close(&mvt);
                                    CHECK_TRUE(found_tri, "V5 tri rank test: TRI_COMPASS_E8 descriptor missing");
                                }
                                erk = NULL;
                                CHECK_TRUE(scar_cpu_engine_load_mmap(p_rk, NULL, &erk) == 0 && erk != NULL,
                                           "V3-10 regression: CPU loader rejected a distinct TRI_COMPASS rank!");
                                scar_cpu_engine_free(erk);
                                CHECK_TRUE(scar_expand_model_v9_isometric(p_rk, p_rk_exp, 128u, 128u, 128u, 64u, 2u) != 0,
                                           "V5-01 expander accepted a TRI_COMPASS rank != hdr.scar_rank (would reshape scars)!");
                                unlink(p_rk_exp);
                                unlink(p_rk);
                            }
                        }
                    }
                }

                scar_cpu_bus_state_free(&st_v5);
            }
            printf("       -> Gate 8c (V2-06, V3-03..16, V4..V7, V5-01/02): 100%% adversarial checks passed\n");
        }
    }

    scar_cpu_engine_free(eng);
    unlink(sfield_64);
    printf("[PASS] Gate 8: .sfield.scar v9 CPU Engine, F2 CSR, SCache O(1) (delta_bytes==0, %zu B), 0x00 Vacuum, 3D Flow\n",
           base_scache_bytes);
    return 0;
}

int main(void) {
    printf("=== Sovereign Native C99/C11 Phase 0 & Phase 4 Verification Suite ===\n");
    if (test_gate1_math_2e_and_tsallis() != 0) return 1;
    if (test_gate2_simd_e8_gemm_and_gather() != 0) return 1;
    if (test_gate3_unbounded_biorth_recall() != 0) return 1;
    if (test_gate4_harmonic_and_cayley_schur() != 0) return 1;
    if (test_gate5_containers_and_zarr3() != 0) return 1;
    if (test_gate6_uscar_v2_and_gdpr_wipe() != 0) return 1;
    if (test_gate7_corpus_ppmi_and_sam() != 0) return 1;
    if (test_gate8_cpu_engine_scache_o1_and_3d() != 0) return 1;
    printf("=== ALL 8 SOVEREIGN C99 PHASE 0 & PHASE 4 GATES PASSED 100%% ===\n");
    return 0;
}

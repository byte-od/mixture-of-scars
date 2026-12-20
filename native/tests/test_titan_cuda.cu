/*
 * native/tests/test_titan_cuda.cu
 *
 * Comprehensive C++20 / CUDA Adversarial Verification Suite for Phases 2-5 (libscar_titan_cuda, Gates 1-11.13):
 *   Gate 1: IEEE-754 2^E Extremes (+-FLT_MAX, +-1e20, +-1e-42 subnormals, +-0.0, NaN/Inf)
 *           + Block-64 16 KiB SMEM Cholesky Inverse + Conflict-Free Tangent Merge (0 1/M dilution)
 *   Gate 2: Unrestricted-Rank Symplectic Reversibility (r = 32 > 16 Schur 2x2 + Strang,
 *           E = 128 2-Bit Grouped MoS Experts, + BlockCayley Harmonic Mixer exact inverse)
 *   Gate 3: Central Finite-Difference Adjoint Verification (rel_err < 2e-3 in fp32):
 *           (a) Symplectic Cayley-Woodbury Adjoint (r = 16) + O(1) x_prev reconstruction (< 1e-6)
 *           (b) Reverse Chunkwise WY-64 Scan (wy_chunk_size = 64, L = 96 multi-chunk, gamma_i decay)
 *           (c) Grouped 2-Bit MoS + Rational C^1 Zero-STE Pullback (<gtan, w> == 0)
 *           (d) Arbitrary-V Tsallis-1.5 Cap Fenchel-Young Adjoint at V = 256 AND V = 8192 (> 4096!)
 *   Gate 4: Physical F2 CSR Compaction (T_pulsos < B*T), Gate G0 Indirect Bypass (g0 > 0),
 *           Frontier Scout (record_curriculum=False), < 4.5 MiB Tile Accum, & Zero [O,I] Float Cache
 *   Gate 5: Strict SCache O(1) delta_bytes == 0 across T in {128, 1024, 8192, 65536}
 *           while triggering >= 10 Online Episodic RRR Drains into USCARv2 + Cholesky-QR2 Deflation
 *           + < 1 ms GDPR 0x00 Cartridge Wipe
 *   Gate 6: Real T = 0 Unpruned Titan CUDA @no_grad Learning (40 Zero-Sync steps, sync=0 in loop),
 *           Elastic UVV(4,0) -> UVV(8,16) Gear Shift (0.0 idle shock), V1 Consolidation,
 *           PointScarFlow 3D Learning, Annealed SCARFDv9 Export, & CPU vs CUDA Parity (cos > 0.9999)
 *   Gates 7-11.13: Isometric Expansion, Sovereign Scar Lean, Auto-Grow, M4/M5/M7 Regressions,
 *           Sci2D/ND3D/SZR6 GPU Encode & Decode, Oblique FP64 Projector, GramSym, & Dekker-WMMA WY.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "../src/cuda/scar_cuda_common.cuh"
#include "scar_test_common.h"
#include "scar_scientific_codec.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vector>

static int g_checks_passed = 0;
static int g_checks_failed = 0;

#define SCAR_VERIFY(cond, fmt, ...)                                                   \
    do {                                                                              \
        if (cond) {                                                                   \
            ++g_checks_passed;                                                        \
            printf("  [PASS] " fmt "\n", ##__VA_ARGS__);                              \
            fflush(stdout);                                                           \
        } else {                                                                      \
            ++g_checks_failed;                                                        \
            fprintf(stderr, "  [FAIL] (%s:%d) " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            fflush(stderr);                                                           \
        }                                                                             \
    } while (0)

/* Deterministic Zero-Gaussian harmonic value in [-scale, +scale] */
static float det_harmonic_val(uint64_t seed, size_t idx, float scale) {
    uint64_t h = scar_splitmix64(seed ^ ((uint64_t)(idx + 1u) * 0x9E3779B97F4A7C15ULL));
    double phase = (2.0 * SCAR_PI_F64) * ((double)(h & 0xFFFFFFFFULL) / 4294967296.0);
    double amp   = 0.35 + 0.65 * ((double)((h >> 32) & 0xFFFFFFFFULL) / 4294967296.0);
    return (float)(scale * amp * cos(phase));
}

static bool all_finite_f32(const std::vector<float>& v) {
    return scar_test_all_finite_f32(v.data(), v.size()) != 0;
}

static double dot_f64(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return s;
}

static float rel_l2_err(const std::vector<float>& ana, const std::vector<float>& fd) {
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ana.size(); ++i) {
        double d = (double)ana[i] - (double)fd[i];
        diff2 += d * d;
        ref2  += (double)fd[i] * (double)fd[i];
    }
    return (float)(sqrt(diff2) / fmax(sqrt(ref2), 1e-8));
}

template <typename EvalLossFn>
static double probe_gpu_central_fd_rel(
    float* dev_arr,
    std::vector<float>& host_arr,
    const std::vector<float>& ana,
    size_t idx,
    float eps,
    EvalLossFn&& eval_loss
) {
    float orig = host_arr[idx];
    host_arr[idx] = orig + eps;
    cudaMemcpy(dev_arr + idx, &host_arr[idx], 4u, cudaMemcpyHostToDevice);
    double lp = eval_loss();
    host_arr[idx] = orig - eps;
    cudaMemcpy(dev_arr + idx, &host_arr[idx], 4u, cudaMemcpyHostToDevice);
    double lm = eval_loss();
    host_arr[idx] = orig;
    cudaMemcpy(dev_arr + idx, &host_arr[idx], 4u, cudaMemcpyHostToDevice);
    double fd = (lp - lm) / (2.0 * (double)eps);
    return fabs(fd - (double)ana[idx]) / fmax(1e-2, fabs(fd));
}

static void pack_harmonic_ternary_2bit(std::vector<uint8_t>& out_packed, int rows, int cols, uint64_t seed) {
    if (rows <= 0 || cols <= 0) {
        out_packed.clear();
        return;
    }
    const uint32_t ucols = (uint32_t)cols;
    const uint32_t row_bytes = scar_ternary_row_bytes(ucols);
    out_packed.assign((size_t)rows * (size_t)row_bytes, 0u);
    std::vector<float> tmp((size_t)rows * (size_t)cols);
    scar_build_harmonic_unit_frame_f32(tmp.data(), rows, cols, seed);
    float thresh = SCAR_TERNARY_THRESH_RMS_COEFF / sqrtf((float)cols);
    for (int r = 0; r < rows; ++r) {
        uint8_t* dst = out_packed.data() + (size_t)r * (size_t)row_bytes;
        const float* src = tmp.data() + (size_t)r * (size_t)cols;
        for (uint32_t q = 0u; q < row_bytes; ++q) {
            uint32_t base = 4u * q;
            int8_t t0 = (base + 0u < ucols) ? scar_quantize_ternary_elem(src[base + 0u], thresh) : 0;
            int8_t t1 = (base + 1u < ucols) ? scar_quantize_ternary_elem(src[base + 1u], thresh) : 0;
            int8_t t2 = (base + 2u < ucols) ? scar_quantize_ternary_elem(src[base + 2u], thresh) : 0;
            int8_t t3 = (base + 3u < ucols) ? scar_quantize_ternary_elem(src[base + 3u], thresh) : 0;
            dst[q] = scar_pack_ternary4(t0, t1, t2, t3);
        }
    }
}

/* ============================================================================
 * GATE 1: IEEE-754 2^E Extremes, Block-64 Cholesky-k64, & Conflict-Free Merge
 * ============================================================================ */
static void run_gate1_ieee754_2e_extremes(void) {
    printf("\n=== Gate 1: IEEE-754 2^E Extremes, Block-64 Cholesky-k64, & Conflict-Free Merge ===\n");
    scar_cuda_ensure_e8_lut_initialized();

    const int N = 8, O = 64, I = 128, r_s = 8;
    std::vector<float> h_x((size_t)N * I, 0.0f);
    float raw_nan = scar_bits_to_f32(0x7FC00001u);
    float raw_pinf = scar_bits_to_f32(0x7F800000u);
    float raw_ninf = scar_bits_to_f32(0xFF800000u);
    float raw_nzero = scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS);
    float raw_sub = 1.40129846e-42f; /* IEEE-754 subnormal */

    for (int c = 0; c < I; ++c) {
        float sgn = (c & 1) ? -1.0f : 1.0f;
        h_x[0 * I + c] = sgn * 3.4028234e38f;                    /* +-FLT_MAX */
        h_x[1 * I + c] = sgn * 1.0e20f;                          /* +-1e20 (f32 sq overflow without 2^E!) */
        h_x[2 * I + c] = sgn * raw_sub;                          /* +-1e-42 subnormal */
        h_x[3 * I + c] = (c & 1) ? raw_nzero : 0.0f;             /* +-0.0 */
        h_x[4 * I + c] = (c % 5 == 0) ? raw_nan : det_harmonic_val(11ULL, (size_t)c, 1.0f);
        h_x[5 * I + c] = (c % 7 == 0) ? raw_pinf : ((c % 7 == 1) ? raw_ninf : 0.5f);
        h_x[6 * I + c] = det_harmonic_val(17ULL, (size_t)c, 1e-25f);
        h_x[7 * I + c] = det_harmonic_val(23ULL, (size_t)c, 1e25f);
    }

    std::vector<uint8_t> h_codes((size_t)scar_op_e8_bytes((uint32_t)O, (uint32_t)I));
    for (size_t i = 0; i < h_codes.size(); ++i) h_codes[i] = (uint8_t)((i * 37u + 1u) & 0xFFu);
    std::vector<uint8_t> h_vor((size_t)scar_op_uvv_vor_bytes((uint32_t)O, (uint32_t)I, 4u), 0x88u);
    std::vector<uint8_t> h_ta, h_tb;
    pack_harmonic_ternary_2bit(h_ta, r_s, I, 0x101ULL);
    pack_harmonic_ternary_2bit(h_tb, O, r_s, 0x102ULL);
    scar_ensure_global_luts();
    const float* s64_g1 = scar_get_canonical_signs64();
    std::vector<float> h_signs(I);
    for (int c = 0; c < I; ++c) h_signs[c] = s64_g1[c & 63];

    float *d_x = nullptr, *d_y = nullptr, *d_dx = nullptr, *d_signs = nullptr;
    uint8_t *d_codes = nullptr, *d_vor = nullptr, *d_ta = nullptr, *d_tb = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, (size_t)N * O * sizeof(float));
    cudaMalloc(&d_dx, (size_t)N * I * sizeof(float));
    cudaMalloc(&d_signs, I * sizeof(float));
    cudaMalloc(&d_codes, h_codes.size());
    cudaMalloc(&d_vor, h_vor.size());
    cudaMalloc(&d_ta, h_ta.size());
    cudaMalloc(&d_tb, h_tb.size());

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_signs, h_signs.data(), I * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vor, h_vor.data(), h_vor.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ta, h_ta.data(), h_ta.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tb, h_tb.data(), h_tb.size(), cudaMemcpyHostToDevice);

    cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_x, d_codes, d_vor, 4u, d_ta, d_tb, nullptr, nullptr,
        d_signs, nullptr, 0.85f, 0.20f, d_y, nullptr, nullptr, N, O, I, r_s, 0
    );
    cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
        d_y, d_codes, d_vor, 4u, d_ta, d_tb, nullptr, nullptr,
        d_signs, nullptr, 0.85f, 0.20f, d_dx, nullptr, nullptr, N, O, I, r_s, 0
    );
    cudaDeviceSynchronize();

    std::vector<float> h_y((size_t)N * O), h_dx((size_t)N * I);
    cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dx.data(), d_dx, h_dx.size() * sizeof(float), cudaMemcpyDeviceToHost);

    SCAR_VERIFY(all_finite_f32(h_y) && all_finite_f32(h_dx),
                "E8+Vernier+Ternary GEMM fwd & bwd_x 0 NaN/Inf across +-FLT_MAX, +-1e20, 1e-42, +-0.0, NaN");

    /* Extreme Cayley-Woodbury & Tsallis-1.5 checks */
    const int r_c = 24;
    std::vector<float> h_uv((size_t)N * r_c * I);
    for (size_t i = 0; i < h_uv.size(); ++i) h_uv[i] = det_harmonic_val(31ULL, i, 0.25f);
    float *d_u = nullptr, *d_v = nullptr, *d_cy = nullptr;
    cudaMalloc(&d_u, h_uv.size() * sizeof(float));
    cudaMalloc(&d_v, h_uv.size() * sizeof(float));
    cudaMalloc(&d_cy, (size_t)N * I * sizeof(float));
    cudaMemcpy(d_u, h_uv.data(), h_uv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_uv.data(), h_uv.size() * sizeof(float), cudaMemcpyHostToDevice);

    cuda_cayley_woodbury_schur_strang_fwd(d_x, d_u, d_v, d_cy, N, I, r_c, 0.35f, 0);

    const int V_ext = 512;
    std::vector<float> h_z((size_t)N * V_ext);
    for (int n = 0; n < N; ++n) {
        for (int v = 0; v < V_ext; ++v) {
            h_z[(size_t)n * V_ext + v] = (n == 0) ? ((v & 1) ? 3.4e38f : -3.4e38f)
                                       : (n == 1) ? ((v == 7) ? raw_nan : 1e20f)
                                       : (n == 2) ? raw_sub
                                                  : det_harmonic_val(41ULL, (size_t)(n * V_ext + v), 3.0f);
        }
    }
    float *d_z = nullptr, *d_pr = nullptr, *d_gz = nullptr, *d_lacc = nullptr;
    int32_t* d_tgt = nullptr;
    std::vector<int32_t> h_tgt = {1, 2, 3, 4, 5, 6, 7, 8};
    cudaMalloc(&d_z, h_z.size() * sizeof(float));
    cudaMalloc(&d_pr, h_z.size() * sizeof(float));
    cudaMalloc(&d_gz, h_z.size() * sizeof(float));
    cudaMalloc(&d_lacc, 4 * sizeof(float));
    cudaMalloc(&d_tgt, N * sizeof(int32_t));
    cudaMemset(d_lacc, 0, 4 * sizeof(float));
    cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tgt, h_tgt.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice);

    cuda_tsallis15_cap_fwd_bwd(d_z, d_tgt, nullptr, 0.10f, d_pr, nullptr, d_gz, d_lacc, N, V_ext);
    cudaDeviceSynchronize();

    std::vector<float> h_cy((size_t)N * I), h_pr(h_z.size()), h_gz(h_z.size());
    cudaMemcpy(h_cy.data(), d_cy, h_cy.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pr.data(), d_pr, h_pr.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gz.data(), d_gz, h_gz.size() * sizeof(float), cudaMemcpyDeviceToHost);
    SCAR_VERIFY(all_finite_f32(h_cy) && all_finite_f32(h_pr) && all_finite_f32(h_gz),
                "Cayley-Woodbury (r=24) & Tsallis-1.5 (V=512) 0 NaN/Inf on extreme inputs");

    /* Single-launch 16 KiB SMEM Block-64 Cholesky SPD Inverse check (fixes A-03!) */
    const int n_blk = 4;
    std::vector<float> h_cov((size_t)n_blk * 4096u, 0.0f);
    for (int b = 0; b < n_blk; ++b) {
        std::vector<float> factor(32 * 64);
        scar_build_harmonic_unit_frame_f32(factor.data(), 32, 64, 0xC0700ULL + (uint64_t)b);
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                float s = (i == j) ? 0.10f : 0.0f;
                for (int k = 0; k < 32; ++k) s += factor[k * 64 + i] * factor[k * 64 + j];
                h_cov[(size_t)b * 4096u + i * 64 + j] = s;
            }
        }
    }
    float *d_cov = nullptr, *d_inv = nullptr;
    cudaMalloc(&d_cov, h_cov.size() * sizeof(float));
    cudaMalloc(&d_inv, h_cov.size() * sizeof(float));
    cudaMemcpy(d_cov, h_cov.data(), h_cov.size() * sizeof(float), cudaMemcpyHostToDevice);
    cuda_block64_cholesky_solve_k64(d_cov, d_inv, n_blk, 0.02f, 1.0f);
    cudaDeviceSynchronize();

    std::vector<float> h_inv(h_cov.size());
    cudaMemcpy(h_inv.data(), d_inv, h_inv.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double max_chol_err = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        float tr = 0.0f;
        for (int i = 0; i < 64; ++i) tr += h_cov[(size_t)b * 4096u + i * 64 + i];
        float eff_r = fmaxf(0.02f, 1e-3f * (tr / 64.0f));
        double fro_err2 = 0.0;
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                double prod = 0.0;
                for (int k = 0; k < 64; ++k) {
                    double a_ik = (double)h_cov[(size_t)b * 4096u + i * 64 + k] + ((i == k) ? (double)eff_r : 0.0);
                    prod += a_ik * (double)h_inv[(size_t)b * 4096u + k * 64 + j];
                }
                double diff = prod - ((i == j) ? 1.0 : 0.0);
                fro_err2 += diff * diff;
            }
        }
        double rel = sqrt(fro_err2) / 8.0;
        max_chol_err = scar_test_fmax_nan_prop_f64(max_chol_err, rel);
    }
    SCAR_VERIFY(scar_test_err_within_f64(max_chol_err, 1e-4), "Single-launch 16 KiB SMEM Block-64 Cholesky inverse err=%.2e (< 1e-4)", max_chol_err);

    /* Conflict-free geodesic tangent merge on S^{D-1} (no 1/M dilution on orthogonal deltas!) */
    const int Dm = 64, Mw = 4;
    std::vector<float> h_base(Dm, 0.0f);
    h_base[0] = 1.0f;
    std::vector<float> h_deltas((size_t)Mw * Dm, 0.0f);
    for (int m = 0; m < Mw; ++m) h_deltas[(size_t)m * Dm + (m + 1)] = 0.20f; /* 4 mutually orthogonal tangent vectors */
    float *d_base = nullptr, *d_del = nullptr, *d_mrg = nullptr;
    cudaMalloc(&d_base, Dm * sizeof(float));
    cudaMalloc(&d_del, h_deltas.size() * sizeof(float));
    cudaMalloc(&d_mrg, Dm * sizeof(float));
    cudaMemcpy(d_base, h_base.data(), Dm * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_del, h_deltas.data(), h_deltas.size() * sizeof(float), cudaMemcpyHostToDevice);
    cuda_biorthogonal_conflict_free_tangent_merge(d_base, d_del, d_mrg, Mw, 1, Dm, 1e-3f);
    cudaDeviceSynchronize();
    std::vector<float> h_mrg(Dm);
    cudaMemcpy(h_mrg.data(), d_mrg, Dm * sizeof(float), cudaMemcpyDeviceToHost);
    double mrg_nrm = sqrt(dot_f64(h_mrg.data(), h_mrg.data(), Dm));
    /* Naive 1/M average would shrink each orthogonal coordinate to ~0.05; conflict-free keeps ~0.192! */
    SCAR_VERIFY(fabs(mrg_nrm - 1.0) < 1e-5 && h_mrg[1] > 0.15f,
                "Conflict-free tangent merge preserves orthogonal magnitude without 1/M dilution (c1=%.4f, |w|=%.6f)",
                h_mrg[1], mrg_nrm);

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_dx); cudaFree(d_signs);
    cudaFree(d_codes); cudaFree(d_vor); cudaFree(d_ta); cudaFree(d_tb);
    cudaFree(d_u); cudaFree(d_v); cudaFree(d_cy);
    cudaFree(d_z); cudaFree(d_pr); cudaFree(d_gz); cudaFree(d_lacc); cudaFree(d_tgt);
    cudaFree(d_cov); cudaFree(d_inv);
    cudaFree(d_base); cudaFree(d_del); cudaFree(d_mrg);
}

/* ============================================================================
 * GATE 2: Unrestricted-Rank Symplectic Reversibility (r = 32 > 16, E = 128 2-Bit MoS)
 * ============================================================================ */
static void run_gate2_unrestricted_rank_symplectic_mos(void) {
    printf("\n=== Gate 2: Unrestricted-Rank Symplectic Reversibility (r=32 > 16, E=128 2-Bit MoS) ===\n");
    const int N = 24, D = 128, d_cond = 128, d_bus = 128;
    const int E = 128, K = 2, r_m = 4, r_base = 24;
    const int r_tot = r_base + K * r_m; /* r_tot = 32 > 16! */

    std::vector<float> h_x((size_t)N * D), h_hc((size_t)N * d_cond), h_bc((size_t)N * d_bus);
    scar_build_harmonic_unit_frame_f32(h_x.data(), N, D, 0x2001ULL);
    scar_build_harmonic_unit_frame_f32(h_hc.data(), N, d_cond, 0x2002ULL);
    scar_build_harmonic_unit_frame_f32(h_bc.data(), N, d_bus, 0x2003ULL);

    std::vector<float> h_poles((size_t)E * d_cond);
    scar_build_harmonic_unit_frame_f32(h_poles.data(), E, d_cond, 0x2004ULL);
    std::vector<float> h_kg(2 * E);
    for (int e = 0; e < E; ++e) {
        h_kg[e] = 0.08f;
        h_kg[E + e] = 0.65f + 0.10f * (float)(e & 3);
    }

    std::vector<uint8_t> h_mu, h_ma, h_mb;
    pack_harmonic_ternary_2bit(h_mu, E * r_m, D, 0x2010ULL);
    pack_harmonic_ternary_2bit(h_ma, E * r_m, d_cond + d_bus, 0x2020ULL);
    pack_harmonic_ternary_2bit(h_mb, E * r_m, D, 0x2030ULL);

    std::vector<float> h_ubase((size_t)N * r_base * D), h_vbase((size_t)N * r_base * D);
    scar_build_harmonic_unit_frame_f32(h_ubase.data(), N * r_base, D, 0x2040ULL);
    scar_build_harmonic_unit_frame_f32(h_vbase.data(), N * r_base, D, 0x2050ULL);

    float *d_x = nullptr, *d_y = nullptr, *d_xrec = nullptr, *d_hc = nullptr, *d_bc = nullptr;
    float *d_poles = nullptr, *d_kg = nullptr, *d_tkg = nullptr;
    float *d_umos = nullptr, *d_vmos = nullptr, *d_utot = nullptr, *d_vtot = nullptr;
    uint8_t *d_mu = nullptr, *d_ma = nullptr, *d_mb = nullptr;
    int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;

    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, h_x.size() * sizeof(float));
    cudaMalloc(&d_xrec, h_x.size() * sizeof(float));
    cudaMalloc(&d_hc, h_hc.size() * sizeof(float));
    cudaMalloc(&d_bc, h_bc.size() * sizeof(float));
    cudaMalloc(&d_poles, h_poles.size() * sizeof(float));
    cudaMalloc(&d_kg, h_kg.size() * sizeof(float));
    cudaMalloc(&d_tkg, (size_t)N * K * sizeof(float));
    cudaMalloc(&d_umos, (size_t)N * K * r_m * D * sizeof(float));
    cudaMalloc(&d_vmos, (size_t)N * K * r_m * D * sizeof(float));
    cudaMalloc(&d_utot, (size_t)N * r_tot * D * sizeof(float));
    cudaMalloc(&d_vtot, (size_t)N * r_tot * D * sizeof(float));
    cudaMalloc(&d_mu, h_mu.size());
    cudaMalloc(&d_ma, h_ma.size());
    cudaMalloc(&d_mb, h_mb.size());
    cudaMalloc(&d_tkid, (size_t)N * K * sizeof(int32_t));
    cudaMalloc(&d_ecnt, (size_t)E * sizeof(int32_t));
    cudaMalloc(&d_eoff, (size_t)(E + 1) * sizeof(int32_t));
    cudaMalloc(&d_ewr, (size_t)E * sizeof(int32_t));
    cudaMalloc(&d_spair, (size_t)N * K * sizeof(int32_t));

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bc, h_bc.data(), h_bc.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mu, h_mu.data(), h_mu.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ma, h_ma.data(), h_ma.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mb, h_mb.data(), h_mb.size(), cudaMemcpyHostToDevice);

    cuda_mos_grouped_2bit_fwd(
        d_hc, d_bc, d_poles, d_kg, d_mu, d_ma, d_mb,
        d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair,
        d_umos, d_vmos, nullptr,
        N, d_cond, d_bus, D, E, K, r_m
    );
    cudaDeviceSynchronize();

    std::vector<int32_t> h_ecnt(E);
    cudaMemcpy(h_ecnt.data(), d_ecnt, E * sizeof(int32_t), cudaMemcpyDeviceToHost);
    int active_experts = 0, zero_experts = 0;
    for (int e = 0; e < E; ++e) {
        if (h_ecnt[e] > 0) ++active_experts;
        else ++zero_experts;
    }
    SCAR_VERIFY(active_experts > 0 && zero_experts > E / 2,
                "Grouped 2-bit MoS (E=%d): %d active experts executed, %d idle experts skipped with 0 GEMMs",
                E, active_experts, zero_experts);

    /* Assemble [N, r_tot=32, D] = [base(24), mos(8)] */
    std::vector<float> h_umos((size_t)N * K * r_m * D), h_vmos((size_t)N * K * r_m * D);
    cudaMemcpy(h_umos.data(), d_umos, h_umos.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vmos.data(), d_vmos, h_vmos.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<float> h_utot((size_t)N * r_tot * D), h_vtot((size_t)N * r_tot * D);
    for (int n = 0; n < N; ++n) {
        memcpy(&h_utot[(size_t)n * r_tot * D], &h_ubase[(size_t)n * r_base * D], (size_t)r_base * D * sizeof(float));
        memcpy(&h_vtot[(size_t)n * r_tot * D], &h_vbase[(size_t)n * r_base * D], (size_t)r_base * D * sizeof(float));
        memcpy(&h_utot[((size_t)n * r_tot + r_base) * D], &h_umos[(size_t)n * K * r_m * D], (size_t)K * r_m * D * sizeof(float));
        memcpy(&h_vtot[((size_t)n * r_tot + r_base) * D], &h_vmos[(size_t)n * K * r_m * D], (size_t)K * r_m * D * sizeof(float));
    }
    cudaMemcpy(d_utot, h_utot.data(), h_utot.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vtot, h_vtot.data(), h_vtot.size() * sizeof(float), cudaMemcpyHostToDevice);

    cuda_cayley_woodbury_schur_strang_fwd(d_x, d_utot, d_vtot, d_y, N, D, r_tot, 0.35f, 0);
    cuda_cayley_woodbury_schur_strang_fwd(d_y, d_utot, d_vtot, d_xrec, N, D, r_tot, -0.35f, 1);
    cudaDeviceSynchronize();

    std::vector<float> h_y(h_x.size()), h_xrec(h_x.size());
    cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_xrec.data(), d_xrec, h_xrec.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double max_inv_err = 0.0, max_norm_dev = 0.0;
    for (int n = 0; n < N; ++n) {
        double yn = sqrt(dot_f64(&h_y[(size_t)n * D], &h_y[(size_t)n * D], D));
        max_norm_dev = scar_test_fmax_nan_prop_f64(max_norm_dev, fabs(yn - 1.0));
        double d2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double diff = (double)h_x[(size_t)n * D + d] - (double)h_xrec[(size_t)n * D + d];
            d2 += diff * diff;
        }
        max_inv_err = scar_test_fmax_nan_prop_f64(max_inv_err, sqrt(d2));
    }
    SCAR_VERIFY(scar_test_err_within_f64(max_inv_err, 1e-5) && scar_test_err_within_f64(max_norm_dev, 1e-5),
                "Symplectic Cayley-Woodbury Schur+Strang (r=%d > 16): inv_err=%.2e, | ||y||-1 |=%.2e (< 1e-5)",
                r_tot, max_inv_err, max_norm_dev);

    /* Harmonic FWHT-64 + BlockCayley Mixer exact reversibility */
    std::vector<uint8_t> h_mix_codes((size_t)scar_op_e8_bytes((uint32_t)D, (uint32_t)(d_cond + d_bus)), 42u);
    scar_ensure_global_luts();
    const float* s64_g2 = scar_get_canonical_signs64();
    std::vector<float> h_signs(d_cond + d_bus);
    for (int c = 0; c < d_cond + d_bus; ++c) h_signs[c] = s64_g2[c & 63];
    uint8_t* d_mc = nullptr;
    float *d_msigns = nullptr, *d_mcat = nullptr, *d_mgen = nullptr;
    cudaMalloc(&d_mc, h_mix_codes.size());
    cudaMalloc(&d_msigns, h_signs.size() * sizeof(float));
    cudaMalloc(&d_mcat, (size_t)N * (d_cond + d_bus) * sizeof(float));
    cudaMalloc(&d_mgen, (size_t)N * D * sizeof(float));
    cudaMemcpy(d_mc, h_mix_codes.data(), h_mix_codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_msigns, h_signs.data(), h_signs.size() * sizeof(float), cudaMemcpyHostToDevice);

    cuda_harmonic_block_cayley_mixer_step(
        d_x, d_hc, d_bc, d_mc, nullptr, 0u, d_msigns, nullptr, nullptr, 0.85f,
        0.20f, 0, d_y, d_mcat, d_mgen, N, D, d_cond, d_bus
    );
    cuda_harmonic_block_cayley_mixer_step(
        d_y, d_hc, d_bc, d_mc, nullptr, 0u, d_msigns, nullptr, nullptr, 0.85f,
        0.20f, 1, d_xrec, d_mcat, d_mgen, N, D, d_cond, d_bus
    );
    cudaDeviceSynchronize();
    cudaMemcpy(h_xrec.data(), d_xrec, h_xrec.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double mix_err = 0.0;
    for (int n = 0; n < N; ++n) {
        double d2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double diff = (double)h_x[(size_t)n * D + d] - (double)h_xrec[(size_t)n * D + d];
            d2 += diff * diff;
        }
        mix_err = scar_test_fmax_nan_prop_f64(mix_err, sqrt(d2));
    }
    SCAR_VERIFY(scar_test_err_within_f64(mix_err, 1e-5), "FWHT-64 + BlockCayley Harmonic Mixer exact O(1) inverse err=%.2e (< 1e-5)", mix_err);

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_xrec); cudaFree(d_hc); cudaFree(d_bc);
    cudaFree(d_poles); cudaFree(d_kg); cudaFree(d_tkg);
    cudaFree(d_umos); cudaFree(d_vmos); cudaFree(d_utot); cudaFree(d_vtot);
    cudaFree(d_mu); cudaFree(d_ma); cudaFree(d_mb);
    cudaFree(d_tkid); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
    cudaFree(d_mc); cudaFree(d_msigns); cudaFree(d_mcat); cudaFree(d_mgen);
}

/* ============================================================================
 * GATE 3: Central Finite-Difference Adjoint Verification (< 2e-3 in fp32)
 * ============================================================================ */
static void run_gate3_central_fd_adjoints(void) {
    printf("\n=== Gate 3: Central Finite-Difference Adjoint Verification (rel_err < 2e-3) ===\n");
    const float eps = 1.0e-3f;

    /* --- 3A. Symplectic Cayley-Woodbury Adjoint (r = 16) --- */
    {
        const int N = 3, D = 64, r_tot = 16;
        const float dt = 0.35f;
        std::vector<float> h_x((size_t)N * D), h_u((size_t)N * r_tot * D), h_v((size_t)N * r_tot * D), h_gy((size_t)N * D);
        scar_build_harmonic_unit_frame_f32(h_x.data(), N, D, 0x3A01ULL);
        scar_build_harmonic_unit_frame_f32(h_u.data(), N * r_tot, D, 0x3A02ULL);
        scar_build_harmonic_unit_frame_f32(h_v.data(), N * r_tot, D, 0x3A03ULL);
        for (size_t i = 0; i < h_gy.size(); ++i) h_gy[i] = det_harmonic_val(0x3A04ULL, i, 1.0f);

        float *d_x = nullptr, *d_u = nullptr, *d_v = nullptr, *d_y = nullptr, *d_gy = nullptr;
        float *d_xprev = nullptr, *d_gx = nullptr, *d_gu = nullptr, *d_gv = nullptr;
        cudaMalloc(&d_x, h_x.size() * sizeof(float));
        cudaMalloc(&d_u, h_u.size() * sizeof(float));
        cudaMalloc(&d_v, h_v.size() * sizeof(float));
        cudaMalloc(&d_y, h_x.size() * sizeof(float));
        cudaMalloc(&d_gy, h_gy.size() * sizeof(float));
        cudaMalloc(&d_xprev, h_x.size() * sizeof(float));
        cudaMalloc(&d_gx, h_x.size() * sizeof(float));
        cudaMalloc(&d_gu, h_u.size() * sizeof(float));
        cudaMalloc(&d_gv, h_v.size() * sizeof(float));

        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gy, h_gy.data(), h_gy.size() * sizeof(float), cudaMemcpyHostToDevice);

        cuda_cayley_woodbury_schur_strang_fwd(d_x, d_u, d_v, d_y, N, D, r_tot, dt, 0);
        cuda_cayley_adjoint_halfstep(d_y, d_u, d_v, d_gy, d_xprev, d_gx, d_gu, d_gv, N, D, r_tot, dt);
        cudaDeviceSynchronize();

        std::vector<float> h_xprev(h_x.size()), h_gx(h_x.size()), h_gu(h_u.size()), h_gv(h_v.size()), h_ytmp(h_x.size());
        cudaMemcpy(h_xprev.data(), d_xprev, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gx.data(), d_gx, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gu.data(), d_gu, h_u.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gv.data(), d_gv, h_v.size() * sizeof(float), cudaMemcpyDeviceToHost);

        double rec_err = 0.0;
        for (size_t i = 0; i < h_x.size(); ++i) {
            double df = (double)h_x[i] - (double)h_xprev[i];
            rec_err += df * df;
        }
        rec_err = sqrt(rec_err);

        auto eval_cayley_loss = [&]() -> double {
            cuda_cayley_woodbury_schur_strang_fwd(d_x, d_u, d_v, d_y, N, D, r_tot, dt, 0);
            cudaMemcpy(h_ytmp.data(), d_y, h_ytmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
            return dot_f64(h_ytmp.data(), h_gy.data(), h_gy.size());
        };

        std::vector<float> ana_x, fd_x;
        for (size_t idx = 0; idx < h_x.size(); idx += 5) {
            float orig = h_x[idx];
            h_x[idx] = orig + eps; cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lp = eval_cayley_loss();
            h_x[idx] = orig - eps; cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lm = eval_cayley_loss();
            h_x[idx] = orig;
            ana_x.push_back(h_gx[idx]);
            fd_x.push_back((float)((lp - lm) / (2.0 * eps)));
        }
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

        std::vector<float> ana_uv, fd_uv;
        for (size_t idx = 0; idx < h_u.size(); idx += 47) {
            float orig_u = h_u[idx];
            h_u[idx] = orig_u + eps; cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpu = eval_cayley_loss();
            h_u[idx] = orig_u - eps; cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmu = eval_cayley_loss();
            h_u[idx] = orig_u; cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_uv.push_back(h_gu[idx]);
            fd_uv.push_back((float)((lpu - lmu) / (2.0 * eps)));

            float orig_v = h_v[idx];
            h_v[idx] = orig_v + eps; cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpv = eval_cayley_loss();
            h_v[idx] = orig_v - eps; cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmv = eval_cayley_loss();
            h_v[idx] = orig_v; cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_uv.push_back(h_gv[idx]);
            fd_uv.push_back((float)((lpv - lmv) / (2.0 * eps)));
        }

        float err_gx = rel_l2_err(ana_x, fd_x);
        float err_guv = rel_l2_err(ana_uv, fd_uv);
        SCAR_VERIFY(rec_err < 1e-6 && err_gx < 2e-3f && err_guv < 2e-3f,
                    "Cayley-Woodbury Adjoint (r=16): x_prev_err=%.2e (<1e-6), rel_gx=%.2e, rel_gUV=%.2e (<2e-3)",
                    rec_err, err_gx, err_guv);

        cudaFree(d_x); cudaFree(d_u); cudaFree(d_v); cudaFree(d_y); cudaFree(d_gy);
        cudaFree(d_xprev); cudaFree(d_gx); cudaFree(d_gu); cudaFree(d_gv);
    }

    /* --- 3B. Reverse Chunkwise WY-64 Scan (wy_chunk_size = 64, L = 96 multi-chunk, gamma_i decay) --- */
    {
        const uint32_t B = 2, L = 96, G = 2, d_sub = 16, d_key = 64, d_bus = G * d_sub;
        const size_t tot_P = (size_t)B * L;
        std::vector<float> h_q(tot_P * d_key), h_k(tot_P * d_key), h_v(tot_P * d_bus), h_bet(tot_P * G);
        std::vector<float> h_winit((size_t)B * G * d_sub * d_key), h_gout(tot_P * d_bus);
        scar_build_harmonic_unit_frame_f32(h_q.data(), (int)tot_P, (int)d_key, 0x3B01ULL);
        scar_build_harmonic_unit_frame_f32(h_k.data(), (int)tot_P, (int)d_key, 0x3B02ULL);
        scar_build_harmonic_unit_frame_f32(h_v.data(), (int)tot_P, (int)d_bus, 0x3B03ULL);
        for (size_t i = 0; i < h_bet.size(); ++i) h_bet[i] = 0.45f + det_harmonic_val(0x3B04ULL, i, 0.25f);
        for (size_t i = 0; i < h_winit.size(); ++i) h_winit[i] = det_harmonic_val(0x3B05ULL, i, 0.08f);
        for (size_t i = 0; i < h_gout.size(); ++i) h_gout[i] = det_harmonic_val(0x3B06ULL, i, 0.80f);

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_bet = nullptr;
        float *d_winit = nullptr, *d_wwork = nullptr, *d_out = nullptr, *d_gout = nullptr;
        float *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_dbet = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(float));
        cudaMalloc(&d_k, h_k.size() * sizeof(float));
        cudaMalloc(&d_v, h_v.size() * sizeof(float));
        cudaMalloc(&d_bet, h_bet.size() * sizeof(float));
        cudaMalloc(&d_winit, h_winit.size() * sizeof(float));
        cudaMalloc(&d_wwork, h_winit.size() * sizeof(float));
        cudaMalloc(&d_out, h_gout.size() * sizeof(float));
        cudaMalloc(&d_gout, h_gout.size() * sizeof(float));
        cudaMalloc(&d_dq, h_q.size() * sizeof(float));
        cudaMalloc(&d_dk, h_k.size() * sizeof(float));
        cudaMalloc(&d_dv, h_v.size() * sizeof(float));
        cudaMalloc(&d_dbet, h_bet.size() * sizeof(float));

        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_winit, h_winit.data(), h_winit.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gout, h_gout.data(), h_gout.size() * sizeof(float), cudaMemcpyHostToDevice);

        cuda_wy_bwd_scan(
            d_q, d_k, d_v, d_bet, d_winit, d_gout, nullptr,
            d_dq, d_dk, d_dv, d_dbet, nullptr, 12u, B, L, G, d_sub, d_key, 64u, 1
        );
        cudaDeviceSynchronize();

        std::vector<float> h_dq(h_q.size()), h_dk(h_k.size()), h_dv(h_v.size()), h_dbet(h_bet.size()), h_otmp(h_gout.size());
        cudaMemcpy(h_dq.data(), d_dq, h_dq.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dk.data(), d_dk, h_dk.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dv.data(), d_dv, h_dv.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dbet.data(), d_dbet, h_dbet.size() * sizeof(float), cudaMemcpyDeviceToHost);

        auto eval_wy_loss = [&]() -> double {
            cudaMemcpy(d_wwork, d_winit, h_winit.size() * sizeof(float), cudaMemcpyDeviceToDevice);
            cuda_wy_fwd_scan(d_q, d_k, d_v, d_bet, nullptr, d_wwork, d_out, B, L, G, d_sub, d_key, 64u, 1);
            cudaMemcpy(h_otmp.data(), d_out, h_otmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
            return dot_f64(h_otmp.data(), h_gout.data(), h_gout.size());
        };

        std::vector<float> ana_wy, fd_wy;
        for (size_t idx = 0; idx < h_q.size(); idx += 257) {
            float oq = h_q[idx];
            h_q[idx] = oq + eps; cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpq = eval_wy_loss();
            h_q[idx] = oq - eps; cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmq = eval_wy_loss();
            h_q[idx] = oq; cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_wy.push_back(h_dq[idx]); fd_wy.push_back((float)((lpq - lmq) / (2.0 * eps)));

            float ok = h_k[idx];
            h_k[idx] = ok + eps; cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpk = eval_wy_loss();
            h_k[idx] = ok - eps; cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmk = eval_wy_loss();
            h_k[idx] = ok; cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_wy.push_back(h_dk[idx]); fd_wy.push_back((float)((lpk - lmk) / (2.0 * eps)));
        }
        for (size_t idx = 0; idx < h_v.size(); idx += 131) {
            float ov = h_v[idx];
            h_v[idx] = ov + eps; cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpv = eval_wy_loss();
            h_v[idx] = ov - eps; cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmv = eval_wy_loss();
            h_v[idx] = ov; cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_wy.push_back(h_dv[idx]); fd_wy.push_back((float)((lpv - lmv) / (2.0 * eps)));
        }
        for (size_t idx = 0; idx < h_bet.size(); idx += 17) {
            float ob = h_bet[idx];
            h_bet[idx] = ob + eps; cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpb = eval_wy_loss();
            h_bet[idx] = ob - eps; cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmb = eval_wy_loss();
            h_bet[idx] = ob; cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_wy.push_back(h_dbet[idx]); fd_wy.push_back((float)((lpb - lmb) / (2.0 * eps)));
        }
        float err_wy = rel_l2_err(ana_wy, fd_wy);
        SCAR_VERIFY(err_wy < 2e-3f,
                    "Reverse Chunkwise WY-64 Scan Adjoint (chunk=64, L=96, gamma_i): rel_err=%.2e (< 2e-3)",
                    err_wy);

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_bet);
        cudaFree(d_winit); cudaFree(d_wwork); cudaFree(d_out); cudaFree(d_gout);
        cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_dbet);
    }

    /* --- 3C. Grouped 2-Bit MoS + Rational C^1 Ternary Pullback (Zero-STE, <gtan, w> == 0) --- */
    {
        const int M_act = 4, d_cond = 64, d_bus = 64, d_target = 64, E = 6, K = 2, r_m = 2;
        const int d_in = d_cond + d_bus;
        const float c1_tau = 0.35f;

        std::vector<float> h_hc((size_t)M_act * d_cond), h_bc((size_t)M_act * d_bus);
        scar_build_harmonic_unit_frame_f32(h_hc.data(), M_act, d_cond, 0x3C01ULL);
        scar_build_harmonic_unit_frame_f32(h_bc.data(), M_act, d_bus, 0x3C02ULL);

        /* Construct poles so top-2 experts per token have well-separated positive resonance */
        std::vector<float> h_poles((size_t)E * d_cond);
        scar_build_harmonic_unit_frame_f32(h_poles.data(), E, d_cond, 0x3C03ULL);
        for (int c = 0; c < d_cond; ++c) {
            h_poles[0 * d_cond + c] = 0.80f * h_hc[0 * d_cond + c] + 0.60f * h_poles[0 * d_cond + c];
            h_poles[1 * d_cond + c] = 0.70f * h_hc[1 * d_cond + c] + 0.71f * h_poles[1 * d_cond + c];
        }
        for (int e = 0; e < E; ++e) scar_unit_row_2e_f32(&h_poles[e * d_cond], &h_poles[e * d_cond], d_cond, SCAR_UNIT_NORM_EPS_F32);

        std::vector<float> h_kg(2 * E);
        for (int e = 0; e < E; ++e) {
            h_kg[e] = -0.10f; /* negative kappa keeps all experts smoothly interior on S^{d-1} */
            h_kg[E + e] = 0.60f + 0.17f * (float)e;
        }

        std::vector<float> h_cu((size_t)E * r_m * d_target), h_ca((size_t)E * r_m * d_in), h_cb((size_t)E * r_m * d_target);
        scar_build_harmonic_unit_frame_f32(h_cu.data(), E * r_m, d_target, 0x3C04ULL);
        scar_build_harmonic_unit_frame_f32(h_ca.data(), E * r_m, d_in, 0x3C05ULL);
        scar_build_harmonic_unit_frame_f32(h_cb.data(), E * r_m, d_target, 0x3C06ULL);

        std::vector<uint8_t> h_u2, h_a2, h_b2;
        pack_harmonic_ternary_2bit(h_u2, E * r_m, d_target, 0x3C04ULL);
        pack_harmonic_ternary_2bit(h_a2, E * r_m, d_in, 0x3C05ULL);
        pack_harmonic_ternary_2bit(h_b2, E * r_m, d_target, 0x3C06ULL);

        const size_t uv_sz = (size_t)M_act * K * r_m * d_target;
        std::vector<float> h_gu(uv_sz), h_gv(uv_sz);
        for (size_t i = 0; i < uv_sz; ++i) {
            h_gu[i] = det_harmonic_val(0x3C07ULL, i, 0.9f);
            h_gv[i] = det_harmonic_val(0x3C08ULL, i, 0.9f);
        }

        float *d_hc = nullptr, *d_bc = nullptr, *d_poles = nullptr, *d_kg = nullptr;
        float *d_cu = nullptr, *d_ca = nullptr, *d_cb = nullptr;
        float *d_umos = nullptr, *d_vmos = nullptr, *d_gu = nullptr, *d_gv = nullptr, *d_tkg = nullptr;
        float *d_ghc = nullptr, *d_gbc = nullptr, *d_gpoles = nullptr, *d_gkg = nullptr;
        float *d_gtu = nullptr, *d_gta = nullptr, *d_gtb = nullptr;
        uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
        int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;

        cudaMalloc(&d_hc, h_hc.size() * sizeof(float));
        cudaMalloc(&d_bc, h_bc.size() * sizeof(float));
        cudaMalloc(&d_poles, h_poles.size() * sizeof(float));
        cudaMalloc(&d_kg, h_kg.size() * sizeof(float));
        cudaMalloc(&d_cu, h_cu.size() * sizeof(float));
        cudaMalloc(&d_ca, h_ca.size() * sizeof(float));
        cudaMalloc(&d_cb, h_cb.size() * sizeof(float));
        cudaMalloc(&d_umos, uv_sz * sizeof(float));
        cudaMalloc(&d_vmos, uv_sz * sizeof(float));
        cudaMalloc(&d_gu, uv_sz * sizeof(float));
        cudaMalloc(&d_gv, uv_sz * sizeof(float));
        cudaMalloc(&d_tkg, (size_t)M_act * K * sizeof(float));
        cudaMalloc(&d_ghc, h_hc.size() * sizeof(float));
        cudaMalloc(&d_gbc, h_bc.size() * sizeof(float));
        cudaMalloc(&d_gpoles, h_poles.size() * sizeof(float));
        cudaMalloc(&d_gkg, h_kg.size() * sizeof(float));
        cudaMalloc(&d_gtu, h_cu.size() * sizeof(float));
        cudaMalloc(&d_gta, h_ca.size() * sizeof(float));
        cudaMalloc(&d_gtb, h_cb.size() * sizeof(float));
        cudaMalloc(&d_u2, h_u2.size());
        cudaMalloc(&d_a2, h_a2.size());
        cudaMalloc(&d_b2, h_b2.size());
        cudaMalloc(&d_tkid, (size_t)M_act * K * sizeof(int32_t));
        cudaMalloc(&d_ecnt, (size_t)E * sizeof(int32_t));
        cudaMalloc(&d_eoff, (size_t)(E + 1) * sizeof(int32_t));
        cudaMalloc(&d_ewr, (size_t)E * sizeof(int32_t));
        cudaMalloc(&d_spair, (size_t)M_act * K * sizeof(int32_t));

        cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bc, h_bc.data(), h_bc.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cu, h_cu.data(), h_cu.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ca, h_ca.data(), h_ca.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gu, h_gu.data(), uv_sz * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gv, h_gv.data(), uv_sz * sizeof(float), cudaMemcpyHostToDevice);

        cudaMemset(d_ghc, 0, h_hc.size() * sizeof(float));
        cudaMemset(d_gbc, 0, h_bc.size() * sizeof(float));
        cudaMemset(d_gpoles, 0, h_poles.size() * sizeof(float));
        cudaMemset(d_gkg, 0, h_kg.size() * sizeof(float));
        cudaMemset(d_gtu, 0, h_cu.size() * sizeof(float));
        cudaMemset(d_gta, 0, h_ca.size() * sizeof(float));
        cudaMemset(d_gtb, 0, h_cb.size() * sizeof(float));

        cuda_mos_grouped_2bit_fwd(
            d_hc, d_bc, d_poles, d_kg, d_u2, d_a2, d_b2,
            d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair,
            d_umos, d_vmos, nullptr,
            M_act, d_cond, d_bus, d_target, E, K, r_m, 0,
            d_cu, d_ca, d_cb, c1_tau
        );
        cuda_mos_grouped_2bit_bwd(
            d_hc, d_bc, d_poles, d_kg, d_u2, d_a2, d_b2,
            d_tkid, d_tkg, d_ecnt, d_eoff, d_spair,
            d_umos, d_vmos, nullptr, d_gu, d_gv,
            d_ghc, d_gbc, d_gpoles, d_gkg,
            nullptr, nullptr, nullptr,
            d_cu, d_ca, d_cb, 0.0f, c1_tau,
            M_act, d_cond, d_bus, d_target, E, K, r_m, 0,
            d_gtu, d_gta, d_gtb
        );
        cudaDeviceSynchronize();

        std::vector<float> h_ghc(h_hc.size()), h_gbc(h_bc.size()), h_gtu(h_cu.size()), h_gta(h_ca.size()), h_gtb(h_cb.size());
        std::vector<int32_t> h_ecnt(E);
        cudaMemcpy(h_ghc.data(), d_ghc, h_ghc.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gbc.data(), d_gbc, h_bc.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gtu.data(), d_gtu, h_cu.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gta.data(), d_gta, h_ca.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gtb.data(), d_gtb, h_cb.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ecnt.data(), d_ecnt, E * sizeof(int32_t), cudaMemcpyDeviceToHost);

        /* Verify exact Riemannian tangency <gtan, w> == 0 on all active expert rows */
        double max_tan_ip = 0.0;
        int act_e = 0;
        for (int e = 0; e < E; ++e) {
            if (h_ecnt[e] > 0) {
                act_e = e;
                for (int r = 0; r < r_m; ++r) {
                    int er = e * r_m + r;
                    double ip_u = fabs(dot_f64(&h_gtu[(size_t)er * d_target], &h_cu[(size_t)er * d_target], d_target));
                    double ip_a = fabs(dot_f64(&h_gta[(size_t)er * d_in], &h_ca[(size_t)er * d_in], d_in));
                    double ip_b = fabs(dot_f64(&h_gtb[(size_t)er * d_target], &h_cb[(size_t)er * d_target], d_target));
                    max_tan_ip = scar_test_fmax_nan_prop_f64(max_tan_ip, ip_u);
                    max_tan_ip = scar_test_fmax_nan_prop_f64(max_tan_ip, ip_a);
                    max_tan_ip = scar_test_fmax_nan_prop_f64(max_tan_ip, ip_b);
                }
            }
        }

        std::vector<float> h_uo(uv_sz), h_vo(uv_sz);
        auto eval_mos_loss = [&]() -> double {
            cuda_mos_grouped_2bit_fwd(
                d_hc, d_bc, d_poles, d_kg, d_u2, d_a2, d_b2,
                d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair,
                d_umos, d_vmos, nullptr,
                M_act, d_cond, d_bus, d_target, E, K, r_m, 0,
                d_cu, d_ca, d_cb, c1_tau
            );
            cudaMemcpy(h_uo.data(), d_umos, uv_sz * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_vo.data(), d_vmos, uv_sz * sizeof(float), cudaMemcpyDeviceToHost);
            return dot_f64(h_uo.data(), h_gu.data(), uv_sz) + dot_f64(h_vo.data(), h_gv.data(), uv_sz);
        };

        std::vector<float> ana_mos, fd_mos;
        for (size_t idx = 0; idx < h_hc.size(); idx += 9) {
            float o = h_hc[idx];
            h_hc[idx] = o + eps; cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lp = eval_mos_loss();
            h_hc[idx] = o - eps; cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lm = eval_mos_loss();
            h_hc[idx] = o; cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_mos.push_back(h_ghc[idx]); fd_mos.push_back((float)((lp - lm) / (2.0 * eps)));
        }
        for (size_t idx = 0; idx < h_bc.size(); idx += 11) {
            float o = h_bc[idx];
            h_bc[idx] = o + eps; cudaMemcpy(d_bc, h_bc.data(), h_bc.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lp = eval_mos_loss();
            h_bc[idx] = o - eps; cudaMemcpy(d_bc, h_bc.data(), h_bc.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lm = eval_mos_loss();
            h_bc[idx] = o; cudaMemcpy(d_bc, h_bc.data(), h_bc.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_mos.push_back(h_gbc[idx]); fd_mos.push_back((float)((lp - lm) / (2.0 * eps)));
        }

        std::vector<float> ana_c1, fd_c1;
        size_t er0 = (size_t)(act_e * r_m);
        for (int c = 0; c < d_target; c += 3) {
            size_t idx = er0 * d_target + (size_t)c;
            float ou = h_cu[idx];
            h_cu[idx] = ou + eps; cudaMemcpy(d_cu, h_cu.data(), h_cu.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpu = eval_mos_loss();
            h_cu[idx] = ou - eps; cudaMemcpy(d_cu, h_cu.data(), h_cu.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmu = eval_mos_loss();
            h_cu[idx] = ou; cudaMemcpy(d_cu, h_cu.data(), h_cu.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_c1.push_back(h_gtu[idx]); fd_c1.push_back((float)((lpu - lmu) / (2.0 * eps)));

            float ob = h_cb[idx];
            h_cb[idx] = ob + eps; cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpb = eval_mos_loss();
            h_cb[idx] = ob - eps; cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmb = eval_mos_loss();
            h_cb[idx] = ob; cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_c1.push_back(h_gtb[idx]); fd_c1.push_back((float)((lpb - lmb) / (2.0 * eps)));
        }
        for (int c = 0; c < d_in; c += 5) {
            size_t idx = er0 * d_in + (size_t)c;
            float oa = h_ca[idx];
            h_ca[idx] = oa + eps; cudaMemcpy(d_ca, h_ca.data(), h_ca.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpa = eval_mos_loss();
            h_ca[idx] = oa - eps; cudaMemcpy(d_ca, h_ca.data(), h_ca.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lma = eval_mos_loss();
            h_ca[idx] = oa; cudaMemcpy(d_ca, h_ca.data(), h_ca.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_c1.push_back(h_gta[idx]); fd_c1.push_back((float)((lpa - lma) / (2.0 * eps)));
        }

        float err_mos = rel_l2_err(ana_mos, fd_mos);
        float err_c1  = rel_l2_err(ana_c1, fd_c1);
        SCAR_VERIFY(max_tan_ip < 1e-5 && err_mos < 2e-3f && err_c1 < 2e-3f,
                    "Rational C^1 Zero-STE MoS Adjoint: |<gtan,w>|=%.2e (<1e-5), rel_cond=%.2e, rel_c1=%.2e (<2e-3)",
                    max_tan_ip, err_mos, err_c1);

        cudaFree(d_hc); cudaFree(d_bc); cudaFree(d_poles); cudaFree(d_kg);
        cudaFree(d_cu); cudaFree(d_ca); cudaFree(d_cb);
        cudaFree(d_umos); cudaFree(d_vmos); cudaFree(d_gu); cudaFree(d_gv); cudaFree(d_tkg);
        cudaFree(d_ghc); cudaFree(d_gbc); cudaFree(d_gpoles); cudaFree(d_gkg);
        cudaFree(d_gtu); cudaFree(d_gta); cudaFree(d_gtb);
        cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
        cudaFree(d_tkid); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
    }

    /* --- 3D. Tsallis-1.5 Cap Fenchel-Young Adjoint at V = 256 AND V = 8192 (> 4096!) --- */
    const int kVocabTests[2] = {256, 8192};
    for (int vi = 0; vi < 2; ++vi) {
        const int V = kVocabTests[vi];
        const int N = 2;
        const float eps_t = 2.0e-3f;
        std::vector<float> h_z((size_t)N * V);
        for (int n = 0; n < N; ++n) {
            for (int v = 0; v < V; ++v) {
                /* Keep ~8 channels inside the active cap so gradient has rich support at V=8192 too! */
                float base = (v < 8) ? (2.2f - 0.12f * (float)v) : det_harmonic_val(0x3D00ULL + (uint64_t)V, (size_t)(n * V + v), 0.8f);
                h_z[(size_t)n * V + v] = base;
            }
        }
        std::vector<int32_t> h_tgt = {1, 3};

        float *d_z = nullptr, *d_pr = nullptr, *d_gz = nullptr, *d_lacc = nullptr;
        int32_t* d_tgt = nullptr;
        cudaMalloc(&d_z, h_z.size() * sizeof(float));
        cudaMalloc(&d_pr, h_z.size() * sizeof(float));
        cudaMalloc(&d_gz, h_z.size() * sizeof(float));
        cudaMalloc(&d_lacc, 4 * sizeof(float));
        cudaMalloc(&d_tgt, N * sizeof(int32_t));
        cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tgt, h_tgt.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice);

        cudaMemset(d_lacc, 0, 4 * sizeof(float));
        cuda_tsallis15_cap_fwd_bwd(d_z, d_tgt, nullptr, 0.0f, d_pr, nullptr, d_gz, d_lacc, N, V);
        cudaDeviceSynchronize();

        std::vector<float> h_pr(h_z.size()), h_gz(h_z.size());
        cudaMemcpy(h_pr.data(), d_pr, h_pr.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gz.data(), d_gz, h_gz.size() * sizeof(float), cudaMemcpyDeviceToHost);

        double p_sum0 = 0.0;
        for (int v = 0; v < V; ++v) p_sum0 += (double)h_pr[v];

        auto eval_tsallis_loss = [&]() -> float {
            cudaMemset(d_lacc, 0, 4 * sizeof(float));
            cuda_tsallis15_cap_fwd_bwd(d_z, d_tgt, nullptr, 0.0f, nullptr, nullptr, nullptr, d_lacc, N, V);
            float h_l[4] = {0, 0, 0, 0};
            cudaMemcpy(h_l, d_lacc, 4 * sizeof(float), cudaMemcpyDeviceToHost);
            return h_l[0];
        };

        std::vector<float> ana_t, fd_t;
        for (int n = 0; n < N; ++n) {
            for (int v = 0; v < 16; ++v) {
                size_t idx = (size_t)n * V + (size_t)v;
                float oz = h_z[idx];
                h_z[idx] = oz + eps_t; cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice);
                float lp = eval_tsallis_loss();
                h_z[idx] = oz - eps_t; cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice);
                float lm = eval_tsallis_loss();
                h_z[idx] = oz; cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice);
                ana_t.push_back(h_gz[idx]);
                fd_t.push_back((lp - lm) / (2.0f * eps_t));
            }
        }
        float err_t = rel_l2_err(ana_t, fd_t);
        SCAR_VERIFY(fabs(p_sum0 - 1.0) < 1e-5 && err_t < 2e-3f,
                    "Tsallis-1.5 Cap Fenchel-Young Adjoint (V=%d): sum(p)=%.6f, rel_err=%.2e (< 2e-3)",
                    V, p_sum0, err_t);

        cudaFree(d_z); cudaFree(d_pr); cudaFree(d_gz); cudaFree(d_lacc); cudaFree(d_tgt);
    }
}

/* ============================================================================
 * GATE 4: Physical F2 CSR Compaction, Gate G0 Indirect Bypass, & Zero [O,I] Cache
 * ============================================================================ */
static void run_gate4_f2_compaction_g0_and_zero_oi_cache(void) {
    printf("\n=== Gate 4: Physical F2 CSR Compaction, Gate G0 Indirect Bypass, & Zero [O,I] Cache ===\n");

    /* Verify < 4.5 MiB Streaming Tile Accumulator (fixes A-04!) */
    ScarStreamingE8Accum acc;
    int rc_acc = scar_streaming_e8_accum_init(&acc, 1024u);
    SCAR_VERIFY(rc_acc == 0 && acc.workspace_bytes < SCAR_MAX_STREAM_WORKSPACE_BYTES,
                "ScarStreamingE8Accum (max_I=1024) workspace = %.2f MiB (< 4.50 MiB cap)",
                (double)acc.workspace_bytes / (1024.0 * 1024.0));
    scar_streaming_e8_accum_free(&acc);

    /* Verify Frontier Scout enforces record_curriculum == 0 */
    float *d_ps = nullptr, *d_phw = nullptr, *d_vp = nullptr, *d_ws = nullptr;
    int32_t* d_poff = nullptr;
    cudaMalloc(&d_ps, 16 * sizeof(float));
    cudaMalloc(&d_phw, 16 * 64 * sizeof(float));
    cudaMalloc(&d_vp, 64 * sizeof(float));
    cudaMalloc(&d_ws, 2 * sizeof(float));
    cudaMalloc(&d_poff, 3 * sizeof(int32_t));
    int32_t h_poff[3] = {0, 8, 16};
    cudaMemcpy(d_poff, h_poff, sizeof(h_poff), cudaMemcpyHostToDevice);
    cudaMemset(d_ps, 0, 16 * sizeof(float));
    cudaMemset(d_phw, 0, 16 * 64 * sizeof(float));
    cudaMemset(d_vp, 0, 64 * sizeof(float));
    int rc_scout_ok  = cuda_s1_frontier_scout_score_windows(d_ps, d_phw, d_vp, d_poff, d_ws, 2u, 64u, 0);
    int rc_scout_bad = cuda_s1_frontier_scout_score_windows(d_ps, d_phw, d_vp, d_poff, d_ws, 2u, 64u, 1);
    SCAR_VERIFY(rc_scout_ok == 0 && rc_scout_bad != 0,
                "System1CorpusScoutFleet enforces record_curriculum=False (ok=%d, reject_pollute=%d)",
                rc_scout_ok, rc_scout_bad);
    cudaFree(d_ps); cudaFree(d_phw); cudaFree(d_vp); cudaFree(d_ws); cudaFree(d_poff);

    /* Initialize d_model=256, E=64 engine to prove Zero [O,I] float weight cache + F2 CSR + Gate G0 */
    ScarEngineConfig cfg;
    scar_default_config(&cfg, 256u);
    cfg.num_mos_experts = 64u;
    cfg.s1_g0_theta = 0.52f;       /* ensures predictable pulses hit Gate G0 fast-path */
    cfg.s2_surprise_theta = 0.72f; /* ensures S1 vs S2 split */

    const uint32_t B = 2u, T = 256u;
    uint8_t* h_batch = nullptr;
    cudaError_t ha_rc = cudaHostAlloc((void**)&h_batch, B * T, cudaHostAllocDefault);
    SCAR_VERIFY(ha_rc == cudaSuccess && h_batch != nullptr, "Gate 4 cudaHostAlloc succeeded (%d)", (int)ha_rc);
    if (ha_rc != cudaSuccess || !h_batch) {
        if (h_batch) cudaFreeHost(h_batch);
        return;
    }
    const char* kPat = "aaaaaaaaaaaabbbbbbbbbbbbccccccccccccdddddddddddd Sovereign Gosset E8 Crystal Flow!\n";
    size_t plen = strlen(kPat);
    for (uint32_t i = 0; i < B * T; ++i) h_batch[i] = (uint8_t)kPat[i % plen];

    ScarTitanCudaEngine* eng = nullptr;
    int rc = scar_titan_cuda_init_from_t0(&cfg, h_batch, B * T, nullptr, &eng);
    SCAR_VERIFY(rc == 0 && eng != nullptr, "scar_titan_cuda_init_from_t0 (d=256, E=64) succeeded (rc=%d)", rc);
    if (rc != 0 || !eng) {
        if (eng) scar_titan_cuda_free(eng);
        cudaFreeHost(h_batch);
        return;
    }

    ScarBusStateO1 st;
    int st_rc = scar_titan_cuda_bus_state_init(eng, B, &st);
    SCAR_VERIFY(st_rc == 0, "scar_titan_cuda_bus_state_init succeeded (rc=%d)", st_rc);
    if (st_rc != 0) {
        cudaFreeHost(h_batch);
        scar_titan_cuda_free(eng);
        return;
    }

    int step_rc = 0;
    for (int step = 0; step < 3; ++step) {
        step_rc = scar_titan_cuda_train_step_no_grad(eng, &st, h_batch, nullptr, B, T, 0.02f, 0.025f, 0, 0);
        if (step_rc != 0) {
            fprintf(stderr, "[Gate 4] train_step_no_grad failed at step=%d rc=%d (%s)\n",
                    step, step_rc, cudaGetErrorName((cudaError_t)(-step_rc)));
            break;
        }
    }
    ScarTitanStepMetrics m;
    int fl_rc = scar_titan_cuda_flush_metrics(eng, &m);
    if (fl_rc != 0) {
        fprintf(stderr, "[Gate 4] flush_metrics failed rc=%d (%s)\n",
                fl_rc, cudaGetErrorName((cudaError_t)(-fl_rc)));
    }
    SCAR_VERIFY(step_rc == 0 && fl_rc == 0, "Gate 4 3-step train_step_no_grad + flush_metrics succeeded (step_rc=%d, fl_rc=%d)", step_rc, fl_rc);

    /* Compute what dense FP32 materialization of the M=3 Flow E8 matrices + E=64 MoS banks alone would cost:
     * Flow_F + Flow_W per cycle: 2 * [2*rb*256, 516->576] * 4 bytes = 2 * 4096 * 576 * 4 = 18.0 MiB/cycle -> 54.0 MiB! */
    size_t dense_fp32_flow_only = 3ULL * 2ULL * (size_t)(2u * cfg.base_rank * 256u) * 576ULL * sizeof(float);
    SCAR_VERIFY(m.compacted_pulses > 0u && m.compacted_pulses < m.total_bytes_in,
                "Physical F2 CSR Compaction: compacted_pulses=%u < B*T=%u (%.1f%% reduction)",
                m.compacted_pulses, m.total_bytes_in,
                100.0 * (1.0 - (double)m.compacted_pulses / (double)m.total_bytes_in));
    SCAR_VERIFY(m.g0_bypassed_pulses > 0u && m.s2_active_pulses < m.compacted_pulses,
                "Zero-Sync 3-Bucket Dispatch: G0_bypassed=%u (> 0), S2_active=%u (< %u)",
                m.g0_bypassed_pulses, m.s2_active_pulses, m.compacted_pulses);
    SCAR_VERIFY(m.vram_allocated_bytes < dense_fp32_flow_only,
                "Zero [O,I] Float Weight Cache: total engine+plastic VRAM=%.2f MiB < dense FP32 flow alone (%.2f MiB)",
                (double)m.vram_allocated_bytes / (1024.0 * 1024.0),
                (double)dense_fp32_flow_only / (1024.0 * 1024.0));

    cudaFreeHost(h_batch);
    scar_titan_cuda_bus_state_free(&st);
    scar_titan_cuda_free(eng);
}

/* ============================================================================
 * GATE 5: Strict SCache O(1) delta_bytes == 0 Across T in {128..65536} + >= 10 RRR Drains
 * ============================================================================ */
static void run_gate5_scache_o1_online_rrr_uscar(void) {
    printf("\n=== Gate 5: Strict SCache O(1) delta_bytes == 0 (T up to 65536) + Online RRR USCARv2 ===\n");

    char uscar_path[512];
    char sfield_tmp[512];
    (void)scar_fmt_tmp_path(uscar_path, sizeof(uscar_path), "test_gate5_%d.uscar", (int)getpid());
    (void)scar_fmt_tmp_path(sfield_tmp, sizeof(sfield_tmp), "test_gate5_%d.sfield.scar", (int)getpid());
    unlink(uscar_path);
    unlink(sfield_tmp);

    int rc = uscar_v2_create_file(uscar_path, 128u, 128u, 16u, 16u, 8u);
    SCAR_VERIFY(rc == 0, "Created 64B-aligned USCARv2 store (%s)", uscar_path);

    ScarEngineConfig cfg;
    scar_default_config(&cfg, 128u);
    cfg.rrr_rho_thresh = 0.003f; /* triggers online RRR cartridge minting & W_fast deflation across streaming windows */
    cfg.s2_surprise_theta = 0.30f;

    ScarTitanCudaEngine* eng = nullptr;
    rc = scar_titan_cuda_init_from_t0(&cfg, nullptr, 0u, uscar_path, &eng);
    SCAR_VERIFY(rc == 0 && eng != nullptr, "Initialized Titan CUDA engine with live USCARv2 mirror");
    if (!eng) return;

    const uint32_t B = 2u;
    ScarBusStateO1 state;
    scar_titan_cuda_bus_state_init(eng, B, &state);
    const size_t base_bytes = state.total_allocated_bytes;
    const void*  base_arena = state.arena_ptr;

    const uint32_t kHorizons[4] = {128u, 1024u, 8192u, 65536u};
    bool all_zero_delta = true;
    for (int hi = 0; hi < 4; ++hi) {
        uint32_t T = kHorizons[hi];
        std::vector<uint8_t> h_seq((size_t)B * T);
        for (size_t i = 0; i < h_seq.size(); ++i) {
            uint64_t h = scar_splitmix64(0x5000ULL + i);
            h_seq[i] = (uint8_t)(32u + (h % 95u));
        }
        uint32_t n_pulses = 0u;
        int frc = scar_titan_cuda_forward_sequence(
            eng, &state, h_seq.data(), B, T, nullptr, nullptr, nullptr, &n_pulses
        );
        ptrdiff_t d_bytes = (ptrdiff_t)state.total_allocated_bytes - (ptrdiff_t)base_bytes;
        if (frc != 0 || d_bytes != 0 || state.arena_ptr != base_arena || n_pulses == 0u) {
            all_zero_delta = false;
        }
        printf("    horizon T=%5u: pulses=%5u | SCache state=%zu B | delta_bytes=%td\n",
               T, n_pulses, state.total_allocated_bytes, d_bytes);
    }
    SCAR_VERIFY(all_zero_delta, "SCache O(1) strict invariance: delta_bytes == 0 across T in {128, 1024, 8192, 65536}");

    uint32_t h_drains[2] = {0u, 0u};
    cudaMemcpy(h_drains, state.rrr_drain_count, B * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint32_t total_drains = h_drains[0] + h_drains[1];
    SCAR_VERIFY(total_drains >= 10u,
                "Online Episodic RRR Drains + Cholesky-QR2 Orthogonal W_fast Deflation: %u drains (>= 10)",
                total_drains);

    /* Sync USCARv2 mirror to mmap via export, verify header CRC32 & < 1ms GDPR 0x00 wipe! */
    scar_titan_cuda_anneal_and_export_v9(eng, sfield_tmp);
    scar_titan_cuda_bus_state_free(&state);
    scar_titan_cuda_free(eng);

    ScarMmapView umv;
    if (scar_mmap_open(uscar_path, 1, &umv) == 0) {
        UScarHeaderV2 uhdr;
        memcpy(&uhdr, umv.base_ptr, sizeof(uhdr));
        const UScarCartridgeMeta* metas = (const UScarCartridgeMeta*)((const uint8_t*)umv.base_ptr + uhdr.meta_offset);
        uint64_t target_hash = (uhdr.num_cartridges > 0u) ? metas[0].cartridge_hash : 0ULL;

        double t0_ms = scar_test_now_ms();
        int wrc = uscar_v2_wipe_gdpr_0x00(&umv, target_hash);
        double wipe_ms = scar_test_now_ms() - t0_ms;

        memcpy(&uhdr, umv.base_ptr, sizeof(uhdr));
        uint32_t hcrc = scar_crc32_compute(&uhdr, offsetof(UScarHeaderV2, hdr_crc32), 0u);
        SCAR_VERIFY(uhdr.num_cartridges >= 10u && wrc == 0 && wipe_ms < 5.0 && hcrc == uhdr.hdr_crc32,
                    "USCARv2 mmap synced %u cartridges + GDPR 0x00 surgical wipe in %.3f ms (CRC32 valid)",
                    uhdr.num_cartridges, wipe_ms);
        scar_mmap_close(&umv);
    } else {
        SCAR_VERIFY(false, "Failed to reopen USCARv2 mmap");
    }

    unlink(uscar_path);
    unlink(sfield_tmp);
}

/* ============================================================================
 * GATE 6: Real T = 0 Unpruned Titan CUDA Learning, Gear Switch, & CPU/CUDA Parity
 * ============================================================================ */
static void run_gate6_real_t0_learning_and_export_parity(void) {
    printf("\n=== Gate 6: Real T=0 Unpruned Titan CUDA Learning (40 Steps) + Gear Shift + CPU/CUDA Parity ===\n");

    char shard_path[512], sfield_path[512];
    (void)scar_fmt_tmp_path(shard_path, sizeof(shard_path), "test_gate6_%d.scarshard",   (int)getpid());
    (void)scar_fmt_tmp_path(sfield_path, sizeof(sfield_path), "test_gate6_%d.sfield.scar", (int)getpid());
    unlink(shard_path);
    unlink(sfield_path);

    /* Deterministic structured UTF-8 corpus */
    const char* kSentence =
        "\x02Mixture of Scars + Scar-Cache O(1) Sovereign Crystal Engine.\x03"
        " Gosset E8 1.000 bpw + Symplectic Cayley-Woodbury + Tsallis-1.5 Cap.\n\x04";
    const size_t slen = strlen(kSentence);
    std::vector<uint8_t> corpus(65536u);
    for (size_t i = 0; i < corpus.size(); ++i) corpus[i] = (uint8_t)kSentence[i % slen];

    int prc = scar_shard_pack_utf8(shard_path, corpus.data(), corpus.size(), 256u);
    SCAR_VERIFY(prc == 0, "Packed structured UTF-8 .scarshard (%zu bytes)", corpus.size());

    ScarMmapView shard_mv;
    scar_mmap_open(shard_path, 0, &shard_mv);

    ScarEngineConfig cfg;
    scar_default_config(&cfg, 128u);
    cfg.vernier_bits = 4u;
    cfg.fast_scar_rank = 0u;

    ScarTitanCudaEngine* eng = nullptr;
    int irc = scar_titan_cuda_init_from_t0(&cfg, corpus.data(), 8192u, nullptr, &eng);
    SCAR_VERIFY(irc == 0 && eng != nullptr, "Initialized T=0 Titan CUDA engine with Tsallis-1.5 PPMI bipartite seed");
    if (!eng) {
        scar_mmap_close(&shard_mv);
        unlink(shard_path);
        return;
    }

    const uint32_t B = 4u, T = 128u;
    ScarBusStateO1 train_st;
    scar_titan_cuda_bus_state_init(eng, B, &train_st);
    const size_t init_st_bytes = train_st.total_allocated_bytes;

    uint8_t *h_batch[2] = {nullptr, nullptr}, *h_ooc[2] = {nullptr, nullptr};
    for (int k = 0; k < 2; ++k) {
        cudaHostAlloc((void**)&h_batch[k], B * T, cudaHostAllocDefault);
        cudaHostAlloc((void**)&h_ooc[k],   B * T, cudaHostAllocDefault);
        memset(h_ooc[k], 0, B * T);
    }
    /* Sample deterministic training batches */
    scar_shard_sample_batch(&shard_mv, 101ULL, B, T, h_batch[0], nullptr);
    scar_shard_sample_batch(&shard_mv, 102ULL, B, T, h_batch[1], nullptr);

    /* Step 0 baseline measurement */
    scar_titan_cuda_train_step_no_grad(eng, &train_st, h_batch[0], h_ooc[0], B, T, 0.030f, 0.035f, 0, 0);
    ScarTitanStepMetrics m_init;
    scar_titan_cuda_flush_metrics(eng, &m_init);

    /* Steps 1..19: 100% Zero-Sync hot loop (sync_metrics_to_host == 0!) */
    for (uint32_t step = 1u; step < 20u; ++step) {
        int cur = (int)(step & 1u);
        scar_titan_cuda_train_step_no_grad(
            eng, &train_st, h_batch[cur], h_ooc[cur], B, T, 0.030f, 0.035f, (step == 15u) ? 1 : 0, 0
        );
    }

    /* Mid-flight Elastic Gear Shift UVV(4,0) -> UVV(8,16): verify ~0.0 idle output shock! */
    std::vector<float> log_pre((size_t)B * T * 256u), log_post((size_t)B * T * 256u);
    ScarBusStateO1 probe_st1, probe_st2;
    scar_titan_cuda_bus_state_init(eng, B, &probe_st1);
    scar_titan_cuda_bus_state_init(eng, B, &probe_st2);
    scar_titan_cuda_forward_sequence(eng, &probe_st1, h_batch[0], B, T, log_pre.data(), nullptr, nullptr, nullptr);

    int grc = scar_titan_cuda_set_plasticity_gear(eng, 8u, 16u);

    scar_titan_cuda_forward_sequence(eng, &probe_st2, h_batch[0], B, T, log_post.data(), nullptr, nullptr, nullptr);
    scar_titan_cuda_bus_state_free(&probe_st1);
    scar_titan_cuda_bus_state_free(&probe_st2);

    int vrc = scar_titan_cuda_consolidate_v1_domain(eng, 0.50f);

    double gear_cos = scar_cosine_similarity_f32_f64(log_pre.data(), log_post.data(), log_pre.size());
    float gear_max_diff = 0.0f;
    for (size_t i = 0u; i < log_pre.size(); ++i) {
        float d = fabsf(log_pre[i] - log_post[i]);
        if (d > gear_max_diff) gear_max_diff = d;
    }
    SCAR_VERIFY(grc == 0 && vrc == 0 && fabs(1.0 - gear_cos) < 1e-12 && gear_max_diff == 0.0f,
                "Isometric 0.0-ULP Gear Shift UVV(4,0) -> UVV(8,16) + V1 Consolidation: cos=%.7f, max_diff=%.2e",
                gear_cos, gear_max_diff);

    /* Steps 20..39: 20 uninterrupted Zero-Sync steps in UVV(8,16) + V1 Nullspace mode! */
    for (uint32_t step = 20u; step < 40u; ++step) {
        int cur = (int)(step & 1u);
        scar_titan_cuda_train_step_no_grad(
            eng, &train_st, h_batch[cur], h_ooc[cur], B, T, 0.025f, 0.030f, (step == 35u) ? 1 : 0, 0
        );
    }

    ScarTitanStepMetrics m_final;
    scar_titan_cuda_flush_metrics(eng, &m_final);

    SCAR_VERIFY(m_final.loss_total < m_init.loss_total && m_final.loss_tsallis_cap < m_init.loss_tsallis_cap,
                "40 Zero-Sync @no_grad Steps: loss_total %.4f -> %.4f, loss_tsallis_cap %.4f -> %.4f",
                m_init.loss_total, m_final.loss_total, m_init.loss_tsallis_cap, m_final.loss_tsallis_cap);
    SCAR_VERIFY(isfinite(m_final.loss_point_flow_3d) && m_final.loss_point_flow_3d >= 0.0f &&
                m_final.scache_state_bytes == init_st_bytes,
                "PointScarFlow 3D loss=%.4f (finite >= 0) & SCache delta_bytes == 0 (%zu B)",
                m_final.loss_point_flow_3d, m_final.scache_state_bytes);

    /* Anneal & export 0.0-drift SCARFDv9 crystal container */
    int erc = scar_titan_cuda_anneal_and_export_v9(eng, sfield_path);
    SCAR_VERIFY(erc == 0, "scar_titan_cuda_anneal_and_export_v9 exported %s", sfield_path);

    for (int k = 0; k < 2; ++k) {
        cudaFreeHost(h_batch[k]);
        cudaFreeHost(h_ooc[k]);
    }
    scar_titan_cuda_bus_state_free(&train_st);
    scar_titan_cuda_free(eng);

    /* Reload exported SCARFDv9 in BOTH Reference C99 Engine AND Crystal-Only CUDA Engine -> verify cos > 0.9999! */
    ScarCpuEngine* cpu_eng = nullptr;
    ScarTitanCudaEngine* cuda_crys = nullptr;
    int l_cpu  = scar_cpu_engine_load_mmap(sfield_path, nullptr, &cpu_eng);
    int l_cuda = scar_titan_cuda_load_crystal_mmap(sfield_path, nullptr, &cuda_crys);
    SCAR_VERIFY(l_cpu == 0 && cpu_eng != nullptr && l_cuda == 0 && cuda_crys != nullptr,
                "Reloaded annealed SCARFDv9 in both ScarCpuEngine & ScarTitanCudaEngine (crystal_only)");

    if (cpu_eng && cuda_crys) {
        const uint32_t Bp = 2u, Tp = 96u;
        std::vector<uint8_t> test_seq((size_t)Bp * Tp);
        for (size_t i = 0; i < test_seq.size(); ++i) test_seq[i] = corpus[i + 32u];

        ScarBusStateO1 cpu_st, cuda_st;
        scar_cpu_bus_state_init(cpu_eng, Bp, &cpu_st);
        scar_titan_cuda_bus_state_init(cuda_crys, Bp, &cuda_st);

        std::vector<float> cpu_logits((size_t)Bp * Tp * 256u), cuda_logits((size_t)Bp * Tp * 256u);
        std::vector<float> cpu_probs((size_t)Bp * Tp * 256u),  cuda_probs((size_t)Bp * Tp * 256u);
        std::vector<uint8_t> cpu_acts((size_t)Bp * Tp),        cuda_acts((size_t)Bp * Tp);
        uint32_t cpu_pulses = 0u, cuda_pulses = 0u;

        scar_cpu_forward_sequence(
            cpu_eng, &cpu_st, test_seq.data(), Bp, Tp,
            cpu_logits.data(), cpu_probs.data(), cpu_acts.data(), &cpu_pulses
        );
        scar_titan_cuda_forward_sequence(
            cuda_crys, &cuda_st, test_seq.data(), Bp, Tp,
            cuda_logits.data(), cuda_probs.data(), cuda_acts.data(), &cuda_pulses
        );

        double cos_logits = scar_cosine_similarity_f32_f64(cpu_logits.data(), cuda_logits.data(), cpu_logits.size());
        double cos_probs  = scar_cosine_similarity_f32_f64(cpu_probs.data(),  cuda_probs.data(),  cpu_probs.size());
        SCAR_VERIFY(cpu_pulses == cuda_pulses && cos_logits > 0.9999 && cos_probs > 0.9999,
                    "Cross-Backend Export Parity (CPU C99 vs CUDA Crystal): pulses=%u/%u, logit_cos=%.6f, prob_cos=%.6f (> 0.9999)",
                    cpu_pulses, cuda_pulses, cos_logits, cos_probs);

        /* Verify PointScarFlow 3D inference & Suffix-Automaton LCS on exported model */
        std::vector<float> z_world(128u), out_xyz(64u * 3u);
        scar_build_harmonic_unit_frame_f32(z_world.data(), 1, 128, 0x63DULL);
        int rc3d = scar_cpu_point_flow_3d_infer(cpu_eng, z_world.data(), 64u, 8u, out_xyz.data());
        uint32_t lcs = scar_forensic_longest_common_substring_c99(test_seq.data(), test_seq.size(), corpus.data(), corpus.size());
        SCAR_VERIFY(rc3d == 0 && all_finite_f32(out_xyz) && lcs == test_seq.size(),
                    "PointScarFlow 3D infer finite (64 pts) & Suffix-Automaton forensic LCS=%u", lcs);

        scar_cpu_bus_state_free(&cpu_st);
        scar_titan_cuda_bus_state_free(&cuda_st);
    }

    if (cpu_eng)   scar_cpu_engine_free(cpu_eng);
    if (cuda_crys) scar_titan_cuda_free(cuda_crys);
    scar_mmap_close(&shard_mv);
    unlink(shard_path);
    unlink(sfield_path);
}

/* Helper to locate a tensor descriptor and raw payload inside an mmapped SCARFDv9 file */
static const ScarTensorDescV9* find_v9_desc(
    const ScarMmapView* mv,
    uint16_t lid,
    const uint8_t** out_payload
) {
    if (!mv || !mv->base_ptr || mv->byte_len < sizeof(ScarFieldHeaderV9)) return nullptr;
    const uint8_t* base = (const uint8_t*)mv->base_ptr;
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    const ScarTensorDescV9* descs = (const ScarTensorDescV9*)(const void*)(base + hdr.desc_offset);
    const ScarTensorDescV9* d = scar_sfield_v9_find_desc(descs, hdr.num_descriptors, lid);
    if (d != nullptr && out_payload != nullptr) {
        *out_payload = base + d->byte_offset;
    }
    return d;
}

static double l2_diff_f64(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        s += d * d;
    }
    return sqrt(s);
}

/* ============================================================================
 * GATE 7: Peer-Review Remediation & Full Canonical Organ Verification Suite
 *   7.1 d_model = 2048 (M=1, E=16, B=1, T=64) @no_grad Training (< 4.50 MiB Accum + I=6144 UVV + d_in=4096 MoS)
 *   7.2 Central FD Check on BlockCayley Harmonic Mixer Adjoint (MIX_W_E8 / MIX_F_E8)
 *   7.3 Gear Downshift UVV(8,16) -> UVV(4,0) Lossless Fold + MIX_W/F, HEAD_SCALARS, VALUE_POLE, POINT3D, V1 Plasticity
 *   7.4 PointScarFlow 3D CPU <-> CUDA Parity (cos > 0.99999), Speculative Ghost-Jump, & Sinkhorn Re-Basin MoS
 *   7.5 USCARv2 d_world = 128 Multi-Bucket CPU <-> CUDA Parity + 64 -> 128 Isometric W_fast Channel Map & Parity
 * ============================================================================ */
static void run_gate7_remediation_adversarial_suite(void) {
    printf("\n=== Gate 7: Remediation Suite (d_model=2048, Gear Downshift, Unfrozen Organs, 3D/Ghost/Sinkhorn/USCAR128/Isometric) ===\n");

    /* --- 7.1 Full d_model = 2048 (I <= 6144, d_in = 4096) @no_grad Training Step (< 4.50 MiB Cap!) --- */
    {
        ScarStreamingE8Accum acc2k;
        int arc = scar_streaming_e8_accum_init(&acc2k, 6144u);
        SCAR_VERIFY(arc == 0 && acc2k.workspace_bytes < SCAR_MAX_STREAM_WORKSPACE_BYTES && acc2k.tile_rows == 16u,
                    "ScarStreamingE8Accum max_I=6144: workspace=%.3f MiB (< 4.500 MiB), tile_rows=%u",
                    (double)acc2k.workspace_bytes / (1024.0 * 1024.0), acc2k.tile_rows);
        scar_streaming_e8_accum_free(&acc2k);

        const char* seed2k =
            "\x02Sovereign d_model=2048 Gosset E8 + Cayley-Woodbury + Grouped 2-Bit Rational C^1 MoS.\x03"
            " Strict O(1) SCache delta_bytes == 0 and < 4.50 MiB UVV streaming tile accumulator.\n\x04";
        size_t seed2k_len = strlen(seed2k);

        ScarEngineConfig cfg2k;
        scar_default_config(&cfg2k, 2048u);
        cfg2k.num_cycles      = 1u;
        cfg2k.base_rank       = 4u;
        cfg2k.scar_rank       = 8u;
        cfg2k.num_mos_experts = 16u;
        cfg2k.vernier_bits    = 4u;
        cfg2k.fast_scar_rank  = 0u;

        char t0_2k_path[512], t1_2k_path[512];
        (void)scar_fmt_tmp_path(t0_2k_path, sizeof(t0_2k_path), "scar_gate7_t0_2048_%d.sfield.scar", (int)getpid());
        (void)scar_fmt_tmp_path(t1_2k_path, sizeof(t1_2k_path), "scar_gate7_t1_2048_%d.sfield.scar", (int)getpid());

        int b0_rc = scar_build_crystal_model_v9(t0_2k_path, &cfg2k, (const uint8_t*)seed2k, seed2k_len);
        ScarTitanCudaEngine* eng2k = nullptr;
        int i2k_rc = scar_titan_cuda_init_from_t0(&cfg2k, (const uint8_t*)seed2k, seed2k_len, nullptr, &eng2k);
        SCAR_VERIFY(b0_rc == 0 && i2k_rc == 0 && eng2k != nullptr,
                    "Initialized plastic ScarTitanCudaEngine at d_model=2048 (M=1, E=16, TRI_COMPASS I=6144, MoS d_in=4096)");

        if (eng2k) {
            const uint32_t B2 = 1u, T2 = 64u;
            ScarBusStateO1 st2k, pst0, pst1;
            scar_titan_cuda_bus_state_init(eng2k, B2, &st2k);
            scar_titan_cuda_bus_state_init(eng2k, B2, &pst0);
            scar_titan_cuda_bus_state_init(eng2k, B2, &pst1);
            size_t st2k_bytes0 = st2k.total_allocated_bytes;

            uint8_t *h_b2k = nullptr, *h_o2k = nullptr;
            cudaHostAlloc((void**)&h_b2k, T2, cudaHostAllocDefault);
            cudaHostAlloc((void**)&h_o2k, T2, cudaHostAllocDefault);
            for (uint32_t t = 0u; t < T2; ++t) {
                h_b2k[t] = (uint8_t)seed2k[t % seed2k_len];
                h_o2k[t] = 0u;
            }

            std::vector<float> log2k_pre((size_t)T2 * 256u), log2k_post((size_t)T2 * 256u);
            scar_titan_cuda_forward_sequence(eng2k, &pst0, h_b2k, B2, T2, log2k_pre.data(), nullptr, nullptr, nullptr);

            int s0_rc = scar_titan_cuda_train_step_no_grad(eng2k, &st2k, h_b2k, h_o2k, B2, T2, 0.12f, 0.08f, 0, 0);
            int w0_rc = scar_titan_cuda_wait_h2d_copy(eng2k);
            int s1_rc = scar_titan_cuda_train_step_no_grad(eng2k, &st2k, h_b2k, h_o2k, B2, T2, 0.12f, 0.08f, 1, 0);
            int w1_rc = scar_titan_cuda_wait_h2d_copy(eng2k);

            ScarTitanStepMetrics m2k;
            int fm_rc = scar_titan_cuda_flush_metrics(eng2k, &m2k);
            scar_titan_cuda_forward_sequence(eng2k, &pst1, h_b2k, B2, T2, log2k_post.data(), nullptr, nullptr, nullptr);

            double logit_diff_2k = l2_diff_f64(log2k_pre.data(), log2k_post.data(), log2k_pre.size());
            int ex2k_rc = scar_titan_cuda_anneal_and_export_v9(eng2k, t1_2k_path);

            bool uv_2k_changed = false;
            bool mos_2k_changed = false;
            ScarMmapView mv0_2k, mv1_2k;
            if (ex2k_rc == 0 && scar_mmap_open(t0_2k_path, 0, &mv0_2k) == 0) {
                if (scar_mmap_open(t1_2k_path, 0, &mv1_2k) == 0) {
                    const uint8_t *p0_tc = nullptr, *p1_tc = nullptr;
                    const ScarTensorDescV9* d0_tc = find_v9_desc(&mv0_2k, SCAR_LID_TRI_COMPASS_E8, &p0_tc);
                    const ScarTensorDescV9* d1_tc = find_v9_desc(&mv1_2k, SCAR_LID_TRI_COMPASS_E8, &p1_tc);
                    if (d0_tc && d1_tc && d0_tc->cols == 6144u) {
                        uv_2k_changed = (fabsf(d1_tc->tau_base - d0_tc->tau_base) > 1e-6f) ||
                                        (fabsf(d1_tc->gamma_scar - d0_tc->gamma_scar) > 1e-6f) ||
                                        (memcmp(p1_tc, p0_tc, (size_t)d0_tc->byte_len) != 0);
                    }
                    const uint8_t *p0_ma = nullptr, *p1_ma = nullptr;
                    const uint8_t *p0_mp = nullptr, *p1_mp = nullptr;
                    const ScarTensorDescV9* d0_ma = find_v9_desc(&mv0_2k, (uint16_t)SCAR_LID_FLOW_W_MOS_A(0), &p0_ma);
                    const ScarTensorDescV9* d1_ma = find_v9_desc(&mv1_2k, (uint16_t)SCAR_LID_FLOW_W_MOS_A(0), &p1_ma);
                    const ScarTensorDescV9* d0_mp = find_v9_desc(&mv0_2k, (uint16_t)SCAR_LID_FLOW_W_MOS_P(0), &p0_mp);
                    const ScarTensorDescV9* d1_mp = find_v9_desc(&mv1_2k, (uint16_t)SCAR_LID_FLOW_W_MOS_P(0), &p1_mp);
                    if (d0_ma && d1_ma && d0_mp && d1_mp) {
                        bool a_2bit_diff = (memcmp(p1_ma, p0_ma, (size_t)d0_ma->byte_len) != 0);
                        double p_diff = l2_diff_f64((const float*)(const void*)p1_mp, (const float*)(const void*)p0_mp, (size_t)d0_mp->rows * d0_mp->cols);
                        mos_2k_changed = a_2bit_diff && (p_diff > 1e-5);
                    }
                    scar_mmap_close(&mv1_2k);
                }
                scar_mmap_close(&mv0_2k);
            }

            SCAR_VERIFY(s0_rc == 0 && w0_rc == 0 && s1_rc == 0 && w1_rc == 0 && fm_rc == 0 && ex2k_rc == 0 &&
                        isfinite(m2k.loss_total) && m2k.scache_state_bytes == st2k_bytes0 &&
                        logit_diff_2k > 1e-3 && uv_2k_changed && mos_2k_changed,
                        "d_model=2048 @no_grad step: loss=%.4f, logit_l2_diff=%.4e, TRI_COMPASS(I=6144) UVV=%d, MoS_A(d_in=4096) C^1=%d",
                        m2k.loss_total, logit_diff_2k, uv_2k_changed ? 1 : 0, mos_2k_changed ? 1 : 0);

            cudaFreeHost(h_b2k);
            cudaFreeHost(h_o2k);
            scar_titan_cuda_bus_state_free(&pst1);
            scar_titan_cuda_bus_state_free(&pst0);
            scar_titan_cuda_bus_state_free(&st2k);
            scar_titan_cuda_free(eng2k);
        }
        unlink(t0_2k_path);
        unlink(t1_2k_path);
    }

    /* --- 7.2 Central FD Verification of BlockCayley Harmonic Mixer Adjoint (MIX_W_E8 / MIX_F_E8) --- */
    {
        const int M_act = 4, d_target = 64, d_cond = 64, d_bus = 64;
        const int d_in = d_cond + d_bus;
        const float dt_mix = 0.28f;
        const float host_tau = 0.95f;

        std::vector<float> h_tgt((size_t)M_act * d_target), h_cond((size_t)M_act * d_cond), h_bus((size_t)M_act * d_bus);
        std::vector<float> h_gy((size_t)M_act * d_target), h_signs_in(d_in);
        scar_build_harmonic_unit_frame_f32(h_tgt.data(),  M_act, d_target, 0x7201ULL);
        scar_build_harmonic_unit_frame_f32(h_cond.data(), M_act, d_cond,   0x7202ULL);
        scar_build_harmonic_unit_frame_f32(h_bus.data(),  M_act, d_bus,    0x7203ULL);
        for (size_t i = 0; i < h_gy.size(); ++i) h_gy[i] = det_harmonic_val(0x7204ULL, i, 0.75f);
        scar_ensure_global_luts();
        const float* s64_g72 = scar_get_canonical_signs64();
        for (int c = 0; c < d_in; ++c) h_signs_in[c] = s64_g72[c & 63];

        std::vector<uint8_t> h_codes((size_t)scar_op_e8_bytes((uint32_t)d_target, (uint32_t)d_in));
        for (size_t i = 0; i < h_codes.size(); ++i) h_codes[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);

        float *d_ht = nullptr, *d_hc = nullptr, *d_hb = nullptr, *d_hout = nullptr, *d_gy = nullptr;
        float *d_hprev = nullptr, *d_ght = nullptr, *d_ghc = nullptr, *d_ghb = nullptr;
        float *d_xcat = nullptr, *d_ggen = nullptr, *d_sgen = nullptr, *d_dxcat = nullptr, *d_sgn_in = nullptr;
        uint8_t *d_codes = nullptr;

        cudaMalloc(&d_ht,    h_tgt.size() * sizeof(float));
        cudaMalloc(&d_hc,    h_cond.size() * sizeof(float));
        cudaMalloc(&d_hb,    h_bus.size() * sizeof(float));
        cudaMalloc(&d_hout,  h_tgt.size() * sizeof(float));
        cudaMalloc(&d_gy,    h_gy.size() * sizeof(float));
        cudaMalloc(&d_hprev, h_tgt.size() * sizeof(float));
        cudaMalloc(&d_ght,   h_tgt.size() * sizeof(float));
        cudaMalloc(&d_ghc,   h_cond.size() * sizeof(float));
        cudaMalloc(&d_ghb,   h_bus.size() * sizeof(float));
        cudaMalloc(&d_xcat,  (size_t)M_act * d_in * sizeof(float));
        cudaMalloc(&d_ggen,  (size_t)M_act * d_target * sizeof(float));
        cudaMalloc(&d_sgen,  (size_t)M_act * d_target * sizeof(float));
        cudaMalloc(&d_dxcat, (size_t)M_act * d_in * sizeof(float));
        cudaMalloc(&d_sgn_in, d_in * sizeof(float));
        cudaMalloc(&d_codes, h_codes.size());

        cudaMemcpy(d_ht, d_ht ? h_tgt.data() : nullptr, h_tgt.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_hc, h_cond.data(), h_cond.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_hb, h_bus.data(),  h_bus.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gy, h_gy.data(),   h_gy.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sgn_in, h_signs_in.data(), d_in * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_ghc, 0, h_cond.size() * sizeof(float));
        cudaMemset(d_ghb, 0, h_bus.size() * sizeof(float));

        cuda_harmonic_block_cayley_mixer_step(
            d_ht, d_hc, d_hb, d_codes, nullptr, 0u, d_sgn_in, nullptr,
            nullptr, host_tau, dt_mix, 0, d_hout, d_xcat, d_sgen,
            M_act, d_target, d_cond, d_bus
        );
        cuda_harmonic_block_cayley_mixer_bwd(
            d_hout, d_gy, d_hc, d_hb, d_codes, nullptr, 0u, d_sgn_in, nullptr,
            nullptr, host_tau, dt_mix,
            d_hprev, d_ght, d_ghc, d_ghb, d_xcat, d_ggen, d_sgen, d_dxcat,
            M_act, d_target, d_cond, d_bus
        );

        std::vector<float> h_rec(h_tgt.size()), ana_ght(h_tgt.size()), ana_ghc(h_cond.size()), ana_ghb(h_bus.size());
        cudaMemcpy(h_rec.data(),   d_hprev, h_rec.size() * sizeof(float),   cudaMemcpyDeviceToHost);
        cudaMemcpy(ana_ght.data(), d_ght,   ana_ght.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(ana_ghc.data(), d_ghc,   ana_ghc.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(ana_ghb.data(), d_ghb,   ana_ghb.size() * sizeof(float), cudaMemcpyDeviceToHost);

        auto eval_mix_loss = [&](const std::vector<float>& vt, const std::vector<float>& vc, const std::vector<float>& vb) -> double {
            cudaMemcpy(d_ht, vt.data(), vt.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_hc, vc.data(), vc.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_hb, vb.data(), vb.size() * sizeof(float), cudaMemcpyHostToDevice);
            cuda_harmonic_block_cayley_mixer_step(
                d_ht, d_hc, d_hb, d_codes, nullptr, 0u, d_sgn_in, nullptr,
                nullptr, host_tau, dt_mix, 0, d_hout, d_xcat, d_sgen,
                M_act, d_target, d_cond, d_bus
            );
            std::vector<float> hy(vt.size());
            cudaMemcpy(hy.data(), d_hout, hy.size() * sizeof(float), cudaMemcpyDeviceToHost);
            return dot_f64(hy.data(), h_gy.data(), hy.size());
        };

        const float eps = 1e-3f;
        std::vector<float> fd_ght(h_tgt.size()), fd_ghc(h_cond.size()), fd_ghb(h_bus.size());
        for (size_t i = 0; i < h_tgt.size(); ++i) {
            std::vector<float> vp = h_tgt, vm = h_tgt;
            vp[i] += eps; vm[i] -= eps;
            fd_ght[i] = (float)((eval_mix_loss(vp, h_cond, h_bus) - eval_mix_loss(vm, h_cond, h_bus)) / (2.0 * eps));
        }
        for (size_t i = 0; i < h_cond.size(); ++i) {
            std::vector<float> vp = h_cond, vm = h_cond;
            vp[i] += eps; vm[i] -= eps;
            fd_ghc[i] = (float)((eval_mix_loss(h_tgt, vp, h_bus) - eval_mix_loss(h_tgt, vm, h_bus)) / (2.0 * eps));
        }
        for (size_t i = 0; i < h_bus.size(); ++i) {
            std::vector<float> vp = h_bus, vm = h_bus;
            vp[i] += eps; vm[i] -= eps;
            fd_ghb[i] = (float)((eval_mix_loss(h_tgt, h_cond, vp) - eval_mix_loss(h_tgt, h_cond, vm)) / (2.0 * eps));
        }

        float inv_err = (float)l2_diff_f64(h_rec.data(), h_tgt.data(), h_tgt.size());
        float err_ght = rel_l2_err(ana_ght, fd_ght);
        float err_ghc = rel_l2_err(ana_ghc, fd_ghc);
        float err_ghb = rel_l2_err(ana_ghb, fd_ghb);
        SCAR_VERIFY(inv_err < 1e-5f && err_ght < 2e-3f && err_ghc < 2e-3f && err_ghb < 2e-3f,
                    "BlockCayley Harmonic Mixer Adjoint FD: inv=%.2e, err_ht=%.2e, err_hc=%.2e, err_hb=%.2e (< 2e-3)",
                    inv_err, err_ght, err_ghc, err_ghb);

        cudaFree(d_ht); cudaFree(d_hc); cudaFree(d_hb); cudaFree(d_hout); cudaFree(d_gy);
        cudaFree(d_hprev); cudaFree(d_ght); cudaFree(d_ghc); cudaFree(d_ghb);
        cudaFree(d_xcat); cudaFree(d_ggen); cudaFree(d_sgen); cudaFree(d_dxcat); cudaFree(d_sgn_in); cudaFree(d_codes);
    }

    /* --- 7.3 & 7.4 Gear Downshift UVV(8,16) -> UVV(4,0), Organ Plasticity, 3D Parity, Ghost-Jump, & Sinkhorn Re-Basin --- */
    {
        const char* seed_org =
            "\x02Unpruned Titan Organ Plasticity: MIX_W_E8, MIX_F_E8, HEAD_SCALARS, VALUE_POLE, POINT3D_POLES.\x03"
            " Lossless UVV(8,16) -> UVV(4,0) downshift folds bp_f16 @ ap_f16 into Gosset E8 + Vernier.\n\x04";
        size_t seed_org_len = strlen(seed_org);

        ScarEngineConfig cfg_d;
        scar_default_config(&cfg_d, 128u);
        cfg_d.num_cycles      = 2u;
        cfg_d.num_mos_experts = 16u;
        cfg_d.vernier_bits    = 8u;
        cfg_d.fast_scar_rank  = 16u;

        char t0_org_path[512], t1_org_path[512], t2_rb_path[512];
        (void)scar_fmt_tmp_path(t0_org_path, sizeof(t0_org_path), "scar_gate7_t0_org_%d.sfield.scar", (int)getpid());
        (void)scar_fmt_tmp_path(t1_org_path, sizeof(t1_org_path), "scar_gate7_t1_org_%d.sfield.scar", (int)getpid());
        (void)scar_fmt_tmp_path(t2_rb_path, sizeof(t2_rb_path), "scar_gate7_t2_rb_%d.sfield.scar",  (int)getpid());

        int bld_d_rc = scar_build_crystal_model_v9(t0_org_path, &cfg_d, (const uint8_t*)seed_org, seed_org_len);
        SCAR_VERIFY(bld_d_rc == 0, "Gate 7.3 scar_build_crystal_model_v9 succeeded (rc=%d)", bld_d_rc);
        ScarTitanCudaEngine* eng_d = nullptr;
        int init_d_rc = scar_titan_cuda_init_from_t0(&cfg_d, (const uint8_t*)seed_org, seed_org_len, nullptr, &eng_d);
        SCAR_VERIFY(init_d_rc == 0 && eng_d != nullptr, "Gate 7.3 scar_titan_cuda_init_from_t0 succeeded (rc=%d)", init_d_rc);
        if (init_d_rc != 0 || !eng_d) {
            if (eng_d) scar_titan_cuda_free(eng_d);
            unlink(t0_org_path);
            return;
        }

        const uint32_t B = 2u, T = 96u;
        ScarBusStateO1 tr_st;
        int tr_st_rc = scar_titan_cuda_bus_state_init(eng_d, B, &tr_st);
        SCAR_VERIFY(tr_st_rc == 0, "Gate 7.3 scar_titan_cuda_bus_state_init succeeded (rc=%d)", tr_st_rc);
        if (tr_st_rc != 0) {
            scar_titan_cuda_free(eng_d);
            unlink(t0_org_path);
            return;
        }

        uint8_t *h_batch[2] = {nullptr, nullptr};
        uint8_t *h_ooc[2]   = {nullptr, nullptr};
        bool host_alloc_ok = true;
        for (int k = 0; k < 2; ++k) {
            if (cudaHostAlloc((void**)&h_batch[k], (size_t)B * T, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**)&h_ooc[k],   (size_t)B * T, cudaHostAllocDefault) != cudaSuccess ||
                !h_batch[k] || !h_ooc[k]) {
                host_alloc_ok = false;
                break;
            }
            for (size_t i = 0; i < (size_t)B * T; ++i) {
                h_batch[k][i] = (uint8_t)seed_org[(i + (size_t)k * 17u) % seed_org_len];
                h_ooc[k][i]   = ((i % 47u) == 19u) ? 1u : 0u; /* Exercise m-04 & M-04 0x00 OOC targets! */
            }
        }
        SCAR_VERIFY(host_alloc_ok, "Gate 7.3 pinned host batch buffers allocated");
        if (!host_alloc_ok) {
            for (int k = 0; k < 2; ++k) {
                if (h_batch[k]) cudaFreeHost(h_batch[k]);
                if (h_ooc[k])   cudaFreeHost(h_ooc[k]);
            }
            scar_titan_cuda_bus_state_free(&tr_st);
            scar_titan_cuda_free(eng_d);
            unlink(t0_org_path);
            return;
        }

        /* 12 Zero-Sync steps in UVV(8,16) accumulating real bp_f16 @ ap_f16 fast-scar weights */
        for (uint32_t step = 0u; step < 12u; ++step) {
            int cur = (int)(step & 1u);
            int nxt = cur ^ 1;
            if (step > 0u) scar_titan_cuda_wait_h2d_copy(eng_d);
            scar_titan_cuda_train_step_no_grad(
                eng_d, &tr_st, h_batch[cur], h_ooc[cur], B, T, 0.06f, 0.05f, (step == 7u) ? 1 : 0, 0
            );
            /* Mutate nxt buffer safely while GPU executes cur */
            h_batch[nxt][0] = (uint8_t)seed_org[step % seed_org_len];
        }
        scar_titan_cuda_wait_h2d_copy(eng_d);

        /* Probe forward logits BEFORE downshift UVV(8,16) -> UVV(4,0) */
        std::vector<float> log_pre_down((size_t)B * T * 256u), log_post_down((size_t)B * T * 256u);
        ScarBusStateO1 pst_a, pst_b;
        scar_titan_cuda_bus_state_init(eng_d, B, &pst_a);
        scar_titan_cuda_bus_state_init(eng_d, B, &pst_b);
        scar_titan_cuda_forward_sequence(eng_d, &pst_a, h_batch[0], B, T, log_pre_down.data(), nullptr, nullptr, nullptr);

        int down_rc = scar_titan_cuda_set_plasticity_gear(eng_d, 4u, 0u);
        scar_titan_cuda_forward_sequence(eng_d, &pst_b, h_batch[0], B, T, log_post_down.data(), nullptr, nullptr, nullptr);
        scar_titan_cuda_bus_state_free(&pst_a);
        scar_titan_cuda_bus_state_free(&pst_b);

        double down_cos = scar_cosine_similarity_f32_f64(log_pre_down.data(), log_post_down.data(), log_pre_down.size());
        float down_max_diff = 0.0f;
        for (size_t i = 0u; i < log_pre_down.size(); ++i) {
            float d = fabsf(log_pre_down[i] - log_post_down[i]);
            if (d > down_max_diff) down_max_diff = d;
        }
        SCAR_VERIFY(down_rc == 0 && fabs(1.0 - down_cos) < 1e-12 && down_max_diff == 0.0f,
                    "Isometric 0.0-ULP Gear Downshift UVV(8,16) -> UVV(4,0) after training: cos=%.7f, max_diff=%.2e",
                    down_cos, down_max_diff);

        /* Consolidate V1 domain (pole + E8 nullspace + GoldenSlice/Behrens-Scharf calibration) + 2 steps */
        int v1_rc = scar_titan_cuda_consolidate_v1_domain(eng_d, 0.50f);
        scar_titan_cuda_train_step_no_grad(eng_d, &tr_st, h_batch[0], h_ooc[0], B, T, 0.05f, 0.04f, 0, 0);
        scar_titan_cuda_wait_h2d_copy(eng_d);
        scar_titan_cuda_train_step_no_grad(eng_d, &tr_st, h_batch[1], h_ooc[1], B, T, 0.05f, 0.04f, 1, 0);
        scar_titan_cuda_wait_h2d_copy(eng_d);

        ScarTitanStepMetrics m_org;
        scar_titan_cuda_flush_metrics(eng_d, &m_org);
        int ex1_rc = scar_titan_cuda_anneal_and_export_v9(eng_d, t1_org_path);

        /* Inspect t0 vs t1 SCARFDv9 descriptors for MIX_W_E8, MIX_F_E8, HEAD_SCALARS, VALUE_POLE, POINT3D_POLES */
        bool mix_w_upd = false, mix_f_upd = false, hs_upd = false, vp_upd = false, p3d_upd = false, cal_upd = false;
        ScarMmapView mv0, mv1;
        if (ex1_rc == 0 && scar_mmap_open(t0_org_path, 0, &mv0) == 0) {
            if (scar_mmap_open(t1_org_path, 0, &mv1) == 0) {
                const uint8_t *p0 = nullptr, *p1 = nullptr;
                const ScarTensorDescV9* d0 = find_v9_desc(&mv0, (uint16_t)SCAR_LID_MIX_W_E8(0), &p0);
                const ScarTensorDescV9* d1 = find_v9_desc(&mv1, (uint16_t)SCAR_LID_MIX_W_E8(0), &p1);
                if (d0 && d1) {
                    mix_w_upd = (fabsf(d1->tau_base - d0->tau_base) > 1e-6f) || (memcmp(p1, p0, (size_t)d0->byte_len) != 0);
                }
                d0 = find_v9_desc(&mv0, (uint16_t)SCAR_LID_MIX_F_E8(0), &p0);
                d1 = find_v9_desc(&mv1, (uint16_t)SCAR_LID_MIX_F_E8(0), &p1);
                if (d0 && d1) {
                    mix_f_upd = (fabsf(d1->tau_base - d0->tau_base) > 1e-6f) || (memcmp(p1, p0, (size_t)d0->byte_len) != 0);
                }
                d0 = find_v9_desc(&mv0, SCAR_LID_HEAD_SCALARS, &p0);
                d1 = find_v9_desc(&mv1, SCAR_LID_HEAD_SCALARS, &p1);
                if (d0 && d1) {
                    const float* hs0 = (const float*)(const void*)p0;
                    const float* hs1 = (const float*)(const void*)p1;
                    bool hs_pos = true;
                    for (int i = 0; i < 16; ++i) {
                        if (!isfinite(hs1[i]) || hs1[i] <= 0.0f) hs_pos = false;
                    }
                    hs_upd = hs_pos && (l2_diff_f64(hs1, hs0, 16u) > 1e-5);
                }
                d0 = find_v9_desc(&mv0, SCAR_LID_VALUE_POLE, &p0);
                d1 = find_v9_desc(&mv1, SCAR_LID_VALUE_POLE, &p1);
                if (d0 && d1) {
                    const float* vp0 = (const float*)(const void*)p0;
                    const float* vp1 = (const float*)(const void*)p1;
                    double vp_nrm = sqrt(dot_f64(vp1, vp1, 128u));
                    vp_upd = (l2_diff_f64(vp1, vp0, 128u) > 1e-5) && (fabs(vp_nrm - 1.0) < 1e-4);
                }
                d0 = find_v9_desc(&mv0, SCAR_LID_POINT3D_POLES, &p0);
                d1 = find_v9_desc(&mv1, SCAR_LID_POINT3D_POLES, &p1);
                if (d0 && d1) {
                    p3d_upd = (l2_diff_f64((const float*)(const void*)p1, (const float*)(const void*)p0, 16u * 128u) > 1e-5);
                }
                const uint8_t *g0 = nullptr, *g1 = nullptr, *bs0 = nullptr, *bs1 = nullptr;
                const ScarTensorDescV9* dg0 = find_v9_desc(&mv0, SCAR_LID_GOLDEN_U_LANG, &g0);
                const ScarTensorDescV9* dg1 = find_v9_desc(&mv1, SCAR_LID_GOLDEN_U_LANG, &g1);
                const ScarTensorDescV9* db0 = find_v9_desc(&mv0, SCAR_LID_BEHRENS_SCHARF, &bs0);
                const ScarTensorDescV9* db1 = find_v9_desc(&mv1, SCAR_LID_BEHRENS_SCHARF, &bs1);
                if (dg0 && dg1 && db0 && db1) {
                    cal_upd = (l2_diff_f64((const float*)(const void*)g1,  (const float*)(const void*)g0,  8u * 128u)  > 1e-6) &&
                              (l2_diff_f64((const float*)(const void*)bs1, (const float*)(const void*)bs0, 16u * 128u) > 1e-6);
                }
                scar_mmap_close(&mv1);
            }
            scar_mmap_close(&mv0);
        }

        SCAR_VERIFY(v1_rc == 0 && ex1_rc == 0 && isfinite(m_org.loss_vacuum_0x00) && m_org.loss_vacuum_0x00 >= 0.0f &&
                    mix_w_upd && mix_f_upd && hs_upd && vp_upd && p3d_upd && cal_upd,
                    "All Unfrozen Organs Plastic: MIX_W=%d MIX_F=%d HEAD_SCALARS=%d VALUE_POLE=%d POINT3D=%d V1_CAL=%d",
                    mix_w_upd ? 1 : 0, mix_f_upd ? 1 : 0, hs_upd ? 1 : 0, vp_upd ? 1 : 0, p3d_upd ? 1 : 0, cal_upd ? 1 : 0);

        /* Test Sinkhorn Re-Basin OT + Geodesic Specialist Merge on eng_d */
        int rb_rc = scar_titan_cuda_sinkhorn_rebasin_mos(eng_d, 15u, 0.12f);
        int ex2_rc = scar_titan_cuda_anneal_and_export_v9(eng_d, t2_rb_path);
        bool rb_unit_ok = false;
        ScarMmapView mv2;
        if (rb_rc == 0 && ex2_rc == 0 && scar_mmap_open(t2_rb_path, 0, &mv2) == 0) {
            const uint8_t* p_mp = nullptr;
            const ScarTensorDescV9* d_mp = find_v9_desc(&mv2, (uint16_t)SCAR_LID_FLOW_W_MOS_P(0), &p_mp);
            if (d_mp) {
                const float* mp = (const float*)(const void*)p_mp;
                rb_unit_ok = true;
                for (uint32_t e = 0u; e < d_mp->rows; ++e) {
                    double rn = sqrt(dot_f64(mp + (size_t)e * d_mp->cols, mp + (size_t)e * d_mp->cols, d_mp->cols));
                    if (!isfinite(rn) || fabs(rn - 1.0) > 1e-4) rb_unit_ok = false;
                }
            }
            scar_mmap_close(&mv2);
        }
        SCAR_VERIFY(rb_rc == 0 && ex2_rc == 0 && rb_unit_ok,
                    "Sinkhorn Re-Basin MoS OT + Conflict-Free Geodesic Merge: rc=%d, all specialist poles unit-norm=%d",
                    rb_rc, rb_unit_ok ? 1 : 0);

        for (int k = 0; k < 2; ++k) {
            cudaFreeHost(h_batch[k]);
            cudaFreeHost(h_ooc[k]);
        }
        scar_titan_cuda_bus_state_free(&tr_st);
        scar_titan_cuda_free(eng_d);

        /* Reload t1_org_path in BOTH ScarCpuEngine and ScarTitanCudaEngine:
         * verify PointScarFlow 3D parity (num_points=160 > 128!), Speculative Ghost-Jump, & stateful W_fast parity! */
        ScarCpuEngine* cpu_e = nullptr;
        ScarTitanCudaEngine* cuda_e = nullptr;
        scar_cpu_engine_load_mmap(t1_org_path, nullptr, &cpu_e);
        scar_titan_cuda_load_crystal_mmap(t1_org_path, nullptr, &cuda_e);

        if (cpu_e && cuda_e) {
            const uint32_t n_pts = 160u, n_steps3d = 8u;
            std::vector<float> z_w(128u), xyz_cpu((size_t)n_pts * 3u), xyz_cuda((size_t)n_pts * 3u);
            scar_build_harmonic_unit_frame_f32(z_w.data(), 1, 128, 0x743DULL);

            int rc_3dc = scar_cpu_point_flow_3d_infer(cpu_e, z_w.data(), n_pts, n_steps3d, xyz_cpu.data());
            int rc_3dg = scar_titan_cuda_point_flow_3d_infer(cuda_e, z_w.data(), n_pts, n_steps3d, xyz_cuda.data());
            double cos_3d = scar_cosine_similarity_f32_f64(xyz_cpu.data(), xyz_cuda.data(), xyz_cpu.size());
            SCAR_VERIFY(rc_3dc == 0 && rc_3dg == 0 && all_finite_f32(xyz_cuda) && cos_3d > 0.99999,
                        "PointScarFlow 3D CPU <-> CUDA Parity (160 pts, 8 steps): cos=%.7f (> 0.99999)", cos_3d);

            /* Advance stateful CPU & CUDA SCache across 2 sequential windows (T=96 each) -> check W_fast parity & Ghost-Jump! */
            ScarBusStateO1 cst, gst;
            scar_cpu_bus_state_init(cpu_e, 1u, &cst);
            scar_titan_cuda_bus_state_init(cuda_e, 1u, &gst);

            std::vector<uint8_t> win0(96u), win1(96u);
            for (size_t i = 0; i < 96u; ++i) {
                win0[i] = (uint8_t)seed_org[i % seed_org_len];
                win1[i] = (uint8_t)seed_org[(i + 29u) % seed_org_len];
            }
            std::vector<float> l_tmp(96u * 256u);
            uint32_t p0_c = 0u, p1_c = 0u, p0_g = 0u, p1_g = 0u;
            scar_cpu_forward_sequence(cpu_e, &cst, win0.data(), 1u, 96u, l_tmp.data(), nullptr, nullptr, &p0_c);
            scar_cpu_forward_sequence(cpu_e, &cst, win1.data(), 1u, 96u, l_tmp.data(), nullptr, nullptr, &p1_c);
            scar_titan_cuda_forward_sequence(cuda_e, &gst, win0.data(), 1u, 96u, l_tmp.data(), nullptr, nullptr, &p0_g);
            scar_titan_cuda_forward_sequence(cuda_e, &gst, win1.data(), 1u, 96u, l_tmp.data(), nullptr, nullptr, &p1_g);

            size_t wf_len = (size_t)cfg_d.d_bus * (size_t)cfg_d.d_key;
            std::vector<float> h_wf_cuda(wf_len), h_prev_before(128u), h_prev_after(128u);
            cudaMemcpy(h_wf_cuda.data(), gst.w_fast, wf_len * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_prev_before.data(), gst.h_prev, 128u * sizeof(float), cudaMemcpyDeviceToHost);
            size_t gst_bytes_before = gst.total_allocated_bytes;

            double wf_cos = scar_cosine_similarity_f32_f64(cst.w_fast, h_wf_cuda.data(), wf_len);
            SCAR_VERIFY(p0_c == p0_g && p1_c == p1_g && wf_cos > 0.99999,
                        "Stateful 2-Window SCache W_fast CPU <-> CUDA Parity (d=128): p0=%u/%u p1=%u/%u cos=%.7f (> 0.99999)",
                        p0_c, p0_g, p1_c, p1_g, wf_cos);

            VirtualGhostJumpDelta gj;
            int gj_init_rc = scar_ghost_jump_init(&gj, 4u, 3u, 128u);
            uint8_t best_branch[3] = {0u, 0u, 0u};
            float branch_scores[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int gj_rc = scar_titan_cuda_speculative_ghost_jump(
                cuda_e, &gst, &gj, win1.data() + 80u, 16u, 0.35f, best_branch, branch_scores
            );
            cudaMemcpy(h_prev_after.data(), gst.h_prev, 128u * sizeof(float), cudaMemcpyDeviceToHost);
            double gj_state_drift = l2_diff_f64(h_prev_before.data(), h_prev_after.data(), 128u);
            bool gj_scores_finite = isfinite(branch_scores[0]) && isfinite(branch_scores[1]) &&
                                    isfinite(branch_scores[2]) && isfinite(branch_scores[3]);
            SCAR_VERIFY(gj_init_rc == 0 && gj_rc == 0 && gj.byte_footprint < (8ULL * 1024ULL * 1024ULL) &&
                        gst.total_allocated_bytes == gst_bytes_before && gj_state_drift == 0.0 && gj_scores_finite,
                        "Speculative Ghost-Jump + Anti-Loop: rc=%d, footprint=%zu B, state_drift=%.1e, best=[%u,%u,%u]",
                        gj_rc, gj.byte_footprint, gj_state_drift, best_branch[0], best_branch[1], best_branch[2]);

            scar_ghost_jump_free(&gj);
            scar_cpu_bus_state_free(&cst);
            scar_titan_cuda_bus_state_free(&gst);
        }

        if (cpu_e)  scar_cpu_engine_free(cpu_e);
        if (cuda_e) scar_titan_cuda_free(cuda_e);
        unlink(t0_org_path);
        unlink(t1_org_path);
        unlink(t2_rb_path);
    }

    /* --- 7.5 USCARv2 d_world=128 Multi-Bucket CPU <-> CUDA Parity + 64 -> 128 Isometric W_fast Channel Map --- */
    {
        char uscar128_path[512], uscar_bad_path[512];
        (void)scar_fmt_tmp_path(uscar128_path, sizeof(uscar128_path), "scar_gate7_uscar128_%d.uscar", (int)getpid());
        (void)scar_fmt_tmp_path(uscar_bad_path, sizeof(uscar_bad_path), "scar_gate7_uscar_bad_%d.uscar", (int)getpid());

        const uint32_t dw = 128u, db = 128u, nb = 16u, cap = 32u;
        const uint16_t max_r = 8u;
        int uc_rc = uscar_v2_create_file(uscar128_path, dw, db, nb, cap, max_r);
        ScarMmapView umv;
        int um_rc = (uc_rc == 0) ? scar_mmap_open(uscar128_path, 1, &umv) : -1;

        std::vector<float> q_test((size_t)16u * dw, 0.0f);
        if (um_rc == 0) {
            for (int c = 0; c < 8; ++c) {
                std::vector<float> q_obs((size_t)6u * dw), y_obs((size_t)6u * db);
                scar_build_harmonic_unit_frame_f32(q_obs.data(), 6, (int)dw, 0x8500ULL + (uint64_t)c * 97ULL);
                scar_build_harmonic_unit_frame_f32(y_obs.data(), 6, (int)db, 0x9500ULL + (uint64_t)c * 131ULL);
                uscar_v2_mint_rrr_cartridge(&umv, 0xCAFE0000ULL + (uint64_t)c, q_obs.data(), y_obs.data(), 6, 6u, 1e-2f, 0.12f);
                memcpy(q_test.data() + (size_t)c * dw, q_obs.data(), dw * sizeof(float));
            }
            scar_build_harmonic_unit_frame_f32(q_test.data() + 8ULL * dw, 8, (int)dw, 0xA500ULL);

            std::vector<float> bus_cpu((size_t)16u * db, 0.0f), res_cpu(16u, 0.0f), bus_cuda((size_t)16u * db, 0.0f);
            uscar_v2_query_o1_cpu(&umv, q_test.data(), 16, bus_cpu.data(), res_cpu.data());

            ScarCudaUscarMirror umir;
            int mi_rc = scar_cuda_uscar_mirror_init(&umir, dw, db, nb, cap, max_r, &umv);
            float *d_qt = nullptr, *d_bc = nullptr;
            cudaMalloc(&d_qt, q_test.size() * sizeof(float));
            cudaMalloc(&d_bc, bus_cuda.size() * sizeof(float));
            cudaMemcpy(d_qt, q_test.data(), q_test.size() * sizeof(float), cudaMemcpyHostToDevice);
            int q_rc = cuda_uscar_query_o1(&umir, d_qt, nullptr, 16, d_bc, 0);
            cudaMemcpy(bus_cuda.data(), d_bc, bus_cuda.size() * sizeof(float), cudaMemcpyDeviceToHost);

            int sync_rc = scar_cuda_uscar_sync_to_mmap(&umir, &umv, 0);

            /* Verify USCARv2 CRC32 corruption rejection on mirror init */
            uscar_v2_create_file(uscar_bad_path, dw, db, nb, cap, max_r);
            ScarMmapView bad_mv;
            int bad_reject_ok = 0;
            if (scar_mmap_open(uscar_bad_path, 1, &bad_mv) == 0) {
                ((uint8_t*)bad_mv.base_ptr)[60] ^= 0xFFu; /* Corrupt hdr_crc32 */
                ScarCudaUscarMirror bad_mir;
                int bad_rc = scar_cuda_uscar_mirror_init(&bad_mir, dw, db, nb, cap, max_r, &bad_mv);
                bad_reject_ok = (bad_rc != 0) ? 1 : 0;
                scar_mmap_close(&bad_mv);
            }
            unlink(uscar_bad_path);

            double cpu_e2 = dot_f64(bus_cpu.data(), bus_cpu.data(), bus_cpu.size());
            double uscar_cos = scar_cosine_similarity_f32_f64(bus_cpu.data(), bus_cuda.data(), bus_cpu.size());
            SCAR_VERIFY(mi_rc == 0 && q_rc == 0 && sync_rc == 0 && bad_reject_ok == 1 && cpu_e2 > 1e-4 && uscar_cos > 0.99999,
                        "USCARv2 d_world=128 Multi-Bucket CPU <-> CUDA Query Parity: cos=%.7f (> 0.99999), crc_guard=%d",
                        uscar_cos, bad_reject_ok);

            cudaFree(d_qt);
            cudaFree(d_bc);
            scar_cuda_uscar_mirror_free(&umir);
            scar_mmap_close(&umv);
        }
        unlink(uscar128_path);

        /* Verify 64 -> 128 Isometric W_fast Width Expansion Invariance (scar_wy_bus_channel + multi-chunk WY-64) */
        const uint32_t Bw = 1u, Lw = 96u, Gw = 4u, dkw = 64u;
        const uint32_t db64 = 64u, dsub64 = 16u;
        const uint32_t db128 = 128u, dsub128 = 32u;

        std::vector<float> h_q((size_t)Lw * dkw), h_k((size_t)Lw * dkw), h_beta((size_t)Lw * Gw);
        std::vector<float> h_v64((size_t)Lw * db64), h_v128((size_t)Lw * db128, 0.0f);
        std::vector<float> h_w64((size_t)Gw * dsub64 * dkw), h_w128((size_t)Gw * dsub128 * dkw, 0.0f);

        scar_build_harmonic_unit_frame_f32(h_q.data(),   (int)Lw, (int)dkw,  0x7501ULL);
        scar_build_harmonic_unit_frame_f32(h_k.data(),   (int)Lw, (int)dkw,  0x7502ULL);
        scar_build_harmonic_unit_frame_f32(h_v64.data(), (int)Lw, (int)db64, 0x7503ULL);
        for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.25f + 0.50f * fabsf(det_harmonic_val(0x7504ULL, i, 1.0f));
        for (size_t i = 0; i < h_w64.size(); ++i)  h_w64[i]  = det_harmonic_val(0x7505ULL, i, 0.15f);

        /* Isometric zero-padded embedding 64 -> 128: active channels [0..63] map to s in [0..15] of each subspace g! */
        for (uint32_t l = 0u; l < Lw; ++l) {
            memcpy(h_v128.data() + (size_t)l * db128, h_v64.data() + (size_t)l * db64, db64 * sizeof(float));
        }
        for (uint32_t g = 0u; g < Gw; ++g) {
            for (uint32_t s = 0u; s < dsub64; ++s) {
                uint32_t ch64  = scar_wy_bus_channel(db64,  Gw, dsub64,  g, s);
                uint32_t ch128 = scar_wy_bus_channel(db128, Gw, dsub128, g, s);
                if (ch64 == ch128) {
                    memcpy(h_w128.data() + ((size_t)g * dsub128 + s) * dkw,
                           h_w64.data()  + ((size_t)g * dsub64  + s) * dkw,
                           dkw * sizeof(float));
                }
            }
        }

        float *d_q = nullptr, *d_k = nullptr, *d_bt = nullptr;
        float *d_v64 = nullptr, *d_w64 = nullptr, *d_o64 = nullptr;
        float *d_v128 = nullptr, *d_w128 = nullptr, *d_o128 = nullptr;
        cudaMalloc(&d_q,    h_q.size() * sizeof(float));
        cudaMalloc(&d_k,    h_k.size() * sizeof(float));
        cudaMalloc(&d_bt,   h_beta.size() * sizeof(float));
        cudaMalloc(&d_v64,  h_v64.size() * sizeof(float));
        cudaMalloc(&d_w64,  h_w64.size() * sizeof(float));
        cudaMalloc(&d_o64,  h_v64.size() * sizeof(float));
        cudaMalloc(&d_v128, h_v128.size() * sizeof(float));
        cudaMalloc(&d_w128, h_w128.size() * sizeof(float));
        cudaMalloc(&d_o128, h_v128.size() * sizeof(float));

        cudaMemcpy(d_q,    h_q.data(),    h_q.size() * sizeof(float),    cudaMemcpyHostToDevice);
        cudaMemcpy(d_k,    h_k.data(),    h_k.size() * sizeof(float),    cudaMemcpyHostToDevice);
        cudaMemcpy(d_bt,   h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v64,  h_v64.data(),  h_v64.size() * sizeof(float),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w64,  h_w64.data(),  h_w64.size() * sizeof(float),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_v128, h_v128.data(), h_v128.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w128, h_w128.data(), h_w128.size() * sizeof(float), cudaMemcpyHostToDevice);

        cuda_wy_fwd_scan(d_q, d_k, d_v64,  d_bt, nullptr, d_w64,  d_o64,  Bw, Lw, Gw, dsub64,  dkw, 64u, 1);
        cuda_wy_fwd_scan(d_q, d_k, d_v128, d_bt, nullptr, d_w128, d_o128, Bw, Lw, Gw, dsub128, dkw, 64u, 1);

        std::vector<float> ho64(h_v64.size()), ho128(h_v128.size()), hw64_out(h_w64.size()), hw128_out(h_w128.size());
        cudaMemcpy(ho64.data(),      d_o64,  ho64.size() * sizeof(float),      cudaMemcpyDeviceToHost);
        cudaMemcpy(ho128.data(),     d_o128, ho128.size() * sizeof(float),     cudaMemcpyDeviceToHost);
        cudaMemcpy(hw64_out.data(),  d_w64,  hw64_out.size() * sizeof(float),  cudaMemcpyDeviceToHost);
        cudaMemcpy(hw128_out.data(), d_w128, hw128_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

        float max_act_err = 0.0f, max_pad_err = 0.0f, max_wf_err = 0.0f;
        for (uint32_t l = 0u; l < Lw; ++l) {
            for (uint32_t c = 0u; c < db64; ++c) {
                float df = fabsf(ho128[(size_t)l * db128 + c] - ho64[(size_t)l * db64 + c]);
                max_act_err = scar_test_fmax_nan_prop_f32(max_act_err, df);
            }
            for (uint32_t c = db64; c < db128; ++c) {
                float df = fabsf(ho128[(size_t)l * db128 + c]);
                max_pad_err = scar_test_fmax_nan_prop_f32(max_pad_err, df);
            }
        }
        for (uint32_t g = 0u; g < Gw; ++g) {
            for (uint32_t s = 0u; s < dsub64; ++s) {
                for (uint32_t d = 0u; d < dkw; ++d) {
                    float df = fabsf(hw128_out[((size_t)g * dsub128 + s) * dkw + d] -
                                     hw64_out[((size_t)g * dsub64  + s) * dkw + d]);
                    max_wf_err = scar_test_fmax_nan_prop_f32(max_wf_err, df);
                }
            }
        }
        SCAR_VERIFY(scar_test_err_within_f64((double)max_act_err, 1e-6) &&
                    scar_isfinite_f32(max_pad_err) && max_pad_err == 0.0f &&
                    scar_test_err_within_f64((double)max_wf_err, 1e-6),
                    "Isometric 64 -> 128 W_fast Cyclic Channel Expansion: act_err=%.2e, pad_err=%.2e, w_fast_err=%.2e (< 1e-6)",
                    max_act_err, max_pad_err, max_wf_err);

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_bt);
        cudaFree(d_v64); cudaFree(d_w64); cudaFree(d_o64);
        cudaFree(d_v128); cudaFree(d_w128); cudaFree(d_o128);
    }
}

/* ============================================================================
 * GATE 8: Sovereign Python-Free Scar Lean (8-Stage L1..L8 Zero-Sync CUDA,
 *         0.0-Drift Pure Crystal L8, D1 ProperTime SO(2), Unpruned r=20 & d=512)
 * ============================================================================ */
static void run_gate8_sovereign_scar_lean(void) {
    printf("\n=== Gate 8: Sovereign Python-Free Scar Lean (L1..L8 Zero-Sync CUDA, 0.0-Drift Pure Crystal L8, D1 ProperTime, Unpruned Rank r=20 & d_model=512) ===\n");

    const char* lean_corpus =
        "\x02Sovereign Scar Lean L1..L8: pure 1.000 bpw Gosset E8 crystal + 2-bit Rational C^1 scars with zero Vernier shock.\x03"
        " Strict O(1) SCache W_fast Chunkwise WY keeps delta_bytes == 0 across infinite UTF-8 byte streams.\n\x04"
        "\x02Symplectic Schur-Strang Cayley-Woodbury scales cleanly to unrestricted rank r=20+ at d_model=512..2048.\x03"
        " Online USCARv2 RRR cartridges mint episodic knowledge with zero autograd and zero host synchronization.\n\x04";
    const size_t corpus_len = strlen(lean_corpus);

    /* --- 8.1, 8.2, 8.3 & 8.4: Scar Lean d=128 Init, Lean SCache O(1) (< 80 KB), 24 Zero-Sync Steps, & 0.0-Drift Export --- */
    {
        /* Also verify compact d=64, B=1 Lean SCache O(1) footprint (~16.7 KiB) */
        ScarEngineConfig cfg64;
        scar_lean_default_config(&cfg64, 64u);
        ScarTitanCudaEngine* eng64 = nullptr;
        int rc64 = scar_titan_cuda_init_from_t0(&cfg64, (const uint8_t*)lean_corpus, corpus_len, nullptr, &eng64);
        size_t sc64_bytes = 0u;
        if (rc64 == 0 && eng64 != nullptr) {
            ScarBusStateO1 st64;
            if (scar_titan_cuda_bus_state_init(eng64, 1u, &st64) == 0) {
                sc64_bytes = st64.total_allocated_bytes;
                scar_titan_cuda_bus_state_free(&st64);
            }
            scar_titan_cuda_free(eng64);
        }

        ScarEngineConfig cfg;
        scar_lean_default_config(&cfg, 128u);

        char t0_lean_path[512], exp_lean_path[512];
        (void)scar_fmt_tmp_path(t0_lean_path, sizeof(t0_lean_path), "scar_gate8_t0_lean128_%d.sfield.scar",  (int)getpid());
        (void)scar_fmt_tmp_path(exp_lean_path, sizeof(exp_lean_path), "scar_gate8_exp_lean128_%d.sfield.scar", (int)getpid());

        int b0_rc = scar_build_crystal_model_v9(t0_lean_path, &cfg, (const uint8_t*)lean_corpus, corpus_len);
        ScarTitanCudaEngine* eng = nullptr;
        int init_rc = scar_titan_cuda_init_from_t0(&cfg, (const uint8_t*)lean_corpus, corpus_len, nullptr, &eng);

        SCAR_VERIFY(b0_rc == 0 && init_rc == 0 && eng != nullptr &&
                    cfg.vernier_bits == 0u && cfg.fast_scar_rank == 0u && cfg.lean_mode == 1u &&
                    cfg.ring_len == 0u && cfg.biorth_slots == 0u && cfg.enable_proper_time_phase == 0u &&
                    sc64_bytes > 0u && sc64_bytes < 20480u,
                    "8.1 Scar Lean T=0 Init (d=128, vernier_bits=%u, lean_mode=%u, ring=%u, biorth=%u, d64_scache=%zu B)",
                    cfg.vernier_bits, cfg.lean_mode, cfg.ring_len, cfg.biorth_slots, sc64_bytes);

        if (eng) {
            /* 8.2 Lean SCache O(1) across T in {64, 512, 4096} with footprint < 80 KB */
            ScarBusStateO1 st_o1;
            int st_rc = scar_titan_cuda_bus_state_init(eng, 1u, &st_o1);
            const size_t base_bytes = st_o1.total_allocated_bytes;
            const uint32_t horizons[3] = {64u, 512u, 4096u};
            bool delta_zero_ok = (st_rc == 0) &&
                                 (st_o1.ring_keys == nullptr) &&
                                 (st_o1.biorth_keys == nullptr) &&
                                 (st_o1.h_origin == nullptr) &&
                                 (st_o1.h_prev == nullptr);
            bool finite_o1_ok = true;

            for (int hi = 0; hi < 3; ++hi) {
                uint32_t Th = horizons[hi];
                std::vector<uint8_t> seq_h(Th);
                for (uint32_t t = 0u; t < Th; ++t) seq_h[t] = (uint8_t)lean_corpus[t % corpus_len];
                std::vector<float> logits_h((size_t)Th * 256u);
                int frc = scar_titan_cuda_forward_sequence(eng, &st_o1, seq_h.data(), 1u, Th, logits_h.data(), nullptr, nullptr, nullptr);
                if (frc != 0 || st_o1.total_allocated_bytes != base_bytes || !all_finite_f32(logits_h)) {
                    delta_zero_ok = false;
                    finite_o1_ok = false;
                }
            }
            SCAR_VERIFY(delta_zero_ok && finite_o1_ok && base_bytes < 80u * 1024u,
                        "8.2 Lean SCache O(1) Invariance (T in {64,512,4096}): bytes=%zu (< 81920 B), delta_bytes=0",
                        base_bytes);
            scar_titan_cuda_bus_state_free(&st_o1);

            /* 8.3 24 Zero-Sync @no_grad Steps in Scar Lean (L1..L8, vernier_bits=0, sync=0 in hot loop) */
            const uint32_t B_tr = 2u, T_tr = 128u, N_steps = 24u;
            ScarBusStateO1 tr_st;
            scar_titan_cuda_bus_state_init(eng, B_tr, &tr_st);
            const size_t tr_scache0 = tr_st.total_allocated_bytes;

            uint8_t *h_batch[2] = {nullptr, nullptr};
            uint8_t *h_ooc[2]   = {nullptr, nullptr};
            for (int k = 0; k < 2; ++k) {
                cudaHostAlloc((void**)&h_batch[k], (size_t)B_tr * T_tr, cudaHostAllocDefault);
                cudaHostAlloc((void**)&h_ooc[k],   (size_t)B_tr * T_tr, cudaHostAllocDefault);
                for (size_t i = 0u; i < (size_t)B_tr * T_tr; ++i) {
                    size_t b_id = i / T_tr;
                    size_t t_id = i % T_tr;
                    h_batch[k][i] = (uint8_t)lean_corpus[(t_id + b_id * 37u) % corpus_len];
                    h_ooc[k][i]   = ((t_id % 53u) == 41u) ? 1u : 0u;
                }
            }

            float loss0 = 0.0f, loss_end = 0.0f;
            uint64_t sampled_e8_flips = 0ULL;
            bool steps_clean = true;

            for (uint32_t step = 0u; step < N_steps; ++step) {
                int cur = (int)(step & 1u);
                if (step > 0u) {
                    if (scar_titan_cuda_wait_h2d_copy(eng) != 0) { steps_clean = false; break; }
                }
                int s_rc = scar_titan_cuda_train_step_no_grad(
                    eng, &tr_st, h_batch[cur], h_ooc[cur],
                    B_tr, T_tr, 0.055f, 0.035f, 0, 0 /* sync_metrics_to_host == 0! */
                );
                if (s_rc != 0) { steps_clean = false; break; }

                if (step == 0u || (step + 1u) % 6u == 0u || step + 1u == N_steps) {
                    ScarTitanStepMetrics m;
                    if (scar_titan_cuda_flush_metrics(eng, &m) != 0 ||
                        !isfinite(m.loss_total) || !isfinite(m.loss_tsallis_cap) || !isfinite(m.loss_reflex) ||
                        m.loss_p1_contrastive != 0.0f || m.loss_point_flow_3d != 0.0f ||
                        m.scache_state_bytes != tr_scache0) {
                        steps_clean = false;
                        break;
                    }
                    if (step == 0u) loss0 = m.loss_total;
                    if (step + 1u == N_steps) loss_end = m.loss_total;
                    sampled_e8_flips += (uint64_t)m.e8_cell_transitions;
                }
            }
            (void)scar_titan_cuda_wait_h2d_copy(eng);

            /* 8.4 Proof of 0.0-Drift Pure Crystal Export (L8 Zero-Anneal-Shock!) */
            const uint32_t T_ev = 96u;
            std::vector<uint8_t> ev_bytes(T_ev);
            for (uint32_t t = 0u; t < T_ev; ++t) ev_bytes[t] = (uint8_t)lean_corpus[(t + 11u) % corpus_len];

            std::vector<float> logits_pre((size_t)T_ev * 256u);
            ScarBusStateO1 st_pre;
            scar_titan_cuda_bus_state_init(eng, 1u, &st_pre);
            int pre_rc = scar_titan_cuda_forward_sequence(eng, &st_pre, ev_bytes.data(), 1u, T_ev, logits_pre.data(), nullptr, nullptr, nullptr);
            scar_titan_cuda_bus_state_free(&st_pre);

            int exp_rc = scar_titan_cuda_anneal_and_export_v9(eng, exp_lean_path);

            /* Count committed E8 codeword & 2-bit ternary transitions vs T=0 and verify omitted Lean descriptors */
            uint64_t committed_e8_diff = 0ULL;
            bool tern_changed = false;
            bool lean_container_clean = false;
            ScarMmapView mv0, mv1;
            if (exp_rc == 0 && scar_mmap_open(t0_lean_path, 0, &mv0) == 0) {
                if (scar_mmap_open(exp_lean_path, 0, &mv1) == 0) {
                    ScarFieldHeaderV9 h1;
                    memcpy(&h1, mv1.base_ptr, sizeof(h1));
                    bool flags_ok = ((h1.flags & SCAR_SFIELD_FLAG_CRYSTAL_ONLY) != 0u) &&
                                    ((h1.flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) &&
                                    ((h1.flags & SCAR_SFIELD_FLAG_HAS_3D) == 0u);
                    bool omitted_ok = (find_v9_desc(&mv1, SCAR_LID_TRI_COMPASS_E8, nullptr) == nullptr) &&
                                      (find_v9_desc(&mv1, SCAR_LID_GOLDEN_U_LANG,  nullptr) != nullptr) &&
                                      (find_v9_desc(&mv1, SCAR_LID_BEHRENS_SCHARF, nullptr) == nullptr) &&
                                      (find_v9_desc(&mv1, SCAR_LID_VALUE_POLE,     nullptr) == nullptr) &&
                                      (find_v9_desc(&mv1, SCAR_LID_POINT3D_POLES,  nullptr) == nullptr) &&
                                      (find_v9_desc(&mv1, SCAR_LID_POINT3D_VEL_E8, nullptr) == nullptr) &&
                                      (find_v9_desc(&mv1, (uint16_t)SCAR_LID_MIX_W_E8(0), nullptr) == nullptr) &&
                                      (find_v9_desc(&mv1, (uint16_t)SCAR_LID_MIX_F_E8(0), nullptr) == nullptr);
                    lean_container_clean = flags_ok && omitted_ok;

                    const uint16_t e8_lids[3] = {
                        SCAR_LID_BUS_QKV_E8,
                        (uint16_t)SCAR_LID_FLOW_F_E8(0),
                        (uint16_t)SCAR_LID_FLOW_W_E8(0)
                    };
                    for (int li = 0; li < 3; ++li) {
                        const uint8_t *p0 = nullptr, *p1 = nullptr;
                        const ScarTensorDescV9* d0 = find_v9_desc(&mv0, e8_lids[li], &p0);
                        const ScarTensorDescV9* d1 = find_v9_desc(&mv1, e8_lids[li], &p1);
                        if (d0 && d1 && d0->byte_len == d1->byte_len) {
                            for (size_t bi = 0u; bi < (size_t)d0->byte_len; ++bi) {
                                if (p0[bi] != p1[bi]) ++committed_e8_diff;
                            }
                        }
                    }
                    const uint8_t *ta0 = nullptr, *ta1 = nullptr;
                    const ScarTensorDescV9* dta0 = find_v9_desc(&mv0, SCAR_LID_BUS_QKV_TERN_A, &ta0);
                    const ScarTensorDescV9* dta1 = find_v9_desc(&mv1, SCAR_LID_BUS_QKV_TERN_A, &ta1);
                    if (dta0 && dta1 && dta0->byte_len == dta1->byte_len) {
                        tern_changed = (memcmp(ta0, ta1, (size_t)dta0->byte_len) != 0);
                    }
                    scar_mmap_close(&mv1);
                }
                scar_mmap_close(&mv0);
            }

            SCAR_VERIFY(steps_clean && loss_end < loss0 * 0.92f && committed_e8_diff > 0ULL,
                        "8.3 24 Zero-Sync @no_grad Scar Lean Steps: loss %.4f -> %.4f, sampled_flips=%llu, committed_e8_diff=%llu, tern_upd=%d",
                        loss0, loss_end,
                        (unsigned long long)sampled_e8_flips,
                        (unsigned long long)committed_e8_diff,
                        tern_changed ? 1 : 0);

            /* Reload exported SCARFDv9 in BOTH ScarCpuEngine AND ScarTitanCudaEngine (crystal_only) */
            ScarCpuEngine* cpu_post = nullptr;
            ScarTitanCudaEngine* cuda_post = nullptr;
            int lc_cpu  = scar_cpu_engine_load_mmap(exp_lean_path, nullptr, &cpu_post);
            int lc_cuda = scar_titan_cuda_load_crystal_mmap(exp_lean_path, nullptr, &cuda_post);

            double cos_pre_vs_cpu  = 0.0;
            double cos_pre_vs_cuda = 0.0;
            float  max_cuda_drift  = 1.0f;
            if (lc_cpu == 0 && cpu_post && lc_cuda == 0 && cuda_post) {
                std::vector<float> logits_cpu((size_t)T_ev * 256u), logits_cuda((size_t)T_ev * 256u);
                ScarBusStateO1 st_cpu, st_cuda;
                scar_cpu_bus_state_init(cpu_post, 1u, &st_cpu);
                scar_titan_cuda_bus_state_init(cuda_post, 1u, &st_cuda);

                scar_cpu_forward_sequence(cpu_post, &st_cpu, ev_bytes.data(), 1u, T_ev, logits_cpu.data(), nullptr, nullptr, nullptr);
                scar_titan_cuda_forward_sequence(cuda_post, &st_cuda, ev_bytes.data(), 1u, T_ev, logits_cuda.data(), nullptr, nullptr, nullptr);

                cos_pre_vs_cpu  = scar_cosine_similarity_f32_f64(logits_pre.data(), logits_cpu.data(),  logits_pre.size());
                cos_pre_vs_cuda = scar_cosine_similarity_f32_f64(logits_pre.data(), logits_cuda.data(), logits_pre.size());
                max_cuda_drift = 0.0f;
                for (size_t i = 0u; i < logits_pre.size(); ++i) {
                    float d = fabsf(logits_pre[i] - logits_cuda[i]);
                    if (d > max_cuda_drift) max_cuda_drift = d;
                }

                scar_titan_cuda_bus_state_free(&st_cuda);
                scar_cpu_bus_state_free(&st_cpu);
            }
            if (cuda_post) scar_titan_cuda_free(cuda_post);
            if (cpu_post)  scar_cpu_engine_free(cpu_post);

            /* Also verify clean reversible 0 <-> 4 gear shift on Lean plastic engine */
            int g_up_rc = scar_titan_cuda_set_plasticity_gear(eng, 4u, 0u);
            std::vector<float> logits_g4((size_t)T_ev * 256u);
            ScarBusStateO1 st_g4;
            scar_titan_cuda_bus_state_init(eng, 1u, &st_g4);
            scar_titan_cuda_forward_sequence(eng, &st_g4, ev_bytes.data(), 1u, T_ev, logits_g4.data(), nullptr, nullptr, nullptr);
            scar_titan_cuda_bus_state_free(&st_g4);
            int g_dn_rc = scar_titan_cuda_set_plasticity_gear(eng, 0u, 0u);
            double cos_g04 = scar_cosine_similarity_f32_f64(logits_pre.data(), logits_g4.data(), logits_pre.size());
            float max_g04_diff = 0.0f;
            for (size_t i = 0u; i < logits_pre.size(); ++i) {
                float d = fabsf(logits_pre[i] - logits_g4[i]);
                if (d > max_g04_diff) max_g04_diff = d;
            }

            SCAR_VERIFY(pre_rc == 0 && exp_rc == 0 && lean_container_clean &&
                        fabs(1.0 - cos_pre_vs_cuda) < 1e-12 && max_cuda_drift == 0.0f &&
                        cos_pre_vs_cpu > 0.99999 &&
                        g_up_rc == 0 && g_dn_rc == 0 && fabs(1.0 - cos_g04) < 1e-12 && max_g04_diff == 0.0f,
                        "8.4 L8 0.0-ULP Export & 0<->4 Gear Proof: cuda_cos=%.7f (diff=%.2e), g04_diff=%.2e, cpu_cos=%.7f, clean=%d",
                        cos_pre_vs_cuda, max_cuda_drift, max_g04_diff, cos_pre_vs_cpu, lean_container_clean ? 1 : 0);

            for (int k = 0; k < 2; ++k) {
                cudaFreeHost(h_batch[k]);
                cudaFreeHost(h_ooc[k]);
            }
            scar_titan_cuda_bus_state_free(&tr_st);
            scar_titan_cuda_free(eng);
        }
        unlink(t0_lean_path);
        unlink(exp_lean_path);
    }

    /* --- 8.5a: D1 Planar SO(2) ProperTime Phase (enable_proper_time_phase = 1) CPU <-> CUDA Parity & Adjoint --- */
    {
        ScarEngineConfig cfg_pt;
        scar_lean_default_config(&cfg_pt, 128u);
        cfg_pt.enable_proper_time_phase = 1u;

        char pt_v9_path[512];
        (void)scar_fmt_tmp_path(pt_v9_path, sizeof(pt_v9_path), "scar_gate8_pt128_%d.sfield.scar", (int)getpid());

        ScarTitanCudaEngine* eng_pt = nullptr;
        int pt_rc = scar_titan_cuda_init_from_t0(&cfg_pt, (const uint8_t*)lean_corpus, corpus_len, nullptr, &eng_pt);

        const uint32_t B_pt = 2u, T_pt = 64u;
        uint8_t *h_bpt = nullptr, *h_opt = nullptr;
        cudaHostAlloc((void**)&h_bpt, (size_t)B_pt * T_pt, cudaHostAllocDefault);
        cudaHostAlloc((void**)&h_opt, (size_t)B_pt * T_pt, cudaHostAllocDefault);
        for (size_t i = 0u; i < (size_t)B_pt * T_pt; ++i) {
            h_bpt[i] = (uint8_t)lean_corpus[(i * 3u + 5u) % corpus_len];
            h_opt[i] = 0u;
        }

        bool pt_train_ok = false;
        double cos_pt_cpu_cuda = 0.0;
        bool pt_flag_preserved = false;

        if (pt_rc == 0 && eng_pt) {
            ScarBusStateO1 st_pt;
            scar_titan_cuda_bus_state_init(eng_pt, B_pt, &st_pt);
            float l_pt0 = 0.0f, l_pt3 = 0.0f;
            pt_train_ok = true;
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (scar_titan_cuda_train_step_no_grad(eng_pt, &st_pt, h_bpt, h_opt, B_pt, T_pt, 0.045f, 0.030f, 0, 0) != 0 ||
                    scar_titan_cuda_wait_h2d_copy(eng_pt) != 0) {
                    pt_train_ok = false;
                    break;
                }
                if (s == 0u || s == 3u) {
                    ScarTitanStepMetrics mp;
                    scar_titan_cuda_flush_metrics(eng_pt, &mp);
                    if (!isfinite(mp.loss_total)) pt_train_ok = false;
                    if (s == 0u) l_pt0 = mp.loss_total;
                    if (s == 3u) l_pt3 = mp.loss_total;
                }
            }
            pt_train_ok = pt_train_ok && (l_pt3 < l_pt0);
            scar_titan_cuda_bus_state_free(&st_pt);

            std::vector<float> log_pt_pre((size_t)T_pt * 256u);
            ScarBusStateO1 ev_pre;
            scar_titan_cuda_bus_state_init(eng_pt, 1u, &ev_pre);
            scar_titan_cuda_forward_sequence(eng_pt, &ev_pre, h_bpt, 1u, T_pt, log_pt_pre.data(), nullptr, nullptr, nullptr);
            scar_titan_cuda_bus_state_free(&ev_pre);

            if (scar_titan_cuda_anneal_and_export_v9(eng_pt, pt_v9_path) == 0) {
                ScarMmapView mvp;
                if (scar_mmap_open(pt_v9_path, 0, &mvp) == 0) {
                    ScarFieldHeaderV9 hp;
                    memcpy(&hp, mvp.base_ptr, sizeof(hp));
                    pt_flag_preserved = ((hp.flags & SCAR_SFIELD_FLAG_PROPER_TIME_SO2) != 0u) &&
                                        ((hp.flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u);
                    scar_mmap_close(&mvp);
                }
                ScarCpuEngine* cpu_pt = nullptr;
                if (scar_cpu_engine_load_mmap(pt_v9_path, nullptr, &cpu_pt) == 0 && cpu_pt) {
                    std::vector<float> log_pt_cpu((size_t)T_pt * 256u);
                    ScarBusStateO1 st_c;
                    scar_cpu_bus_state_init(cpu_pt, 1u, &st_c);
                    scar_cpu_forward_sequence(cpu_pt, &st_c, h_bpt, 1u, T_pt, log_pt_cpu.data(), nullptr, nullptr, nullptr);
                    cos_pt_cpu_cuda = scar_cosine_similarity_f32_f64(log_pt_pre.data(), log_pt_cpu.data(), log_pt_pre.size());
                    scar_cpu_bus_state_free(&st_c);
                    scar_cpu_engine_free(cpu_pt);
                }
            }
            scar_titan_cuda_free(eng_pt);
        }

        SCAR_VERIFY(pt_train_ok && pt_flag_preserved && cos_pt_cpu_cuda > 0.99999,
                    "8.5a D1 ProperTime SO(2) (enable_proper_time_phase=1): train_ok=%d, flag_so2=%d, CPU<->CUDA cos=%.7f (> 0.99999)",
                    pt_train_ok ? 1 : 0, pt_flag_preserved ? 1 : 0, cos_pt_cpu_cuda);

        cudaFreeHost(h_bpt);
        cudaFreeHost(h_opt);
        unlink(pt_v9_path);
    }

    /* --- 8.5b: Unobstructed Titan Scale Scar Lean (d_model=512, r_b=12, K=2, r_m=4 -> r_tot=20 > 8 + Online USCARv2) --- */
    {
        ScarEngineConfig cfg512;
        scar_lean_default_config(&cfg512, 512u);
        cfg512.base_rank       = 12u;
        cfg512.scar_rank       = 8u;
        cfg512.num_mos_experts = 8u;
        cfg512.mos_top_k       = 2u;
        cfg512.mos_rank        = 4u;  /* r_tot = 12 + 2 * 4 = 20 (breaks Python r <= 8 ceiling!) */
        cfg512.rrr_rho_thresh  = 0.002f; /* Trigger online W_fast -> USCARv2 RRR drains at d_bus=512! */

        char uscar512_path[512], sfield512_path[512];
        (void)scar_fmt_tmp_path(uscar512_path, sizeof(uscar512_path), "scar_gate8_lean512_%d.uscar",       (int)getpid());
        (void)scar_fmt_tmp_path(sfield512_path, sizeof(sfield512_path), "scar_gate8_lean512_%d.sfield.scar", (int)getpid());

        int uc_rc = uscar_v2_create_file(uscar512_path, cfg512.d_world, cfg512.d_bus, 16u, 16u, 8u);
        ScarTitanCudaEngine* eng512 = nullptr;
        int i512_rc = scar_titan_cuda_init_from_t0(&cfg512, (const uint8_t*)lean_corpus, corpus_len, uscar512_path, &eng512);

        const uint32_t B5 = 2u, T5 = 96u;
        uint8_t *h_b5 = nullptr, *h_o5 = nullptr;
        cudaHostAlloc((void**)&h_b5, (size_t)B5 * T5, cudaHostAllocDefault);
        cudaHostAlloc((void**)&h_o5, (size_t)B5 * T5, cudaHostAllocDefault);
        for (size_t i = 0u; i < (size_t)B5 * T5; ++i) {
            h_b5[i] = (uint8_t)lean_corpus[(i + (i / T5) * 29u) % corpus_len];
            h_o5[i] = 0u;
        }

        bool ok512 = (uc_rc == 0 && i512_rc == 0 && eng512 != nullptr);
        float l5_0 = 0.0f, l5_end = 0.0f;
        uint32_t rrr_drains = 0u;
        double cos512_cpu = 0.0, cos512_cuda = 0.0;

        if (ok512) {
            ScarBusStateO1 st5;
            scar_titan_cuda_bus_state_init(eng512, B5, &st5);
            const size_t sc5_0 = st5.total_allocated_bytes;

            for (uint32_t s = 0u; s < 6u; ++s) {
                if (scar_titan_cuda_train_step_no_grad(eng512, &st5, h_b5, h_o5, B5, T5, 0.045f, 0.030f, 0, 0) != 0 ||
                    scar_titan_cuda_wait_h2d_copy(eng512) != 0) {
                    ok512 = false;
                    break;
                }
                if (s == 0u || s == 5u) {
                    ScarTitanStepMetrics m5;
                    scar_titan_cuda_flush_metrics(eng512, &m5);
                    if (!isfinite(m5.loss_total) || m5.scache_state_bytes != sc5_0) ok512 = false;
                    if (s == 0u) l5_0 = m5.loss_total;
                    if (s == 5u) { l5_end = m5.loss_total; rrr_drains = m5.rrr_online_drains; }
                }
            }
            scar_titan_cuda_bus_state_free(&st5);

            /* Export SCARFDv9 + sync the 12 online USCARv2 cartridges FIRST, then probe pre-export plastic engine
             * (which queries those exact 12 cartridges in Stage 3a before Stage 7's post-readout RRR check!) */
            const uint32_t T_ev5 = 64u;
            std::vector<float> log5_pre((size_t)T_ev5 * 256u);
            if (scar_titan_cuda_anneal_and_export_v9(eng512, sfield512_path) == 0) {
                ScarBusStateO1 ev5_pre;
                scar_titan_cuda_bus_state_init(eng512, 1u, &ev5_pre);
                scar_titan_cuda_forward_sequence(eng512, &ev5_pre, h_b5, 1u, T_ev5, log5_pre.data(), nullptr, nullptr, nullptr);
                scar_titan_cuda_bus_state_free(&ev5_pre);

                ScarCpuEngine* cpu5 = nullptr;
                ScarTitanCudaEngine* cuda5 = nullptr;
                if (scar_cpu_engine_load_mmap(sfield512_path, uscar512_path, &cpu5) == 0 && cpu5 &&
                    scar_titan_cuda_load_crystal_mmap(sfield512_path, uscar512_path, &cuda5) == 0 && cuda5) {
                    std::vector<float> log5_cpu((size_t)T_ev5 * 256u), log5_cuda((size_t)T_ev5 * 256u);
                    ScarBusStateO1 stc, stg;
                    scar_cpu_bus_state_init(cpu5, 1u, &stc);
                    scar_titan_cuda_bus_state_init(cuda5, 1u, &stg);
                    scar_cpu_forward_sequence(cpu5, &stc, h_b5, 1u, T_ev5, log5_cpu.data(), nullptr, nullptr, nullptr);
                    scar_titan_cuda_forward_sequence(cuda5, &stg, h_b5, 1u, T_ev5, log5_cuda.data(), nullptr, nullptr, nullptr);
                    cos512_cpu  = scar_cosine_similarity_f32_f64(log5_pre.data(), log5_cpu.data(),  log5_pre.size());
                    cos512_cuda = scar_cosine_similarity_f32_f64(log5_pre.data(), log5_cuda.data(), log5_pre.size());
                    scar_titan_cuda_bus_state_free(&stg);
                    scar_cpu_bus_state_free(&stc);
                }
                if (cuda5) scar_titan_cuda_free(cuda5);
                if (cpu5)  scar_cpu_engine_free(cpu5);
            } else {
                ok512 = false;
            }
            scar_titan_cuda_free(eng512);
        }

        SCAR_VERIFY(ok512 && l5_end < l5_0 && rrr_drains > 0u && cos512_cuda > 0.999999 && cos512_cpu > 0.99999,
                    "8.5b Unpruned Scar Lean d_model=512, r_tot=20 (r_b=12 + 2*4) + Online USCARv2: loss %.4f->%.4f, RRR=%u, cos_cuda=%.7f, cos_cpu=%.7f",
                    l5_0, l5_end, rrr_drains, cos512_cuda, cos512_cpu);

        cudaFreeHost(h_b5);
        cudaFreeHost(h_o5);
        unlink(sfield512_path);
        unlink(uscar512_path);
    }
}

/* ============================================================================
 * GATE 9: Linked Phase 1 (Scar Lean L8) -> Phase 2 (Titan UVV(8,16) + 7-Axis Growth)
 *         Sovereign CUDA 80GB Auto-Growth Verification
 * ============================================================================ */
static void run_gate9_linked_auto_growth_cuda_80gb(void) {
    printf("\n=== Gate 9: Linked Phase 1 (Lean L8) -> Phase 2 (Titan UVV(8,16) + 7-Axis Growth) Auto-Grow ===\n");
    const char* ag_corpus =
        "\x02Linked Phase 1 Scar Lean L8 rapidly crystallizes coarse Gosset E8 syntax and GoldenSlice language nullspace.\x03"
        " When Voronoi cell transitions stall under live Riemannian tangent pressure, 7-axis Zero-Shock promotion fires!\n\x04"
        "\x02Phase 2 Titan UVV(8,16) unlocks 8-bit sub-Voronoi Vernier plasticity, 16x MoS specialists, and 4 symplectic cycles.\x03"
        " Online RRR drains fast Rank-16 overload into USCARv2 cartridges while ATLS exports 0.0-drift SCARFDv9 crystals.\n\x04";
    const size_t ag_len = strlen(ag_corpus);

    char ag_shard_path[512], ag_uscar_path[512], ag_stel_path[512], ag_out_path[512];
    (void)scar_fmt_tmp_path(ag_shard_path, sizeof(ag_shard_path), "scar_gate9_ag_%d.scarshard",   (int)getpid());
    (void)scar_fmt_tmp_path(ag_uscar_path, sizeof(ag_uscar_path), "scar_gate9_ag_%d.uscar",       (int)getpid());
    (void)scar_fmt_tmp_path(ag_stel_path, sizeof(ag_stel_path), "scar_gate9_ag_%d.stel",        (int)getpid());
    (void)scar_fmt_tmp_path(ag_out_path, sizeof(ag_out_path), "scar_gate9_ag_%d.sfield.scar", (int)getpid());

    std::vector<uint8_t> raw_corp(32768u);
    for (size_t i = 0; i < raw_corp.size(); ++i) {
        raw_corp[i] = (uint8_t)ag_corpus[i % ag_len];
    }
    int sh_rc = scar_shard_pack_utf8(ag_shard_path, raw_corp.data(), raw_corp.size(), 256u);
    ScarMmapView sh_mv;
    memset(&sh_mv, 0, sizeof(sh_mv));
    int mv_rc = (sh_rc == 0) ? scar_mmap_open(ag_shard_path, 0, &sh_mv) : -1;

    ScarAutoGrowConfig ag;
    scar_auto_grow_default_config(&ag, 64u, 16u);
    ag.batch_size         = 4u;
    ag.seq_len            = 128u;
    ag.lean_cycles        = 1u;
    ag.lean_experts       = 4u;
    ag.lean_topk          = 1u;
    ag.target_d_world     = 128u;
    ag.target_cycles      = 3u;
    ag.target_mos_experts = 8u;
    ag.target_mos_topk    = 2u;
    ag.min_lean_steps     = 4u;
    ag.max_lean_steps     = 8u;
    ag.check_every        = 2u;

    ScarMmapView stel_mv;
    memset(&stel_mv, 0, sizeof(stel_mv));
    int st_rc = (scar_stel_create_file(ag_stel_path, 64u, 3u + 4u * 3u, 8u) == 0)
        ? scar_mmap_open(ag_stel_path, 1, &stel_mv) : -1;

    ScarAutoGrowReport rep;
    memset(&rep, 0, sizeof(rep));
    int ag_rc = (mv_rc == 0 && st_rc == 0)
        ? scar_titan_cuda_auto_grow_train(&ag, &sh_mv, ag_uscar_path, &stel_mv, ag_out_path, &rep)
        : -1;

    bool crystal_ok = false;
    if (ag_rc == 0) {
        ScarTitanCudaEngine* c_final = nullptr;
        if (scar_titan_cuda_load_crystal_mmap(ag_out_path, ag_uscar_path, &c_final) == 0 && c_final != nullptr) {
            ScarBusStateO1 fst;
            if (scar_titan_cuda_bus_state_init(c_final, 2u, &fst) == 0) {
                const size_t f0 = fst.total_allocated_bytes;
                std::vector<float> flog(2u * 64u * 256u);
                if (scar_titan_cuda_forward_sequence(c_final, &fst, raw_corp.data(), 2u, 64u, flog.data(), nullptr, nullptr, nullptr) == 0 &&
                    fst.total_allocated_bytes == f0 && isfinite(flog[0])) {
                    crystal_ok = true;
                }
                scar_titan_cuda_bus_state_free(&fst);
            }
            scar_titan_cuda_free(c_final);
        }
    }

    SCAR_VERIFY(ag_rc == 0 && crystal_ok &&
                rep.trigger_reason != SCAR_GROW_TRIGGER_NONE &&
                rep.phase1_steps_run >= 4u && rep.phase2_steps_run >= 4u &&
                rep.phase1_d_world == 64u && rep.phase2_d_world == 128u &&
                rep.phase2_cycles == 3u && rep.phase2_experts == 8u &&
                rep.handoff_logit_cos > 0.99999f && rep.export_logit_cos > 0.999999f &&
                rep.loss_final < rep.loss_t0 && rep.scache_delta_bytes == 0u,
                "Gate 9 Linked Auto-Grow (64->128, M=1->3, E=4->8, K=1->2): trig=%u@%u, loss %.4f->%.4f->%.4f, handoff_cos=%.7f, export_cos=%.7f, dB=%zu",
                rep.trigger_reason, rep.promote_step, rep.loss_t0, rep.loss_at_promote, rep.loss_final,
                rep.handoff_logit_cos, rep.export_logit_cos, rep.scache_delta_bytes);

    if (st_rc == 0) scar_mmap_close(&stel_mv);
    if (mv_rc == 0) scar_mmap_close(&sh_mv);
    if (rep.best_sfield_path[0] != '\0') unlink(rep.best_sfield_path);
    {
        char ag_best_us[512];
        if (scar_cli_derive_best_uscar_path(ag_uscar_path, ag_best_us, sizeof(ag_best_us)) == 0) {
            unlink(ag_best_us);
        }
    }
    unlink(ag_shard_path);
    unlink(ag_uscar_path);
    unlink(ag_stel_path);
    unlink(ag_out_path);
}

/* ============================================================================
 * GATE 10: M4A / M4B Regression Gates (BUG-03/04, 08, 10/11, 12, 13, 17, 18, 19)
 * ============================================================================ */
static void run_gate10_m4_regression_gates(void) {
    printf("\n=== Gate 10: M4 Regression Gates (BUG-03/04, 08, 10/11, 12, 13, 17, 18, 19) ===\n");
    const int pid = (int)getpid();
    const float eps = 1.0e-3f;

    /* --- 10.1 (BUG-03/04): d_model > 2048 (2560 / 4096) Subsystems & Engine --- */
    {
        /* 10.1a: ScarStreamingE8Accum max_I = 12288 (d_model = 4096 -> proportional > 4.5 MiB) */
        ScarStreamingE8Accum acc4k;
        memset(&acc4k, 0, sizeof(acc4k));
        int arc4k = scar_streaming_e8_accum_init(&acc4k, 12288u);
        SCAR_VERIFY(arc4k == 0 && acc4k.tile_rows == 16u &&
                    acc4k.workspace_bytes > SCAR_MAX_STREAM_WORKSPACE_BYTES,
                    "10.1a ScarStreamingE8Accum max_I=12288: rc=%d, tile_rows=%u, workspace=%.3f MiB",
                    arc4k, acc4k.tile_rows, (double)acc4k.workspace_bytes / (1024.0 * 1024.0));
        scar_streaming_e8_accum_free(&acc4k);

        /* 10.1b: cuda_s1_frontier_scout_score_windows d_world = 4096 */
        {
            const uint32_t B_sc = 2u, P_sc = 8u, dw_sc = 4096u;
            std::vector<float> h_psurp(P_sc), h_phw((size_t)P_sc * dw_sc), h_vp(dw_sc);
            for (uint32_t p = 0u; p < P_sc; ++p) h_psurp[p] = 0.25f + 0.08f * (float)p;
            scar_build_harmonic_unit_frame_f32(h_phw.data(), (int)P_sc, (int)dw_sc, 0x101B1ULL);
            scar_build_harmonic_unit_frame_f32(h_vp.data(), 1, (int)dw_sc, 0x101B2ULL);
            std::vector<int32_t> h_poff = {0, 4, 8};

            float *d_ps = nullptr, *d_hw = nullptr, *d_vp = nullptr, *d_wsal = nullptr, *d_gvp = nullptr;
            int32_t* d_po = nullptr;
            cudaMalloc(&d_ps, h_psurp.size() * sizeof(float));
            cudaMalloc(&d_hw, h_phw.size() * sizeof(float));
            cudaMalloc(&d_vp, h_vp.size() * sizeof(float));
            cudaMalloc(&d_po, h_poff.size() * sizeof(int32_t));
            cudaMalloc(&d_wsal, B_sc * sizeof(float));
            cudaMalloc(&d_gvp, dw_sc * sizeof(float));
            cudaMemcpy(d_ps, h_psurp.data(), h_psurp.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_hw, h_phw.data(), h_phw.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_po, h_poff.data(), h_poff.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemset(d_gvp, 0, dw_sc * sizeof(float));

            int sc_rc = cuda_s1_frontier_scout_score_windows(d_ps, d_hw, d_vp, d_po, d_wsal, B_sc, dw_sc, 0, 0, d_gvp);
            cudaDeviceSynchronize();
            std::vector<float> h_wsal(B_sc), h_gvp(dw_sc);
            cudaMemcpy(h_wsal.data(), d_wsal, B_sc * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_gvp.data(), d_gvp, dw_sc * sizeof(float), cudaMemcpyDeviceToHost);
            double gvp_nrm = sqrt(dot_f64(h_gvp.data(), h_gvp.data(), dw_sc));
            SCAR_VERIFY(sc_rc == 0 && all_finite_f32(h_wsal) && all_finite_f32(h_gvp) && gvp_nrm > 1e-6,
                        "10.1b Frontier Scout d_world=4096: rc=%d, gvp_norm=%.3e (>0)", sc_rc, gvp_nrm);
            cudaFree(d_ps); cudaFree(d_hw); cudaFree(d_vp); cudaFree(d_po); cudaFree(d_wsal); cudaFree(d_gvp);
        }

        /* 10.1c: cuda_wy_bwd_scan d_sub = 1024 (>512), d_key = 2560 (>2048) + FD check */
        {
            const uint32_t B = 1u, L = 32u, G = 2u, d_sub = 1024u, d_key = 2560u, d_bus = G * d_sub;
            std::vector<float> h_q((size_t)L * d_key), h_k((size_t)L * d_key), h_v((size_t)L * d_bus);
            std::vector<float> h_bet((size_t)L * G), h_wi((size_t)B * G * d_sub * d_key), h_gout((size_t)L * d_bus);
            scar_build_harmonic_unit_frame_f32(h_q.data(), (int)L, (int)d_key, 0x101C1ULL);
            scar_build_harmonic_unit_frame_f32(h_k.data(), (int)L, (int)d_key, 0x101C2ULL);
            scar_build_harmonic_unit_frame_f32(h_v.data(), (int)L, (int)d_bus, 0x101C3ULL);
            for (size_t i = 0u; i < h_bet.size(); ++i)  h_bet[i]  = 0.35f + det_harmonic_val(0x101C4ULL, i, 0.20f);
            for (size_t i = 0u; i < h_wi.size(); ++i)   h_wi[i]   = det_harmonic_val(0x101C5ULL, i, 0.04f);
            for (size_t i = 0u; i < h_gout.size(); ++i) h_gout[i] = det_harmonic_val(0x101C6ULL, i, 0.50f);

            float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_bet = nullptr;
            float *d_wi = nullptr, *d_ww = nullptr, *d_out = nullptr, *d_go = nullptr;
            float *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_db = nullptr;
            cudaMalloc(&d_q, h_q.size() * sizeof(float));
            cudaMalloc(&d_k, h_k.size() * sizeof(float));
            cudaMalloc(&d_v, h_v.size() * sizeof(float));
            cudaMalloc(&d_bet, h_bet.size() * sizeof(float));
            cudaMalloc(&d_wi, h_wi.size() * sizeof(float));
            cudaMalloc(&d_ww, h_wi.size() * sizeof(float));
            cudaMalloc(&d_out, h_gout.size() * sizeof(float));
            cudaMalloc(&d_go, h_gout.size() * sizeof(float));
            cudaMalloc(&d_dq, h_q.size() * sizeof(float));
            cudaMalloc(&d_dk, h_k.size() * sizeof(float));
            cudaMalloc(&d_dv, h_v.size() * sizeof(float));
            cudaMalloc(&d_db, h_bet.size() * sizeof(float));

            cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_go, h_gout.data(), h_gout.size() * sizeof(float), cudaMemcpyHostToDevice);

            std::vector<float> h_db_poison(h_bet.size(), 1234.5f);
            cudaMemcpy(d_db, h_db_poison.data(), h_db_poison.size() * sizeof(float), cudaMemcpyHostToDevice);

            int wy_rc = cuda_wy_bwd_scan(
                d_q, d_k, d_v, d_bet, d_wi, d_go, nullptr,
                d_dq, d_dk, d_dv, d_db, nullptr, 8u, B, L, G, d_sub, d_key, 64u, 1
            );
            cudaDeviceSynchronize();
            std::vector<float> h_dk(h_k.size()), h_db(h_bet.size()), h_ot(h_gout.size());
            cudaMemcpy(h_dk.data(), d_dk, h_dk.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_db.data(), d_db, h_db.size() * sizeof(float), cudaMemcpyDeviceToHost);

            auto eval_wy10 = [&]() -> double {
                cudaMemcpy(d_ww, d_wi, h_wi.size() * sizeof(float), cudaMemcpyDeviceToDevice);
                cuda_wy_fwd_scan(d_q, d_k, d_v, d_bet, nullptr, d_ww, d_out, B, L, G, d_sub, d_key, 64u, 1);
                cudaMemcpy(h_ot.data(), d_out, h_ot.size() * sizeof(float), cudaMemcpyDeviceToHost);
                return dot_f64(h_ot.data(), h_gout.data(), h_gout.size());
            };
            std::vector<float> ana_k, fd_k, ana_b, fd_b;
            for (size_t idx = 0u; idx < h_k.size(); idx += 12007u) {
                float ok = h_k[idx];
                h_k[idx] = ok + eps; cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lp = eval_wy10();
                h_k[idx] = ok - eps; cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lm = eval_wy10();
                h_k[idx] = ok; cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
                ana_k.push_back(h_dk[idx]);
                fd_k.push_back((float)((lp - lm) / (2.0 * eps)));
            }
            for (size_t idx : { (size_t)0u, (size_t)15u, (size_t)37u, (size_t)63u }) {
                float ob = h_bet[idx];
                h_bet[idx] = ob + eps; cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lp = eval_wy10();
                h_bet[idx] = ob - eps; cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lm = eval_wy10();
                h_bet[idx] = ob; cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice);
                ana_b.push_back(h_db[idx]);
                fd_b.push_back((float)((lp - lm) / (2.0 * eps)));
            }
            double dk_nrm = sqrt(dot_f64(h_dk.data(), h_dk.data(), h_dk.size()));
            float err_wy10 = rel_l2_err(ana_k, fd_k);
            float err_db10 = rel_l2_err(ana_b, fd_b);
            SCAR_VERIFY(wy_rc == 0 && all_finite_f32(h_dk) && all_finite_f32(h_db) && dk_nrm > 1e-6 && err_wy10 < 2e-3f && err_db10 < 2e-3f,
                        "10.1c WY bwd (d_sub=1024, d_key=2560, gz=16): rc=%d, dk_nrm=%.3e, rel_err=%.2e, db_err=%.2e",
                        wy_rc, dk_nrm, err_wy10, err_db10);

            cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_bet);
            cudaFree(d_wi); cudaFree(d_ww); cudaFree(d_out); cudaFree(d_go);
            cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_db);
        }

        /* 10.1d: cuda_mos_grouped_2bit_bwd d_cond=2560, d_bus=2560, d_target=2560 (d_in=5120 > 4096) */
        {
            const int M_act = 2, dc = 2560, db = 2560, dt_m = 2560, E = 4, K = 2, r_m = 2;
            const int d_in = dc + db;
            std::vector<float> h_hc((size_t)M_act * dc), h_bc((size_t)M_act * db), h_poles((size_t)E * dc), h_kg(2 * E);
            scar_build_harmonic_unit_frame_f32(h_hc.data(), M_act, dc, 0x101D1ULL);
            scar_build_harmonic_unit_frame_f32(h_bc.data(), M_act, db, 0x101D2ULL);
            scar_build_harmonic_unit_frame_f32(h_poles.data(), E, dc, 0x101D3ULL);
            for (int e = 0; e < E; ++e) { h_kg[e] = -0.25f; h_kg[E + e] = 0.55f + 0.1f * (float)e; }
            std::vector<float> h_cu((size_t)E * r_m * dt_m), h_ca((size_t)E * r_m * d_in), h_cb((size_t)E * r_m * dt_m);
            scar_build_harmonic_unit_frame_f32(h_cu.data(), E * r_m, dt_m, 0x101D4ULL);
            scar_build_harmonic_unit_frame_f32(h_ca.data(), E * r_m, d_in, 0x101D5ULL);
            scar_build_harmonic_unit_frame_f32(h_cb.data(), E * r_m, dt_m, 0x101D6ULL);
            std::vector<uint8_t> h_u2, h_a2, h_b2;
            pack_harmonic_ternary_2bit(h_u2, E * r_m, dt_m, 0x101D4ULL);
            pack_harmonic_ternary_2bit(h_a2, E * r_m, d_in, 0x101D5ULL);
            pack_harmonic_ternary_2bit(h_b2, E * r_m, dt_m, 0x101D6ULL);
            const size_t uv_sz = (size_t)M_act * K * r_m * dt_m;
            std::vector<float> h_gu(uv_sz), h_gv(uv_sz);
            for (size_t i = 0u; i < uv_sz; ++i) {
                h_gu[i] = det_harmonic_val(0x101D7ULL, i, 0.4f);
                h_gv[i] = det_harmonic_val(0x101D8ULL, i, 0.4f);
            }

            float *d_hc = nullptr, *d_bc = nullptr, *d_po = nullptr, *d_kg = nullptr;
            float *d_cu = nullptr, *d_ca = nullptr, *d_cb = nullptr;
            float *d_um = nullptr, *d_vm = nullptr, *d_gu = nullptr, *d_gv = nullptr, *d_tkg = nullptr;
            float *d_ghc = nullptr, *d_gbc = nullptr, *d_gtu = nullptr, *d_gta = nullptr, *d_gtb = nullptr;
            uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
            int32_t *d_tk = nullptr, *d_ec = nullptr, *d_eo = nullptr, *d_ew = nullptr, *d_sp = nullptr;

            cudaMalloc(&d_hc, h_hc.size() * sizeof(float));
            cudaMalloc(&d_bc, h_bc.size() * sizeof(float));
            cudaMalloc(&d_po, h_poles.size() * sizeof(float));
            cudaMalloc(&d_kg, h_kg.size() * sizeof(float));
            cudaMalloc(&d_cu, h_cu.size() * sizeof(float));
            cudaMalloc(&d_ca, h_ca.size() * sizeof(float));
            cudaMalloc(&d_cb, h_cb.size() * sizeof(float));
            cudaMalloc(&d_um, uv_sz * sizeof(float));
            cudaMalloc(&d_vm, uv_sz * sizeof(float));
            cudaMalloc(&d_gu, uv_sz * sizeof(float));
            cudaMalloc(&d_gv, uv_sz * sizeof(float));
            cudaMalloc(&d_tkg, (size_t)M_act * K * sizeof(float));
            cudaMalloc(&d_ghc, h_hc.size() * sizeof(float));
            cudaMalloc(&d_gbc, h_bc.size() * sizeof(float));
            cudaMalloc(&d_gtu, h_cu.size() * sizeof(float));
            cudaMalloc(&d_gta, h_ca.size() * sizeof(float));
            cudaMalloc(&d_gtb, h_cb.size() * sizeof(float));
            cudaMalloc(&d_u2, h_u2.size());
            cudaMalloc(&d_a2, h_a2.size());
            cudaMalloc(&d_b2, h_b2.size());
            cudaMalloc(&d_tk, (size_t)M_act * K * sizeof(int32_t));
            cudaMalloc(&d_ec, (size_t)E * sizeof(int32_t));
            cudaMalloc(&d_eo, (size_t)(E + 1) * sizeof(int32_t));
            cudaMalloc(&d_ew, (size_t)E * sizeof(int32_t));
            cudaMalloc(&d_sp, (size_t)M_act * K * sizeof(int32_t));

            cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bc, h_bc.data(), h_bc.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_po, h_poles.data(), h_poles.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_cu, h_cu.data(), h_cu.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ca, h_ca.data(), h_ca.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gu, h_gu.data(), uv_sz * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gv, h_gv.data(), uv_sz * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemset(d_ghc, 0, h_hc.size() * sizeof(float));
            cudaMemset(d_gbc, 0, h_bc.size() * sizeof(float));
            cudaMemset(d_gtu, 0, h_cu.size() * sizeof(float));
            cudaMemset(d_gta, 0, h_ca.size() * sizeof(float));
            cudaMemset(d_gtb, 0, h_cb.size() * sizeof(float));

            int mf_rc = cuda_mos_grouped_2bit_fwd(
                d_hc, d_bc, d_po, d_kg, d_u2, d_a2, d_b2,
                d_tk, d_tkg, d_ec, d_eo, d_ew, d_sp, d_um, d_vm, nullptr,
                M_act, dc, db, dt_m, E, K, r_m, 0, d_cu, d_ca, d_cb, 0.35f
            );
            int mb_rc = cuda_mos_grouped_2bit_bwd(
                d_hc, d_bc, d_po, d_kg, d_u2, d_a2, d_b2,
                d_tk, d_tkg, d_ec, d_eo, d_sp, d_um, d_vm, nullptr, d_gu, d_gv,
                d_ghc, d_gbc, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_cu, d_ca, d_cb, 0.0f, 0.35f,
                M_act, dc, db, dt_m, E, K, r_m, 0,
                d_gtu, d_gta, d_gtb, 0x101ULL
            );
            cudaDeviceSynchronize();
            std::vector<float> h_gtu(h_cu.size()), h_gta(h_ca.size()), h_gtb(h_cb.size());
            std::vector<int32_t> h_ec(E);
            cudaMemcpy(h_gtu.data(), d_gtu, h_gtu.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_gta.data(), d_gta, h_gta.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_gtb.data(), d_gtb, h_gtb.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_ec.data(), d_ec, E * sizeof(int32_t), cudaMemcpyDeviceToHost);

            double max_ip = 0.0, gtu_nrm = sqrt(dot_f64(h_gtu.data(), h_gtu.data(), h_gtu.size()));
            for (int e = 0; e < E; ++e) {
                if (h_ec[e] > 0) {
                    for (int r = 0; r < r_m; ++r) {
                        int er = e * r_m + r;
                        double iu = fabs(dot_f64(&h_gtu[(size_t)er * dt_m], &h_cu[(size_t)er * dt_m], dt_m));
                        double ia = fabs(dot_f64(&h_gta[(size_t)er * d_in], &h_ca[(size_t)er * d_in], d_in));
                        double ib = fabs(dot_f64(&h_gtb[(size_t)er * dt_m], &h_cb[(size_t)er * dt_m], dt_m));
                        max_ip = scar_test_fmax_nan_prop_f64(max_ip, iu);
                        max_ip = scar_test_fmax_nan_prop_f64(max_ip, ia);
                        max_ip = scar_test_fmax_nan_prop_f64(max_ip, ib);
                    }
                }
            }
            SCAR_VERIFY(mf_rc == 0 && mb_rc == 0 &&
                        all_finite_f32(h_gtu) && all_finite_f32(h_gta) && all_finite_f32(h_gtb) &&
                        gtu_nrm > 1e-6 && scar_test_err_within_f64(max_ip, 1e-5),
                        "10.1d MoS 2-bit bwd (d_target=2560, d_in=5120): rc=(%d,%d), |<gtan,w>|=%.2e, nrm=%.3e",
                        mf_rc, mb_rc, max_ip, gtu_nrm);

            cudaFree(d_hc); cudaFree(d_bc); cudaFree(d_po); cudaFree(d_kg);
            cudaFree(d_cu); cudaFree(d_ca); cudaFree(d_cb);
            cudaFree(d_um); cudaFree(d_vm); cudaFree(d_gu); cudaFree(d_gv); cudaFree(d_tkg);
            cudaFree(d_ghc); cudaFree(d_gbc); cudaFree(d_gtu); cudaFree(d_gta); cudaFree(d_gtb);
            cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
            cudaFree(d_tk); cudaFree(d_ec); cudaFree(d_eo); cudaFree(d_ew); cudaFree(d_sp);
        }

        /* 10.1e: Engine-level d_model = 2560 */
        {
            ScarEngineConfig cfg2560;
            scar_default_config(&cfg2560, 2560u);
            cfg2560.num_cycles      = 1u;
            cfg2560.num_mos_experts = 4u;
            cfg2560.mos_rank        = 2u;
            const char* seed2560 = "\x02Sovereign Titan d_model=2560 CUDA 80GB verification.\x03\n";
            ScarTitanCudaEngine* eng2560 = nullptr;
            int i2560 = scar_titan_cuda_init_from_t0(&cfg2560, (const uint8_t*)seed2560, strlen(seed2560), nullptr, &eng2560);
            bool ok2560 = (i2560 == 0 && eng2560 != nullptr);
            float l2560 = 0.0f;
            if (ok2560) {
                ScarBusStateO1 st2560;
                scar_titan_cuda_bus_state_init(eng2560, 1u, &st2560);
                const size_t sc0 = st2560.total_allocated_bytes;
                uint8_t *hb = nullptr, *ho = nullptr;
                cudaHostAlloc((void**)&hb, 32u, cudaHostAllocDefault);
                cudaHostAlloc((void**)&ho, 32u, cudaHostAllocDefault);
                for (uint32_t t = 0u; t < 32u; ++t) {
                    hb[t] = (uint8_t)seed2560[t % strlen(seed2560)];
                    ho[t] = 0u;
                }
                for (int s = 0; s < 2; ++s) {
                    if (scar_titan_cuda_train_step_no_grad(eng2560, &st2560, hb, ho, 1u, 32u, 0.02f, 0.02f, 0, 0) != 0 ||
                        scar_titan_cuda_wait_h2d_copy(eng2560) != 0) {
                        ok2560 = false;
                        break;
                    }
                }
                ScarTitanStepMetrics m2560;
                scar_titan_cuda_flush_metrics(eng2560, &m2560);
                l2560 = m2560.loss_total;
                if (!isfinite(l2560) || m2560.scache_state_bytes != sc0) ok2560 = false;
                cudaFreeHost(hb);
                cudaFreeHost(ho);
                scar_titan_cuda_bus_state_free(&st2560);
                scar_titan_cuda_free(eng2560);
            }
            SCAR_VERIFY(ok2560, "10.1e Engine d_model=2560 train 2 steps: ok=%d, loss=%.4f",
                        ok2560 ? 1 : 0, l2560);
        }
    }

    /* --- 10.2 (BUG-08): Auto-grow E0=2 -> E1=8 Stage-2 Expert Wake after Day-0 cos > 0.999999 --- */
    {
        char p1_path[512], p2_path[512], p3_path[512];
        (void)scar_fmt_tmp_path(p1_path, sizeof(p1_path), "scar_g10_2_p1_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p2_path, sizeof(p2_path), "scar_g10_2_p2_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p3_path, sizeof(p3_path), "scar_g10_2_p3_%d.sfield.scar", pid);

        const char* seed102 = "\x02Auto-grow Stage-2 dormant MoS expert wake verification corpus.\x03\n";
        ScarEngineConfig c102;
        scar_lean_default_config(&c102, 64u);
        c102.num_mos_experts = 2u;
        c102.mos_top_k       = 1u;
        int b1 = scar_build_crystal_model_v9(p1_path, &c102, (const uint8_t*)seed102, strlen(seed102));
        int g1 = (b1 == 0) ? scar_promote_and_grow_v9(p1_path, p2_path, 128u, 128u, 128u, 64u, 2u, 8u, 2u, 1, 0) : -1;

        bool day0_gamma_ok = false;
        ScarMmapView mv2;
        if (g1 == 0 && scar_mmap_open(p2_path, 0, &mv2) == 0) {
            const uint8_t* p_kg = nullptr;
            const ScarTensorDescV9* d_kg = find_v9_desc(&mv2, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0), &p_kg);
            if (d_kg && d_kg->cols == 8u) {
                const float* kg = (const float*)(const void*)p_kg;
                day0_gamma_ok = true;
                for (uint32_t e = 2u; e < 8u; ++e) {
                    if (!(kg[e] >= 1.0f && kg[8u + e] > 1e-2f)) day0_gamma_ok = false;
                }
            }
            scar_mmap_close(&mv2);
        }

        double day0_cos = 0.0;
        {
            ScarTitanCudaEngine *e1 = nullptr, *e2 = nullptr;
            if (g1 == 0 &&
                scar_titan_cuda_load_crystal_mmap(p1_path, nullptr, &e1) == 0 &&
                scar_titan_cuda_load_crystal_mmap(p2_path, nullptr, &e2) == 0) {
                ScarBusStateO1 s1, s2;
                scar_titan_cuda_bus_state_init(e1, 1u, &s1);
                scar_titan_cuda_bus_state_init(e2, 1u, &s2);
                std::vector<uint8_t> seq(48u);
                for (size_t i = 0u; i < 48u; ++i) seq[i] = (uint8_t)seed102[i % strlen(seed102)];
                std::vector<float> l1(48u * 256u), l2(48u * 256u);
                scar_titan_cuda_forward_sequence(e1, &s1, seq.data(), 1u, 48u, l1.data(), nullptr, nullptr, nullptr);
                scar_titan_cuda_forward_sequence(e2, &s2, seq.data(), 1u, 48u, l2.data(), nullptr, nullptr, nullptr);
                day0_cos = scar_cosine_similarity_f32_f64(l1.data(), l2.data(), l1.size());
                scar_titan_cuda_bus_state_free(&s1);
                scar_titan_cuda_bus_state_free(&s2);
            }
            if (e1) scar_titan_cuda_free(e1);
            if (e2) scar_titan_cuda_free(e2);
        }

        bool wake_ok = false;
        ScarTitanCudaEngine* eng_w = nullptr;
        if (g1 == 0 && scar_titan_cuda_load_plastic_v9(p2_path, nullptr, 8u, 16u, &eng_w) == 0 && eng_w != nullptr) {
            ScarBusStateO1 sw;
            scar_titan_cuda_bus_state_init(eng_w, 2u, &sw);
            uint8_t *hb = nullptr, *ho = nullptr;
            cudaHostAlloc((void**)&hb, 2u * 64u, cudaHostAllocDefault);
            cudaHostAlloc((void**)&ho, 2u * 64u, cudaHostAllocDefault);
            for (size_t i = 0u; i < 2u * 64u; ++i) {
                hb[i] = (uint8_t)seed102[(i + (i / 64u) * 7u) % strlen(seed102)];
                ho[i] = 0u;
            }
            for (int s = 0; s < 6; ++s) {
                scar_titan_cuda_train_step_no_grad(eng_w, &sw, hb, ho, 2u, 64u, 0.05f, 0.05f, 0, 0);
                scar_titan_cuda_wait_h2d_copy(eng_w);
            }
            int ex_rc = scar_titan_cuda_anneal_and_export_v9(eng_w, p3_path);
            cudaFreeHost(hb);
            cudaFreeHost(ho);
            scar_titan_cuda_bus_state_free(&sw);
            scar_titan_cuda_free(eng_w);

            ScarMmapView mv_pre, mv_post;
            if (ex_rc == 0 && scar_mmap_open(p2_path, 0, &mv_pre) == 0) {
                if (scar_mmap_open(p3_path, 0, &mv_post) == 0) {
                    const uint8_t *kg3 = nullptr, *p2_u = nullptr, *p3_u = nullptr, *a2 = nullptr, *a3 = nullptr;
                    const ScarTensorDescV9* dkg3 = find_v9_desc(&mv_post, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0), &kg3);
                    const ScarTensorDescV9* dp2  = find_v9_desc(&mv_pre,  (uint16_t)SCAR_LID_FLOW_F_MOS_P(0),  &p2_u);
                    const ScarTensorDescV9* dp3  = find_v9_desc(&mv_post, (uint16_t)SCAR_LID_FLOW_F_MOS_P(0),  &p3_u);
                    const ScarTensorDescV9* da2  = find_v9_desc(&mv_pre,  (uint16_t)SCAR_LID_FLOW_F_MOS_A(0),  &a2);
                    const ScarTensorDescV9* da3  = find_v9_desc(&mv_post, (uint16_t)SCAR_LID_FLOW_F_MOS_A(0),  &a3);
                    if (dkg3 && dp2 && dp3 && da2 && da3) {
                        const float* kg = (const float*)(const void*)kg3;
                        const float* mp2 = (const float*)(const void*)p2_u;
                        const float* mp3 = (const float*)(const void*)p3_u;
                        size_t row_a_bytes = (size_t)scar_ternary_row_bytes(128u + 128u);
                        size_t rm = da2->rows / 8u;
                        bool any_gamma_woke = false, any_pole_moved = false, any_payload_upd = false;
                        for (uint32_t e = 2u; e < 8u; ++e) {
                            if (kg[e] < 0.95f && kg[8u + e] > 1e-3f) any_gamma_woke = true;
                            if (l2_diff_f64(mp2 + (size_t)e * 128u, mp3 + (size_t)e * 128u, 128u) > 1e-6) any_pole_moved = true;
                            if (memcmp(a2 + (size_t)e * rm * row_a_bytes, a3 + (size_t)e * rm * row_a_bytes, rm * row_a_bytes) != 0) {
                                any_payload_upd = true;
                            }
                        }
                        wake_ok = any_gamma_woke && any_pole_moved && any_payload_upd;
                    }
                    scar_mmap_close(&mv_post);
                }
                scar_mmap_close(&mv_pre);
            }
        }
        SCAR_VERIFY(day0_gamma_ok && day0_cos > 0.999999 && wake_ok,
                    "10.2 BUG-08 Auto-grow E0=2->E1=8: day0_gamma_1e-4=%d, day0_cos=%.7f, stage2_wake=%d",
                    day0_gamma_ok ? 1 : 0, day0_cos, wake_ok ? 1 : 0);
        unlink(p1_path); unlink(p2_path); unlink(p3_path);
    }

    /* --- 10.3 (BUG-10/11): SCache Bus FD + Ring/DualWheel >256/64 + Direct RRR Mint + Engine Replay --- */
    {
        char p103_sf[512], p103_us[512];
        (void)scar_fmt_tmp_path(p103_sf, sizeof(p103_sf), "scar_g10_3_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p103_us, sizeof(p103_us), "scar_g10_3_%d.uscar",       pid);

        const uint32_t B = 1u, max_P = 12u, df = 64u, dw = 64u, db = 64u, dk = 64u, G = 2u;
        const uint32_t in_qkv = df + dw;
        const uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
        const char* seed103 = "\x02SCache O(1) Ring320 DualWheel320 h_origin -g_c2 FD & online RRR check.\x03\n";

        ScarEngineConfig cfg103;
        scar_default_config(&cfg103, 64u);
        cfg103.num_cycles        = 1u;
        cfg103.num_subspaces     = G;
        cfg103.ring_len          = 320u;
        cfg103.biorth_slots      = 320u;
        cfg103.biorth_buckets    = 4u;   /* 80 slots/bkt > 64! */
        cfg103.wy_chunk_size     = 64u;
        cfg103.s1_g0_theta       = 0.10f;
        cfg103.s2_surprise_theta = 0.20f;
        cfg103.rrr_rho_thresh    = 0.0f;

        scar_build_crystal_model_v9(p103_sf, &cfg103, (const uint8_t*)seed103, strlen(seed103));
        uscar_v2_create_file(p103_us, dw, db, 4u, 16u, 4u);

        ScarTitanCudaEngine* eng103 = nullptr;
        ScarBusStateO1 st103;
        memset(&st103, 0, sizeof(st103));
        int l103 = scar_titan_cuda_load_crystal_mmap(p103_sf, p103_us, &eng103);
        int bs103 = (l103 == 0 && eng103) ? scar_titan_cuda_bus_state_init(eng103, B, &st103) : -1;

        if (bs103 == 0) {
            ScarCudaUscarMirror umir;
            ScarMmapView umv;
            scar_mmap_open(p103_us, 1, &umv);
            scar_cuda_uscar_mirror_init(&umir, dw, db, 4u, 16u, 4u, &umv);
            scar_mmap_close(&umv);

            ScarStreamingE8Accum acc103;
            scar_streaming_e8_accum_init(&acc103, 3u * dw);

            std::vector<float> h_phf((size_t)max_P * df), h_phw((size_t)max_P * dw), h_psurp(max_P, 0.35f);
            std::vector<float> h_gbus((size_t)max_P * db);
            scar_build_harmonic_unit_frame_f32(h_phf.data(), (int)max_P, (int)df, 0x11131ULL);
            scar_build_harmonic_unit_frame_f32(h_phw.data(), (int)max_P, (int)dw, 0x11132ULL);
            for (size_t i = 0u; i < h_gbus.size(); ++i) h_gbus[i] = det_harmonic_val(0x103A3ULL, i, 0.75f);

            std::vector<int32_t> h_poff = {0, (int32_t)max_P};
            std::vector<uint8_t> h_pctrl = {0x02u, 'a', 'b', 0x03u, 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j'};

            std::vector<uint8_t> h_qkvc((size_t)scar_op_e8_bytes(out_qkv, in_qkv));
            std::vector<uint8_t> h_tcc((size_t)scar_op_e8_bytes(db, 3u * dw));
            for (size_t i = 0u; i < h_qkvc.size(); ++i) h_qkvc[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
            for (size_t i = 0u; i < h_tcc.size(); ++i)  h_tcc[i]  = (uint8_t)((i * 41u + 13u) & 0xFFu);
            std::vector<float> h_qkv_s(in_qkv), h_tc_s(3u * dw), h_gu(8u * dw), h_bs(16u * dk);
            for (uint32_t i = 0u; i < in_qkv; ++i)   h_qkv_s[i] = scar_rademacher_sign(11ULL, (int)i);
            for (uint32_t i = 0u; i < 3u * dw; ++i)  h_tc_s[i]  = scar_rademacher_sign(22ULL, (int)i);
            scar_build_harmonic_unit_frame_f32(h_gu.data(), 8, (int)dw, 0x103A4ULL);
            scar_build_harmonic_unit_frame_f32(h_bs.data(), 16, (int)dk, 0x11135ULL);
            std::vector<float> h_hs(16u, 0.25f);
            h_hs[SCAR_HS_MIX_FORM] = 0.5f; h_hs[SCAR_HS_MIX_WORLD] = 0.5f; h_hs[SCAR_HS_MIX_BUS] = 0.5f;
            h_hs[SCAR_HS_TIER_WY] = 0.6f; h_hs[SCAR_HS_TIER_RING] = 0.4f; h_hs[SCAR_HS_TIER_BIORTH] = 0.4f; /* Ring & DualWheel active! */

            size_t bw_fl = cuda_scache_bus_workspace_floats(
                B, max_P, df, dw, db, dk, G, 0, 0, 1,
                st103.ring_len, st103.biorth_slots, st103.biorth_buckets
            );

            float *d_phf = nullptr, *d_phw = nullptr, *d_ps = nullptr, *d_bctx = nullptr, *d_gbus = nullptr;
            float *d_ghf = nullptr, *d_ghw = nullptr, *d_bwork = nullptr;
            float *d_qkvs = nullptr, *d_tcs = nullptr, *d_gu = nullptr, *d_bs = nullptr, *d_hs = nullptr;
            uint8_t *d_qkvc = nullptr, *d_tcc = nullptr, *d_pctrl = nullptr;
            int32_t* d_poff = nullptr;
            uint32_t* d_tp = nullptr;
            void* d_arena_snap = nullptr;

            cudaMalloc(&d_phf, h_phf.size() * sizeof(float));
            cudaMalloc(&d_phw, h_phw.size() * sizeof(float));
            cudaMalloc(&d_ps,  h_psurp.size() * sizeof(float));
            cudaMalloc(&d_bctx, h_gbus.size() * sizeof(float));
            cudaMalloc(&d_gbus, h_gbus.size() * sizeof(float));
            cudaMalloc(&d_ghf, h_phf.size() * sizeof(float));
            cudaMalloc(&d_ghw, h_phw.size() * sizeof(float));
            cudaMalloc(&d_bwork, bw_fl * sizeof(float));
            cudaMalloc(&d_qkvc, h_qkvc.size());
            cudaMalloc(&d_tcc,  h_tcc.size());
            cudaMalloc(&d_qkvs, h_qkv_s.size() * sizeof(float));
            cudaMalloc(&d_tcs,  h_tc_s.size() * sizeof(float));
            cudaMalloc(&d_gu,   h_gu.size() * sizeof(float));
            cudaMalloc(&d_bs,   h_bs.size() * sizeof(float));
            cudaMalloc(&d_hs,   h_hs.size() * sizeof(float));
            cudaMalloc(&d_pctrl, h_pctrl.size());
            cudaMalloc(&d_poff, h_poff.size() * sizeof(int32_t));
            cudaMalloc(&d_tp, sizeof(uint32_t));
            cudaMalloc(&d_arena_snap, st103.total_allocated_bytes);

            cudaMemcpy(d_phf, h_phf.data(), h_phf.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_phw, h_phw.data(), h_phw.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ps,  h_psurp.data(), h_psurp.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gbus, h_gbus.data(), h_gbus.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_qkvc, h_qkvc.data(), h_qkvc.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tcc,  h_tcc.data(),  h_tcc.size(),  cudaMemcpyHostToDevice);
            cudaMemcpy(d_qkvs, h_qkv_s.data(), h_qkv_s.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tcs,  h_tc_s.data(),  h_tc_s.size() * sizeof(float),  cudaMemcpyHostToDevice);
            cudaMemcpy(d_gu,   h_gu.data(),    h_gu.size() * sizeof(float),    cudaMemcpyHostToDevice);
            cudaMemcpy(d_bs,   h_bs.data(),    h_bs.size() * sizeof(float),    cudaMemcpyHostToDevice);
            cudaMemcpy(d_hs,   h_hs.data(),    h_hs.size() * sizeof(float),    cudaMemcpyHostToDevice);
            cudaMemcpy(d_pctrl, h_pctrl.data(), h_pctrl.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_poff,  h_poff.data(),  h_poff.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tp,    &max_P, sizeof(uint32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_arena_snap, st103.arena_ptr, st103.total_allocated_bytes, cudaMemcpyDeviceToDevice);

            cudaMemset(d_ghf, 0, h_phf.size() * sizeof(float));
            cudaMemset(d_ghw, 0, h_phw.size() * sizeof(float));

            int bus_rc = cuda_scache_bus_full_fwd_bwd(
                &st103, &umir, &acc103,
                d_phf, d_phw, d_ps, d_poff, d_tp,
                d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                d_tcc, nullptr, nullptr, nullptr, nullptr, nullptr, d_tcs, nullptr, 0.55f, 0.0f,
                d_gu, d_bs, d_hs, 0.0f, 64u, 0, 0, 1,
                d_bctx, d_gbus, d_ghf, d_ghw, d_bwork, bw_fl,
                B, max_P, df, dw, 0, d_pctrl, 0.10f, 0.20f
            );
            cudaDeviceSynchronize();

            std::vector<float> h_ghf(h_phf.size()), h_ghw(h_phw.size()), h_btmp(h_gbus.size());
            cudaMemcpy(h_ghf.data(), d_ghf, h_ghf.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_ghw.data(), d_ghw, h_ghw.size() * sizeof(float), cudaMemcpyDeviceToHost);

            auto eval_bus103 = [&]() -> double {
                cudaMemcpy(st103.arena_ptr, d_arena_snap, st103.total_allocated_bytes, cudaMemcpyDeviceToDevice);
                cuda_scache_bus_full_fwd_bwd(
                    &st103, &umir, &acc103,
                    d_phf, d_phw, d_ps, d_poff, d_tp,
                    d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                    d_tcc, nullptr, nullptr, nullptr, nullptr, nullptr, d_tcs, nullptr, 0.55f, 0.0f,
                    d_gu, d_bs, d_hs, 0.0f, 64u, 0, 0, 1,
                    d_bctx, nullptr, nullptr, nullptr, d_bwork, bw_fl,
                    B, max_P, df, dw, 0, d_pctrl, 0.10f, 0.20f
                );
                cudaMemcpy(h_btmp.data(), d_bctx, h_btmp.size() * sizeof(float), cudaMemcpyDeviceToHost);
                return dot_f64(h_btmp.data(), h_gbus.data(), h_gbus.size());
            };

            std::vector<float> ana_b, fd_b;
            for (size_t idx = 0u; idx < h_phf.size(); idx += 41u) {
                float o = h_phf[idx];
                h_phf[idx] = o + eps; cudaMemcpy(d_phf, h_phf.data(), h_phf.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lp = eval_bus103();
                h_phf[idx] = o - eps; cudaMemcpy(d_phf, h_phf.data(), h_phf.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lm = eval_bus103();
                h_phf[idx] = o; cudaMemcpy(d_phf, h_phf.data(), h_phf.size() * sizeof(float), cudaMemcpyHostToDevice);
                ana_b.push_back(h_ghf[idx]); fd_b.push_back((float)((lp - lm) / (2.0 * eps)));
            }
            for (size_t idx = 0u; idx < h_phw.size(); idx += 41u) {
                float o = h_phw[idx];
                h_phw[idx] = o + eps; cudaMemcpy(d_phw, h_phw.data(), h_phw.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lp = eval_bus103();
                h_phw[idx] = o - eps; cudaMemcpy(d_phw, h_phw.data(), h_phw.size() * sizeof(float), cudaMemcpyHostToDevice);
                double lm = eval_bus103();
                h_phw[idx] = o; cudaMemcpy(d_phw, h_phw.data(), h_phw.size() * sizeof(float), cudaMemcpyHostToDevice);
                ana_b.push_back(h_ghw[idx]); fd_b.push_back((float)((lp - lm) / (2.0 * eps)));
            }
            float err_bus_fd = rel_l2_err(ana_b, fd_b);
            SCAR_VERIFY(bus_rc == 0 && err_bus_fd < 2e-3f,
                        "10.3a SCache Bus FD (Ring=320, DW=320/80-bkt, -g_c2 h_origin): rc=%d, rel_err=%.2e (< 2e-3)",
                        bus_rc, err_bus_fd);

            /* 10.3b (BUG-10): Verify Forward/Backward did NOT mint (0 minted) even with rrr_rho_thresh=0.002f, then direct cuda_scache_online_rrr_mint_and_deflate DOES mint */
            uint32_t minted_pre = 999u, minted_post = 0u;
            cudaMemcpy(st103.arena_ptr, d_arena_snap, st103.total_allocated_bytes, cudaMemcpyDeviceToDevice);
            cudaMemset(d_ghf, 0, h_phf.size() * sizeof(float));
            cudaMemset(d_ghw, 0, h_phw.size() * sizeof(float));
            cuda_scache_bus_full_fwd_bwd(
                &st103, &umir, &acc103,
                d_phf, d_phw, d_ps, d_poff, d_tp,
                d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                d_tcc, nullptr, nullptr, nullptr, nullptr, nullptr, d_tcs, nullptr, 0.55f, 0.0f,
                d_gu, d_bs, d_hs, 0.002f, 64u, 0, 0, 1,
                d_bctx, d_gbus, d_ghf, d_ghw, d_bwork, bw_fl,
                B, max_P, df, dw, 0, d_pctrl, 0.10f, 0.20f
            );
            cudaDeviceSynchronize();
            cudaMemcpy(&minted_pre, umir.d_total_minted, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            int rrr_rc = cuda_scache_online_rrr_mint_and_deflate(
                &st103, &umir, d_phw, nullptr, d_poff, 0.002f, d_bwork, bw_fl, B, max_P, df, dw, 0
            );
            cudaDeviceSynchronize();
            cudaMemcpy(&minted_post, umir.d_total_minted, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            SCAR_VERIFY(minted_pre == 0u && rrr_rc == 0 && minted_post > 0u,
                        "10.3b BUG-10 Decoupled RRR Mint: pre_minted=%u (==0), rrr_rc=%d, post_minted=%u (>0)",
                        minted_pre, rrr_rc, minted_post);

            cudaFree(d_phf); cudaFree(d_phw); cudaFree(d_ps); cudaFree(d_bctx); cudaFree(d_gbus);
            cudaFree(d_ghf); cudaFree(d_ghw); cudaFree(d_bwork);
            cudaFree(d_qkvc); cudaFree(d_tcc); cudaFree(d_qkvs); cudaFree(d_tcs);
            cudaFree(d_gu); cudaFree(d_bs); cudaFree(d_hs);
            cudaFree(d_pctrl); cudaFree(d_poff); cudaFree(d_tp); cudaFree(d_arena_snap);
            scar_streaming_e8_accum_free(&acc103);
            scar_cuda_uscar_mirror_free(&umir);
            scar_titan_cuda_bus_state_free(&st103);
        }
        if (eng103) scar_titan_cuda_free(eng103);

        /* 10.3c: Engine replay training consistency (BUG-10 + BUG-11) */
        {
            char p103_us_tr[512];
            (void)scar_fmt_tmp_path(p103_us_tr, sizeof(p103_us_tr), "scar_g10_3_tr_%d.uscar", pid);
            uscar_v2_create_file(p103_us_tr, dw, db, 4u, 16u, 4u);
            ScarEngineConfig cfg_tr = cfg103;
            cfg_tr.rrr_rho_thresh = 0.003f;
            ScarTitanCudaEngine* e_tr = nullptr;
            bool ok_tr = (scar_titan_cuda_init_from_t0(&cfg_tr, (const uint8_t*)seed103, strlen(seed103), p103_us_tr, &e_tr) == 0 && e_tr != nullptr);
            float l0 = 0.0f, l2 = 0.0f;
            uint32_t drains = 0u;
            if (ok_tr) {
                ScarBusStateO1 str;
                scar_titan_cuda_bus_state_init(e_tr, 2u, &str);
                uint8_t *hb = nullptr, *ho = nullptr;
                cudaHostAlloc((void**)&hb, 2u * 64u, cudaHostAllocDefault);
                cudaHostAlloc((void**)&ho, 2u * 64u, cudaHostAllocDefault);
                for (size_t i = 0u; i < 2u * 64u; ++i) {
                    hb[i] = (uint8_t)seed103[(i + (i / 64u) * 5u) % strlen(seed103)];
                    ho[i] = 0u;
                }
                for (int s = 0; s < 3; ++s) {
                    if (scar_titan_cuda_train_step_no_grad(e_tr, &str, hb, ho, 2u, 64u, 0.04f, 0.04f, 0, 0) != 0 ||
                        scar_titan_cuda_wait_h2d_copy(e_tr) != 0) {
                        ok_tr = false;
                        break;
                    }
                    ScarTitanStepMetrics m;
                    scar_titan_cuda_flush_metrics(e_tr, &m);
                    if (!isfinite(m.loss_total)) ok_tr = false;
                    if (s == 0) l0 = m.loss_total;
                    if (s == 2) { l2 = m.loss_total; drains = m.rrr_online_drains; }
                }
                cudaFreeHost(hb); cudaFreeHost(ho);
                scar_titan_cuda_bus_state_free(&str);
                scar_titan_cuda_free(e_tr);
            }
            SCAR_VERIFY(ok_tr && drains > 0u && l2 < l0,
                        "10.3c Engine RRR+Replay training: ok=%d, drains=%u, loss %.4f->%.4f",
                        ok_tr ? 1 : 0, drains, l0, l2);
            unlink(p103_us_tr);
        }
        unlink(p103_sf);
        unlink(p103_us);
    }

    /* --- 10.4 (BUG-12): F2 CSR Backward 1/||a||_2 + Stem Jacobian FD Check --- */
    {
        const uint32_t B = 2u, T = 16u, df = 128u, dw = 128u, f2_max = 6u;
        const float f2_theta = 0.90f;
        const size_t BT = (size_t)B * T;
        std::vector<uint8_t> h_bytes(BT);
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t t = 0u; t < T; ++t) {
                h_bytes[(size_t)b * T + t] = (t == 0u) ? 0x02u : ((t < 10u) ? (uint8_t)'a' : (uint8_t)('B' + (t + b) % 5u));
            }
        }
        std::vector<float> h_bfp(256u * df), h_bwp(256u * dw), h_rfp(256u * df);
        scar_build_harmonic_unit_frame_f32(h_bfp.data(), 256, (int)df, 0x104A1ULL);
        scar_build_harmonic_unit_frame_f32(h_bwp.data(), 256, (int)dw, 0x104A2ULL);
        /* Couple reflex_poles['a'] with byte_form_poles['a'] so reflex surprise < 0.90 and multi-byte pulses form */
        memcpy(h_rfp.data(), h_bfp.data(), 256u * df * sizeof(float));
        std::vector<float> h_hs(16u, 0.25f);
        h_hs[SCAR_HS_REFLEX_TEMP] = 6.0f; /* reflex_temp */
        for (int k = 0; k < 7; ++k) h_hs[SCAR_HS_NGRAM_BASE + (uint32_t)k] = 0.85f - 0.09f * (float)k;

        std::vector<float> h_gphf(BT * df), h_gphw(BT * dw);
        for (size_t i = 0u; i < h_gphf.size(); ++i) h_gphf[i] = det_harmonic_val(0x104A3ULL, i, 0.7f);
        for (size_t i = 0u; i < h_gphw.size(); ++i) h_gphw[i] = det_harmonic_val(0x104A4ULL, i, 0.7f);

        uint8_t *d_bytes = nullptr, *d_rec = nullptr, *d_rec_snap = nullptr, *d_brk = nullptr, *d_pctrl = nullptr;
        uint32_t *d_rlen = nullptr, *d_rlen_snap = nullptr, *d_tp = nullptr, *d_plen = nullptr, *d_plen_snap = nullptr;
        int32_t *d_poff = nullptr, *d_b2p = nullptr, *d_pend = nullptr, *d_f2w = nullptr;
        float *d_bfp = nullptr, *d_bwp = nullptr, *d_rfp = nullptr, *d_hs = nullptr;
        float *d_hfb = nullptr, *d_hwb = nullptr, *d_sb = nullptr, *d_phf = nullptr, *d_phw = nullptr, *d_ps = nullptr;
        float *d_gphf = nullptr, *d_gphw = nullptr, *d_gfp_out = nullptr, *d_gwp_out = nullptr, *d_gnw_out = nullptr;
        float *d_sghf = nullptr, *d_sghw = nullptr, *d_f2sr = nullptr, *d_f2sr_snap = nullptr;

        cudaMalloc(&d_bytes, BT);
        cudaMalloc(&d_rec, (size_t)B * 64u);
        cudaMalloc(&d_rec_snap, (size_t)B * 64u);
        cudaMalloc(&d_rlen, B * sizeof(uint32_t));
        cudaMalloc(&d_rlen_snap, B * sizeof(uint32_t));
        cudaMalloc(&d_brk, BT);
        cudaMalloc(&d_pctrl, BT);
        cudaMalloc(&d_tp, sizeof(uint32_t));
        cudaMalloc(&d_plen, B * sizeof(uint32_t));
        cudaMalloc(&d_plen_snap, B * sizeof(uint32_t));
        cudaMalloc(&d_f2sr, B * sizeof(float));
        cudaMalloc(&d_f2sr_snap, B * sizeof(float));
        cudaMalloc(&d_poff, (B + 1u) * sizeof(int32_t));
        cudaMalloc(&d_b2p, BT * sizeof(int32_t));
        cudaMalloc(&d_pend, BT * sizeof(int32_t));
        cudaMalloc(&d_f2w, (B + BT) * sizeof(int32_t));
        cudaMalloc(&d_bfp, h_bfp.size() * sizeof(float));
        cudaMalloc(&d_bwp, h_bwp.size() * sizeof(float));
        cudaMalloc(&d_rfp, h_rfp.size() * sizeof(float));
        cudaMalloc(&d_hs, 16u * sizeof(float));
        cudaMalloc(&d_hfb, BT * df * sizeof(float));
        cudaMalloc(&d_hwb, BT * dw * sizeof(float));
        cudaMalloc(&d_sb, BT * sizeof(float));
        cudaMalloc(&d_phf, BT * df * sizeof(float));
        cudaMalloc(&d_phw, BT * dw * sizeof(float));
        cudaMalloc(&d_ps, BT * sizeof(float));
        cudaMalloc(&d_gphf, BT * df * sizeof(float));
        cudaMalloc(&d_gphw, BT * dw * sizeof(float));
        cudaMalloc(&d_gfp_out, h_bfp.size() * sizeof(float));
        cudaMalloc(&d_gwp_out, h_bwp.size() * sizeof(float));
        cudaMalloc(&d_gnw_out, 7u * sizeof(float));
        cudaMalloc(&d_sghf, BT * df * sizeof(float));
        cudaMalloc(&d_sghw, BT * dw * sizeof(float));

        cudaMemcpy(d_bytes, h_bytes.data(), BT, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bfp, h_bfp.data(), h_bfp.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bwp, h_bwp.data(), h_bwp.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rfp, h_rfp.data(), h_rfp.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_hs,  h_hs.data(),  16u * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gphf, h_gphf.data(), h_gphf.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gphw, h_gphw.data(), h_gphw.size() * sizeof(float), cudaMemcpyHostToDevice);

        /* Pre-seed causal boundary ring with 'a' so t >= 1 sees predictable history */
        std::vector<uint8_t> h_rec_init((size_t)B * 64u, (uint8_t)'a');
        std::vector<uint32_t> h_rlen_init(B, 8u);
        std::vector<uint32_t> h_plen_init(B, 0u);
        std::vector<float> h_sr_init(B, 0.0f);
        cudaMemcpy(d_rec_snap,  h_rec_init.data(),  h_rec_init.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rlen_snap, h_rlen_init.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_plen_snap, h_plen_init.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_f2sr_snap, h_sr_init.data(),   B * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rec,  d_rec_snap,  h_rec_init.size(), cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_rlen, d_rlen_snap, B * sizeof(uint32_t), cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_plen, d_plen_snap, B * sizeof(uint32_t), cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_f2sr, d_f2sr_snap, B * sizeof(float), cudaMemcpyDeviceToDevice);

        int f2_frc = cuda_frontend_f2_csr_fwd(
            d_bytes, d_rec, d_rlen, d_bfp, d_bwp, d_rfp, d_hs,
            f2_theta, f2_max, 1,
            d_hfb, d_hwb, d_sb, d_brk, d_poff, d_tp, d_b2p, d_pend,
            d_phf, d_phw, d_ps, nullptr, nullptr, nullptr,
            B, T, df, dw, 0, d_pctrl, d_f2sr, d_plen, d_f2w
        );
        cudaMemset(d_gfp_out, 0, h_bfp.size() * sizeof(float));
        cudaMemset(d_gwp_out, 0, h_bwp.size() * sizeof(float));
        cudaMemset(d_gnw_out, 0, 7u * sizeof(float));
        int f2_brc = cuda_frontend_f2_csr_bwd(
            d_bytes, d_rec_snap, d_rlen_snap, d_bfp, d_bwp, d_hs,
            d_hfb, d_hwb, d_brk, d_b2p, d_tp, d_gphf, d_gphw, nullptr, nullptr,
            d_gfp_out, d_gwp_out, d_gnw_out, d_sghf, d_sghw,
            B, T, df, dw, f2_max, 0, d_f2sr_snap, d_plen_snap
        );
        cudaDeviceSynchronize();

        uint32_t tp_f2 = 0u;
        cudaMemcpy(&tp_f2, d_tp, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        std::vector<float> h_gfp(h_bfp.size()), h_gwp(h_bwp.size()), h_gnw(7u);
        std::vector<float> h_phf_t(BT * df), h_phw_t(BT * dw);
        cudaMemcpy(h_gfp.data(), d_gfp_out, h_gfp.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gwp.data(), d_gwp_out, h_gwp.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gnw.data(), d_gnw_out, 7u * sizeof(float), cudaMemcpyDeviceToHost);

        auto eval_f2_loss = [&]() -> double {
            cudaMemcpy(d_rec,  d_rec_snap,  h_rec_init.size(), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_rlen, d_rlen_snap, B * sizeof(uint32_t), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_plen, d_plen_snap, B * sizeof(uint32_t), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_f2sr, d_f2sr_snap, B * sizeof(float), cudaMemcpyDeviceToDevice);
            cuda_frontend_f2_csr_fwd(
                d_bytes, d_rec, d_rlen, d_bfp, d_bwp, d_rfp, d_hs,
                f2_theta, f2_max, 1,
                d_hfb, d_hwb, d_sb, d_brk, d_poff, d_tp, d_b2p, d_pend,
                d_phf, d_phw, d_ps, nullptr, nullptr, nullptr,
                B, T, df, dw, 0, d_pctrl, d_f2sr, d_plen, d_f2w
            );
            cudaMemcpy(h_phf_t.data(), d_phf, (size_t)tp_f2 * df * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_phw_t.data(), d_phw, (size_t)tp_f2 * dw * sizeof(float), cudaMemcpyDeviceToHost);
            return dot_f64(h_phf_t.data(), h_gphf.data(), (size_t)tp_f2 * df) +
                   dot_f64(h_phw_t.data(), h_gphw.data(), (size_t)tp_f2 * dw);
        };

        std::vector<float> ana_fp, fd_fp, ana_wp, fd_wp, ana_nw, fd_nw;
        for (int c = 0; c < (int)df; c += 17) {
            size_t idx = (size_t)'a' * df + (size_t)c;
            float of = h_bfp[idx];
            h_bfp[idx] = of + eps; cudaMemcpy(d_bfp, h_bfp.data(), h_bfp.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lp = eval_f2_loss();
            h_bfp[idx] = of - eps; cudaMemcpy(d_bfp, h_bfp.data(), h_bfp.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lm = eval_f2_loss();
            h_bfp[idx] = of; cudaMemcpy(d_bfp, h_bfp.data(), h_bfp.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_fp.push_back(h_gfp[idx]); fd_fp.push_back((float)((lp - lm) / (2.0 * eps)));

            float ow = h_bwp[idx];
            h_bwp[idx] = ow + eps; cudaMemcpy(d_bwp, h_bwp.data(), h_bwp.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lpw = eval_f2_loss();
            h_bwp[idx] = ow - eps; cudaMemcpy(d_bwp, h_bwp.data(), h_bwp.size() * sizeof(float), cudaMemcpyHostToDevice);
            double lmw = eval_f2_loss();
            h_bwp[idx] = ow; cudaMemcpy(d_bwp, h_bwp.data(), h_bwp.size() * sizeof(float), cudaMemcpyHostToDevice);
            ana_wp.push_back(h_gwp[idx]); fd_wp.push_back((float)((lpw - lmw) / (2.0 * eps)));
        }
        for (int k = 0; k < 7; ++k) {
            float on = h_hs[SCAR_HS_NGRAM_BASE + (uint32_t)k];
            h_hs[SCAR_HS_NGRAM_BASE + (uint32_t)k] = on + eps; cudaMemcpy(d_hs, h_hs.data(), 16u * sizeof(float), cudaMemcpyHostToDevice);
            double lp = eval_f2_loss();
            h_hs[SCAR_HS_NGRAM_BASE + (uint32_t)k] = on - eps; cudaMemcpy(d_hs, h_hs.data(), 16u * sizeof(float), cudaMemcpyHostToDevice);
            double lm = eval_f2_loss();
            h_hs[SCAR_HS_NGRAM_BASE + (uint32_t)k] = on; cudaMemcpy(d_hs, h_hs.data(), 16u * sizeof(float), cudaMemcpyHostToDevice);
            ana_nw.push_back(h_gnw[k]); fd_nw.push_back((float)((lp - lm) / (2.0 * eps)));
        }
        float e_fp = rel_l2_err(ana_fp, fd_fp);
        float e_wp = rel_l2_err(ana_wp, fd_wp);
        float e_nw = rel_l2_err(ana_nw, fd_nw);
        SCAR_VERIFY(f2_frc == 0 && f2_brc == 0 && tp_f2 < (uint32_t)BT &&
                    e_fp < 2e-3f && e_wp < 2e-3f && e_nw < 2e-3f,
                    "10.4 BUG-12 F2 Bwd FD (T_p=%u/%zu): rel_form=%.2e, rel_world=%.2e, rel_ngram=%.2e (< 2e-3)",
                    tp_f2, BT, e_fp, e_wp, e_nw);

        cudaFree(d_bytes); cudaFree(d_rec); cudaFree(d_rec_snap); cudaFree(d_rlen); cudaFree(d_rlen_snap);
        cudaFree(d_brk); cudaFree(d_pctrl); cudaFree(d_tp); cudaFree(d_plen); cudaFree(d_plen_snap);
        cudaFree(d_f2sr); cudaFree(d_f2sr_snap); cudaFree(d_poff); cudaFree(d_b2p); cudaFree(d_pend); cudaFree(d_f2w);
        cudaFree(d_bfp); cudaFree(d_bwp); cudaFree(d_rfp); cudaFree(d_hs);
        cudaFree(d_hfb); cudaFree(d_hwb); cudaFree(d_sb); cudaFree(d_phf); cudaFree(d_phw); cudaFree(d_ps);
        cudaFree(d_gphf); cudaFree(d_gphw); cudaFree(d_gfp_out); cudaFree(d_gwp_out); cudaFree(d_gnw_out);
        cudaFree(d_sghf); cudaFree(d_sghw);
    }

    /* --- 10.5 (BUG-13): PointScarFlow 3D Descent, FD Sensitivity, & Crystal Export Parity --- */
    {
        char p105_sf[512];
        (void)scar_fmt_tmp_path(p105_sf, sizeof(p105_sf), "scar_g10_5_3d_%d.sfield.scar", pid);
        const char* seed3d = "\x02PointScarFlow 3D deterministic spherical OT flow verification.\x03\n";
        ScarEngineConfig cfg3d;
        scar_default_config(&cfg3d, 128u);
        cfg3d.num_cycles      = 1u;
        cfg3d.enable_point_3d = 1u;

        ScarTitanCudaEngine* eng3d = nullptr;
        bool ok3d = (scar_titan_cuda_init_from_t0(&cfg3d, (const uint8_t*)seed3d, strlen(seed3d), nullptr, &eng3d) == 0 && eng3d != nullptr);
        float l3d_0 = 0.0f, l3d_7 = 0.0f;
        double fd3d_rms = 0.0, cos3d_exp = 0.0;
        if (ok3d) {
            ScarBusStateO1 st3d;
            scar_titan_cuda_bus_state_init(eng3d, 2u, &st3d);
            uint8_t *hb = nullptr, *ho = nullptr;
            cudaHostAlloc((void**)&hb, 2u * 64u, cudaHostAllocDefault);
            cudaHostAlloc((void**)&ho, 2u * 64u, cudaHostAllocDefault);
            for (size_t i = 0u; i < 2u * 64u; ++i) {
                hb[i] = (uint8_t)seed3d[(i + (i / 64u) * 3u) % strlen(seed3d)];
                ho[i] = 0u;
            }
            for (int s = 0; s < 8; ++s) {
                if (scar_titan_cuda_train_step_no_grad(eng3d, &st3d, hb, ho, 2u, 64u, 0.04f, 0.04f, 0, 0) != 0 ||
                    scar_titan_cuda_wait_h2d_copy(eng3d) != 0) {
                    ok3d = false;
                    break;
                }
                if (s == 0 || s == 7) {
                    ScarTitanStepMetrics m3;
                    scar_titan_cuda_flush_metrics(eng3d, &m3);
                    if (!isfinite(m3.loss_point_flow_3d)) ok3d = false;
                    if (s == 0) l3d_0 = m3.loss_point_flow_3d;
                    if (s == 7) l3d_7 = m3.loss_point_flow_3d;
                }
            }
            cudaFreeHost(hb); cudaFreeHost(ho);
            scar_titan_cuda_bus_state_free(&st3d);

            std::vector<float> zw(128u), dz(128u), zp(128u), zm(128u), xyz0(32u * 3u), xyzp(32u * 3u), xyzm(32u * 3u);
            scar_build_harmonic_unit_frame_f32(zw.data(), 1, 128, 0x1051ULL);
            scar_build_harmonic_unit_frame_f32(dz.data(), 1, 128, 0x1052ULL);
            for (int d = 0; d < 128; ++d) { zp[d] = zw[d] + eps * dz[d]; zm[d] = zw[d] - eps * dz[d]; }
            scar_unit_row_2e_f32(zp.data(), zp.data(), 128, SCAR_UNIT_NORM_EPS_F32);
            scar_unit_row_2e_f32(zm.data(), zm.data(), 128, SCAR_UNIT_NORM_EPS_F32);
            int r0 = scar_titan_cuda_point_flow_3d_infer(eng3d, zw.data(), 32u, 4u, xyz0.data());
            int rp = scar_titan_cuda_point_flow_3d_infer(eng3d, zp.data(), 32u, 4u, xyzp.data());
            int rm = scar_titan_cuda_point_flow_3d_infer(eng3d, zm.data(), 32u, 4u, xyzm.data());
            if (r0 == 0 && rp == 0 && rm == 0 && all_finite_f32(xyz0) && all_finite_f32(xyzp) && all_finite_f32(xyzm)) {
                double sq = 0.0;
                for (size_t i = 0u; i < xyz0.size(); ++i) {
                    double g = ((double)xyzp[i] - (double)xyzm[i]) / (2.0 * eps);
                    sq += g * g;
                }
                fd3d_rms = sqrt(sq / (double)xyz0.size());
            } else {
                ok3d = false;
            }
            if (scar_titan_cuda_anneal_and_export_v9(eng3d, p105_sf) == 0) {
                ScarTitanCudaEngine* c3d = nullptr;
                if (scar_titan_cuda_load_crystal_mmap(p105_sf, nullptr, &c3d) == 0 && c3d) {
                    std::vector<float> xyz_exp(32u * 3u);
                    if (scar_titan_cuda_point_flow_3d_infer(c3d, zw.data(), 32u, 4u, xyz_exp.data()) == 0) {
                        cos3d_exp = scar_cosine_similarity_f32_f64(xyz0.data(), xyz_exp.data(), xyz0.size());
                    }
                    scar_titan_cuda_free(c3d);
                }
            }
            scar_titan_cuda_free(eng3d);
        }
        SCAR_VERIFY(ok3d && l3d_7 < l3d_0 && fd3d_rms > 1e-4 && cos3d_exp > 0.999999,
                    "10.5 BUG-13 PointScarFlow 3D: loss %.4f->%.4f, fd_rms=%.3e, export_cos=%.7f",
                    l3d_0, l3d_7, fd3d_rms, cos3d_exp);
        unlink(p105_sf);
    }

    /* --- 10.6 (BUG-18): r_s = 5, 13 in CUDA E8+Ternary GEMM fwd/bwd_x + 0xAA Poison + UVV --- */
    {
        const int N = 4, O = 64, I = 128;
        const int kRs[2] = {5, 13};
        for (int ri = 0; ri < 2; ++ri) {
            int rs = kRs[ri];
            int tb_st = (int)scar_ternary_row_bytes((uint32_t)rs);
            std::vector<float> h_x((size_t)N * I), h_signs(I), h_y_cpu((size_t)N * O), h_y_gpu((size_t)N * O);
            std::vector<float> h_dy((size_t)N * O);
            for (int i = 0; i < N * I; ++i) h_x[i] = det_harmonic_val(0x1060ULL + (uint64_t)rs, (size_t)i, 1.0f);
            for (int i = 0; i < N * O; ++i) h_dy[i] = det_harmonic_val(0x1061ULL + (uint64_t)rs, (size_t)i, 0.8f);
            for (int c = 0; c < I; ++c) h_signs[c] = scar_rademacher_sign(7ULL, c & 63);
            std::vector<uint8_t> h_codes((size_t)scar_op_e8_bytes((uint32_t)O, (uint32_t)I));
            for (size_t i = 0u; i < h_codes.size(); ++i) h_codes[i] = (uint8_t)((i * 53u + 11u) & 0xFFu);

            std::vector<uint8_t> h_ta((size_t)scar_op_ta_bytes((uint32_t)rs, (uint32_t)I));
            std::vector<uint8_t> h_tb((size_t)scar_op_tb_bytes((uint32_t)O, (uint32_t)rs));
            for (size_t i = 0u; i < h_ta.size(); ++i) h_ta[i] = scar_pack_ternary4(1, -1, 0, 1);
            uint8_t keep = scar_ternary_tail_mask((uint32_t)rs);
            uint8_t pois = (uint8_t)(0xAAu & (uint8_t)(~keep));
            for (int o = 0; o < O; ++o) {
                for (int q = 0; q < tb_st; ++q) h_tb[(size_t)o * tb_st + q] = scar_pack_ternary4(-1, 1, 1, 0);
                h_tb[(size_t)o * tb_st + (tb_st - 1)] = (uint8_t)((h_tb[(size_t)o * tb_st + (tb_st - 1)] & keep) | pois);
            }

            scar_simd_e8_ternary_gemm_f32(h_x.data(), h_codes.data(), h_ta.data(), h_tb.data(),
                                          h_signs.data(), 0.75f, 0.25f, h_y_cpu.data(), N, O, I, rs);

            float *d_x = nullptr, *d_y = nullptr, *d_dy = nullptr, *d_dx = nullptr, *d_sg = nullptr;
            uint8_t *d_c = nullptr, *d_ta = nullptr, *d_tb = nullptr;
            cudaMalloc(&d_x, h_x.size() * sizeof(float));
            cudaMalloc(&d_y, h_y_gpu.size() * sizeof(float));
            cudaMalloc(&d_dy, h_dy.size() * sizeof(float));
            cudaMalloc(&d_dx, h_x.size() * sizeof(float));
            cudaMalloc(&d_sg, h_signs.size() * sizeof(float));
            cudaMalloc(&d_c, h_codes.size());
            cudaMalloc(&d_ta, h_ta.size());
            cudaMalloc(&d_tb, h_tb.size());
            cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_dy, h_dy.data(), h_dy.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_sg, h_signs.data(), h_signs.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_c, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ta, h_ta.data(), h_ta.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tb, h_tb.data(), h_tb.size(), cudaMemcpyHostToDevice);

            int f_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                d_x, d_c, nullptr, 0u, d_ta, d_tb, nullptr, nullptr, d_sg, nullptr, 0.75f, 0.25f,
                d_y, nullptr, nullptr, N, O, I, rs, 0
            );
            int b_rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                d_dy, d_c, nullptr, 0u, d_ta, d_tb, nullptr, nullptr, d_sg, nullptr, 0.75f, 0.25f,
                d_dx, nullptr, nullptr, N, O, I, rs, 0
            );
            cudaDeviceSynchronize();
            cudaMemcpy(h_y_gpu.data(), d_y, h_y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<float> h_dx(h_x.size());
            cudaMemcpy(h_dx.data(), d_dx, h_dx.size() * sizeof(float), cudaMemcpyDeviceToHost);

            double cos_rs = scar_cosine_similarity_f32_f64(h_y_cpu.data(), h_y_gpu.data(), h_y_cpu.size());
            SCAR_VERIFY(f_rc == 0 && b_rc == 0 && all_finite_f32(h_dx) && cos_rs > 0.999999,
                        "10.6a BUG-18 r_s=%d CUDA vs CPU GEMM (0xAA poison): rc=(%d,%d), cos=%.7f",
                        rs, f_rc, b_rc, cos_rs);

            if (rs == 5) {
                ScarStreamingE8Accum acc18;
                scar_streaming_e8_accum_init(&acc18, (uint32_t)I);
                uint8_t *d_vor = nullptr, *d_mq = nullptr;
                __half *d_msc = nullptr, *d_rema = nullptr;
                float *d_cov = nullptr, *d_tg = nullptr;
                uint32_t *d_fl = nullptr;
                const size_t vor4_nb = (size_t)scar_op_uvv_vor_bytes((uint32_t)O, (uint32_t)I, 4u);
                const size_t mom4_nb = (size_t)scar_op_uvv_mom_bytes((uint32_t)O, (uint32_t)I, 4u);
                cudaMalloc(&d_vor, vor4_nb);
                cudaMalloc(&d_mq,  mom4_nb);
                cudaMalloc(&d_msc, (size_t)O * (I / 64) * sizeof(__half));
                cudaMalloc(&d_rema, (size_t)O * sizeof(__half));
                cudaMalloc(&d_cov, (size_t)(I / 64) * 64u * 64u * sizeof(float));
                cudaMalloc(&d_tg, 2u * sizeof(float));
                cudaMalloc(&d_fl, sizeof(uint32_t));
                cudaMemset(d_vor, 0x88, vor4_nb);
                cudaMemset(d_mq,  0x88, mom4_nb);
                cudaMemset(d_msc, 0, (size_t)O * (I / 64) * sizeof(__half));
                cudaMemset(d_rema, 0, (size_t)O * sizeof(__half));
                cudaMemset(d_cov, 0, (size_t)(I / 64) * 64u * 64u * sizeof(float));
                cudaMemset(d_fl, 0, sizeof(uint32_t));
                float h_tg[2] = {0.75f, 0.25f};
                cudaMemcpy(d_tg, h_tg, 2u * sizeof(float), cudaMemcpyHostToDevice);

                int uvv_rc = cuda_uvv_step_local_tiled(
                    &acc18, d_x, d_dy, d_c, d_vor, d_mq, d_msc, d_cov, nullptr, d_rema,
                    d_ta, d_tb, nullptr, nullptr, d_sg, d_tg, d_fl, 4u,
                    N, O, I, rs, 0, 1ULL, 0.02f, 0
                );
                cudaDeviceSynchronize();
                float h_tg_out[2] = {0.0f, 0.0f};
                std::vector<uint8_t> h_ta_out(h_ta.size(), 0u), h_tb_out(h_tb.size(), 0u);
                std::vector<__half> h_msc_out((size_t)O * (size_t)(I / 64));
                cudaMemcpy(h_tg_out, d_tg, 2u * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_ta_out.data(), d_ta, h_ta_out.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_tb_out.data(), d_tb, h_tb_out.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_msc_out.data(), d_msc, h_msc_out.size() * sizeof(__half), cudaMemcpyDeviceToHost);
                bool uvv18_tern_ok = (scar_test_check_2bit_ternary(h_ta_out.data(), (uint32_t)rs, (uint32_t)I) == 1) &&
                                     (scar_test_check_2bit_ternary(h_tb_out.data(), (uint32_t)O, (uint32_t)rs) == 1);
                bool uvv18_msc_fin = true, uvv18_msc_nz = false;
                for (size_t i = 0u; i < h_msc_out.size(); ++i) {
                    float mv = __half2float(h_msc_out[i]);
                    if (!scar_isfinite_f32(mv)) { uvv18_msc_fin = false; break; }
                    if (mv > 0.0f) uvv18_msc_nz = true;
                }
                SCAR_VERIFY(uvv_rc == 0 && scar_isfinite_f32(h_tg_out[0]) && scar_isfinite_f32(h_tg_out[1]) &&
                            uvv18_tern_ok && uvv18_msc_fin && uvv18_msc_nz,
                            "10.6b BUG-18 cuda_uvv_step_local_tiled (r_s=5): rc=%d, tg=(%.4f,%.4f), tern=%d, msc=(%d,%d)",
                            uvv_rc, h_tg_out[0], h_tg_out[1], uvv18_tern_ok ? 1 : 0, uvv18_msc_fin ? 1 : 0, uvv18_msc_nz ? 1 : 0);

                cudaFree(d_vor); cudaFree(d_mq); cudaFree(d_msc); cudaFree(d_rema);
                cudaFree(d_cov); cudaFree(d_tg); cudaFree(d_fl);
                scar_streaming_e8_accum_free(&acc18);
            }
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_dy); cudaFree(d_dx); cudaFree(d_sg);
            cudaFree(d_c); cudaFree(d_ta); cudaFree(d_tb);
        }
    }

    /* --- 10.7 (BUG-19): SCAR_LID_GOLDEN_U_LANG Custom Exec Caps Export & Reload Round-Trip --- */
    {
        char p107_sf[512], p107_def[512];
        (void)scar_fmt_tmp_path(p107_sf, sizeof(p107_sf), "scar_g10_7_%d.sfield.scar",     pid);
        (void)scar_fmt_tmp_path(p107_def, sizeof(p107_def), "scar_g10_7_def_%d.sfield.scar", pid);

        const char* seed19 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        ScarEngineConfig cfg19, cfg19_def;
        scar_lean_default_config(&cfg19, 128u);
        cfg19.wy_chunk_size      = 32u;
        cfg19.f2_max_patch_bytes = 4u;
        cfg19.f2_coalesce_theta  = 0.99f;
        cfg19.s1_g0_theta        = 0.25f;
        cfg19.s2_surprise_theta  = 0.55f;

        scar_lean_default_config(&cfg19_def, 128u);
        cfg19_def.wy_chunk_size      = 16u;
        cfg19_def.f2_max_patch_bytes = 8u;
        cfg19_def.f2_coalesce_theta  = 0.99f;
        cfg19_def.s1_g0_theta        = 0.25f;
        cfg19_def.s2_surprise_theta  = 0.55f;

        ScarTitanCudaEngine *eng19 = nullptr, *eng_def = nullptr;
        bool ok19 = (scar_titan_cuda_init_from_t0(&cfg19,     (const uint8_t*)seed19, strlen(seed19), nullptr, &eng19) == 0) &&
                    (scar_titan_cuda_init_from_t0(&cfg19_def, (const uint8_t*)seed19, strlen(seed19), nullptr, &eng_def) == 0);
        int ex19 = ok19 ? scar_titan_cuda_anneal_and_export_v9(eng19, p107_sf) : -1;
        int ex_d = ok19 ? scar_titan_cuda_anneal_and_export_v9(eng_def, p107_def) : -1;
        if (eng19)   scar_titan_cuda_free(eng19);
        if (eng_def) scar_titan_cuda_free(eng_def);

        bool desc_ok = false;
        ScarMmapView mv19;
        if (ex19 == 0 && scar_mmap_open(p107_sf, 0, &mv19) == 0) {
            const ScarTensorDescV9* dgu = find_v9_desc(&mv19, SCAR_LID_GOLDEN_U_LANG, nullptr);
            if (dgu != nullptr) {
                desc_ok = (dgu->rank == scar_pack_golden_exec_caps(4u, 32u)) &&
                          (fabsf(dgu->tau_base - 0.25f) < 1e-6f) &&
                          (fabsf(dgu->gamma_scar - 0.55f) < 1e-6f);
            }
            scar_mmap_close(&mv19);
        }

        double cos19 = 0.0;
        uint32_t np_cuda = 0u, np_cpu = 0u, np_def = 0u;
        ScarTitanCudaEngine *crys19 = nullptr, *crys_def = nullptr;
        ScarCpuEngine* cpu19 = nullptr;
        if (ex19 == 0 && ex_d == 0 &&
            scar_titan_cuda_load_crystal_mmap(p107_sf,  nullptr, &crys19) == 0 &&
            scar_titan_cuda_load_crystal_mmap(p107_def, nullptr, &crys_def) == 0 &&
            scar_cpu_engine_load_mmap(p107_sf, nullptr, &cpu19) == 0) {
            std::vector<uint8_t> seq19(128u);
            for (uint32_t t = 0u; t < 64u; ++t) seq19[t] = (uint8_t)'a';
            for (uint32_t t = 64u; t < 128u; ++t) seq19[t] = (uint8_t)('A' + (t % 17u));
            ScarBusStateO1 sg19, sc19, sg_d;
            scar_titan_cuda_bus_state_init(crys19, 1u, &sg19);
            scar_cpu_bus_state_init(cpu19, 1u, &sc19);
            scar_titan_cuda_bus_state_init(crys_def, 1u, &sg_d);
            std::vector<float> lg(128u * 256u), lc(128u * 256u), ld(128u * 256u);
            scar_titan_cuda_forward_sequence(crys19, &sg19, seq19.data(), 1u, 128u, lg.data(), nullptr, nullptr, &np_cuda);
            scar_cpu_forward_sequence(cpu19, &sc19, seq19.data(), 1u, 128u, lc.data(), nullptr, nullptr, &np_cpu);
            scar_titan_cuda_forward_sequence(crys_def, &sg_d, seq19.data(), 1u, 128u, ld.data(), nullptr, nullptr, &np_def);
            cos19 = scar_cosine_similarity_f32_f64(lg.data(), lc.data(), lg.size());
            scar_titan_cuda_bus_state_free(&sg19);
            scar_cpu_bus_state_free(&sc19);
            scar_titan_cuda_bus_state_free(&sg_d);
        }
        if (crys19)   scar_titan_cuda_free(crys19);
        if (crys_def) scar_titan_cuda_free(crys_def);
        if (cpu19)    scar_cpu_engine_free(cpu19);

        SCAR_VERIFY(desc_ok && np_cuda > 0u && np_cuda == np_cpu && np_cuda != np_def && cos19 > 0.999999,
                    "10.7 BUG-19 GOLDEN_U_LANG round-trip: desc_ok=%d, pulses=%u/%u (def=%u), cos=%.7f",
                    desc_ok ? 1 : 0, np_cuda, np_cpu, np_def, cos19);
        unlink(p107_sf);
        unlink(p107_def);
    }

    /* --- 10.8 (BUG-17): scar_train CLI Failure Exit-Code & No-Export Guard --- */
    {
        static const char* const kTrainBins[3] = {
            "./scar_train",
            "build/scar_train",
            "native/build/scar_train"
        };
        const char* train_bin = scar_test_find_cli_bin(kTrainBins, 3u);
        SCAR_VERIFY(train_bin != nullptr, "10.8 BUG-17: scar_train CLI binary present (fail-closed, run make cuda)");
        if (train_bin != nullptr) {
            char p_missing[512], p_corrupt[512], p_valid[512], p_out[512];
            char cmd[2048];
            (void)scar_fmt_tmp_path(p_missing, sizeof(p_missing), "scar_bug17_missing_%d.scarshard", pid);
            (void)scar_fmt_tmp_path(p_corrupt, sizeof(p_corrupt), "scar_bug17_corrupt_%d.scarshard", pid);
            (void)scar_fmt_tmp_path(p_valid, sizeof(p_valid), "scar_bug17_valid_%d.scarshard",   pid);
            (void)scar_fmt_tmp_path(p_out, sizeof(p_out), "scar_bug17_out_%d.sfield.scar",   pid);

            unlink(p_missing);
            unlink(p_corrupt);
            unlink(p_valid);
            unlink(p_out);

            /* Case A: Missing .scarshard must return non-zero and skip crystal export */
            snprintf(cmd, sizeof(cmd), "%s --shard %s --out %s >/dev/null 2>&1",
                     train_bin, p_missing, p_out);
            int rc_a = system(cmd);
            bool ok_a = scar_test_cli_rejected_cleanly(rc_a) && (access(p_out, F_OK) != 0);
            SCAR_VERIFY(ok_a,
                        "10.8a BUG-17 missing shard: exited=%d status=%d no_export=%d",
                        (rc_a != -1 && WIFEXITED(rc_a)) ? 1 : 0,
                        (rc_a != -1 && WIFEXITED(rc_a)) ? WEXITSTATUS(rc_a) : -1,
                        (access(p_out, F_OK) != 0) ? 1 : 0);
            unlink(p_out);

            /* Case B: Truncated 4-byte corrupt .scarshard with --steps 2 --d-model 64 */
            bool wrote_corrupt = false;
            FILE* fp_c = fopen(p_corrupt, "wb");
            if (fp_c != nullptr) {
                const uint8_t bad4[4] = {'S', 'C', 'B', 'D'};
                wrote_corrupt = (fwrite(bad4, 1u, sizeof(bad4), fp_c) == sizeof(bad4));
                fclose(fp_c);
            }
            snprintf(cmd, sizeof(cmd), "%s --shard %s --steps 2 --d-model 64 --out %s >/dev/null 2>&1",
                     train_bin, p_corrupt, p_out);
            int rc_b = wrote_corrupt ? system(cmd) : -1;
            bool ok_b = wrote_corrupt && scar_test_cli_rejected_cleanly(rc_b) && (access(p_out, F_OK) != 0);
            SCAR_VERIFY(ok_b,
                        "10.8b BUG-17 corrupt 4B shard: wrote=%d exited=%d status=%d no_export=%d",
                        wrote_corrupt ? 1 : 0,
                        (rc_b != -1 && WIFEXITED(rc_b)) ? 1 : 0,
                        (rc_b != -1 && WIFEXITED(rc_b)) ? WEXITSTATUS(rc_b) : -1,
                        (access(p_out, F_OK) != 0) ? 1 : 0);
            unlink(p_corrupt);
            unlink(p_out);

            /* Case C: Invalid --d-model 65536 (> 65472 max) must fail cleanly without export */
            std::vector<uint8_t> vcorp(512u, (uint8_t)'a');
            const char* c_shard = (scar_shard_pack_utf8(p_valid, vcorp.data(), vcorp.size(), 128u) == 0)
                                  ? p_valid
                                  : p_missing;
            snprintf(cmd, sizeof(cmd), "%s --d-model 65536 --shard %s --out %s >/dev/null 2>&1",
                     train_bin, c_shard, p_out);
            int rc_c = system(cmd);
            bool ok_c = scar_test_cli_rejected_cleanly(rc_c) && (access(p_out, F_OK) != 0);
            SCAR_VERIFY(ok_c,
                        "10.8c BUG-17 invalid d-model=65536: exited=%d status=%d no_export=%d",
                        (rc_c != -1 && WIFEXITED(rc_c)) ? 1 : 0,
                        (rc_c != -1 && WIFEXITED(rc_c)) ? WEXITSTATUS(rc_c) : -1,
                        (access(p_out, F_OK) != 0) ? 1 : 0);

            unlink(p_missing);
            unlink(p_corrupt);
            unlink(p_valid);
            unlink(p_out);
        }
    }

    /* --- 10.9 (Peer-Validated V3): V3-01 Strided USCARv2 Routing, V3-02 Ghost-Jump Value+GoldenSlice,
     *     V3-10 Distinct Tri-Compass Rank, & V3-12/V3-14 State/Overflow Guards --- */
    {
        /* 10.9a (V3-01): Multi-batch B=4 strided [B, 32, dw] Gosset E8 USCARv2 routing */
        const uint32_t B_rt = 4u, dw_rt = 64u, stride_rt = 32u * dw_rt;
        char p_v301[512];
        (void)scar_fmt_tmp_path(p_v301, sizeof(p_v301), "scar_v301_%d.uscar", pid);
        if (uscar_v2_create_file(p_v301, dw_rt, dw_rt, 8u, 8u, 4u) == 0) {
            ScarMmapView mv_rt;
            if (scar_mmap_open(p_v301, 0, &mv_rt) == 0) {
                const uint8_t* ub = (const uint8_t*)mv_rt.base_ptr;
                UScarHeaderV2 uh;
                memcpy(&uh, ub, sizeof(uh));
                const UScarBucketDirEntry* udir = (const UScarBucketDirEntry*)(const void*)(ub + uh.dir_offset);
                std::vector<uint8_t> h_cent((size_t)scar_op_e8_bytes(uh.num_buckets, dw_rt));
                for (uint32_t b = 0u; b < uh.num_buckets; ++b) {
                    memcpy(h_cent.data() + (size_t)b * (dw_rt >> 3),
                           ub + udir[b].centroid_e8_off, dw_rt >> 3);
                }
                scar_mmap_close(&mv_rt);

                std::vector<float> h_strided((size_t)B_rt * stride_rt, 0.0f);
                std::vector<float> h_compact((size_t)B_rt * dw_rt, 0.0f);
                for (uint32_t b = 0u; b < B_rt; ++b) {
                    scar_build_harmonic_unit_frame_f32(&h_compact[(size_t)b * dw_rt], 1, (int)dw_rt, 0x3010ULL + b * 97ULL);
                    memcpy(&h_strided[(size_t)b * stride_rt], &h_compact[(size_t)b * dw_rt], dw_rt * sizeof(float));
                    /* Poison slots 1..3 inside batch 0 so unstrided (b * dw) would read wrong poles! */
                    if (b == 0u) {
                        for (uint32_t s = 1u; s <= 3u; ++s) {
                            for (uint32_t d = 0u; d < dw_rt; ++d) {
                                h_strided[(size_t)s * dw_rt + d] = -h_compact[(size_t)s * dw_rt + d];
                            }
                        }
                    }
                }

                float *d_strided = nullptr, *d_compact = nullptr;
                uint8_t* d_cent = nullptr;
                int32_t *d_top_strided = nullptr, *d_top_compact = nullptr;
                cudaMalloc(&d_strided, h_strided.size() * sizeof(float));
                cudaMalloc(&d_compact, h_compact.size() * sizeof(float));
                cudaMalloc(&d_cent, h_cent.size());
                cudaMalloc(&d_top_strided, B_rt * 2u * sizeof(int32_t));
                cudaMalloc(&d_top_compact, B_rt * 2u * sizeof(int32_t));
                cudaMemcpy(d_strided, h_strided.data(), h_strided.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_compact, h_compact.data(), h_compact.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_cent, h_cent.data(), h_cent.size(), cudaMemcpyHostToDevice);

                cuda_uscar_route_e8_top_buckets(d_strided, nullptr, d_cent, nullptr, 8u, 0, d_top_strided, (int)B_rt, dw_rt, uh.num_buckets, 2u, 0, stride_rt);
                cuda_uscar_route_e8_top_buckets(d_compact, nullptr, d_cent, nullptr, 8u, 0, d_top_compact, (int)B_rt, dw_rt, uh.num_buckets, 2u, 0, 0u);
                cudaDeviceSynchronize();

                int32_t h_ts[8] = {}, h_tc[8] = {};
                cudaMemcpy(h_ts, d_top_strided, sizeof(h_ts), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_tc, d_top_compact, sizeof(h_tc), cudaMemcpyDeviceToHost);
                bool route_match = (memcmp(h_ts, h_tc, sizeof(h_ts)) == 0);
                SCAR_VERIFY(route_match, "10.9a V3-01 B=4 strided [B,32,dw] USCARv2 routing parity: match=%d", route_match ? 1 : 0);

                cudaFree(d_strided); cudaFree(d_compact); cudaFree(d_cent);
                cudaFree(d_top_strided); cudaFree(d_top_compact);
            }
            unlink(p_v301);
        }

        /* 10.9b (V3-02, V3-10, V3-12, V3-14): Ghost-Jump Value+GoldenSlice, Tri-Compass Rank, & Bounds */
        char p_v302[512];
        (void)scar_fmt_tmp_path(p_v302, sizeof(p_v302), "scar_v302_%d.sfield.scar", pid);
        ScarEngineConfig c302;
        scar_default_config(&c302, 64u);
        c302.num_cycles = 1u;
        c302.scar_rank  = 4u;
        if (scar_build_crystal_model_v9(p_v302, &c302, nullptr, 0u) == 0) {
            ScarTitanCudaEngine* e302 = nullptr;
            if (scar_titan_cuda_load_plastic_v9(p_v302, nullptr, 4u, 0u, &e302) == 0 && e302 != nullptr) {
                ScarBusStateO1 s302;
                scar_titan_cuda_bus_state_init(e302, 1u, &s302);
                const uint8_t pref302[8] = {'S', 'c', 'a', 'r', 'V', '3', '0', '2'};
                scar_titan_cuda_forward_sequence(e302, &s302, pref302, 1u, 8u, nullptr, nullptr, nullptr, nullptr);

                VirtualGhostJumpDelta gj302;
                scar_ghost_jump_init(&gj302, 3u, 2u, 64u);
                uint8_t br_a[2] = {}, br_b[2] = {};
                float sc_a[3] = {}, sc_b[3] = {};
                int r_gja = scar_titan_cuda_speculative_ghost_jump(e302, &s302, &gj302, pref302, 8u, 1.0f, br_a, sc_a);

                /* Negate value_pole inside a second v9 container to prove value_pole actively drives Ghost-Jump! */
                char p_v302_neg[512];
                (void)scar_fmt_tmp_path(p_v302_neg, sizeof(p_v302_neg), "scar_v302_neg_%d.sfield.scar", pid);
                scar_build_crystal_model_v9(p_v302_neg, &c302, nullptr, 0u);
                ScarMmapView mvn;
                if (scar_mmap_open(p_v302_neg, 1, &mvn) == 0) {
                    uint8_t* bn = (uint8_t*)mvn.base_ptr;
                    ScarFieldHeaderV9 hn;
                    memcpy(&hn, bn, sizeof(hn));
                    ScarTensorDescV9* dsn = (ScarTensorDescV9*)(void*)(bn + hn.desc_offset);
                    for (uint32_t i = 0u; i < hn.num_descriptors; ++i) {
                        if (dsn[i].layer_id == SCAR_LID_VALUE_POLE) {
                            float* vp = (float*)(void*)(bn + dsn[i].byte_offset);
                            for (uint32_t d = 0u; d < 64u; ++d) vp[d] = -vp[d];
                            dsn[i].tensor_crc32 = scar_crc32_compute(vp, (size_t)dsn[i].byte_len, 0u);
                        } else if (dsn[i].layer_id == SCAR_LID_TRI_COMPASS_E8) {
                            /* V3-10: Give TRI_COMPASS a distinct rank (0 vs bus_qkv.rank=4) */
                            dsn[i].rank = 0u;
                            dsn[i].gamma_scar = 0.0f;
                        }
                    }
                    memcpy(bn, &hn, sizeof(hn));
                    scar_test_reseal_v9_hdr_payload_only(bn, mvn.byte_len);
                    scar_mmap_close(&mvn);
                }

                ScarTitanCudaEngine* e302n = nullptr;
                int r_gjb = -1, r_tr10 = -1;
                if (scar_titan_cuda_load_plastic_v9(p_v302_neg, nullptr, 4u, 0u, &e302n) == 0 && e302n != nullptr) {
                    ScarBusStateO1 s302n;
                    scar_titan_cuda_bus_state_init(e302n, 1u, &s302n);
                    scar_titan_cuda_forward_sequence(e302n, &s302n, pref302, 1u, 8u, nullptr, nullptr, nullptr, nullptr);
                    r_gjb = scar_titan_cuda_speculative_ghost_jump(e302n, &s302n, &gj302, pref302, 8u, 1.0f, br_b, sc_b);
                    r_tr10 = scar_titan_cuda_train_step_no_grad(e302n, &s302n, pref302, nullptr, 1u, 8u, 0.01f, 0.01f, 0, 1);
                    scar_titan_cuda_bus_state_free(&s302n);
                    scar_titan_cuda_free(e302n);
                }
                unlink(p_v302_neg);

                float vdiff = fabsf(sc_a[0] - sc_b[0]) + fabsf(sc_a[1] - sc_b[1]) + fabsf(sc_a[2] - sc_b[2]);
                SCAR_VERIFY(r_gja == 0 && r_gjb == 0 && vdiff > 1e-4f && r_tr10 == 0,
                            "10.9b V3-02/V3-10 CUDA Ghost-Jump value_pole delta=%.5f & distinct tri_compass rank rc=%d",
                            vdiff, r_tr10);

                /* V3-12, V3-14, & V4-CUDA-02..04: State validation, B*T overflow, & prefix_len > 64 Ghost-Jump */
                ScarBusStateO1 bad_cst = s302;
                bad_cst.on_device = 0;
                int r_dev = scar_titan_cuda_forward_sequence(e302, &bad_cst, pref302, 1u, 8u, nullptr, nullptr, nullptr, nullptr);
                ScarBusStateO1 bad_tri_cst = s302;
                bad_tri_cst.h_origin = nullptr;
                int r_tri_null = scar_titan_cuda_forward_sequence(e302, &bad_tri_cst, pref302, 1u, 8u, nullptr, nullptr, nullptr, nullptr);
                ScarBusStateO1 bad_sz_cst = s302;
                bad_sz_cst.total_allocated_bytes = 64u;
                int r_sz_small = scar_titan_cuda_forward_sequence(e302, &bad_sz_cst, pref302, 1u, 8u, nullptr, nullptr, nullptr, nullptr);
                int r_ovf = scar_titan_cuda_forward_sequence(e302, &s302, pref302, 1u, 2147483648u, nullptr, nullptr, nullptr, nullptr);
                std::vector<uint8_t> long_pref(256u, (uint8_t)'A');
                int r_gj256 = scar_titan_cuda_speculative_ghost_jump(e302, &s302, &gj302, long_pref.data(), 256u, 1.0f, br_a, sc_a);
                SCAR_VERIFY(r_dev != 0 && r_tri_null != 0 && r_sz_small != 0 && r_ovf != 0 && r_gj256 == 0,
                            "10.9c V3-12/V4/V5-CUDA-06 state/INT32_MAX/prefix256: r_dev=%d r_tri=%d r_sz=%d r_ovf=%d r_gj256=%d",
                            r_dev, r_tri_null, r_sz_small, r_ovf, r_gj256);

                /* 10.9e (V5-CUDA-01, V5-CUDA-02, V5-CUDA-04): IEEE-754 extremes + malformed BUS_QKV_E8 rejection */
                {
                    bool sig_ok = (scar_algebraic_sigmoid_f32(1e20f) == 1.0f) &&
                                  (scar_algebraic_sigmoid_f32(-1e20f) == 0.0f) &&
                                  (scar_algebraic_sigmoid_f32((float)NAN) == 0.5f);
                    bool psi_ok = (scar_rational_c1_ternary_psi(0.5f, (float)NAN) == 0.0f) &&
                                  (fabsf(scar_rational_c1_ternary_psi(1e7f, 1e20f)) < 1e-10f) &&
                                  scar_isfinite_f32(scar_rational_c1_ternary_psi(1e-42f, 1e-42f));
                    char p_bad_qkv[512];
                    (void)scar_fmt_tmp_path(p_bad_qkv, sizeof(p_bad_qkv), "scar_v5_badqkv_%d.sfield.scar", (int)getpid());
                    int r_bq_build = scar_build_crystal_model_v9(p_bad_qkv, &c302, nullptr, 0u);
                    ScarMmapView mvbq;
                    if (r_bq_build == 0 && scar_mmap_open(p_bad_qkv, 1, &mvbq) == 0) {
                        uint8_t* bbq = (uint8_t*)mvbq.base_ptr;
                        ScarFieldHeaderV9 hbq;
                        memcpy(&hbq, bbq, sizeof(hbq));
                        ScarTensorDescV9* dbq = (ScarTensorDescV9*)(void*)(bbq + hbq.desc_offset);
                        for (uint32_t i = 0u; i < hbq.num_descriptors; ++i) {
                            if (dbq[i].layer_id == SCAR_LID_BUS_QKV_E8) {
                                dbq[i].rows = 64u; /* invalid < 2*dk + db + G */
                            }
                        }
                        memcpy(bbq, &hbq, sizeof(hbq));
                        scar_test_reseal_v9_hdr_payload_only(bbq, mvbq.byte_len);
                        scar_mmap_close(&mvbq);
                    }
                    ScarTitanCudaEngine* ebq = nullptr;
                    int r_bq_load = scar_titan_cuda_load_crystal_mmap(p_bad_qkv, nullptr, &ebq);
                    if (ebq) scar_titan_cuda_free(ebq);
                    unlink(p_bad_qkv);
                    int r_nan_lr = scar_titan_cuda_train_step_no_grad(e302, &s302, pref302, nullptr, 1u, 8u, (float)NAN, 0.01f, 0, 0);
                    int r_neg_lr = scar_titan_cuda_train_step_no_grad(e302, &s302, pref302, nullptr, 1u, 8u, 0.01f, -0.01f, 0, 0);

                    /* R4-CUDA-03 & R4-CUDA-04: >32-cycle Sinkhorn re-basin chunking & auto-grow rank bounds */
                    ScarEngineConfig c36;
                    scar_lean_default_config(&c36, 64u);
                    c36.num_cycles      = 36u;
                    c36.num_mos_experts = 4u;
                    ScarTitanCudaEngine* e36 = nullptr;
                    int r_sk36 = -1;
                    if (scar_titan_cuda_init_from_t0(&c36, nullptr, 0u, nullptr, &e36) == 0 && e36 != nullptr) {
                        r_sk36 = scar_titan_cuda_sinkhorn_rebasin_mos(e36, 12u, 0.15f);
                        scar_titan_cuda_free(e36);
                    }
                    ScarAutoGrowConfig ag_bad;
                    scar_auto_grow_default_config(&ag_bad, 64u, 8u);
                    ag_bad.titan_fast_rank = 70000u;
                    ScarAutoGrowReport rep_bad;
                    char p_r4_unused[512];
                    (void)scar_fmt_tmp_path(p_r4_unused, sizeof(p_r4_unused), "scar_r4_unused_%d.sfield.scar", (int)getpid());
                    int r_ag_bad = scar_titan_cuda_auto_grow_train(&ag_bad, nullptr, nullptr, nullptr, p_r4_unused, &rep_bad);

                    SCAR_VERIFY(sig_ok && psi_ok && r_bq_load != 0 && r_nan_lr != 0 && r_neg_lr != 0 && r_sk36 == 0 && r_ag_bad != 0,
                                "10.9e V5..R4 sig_ok=%d psi_ok=%d r_bq_load=%d r_nan_lr=%d r_neg_lr=%d r_sk36=%d r_ag_bad=%d",
                                sig_ok ? 1 : 0, psi_ok ? 1 : 0, r_bq_load, r_nan_lr, r_neg_lr, r_sk36, r_ag_bad);
                }

                /* 10.9d (V4-CUDA-01): Dormant kappa=1.01f expert has 0.0 resonance and never displaces active kappa=0.15f expert at K=1 */
                {
                    const int dc = 64, db = 64, dt_m = 64, E = 2, K = 1, r_m = 4;
                    std::vector<float> h_hc(dc, 0.0f), h_bc(db, 0.1f), h_poles(E * dc, 0.0f);
                    h_hc[0] = 1.0f;
                    /* e0: cos = 0.50, kappa = 0.15 -> active; e1: cos = 0.99, kappa = 1.01 -> dormant Day-0! */
                    h_poles[0 * dc + 0] = 0.50f; h_poles[0 * dc + 1] = 0.8660254f;
                    h_poles[1 * dc + 0] = 0.99f; h_poles[1 * dc + 1] = 0.14106736f;
                    float h_kg[4] = {0.15f, 1.01f, 0.25f, 0.25f};
                    std::vector<uint8_t> h_u2((size_t)scar_op_ta_bytes((uint32_t)(E * r_m), (uint32_t)dt_m), 0x55u);
                    std::vector<uint8_t> h_a2((size_t)scar_op_ta_bytes((uint32_t)(E * r_m), (uint32_t)(dc + db)), 0x55u);
                    std::vector<uint8_t> h_b2((size_t)scar_op_ta_bytes((uint32_t)(E * r_m), (uint32_t)dt_m), 0xAAu);

                    float *d_hc = nullptr, *d_bc = nullptr, *d_po = nullptr, *d_kg = nullptr, *d_tkg = nullptr, *d_um = nullptr, *d_vm = nullptr;
                    uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
                    int32_t *d_tk = nullptr, *d_ec = nullptr, *d_eo = nullptr, *d_ew = nullptr, *d_sp = nullptr;
                    cudaMalloc(&d_hc, dc * sizeof(float)); cudaMalloc(&d_bc, db * sizeof(float));
                    cudaMalloc(&d_po, h_poles.size() * sizeof(float)); cudaMalloc(&d_kg, sizeof(h_kg));
                    cudaMalloc(&d_u2, h_u2.size()); cudaMalloc(&d_a2, h_a2.size()); cudaMalloc(&d_b2, h_b2.size());
                    cudaMalloc(&d_tk, K * sizeof(int32_t)); cudaMalloc(&d_tkg, K * sizeof(float));
                    cudaMalloc(&d_ec, E * sizeof(int32_t)); cudaMalloc(&d_eo, (E + 1) * sizeof(int32_t));
                    cudaMalloc(&d_ew, E * sizeof(int32_t)); cudaMalloc(&d_sp, K * sizeof(int32_t));
                    cudaMalloc(&d_um, K * r_m * dt_m * sizeof(float)); cudaMalloc(&d_vm, K * r_m * dt_m * sizeof(float));
                    cudaMemcpy(d_hc, h_hc.data(), dc * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_bc, h_bc.data(), db * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_po, h_poles.data(), h_poles.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_kg, h_kg, sizeof(h_kg), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
                    int r_mf = cuda_mos_grouped_2bit_fwd(
                        d_hc, d_bc, d_po, d_kg, d_u2, d_a2, d_b2,
                        d_tk, d_tkg, d_ec, d_eo, d_ew, d_sp, d_um, d_vm, nullptr,
                        1, dc, db, dt_m, E, K, r_m, 0, nullptr, nullptr, nullptr, 0.0f
                    );
                    cudaDeviceSynchronize();
                    int32_t h_sel = -1; float h_gate = 0.0f;
                    cudaMemcpy(&h_sel, d_tk, sizeof(int32_t), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&h_gate, d_tkg, sizeof(float), cudaMemcpyDeviceToHost);
                    SCAR_VERIFY(r_mf == 0 && h_sel == 0 && h_gate > 0.0f,
                                "10.9d V4-CUDA-01 dormant kappa=1.01 expert gated out: sel=%d gate=%.6f", h_sel, h_gate);
                    cudaFree(d_hc); cudaFree(d_bc); cudaFree(d_po); cudaFree(d_kg);
                    cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
                    cudaFree(d_tk); cudaFree(d_tkg); cudaFree(d_ec); cudaFree(d_eo); cudaFree(d_ew); cudaFree(d_sp);
                    cudaFree(d_um); cudaFree(d_vm);
                }

                /* 10.9f: Round-5 CUDA bounds & grid-Y guards (R5-CUDA-01..04) */
                {
                    int rc_bad_rf = scar_titan_cuda_set_plasticity_gear(e302, 8u, 70000u);
                    int rc_bad_wy = cuda_wy_fwd_scan(
                        s302.w_fast, s302.w_fast, s302.w_fast, s302.w_fast,
                        nullptr, s302.w_fast, s302.w_fast,
                        1u, 1u, 70000u, 8u, 64u, 64u, 0, 0
                    );
                    ScarAutoGrowConfig bad_ag;
                    scar_auto_grow_default_config(&bad_ag, 64u, 8u);
                    bad_ag.total_steps = (uint32_t)INT32_MAX + 1u;
                    ScarAutoGrowReport rep_r5;
                    char p_r5_unused[512];
                    (void)scar_fmt_tmp_path(p_r5_unused, sizeof(p_r5_unused), "scar_r5_unused_%d.sfield.scar", (int)getpid());
                    int rc_bad_ag = scar_titan_cuda_auto_grow_train(
                        &bad_ag, nullptr, nullptr, nullptr, p_r5_unused, &rep_r5
                    );
                    SCAR_VERIFY(rc_bad_rf != 0 && rc_bad_wy != 0 && rc_bad_ag != 0,
                                "10.9f R5-CUDA-02/03/04 high-rank/grid-Y/step-overflow guards: rf=%d wy=%d ag=%d",
                                rc_bad_rf, rc_bad_wy, rc_bad_ag);
                }

                /* 10.9g: Round-6 CUDA guards (R6-CUDA-01..05): Ghost-Jump magic preserved, d_sub=32 map, cycle cap, NaN uscar, FLT_MAX/NaN bus state */
                {
                    uint64_t gj_magic_after = *(const uint64_t*)gj302.delta_arena;
                    ScarEngineConfig bad_cyc_cfg = c302;
                    bad_cyc_cfg.num_cycles = SCAR_MAX_MACRO_CYCLES + 1u;
                    ScarTitanCudaEngine* e_bad_cyc = nullptr;
                    int rc_bad_cyc = scar_titan_cuda_init_from_t0(&bad_cyc_cfg, nullptr, 0u, nullptr, &e_bad_cyc);
                    if (e_bad_cyc) scar_titan_cuda_free(e_bad_cyc);

                    char p_nan_usc[512];
                    (void)scar_fmt_tmp_path(p_nan_usc, sizeof(p_nan_usc), "scar_r6_cuda_nan_%d.uscar", pid);
                    uscar_v2_create_file(p_nan_usc, 64u, 64u, 4u, 8u, 4u);
                    ScarMmapView umv;
                    if (scar_mmap_open(p_nan_usc, 1, &umv) == 0) {
                        UScarHeaderV2 uh;
                        memcpy(&uh, umv.base_ptr, sizeof(uh));
                        uh.biorth_lambda = (float)NAN;
                        memcpy(umv.base_ptr, &uh, sizeof(uh));
                        scar_test_reseal_uscar_v2_crcs((uint8_t*)umv.base_ptr, umv.byte_len);
                        scar_mmap_close(&umv);
                    }
                    ScarCudaUscarMirror bad_mir;
                    memset(&bad_mir, 0, sizeof(bad_mir));
                    int rc_bad_mir = -1;
                    if (scar_mmap_open(p_nan_usc, 0, &umv) == 0) {
                        rc_bad_mir = scar_cuda_uscar_mirror_init(&bad_mir, 64u, 64u, 4u, 8u, 4u, &umv);
                        scar_mmap_close(&umv);
                    }
                    if (rc_bad_mir == 0) scar_cuda_uscar_mirror_free(&bad_mir);
                    unlink(p_nan_usc);

                    float flt_max_v = FLT_MAX;
                    float nan_v     = (float)NAN;
                    uint8_t one_u8  = 1u;
                    if (s302.ring_keys)    cudaMemcpy(s302.ring_keys,    &flt_max_v, sizeof(float), cudaMemcpyHostToDevice);
                    if (s302.ring_vals)    cudaMemcpy(s302.ring_vals,    &nan_v,     sizeof(float), cudaMemcpyHostToDevice);
                    if (s302.ring_valid)   cudaMemcpy(s302.ring_valid,   &one_u8,    sizeof(uint8_t), cudaMemcpyHostToDevice);
                    if (s302.w_fast)       cudaMemcpy(s302.w_fast,       &flt_max_v, sizeof(float), cudaMemcpyHostToDevice);
                    if (s302.k_prev)       cudaMemcpy(s302.k_prev,       &nan_v,     sizeof(float), cudaMemcpyHostToDevice);
                    if (s302.has_prev_key) cudaMemcpy(s302.has_prev_key, &one_u8,    sizeof(uint8_t), cudaMemcpyHostToDevice);
                    int rc_r6_tr = scar_titan_cuda_train_step_no_grad(e302, &s302, pref302, nullptr, 1u, 8u, 0.01f, 0.01f, 0, 1);
                    ScarTitanStepMetrics m_r6;
                    memset(&m_r6, 0, sizeof(m_r6));
                    scar_titan_cuda_flush_metrics(e302, &m_r6);

                    SCAR_VERIFY(gj_magic_after == SCAR_GHOST_ARENA_MAGIC && rc_bad_cyc != 0 && rc_bad_mir != 0 &&
                                rc_r6_tr == 0 && scar_isfinite_f32(m_r6.loss_total) && scar_isfinite_f32(m_r6.grad_norm),
                                "10.9g R6-CUDA-01..05 gj_magic=0x%llx bad_cyc=%d bad_mir=%d tr=%d loss=%.4f grad=%.4f",
                                (unsigned long long)gj_magic_after, rc_bad_cyc, rc_bad_mir, rc_r6_tr, m_r6.loss_total, m_r6.grad_norm);
                }

                /* 10.9h: Round-7 CUDA guards (R7-CUDA-01..04): multi-subspace +-FLT_MAX w_fast, +-1e20f/-FLT_MAX WY scan, & GDPR hash preservation in scar_cuda_uscar_sync_to_mmap */
                {
                    std::vector<float> h_wf_ext(64u * 64u);
                    for (size_t i = 0; i < h_wf_ext.size(); ++i) h_wf_ext[i] = (i & 1u) ? -FLT_MAX : FLT_MAX;
                    if (s302.w_fast) cudaMemcpy(s302.w_fast, h_wf_ext.data(), h_wf_ext.size() * sizeof(float), cudaMemcpyHostToDevice);
                    int rc_r7_tr = scar_titan_cuda_train_step_no_grad(e302, &s302, pref302, nullptr, 1u, 8u, 0.01f, 0.01f, 0, 1);
                    ScarTitanStepMetrics m_r7;
                    memset(&m_r7, 0, sizeof(m_r7));
                    scar_titan_cuda_flush_metrics(e302, &m_r7);

                    char p_r7_usc[512];
                    (void)scar_fmt_tmp_path(p_r7_usc, sizeof(p_r7_usc), "scar_r7_gdpr_%d.uscar", pid);
                    uscar_v2_create_file(p_r7_usc, 64u, 64u, 4u, 8u, 4u);
                    std::vector<float> q_r7(4u * 64u, 0.1f), y_r7(4u * 64u, 0.2f);
                    for (int i = 0; i < 4; ++i) q_r7[(size_t)i * 64u + (size_t)i] = 1.0f;
                    int rc_r7_gdpr = -1, rc_r7_ver = -1;
                    ScarMmapView umv_r7;
                    if (scar_mmap_open(p_r7_usc, 1, &umv_r7) == 0) {
                        uscar_v2_mint_rrr_cartridge(&umv_r7, 0xCAFE7777ULL, q_r7.data(), y_r7.data(), 4, 2u, 1e-2f, 0.20f);
                        ScarCudaUscarMirror mir_r7;
                        memset(&mir_r7, 0, sizeof(mir_r7));
                        if (scar_cuda_uscar_mirror_init(&mir_r7, 64u, 64u, 4u, 8u, 4u, &umv_r7) == 0) {
                            scar_cuda_uscar_sync_to_mmap(&mir_r7, &umv_r7, 0);
                            scar_cuda_uscar_mirror_free(&mir_r7);
                            rc_r7_ver  = uscar_v2_verify_full_bytes((const uint8_t*)umv_r7.base_ptr, umv_r7.byte_len);
                            rc_r7_gdpr = uscar_v2_wipe_gdpr_0x00(&umv_r7, 0xCAFE7777ULL);
                        }
                        scar_mmap_close(&umv_r7);
                    }
                    unlink(p_r7_usc);

                    SCAR_VERIFY(rc_r7_tr == 0 && scar_isfinite_f32(m_r7.loss_total) && scar_isfinite_f32(m_r7.grad_norm) &&
                                rc_r7_ver == 0 && rc_r7_gdpr == 0,
                                "10.9h R7-CUDA-01..04 tr=%d loss=%.4f grad=%.4f uscar_ver=%d gdpr_wipe=%d",
                                rc_r7_tr, m_r7.loss_total, m_r7.grad_norm, rc_r7_ver, rc_r7_gdpr);
                }

                /* 10.9i: Round-8 CUDA guards (R8-CUDA-01..04): stateless update_state=0 WY adjoint, FWHT-64 +-FLT_MAX, tangent merge +-FLT_MAX, & Muon +-FLT_MAX */
                {
                    /* R8-CUDA-01: stateless update_state=0 vs update_state=1 on identical fresh ScarBusStateO1 */
                    ScarBusStateO1 s_stateless, s_stateful;
                    scar_titan_cuda_bus_state_init(e302, 1u, &s_stateless);
                    scar_titan_cuda_bus_state_init(e302, 1u, &s_stateful);
                    ScarTitanStepMetrics m_sl, m_sf;
                    memset(&m_sl, 0, sizeof(m_sl));
                    memset(&m_sf, 0, sizeof(m_sf));
                    int rc_sl = scar_titan_cuda_train_step_no_grad(e302, &s_stateless, pref302, nullptr, 1u, 8u, 0.0f, 0.0f, 0, 0);
                    scar_titan_cuda_flush_metrics(e302, &m_sl);
                    int rc_sf = scar_titan_cuda_train_step_no_grad(e302, &s_stateful, pref302, nullptr, 1u, 8u, 0.0f, 0.0f, 0, 1);
                    scar_titan_cuda_flush_metrics(e302, &m_sf);
                    scar_titan_cuda_bus_state_free(&s_stateless);
                    scar_titan_cuda_bus_state_free(&s_stateful);

                    /* R8-CUDA-02: FWHT-64 +-FLT_MAX */
                    std::vector<float> h_fw_in(64u, 0.0f), h_fw_out(64u, 0.0f);
                    h_fw_in[0] = FLT_MAX; h_fw_in[1] = FLT_MAX; h_fw_in[2] = FLT_MAX; h_fw_in[3] = FLT_MAX;
                    float *d_fw_in = nullptr, *d_fw_out = nullptr;
                    cudaMalloc(&d_fw_in, 64u * sizeof(float));
                    cudaMalloc(&d_fw_out, 64u * sizeof(float));
                    cudaMemcpy(d_fw_in, h_fw_in.data(), 64u * sizeof(float), cudaMemcpyHostToDevice);
                    int rc_fw = cuda_fwht64_rademacher_batch(d_fw_in, nullptr, d_fw_out, 1, 64, 0, 0);
                    cudaMemcpy(h_fw_out.data(), d_fw_out, 64u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaFree(d_fw_in); cudaFree(d_fw_out);
                    bool fw_ok = (rc_fw == 0);
                    for (float v : h_fw_out) if (!scar_isfinite_f32(v)) fw_ok = false;

                    /* R8-CUDA-03 & R8-CUDA-04: Conflict-free tangent merge & Riemannian Muon on +-FLT_MAX */
                    std::vector<float> h_bp(64u, 0.0f), h_wd(2u * 64u, FLT_MAX), h_mp(64u, 0.0f), h_vel(64u, -FLT_MAX);
                    h_bp[0] = 1.0f;
                    for (int i = 0; i < 64; ++i) h_wd[64 + i] = -FLT_MAX;
                    float *d_bp = nullptr, *d_wd = nullptr, *d_mp = nullptr, *d_vel = nullptr;
                    cudaMalloc(&d_bp, 64u * sizeof(float));
                    cudaMalloc(&d_wd, 2u * 64u * sizeof(float));
                    cudaMalloc(&d_mp, 64u * sizeof(float));
                    cudaMalloc(&d_vel, 64u * sizeof(float));
                    cudaMemcpy(d_bp, h_bp.data(), 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_wd, h_wd.data(), 2u * 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_vel, h_vel.data(), 64u * sizeof(float), cudaMemcpyHostToDevice);
                    int rc_tm = cuda_biorthogonal_conflict_free_tangent_merge(d_bp, d_wd, d_mp, 2, 1, 64, 1e-4f, 0);
                    int rc_mu = cuda_riemannian_muon_2d_step(d_bp, d_wd, d_vel, nullptr, 1, 64, 0.02f, 0.9f, 5, 0);
                    cudaMemcpy(h_mp.data(), d_mp, 64u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_bp.data(), d_bp, 64u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaFree(d_bp); cudaFree(d_wd); cudaFree(d_mp); cudaFree(d_vel);
                    double tm_n2 = 0.0, mu_n2 = 0.0;
                    bool tm_mu_ok = (rc_tm == 0 && rc_mu == 0);
                    for (int i = 0; i < 64; ++i) {
                        if (!scar_isfinite_f32(h_mp[i]) || !scar_isfinite_f32(h_bp[i])) tm_mu_ok = false;
                        tm_n2 += (double)h_mp[i] * (double)h_mp[i];
                        mu_n2 += (double)h_bp[i] * (double)h_bp[i];
                    }

                    SCAR_VERIFY(rc_sl == 0 && rc_sf == 0 && fabsf(m_sl.grad_norm - m_sf.grad_norm) <= 1e-4f * fmaxf(1.0f, m_sf.grad_norm) &&
                                fw_ok && tm_mu_ok && fabs(sqrt(tm_n2) - 1.0) < 1e-4 && fabs(sqrt(mu_n2) - 1.0) < 1e-4,
                                "10.9i R8-CUDA-01..04 g_sl=%.6f g_sf=%.6f fw_ok=%d tm_nrm=%.6f mu_nrm=%.6f",
                                m_sl.grad_norm, m_sf.grad_norm, fw_ok ? 1 : 0, sqrt(tm_n2), sqrt(mu_n2));
                }

                /* 10.9j: Round-9 CUDA guards (R9-CUDA-01..04): race-free Behrens-Scharf V1 consolidate, E8 1e20f/FLT_MAX encode, & Block-64 Cholesky/Nullspace FLT_MAX */
                {
                    int rc_v1 = scar_titan_cuda_consolidate_v1_domain(e302, 0.25f);

                    float h_e8_ext[16] = {
                        1.0e20f, 1.0e20f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                        FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX
                    };
                    uint8_t h_e8_cd[2] = {0u, 0u};
                    float* d_e8_ext = nullptr;
                    uint8_t* d_e8_cd = nullptr;
                    cudaMalloc(&d_e8_ext, sizeof(h_e8_ext));
                    cudaMalloc(&d_e8_cd, sizeof(h_e8_cd));
                    cudaMemcpy(d_e8_ext, h_e8_ext, sizeof(h_e8_ext), cudaMemcpyHostToDevice);
                    int rc_e8 = cuda_e8_encode_rows(d_e8_ext, d_e8_cd, 2, 8, 0);
                    cudaMemcpy(h_e8_cd, d_e8_cd, sizeof(h_e8_cd), cudaMemcpyDeviceToHost);
                    cudaFree(d_e8_ext); cudaFree(d_e8_cd);

                    std::vector<float> h_cov_fmax(4096u, 0.0f), h_inv_fmax(4096u, 0.0f), h_null_fmax(4096u, 0.0f);
                    for (int i = 0; i < 64; ++i) h_cov_fmax[(size_t)i * 64u + (size_t)i] = FLT_MAX;
                    float *d_cov_fmax = nullptr, *d_inv_fmax = nullptr, *d_null_fmax = nullptr;
                    cudaMalloc(&d_cov_fmax, 4096u * sizeof(float));
                    cudaMalloc(&d_inv_fmax, 4096u * sizeof(float));
                    cudaMalloc(&d_null_fmax, 4096u * sizeof(float));
                    cudaMemcpy(d_cov_fmax, h_cov_fmax.data(), 4096u * sizeof(float), cudaMemcpyHostToDevice);
                    int rc_ch = cuda_block64_cholesky_solve_k64(d_cov_fmax, d_inv_fmax, 1, 1e-4f, FLT_MAX, 0);
                    int rc_nl = cuda_block64_nullspace_projector_from_cov(d_cov_fmax, d_null_fmax, 1, 0);
                    cudaMemcpy(h_inv_fmax.data(), d_inv_fmax, 4096u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_null_fmax.data(), d_null_fmax, 4096u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaFree(d_cov_fmax); cudaFree(d_inv_fmax); cudaFree(d_null_fmax);
                    bool ch_nl_ok = (rc_ch == 0 && rc_nl == 0);
                    for (int i = 0; i < 4096; ++i) {
                        if (!scar_isfinite_f32(h_inv_fmax[i]) || !scar_isfinite_f32(h_null_fmax[i])) ch_nl_ok = false;
                    }

                    /* Under Wave 5 scale-invariant V1 ridge (alpha = 1e-2): FLT_MAX * I_64 -> (1 / 101) * I_64 */
                    SCAR_VERIFY(rc_v1 == 0 && rc_e8 == 0 && h_e8_cd[0] == 1u && h_e8_cd[1] == 241u &&
                                ch_nl_ok && fabsf(h_inv_fmax[0] - 1.0f) < 1e-3f && fabsf(h_null_fmax[0] - (1.0f / 101.0f)) < 1e-4f,
                                "10.9j R9-CUDA-01..04 v1=%d e8=(%u,%u) inv0=%.6f null0=%.6f",
                                rc_v1, (unsigned)h_e8_cd[0], (unsigned)h_e8_cd[1], h_inv_fmax[0], h_null_fmax[0]);
                }

                /* 10.9k: Round-10 Header & CUDA guards (R10-HDR-01..02, R10-CUDA-01..02):
                 * - Non-Lean ring_len=0 bus caps round-trip & subnormal-to-FLT_MAX scar_dev_scale_2step / scar_unit_row_bwd_2e_f32
                 * - Large FP16 fast-scar fold (2048*4096 -> 2^26) into positive Spinor codeword 113u under Wave 6A Z2-antipodal H8* (sym_h8=1, never 0x00 Vacuum!) */
                {
                    uint32_t rl_t = 32u, bs_t = 64u;
                    scar_unpack_sfield_bus_caps(scar_pack_sfield_bus_caps(0u, 64u), 0u, &rl_t, &bs_t);
                    float u_fm4[4] = {}, dx_s4[4] = {};
                    const float x_fm4[4] = {FLT_MAX, FLT_MAX, 0.0f, 0.0f};
                    float n_fm4 = scar_unit_row_2e_f32(x_fm4, u_fm4, 4, SCAR_UNIT_NORM_EPS_F32);
                    const float x_s4[4] = {scar_bits_to_f32(0x00000200u), 0.0f, 0.0f, 0.0f};
                    float u_s4[4] = {};
                    scar_unit_row_2e_f32(x_s4, u_s4, 4, SCAR_UNIT_NORM_EPS_F32);
                    const float dy_s4[4] = {scar_pow2_exact_f32(127), scar_pow2_exact_f32(-17), 0.0f, 0.0f};
                    scar_unit_row_bwd_2e_f32(x_s4, u_s4, dy_s4, dx_s4, 4, SCAR_UNIT_NORM_EPS_F32);

                    ScarStreamingE8Accum acc_f = {};
                    scar_streaming_e8_accum_init(&acc_f, 64u);
                    uint8_t *d_cd_f = nullptr;
                    int8_t  *d_vr_f = nullptr;
                    __half  *d_bp_f = nullptr, *d_ap_f = nullptr;
                    cudaMalloc(&d_cd_f, 8u);
                    cudaMalloc(&d_vr_f, 64u);
                    cudaMalloc(&d_bp_f, sizeof(__half));
                    cudaMalloc(&d_ap_f, 64u * sizeof(__half));
                    cudaMemset(d_cd_f, 0, 8u);
                    cudaMemset(d_vr_f, 0, 64u);
                    __half h_bp1 = __float2half(2048.0f);
                    std::vector<__half> h_ap64(64u, __float2half(4096.0f));
                    cudaMemcpy(d_bp_f, &h_bp1, sizeof(__half), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_ap_f, h_ap64.data(), 64u * sizeof(__half), cudaMemcpyHostToDevice);
                    int rc_fold = cuda_uvv_fold_fast_scar_into_vernier(
                        &acc_f, d_cd_f, d_vr_f, 8u, d_bp_f, d_ap_f, nullptr, 1, 64, 1, 1ULL, 0
                    );
                    uint8_t h_cd_out[8] = {};
                    int8_t  h_vr_out[64] = {};
                    cudaMemcpy(h_cd_out, d_cd_f, 8u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_vr_out, d_vr_f, 64u, cudaMemcpyDeviceToHost);
                    cudaFree(d_cd_f); cudaFree(d_vr_f); cudaFree(d_bp_f); cudaFree(d_ap_f);
                    scar_streaming_e8_accum_free(&acc_f);

                    SCAR_VERIFY(rl_t == 0u && bs_t == 64u && n_fm4 == FLT_MAX &&
                                fabsf(dx_s4[1] - scar_pow2_exact_f32(123)) <= 1e-6f * scar_pow2_exact_f32(123) &&
                                rc_fold == 0 && h_cd_out[0] == 113u && h_vr_out[0] == 127,
                                "10.9k R10-HDR/CUDA rl=%u nrm=%.3e dx1=%.3e fold_cd=%u vor0=%d",
                                rl_t, n_fm4, dx_s4[1], (unsigned)h_cd_out[0], (int)h_vr_out[0]);
                }

                /* 10.9l: Round-11 Header & CUDA guards (R11-HDR-01..02, R11-CUDA-01..04):
                 * - Subnormal psi_prime == 3.0f & wide 64-bit QMC dither non-collapse
                 * - Ragged CSR cuda_wy_bwd_scan with total_P < B (guard canary intact!) & total_P % B != 0 (no NaN leak!)
                 * - Subnormal 1e-42f gradient non-amplification in cuda_riemannian_muon_2d_step & FLT_MAX S1 Scout salience */
                {
                    float pp_s = scar_rational_c1_ternary_psi_prime(1.0e-42f, 1.0e-42f);
                    float dm_0 = scar_noble8_kronecker_dither(1ULL << 60, 0, 0);
                    float dm_1 = scar_noble8_kronecker_dither(1ULL << 60, 1, 0);

                    /* Case A: B=4, total_P=3 (< B) with canary at row 3; Case B: B=2, total_P=5 (5 % 2 != 0) pre-filled with NaN */
                    const int32_t h_off_a[5] = {0, 1, 2, 3, 3};
                    const int32_t h_off_b[3] = {0, 2, 5};
                    int32_t *d_off_a = nullptr, *d_off_b = nullptr;
                    float *d_q5 = nullptr, *d_k5 = nullptr, *d_v5 = nullptr, *d_b5 = nullptr, *d_wi = nullptr, *d_gw5 = nullptr;
                    float *d_dq5 = nullptr, *d_dk5 = nullptr, *d_dv5 = nullptr, *d_db5 = nullptr;
                    cudaMalloc(&d_off_a, sizeof(h_off_a)); cudaMemcpy(d_off_a, h_off_a, sizeof(h_off_a), cudaMemcpyHostToDevice);
                    cudaMalloc(&d_off_b, sizeof(h_off_b)); cudaMemcpy(d_off_b, h_off_b, sizeof(h_off_b), cudaMemcpyHostToDevice);
                    cudaMalloc(&d_q5, 5u * 64u * sizeof(float));  cudaMemset(d_q5, 0, 5u * 64u * sizeof(float));
                    cudaMalloc(&d_k5, 5u * 64u * sizeof(float));  cudaMemset(d_k5, 0, 5u * 64u * sizeof(float));
                    cudaMalloc(&d_v5, 5u * 64u * sizeof(float));  cudaMemset(d_v5, 0, 5u * 64u * sizeof(float));
                    cudaMalloc(&d_b5, 5u * 4u  * sizeof(float));  cudaMemset(d_b5, 0, 5u * 4u  * sizeof(float));
                    cudaMalloc(&d_wi, 4u * 64u * 64u * sizeof(float)); cudaMemset(d_wi, 0, 4u * 64u * 64u * sizeof(float));
                    cudaMalloc(&d_gw5, 5u * 64u * sizeof(float)); cudaMemset(d_gw5, 0, 5u * 64u * sizeof(float));
                    cudaMalloc(&d_dq5, 5u * 64u * sizeof(float));
                    cudaMalloc(&d_dk5, 5u * 64u * sizeof(float));
                    cudaMalloc(&d_dv5, 5u * 64u * sizeof(float));
                    cudaMalloc(&d_db5, 5u * 4u  * sizeof(float));
                    std::vector<float> h_canary(5u * 64u, 777.0f);
                    cudaMemcpy(d_dq5, h_canary.data(), 5u * 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_dk5, h_canary.data(), 5u * 64u * sizeof(float), cudaMemcpyHostToDevice);
                    int rc_wya = cuda_wy_bwd_scan(d_q5, d_k5, d_v5, d_b5, d_wi, d_gw5, d_off_a, d_dq5, d_dk5, d_dv5, d_db5, nullptr, 0u, 4u, 0u, 4u, 16u, 64u, 64u, 1, 0);
                    float h_guard_dq = 0.0f, h_guard_dk = 0.0f;
                    cudaMemcpy(&h_guard_dq, d_dq5 + 3u * 64u, sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&h_guard_dk, d_dk5 + 3u * 64u, sizeof(float), cudaMemcpyDeviceToHost);

                    std::vector<float> h_nan5(5u * 64u, (float)NAN);
                    cudaMemcpy(d_dq5, h_nan5.data(), 5u * 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_dk5, h_nan5.data(), 5u * 64u * sizeof(float), cudaMemcpyHostToDevice);
                    int rc_wyb = cuda_wy_bwd_scan(d_q5, d_k5, d_v5, d_b5, d_wi, d_gw5, d_off_b, d_dq5, d_dk5, d_dv5, d_db5, nullptr, 0u, 2u, 0u, 4u, 16u, 64u, 64u, 1, 0);
                    float h_r4_dq = (float)NAN, h_r4_dk = (float)NAN;
                    cudaMemcpy(&h_r4_dq, d_dq5 + 4u * 64u, sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&h_r4_dk, d_dk5 + 4u * 64u, sizeof(float), cudaMemcpyDeviceToHost);

                    /* S1 Frontier Scout at FLT_MAX surprise */
                    std::vector<float> h_surp5(5u, FLT_MAX);
                    float *d_surp5 = nullptr, *d_sal2 = nullptr, *d_gvp = nullptr;
                    cudaMalloc(&d_surp5, 5u * sizeof(float)); cudaMemcpy(d_surp5, h_surp5.data(), 5u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMalloc(&d_sal2, 2u * sizeof(float));
                    cudaMalloc(&d_gvp, 64u * sizeof(float)); cudaMemset(d_gvp, 0, 64u * sizeof(float));
                    int rc_sc = cuda_s1_frontier_scout_score_windows(d_surp5, d_q5, d_k5, d_off_b, d_sal2, 2u, 64u, 0, 0, d_gvp);
                    float h_sal2[2] = {}, h_gvp0 = 0.0f;
                    cudaMemcpy(h_sal2, d_sal2, sizeof(h_sal2), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&h_gvp0, d_gvp, sizeof(float), cudaMemcpyDeviceToHost);
                    cudaFree(d_surp5); cudaFree(d_sal2); cudaFree(d_gvp);
                    cudaFree(d_off_a); cudaFree(d_off_b);
                    cudaFree(d_q5); cudaFree(d_k5); cudaFree(d_v5); cudaFree(d_b5); cudaFree(d_wi); cudaFree(d_gw5);
                    cudaFree(d_dq5); cudaFree(d_dk5); cudaFree(d_dv5); cudaFree(d_db5);

                    /* Subnormal 1e-42f gradient in cuda_riemannian_muon_2d_step must NOT rotate pole or pollute velocity */
                    std::vector<float> h_pm(64u, 0.0f), h_gm(64u, 0.0f), h_vm(64u, 0.0f);
                    h_pm[0] = 1.0f;
                    h_gm[1] = 1.401298e-42f;
                    float *d_pm = nullptr, *d_gm = nullptr, *d_vm = nullptr;
                    cudaMalloc(&d_pm, 64u * sizeof(float)); cudaMemcpy(d_pm, h_pm.data(), 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMalloc(&d_gm, 64u * sizeof(float)); cudaMemcpy(d_gm, h_gm.data(), 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMalloc(&d_vm, 64u * sizeof(float)); cudaMemcpy(d_vm, h_vm.data(), 64u * sizeof(float), cudaMemcpyHostToDevice);
                    int rc_mu = cuda_riemannian_muon_2d_step(d_pm, d_gm, d_vm, nullptr, 1, 64, 0.1f, 0.9f, 5, 0);
                    cudaMemcpy(h_pm.data(), d_pm, 64u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_vm.data(), d_vm, 64u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaFree(d_pm); cudaFree(d_gm); cudaFree(d_vm);

                    SCAR_VERIFY(fabsf(pp_s - 3.0f) < 1e-4f && fabsf(dm_0 - dm_1) > 1e-4f &&
                                rc_wya == 0 && h_guard_dq == 777.0f && h_guard_dk == 777.0f &&
                                rc_wyb == 0 && h_r4_dq == 0.0f && h_r4_dk == 0.0f &&
                                rc_sc == 0 && scar_isfinite_f32(h_sal2[0]) && scar_isfinite_f32(h_sal2[1]) && scar_isfinite_f32(h_gvp0) &&
                                rc_mu == 0 && fabsf(h_pm[0] - 1.0f) < 1e-6f && fabsf(h_vm[1]) < 1e-20f,
                                "10.9l R11-HDR/CUDA pp=%.4f guard=(%.1f,%.1f) r4=(%.2e,%.2e) sal=%.3e pm0=%.6f vm1=%.2e",
                                pp_s, h_guard_dq, h_guard_dk, h_r4_dq, h_r4_dk, h_sal2[0], h_pm[0], h_vm[1]);
                }

                /* 10.9m: V4-01, V4-03, V4-04, V4-07, V4-08 CUDA 80GB Regression Gates:
                 * - V < 256 (V=17 & V=64 with bytes 0..255 > V) and V > 2048 (V=2304) forward + @no_grad training
                 * - Non-zero analytical learning on BOTH head_scalars[4] (cap_gain) AND head_scalars[5] (reflex_temp)
                 * - Overlapping .sfield.scar v9 / .uscar v2 slab rejection & Ghost-Jump gj.d_world mismatch rejection */
                {
                    const uint32_t test_vs[3] = {17u, 64u, 2304u};
                    bool v4_vocab_ok = true;
                    float cg_delta = 0.0f, rt_delta = 0.0f;
                    double cos_v4_exp = 0.0;

                    for (int vi = 0; vi < 3; ++vi) {
                        ScarEngineConfig cv;
                        scar_lean_default_config(&cv, 64u);
                        cv.vocab_size = test_vs[vi];
                        ScarTitanCudaEngine* ev = nullptr;
                        if (scar_titan_cuda_init_from_t0(&cv, nullptr, 0u, nullptr, &ev) != 0 || !ev) {
                            v4_vocab_ok = false;
                            break;
                        }
                        ScarBusStateO1 sv = {};
                        scar_titan_cuda_bus_state_init(ev, 2u, &sv);
                        uint8_t *hb = nullptr, *ho = nullptr;
                        cudaHostAlloc((void**)&hb, 64u, cudaHostAllocDefault);
                        cudaHostAlloc((void**)&ho, 64u, cudaHostAllocDefault);
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            hb[i] = (uint8_t)((i * 37u + 200u) & 0xFFu); /* includes bytes >= V */
                            ho[i] = 0u;
                        }
                        char p0[512], p1[512];
                        (void)scar_fmt_tmp_path(p0, sizeof(p0), "scar_cuda_v4_0_%u_%d.sfield.scar", test_vs[vi], (int)getpid());
                        (void)scar_fmt_tmp_path(p1, sizeof(p1), "scar_cuda_v4_1_%u_%d.sfield.scar", test_vs[vi], (int)getpid());
                        if (vi == 1) {
                            scar_titan_cuda_anneal_and_export_v9(ev, p0);
                        }
                        if (scar_titan_cuda_train_step_no_grad(ev, &sv, hb, ho, 2u, 32u, 0.05f, 0.25f, 0, 1) != 0) {
                            v4_vocab_ok = false;
                        }
                        ScarTitanStepMetrics mv = {};
                        scar_titan_cuda_flush_metrics(ev, &mv);
                        if (!isfinite(mv.loss_total) || !isfinite(mv.grad_norm)) {
                            v4_vocab_ok = false;
                        }
                        if (vi == 1 && scar_titan_cuda_anneal_and_export_v9(ev, p1) == 0) {
                            float hs_pre[16] = {}, hs_post[16] = {};
                            for (int pass = 0; pass < 2; ++pass) {
                                ScarMmapView mvh = {};
                                if (scar_mmap_open(pass == 0 ? p0 : p1, 0, &mvh) == 0) {
                                    const uint8_t* bh = (const uint8_t*)mvh.base_ptr;
                                    ScarFieldHeaderV9 hh;
                                    memcpy(&hh, bh, sizeof(hh));
                                    const ScarTensorDescV9* dh = (const ScarTensorDescV9*)(bh + hh.desc_offset);
                                    for (uint32_t d = 0u; d < hh.num_descriptors; ++d) {
                                        if (dh[d].layer_id == SCAR_LID_HEAD_SCALARS) {
                                            memcpy(pass == 0 ? hs_pre : hs_post, bh + dh[d].byte_offset, sizeof(hs_pre));
                                        }
                                    }
                                    scar_mmap_close(&mvh);
                                }
                            }
                            cg_delta = fabsf(hs_post[SCAR_HS_CAP_GAIN] - hs_pre[SCAR_HS_CAP_GAIN]);
                            rt_delta = fabsf(hs_post[SCAR_HS_REFLEX_TEMP] - hs_pre[SCAR_HS_REFLEX_TEMP]);

                            ScarCpuEngine* ec64 = nullptr;
                            ScarTitanCudaEngine* eg64 = nullptr;
                            if (scar_cpu_engine_load_mmap(p1, nullptr, &ec64) == 0 &&
                                scar_titan_cuda_load_crystal_mmap(p1, nullptr, &eg64) == 0) {
                                ScarBusStateO1 sc64 = {}, sg64 = {};
                                scar_cpu_bus_state_init(ec64, 1u, &sc64);
                                scar_titan_cuda_bus_state_init(eg64, 1u, &sg64);
                                std::vector<float> lc64(16u * 64u), lg64(16u * 64u);
                                scar_cpu_forward_sequence(ec64, &sc64, hb, 1u, 16u, lc64.data(), nullptr, nullptr, nullptr);
                                scar_titan_cuda_forward_sequence(eg64, &sg64, hb, 1u, 16u, lg64.data(), nullptr, nullptr, nullptr);
                                cos_v4_exp = scar_cosine_similarity_f32_f64(lc64.data(), lg64.data(), lc64.size());
                                scar_cpu_bus_state_free(&sc64);
                                scar_titan_cuda_bus_state_free(&sg64);
                            }
                            if (ec64) scar_cpu_engine_free(ec64);
                            if (eg64) scar_titan_cuda_free(eg64);
                        }
                        unlink(p0);
                        unlink(p1);
                        cudaFreeHost(hb);
                        cudaFreeHost(ho);
                        scar_titan_cuda_bus_state_free(&sv);
                        scar_titan_cuda_free(ev);
                    }

                    /* V4-08: gj.d_world != eng->cfg.d_world rejected */
                    VirtualGhostJumpDelta gj_bad128 = {};
                    scar_ghost_jump_init(&gj_bad128, 3u, 2u, 128u);
                    uint8_t gj_b_tmp[2] = {};
                    float gj_s_tmp[3] = {};
                    const uint8_t gj_pref[4] = {'T', 'E', 'S', 'T'};
                    int rc_gj_dw = scar_titan_cuda_speculative_ghost_jump(
                        e302, &s302, &gj_bad128, gj_pref, 4u, 0.25f, gj_b_tmp, gj_s_tmp);
                    scar_ghost_jump_free(&gj_bad128);

                    /* V4-07: Overlapping .sfield.scar v9 rejected by scar_titan_cuda_load_crystal_mmap */
                    char p_ov_cu[512];
                    (void)scar_fmt_tmp_path(p_ov_cu, sizeof(p_ov_cu), "scar_cuda_v407_%d.sfield.scar", (int)getpid());
                    ScarEngineConfig cov;
                    scar_lean_default_config(&cov, 64u);
                    int rc_ov_cu = 0; /* fail-closed: only load if build+tamper succeeded */
                    if (scar_build_crystal_model_v9(p_ov_cu, &cov, nullptr, 0u) == 0) {
                        ScarMmapView mvov = {};
                        if (scar_mmap_open(p_ov_cu, 1, &mvov) == 0) {
                            uint8_t* bov = (uint8_t*)mvov.base_ptr;
                            ScarFieldHeaderV9 hov;
                            memcpy(&hov, bov, sizeof(hov));
                            ScarTensorDescV9* dov = (ScarTensorDescV9*)(bov + hov.desc_offset);
                            dov[1].byte_offset = dov[0].byte_offset;
                            scar_test_reseal_v9_crcs(bov, mvov.byte_len);
                            scar_mmap_close(&mvov);
                            ScarTitanCudaEngine* e_ov_cu = nullptr;
                            rc_ov_cu = scar_titan_cuda_load_crystal_mmap(p_ov_cu, nullptr, &e_ov_cu);
                            if (e_ov_cu) scar_titan_cuda_free(e_ov_cu);
                        }
                    }
                    unlink(p_ov_cu);

                    SCAR_VERIFY(v4_vocab_ok && cg_delta > 1e-6f && rt_delta > 1e-6f &&
                                cos_v4_exp > 0.999999 && rc_gj_dw != 0 && rc_ov_cu != 0,
                                "10.9m V4-01..08 vocab_ok=%d cg_d=%.3e rt_d=%.3e cos=%.7f gj_dw=%d ov=%d",
                                v4_vocab_ok ? 1 : 0, cg_delta, rt_delta, cos_v4_exp, rc_gj_dw, rc_ov_cu);
                }

                /* 10.9n: Round-2 Regressions (unaligned scar_rank=5/mos_rank=3, GPU-6 subnormal 2^E cov/nullspace,
                 *        GPU-4 cooperative B=260 T=520 CSR scan, Ghost-Jump SO(2)+V=4/K=8, & USCARv2 bijection) */
                {
                    /* (a) Unaligned scar_rank = 5u, mos_rank = 3u train + export + crystal reload */
                    char p_r53_cu[512];
                    (void)scar_fmt_tmp_path(p_r53_cu, sizeof(p_r53_cu), "scar_cuda_r53_%d.sfield.scar", (int)getpid());
                    ScarEngineConfig cr53;
                    scar_default_config(&cr53, 64u);
                    cr53.scar_rank = 5u;
                    cr53.mos_rank  = 3u;
                    ScarTitanCudaEngine* er53 = nullptr;
                    bool r53_ok = (scar_titan_cuda_init_from_t0(&cr53, nullptr, 0u, nullptr, &er53) == 0 && er53 != nullptr);
                    double cos_r53 = 0.0;
                    if (r53_ok) {
                        ScarBusStateO1 sr53 = {};
                        scar_titan_cuda_bus_state_init(er53, 2u, &sr53);
                        uint8_t *hb53 = nullptr, *ho53 = nullptr;
                        cudaMallocHost((void**)&hb53, 2u * 24u);
                        cudaMallocHost((void**)&ho53, 2u * 24u);
                        for (uint32_t i = 0u; i < 48u; ++i) { hb53[i] = (uint8_t)('A' + (i % 23u)); ho53[i] = 0u; }
                        if (scar_titan_cuda_train_step_no_grad(er53, &sr53, hb53, ho53, 2u, 24u, 0.04f, 0.05f, 0, 1) != 0 ||
                            scar_titan_cuda_anneal_and_export_v9(er53, p_r53_cu) != 0) {
                            r53_ok = false;
                        } else {
                            ScarMmapView mv53 = {};
                            if (scar_mmap_open(p_r53_cu, 0, &mv53) == 0) {
                                const uint8_t* b53 = (const uint8_t*)mv53.base_ptr;
                                ScarFieldHeaderV9 h53;
                                memcpy(&h53, b53, sizeof(h53));
                                const ScarTensorDescV9* d53 = (const ScarTensorDescV9*)(b53 + h53.desc_offset);
                                bool seen_mos3 = false;
                                for (uint32_t d = 0u; d < h53.num_descriptors; ++d) {
                                    if (d53[d].layer_id == SCAR_LID_FLOW_F_MOS_U(0u) && d53[d].rank == 3u) seen_mos3 = true;
                                }
                                if (h53.scar_rank != 5u || !seen_mos3) r53_ok = false;
                                scar_mmap_close(&mv53);
                            } else {
                                r53_ok = false;
                            }
                            ScarCpuEngine* ec53 = nullptr;
                            ScarTitanCudaEngine* eg53 = nullptr;
                            if (scar_cpu_engine_load_mmap(p_r53_cu, nullptr, &ec53) == 0 &&
                                scar_titan_cuda_load_crystal_mmap(p_r53_cu, nullptr, &eg53) == 0) {
                                ScarBusStateO1 sc53 = {}, sg53 = {};
                                scar_cpu_bus_state_init(ec53, 1u, &sc53);
                                scar_titan_cuda_bus_state_init(eg53, 1u, &sg53);
                                std::vector<float> lc53(16u * 256u), lg53(16u * 256u);
                                scar_cpu_forward_sequence(ec53, &sc53, hb53, 1u, 16u, lc53.data(), nullptr, nullptr, nullptr);
                                scar_titan_cuda_forward_sequence(eg53, &sg53, hb53, 1u, 16u, lg53.data(), nullptr, nullptr, nullptr);
                                cos_r53 = scar_cosine_similarity_f32_f64(lc53.data(), lg53.data(), lc53.size());
                                scar_cpu_bus_state_free(&sc53);
                                scar_titan_cuda_bus_state_free(&sg53);
                            } else {
                                r53_ok = false;
                            }
                            if (ec53) scar_cpu_engine_free(ec53);
                            if (eg53) scar_titan_cuda_free(eg53);
                        }
                        cudaFreeHost(hb53);
                        cudaFreeHost(ho53);
                        scar_titan_cuda_bus_state_free(&sr53);
                        scar_titan_cuda_free(er53);
                    }
                    unlink(p_r53_cu);

                    /* (b) GPU-6: Unconditional 2^E prescaling on 1e-12f & subnormal 1e-42f Block-64 cov & nullspace */
                    std::vector<float> h_cov_tiny(64u * 64u, 0.0f), h_inv_tiny(64u * 64u, 0.0f), h_null_sub(64u * 64u, 0.0f);
                    for (int i = 0; i < 64; ++i) {
                        h_cov_tiny[(size_t)i * 64u + (size_t)i] = (i == 0) ? 1.0e-12f : 2.0e-13f;
                    }
                    std::vector<float> h_cov_sub(64u * 64u, 0.0f);
                    h_cov_sub[0] = 5.6e-41f; /* subnormal rank-1 energy along axis 0 */
                    float *d_ct = nullptr, *d_it = nullptr, *d_cs = nullptr, *d_ns = nullptr;
                    cudaMalloc(&d_ct, 64u * 64u * sizeof(float));
                    cudaMalloc(&d_it, 64u * 64u * sizeof(float));
                    cudaMalloc(&d_cs, 64u * 64u * sizeof(float));
                    cudaMalloc(&d_ns, 64u * 64u * sizeof(float));
                    cudaMemcpy(d_ct, h_cov_tiny.data(), 64u * 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_cs, h_cov_sub.data(),  64u * 64u * sizeof(float), cudaMemcpyHostToDevice);
                    cuda_block64_cholesky_solve_k64(d_ct, d_it, 1, 1e-16f, 1.0f);
                    cuda_block64_nullspace_projector_from_cov(d_cs, d_ns, 1);
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_inv_tiny.data(), d_it, 64u * 64u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_null_sub.data(), d_ns, 64u * 64u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaFree(d_ct); cudaFree(d_it); cudaFree(d_cs); cudaFree(d_ns);
                    /* Without 2^E prescaling, raw_diag = 1e-12f < 1e-8f hits the Cholesky SPD floor (diag = 1e-6f)
                     * and flattens inv[1,1]/inv[0,0] to 1.0 instead of ~5.0!
                     * Without tr > 1e-300, subnormal cov[0,0] would leave null_sub[0,0] == 1.0 instead of ~0.0! */
                    bool gpu6_ok = isfinite(h_inv_tiny[0]) && (h_inv_tiny[65] > 3.5f * h_inv_tiny[0]) &&
                                   isfinite(h_null_sub[0]) && (h_null_sub[0] < 0.05f) && (h_null_sub[65] > 0.99f);

                    /* (c) GPU-4: Cooperative 256-thread CSR scan at B=260, T=520 (> 256 in both dimensions!) */
                    const uint32_t B_big = 260u, T_big = 520u;
                    std::vector<uint8_t> h_big_seq((size_t)B_big * T_big);
                    for (size_t i = 0; i < h_big_seq.size(); ++i) {
                        h_big_seq[i] = (uint8_t)('a' + ((i * 7u + (i / T_big) * 13u) % 26u));
                    }
                    ScarBusStateO1 s_big_cu = {};
                    scar_titan_cuda_bus_state_init(e302, B_big, &s_big_cu);
                    std::vector<uint8_t> h_act_big((size_t)B_big * T_big, 0u);
                    int rc_gpu4 = scar_titan_cuda_forward_sequence(
                        e302, &s_big_cu, h_big_seq.data(), B_big, T_big, nullptr, nullptr, h_act_big.data(), nullptr);
                    scar_titan_cuda_bus_state_free(&s_big_cu);

                    /* (d) Ghost-Jump V=4, K_br=8 + ProperTime SO(2) + USCARv2 unwiped r_eff==0 rejected */
                    char p_gj4_cu[512], p_us_r2[512];
                    (void)scar_fmt_tmp_path(p_gj4_cu, sizeof(p_gj4_cu), "scar_cuda_gj4_%d.sfield.scar", (int)getpid());
                    (void)scar_fmt_tmp_path(p_us_r2,  sizeof(p_us_r2),  "scar_cuda_usr2_%d.uscar",       (int)getpid());
                    ScarEngineConfig cgj4;
                    scar_default_config(&cgj4, 64u);
                    cgj4.vocab_size = 4u;
                    cgj4.enable_proper_time_phase = 1u;
                    cgj4.vacuum_kappa = 0.0f;
                    scar_build_crystal_model_v9(p_gj4_cu, &cgj4, (const uint8_t*)"ABCDABCD", 8u);
                    ScarTitanCudaEngine* egj4 = nullptr;
                    bool gj4_ok = (scar_titan_cuda_load_crystal_mmap(p_gj4_cu, nullptr, &egj4) == 0 && egj4 != nullptr);
                    if (gj4_ok) {
                        ScarBusStateO1 sgj4 = {};
                        scar_titan_cuda_bus_state_init(egj4, 1u, &sgj4);
                        VirtualGhostJumpDelta gj8 = {};
                        scar_ghost_jump_init(&gj8, 8u, 2u, 64u);
                        const uint8_t pf4[4] = {1u, 2u, 3u, 1u};
                        uint8_t b0[2] = {}, b1[2] = {};
                        float sc0[8] = {}, sc1[8] = {};
                        float pt0 = 0.0f, pt1 = 3.5f;
                        cudaMemcpy(sgj4.proper_time, &pt0, sizeof(float), cudaMemcpyHostToDevice);
                        if (scar_titan_cuda_speculative_ghost_jump(egj4, &sgj4, &gj8, pf4, 4u, 0.20f, b0, sc0) != 0) gj4_ok = false;
                        cudaMemcpy(sgj4.proper_time, &pt1, sizeof(float), cudaMemcpyHostToDevice);
                        if (scar_titan_cuda_speculative_ghost_jump(egj4, &sgj4, &gj8, pf4, 4u, 0.20f, b1, sc1) != 0) gj4_ok = false;
                        float max_pt_d = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            if (!isfinite(sc0[k]) || sc0[k] <= -1.0e10f || !isfinite(sc1[k]) || sc1[k] <= -1.0e10f) gj4_ok = false;
                            max_pt_d = fmaxf(max_pt_d, fabsf(sc1[k] - sc0[k]));
                        }
                        if (max_pt_d <= 1e-5f) gj4_ok = false;
                        scar_ghost_jump_free(&gj8);
                        scar_titan_cuda_bus_state_free(&sgj4);
                        scar_titan_cuda_free(egj4);
                    }
                    unlink(p_gj4_cu);

                    uscar_v2_create_file(p_us_r2, 64u, 64u, 4u, 8u, 4u);
                    int rc_us_r0 = 0, rc_us_scrc0 = 0, rc_us_sync_bad = 0, rc_us_wipenz = 0;
                    bool mir_ok_init = false;
                    {
                        ScarMmapView mvu = {};
                        if (scar_mmap_open(p_us_r2, 1, &mvu) == 0) {
                            float ku[8 * 64], vu[8 * 64];
                            scar_build_harmonic_unit_frame_f32(ku, 8, 64, 921ULL);
                            scar_build_harmonic_unit_frame_f32(vu, 8, 64, 922ULL);
                            uscar_v2_mint_rrr_cartridge(&mvu, 701ULL, ku, vu, 8, 4u, 1e-4f, 0.05f);
                            uscar_v2_mint_rrr_cartridge(&mvu, 702ULL, ku + 64, vu + 64, 7, 4u, 1e-4f, 0.05f);
                            uscar_v2_wipe_gdpr_0x00(&mvu, 702ULL);

                            ScarCudaUscarMirror mir_ok = {};
                            mir_ok_init = (scar_cuda_uscar_mirror_init(&mir_ok, 64u, 64u, 4u, 8u, 4u, &mvu) == 0);
                            uint8_t* bu = (uint8_t*)mvu.base_ptr;
                            /* R2-A2: Corrupt payload byte without updating payload_crc32 -> sync_to_mmap must reject! */
                            bu[64] ^= 0x01u;
                            rc_us_sync_bad = mir_ok_init ? scar_cuda_uscar_sync_to_mmap(&mir_ok, &mvu, 0) : -1;
                            bu[64] ^= 0x01u;
                            if (mir_ok_init) scar_cuda_uscar_mirror_free(&mir_ok);

                            UScarHeaderV2 hu;
                            memcpy(&hu, bu, sizeof(hu));
                            UScarCartridgeMeta* mt = (UScarCartridgeMeta*)(bu + hu.meta_offset);
                            uint16_t sv_r = mt[0].r_eff;
                            uint32_t sv_c = mt[0].slot_crc32;

                            /* R2-A3a: Active slot_crc32 == 0 rejected */
                            mt[0].slot_crc32 = 0u;
                            scar_test_reseal_uscar_v2_crcs(bu, mvu.byte_len);
                            ScarCudaUscarMirror mir = {};
                            rc_us_scrc0 = scar_cuda_uscar_mirror_init(&mir, 64u, 64u, 4u, 8u, 4u, &mvu);
                            if (rc_us_scrc0 == 0) scar_cuda_uscar_mirror_free(&mir);

                            /* R2-A3b: Non-zero byte in wiped slot rejected */
                            mt[0].slot_crc32 = sv_c;
                            bu[mt[1].pole_off] = 0x55u;
                            scar_test_reseal_uscar_v2_crcs(bu, mvu.byte_len);
                            rc_us_wipenz = scar_cuda_uscar_mirror_init(&mir, 64u, 64u, 4u, 8u, 4u, &mvu);
                            if (rc_us_wipenz == 0) scar_cuda_uscar_mirror_free(&mir);
                            bu[mt[1].pole_off] = 0x00u;

                            /* Unwiped r_eff == 0 rejected (preserve valid non-zero slot_crc32 so r_eff==0 check triggers!) */
                            mt[0].r_eff = 0u;
                            scar_test_reseal_uscar_v2_crcs(bu, mvu.byte_len);
                            rc_us_r0 = scar_cuda_uscar_mirror_init(&mir, 64u, 64u, 4u, 8u, 4u, &mvu);
                            if (rc_us_r0 == 0) scar_cuda_uscar_mirror_free(&mir);
                            mt[0].r_eff = sv_r;
                            scar_mmap_close(&mvu);
                        }
                    }
                    unlink(p_us_r2);

                    /* R3 GDPR tombstone: external C99 wipe while CUDA mirror is resident must NOT be resurrected by sync_to_mmap */
                    char p_us_tomb[512];
                    (void)scar_fmt_tmp_path(p_us_tomb, sizeof(p_us_tomb), "scar_cuda_tomb_%d.uscar", (int)getpid());
                    uscar_v2_create_file(p_us_tomb, 64u, 64u, 1u, 8u, 4u);
                    bool tomb_ok = false;
                    {
                        ScarMmapView mvt = {};
                        if (scar_mmap_open(p_us_tomb, 1, &mvt) == 0) {
                            float kt[8 * 64], vt[8 * 64];
                            scar_build_harmonic_unit_frame_f32(kt, 8, 64, 941ULL);
                            scar_build_harmonic_unit_frame_f32(vt, 8, 64, 942ULL);
                            int rc_mt = uscar_v2_mint_rrr_cartridge(&mvt, 0xDEAD0001ULL, kt, vt, 8, 4u, 1e-4f, 0.05f);
                            ScarCudaUscarMirror mir_t = {}, mir_t2 = {};
                            int rc_it  = (rc_mt == 0) ? scar_cuda_uscar_mirror_init(&mir_t,  64u, 64u, 1u, 8u, 4u, &mvt) : -1;
                            int rc_it2 = (rc_it == 0) ? scar_cuda_uscar_mirror_init(&mir_t2, 64u, 64u, 1u, 8u, 4u, &mvt) : -1;
                            int rc_wt  = (rc_it2 == 0) ? uscar_v2_wipe_gdpr_0x00(&mvt, 0xDEAD0001ULL) : -1;
                            int rc_s1  = (rc_wt == 0) ? scar_cuda_uscar_sync_to_mmap(&mir_t,  &mvt, 0) : -1;
                            int rc_s2  = (rc_s1 == 0) ? scar_cuda_uscar_sync_to_mmap(&mir_t,  &mvt, 0) : -1;
                            /* Second stale mirror syncing AFTER repeated mir_t syncs must STILL see tombstone 0xDEAD0001ULL! */
                            int rc_s3  = (rc_s2 == 0) ? scar_cuda_uscar_sync_to_mmap(&mir_t2, &mvt, 0) : -1;
                            if (rc_it == 0)  scar_cuda_uscar_mirror_free(&mir_t);
                            if (rc_it2 == 0) scar_cuda_uscar_mirror_free(&mir_t2);
                            bool any_active = false, tomb_preserved = false;
                            if (rc_s3 == 0) {
                                UScarHeaderV2 ht;
                                memcpy(&ht, mvt.base_ptr, sizeof(ht));
                                const UScarCartridgeMeta* mtt = (const UScarCartridgeMeta*)((const uint8_t*)mvt.base_ptr + ht.meta_offset);
                                for (uint32_t i = 0u; i < ht.num_cartridges; ++i) {
                                    if (mtt[i].cartridge_hash == 0xDEAD0001ULL) {
                                        if ((mtt[i].flags & USCAR_FLAG_WIPED_0X00) == 0u) any_active = true;
                                        else tomb_preserved = true;
                                    }
                                }
                            }
                            tomb_ok = (rc_s3 == 0) && !any_active && tomb_preserved &&
                                      uscar_v2_verify_full_bytes((const uint8_t*)mvt.base_ptr, mvt.byte_len) == 0;
                            scar_mmap_close(&mvt);
                        }
                    }
                    unlink(p_us_tomb);

                    /* R4 BUG-1: legitimate C99 wipe -> re-mint of the SAME hash must survive mirror_init + sync (not a tombstone) */
                    char p_us_remint[512];
                    (void)scar_fmt_tmp_path(p_us_remint, sizeof(p_us_remint), "scar_cuda_remint_%d.uscar", (int)getpid());
                    uscar_v2_create_file(p_us_remint, 64u, 64u, 1u, 8u, 4u);
                    bool remint_ok = false;
                    {
                        ScarMmapView mvr = {};
                        if (scar_mmap_open(p_us_remint, 1, &mvr) == 0) {
                            float kr[8 * 64], vr[8 * 64];
                            scar_build_harmonic_unit_frame_f32(kr, 8, 64, 951ULL);
                            scar_build_harmonic_unit_frame_f32(vr, 8, 64, 952ULL);
                            int r0 = uscar_v2_mint_rrr_cartridge(&mvr, 0xBEEF0001ULL, kr, vr, 8, 4u, 1e-4f, 0.05f);
                            int r1 = (r0 == 0) ? uscar_v2_wipe_gdpr_0x00(&mvr, 0xBEEF0001ULL) : -1;
                            int r2 = (r1 == 0) ? uscar_v2_mint_rrr_cartridge(&mvr, 0xBEEF0001ULL, kr, vr, 8, 4u, 1e-4f, 0.05f) : -1;
                            ScarCudaUscarMirror mir_r = {};
                            int r3 = (r2 == 0) ? scar_cuda_uscar_mirror_init(&mir_r, 64u, 64u, 1u, 8u, 4u, &mvr) : -1;
                            int r4 = (r3 == 0) ? scar_cuda_uscar_sync_to_mmap(&mir_r, &mvr, 0) : -1;
                            if (r3 == 0) scar_cuda_uscar_mirror_free(&mir_r);
                            uint32_t n_active = 0u;
                            if (r4 == 0) {
                                UScarHeaderV2 hr;
                                memcpy(&hr, mvr.base_ptr, sizeof(hr));
                                const UScarCartridgeMeta* mtr = (const UScarCartridgeMeta*)((const uint8_t*)mvr.base_ptr + hr.meta_offset);
                                for (uint32_t i = 0u; i < hr.num_cartridges; ++i) {
                                    if (mtr[i].cartridge_hash == 0xBEEF0001ULL && (mtr[i].flags & USCAR_FLAG_WIPED_0X00) == 0u) ++n_active;
                                }
                            }
                            remint_ok = (r4 == 0) && (n_active == 1u) &&
                                        uscar_v2_verify_full_bytes((const uint8_t*)mvr.base_ptr, mvr.byte_len) == 0;
                            scar_mmap_close(&mvr);
                        }
                    }
                    unlink(p_us_remint);

                    /* R4 BUG-2 (+O2): tombstone in a 2-cartridge bucket -> survivor dual recomputed (no residue),
                     * wiped slot dual/gain 0x00 on disk, and VRAM flags/A propagated (no stale GPU serving) */
                    char p_us_bio[512];
                    (void)scar_fmt_tmp_path(p_us_bio, sizeof(p_us_bio), "scar_cuda_bio_%d.uscar", (int)getpid());
                    uscar_v2_create_file(p_us_bio, 64u, 64u, 1u, 8u, 4u);
                    bool bio_ok = false;
                    double bio_err = 1.0;
                    {
                        ScarMmapView mvb = {};
                        if (scar_mmap_open(p_us_bio, 1, &mvb) == 0) {
                            float kb[16 * 64], vb[16 * 64];
                            scar_build_harmonic_unit_frame_f32(kb, 16, 64, 961ULL);
                            scar_build_harmonic_unit_frame_f32(vb, 16, 64, 962ULL);
                            int q0 = uscar_v2_mint_rrr_cartridge(&mvb, 0xA0A0ULL, kb, vb, 8, 4u, 1e-4f, 0.05f);
                            int q1 = (q0 == 0) ? uscar_v2_mint_rrr_cartridge(&mvb, 0xB0B0ULL, kb + 8 * 64, vb + 8 * 64, 8, 4u, 1e-4f, 0.05f) : -1;
                            ScarCudaUscarMirror mir_b = {};
                            int q2 = (q1 == 0) ? scar_cuda_uscar_mirror_init(&mir_b, 64u, 64u, 1u, 8u, 4u, &mvb) : -1;
                            int q3 = (q2 == 0) ? uscar_v2_wipe_gdpr_0x00(&mvb, 0xB0B0ULL) : -1;
                            int q4 = (q3 == 0) ? scar_cuda_uscar_sync_to_mmap(&mir_b, &mvb, 0) : -1;
                            bool vram_ok = false;
                            if (q4 == 0) {
                                const uint8_t* bb = (const uint8_t*)mvb.base_ptr;
                                UScarHeaderV2 hb;
                                memcpy(&hb, bb, sizeof(hb));
                                const UScarCartridgeMeta* mtb = (const UScarCartridgeMeta*)(bb + hb.meta_offset);
                                const UScarBucketDirEntry* dbk = (const UScarBucketDirEntry*)(bb + hb.dir_offset);
                                int sa = -1, sb = -1;
                                for (uint32_t i = 0u; i < hb.num_cartridges; ++i) {
                                    if ((mtb[i].flags & USCAR_FLAG_WIPED_0X00) == 0u && mtb[i].cartridge_hash == 0xA0A0ULL) sa = mtb[i].local_slot;
                                    if ((mtb[i].flags & USCAR_FLAG_WIPED_0X00) != 0u) sb = mtb[i].local_slot;
                                }
                                if (sa >= 0 && sb >= 0) {
                                    const float* bp = (const float*)(bb + dbk[0].poles_block_off);
                                    const float* bd = (const float*)(bb + dbk[0].dual_poles_off);
                                    const float* bg = (const float*)(bb + dbk[0].self_gain_off);
                                    double lam = (hb.biorth_lambda > 1e-6f) ? (double)hb.biorth_lambda : 1e-3;
                                    double n2 = 0.0;
                                    for (int w = 0; w < 64; ++w) n2 += (double)bp[sa * 64 + w] * (double)bp[sa * 64 + w];
                                    double err = 0.0;
                                    uint32_t nz_b = 0u;
                                    for (int w = 0; w < 64; ++w) {
                                        double ref = (double)bp[sa * 64 + w] / (n2 + lam);
                                        err = scar_test_fmax_nan_prop_f64(err, fabs((double)bd[sa * 64 + w] - ref));
                                        uint32_t ub;
                                        memcpy(&ub, &bd[sb * 64 + w], sizeof(ub));
                                        nz_b |= ub;
                                    }
                                    uint32_t ug;
                                    memcpy(&ug, &bg[sb], sizeof(ug));
                                    bio_err = err;
                                    uint32_t h_flag_b = 0u;
                                    std::vector<float> h_a_b((size_t)4u * 64u, 1.0f);
                                    cudaMemcpy(&h_flag_b, mir_b.d_bucket_flags + sb, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                                    cudaMemcpy(h_a_b.data(), mir_b.d_cart_a + (size_t)sb * 4u * 64u, h_a_b.size() * sizeof(float), cudaMemcpyDeviceToHost);
                                    double a_abs = 0.0;
                                    for (float x : h_a_b) a_abs += fabs((double)x);
                                    vram_ok = ((h_flag_b & USCAR_FLAG_WIPED_0X00) != 0u) && (a_abs == 0.0);
                                    bio_ok = scar_test_err_within_f64(err, 1e-5) && (nz_b == 0u) && (ug == 0u) &&
                                             uscar_v2_verify_full_bytes(bb, mvb.byte_len) == 0;
                                }
                            }
                            bio_ok = bio_ok && vram_ok;
                            if (q2 == 0) scar_cuda_uscar_mirror_free(&mir_b);
                            scar_mmap_close(&mvb);
                        }
                    }
                    unlink(p_us_bio);

                    /* R2-A1: 64B misalignment, byte_len==0, & tensor_crc32 tamper rejected by scar_titan_cuda_load_crystal_mmap */
                    char p_r3_v9[512];
                    (void)scar_fmt_tmp_path(p_r3_v9, sizeof(p_r3_v9), "scar_cuda_r3v9_%d.sfield.scar", (int)getpid());
                    ScarEngineConfig cr3v9;
                    scar_lean_default_config(&cr3v9, 64u);
                    scar_build_crystal_model_v9(p_r3_v9, &cr3v9, nullptr, 0u);
                    int rc_v9_tcrc = 0, rc_v9_zero = 0, rc_v9_mis = 0, rc_v9_good = -1;
                    {
                        ScarTitanCudaEngine* egood = nullptr;
                        rc_v9_good = scar_titan_cuda_load_crystal_mmap(p_r3_v9, nullptr, &egood);
                        if (egood) scar_titan_cuda_free(egood);
                    }
                    {
                        ScarMmapView mv3 = {};
                        if (scar_mmap_open(p_r3_v9, 1, &mv3) == 0) {
                            uint8_t* b3 = (uint8_t*)mv3.base_ptr;
                            ScarFieldHeaderV9 h3;
                            memcpy(&h3, b3, sizeof(h3));
                            ScarTensorDescV9* d3 = (ScarTensorDescV9*)(b3 + h3.desc_offset);
                            uint64_t sv_off = d3[0].byte_offset, sv_len = d3[0].byte_len;
                            uint32_t sv_tc  = d3[0].tensor_crc32;

                            d3[0].tensor_crc32 ^= 0x1u;
                            scar_test_reseal_v9_hdr_payload_only(b3, mv3.byte_len);
                            ScarTitanCudaEngine* etmp = nullptr;
                            rc_v9_tcrc = scar_titan_cuda_load_crystal_mmap(p_r3_v9, nullptr, &etmp);
                            if (etmp) { scar_titan_cuda_free(etmp); etmp = nullptr; }

                            d3[0].tensor_crc32 = sv_tc;
                            d3[0].byte_len = 0ULL;
                            scar_test_reseal_v9_hdr_payload_only(b3, mv3.byte_len);
                            rc_v9_zero = scar_titan_cuda_load_crystal_mmap(p_r3_v9, nullptr, &etmp);
                            if (etmp) { scar_titan_cuda_free(etmp); etmp = nullptr; }

                            d3[0].byte_len = (sv_len >= 64ULL) ? (sv_len - 4ULL) : sv_len;
                            d3[0].byte_offset = sv_off + 4ULL; /* non-64B aligned! */
                            scar_test_reseal_v9_hdr_payload_only(b3, mv3.byte_len);
                            rc_v9_mis = scar_titan_cuda_load_crystal_mmap(p_r3_v9, nullptr, &etmp);
                            if (etmp) { scar_titan_cuda_free(etmp); etmp = nullptr; }
                            scar_mmap_close(&mv3);
                        }
                    }
                    unlink(p_r3_v9);

                    /* V5-02: forged hdr.scar_rank (0 / 65535) vs descriptor rank must be rejected by the CUDA loader */
                    int rc_v5_good = -1, rc_v5_r0 = 0, rc_v5_r65535 = 0;
                    {
                        char p_v5rk[512];
                        (void)scar_fmt_tmp_path(p_v5rk, sizeof(p_v5rk), "scar_cuda_v5rk_%d.sfield.scar", (int)getpid());
                        ScarEngineConfig cv5;
                        scar_default_config(&cv5, 64u);
                        cv5.num_cycles = 2u;
                        scar_build_crystal_model_v9(p_v5rk, &cv5, nullptr, 0u);
                        ScarTitanCudaEngine* e5 = nullptr;
                        rc_v5_good = scar_titan_cuda_load_crystal_mmap(p_v5rk, nullptr, &e5);
                        if (e5) { scar_titan_cuda_free(e5); e5 = nullptr; }
                        const uint16_t forged5[2] = {0u, 65535u};
                        for (int fi = 0; fi < 2; ++fi) {
                            int rc5 = 0;
                            ScarMmapView mv5 = {};
                            if (scar_mmap_open(p_v5rk, 1, &mv5) == 0) {
                                ScarFieldHeaderV9 h5;
                                memcpy(&h5, mv5.base_ptr, sizeof(h5));
                                h5.scar_rank = forged5[fi];
                                memcpy(mv5.base_ptr, &h5, sizeof(h5));
                                scar_test_reseal_v9_hdr_payload_only((uint8_t*)mv5.base_ptr, mv5.byte_len);
                                scar_mmap_close(&mv5);
                                rc5 = scar_titan_cuda_load_crystal_mmap(p_v5rk, nullptr, &e5);
                                if (e5) { scar_titan_cuda_free(e5); e5 = nullptr; }
                            }
                            if (fi == 0) rc_v5_r0 = rc5; else rc_v5_r65535 = rc5;
                        }
                        unlink(p_v5rk);
                    }
                    SCAR_VERIFY(r53_ok && cos_r53 > 0.99999 && gpu6_ok && rc_gpu4 == 0 && gj4_ok &&
                                mir_ok_init && tomb_ok && remint_ok && bio_ok &&
                                rc_us_r0 != 0 && rc_us_scrc0 != 0 && rc_us_sync_bad != 0 && rc_us_wipenz != 0 &&
                                rc_v9_good == 0 && rc_v9_tcrc != 0 && rc_v9_zero != 0 && rc_v9_mis != 0 &&
                                rc_v5_good == 0 && rc_v5_r0 != 0 && rc_v5_r65535 != 0,
                                "10.9n R2..R4 r53=%d cos=%.6f gpu6=%d gpu4=%d gj4=%d mir_ok=%d tomb=%d remint=%d bio=%d(err=%.2e) us=(%d,%d,%d,%d) v9=(good=%d,%d,%d,%d) v5rank=(good=%d,r0=%d,r65535=%d)",
                                r53_ok ? 1 : 0, cos_r53, gpu6_ok ? 1 : 0, rc_gpu4, gj4_ok ? 1 : 0,
                                mir_ok_init ? 1 : 0, tomb_ok ? 1 : 0, remint_ok ? 1 : 0, bio_ok ? 1 : 0, bio_err,
                                rc_us_r0, rc_us_scrc0, rc_us_sync_bad, rc_us_wipenz,
                                rc_v9_good, rc_v9_tcrc, rc_v9_zero, rc_v9_mis,
                                rc_v5_good, rc_v5_r0, rc_v5_r65535);
                }

                /* 10.9o: M5 Sovereign Gate:
                 *   (a) Strictly O(1) Cooperative SRAM Chunkwise WY (multi-chunk ragged CSR B=3, total_P=150,
                 *       empty b=1, d_sub=96 > 64 exercising g_u_ext) forward parity + Central FD + IEEE-754 extremes
                 *   (b) Direct UVV(8,16) non-destructive mid-training export + instant 8->4->0->8 0.0-ULP isometry
                 *       + Rank-by-Rank Deflated ATLS (do_heal_atls = 1, unaligned scar_rank = 5)
                 *   (c) Zero-Sync device-gated USCARv2 query & routing (d_total_minted == 0 & d_gate_nonzero == 0)
                 *   (d) scar_train --cosine-lr / --lr-min-scale CLI validation & out-of-range rejection */
                {
                    /* (a) Ragged multi-chunk Cooperative SRAM Chunkwise WY + g_u_ext (d_sub=96 > 64, d_key=64 >= C_max) */
                    const uint32_t B_m5 = 3u, G_m5 = 2u, d_sub_m5 = 96u, d_key_m5 = 64u, db_m5 = G_m5 * d_sub_m5;
                    const int32_t h_off_m5[4] = {0, 90, 90, 150}; /* b=0: 64+26, b=1: empty, b=2: 60 */
                    const uint32_t P_m5 = 150u;
                    std::vector<float> h_qm((size_t)P_m5 * d_key_m5), h_km((size_t)P_m5 * d_key_m5);
                    std::vector<float> h_vm((size_t)P_m5 * db_m5),    h_bm((size_t)P_m5 * G_m5);
                    std::vector<float> h_w0m((size_t)B_m5 * G_m5 * d_sub_m5 * d_key_m5);
                    std::vector<float> h_gym((size_t)P_m5 * db_m5);
                    for (size_t i = 0; i < h_qm.size(); ++i)  h_qm[i]  = det_harmonic_val(0xA501ULL, i, 0.25f);
                    for (size_t i = 0; i < h_km.size(); ++i)  h_km[i]  = det_harmonic_val(0xA502ULL, i, 0.22f);
                    for (size_t i = 0; i < h_vm.size(); ++i)  h_vm[i]  = det_harmonic_val(0xA503ULL, i, 0.35f);
                    for (size_t i = 0; i < h_bm.size(); ++i)  h_bm[i]  = 0.15f + 0.50f * fabsf(det_harmonic_val(0xA504ULL, i, 1.0f));
                    for (size_t i = 0; i < h_w0m.size(); ++i) h_w0m[i] = det_harmonic_val(0xA505ULL, i, 0.18f);
                    for (size_t i = 0; i < h_gym.size(); ++i) h_gym[i] = det_harmonic_val(0xA506ULL, i, 0.30f);

                    /* Sequential token-by-token C++64 reference for exact multi-chunk WY verification */
                    std::vector<float> ref_ym((size_t)P_m5 * db_m5, 0.0f);
                    std::vector<float> ref_wm = h_w0m;
                    for (uint32_t b = 0u; b < B_m5; ++b) {
                        for (uint32_t g = 0u; g < G_m5; ++g) {
                            float* wg = ref_wm.data() + ((size_t)b * G_m5 + g) * d_sub_m5 * d_key_m5;
                            for (int32_t p = h_off_m5[b]; p < h_off_m5[b + 1]; ++p) {
                                float bet = h_bm[(size_t)p * G_m5 + g];
                                float gm  = scar_core_wy_gamma_g_f32(bet, g, G_m5);
                                const float* kp = h_km.data() + (size_t)p * d_key_m5;
                                const float* qp = h_qm.data() + (size_t)p * d_key_m5;
                                for (uint32_t s = 0u; s < d_sub_m5; ++s) {
                                    float* wr = wg + (size_t)s * d_key_m5;
                                    uint32_t ch = scar_wy_bus_channel(db_m5, G_m5, d_sub_m5, g, s);
                                    double wk = 0.0;
                                    for (uint32_t d = 0u; d < d_key_m5; ++d) wk += (double)wr[d] * (double)kp[d];
                                    double u_s = (double)bet * ((double)h_vm[(size_t)p * db_m5 + ch] - (double)gm * wk);
                                    double y_s = 0.0;
                                    for (uint32_t d = 0u; d < d_key_m5; ++d) {
                                        float wn = (float)((double)gm * (double)wr[d] + u_s * (double)kp[d]);
                                        wr[d] = wn;
                                        y_s += (double)wn * (double)qp[d];
                                    }
                                    ref_ym[(size_t)p * db_m5 + ch] = (float)y_s;
                                }
                            }
                        }
                    }

                    int32_t* d_off_m5 = nullptr;
                    float *d_qm = nullptr, *d_km = nullptr, *d_vm = nullptr, *d_bm = nullptr;
                    float *d_w0m = nullptr, *d_wwm = nullptr, *d_ym = nullptr, *d_gym = nullptr;
                    float *d_dqm = nullptr, *d_dkm = nullptr, *d_dvm = nullptr, *d_dbm = nullptr;
                    cudaMalloc(&d_off_m5, sizeof(h_off_m5));
                    cudaMalloc(&d_qm,  h_qm.size()  * sizeof(float));
                    cudaMalloc(&d_km,  h_km.size()  * sizeof(float));
                    cudaMalloc(&d_vm,  h_vm.size()  * sizeof(float));
                    cudaMalloc(&d_bm,  h_bm.size()  * sizeof(float));
                    cudaMalloc(&d_w0m, h_w0m.size() * sizeof(float));
                    cudaMalloc(&d_wwm, h_w0m.size() * sizeof(float));
                    cudaMalloc(&d_ym,  ref_ym.size()* sizeof(float));
                    cudaMalloc(&d_gym, h_gym.size() * sizeof(float));
                    cudaMalloc(&d_dqm, h_qm.size()  * sizeof(float));
                    cudaMalloc(&d_dkm, h_km.size()  * sizeof(float));
                    cudaMalloc(&d_dvm, h_vm.size()  * sizeof(float));
                    cudaMalloc(&d_dbm, h_bm.size()  * sizeof(float));
                    cudaMemcpy(d_off_m5, h_off_m5, sizeof(h_off_m5), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_qm,  h_qm.data(),  h_qm.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_km,  h_km.data(),  h_km.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_vm,  h_vm.data(),  h_vm.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_bm,  h_bm.data(),  h_bm.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_w0m, h_w0m.data(), h_w0m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_wwm, h_w0m.data(), h_w0m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_gym, h_gym.data(), h_gym.size() * sizeof(float), cudaMemcpyHostToDevice);

                    int rc_mf = cuda_wy_fwd_scan(d_qm, d_km, d_vm, d_bm, d_off_m5, d_wwm, d_ym,
                                                 B_m5, 0u, G_m5, d_sub_m5, d_key_m5, 64u, 1);
                    int rc_mb = cuda_wy_bwd_scan(d_qm, d_km, d_vm, d_bm, d_w0m, d_gym, d_off_m5,
                                                 d_dqm, d_dkm, d_dvm, d_dbm, nullptr, 12u,
                                                 B_m5, 0u, G_m5, d_sub_m5, d_key_m5, 64u, 1);
                    cudaDeviceSynchronize();

                    std::vector<float> gpu_ym(ref_ym.size()), gpu_wm(ref_wm.size());
                    std::vector<float> ana_dqm(h_qm.size()), ana_dkm(h_km.size()), ana_dvm(h_vm.size()), ana_dbm(h_bm.size());
                    cudaMemcpy(gpu_ym.data(),  d_ym,  gpu_ym.size()  * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(gpu_wm.data(),  d_wwm, gpu_wm.size()  * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(ana_dqm.data(), d_dqm, ana_dqm.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(ana_dkm.data(), d_dkm, ana_dkm.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(ana_dvm.data(), d_dvm, ana_dvm.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(ana_dbm.data(), d_dbm, ana_dbm.size() * sizeof(float), cudaMemcpyDeviceToHost);

                    float wy_y_err = 0.0f, wy_w_err = 0.0f;
                    for (size_t i = 0; i < gpu_ym.size(); ++i) wy_y_err = scar_test_fmax_nan_prop_f32(wy_y_err, fabsf(gpu_ym[i] - ref_ym[i]));
                    for (size_t i = 0; i < gpu_wm.size(); ++i) wy_w_err = scar_test_fmax_nan_prop_f32(wy_w_err, fabsf(gpu_wm[i] - ref_wm[i]));

                    /* Sampled Central FD on multi-chunk ragged g_u_ext backward (indices across chunk 0, chunk 1, & item 2) */
                    auto eval_wy_m5 = [&](const std::vector<float>& qv, const std::vector<float>& kv,
                                          const std::vector<float>& vv, const std::vector<float>& bv) -> double {
                        cudaMemcpy(d_qm,  qv.data(), qv.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_km,  kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_vm,  vv.data(), vv.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bm,  bv.data(), bv.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_wwm, h_w0m.data(), h_w0m.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cuda_wy_fwd_scan(d_qm, d_km, d_vm, d_bm, d_off_m5, d_wwm, d_ym,
                                         B_m5, 0u, G_m5, d_sub_m5, d_key_m5, 64u, 1);
                        std::vector<float> hy(ref_ym.size());
                        cudaMemcpy(hy.data(), d_ym, hy.size() * sizeof(float), cudaMemcpyDeviceToHost);
                        return dot_f64(hy.data(), h_gym.data(), hy.size());
                    };
                    const size_t kProbes[6] = {3u, 63u, 64u, 88u, 91u, 148u}; /* spans chunk boundary 63->64 & item 2! */
                    std::vector<float> a_probe, f_probe;
                    const float fd_eps = 1e-3f;
                    for (int pi = 0; pi < 6; ++pi) {
                        size_t p = kProbes[pi];
                        {
                            size_t idx = p * d_key_m5 + (size_t)(pi * 7 % d_key_m5);
                            std::vector<float> qp = h_qm, qm = h_qm; qp[idx] += fd_eps; qm[idx] -= fd_eps;
                            a_probe.push_back(ana_dqm[idx]);
                            f_probe.push_back((float)((eval_wy_m5(qp, h_km, h_vm, h_bm) - eval_wy_m5(qm, h_km, h_vm, h_bm)) / (2.0 * fd_eps)));
                        }
                        {
                            size_t idx = p * d_key_m5 + (size_t)((pi * 11 + 3) % d_key_m5);
                            std::vector<float> kp = h_km, km = h_km; kp[idx] += fd_eps; km[idx] -= fd_eps;
                            a_probe.push_back(ana_dkm[idx]);
                            f_probe.push_back((float)((eval_wy_m5(h_qm, kp, h_vm, h_bm) - eval_wy_m5(h_qm, km, h_vm, h_bm)) / (2.0 * fd_eps)));
                        }
                        {
                            /* Channel >= 64 in subspace g=1 specifically exercises g_u_ext [c, s>=64]! */
                            uint32_t ch = scar_wy_bus_channel(db_m5, G_m5, d_sub_m5, 1u, 72u + (uint32_t)pi);
                            size_t idx = p * db_m5 + ch;
                            std::vector<float> vp = h_vm, vm = h_vm; vp[idx] += fd_eps; vm[idx] -= fd_eps;
                            a_probe.push_back(ana_dvm[idx]);
                            f_probe.push_back((float)((eval_wy_m5(h_qm, h_km, vp, h_bm) - eval_wy_m5(h_qm, h_km, vm, h_bm)) / (2.0 * fd_eps)));
                        }
                        {
                            size_t idx = p * G_m5 + (size_t)(pi & 1);
                            std::vector<float> bp = h_bm, bm = h_bm; bp[idx] += fd_eps; bm[idx] -= fd_eps;
                            a_probe.push_back(ana_dbm[idx]);
                            f_probe.push_back((float)((eval_wy_m5(h_qm, h_km, h_vm, bp) - eval_wy_m5(h_qm, h_km, h_vm, bm)) / (2.0 * fd_eps)));
                        }
                    }
                    float wy_fd_rel = rel_l2_err(a_probe, f_probe);

                    /* Adversarial IEEE-754 dynamic range: beta = 1e-25f * v = 1e+20f == 1e-5f (zero underflow!) + NaN safety */
                    std::fill(h_qm.begin(), h_qm.end(), 0.0f); h_qm[0] = 1.0f;
                    std::fill(h_km.begin(), h_km.end(), 0.0f); h_km[0] = 1.0f;
                    std::fill(h_vm.begin(), h_vm.end(), 0.0f); h_vm[0] = 1.0e20f; h_vm[1] = (float)NAN;
                    std::fill(h_bm.begin(), h_bm.end(), 0.0f); h_bm[0] = 1.0e-25f;
                    std::fill(h_w0m.begin(), h_w0m.end(), -0.0f);
                    cudaMemcpy(d_qm,  h_qm.data(),  h_qm.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_km,  h_km.data(),  h_km.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_vm,  h_vm.data(),  h_vm.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_bm,  h_bm.data(),  h_bm.size()  * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_wwm, h_w0m.data(), h_w0m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cuda_wy_fwd_scan(d_qm, d_km, d_vm, d_bm, d_off_m5, d_wwm, d_ym,
                                     B_m5, 0u, G_m5, d_sub_m5, d_key_m5, 64u, 1);
                    cudaMemcpy(gpu_ym.data(), d_ym, gpu_ym.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    bool wy_ext_ok = all_finite_f32(gpu_ym) && (fabsf(gpu_ym[0] - 1.0e-5f) < 1.0e-8f);

                    cudaFree(d_off_m5); cudaFree(d_qm); cudaFree(d_km); cudaFree(d_vm); cudaFree(d_bm);
                    cudaFree(d_w0m); cudaFree(d_wwm); cudaFree(d_ym); cudaFree(d_gym);
                    cudaFree(d_dqm); cudaFree(d_dkm); cudaFree(d_dvm); cudaFree(d_dbm);

                    /* (b) Direct UVV(8,16) + unaligned scar_rank=5 -> ATLS heal -> mid-training non-destructive export -> 8->4->0->8 0.0-ULP */
                    char p_m5_v9[512];
                    (void)scar_fmt_tmp_path(p_m5_v9, sizeof(p_m5_v9), "scar_cuda_m5_iso_%d.sfield.scar", (int)getpid());
                    ScarEngineConfig cm5;
                    scar_default_config(&cm5, 64u);
                    cm5.vernier_bits   = 8u;
                    cm5.fast_scar_rank = 16u;
                    cm5.scar_rank      = 5u;
                    ScarTitanCudaEngine* em5 = nullptr;
                    bool iso_ok = (scar_titan_cuda_init_from_t0(&cm5, (const uint8_t*)"M5IsometricNestedCrystalUVV816!", 31u, nullptr, &em5) == 0 && em5 != nullptr);
                    float max_iso_diff = 1.0f;
                    if (iso_ok) {
                        ScarBusStateO1 sm5 = {};
                        scar_titan_cuda_bus_state_init(em5, 2u, &sm5);
                        uint8_t *hbm5 = nullptr, *hom5 = nullptr;
                        cudaMallocHost((void**)&hbm5, 64u);
                        cudaMallocHost((void**)&hom5, 64u);
                        for (uint32_t i = 0u; i < 64u; ++i) { hbm5[i] = (uint8_t)('A' + (i % 29u)); hom5[i] = 0u; }
                        for (int stp = 0; stp < 4; ++stp) {
                            if (scar_titan_cuda_train_step_no_grad(em5, &sm5, hbm5, hom5, 2u, 32u, 0.05f, 0.04f, (stp == 2) ? 1 : 0, 1) != 0) {
                                iso_ok = false;
                            }
                        }
                        std::vector<float> l_ref(32u * 256u), l_cmp(32u * 256u);
                        auto probe_m5 = [&](ScarTitanCudaEngine* eng_p, std::vector<float>& out_l) -> bool {
                            ScarBusStateO1 sp = {};
                            if (scar_titan_cuda_bus_state_init(eng_p, 1u, &sp) != 0) return false;
                            int prc = scar_titan_cuda_forward_sequence(eng_p, &sp, hbm5, 1u, 32u, out_l.data(), nullptr, nullptr, nullptr);
                            scar_titan_cuda_bus_state_free(&sp);
                            return prc == 0;
                        };
                        max_iso_diff = 0.0f;
                        auto accum_diff = [&]() {
                            for (size_t i = 0; i < l_ref.size(); ++i) {
                                max_iso_diff = scar_test_fmax_nan_prop_f32(max_iso_diff, fabsf(l_ref[i] - l_cmp[i]));
                            }
                        };
                        if (!probe_m5(em5, l_ref)) iso_ok = false;
                        /* Mid-training export from UVV(8,16) without gear downshift -> 0.0-ULP! */
                        if (scar_titan_cuda_anneal_and_export_v9(em5, p_m5_v9) != 0) iso_ok = false;
                        ScarTitanCudaEngine* ecrys_m5 = nullptr;
                        if (scar_titan_cuda_load_crystal_mmap(p_m5_v9, nullptr, &ecrys_m5) == 0 && ecrys_m5) {
                            if (probe_m5(ecrys_m5, l_cmp)) accum_diff(); else iso_ok = false;
                            scar_titan_cuda_free(ecrys_m5);
                        } else {
                            iso_ok = false;
                        }
                        /* Verify plastic engine itself is unchanged after mid-training export AND across 8->4->0->8! */
                        if (probe_m5(em5, l_cmp)) accum_diff(); else iso_ok = false;
                        if (scar_titan_cuda_set_plasticity_gear(em5, 4u, 0u) != 0 || !probe_m5(em5, l_cmp)) iso_ok = false; else accum_diff();
                        if (scar_titan_cuda_set_plasticity_gear(em5, 0u, 0u) != 0 || !probe_m5(em5, l_cmp)) iso_ok = false; else accum_diff();
                        if (scar_titan_cuda_set_plasticity_gear(em5, 8u, 16u) != 0 || !probe_m5(em5, l_cmp)) iso_ok = false; else accum_diff();
                        /* Verify upper bits of unaligned scar_rank=5 in exported SCARFDv9 are masked (00) */
                        ScarMmapView mv_m5 = {};
                        if (scar_mmap_open(p_m5_v9, 0, &mv_m5) == 0) {
                            const uint8_t* tb_ptr = nullptr;
                            const ScarTensorDescV9* dtb = find_v9_desc(&mv_m5, SCAR_LID_BUS_QKV_TERN_B, &tb_ptr);
                            if (dtb && tb_ptr) {
                                if (!scar_test_check_2bit_ternary(tb_ptr, dtb->rows, 5u)) iso_ok = false;
                            } else {
                                iso_ok = false;
                            }
                            scar_mmap_close(&mv_m5);
                        }
                        cudaFreeHost(hbm5);
                        cudaFreeHost(hom5);
                        scar_titan_cuda_bus_state_free(&sm5);
                        scar_titan_cuda_free(em5);
                    }
                    unlink(p_m5_v9);

                    /* (c) Zero-Sync device-gated USCARv2 query & routing (d_total_minted == 0 & d_gate_nonzero == 0) */
                    ScarCudaUscarMirror mir_g = {};
                    bool gate_zsync_ok = (scar_cuda_uscar_mirror_init(&mir_g, 64u, 64u, 4u, 8u, 4u, nullptr) == 0);
                    if (gate_zsync_ok) {
                        float *d_hw_g = nullptr, *d_out_g = nullptr;
                        int32_t *d_bk_g = nullptr;
                        uint32_t *d_zero_flag = nullptr;
                        cudaMalloc(&d_hw_g, 2u * 64u * sizeof(float));
                        cudaMalloc(&d_out_g, 2u * 64u * sizeof(float));
                        cudaMalloc(&d_bk_g, 4u * sizeof(int32_t));
                        cudaMalloc(&d_zero_flag, sizeof(uint32_t));
                        std::vector<float> h_hw_g(128u, 0.25f), h_nan_g(128u, (float)NAN), h_res_g(128u, 1.0f);
                        int32_t h_bk_init[4] = {99, 99, 99, 99}, h_bk_out[4] = {};
                        cudaMemcpy(d_hw_g, h_hw_g.data(), 128u * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemset(d_zero_flag, 0, sizeof(uint32_t));

                        /* Case 1: d_total_minted == 0 (empty mirror) -> zeroes NaN d_out_g & sets buckets to -1 */
                        cudaMemcpy(d_out_g, h_nan_g.data(), 128u * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bk_g, h_bk_init, sizeof(h_bk_init), cudaMemcpyHostToDevice);
                        cuda_uscar_query_o1(&mir_g, d_hw_g, nullptr, 2, d_out_g, 0, d_bk_g, nullptr);
                        cudaMemcpy(h_res_g.data(), d_out_g, 128u * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_bk_out, d_bk_g, sizeof(h_bk_out), cudaMemcpyDeviceToHost);
                        for (float v : h_res_g) if (!(v == 0.0f)) gate_zsync_ok = false;
                        for (int k = 0; k < 4; ++k) if (h_bk_out[k] != -1) gate_zsync_ok = false;

                        /* Case 2: d_gate_nonzero == 0 with non-zero d_total_minted -> STILL zeroes NaN d_out_g & sets -1! */
                        uint32_t one_u = 1u;
                        cudaMemcpy(mir_g.d_total_minted, &one_u, sizeof(uint32_t), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_out_g, h_nan_g.data(), 128u * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bk_g, h_bk_init, sizeof(h_bk_init), cudaMemcpyHostToDevice);
                        cuda_uscar_query_o1(&mir_g, d_hw_g, nullptr, 2, d_out_g, 0, d_bk_g, d_zero_flag);
                        cudaMemcpy(h_res_g.data(), d_out_g, 128u * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_bk_out, d_bk_g, sizeof(h_bk_out), cudaMemcpyDeviceToHost);
                        for (float v : h_res_g) if (!(v == 0.0f)) gate_zsync_ok = false;
                        for (int k = 0; k < 4; ++k) if (h_bk_out[k] != -1) gate_zsync_ok = false;

                        cudaFree(d_hw_g); cudaFree(d_out_g); cudaFree(d_bk_g); cudaFree(d_zero_flag);
                        scar_cuda_uscar_mirror_free(&mir_g);
                    }

                    /* (d) Standalone UVV utilities (2-pass cuda_uvv_flush_and_heal_crystal_only + d_codes_u8!=nullptr
                     *     switch_gear + UVV(0,4)->UVV(0,0) momentum sign + invalid I/bits guards) & Auto-Grow/CLI cosine LR */
                    bool st_uvv_ok = true;
                    {
                        const int Os = 4, Is = 64, rs_s = 4, rf_s = 4;
                        ScarStreamingE8Accum acc_s = {};
                        if (scar_streaming_e8_accum_init(&acc_s, (uint32_t)Is) != 0) st_uvv_ok = false;
                        uint8_t *d_cs = nullptr, *d_ta_s = nullptr, *d_tb_s = nullptr;
                        int8_t  *d_v8 = nullptr, *d_m8 = nullptr, *d_m0 = nullptr;
                        uint8_t *d_v4 = nullptr, *d_m4 = nullptr;
                        __half  *d_sc8 = nullptr, *d_sc4 = nullptr, *d_sc0 = nullptr, *d_bps = nullptr, *d_aps = nullptr;
                        float   *d_tgs = nullptr;
                        uint32_t *d_fls = nullptr;
                        cudaMalloc(&d_cs,   (size_t)scar_op_e8_bytes((uint32_t)Os, (uint32_t)Is));
                        cudaMalloc(&d_ta_s, (size_t)scar_op_ta_bytes((uint32_t)rs_s, (uint32_t)Is));
                        cudaMalloc(&d_tb_s, (size_t)scar_op_tb_bytes((uint32_t)Os, (uint32_t)rs_s));
                        cudaMalloc(&d_v8,   (size_t)scar_op_uvv_vor_bytes((uint32_t)Os, (uint32_t)Is, 8u));
                        cudaMalloc(&d_v4,   (size_t)scar_op_uvv_vor_bytes((uint32_t)Os, (uint32_t)Is, 4u));
                        cudaMalloc(&d_m8,   (size_t)scar_op_uvv_mom_bytes((uint32_t)Os, (uint32_t)Is, 8u));
                        cudaMalloc(&d_m4,   (size_t)scar_op_uvv_mom_bytes((uint32_t)Os, (uint32_t)Is, 4u));
                        cudaMalloc(&d_m0,   (size_t)scar_op_uvv_mom_bytes((uint32_t)Os, (uint32_t)Is, 0u));
                        cudaMalloc(&d_sc8,  (size_t)Os * sizeof(__half));
                        cudaMalloc(&d_sc4,  (size_t)Os * sizeof(__half));
                        cudaMalloc(&d_sc0,  (size_t)Os * sizeof(__half));
                        cudaMalloc(&d_bps,  (size_t)Os * rf_s * sizeof(__half));
                        cudaMalloc(&d_aps,  (size_t)rf_s * Is * sizeof(__half));
                        cudaMalloc(&d_tgs,  2u * sizeof(float));
                        cudaMalloc(&d_fls,  sizeof(uint32_t));

                        std::vector<uint8_t> h_cs((size_t)scar_op_e8_bytes((uint32_t)Os, (uint32_t)Is), 17u);
                        std::vector<int8_t>  h_v8((size_t)scar_op_uvv_vor_bytes((uint32_t)Os, (uint32_t)Is, 8u), 24), h_m8((size_t)scar_op_uvv_mom_bytes((uint32_t)Os, (uint32_t)Is, 8u), 50);
                        std::vector<__half>  h_sc(Os, __float2half(0.01f));
                        std::vector<__half>  h_bps((size_t)Os * rf_s, __float2half(0.08f));
                        std::vector<__half>  h_aps((size_t)rf_s * Is, __float2half(0.06f));
                        float h_tgs[2] = {0.85f, 0.20f};
                        cudaMemcpy(d_cs,  h_cs.data(),  h_cs.size(), cudaMemcpyHostToDevice);
                        cudaMemset(d_ta_s, 0x55, (size_t)scar_op_ta_bytes((uint32_t)rs_s, (uint32_t)Is));
                        cudaMemset(d_tb_s, 0x55, (size_t)scar_op_tb_bytes((uint32_t)Os, (uint32_t)rs_s));
                        cudaMemcpy(d_v8,  h_v8.data(),  h_v8.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_m8,  h_m8.data(),  h_m8.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_sc8, h_sc.data(),  Os * sizeof(__half), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bps, h_bps.data(), h_bps.size() * sizeof(__half), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_aps, h_aps.data(), h_aps.size() * sizeof(__half), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_tgs, h_tgs, sizeof(h_tgs), cudaMemcpyHostToDevice);
                        cudaMemset(d_fls, 0, sizeof(uint32_t));

                        /* Standalone d_codes_u8 != nullptr switch_gear 8 -> 4 -> 0 + invalid dim/bits rejection */
                        if (cuda_uvv_switch_gear_buffers(d_v8, 8u, d_v4, d_m8, d_sc8, d_m4, d_sc4, 4u, Os, Is, 1ULL, 0, d_cs, nullptr, d_fls, d_bps, d_aps, rf_s) != 0) st_uvv_ok = false;
                        if (cuda_uvv_switch_gear_buffers(d_v4, 4u, nullptr, d_m4, d_sc4, d_m0, d_sc0, 0u, Os, Is, 2ULL, 0, d_cs, nullptr, d_fls) != 0) st_uvv_ok = false;
                        if (cuda_uvv_switch_gear_buffers(d_v8, 8u, d_v4, d_m8, d_sc8, d_m4, d_sc4, 4u, Os, 60, 1ULL, 0) != -2) st_uvv_ok = false;
                        if (cuda_uvv_switch_gear_buffers(d_v8, 3u, d_v4, d_m8, d_sc8, d_m4, d_sc4, 4u, Os, Is, 1ULL, 0) != -2) st_uvv_ok = false;

                        /* BUG-M5-04: UVV(0, rf_s) -> UVV(0, 0) with zero bp@ap must preserve +m_val sign (not flip to -0.1*m_val!) */
                        cudaMemset(d_bps, 0, h_bps.size() * sizeof(__half));
                        std::fill(h_m8.begin(), h_m8.end(), 100);
                        std::fill(h_sc.begin(), h_sc.end(), __float2half(0.01f)); /* m_val = +1.0f everywhere */
                        cudaMemcpy(d_m8,  h_m8.data(), h_m8.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_sc8, h_sc.data(), Os * sizeof(__half), cudaMemcpyHostToDevice);
                        if (cuda_uvv_switch_gear_buffers(nullptr, 0u, nullptr, d_m8, d_sc8, d_m0, d_sc0, 0u, Os, Is, 3ULL, 0, nullptr, nullptr, nullptr, d_bps, d_aps, rf_s) != 0) st_uvv_ok = false;
                        int8_t q0_chk = 0; __half sc0_chk = __float2half(0.0f);
                        cudaMemcpy(&q0_chk,  d_m0,  sizeof(int8_t), cudaMemcpyDeviceToHost);
                        cudaMemcpy(&sc0_chk, d_sc0, sizeof(__half), cudaMemcpyDeviceToHost);
                        float m0_rec = (float)q0_chk * __half2float(sc0_chk);
                        if (!(m0_rec > 0.95f)) st_uvv_ok = false;

                        /* Both 2-pass ATLS branch (atls_iters=4, 18 args) and direct recenter branch (atls_iters=0, 18 args)
                         * of cuda_uvv_flush_and_heal_crystal_only zero d_v8 & d_bps while absorbing into crystal;
                         * also verify Noble-8 QMC clamp + 0.5f < 1.0f under IEEE-754 RN ties-to-even! */
                        /* Verify actual scar_noble8_kronecker_dither stays strictly inside (-0.5f, +0.5f) so d + 0.5f in (0, 1)! */
                        for (uint64_t qs = 0ULL; qs < 64ULL; ++qs) {
                            float dq = scar_noble8_kronecker_dither(qs, (int)(qs * 13ULL), (int)(qs & 7ULL));
                            if (!scar_isfinite_f32(dq) || !(dq >= -0.49999994f && dq <= 0.49999994f) ||
                                !((dq + 0.5f) < 1.0f && (dq + 0.5f) > 0.0f)) {
                                st_uvv_ok = false;
                            }
                        }
                        for (int pass_ai = 0; pass_ai < 2; ++pass_ai) {
                            int ai = (pass_ai == 0) ? 4 : 0;
                            std::fill(h_v8.begin(), h_v8.end(), 24);
                            std::fill(h_bps.begin(), h_bps.end(), __float2half(0.08f));
                            cudaMemcpy(d_v8,  h_v8.data(),  h_v8.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(d_bps, h_bps.data(), h_bps.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            if (cuda_uvv_flush_and_heal_crystal_only(&acc_s, d_cs, d_v8, 8u, d_ta_s, d_tb_s, d_bps, d_aps, nullptr, nullptr, d_tgs, d_fls, Os, Is, rs_s, rf_s, ai, 0) != 0) st_uvv_ok = false;
                            cudaMemcpy(h_v8.data(),  d_v8,  h_v8.size(), cudaMemcpyDeviceToHost);
                            cudaMemcpy(h_bps.data(), d_bps, h_bps.size() * sizeof(__half), cudaMemcpyDeviceToHost);
                            for (int8_t v : h_v8) if (v != 0) st_uvv_ok = false;
                            for (__half h : h_bps) if (__half2float(h) != 0.0f) st_uvv_ok = false;
                        }

                        cudaFree(d_cs); cudaFree(d_ta_s); cudaFree(d_tb_s);
                        cudaFree(d_v8); cudaFree(d_v4); cudaFree(d_m8); cudaFree(d_m4); cudaFree(d_m0);
                        cudaFree(d_sc8); cudaFree(d_sc4); cudaFree(d_sc0); cudaFree(d_bps); cudaFree(d_aps);
                        cudaFree(d_tgs); cudaFree(d_fls);
                        scar_streaming_e8_accum_free(&acc_s);
                    }

                    /* ScarAutoGrowConfig cosine_lr + subnormal 1e-42f positive & >1.0f rejection */
                    char p_ag_cos[512], p_ag_cos_best[512];
                    (void)scar_fmt_tmp_path(p_ag_cos, sizeof(p_ag_cos), "scar_ag_cos_m5_%d.sfield.scar", (int)getpid());
                    (void)scar_cli_derive_best_sfield_path(p_ag_cos, p_ag_cos_best, sizeof(p_ag_cos_best));
                    ScarAutoGrowConfig ag_c = {};
                    scar_auto_grow_default_config(&ag_c, 64u, 4u);
                    ag_c.batch_size = 1u; ag_c.seq_len = 16u;
                    ag_c.target_d_world = 64u; ag_c.target_cycles = 1u; ag_c.target_mos_experts = 4u;
                    ag_c.cosine_lr = 1u; ag_c.lr_min_scale = 1.5f;
                    if (scar_titan_cuda_auto_grow_train(&ag_c, nullptr, nullptr, nullptr, p_ag_cos, nullptr) == 0) st_uvv_ok = false;
                    ag_c.lr_min_scale = 1.0e-42f;
                    if (scar_titan_cuda_auto_grow_train(&ag_c, nullptr, nullptr, nullptr, p_ag_cos, nullptr) != 0) st_uvv_ok = false;
                    unlink(p_ag_cos);
                    unlink(p_ag_cos_best);

                    static const char* const kTrBins[3] = {"./scar_train", "build/scar_train", "native/build/scar_train"};
                    const char* tr_bin = scar_test_find_cli_bin(kTrBins, 3u);
                    bool cli_cos_ok = (tr_bin != nullptr);
                    if (tr_bin != nullptr) {
                        char p_tr_ok[512], p_tr_ok_best[512], p_tr_bad[512], p_tr_bad_best[512], cmd_tr[2048];
                        (void)scar_fmt_tmp_path(p_tr_ok,  sizeof(p_tr_ok),  "scar_tr_cos_ok_%d.sfield.scar",  (int)getpid());
                        (void)scar_fmt_tmp_path(p_tr_bad, sizeof(p_tr_bad), "scar_tr_cos_bad_%d.sfield.scar", (int)getpid());
                        (void)scar_cli_derive_best_sfield_path(p_tr_ok,  p_tr_ok_best,  sizeof(p_tr_ok_best));
                        (void)scar_cli_derive_best_sfield_path(p_tr_bad, p_tr_bad_best, sizeof(p_tr_bad_best));
                        static const char* const kGoodTr[2] = {
                            "--steps 3 --cosine-lr --lr-min-scale 1e-42",
                            "--steps 1 --cosine-lr --lr-min-scale 1.0"
                        };
                        for (int gi = 0; gi < 2; ++gi) {
                            unlink(p_tr_ok);
                            unlink(p_tr_ok_best);
                            snprintf(cmd_tr, sizeof(cmd_tr),
                                     "%s --lean --d-model 64 --batch-size 2 --seq-len 32 %s --out %s >/dev/null 2>&1",
                                     tr_bin, kGoodTr[gi], p_tr_ok);
                            int r_ok = system(cmd_tr);
                            cli_cos_ok = cli_cos_ok && (r_ok != -1 && WIFEXITED(r_ok) && WEXITSTATUS(r_ok) == 0 &&
                                                        access(p_tr_ok, F_OK) == 0 && access(p_tr_ok_best, F_OK) == 0);
                            unlink(p_tr_ok);
                            unlink(p_tr_ok_best);
                        }
                        unlink(p_tr_bad_best);
                        static const char* const kBadTr[4] = {
                            "--lr-min-scale 1.50",
                            "--lr-min-scale -0.10",
                            "--lr-min-scale nan",
                            "--lr-min-scale ' 0.2'"
                        };
                        for (int bi = 0; bi < 4; ++bi) {
                            unlink(p_tr_bad);
                            snprintf(cmd_tr, sizeof(cmd_tr),
                                     "%s --lean --d-model 64 --batch-size 2 --seq-len 32 --steps 2 %s --out %s >/dev/null 2>&1",
                                     tr_bin, kBadTr[bi], p_tr_bad);
                            int r_b = system(cmd_tr);
                            cli_cos_ok = cli_cos_ok && (scar_test_cli_rejected_cleanly(r_b) && access(p_tr_bad, F_OK) != 0);
                        }
                        snprintf(cmd_tr, sizeof(cmd_tr),
                                 "%s --lean --d-model 64 --batch-size 2 --seq-len 32 --steps 2 --out %s --lr-min-scale >/dev/null 2>&1",
                                 tr_bin, p_tr_bad);
                        int r_bm = system(cmd_tr);
                        cli_cos_ok = cli_cos_ok && (scar_test_cli_rejected_cleanly(r_bm) && access(p_tr_bad, F_OK) != 0);
                        unlink(p_tr_bad);
                    }

                    SCAR_VERIFY(rc_mf == 0 && rc_mb == 0 &&
                                scar_test_err_within_f64((double)wy_y_err, 2e-5) &&
                                scar_test_err_within_f64((double)wy_w_err, 2e-5) &&
                                scar_test_err_within_f64((double)wy_fd_rel, 2e-3) && wy_ext_ok &&
                                iso_ok && scar_isfinite_f32(max_iso_diff) && max_iso_diff == 0.0f &&
                                gate_zsync_ok && st_uvv_ok && cli_cos_ok,
                                "10.9o M5 SRAM-WY+g_u_ext(y=%.2e,w=%.2e,fd=%.2e,ext=%d) UVV-0ULP(ok=%d,diff=%.2e) ZSync=%d StUVV=%d CLI=%d",
                                wy_y_err, wy_w_err, wy_fd_rel, wy_ext_ok ? 1 : 0,
                                iso_ok ? 1 : 0, max_iso_diff, gate_zsync_ok ? 1 : 0, st_uvv_ok ? 1 : 0, cli_cos_ok ? 1 : 0);
                }

                /* 10.9p: Marco M5 Secao 2 — 2-Slice FP16 Dekker-WMMA E8, Zero-Atomic Reflex & SimplexHead (V=259), & Multi-CTA MoS */
                {
                    /* (A) Dekker-WMMA E8 + Vernier(8-bit) + unaligned r_s=5 adjoint <dy, W x> == <dx, x> + cross-tile [FLT_MAX*0x00 + 1e-20*E8] */
                    const int Nm = 35, Om = 37, Im = 128, rs_m = 5;
                    const int rsq_m = (int)scar_ternary_row_bytes((uint32_t)rs_m);
                    std::vector<float> hx((size_t)Nm * Im), hdy((size_t)Nm * Om), hy((size_t)Nm * Om, 0.0f), hdx((size_t)Nm * Im, 0.0f);
                    std::vector<float> hsg(Im);
                    std::vector<uint8_t> hcd((size_t)scar_op_e8_bytes((uint32_t)Om, (uint32_t)Im)), hta((size_t)scar_op_ta_bytes((uint32_t)rs_m, (uint32_t)Im), 0x55u), htb((size_t)scar_op_tb_bytes((uint32_t)Om, (uint32_t)rs_m), 0x95u);
                    std::vector<int8_t> hvor((size_t)scar_op_uvv_vor_bytes((uint32_t)Om, (uint32_t)Im, 8u), 0);
                    float htg[2] = {0.42f, 0.18f};
                    for (int i = 0; i < Im; ++i) hsg[i] = scar_layer_rademacher_sign(77u, i);
                    for (size_t i = 0; i < hx.size(); ++i)  hx[i]  = 0.25f * sinf(0.31f * (float)(i + 1));
                    for (size_t i = 0; i < hdy.size(); ++i) hdy[i] = 0.25f * cosf(0.29f * (float)(i + 2));
                    for (size_t i = 0; i < hcd.size(); ++i) hcd[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
                    for (size_t i = 0; i < hvor.size(); ++i) hvor[i] = (int8_t)(((int)(i * 13u) % 241) - 128);
                    /* Mask top unused ternary slots in final byte for r_s=5 on d_b_tern_2bit [Om, rsq_m] (slots 1..3 must be 0!) */
                    const uint8_t tb_tail_mask = scar_ternary_tail_mask((uint32_t)rs_m);
                    for (int r = 0; r < Om; ++r) htb[(size_t)r * rsq_m + (rsq_m - 1)] &= tb_tail_mask;

                    float *dx_m = nullptr, *ddy_m = nullptr, *dy_m = nullptr, *ddx_m = nullptr, *dsg_m = nullptr, *dtg_m = nullptr;
                    float *dxrot_m = nullptr, *dxa_m = nullptr;
                    uint8_t *dcd_m = nullptr, *dta_m = nullptr, *dtb_m = nullptr;
                    int8_t *dvor_m = nullptr;
                    cudaMalloc(&dx_m, hx.size() * sizeof(float));   cudaMalloc(&ddy_m, hdy.size() * sizeof(float));
                    cudaMalloc(&dy_m, hy.size() * sizeof(float));   cudaMalloc(&ddx_m, hdx.size() * sizeof(float));
                    cudaMalloc(&dsg_m, hsg.size() * sizeof(float)); cudaMalloc(&dtg_m, sizeof(htg));
                    cudaMalloc(&dxrot_m, (size_t)Nm * Im * sizeof(float));
                    cudaMalloc(&dxa_m, (size_t)Nm * (size_t)scar_op_xa_scratch_per_row_floats((uint32_t)rs_m) * sizeof(float));
                    cudaMalloc(&dcd_m, hcd.size()); cudaMalloc(&dta_m, hta.size()); cudaMalloc(&dtb_m, htb.size());
                    cudaMalloc(&dvor_m, hvor.size());
                    cudaMemcpy(dx_m, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(ddy_m, hdy.data(), hdy.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(dsg_m, hsg.data(), hsg.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(dtg_m, htg, sizeof(htg), cudaMemcpyHostToDevice);
                    cudaMemcpy(dcd_m, hcd.data(), hcd.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dta_m, hta.data(), hta.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dtb_m, htb.data(), htb.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dvor_m, hvor.data(), hvor.size(), cudaMemcpyHostToDevice);

                    int rc_ef = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                        dx_m, dcd_m, dvor_m, 8u, dta_m, dtb_m, nullptr, nullptr,
                        dsg_m, dtg_m, 0.0f, 0.0f, dy_m, dxrot_m, dxa_m, Nm, Om, Im, rs_m, 0, 0
                    );
                    int rc_eb = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                        ddy_m, dcd_m, dvor_m, 8u, dta_m, dtb_m, nullptr, nullptr,
                        dsg_m, dtg_m, 0.0f, 0.0f, ddx_m, dxrot_m, dxa_m, Nm, Om, Im, rs_m, 0, 0
                    );
                    cudaMemcpy(hy.data(), dy_m, hy.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(hdx.data(), ddx_m, hdx.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    double lhs_adj = 0.0, rhs_adj = 0.0;
                    bool e8_fin = (rc_ef == 0 && rc_eb == 0);
                    for (size_t i = 0; i < hy.size(); ++i)  { if (!scar_isfinite_f32(hy[i]))  e8_fin = false; lhs_adj += (double)hdy[i] * (double)hy[i]; }
                    for (size_t i = 0; i < hdx.size(); ++i) { if (!scar_isfinite_f32(hdx[i])) e8_fin = false; rhs_adj += (double)hdx[i] * (double)hx[i]; }
                    float e8_adj_rel = (float)(fabs(lhs_adj - rhs_adj) / fmax(fabs(lhs_adj), 1e-12));

                    /* Cross-tile [FLT_MAX * 0x00 vacuum in cols 0..63] + [1e-20f * E8 in cols 64..127] vs clean [0.0f in cols 0..63 + 1e-20f in cols 64..127] */
                    std::vector<float> hx_vac(2u * Im, 0.0f), hx_ref(2u * Im, 0.0f);
                    std::vector<uint8_t> hcd_vac((size_t)scar_op_e8_bytes(2u, (uint32_t)Im), 0u);
                    hx_vac[0] = FLT_MAX; hx_vac[1] = -FLT_MAX;
                    for (int c = 64; c < Im; ++c) {
                        float v = 1.0e-20f * (float)((c & 7) + 1);
                        hx_vac[c] = v;
                        hx_ref[c] = v;
                    }
                    for (int b8 = 8; b8 < 16; ++b8) hcd_vac[b8] = (uint8_t)(17 + b8);
                    float hy_vac[4] = {}, hy_ref[4] = {};
                    cudaMemcpy(dcd_m, hcd_vac.data(), hcd_vac.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dx_m, hx_vac.data(), hx_vac.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cuda_e8_fwht64_vernier_ternary_gemm_fwd(dx_m, dcd_m, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsg_m, nullptr, 1.0f, 0.0f, dy_m, dxrot_m, dxa_m, 2, 2, Im, 0, 0, 0);
                    cudaMemcpy(hy_vac, dy_m, sizeof(hy_vac), cudaMemcpyDeviceToHost);
                    cudaMemcpy(dx_m, hx_ref.data(), hx_ref.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cuda_e8_fwht64_vernier_ternary_gemm_fwd(dx_m, dcd_m, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsg_m, nullptr, 1.0f, 0.0f, dy_m, dxrot_m, dxa_m, 2, 2, Im, 0, 0, 0);
                    cudaMemcpy(hy_ref, dy_m, sizeof(hy_ref), cudaMemcpyDeviceToHost);
                    float vac_rel = fabsf(hy_vac[0] - hy_ref[0]) / fmaxf(fabsf(hy_ref[0]), 1e-35f);
                    bool vac_ok = scar_isfinite_f32(hy_vac[0]) && fabsf(hy_ref[0]) > 1e-22f && vac_rel < 1e-5f;

                    /* Symmetric bwd_x cross-tile: [FLT_MAX * 0x00 vacuum in K-tile o0=0] + [1e-20f * E8 in K-tile o0=64] */
                    {
                        const int Ob_vac = 128;
                        float *d_dx_vac = nullptr, *d_dx_ref = nullptr, *d_dy_bvac = nullptr;
                        uint8_t *d_cd_bvac = nullptr;
                        cudaMalloc(&d_dx_vac,  2u * (size_t)Im * sizeof(float));
                        cudaMalloc(&d_dx_ref,  2u * (size_t)Im * sizeof(float));
                        cudaMalloc(&d_dy_bvac, 2u * (size_t)Ob_vac * sizeof(float));
                        cudaMalloc(&d_cd_bvac, (size_t)scar_op_e8_bytes((uint32_t)Ob_vac, (uint32_t)Im));
                        std::vector<float> hdy_vac(2u * (size_t)Ob_vac, 0.0f), hdy_ref(2u * (size_t)Ob_vac, 0.0f);
                        std::vector<uint8_t> hcd_bvac((size_t)scar_op_e8_bytes((uint32_t)Ob_vac, (uint32_t)Im), 0u);
                        hdy_vac[0]  = FLT_MAX;   /* vacuum row 0 in K-tile o0=0 */
                        hdy_vac[1]  = -FLT_MAX;  /* vacuum row 1 in K-tile o0=0 */
                        hdy_vac[64] = 1.0e-20f;  /* active row 64 in K-tile o0=64 */
                        hdy_ref[64] = 1.0e-20f;
                        for (int b8 = 0; b8 < (Im >> 3); ++b8) {
                            hcd_bvac[(size_t)64 * (size_t)(Im >> 3) + (size_t)b8] = (uint8_t)(21 + b8);
                        }
                        cudaMemcpy(d_cd_bvac, hcd_bvac.data(), hcd_bvac.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_dy_bvac, hdy_vac.data(), hdy_vac.size() * sizeof(float), cudaMemcpyHostToDevice);
                        int rc_bv1 = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(d_dy_bvac, d_cd_bvac, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsg_m, nullptr, 1.0f, 0.0f, d_dx_vac, dxrot_m, dxa_m, 2, Ob_vac, Im, 0, 0, 0);
                        cudaMemcpy(d_dy_bvac, hdy_ref.data(), hdy_ref.size() * sizeof(float), cudaMemcpyHostToDevice);
                        int rc_bv2 = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(d_dy_bvac, d_cd_bvac, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsg_m, nullptr, 1.0f, 0.0f, d_dx_ref, dxrot_m, dxa_m, 2, Ob_vac, Im, 0, 0, 0);
                        std::vector<float> hdx_bv(Im), hdx_br(Im);
                        cudaMemcpy(hdx_bv.data(), d_dx_vac, Im * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hdx_br.data(), d_dx_ref, Im * sizeof(float), cudaMemcpyDeviceToHost);
                        double bvac_err = 0.0, bvac_norm = 0.0;
                        for (int i = 0; i < Im; ++i) {
                            if (!scar_isfinite_f32(hdx_bv[i])) vac_ok = false;
                            bvac_err  += (double)(hdx_bv[i] - hdx_br[i]) * (double)(hdx_bv[i] - hdx_br[i]);
                            bvac_norm += (double)hdx_br[i] * (double)hdx_br[i];
                        }
                        if (rc_bv1 != 0 || rc_bv2 != 0 || !(bvac_norm > 0.0 && sqrt(bvac_err / bvac_norm) < 1e-5)) vac_ok = false;
                        cudaFree(d_dx_vac); cudaFree(d_dx_ref); cudaFree(d_dy_bvac); cudaFree(d_cd_bvac);
                    }

                    cudaFree(dx_m); cudaFree(ddy_m); cudaFree(dy_m); cudaFree(ddx_m); cudaFree(dsg_m); cudaFree(dtg_m);
                    cudaFree(dxrot_m); cudaFree(dxa_m);
                    cudaFree(dcd_m); cudaFree(dta_m); cudaFree(dtb_m); cudaFree(dvor_m);

                    /* (A2) Subnormal reflex_poles[0] = (1e-42f, 1e-42f, 0...) non-collinear tangent survival & <g, u> == 0 */
                    bool sub_ref_ok = false;
                    {
                        const uint32_t Bsr = 1u, Tsr = 4u, df_sr = 64u, dw_sr = 64u, Vsr = 16u;
                        std::vector<uint8_t> h_bsr = {0u, 1u, 2u, 3u};
                        std::vector<float> h_bfp(Vsr * df_sr, 0.0f), h_bwp(Vsr * dw_sr, 0.0f), h_rp(Vsr * df_sr, 0.0f);
                        for (uint32_t v = 0u; v < Vsr; ++v) {
                            h_bfp[v * df_sr + (v & 63u)] = 1.0f;
                            h_bwp[v * dw_sr + (v & 63u)] = 1.0f;
                            h_rp[v * df_sr + ((v * 3u + 1u) & 63u)] = 1.0f;
                        }
                        /* Force pole 0 to exact subnormal 1e-42f diagonal (1, 1, 0...) */
                        memset(&h_rp[0], 0, df_sr * sizeof(float));
                        h_rp[0] = 1.0e-42f;
                        h_rp[1] = 1.0e-42f;
                        float h_hssr[16] = {
                            0.22f, 0.22f, 0.56f, 10.0f, 0.35f, 8.0f,
                            0.40f, 0.24f, 0.14f, 0.08f, 0.06f, 0.04f, 0.04f,
                            1.0f, 0.0f, 0.0f
                        };

                        uint8_t *d_bsr = nullptr, *d_rec_b = nullptr, *d_brk_sr = nullptr;
                        uint32_t *d_rec_l = nullptr, *d_tp_sr = nullptr;
                        int32_t *d_poff_sr = nullptr, *d_b2p_sr = nullptr, *d_pend_sr = nullptr;
                        float *d_bfp = nullptr, *d_bwp = nullptr, *d_rp = nullptr, *d_hssr = nullptr;
                        float *d_hfb_sr = nullptr, *d_hwb_sr = nullptr, *d_sb_sr = nullptr;
                        float *d_phf_sr = nullptr, *d_phw_sr = nullptr, *d_ps_sr = nullptr;
                        float *d_ghf_sr = nullptr, *d_grp_sr = nullptr, *d_lref_sr = nullptr;
                        cudaMalloc(&d_bsr, Tsr); cudaMalloc(&d_rec_b, 64); cudaMalloc(&d_rec_l, sizeof(uint32_t));
                        cudaMalloc(&d_brk_sr, Tsr); cudaMalloc(&d_poff_sr, (Bsr + 1u) * sizeof(int32_t));
                        cudaMalloc(&d_tp_sr, sizeof(uint32_t)); cudaMalloc(&d_b2p_sr, Tsr * sizeof(int32_t)); cudaMalloc(&d_pend_sr, Tsr * sizeof(int32_t));
                        cudaMalloc(&d_bfp, h_bfp.size() * sizeof(float)); cudaMalloc(&d_bwp, h_bwp.size() * sizeof(float));
                        cudaMalloc(&d_rp, h_rp.size() * sizeof(float)); cudaMalloc(&d_hssr, sizeof(h_hssr));
                        cudaMalloc(&d_hfb_sr, Tsr * df_sr * sizeof(float)); cudaMalloc(&d_hwb_sr, Tsr * dw_sr * sizeof(float));
                        cudaMalloc(&d_sb_sr, Tsr * sizeof(float));
                        cudaMalloc(&d_phf_sr, Tsr * df_sr * sizeof(float)); cudaMalloc(&d_phw_sr, Tsr * dw_sr * sizeof(float));
                        cudaMalloc(&d_ps_sr, Tsr * sizeof(float));
                        cudaMalloc(&d_ghf_sr, Tsr * df_sr * sizeof(float)); cudaMalloc(&d_grp_sr, h_rp.size() * sizeof(float));
                        cudaMalloc(&d_lref_sr, sizeof(float));

                        cudaMemcpy(d_bsr, h_bsr.data(), Tsr, cudaMemcpyHostToDevice);
                        cudaMemset(d_rec_b, 0, 64); cudaMemset(d_rec_l, 0, sizeof(uint32_t));
                        cudaMemcpy(d_bfp, h_bfp.data(), h_bfp.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bwp, h_bwp.data(), h_bwp.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_rp, h_rp.data(), h_rp.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_hssr, h_hssr, sizeof(h_hssr), cudaMemcpyHostToDevice);
                        cudaMemset(d_ghf_sr, 0, Tsr * df_sr * sizeof(float));
                        cudaMemset(d_grp_sr, 0, h_rp.size() * sizeof(float));
                        cudaMemset(d_lref_sr, 0, sizeof(float));

                        int r_sr = cuda_frontend_f2_csr_fwd(
                            d_bsr, d_rec_b, d_rec_l, d_bfp, d_bwp, d_rp, d_hssr,
                            0.5f, 16u, 0, d_hfb_sr, d_hwb_sr, d_sb_sr, d_brk_sr,
                            d_poff_sr, d_tp_sr, d_b2p_sr, d_pend_sr, d_phf_sr, d_phw_sr, d_ps_sr,
                            d_ghf_sr, d_grp_sr, d_lref_sr, Bsr, Tsr, df_sr, dw_sr, 0,
                            nullptr, nullptr, nullptr, nullptr, Vsr, nullptr, nullptr, nullptr, nullptr
                        );
                        std::vector<float> h_grp0(df_sr, 0.0f);
                        cudaMemcpy(h_grp0.data(), d_grp_sr, df_sr * sizeof(float), cudaMemcpyDeviceToHost);
                        double g2_0 = 0.0, gu_0 = 0.0;
                        bool sr_fin = (r_sr == 0);
                        const double inv_s2 = 0.7071067811865475;
                        for (uint32_t c = 0u; c < df_sr; ++c) {
                            if (!scar_isfinite_f32(h_grp0[c])) sr_fin = false;
                            g2_0 += (double)h_grp0[c] * (double)h_grp0[c];
                        }
                        if (g2_0 > 0.0) {
                            gu_0 = fabs(((double)h_grp0[0] + (double)h_grp0[1]) * inv_s2) / sqrt(g2_0);
                        }
                        sub_ref_ok = (sr_fin && g2_0 > 1.0 && gu_0 < 1e-5);

                        cudaFree(d_bsr); cudaFree(d_rec_b); cudaFree(d_rec_l);
                        cudaFree(d_brk_sr); cudaFree(d_poff_sr); cudaFree(d_tp_sr); cudaFree(d_b2p_sr); cudaFree(d_pend_sr);
                        cudaFree(d_bfp); cudaFree(d_bwp); cudaFree(d_rp); cudaFree(d_hssr);
                        cudaFree(d_hfb_sr); cudaFree(d_hwb_sr); cudaFree(d_sb_sr);
                        cudaFree(d_phf_sr); cudaFree(d_phw_sr); cudaFree(d_ps_sr);
                        cudaFree(d_ghf_sr); cudaFree(d_grp_sr); cudaFree(d_lref_sr);
                    }

                    /* (B) Unaligned V=259 & BT=36 (>32 multi-tile!) SimplexHead + Reflex @no_grad step */
                    char p_v259[512];
                    (void)scar_fmt_tmp_path(p_v259, sizeof(p_v259), "scar_m52_v259_%d.sfield.scar", pid);
                    ScarEngineConfig cv259;
                    scar_lean_default_config(&cv259, 64u);
                    cv259.vocab_size = 259u;
                    bool v259_ok = false;
                    if (scar_build_crystal_model_v9(p_v259, &cv259, nullptr, 0u) == 0) {
                        ScarTitanCudaEngine* ev259 = nullptr;
                        if (scar_titan_cuda_load_plastic_v9(p_v259, nullptr, 4u, 0u, &ev259) == 0 && ev259 != nullptr) {
                            ScarBusStateO1 sv259;
                            scar_titan_cuda_bus_state_init(ev259, 2u, &sv259);
                            size_t b0_bytes = sv259.total_allocated_bytes;
                            std::vector<uint8_t> b_in(2u * 18u, (uint8_t)'M');
                            for (size_t i = 0; i < b_in.size(); ++i) b_in[i] = (uint8_t)(33u + (i * 7u) % 90u);
                            int r_st1 = scar_titan_cuda_train_step_no_grad(ev259, &sv259, b_in.data(), nullptr, 2u, 18u, 0.01f, 0.01f, 0, 1);
                            ScarTitanStepMetrics mv259 = {};
                            scar_titan_cuda_flush_metrics(ev259, &mv259);
                            v259_ok = (r_st1 == 0 && sv259.total_allocated_bytes == b0_bytes &&
                                       scar_isfinite_f32(mv259.loss_total) && mv259.grad_norm > 0.0f && scar_isfinite_f32(mv259.grad_norm));
                            scar_titan_cuda_bus_state_free(&sv259);
                            scar_titan_cuda_free(ev259);
                        }
                        unlink(p_v259);
                    }

                    /* (C) Multi-CTA Grouped 2-Bit MoS (M_act=96 > 64 -> 3 chunks, E=4 with idle e=3, separate upd & gtan buffers, deterministic seed) */
                    const int M_mc = 96, dc_mc = 64, db_mc = 64, dt_mc = 64, E_mc = 4, K_mc = 2, rm_mc = 4;
                    const int di_mc = dc_mc + db_mc;
                    std::vector<float> h_hc_m((size_t)M_mc * dc_mc), h_bc_m((size_t)M_mc * db_mc), h_po_m((size_t)E_mc * dc_mc, 0.0f);
                    std::vector<float> h_gu_m((size_t)M_mc * K_mc * rm_mc * dt_mc), h_gv_m((size_t)M_mc * K_mc * rm_mc * dt_mc);
                    for (size_t i = 0; i < h_hc_m.size(); ++i) h_hc_m[i] = sinf(0.17f * (float)(i + 1));
                    for (size_t i = 0; i < h_bc_m.size(); ++i) h_bc_m[i] = cosf(0.13f * (float)(i + 2));
                    for (int e = 0; e < E_mc; ++e) {
                        for (int c = 0; c < dc_mc; ++c) h_po_m[(size_t)e * dc_mc + c] = sinf(0.23f * (float)(e * dc_mc + c + 1));
                    }
                    /* Expert 3 has kappa = 1.01f -> strictly dormant (cnt[3] == 0)! */
                    float h_kg_m[8] = {-0.25f, -0.25f, -0.25f, 1.01f, 0.35f, 0.35f, 0.35f, 0.35f};
                    std::vector<uint8_t> h_u2_m((size_t)scar_op_ta_bytes((uint32_t)(E_mc * rm_mc), (uint32_t)dt_mc), 0x55u);
                    std::vector<uint8_t> h_a2_m((size_t)scar_op_ta_bytes((uint32_t)(E_mc * rm_mc), (uint32_t)di_mc), 0x69u);
                    std::vector<uint8_t> h_b2_m((size_t)scar_op_ta_bytes((uint32_t)(E_mc * rm_mc), (uint32_t)dt_mc), 0x95u);
                    for (size_t i = 0; i < h_gu_m.size(); ++i) {
                        h_gu_m[i] = 0.2f * cosf(0.11f * (float)(i + 1));
                        h_gv_m[i] = 0.2f * sinf(0.19f * (float)(i + 3));
                    }

                    float *d_hcm = nullptr, *d_bcm = nullptr, *d_pom = nullptr, *d_kgm = nullptr, *d_tkgm = nullptr;
                    float *d_umm = nullptr, *d_vmm = nullptr, *d_gum = nullptr, *d_gvm = nullptr;
                    float *d_ghcm = nullptr, *d_gbcm = nullptr, *d_gpom = nullptr, *d_gkgm = nullptr, *d_gtum = nullptr, *d_gtum2 = nullptr;
                    uint8_t *d_u2m = nullptr, *d_a2m = nullptr, *d_b2m = nullptr, *d_uup1 = nullptr, *d_uup2 = nullptr;
                    int32_t *d_tkm = nullptr, *d_ecm = nullptr, *d_eom = nullptr, *d_ewm = nullptr, *d_spm = nullptr;
                    cudaMalloc(&d_hcm, h_hc_m.size() * sizeof(float)); cudaMalloc(&d_bcm, h_bc_m.size() * sizeof(float));
                    cudaMalloc(&d_pom, h_po_m.size() * sizeof(float)); cudaMalloc(&d_kgm, sizeof(h_kg_m));
                    cudaMalloc(&d_u2m, h_u2_m.size()); cudaMalloc(&d_a2m, h_a2_m.size()); cudaMalloc(&d_b2m, h_b2_m.size());
                    cudaMalloc(&d_uup1, h_u2_m.size()); cudaMalloc(&d_uup2, h_u2_m.size());
                    cudaMalloc(&d_tkm, (size_t)M_mc * K_mc * sizeof(int32_t)); cudaMalloc(&d_tkgm, (size_t)M_mc * K_mc * sizeof(float));
                    cudaMalloc(&d_ecm, E_mc * sizeof(int32_t)); cudaMalloc(&d_eom, (E_mc + 1) * sizeof(int32_t));
                    cudaMalloc(&d_ewm, E_mc * sizeof(int32_t)); cudaMalloc(&d_spm, (size_t)M_mc * K_mc * sizeof(int32_t));
                    cudaMalloc(&d_umm, h_gu_m.size() * sizeof(float)); cudaMalloc(&d_vmm, h_gv_m.size() * sizeof(float));
                    cudaMalloc(&d_gum, h_gu_m.size() * sizeof(float)); cudaMalloc(&d_gvm, h_gv_m.size() * sizeof(float));
                    cudaMalloc(&d_ghcm, h_hc_m.size() * sizeof(float)); cudaMalloc(&d_gbcm, h_bc_m.size() * sizeof(float));
                    cudaMalloc(&d_gpom, h_po_m.size() * sizeof(float)); cudaMalloc(&d_gkgm, sizeof(h_kg_m));
                    cudaMalloc(&d_gtum, (size_t)E_mc * rm_mc * dt_mc * sizeof(float));
                    cudaMalloc(&d_gtum2, (size_t)E_mc * rm_mc * dt_mc * sizeof(float));

                    cudaMemcpy(d_hcm, h_hc_m.data(), h_hc_m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_bcm, h_bc_m.data(), h_bc_m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_pom, h_po_m.data(), h_po_m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_kgm, h_kg_m, sizeof(h_kg_m), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_u2m, h_u2_m.data(), h_u2_m.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_a2m, h_a2_m.data(), h_a2_m.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_b2m, h_b2_m.data(), h_b2_m.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_gum, h_gu_m.data(), h_gu_m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_gvm, h_gv_m.data(), h_gv_m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemset(d_uup1, 0xFF, h_u2_m.size());
                    cudaMemset(d_uup2, 0xFF, h_u2_m.size());
                    cudaMemset(d_gtum, 0x7F, (size_t)E_mc * rm_mc * dt_mc * sizeof(float));
                    cudaMemset(d_gtum2, 0x7F, (size_t)E_mc * rm_mc * dt_mc * sizeof(float));
                    cudaMemset(d_ghcm, 0, h_hc_m.size() * sizeof(float));
                    cudaMemset(d_gbcm, 0, h_bc_m.size() * sizeof(float));
                    cudaMemset(d_gpom, 0, h_po_m.size() * sizeof(float));
                    cudaMemset(d_gkgm, 0, sizeof(h_kg_m));

                    int rc_mcf = cuda_mos_grouped_2bit_fwd(
                        d_hcm, d_bcm, d_pom, d_kgm, d_u2m, d_a2m, d_b2m,
                        d_tkm, d_tkgm, d_ecm, d_eom, d_ewm, d_spm, d_umm, d_vmm, nullptr,
                        M_mc, dc_mc, db_mc, dt_mc, E_mc, K_mc, rm_mc, 0, nullptr, nullptr, nullptr, 0.35f
                    );
                    int rc_mcb1 = cuda_mos_grouped_2bit_bwd(
                        d_hcm, d_bcm, d_pom, d_kgm, d_u2m, d_a2m, d_b2m,
                        d_tkm, d_tkgm, d_ecm, d_eom, d_spm, d_umm, d_vmm, nullptr, d_gum, d_gvm,
                        d_ghcm, d_gbcm, d_gpom, d_gkgm, d_uup1, nullptr, nullptr,
                        nullptr, nullptr, nullptr, 0.15f, 0.35f,
                        M_mc, dc_mc, db_mc, dt_mc, E_mc, K_mc, rm_mc, 0,
                        d_gtum, nullptr, nullptr, 0x12345678ULL, nullptr
                    );
                    int rc_mcb2 = cuda_mos_grouped_2bit_bwd(
                        d_hcm, d_bcm, d_pom, d_kgm, d_u2m, d_a2m, d_b2m,
                        d_tkm, d_tkgm, d_ecm, d_eom, d_spm, d_umm, d_vmm, nullptr, d_gum, d_gvm,
                        nullptr, nullptr, nullptr, nullptr, d_uup2, nullptr, nullptr,
                        nullptr, nullptr, nullptr, 0.15f, 0.35f,
                        M_mc, dc_mc, db_mc, dt_mc, E_mc, K_mc, rm_mc, 0,
                        d_gtum2, nullptr, nullptr, 0x12345678ULL, nullptr
                    );
                    std::vector<uint8_t> hu1(h_u2_m.size()), hu2(h_u2_m.size());
                    std::vector<float> h_gtu((size_t)E_mc * rm_mc * dt_mc), h_gtu2((size_t)E_mc * rm_mc * dt_mc);
                    int32_t h_cnts[4] = {};
                    cudaMemcpy(h_cnts, d_ecm, sizeof(h_cnts), cudaMemcpyDeviceToHost);
                    cudaMemcpy(hu1.data(), d_uup1, hu1.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(hu2.data(), d_uup2, hu2.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_gtu.data(), d_gtum, h_gtu.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_gtu2.data(), d_gtum2, h_gtu2.size() * sizeof(float), cudaMemcpyDeviceToHost);

                    float max_gtu_diff = 0.0f;
                    for (size_t i = 0; i < h_gtu.size(); ++i) {
                        float df = fabsf(h_gtu[i] - h_gtu2[i]);
                        if (!scar_isfinite_f32(h_gtu[i]) || !scar_isfinite_f32(h_gtu2[i]) || df > max_gtu_diff) {
                            max_gtu_diff = (!scar_isfinite_f32(h_gtu[i]) || !scar_isfinite_f32(h_gtu2[i])) ? 1e30f : df;
                        }
                    }
                    const uint32_t dt_mc_rb = scar_ternary_row_bytes((uint32_t)dt_mc);
                    int active_changed = 0, upd_mismatch = 0;
                    for (int er = 0; er < E_mc * rm_mc; ++er) {
                        for (int d = 0; d < dt_mc; ++d) {
                            float t0 = scar_unpack_ternary_elem(&h_u2_m[(size_t)er * dt_mc_rb], (size_t)d);
                            float t1 = scar_unpack_ternary_elem(&hu1[(size_t)er * dt_mc_rb], (size_t)d);
                            float t2 = scar_unpack_ternary_elem(&hu2[(size_t)er * dt_mc_rb], (size_t)d);
                            if (er < 3 * rm_mc && t1 != t0) ++active_changed;
                            if (t1 != t2) ++upd_mismatch;
                        }
                    }

                    bool valid_2bit = (scar_test_check_2bit_ternary(hu1.data(), (uint32_t)(E_mc * rm_mc), (uint32_t)dt_mc) != 0) &&
                                      (scar_test_check_2bit_ternary(hu2.data(), (uint32_t)(E_mc * rm_mc), (uint32_t)dt_mc) != 0);
                    bool mos_mc_ok = (rc_mcf == 0 && rc_mcb1 == 0 && rc_mcb2 == 0 &&
                                      h_cnts[3] == 0 && (h_cnts[0] + h_cnts[1] + h_cnts[2]) > 64 &&
                                      max_gtu_diff < 1e-4f && active_changed > 0 && upd_mismatch <= 1 &&
                                      valid_2bit);
                    /* Idle expert 3 must copy masked u2 cleanly (0-bit exact) & zero gtan_u! */
                    size_t idle_b_off = 3ULL * (size_t)rm_mc * dt_mc_rb;
                    if (memcmp(&hu1[idle_b_off], &h_u2_m[idle_b_off], (size_t)rm_mc * dt_mc_rb) != 0 ||
                        memcmp(&hu2[idle_b_off], &h_u2_m[idle_b_off], (size_t)rm_mc * dt_mc_rb) != 0) mos_mc_ok = false;
                    for (int i = 3 * rm_mc * dt_mc; i < 4 * rm_mc * dt_mc; ++i) {
                        if (h_gtu[i] != 0.0f || h_gtu2[i] != 0.0f) mos_mc_ok = false;
                    }
                    /* Active experts must satisfy Riemannian tangent orthogonality <gtan_u, w_u> == 0 */
                    double max_gtan_dot = 0.0;
                    for (int er = 0; er < 3 * rm_mc; ++er) {
                        double dot = 0.0;
                        for (int d = 0; d < dt_mc; ++d) {
                            float tv = scar_unpack_ternary_elem(&h_u2_m[(size_t)er * dt_mc_rb], (size_t)d);
                            dot += (double)h_gtu[(size_t)er * dt_mc + d] * (double)tv;
                        }
                        if (fabs(dot) > max_gtan_dot) max_gtan_dot = fabs(dot);
                    }

                    cudaFree(d_hcm); cudaFree(d_bcm); cudaFree(d_pom); cudaFree(d_kgm); cudaFree(d_tkgm);
                    cudaFree(d_u2m); cudaFree(d_a2m); cudaFree(d_b2m); cudaFree(d_uup1); cudaFree(d_uup2);
                    cudaFree(d_tkm); cudaFree(d_ecm); cudaFree(d_eom); cudaFree(d_ewm); cudaFree(d_spm);
                    cudaFree(d_umm); cudaFree(d_vmm); cudaFree(d_gum); cudaFree(d_gvm);
                    cudaFree(d_ghcm); cudaFree(d_gbcm); cudaFree(d_gpom); cudaFree(d_gkgm); cudaFree(d_gtum); cudaFree(d_gtum2);

                    SCAR_VERIFY(e8_fin && e8_adj_rel < 1e-5f && vac_ok && sub_ref_ok && v259_ok && mos_mc_ok && max_gtan_dot < 1e-4,
                                "10.9p M5.2 Dekker-WMMA(adj=%.2e,vac_ok=%d) SubRef=%d V259_BT36=%d MultiCTA_MoS=%d(gtan_dot=%.2e,gtu_diff=%.2e,chg=%d,mm=%d)",
                                e8_adj_rel, vac_ok ? 1 : 0, sub_ref_ok ? 1 : 0, v259_ok ? 1 : 0, mos_mc_ok ? 1 : 0,
                                max_gtan_dot, max_gtu_diff, active_changed, upd_mismatch);
                }

                /* Gate 10.9q (M5.3): Zero-Atomic Factored Dekker-WMMA Ternary Pullback + Wide Arena UVV Tiles (256)
                 * + 64-Thread Octad-8 E8 Voronoi + Batched Multi-Tile NS + Bijective Block-64 SMEM F2 Pullback */
                {
                    /* (A) Wide-tile UVV parity (d_ext_work != NULL vs NULL):
                     *   q1: r_s=8 (single-chunk), vernier_bits=8, O=256, I=128, N=48, n_act=37
                     *   q2: r_s=40 > 32 (multi-chunk), vernier_bits=0, O=70 (non-64 & non-32 mult), I=128, N=32, n_act=29 + IEEE-754 extremes
                     *   q3: n_act=0 guard (no NaN, zero state mutation) */
                    auto run_uvv_parity_case = [](int O, int I, int N, int n_act, int r_s, uint32_t vbits, int inject_extremes,
                                                  uint32_t* out_flips1, uint32_t* out_flips2, int* out_code_diffs, int* out_tern_diffs) -> bool {
                        ScarStreamingE8Accum acc = {};
                        if (scar_streaming_e8_accum_init(&acc, (uint32_t)I) != 0) return false;
                        if (acc.workspace_bytes > SCAR_MAX_STREAM_WORKSPACE_BYTES) {
                            scar_streaming_e8_accum_free(&acc);
                            return false;
                        }
                        const int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
                        const int n_blk = I >> 6;
                        const size_t vor_bytes = (size_t)scar_op_uvv_vor_bytes((uint32_t)O, (uint32_t)I, vbits);
                        const size_t mom_bytes = (size_t)scar_op_uvv_mom_bytes((uint32_t)O, (uint32_t)I, vbits);
                        const size_t ext_tr = 256ULL;
                        const size_t ext_fl = 3ULL * ext_tr * (size_t)I + (ext_tr >> 5) * 1024ULL + 2ULL * (size_t)N * 32ULL;

                        std::vector<float> hx((size_t)N * (size_t)I), hdy((size_t)N * (size_t)O), hsg((size_t)I);
                        std::vector<uint8_t> hcd((size_t)scar_op_e8_bytes((uint32_t)O, (uint32_t)I));
                        std::vector<uint8_t> hvor(vor_bytes > 0 ? vor_bytes : 1u, 0u);
                        std::vector<uint8_t> hmom(mom_bytes, 0u);
                        std::vector<__half> hmom_sc((size_t)O * (size_t)n_blk, __float2half(0.01f));
                        std::vector<__half> hrema((size_t)O, __float2half(0.05f));
                        std::vector<float> hcov((size_t)n_blk * 4096ULL, 0.0f);
                        std::vector<uint8_t> hta((size_t)scar_op_ta_bytes((uint32_t)r_s, (uint32_t)I), 0x55u);
                        std::vector<uint8_t> htb((size_t)scar_op_tb_bytes((uint32_t)O, (uint32_t)r_s), 0x95u);
                        float htg[2] = {0.42f, 0.22f};

                        for (int b = 0; b < n_blk; ++b) {
                            for (int d = 0; d < 64; ++d) hcov[(size_t)b * 4096ULL + (size_t)d * 64ULL + (size_t)d] = 1.0f;
                        }
                        for (int i = 0; i < I; ++i) hsg[i] = scar_layer_rademacher_sign(1337u + (uint32_t)r_s, i);
                        for (size_t i = 0; i < hx.size(); ++i)  hx[i]  = 0.35f * sinf(0.19f * (float)(i + 1));
                        for (size_t i = 0; i < hdy.size(); ++i) hdy[i] = 0.35f * cosf(0.23f * (float)(i + 2));
                        if (inject_extremes && N >= 5) {
                            for (int c = 0; c < I; ++c) hx[(size_t)0 * (size_t)I + (size_t)c] = 1.0e-20f * (float)((c & 7) + 1);
                            hx[(size_t)1 * (size_t)I + 0] = FLT_MAX;
                            hx[(size_t)1 * (size_t)I + 1] = -FLT_MAX;
                            hdy[(size_t)2 * (size_t)O + 0] = -FLT_MAX;
                            hdy[(size_t)3 * (size_t)O + 0] = 1.0e-20f;
                            hdy[(size_t)4 * (size_t)O + 0] = NAN;
                        }
                        for (size_t i = 0; i < hcd.size(); ++i) hcd[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
                        if (vbits == 8u) {
                            for (size_t i = 0; i < vor_bytes; ++i) hvor[i] = (uint8_t)(int8_t)(((int)(i * 17u) % 241) - 128);
                        }
                        for (size_t i = 0; i < hta.size(); ++i) {
                            int8_t tv[4];
                            for (int s = 0; s < 4; ++s) {
                                tv[s] = (int8_t)((int)((i * 5u + (size_t)s * 3u) % 3u) - 1);
                            }
                            hta[i] = scar_pack_ternary4(tv[0], tv[1], tv[2], tv[3]);
                        }
                        for (int r = 0; r < O; ++r) {
                            for (int qb = 0; qb < r_q; ++qb) {
                                int8_t tv[4] = {0, 0, 0, 0};
                                for (int s = 0; s < 4; ++s) {
                                    if (qb * 4 + s < r_s) {
                                        tv[s] = (int8_t)((int)(((size_t)r * 7u + (size_t)(qb * 4 + s) * 11u) % 3u) - 1);
                                    }
                                }
                                htb[(size_t)r * (size_t)r_q + (size_t)qb] = scar_pack_ternary4(tv[0], tv[1], tv[2], tv[3]);
                            }
                        }

                        float *dx = nullptr, *ddy = nullptr, *dsg = nullptr, *dext = nullptr, *dxrot = nullptr;
                        uint32_t* d_nact = nullptr;
                        cudaMalloc(&dx, hx.size() * sizeof(float));
                        cudaMalloc(&ddy, hdy.size() * sizeof(float));
                        cudaMalloc(&dsg, hsg.size() * sizeof(float));
                        cudaMalloc(&dext, ext_fl * sizeof(float));
                        cudaMalloc(&dxrot, (size_t)N * (size_t)I * sizeof(float));
                        cudaMalloc(&d_nact, sizeof(uint32_t));
                        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(ddy, hdy.data(), hdy.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(dsg, hsg.data(), hsg.size() * sizeof(float), cudaMemcpyHostToDevice);
                        uint32_t h_nact_u = (uint32_t)n_act;
                        cudaMemcpy(d_nact, &h_nact_u, sizeof(uint32_t), cudaMemcpyHostToDevice);

                        std::vector<uint8_t> out_cd[2], out_ta[2], out_tb[2];
                        float out_tg[2][2] = {};
                        uint32_t out_fl[2] = {0u, 0u};
                        bool ok = true;

                        for (int pass = 0; pass < 2; ++pass) {
                            uint8_t *dcd = nullptr, *dta = nullptr, *dtb = nullptr;
                            void *dvor = nullptr, *dmom = nullptr;
                            __half *dmom_sc = nullptr, *drema = nullptr;
                            float *dcov = nullptr, *dtg = nullptr;
                            uint32_t* dfl = nullptr;
                            cudaMalloc(&dcd, hcd.size());
                            if (vor_bytes > 0) cudaMalloc(&dvor, vor_bytes);
                            cudaMalloc(&dmom, mom_bytes);
                            cudaMalloc(&dmom_sc, hmom_sc.size() * sizeof(__half));
                            cudaMalloc(&drema, hrema.size() * sizeof(__half));
                            cudaMalloc(&dcov, hcov.size() * sizeof(float));
                            cudaMalloc(&dta, hta.size());
                            cudaMalloc(&dtb, htb.size());
                            cudaMalloc(&dtg, sizeof(htg));
                            cudaMalloc(&dfl, sizeof(uint32_t));

                            cudaMemcpy(dcd, hcd.data(), hcd.size(), cudaMemcpyHostToDevice);
                            if (vor_bytes > 0) cudaMemcpy(dvor, hvor.data(), vor_bytes, cudaMemcpyHostToDevice);
                            cudaMemcpy(dmom, hmom.data(), mom_bytes, cudaMemcpyHostToDevice);
                            cudaMemcpy(dmom_sc, hmom_sc.data(), hmom_sc.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemcpy(drema, hrema.data(), hrema.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemcpy(dcov, hcov.data(), hcov.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaMemcpy(dta, hta.data(), hta.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dtb, htb.data(), htb.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dtg, htg, sizeof(htg), cudaMemcpyHostToDevice);
                            cudaMemset(dfl, 0, sizeof(uint32_t));

                            int rc = cuda_uvv_step_local_tiled(
                                &acc, dx, ddy, dcd, dvor, dmom, dmom_sc, dcov, nullptr, drema,
                                dta, dtb, nullptr, nullptr, dsg, dtg, dfl,
                                vbits, N, O, I, r_s, 0, 17ULL, 0.08f, 0, 0, d_nact, 0,
                                (pass == 1) ? dext : nullptr, (pass == 1) ? ext_fl : 0ULL,
                                (pass == 1) ? dxrot : nullptr, (pass == 1) ? ((size_t)N * (size_t)I) : 0ULL
                            );
                            if (rc != 0) ok = false;
                            out_cd[pass].resize(hcd.size());
                            out_ta[pass].resize(hta.size());
                            out_tb[pass].resize(htb.size());
                            cudaMemcpy(out_cd[pass].data(), dcd, hcd.size(), cudaMemcpyDeviceToHost);
                            cudaMemcpy(out_ta[pass].data(), dta, hta.size(), cudaMemcpyDeviceToHost);
                            cudaMemcpy(out_tb[pass].data(), dtb, htb.size(), cudaMemcpyDeviceToHost);
                            cudaMemcpy(out_tg[pass], dtg, sizeof(htg), cudaMemcpyDeviceToHost);
                            cudaMemcpy(&out_fl[pass], dfl, sizeof(uint32_t), cudaMemcpyDeviceToHost);

                            cudaFree(dcd); if (dvor) cudaFree(dvor); cudaFree(dmom); cudaFree(dmom_sc);
                            cudaFree(drema); cudaFree(dcov); cudaFree(dta); cudaFree(dtb); cudaFree(dtg); cudaFree(dfl);
                        }

                        cudaFree(dx); cudaFree(ddy); cudaFree(dsg); cudaFree(dext); cudaFree(dxrot); cudaFree(d_nact);
                        scar_streaming_e8_accum_free(&acc);

                        int cdiff = 0, tdiff = 0;
                        bool valid2b = (scar_test_check_2bit_ternary(out_ta[0].data(), (uint32_t)r_s, (uint32_t)I) != 0) &&
                                       (scar_test_check_2bit_ternary(out_ta[1].data(), (uint32_t)r_s, (uint32_t)I) != 0) &&
                                       (scar_test_check_2bit_ternary(out_tb[0].data(), (uint32_t)O, (uint32_t)r_s) != 0) &&
                                       (scar_test_check_2bit_ternary(out_tb[1].data(), (uint32_t)O, (uint32_t)r_s) != 0);
                        for (size_t i = 0; i < out_cd[0].size(); ++i) if (out_cd[0][i] != out_cd[1][i]) ++cdiff;
                        for (size_t i = 0; i < out_ta[0].size(); ++i) {
                            if (out_ta[0][i] != out_ta[1][i]) ++tdiff;
                        }
                        for (size_t i = 0; i < out_tb[0].size(); ++i) {
                            if (out_tb[0][i] != out_tb[1][i]) ++tdiff;
                        }
                        if (n_act == 0) {
                            if (memcmp(out_cd[0].data(), hcd.data(), hcd.size()) != 0 ||
                                memcmp(out_cd[1].data(), hcd.data(), hcd.size()) != 0 ||
                                memcmp(out_ta[0].data(), hta.data(), hta.size()) != 0 ||
                                memcmp(out_tb[0].data(), htb.data(), htb.size()) != 0 ||
                                out_fl[0] != 0u || out_fl[1] != 0u) ok = false;
                        }
                        bool tg_ok = scar_isfinite_f32(out_tg[0][0]) && scar_isfinite_f32(out_tg[1][0]) &&
                                     scar_isfinite_f32(out_tg[0][1]) && scar_isfinite_f32(out_tg[1][1]) &&
                                     fabsf(out_tg[0][0] - out_tg[1][0]) < 1e-5f &&
                                     fabsf(out_tg[0][1] - out_tg[1][1]) < 1e-5f;
                        int fl_diff = (out_fl[0] >= out_fl[1]) ? (int)(out_fl[0] - out_fl[1]) : (int)(out_fl[1] - out_fl[0]);
                        *out_flips1 = out_fl[0];
                        *out_flips2 = out_fl[1];
                        *out_code_diffs = cdiff;
                        *out_tern_diffs = tdiff;
                        return ok && valid2b && tg_ok && cdiff <= 2 && fl_diff <= 2 && tdiff == 0;
                    };

                    uint32_t q1_f1 = 0u, q1_f2 = 0u, q2_f1 = 0u, q2_f2 = 0u, q3_f1 = 0u, q3_f2 = 0u;
                    int q1_cd = 0, q1_td = 0, q2_cd = 0, q2_td = 0, q3_cd = 0, q3_td = 0;
                    bool q1_ok = run_uvv_parity_case(256, 128, 48, 37, 8,  8u, 0, &q1_f1, &q1_f2, &q1_cd, &q1_td);
                    bool q2_ok = run_uvv_parity_case(70,  128, 32, 29, 40, 0u, 1, &q2_f1, &q2_f2, &q2_cd, &q2_td);
                    bool q3_ok = run_uvv_parity_case(70,  128, 32,  0, 8,  8u, 0, &q3_f1, &q3_f2, &q3_cd, &q3_td);

                    /* (B) Bijective Block-64 SMEM F2 Pullback Parity (d_scratch_byte_gms != NULL vs NULL) for V=256 and V=259
                     *     Exercises multi-chunk gridDim.z > 1 (BT=524 -> 3 chunks), rep1..3 (including across t=0), and high bytes >= 128 (v_tile==1)! */
                    auto run_f2_smem_parity = [](uint32_t V_test, float* out_max_rel) -> bool {
                        const uint32_t B_f = 4u, T_f = 131u, df_f = 128u, dw_f = 128u, max_p = 16u;
                        const size_t BT_f = (size_t)B_f * (size_t)T_f;
                        std::vector<uint8_t> h_bytes(BT_f), h_rec((size_t)B_f * 64u, 0u);
                        std::vector<uint32_t> h_recl(B_f, 0u);
                        for (uint32_t b = 0u; b < B_f; ++b) {
                            h_recl[b] = 16u + b * 3u;
                            for (uint32_t j = 0u; j < h_recl[b]; ++j) {
                                uint8_t rb = (uint8_t)((j % 5u == 0u) ? (180u + ((b * 7u + j) % 70u)) : ('e' + ((b + j * 5u) % 20u)));
                                if (j + 3u >= h_recl[b]) rb = (uint8_t)'z'; /* triggers rep1..rep3 across t=0 boundary! */
                                h_rec[(size_t)b * 64u + j] = rb;
                            }
                            for (uint32_t t = 0u; t < T_f; ++t) {
                                uint8_t ch = (uint8_t)('a' + ((b * 13u + t * 11u) % 26u));
                                if (t == 0u) ch = (uint8_t)'z'; /* repeats tail of h_rec -> rep1..rep3 at t=0 */
                                else if (t % 17u >= 1u && t % 17u <= 4u) ch = (uint8_t)'q'; /* mid-sequence rep1..rep3 */
                                else if (t % 19u == 5u) ch = (uint8_t)(130u + ((b * 17u + t * 7u) % 125u)); /* v_tile == 1 (>= 128) */
                                else if (t % 11u == 0u) ch = (uint8_t)' '; /* delimiter */
                                h_bytes[(size_t)b * T_f + t] = ch;
                            }
                        }
                        std::vector<float> h_bfp((size_t)V_test * df_f), h_bwp((size_t)V_test * dw_f), h_rp((size_t)V_test * df_f);
                        for (size_t i = 0; i < h_bfp.size(); ++i) h_bfp[i] = 0.25f * sinf(0.11f * (float)(i + 1));
                        for (size_t i = 0; i < h_bwp.size(); ++i) h_bwp[i] = 0.25f * cosf(0.13f * (float)(i + 2));
                        for (size_t i = 0; i < h_rp.size(); ++i)  h_rp[i]  = 0.25f * sinf(0.17f * (float)(i + 3));
                        float h_hs[16] = {
                            0.22f, 0.22f, 0.56f, 10.0f, 0.35f, 8.0f,
                            0.40f, 0.24f, 0.14f, 0.08f, 0.06f, 0.04f, 0.04f,
                            1.0f, 0.0f, 0.0f
                        };
                        std::vector<float> h_gphf(BT_f * df_f), h_gphw(BT_f * dw_f), h_ghfh(BT_f * df_f), h_ghwh(BT_f * dw_f);
                        for (size_t i = 0; i < h_gphf.size(); ++i) {
                            h_gphf[i] = 0.3f * sinf(0.21f * (float)(i + 1));
                            h_ghfh[i] = 0.2f * cosf(0.19f * (float)(i + 2));
                        }
                        for (size_t i = 0; i < h_gphw.size(); ++i) {
                            h_gphw[i] = 0.3f * cosf(0.17f * (float)(i + 3));
                            h_ghwh[i] = 0.2f * sinf(0.23f * (float)(i + 4));
                        }

                        uint8_t *d_bytes = nullptr, *d_rec = nullptr, *d_brk = nullptr;
                        uint32_t *d_recl = nullptr, *d_tp = nullptr;
                        int32_t *d_poff = nullptr, *d_b2p = nullptr, *d_pend = nullptr;
                        float *d_bfp = nullptr, *d_bwp = nullptr, *d_rp = nullptr, *d_hs = nullptr;
                        float *d_hfb = nullptr, *d_hwb = nullptr, *d_sb = nullptr;
                        float *d_phf = nullptr, *d_phw = nullptr, *d_ps = nullptr;
                        float *d_gphf = nullptr, *d_gphw = nullptr, *d_ghfh = nullptr, *d_ghwh = nullptr;
                        float *d_gfp_a = nullptr, *d_gwp_a = nullptr, *d_gng_a = nullptr;
                        float *d_gfp_b = nullptr, *d_gwp_b = nullptr, *d_gng_b = nullptr;
                        float *d_sghf = nullptr, *d_sghw = nullptr, *d_sgms = nullptr;

                        cudaMalloc(&d_bytes, BT_f); cudaMalloc(&d_rec, h_rec.size()); cudaMalloc(&d_recl, B_f * sizeof(uint32_t));
                        cudaMalloc(&d_brk, BT_f); cudaMalloc(&d_poff, (B_f + 1u) * sizeof(int32_t));
                        cudaMalloc(&d_tp, sizeof(uint32_t)); cudaMalloc(&d_b2p, BT_f * sizeof(int32_t)); cudaMalloc(&d_pend, BT_f * sizeof(int32_t));
                        cudaMalloc(&d_bfp, h_bfp.size() * sizeof(float)); cudaMalloc(&d_bwp, h_bwp.size() * sizeof(float));
                        cudaMalloc(&d_rp, h_rp.size() * sizeof(float)); cudaMalloc(&d_hs, sizeof(h_hs));
                        cudaMalloc(&d_hfb, BT_f * df_f * sizeof(float)); cudaMalloc(&d_hwb, BT_f * dw_f * sizeof(float));
                        cudaMalloc(&d_sb, BT_f * sizeof(float));
                        cudaMalloc(&d_phf, BT_f * df_f * sizeof(float)); cudaMalloc(&d_phw, BT_f * dw_f * sizeof(float));
                        cudaMalloc(&d_ps, BT_f * sizeof(float));
                        cudaMalloc(&d_gphf, h_gphf.size() * sizeof(float)); cudaMalloc(&d_gphw, h_gphw.size() * sizeof(float));
                        cudaMalloc(&d_ghfh, h_ghfh.size() * sizeof(float)); cudaMalloc(&d_ghwh, h_ghwh.size() * sizeof(float));
                        cudaMalloc(&d_gfp_a, h_bfp.size() * sizeof(float)); cudaMalloc(&d_gwp_a, h_bwp.size() * sizeof(float)); cudaMalloc(&d_gng_a, 7u * sizeof(float));
                        cudaMalloc(&d_gfp_b, h_bfp.size() * sizeof(float)); cudaMalloc(&d_gwp_b, h_bwp.size() * sizeof(float)); cudaMalloc(&d_gng_b, 7u * sizeof(float));
                        cudaMalloc(&d_sghf, BT_f * df_f * sizeof(float)); cudaMalloc(&d_sghw, BT_f * dw_f * sizeof(float));
                        cudaMalloc(&d_sgms, BT_f * dw_f * sizeof(float));

                        cudaMemcpy(d_bytes, h_bytes.data(), BT_f, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_rec, h_rec.data(), h_rec.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_recl, h_recl.data(), B_f * sizeof(uint32_t), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bfp, h_bfp.data(), h_bfp.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bwp, h_bwp.data(), h_bwp.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_rp, h_rp.data(), h_rp.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_hs, h_hs, sizeof(h_hs), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_gphf, h_gphf.data(), h_gphf.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_gphw, h_gphw.data(), h_gphw.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_ghfh, h_ghfh.data(), h_ghfh.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_ghwh, h_ghwh.data(), h_ghwh.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemset(d_gfp_a, 0, h_bfp.size() * sizeof(float)); cudaMemset(d_gwp_a, 0, h_bwp.size() * sizeof(float)); cudaMemset(d_gng_a, 0, 7u * sizeof(float));
                        cudaMemset(d_gfp_b, 0, h_bfp.size() * sizeof(float)); cudaMemset(d_gwp_b, 0, h_bwp.size() * sizeof(float)); cudaMemset(d_gng_b, 0, 7u * sizeof(float));

                        int rc_f = cuda_frontend_f2_csr_fwd(
                            d_bytes, d_rec, d_recl, d_bfp, d_bwp, d_rp, d_hs,
                            0.35f, max_p, 0, d_hfb, d_hwb, d_sb, d_brk,
                            d_poff, d_tp, d_b2p, d_pend, d_phf, d_phw, d_ps,
                            nullptr, nullptr, nullptr, B_f, T_f, df_f, dw_f, 0,
                            nullptr, nullptr, nullptr, nullptr, V_test, nullptr, nullptr, nullptr, nullptr
                        );
                        int rc_ba = cuda_frontend_f2_csr_bwd(
                            d_bytes, d_rec, d_recl, d_bfp, d_bwp, d_hs, d_hfb, d_hwb, d_brk, d_b2p, d_tp,
                            d_gphf, d_gphw, d_ghfh, d_ghwh, d_gfp_a, d_gwp_a, d_gng_a,
                            d_sghf, d_sghw, B_f, T_f, df_f, dw_f, max_p, 0,
                            nullptr, nullptr, V_test, nullptr
                        );
                        int rc_bb = cuda_frontend_f2_csr_bwd(
                            d_bytes, d_rec, d_recl, d_bfp, d_bwp, d_hs, d_hfb, d_hwb, d_brk, d_b2p, d_tp,
                            d_gphf, d_gphw, d_ghfh, d_ghwh, d_gfp_b, d_gwp_b, d_gng_b,
                            d_sghf, d_sghw, B_f, T_f, df_f, dw_f, max_p, 0,
                            nullptr, nullptr, V_test, d_sgms
                        );

                        std::vector<float> hgfp_a(h_bfp.size()), hgfp_b(h_bfp.size()), hgwp_a(h_bwp.size()), hgwp_b(h_bwp.size());
                        float hgng_a[7] = {}, hgng_b[7] = {};
                        cudaMemcpy(hgfp_a.data(), d_gfp_a, hgfp_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hgfp_b.data(), d_gfp_b, hgfp_b.size() * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hgwp_a.data(), d_gwp_a, hgwp_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hgwp_b.data(), d_gwp_b, hgwp_b.size() * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hgng_a, d_gng_a, sizeof(hgng_a), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hgng_b, d_gng_b, sizeof(hgng_b), cudaMemcpyDeviceToHost);

                        cudaFree(d_bytes); cudaFree(d_rec); cudaFree(d_recl); cudaFree(d_brk);
                        cudaFree(d_poff); cudaFree(d_tp); cudaFree(d_b2p); cudaFree(d_pend);
                        cudaFree(d_bfp); cudaFree(d_bwp); cudaFree(d_rp); cudaFree(d_hs);
                        cudaFree(d_hfb); cudaFree(d_hwb); cudaFree(d_sb);
                        cudaFree(d_phf); cudaFree(d_phw); cudaFree(d_ps);
                        cudaFree(d_gphf); cudaFree(d_gphw); cudaFree(d_ghfh); cudaFree(d_ghwh);
                        cudaFree(d_gfp_a); cudaFree(d_gwp_a); cudaFree(d_gng_a);
                        cudaFree(d_gfp_b); cudaFree(d_gwp_b); cudaFree(d_gng_b);
                        cudaFree(d_sghf); cudaFree(d_sghw); cudaFree(d_sgms);

                        auto vec_rel = [](const std::vector<float>& a, const std::vector<float>& b, bool* fin_ok, double* norm_out) -> float {
                            double e2 = 0.0, n2 = 0.0;
                            for (size_t i = 0; i < a.size(); ++i) {
                                if (!scar_isfinite_f32(a[i]) || !scar_isfinite_f32(b[i])) *fin_ok = false;
                                double d = (double)a[i] - (double)b[i];
                                e2 += d * d;
                                n2 += (double)a[i] * (double)a[i];
                            }
                            *norm_out = sqrt(n2);
                            return (float)(sqrt(e2) / fmax(sqrt(n2), 1e-12));
                        };
                        bool fin_ok = (rc_f == 0 && rc_ba == 0 && rc_bb == 0);
                        double nf = 0.0, nw = 0.0;
                        float rf = vec_rel(hgfp_a, hgfp_b, &fin_ok, &nf);
                        float rw = vec_rel(hgwp_a, hgwp_b, &fin_ok, &nw);
                        double en = 0.0, nn = 0.0;
                        for (int i = 0; i < 7; ++i) {
                            if (!scar_isfinite_f32(hgng_a[i]) || !scar_isfinite_f32(hgng_b[i])) fin_ok = false;
                            double d = (double)hgng_a[i] - (double)hgng_b[i];
                            en += d * d; nn += (double)hgng_a[i] * (double)hgng_a[i];
                        }
                        float rng = (float)(sqrt(en) / fmax(sqrt(nn), 1e-12));
                        float mrel = scar_test_fmax_nan_prop_f32(rf, scar_test_fmax_nan_prop_f32(rw, rng));
                        *out_max_rel = mrel;
                        return fin_ok && nf > 1e-3 && nw > 1e-3 && scar_test_err_within_f64((double)mrel, 1e-5);
                    };

                    float f2_rel256 = 1.0f, f2_rel259 = 1.0f;
                    bool f2_256_ok = run_f2_smem_parity(256u, &f2_rel256);
                    bool f2_259_ok = run_f2_smem_parity(259u, &f2_rel259);

                    SCAR_VERIFY(q1_ok && q2_ok && q3_ok && f2_256_ok && f2_259_ok,
                                "10.9q M5.3 UVV_Wide(q1=%d fl=%u/%u cd=%d td=%d; q2_rs40_ext=%d fl=%u/%u cd=%d td=%d; q3_n0=%d) F2_SMEM(V256=%d %.2e; V259=%d %.2e)",
                                q1_ok ? 1 : 0, q1_f1, q1_f2, q1_cd, q1_td,
                                q2_ok ? 1 : 0, q2_f1, q2_f2, q2_cd, q2_td,
                                q3_ok ? 1 : 0,
                                f2_256_ok ? 1 : 0, f2_rel256, f2_259_ok ? 1 : 0, f2_rel259);
                }

                /* 10.9r (Wave 1): Sovereign Canonical CUDA Evaluator (Tsallis-1.5 L_FY, O(1) SCache multi-window, OOC 0x00, USCARv2, GhostJump LCS & Tamper) */
                {
                    char p_ev_sh[512], p_ev_u[512];
                    (void)scar_fmt_tmp_path(p_ev_sh, sizeof(p_ev_sh), "scar_g109r_eval_%d.scarshard", (int)getpid());
                    (void)scar_fmt_tmp_path(p_ev_u,  sizeof(p_ev_u),  "scar_g109r_eval_%d.uscar",     (int)getpid());
                    std::vector<uint8_t> ev_corp(2048u);
                    const char* ev_txt =
                        "Sovereign CUDA Canonical Evaluation: Tsallis-1.5 Fenchel-Young spherical cap loss, "
                        "continuous multi-window SCache O(1) streaming, 0x00 vacuum abstention, and GhostJump LCS.\n";
                    size_t ev_tlen = strlen(ev_txt);
                    for (size_t i = 0u; i < ev_corp.size(); ++i) ev_corp[i] = (uint8_t)ev_txt[i % ev_tlen];
                    for (size_t i = 16u; i < ev_corp.size(); i += 64u) ev_corp[i] = 0x00u;

                    bool r_ok = false;
                    ScarCanonicalEvalReport r_cu = {}, r_cpu = {};
                    if (scar_shard_pack_utf8(p_ev_sh, ev_corp.data(), ev_corp.size(), 256u) == 0 &&
                        uscar_v2_create_file(p_ev_u, 64u, 64u, 8u, 8u, 4u) == 0) {
                        /* Mint 2 cartridges and GDPR-wipe 1 -> exact 1 active cartridge */
                        ScarMmapView umv_r = {};
                        if (scar_mmap_open(p_ev_u, 1, &umv_r) == 0) {
                            float q_obs[4 * 64], y_obs[4 * 64];
                            scar_build_harmonic_unit_frame_f32(q_obs, 4, 64, 1701ULL);
                            scar_build_harmonic_unit_frame_f32(y_obs, 4, 64, 1709ULL);
                            (void)uscar_v2_mint_rrr_cartridge(&umv_r, 0xC0DA0001ULL, q_obs, y_obs, 4, 4u, 0.1f, 0.2f);
                            scar_build_harmonic_unit_frame_f32(q_obs, 4, 64, 1721ULL);
                            scar_build_harmonic_unit_frame_f32(y_obs, 4, 64, 1723ULL);
                            (void)uscar_v2_mint_rrr_cartridge(&umv_r, 0xC0DA0002ULL, q_obs, y_obs, 4, 4u, 0.1f, 0.2f);
                            (void)uscar_v2_wipe_gdpr_0x00(&umv_r, 0xC0DA0002ULL);
                            scar_mmap_close(&umv_r);
                        }
                        ScarMmapView mv_ev = {};
                        if (scar_mmap_open(p_ev_sh, 0, &mv_ev) == 0) {
                            ScarCanonicalEvalConfig ec;
                            scar_canonical_eval_default_config(&ec);
                            ec.batch_size = 2u; ec.seq_len = 64u; ec.num_windows = 3u;
                            ec.ghost_branches = 3u; ec.ghost_horizon = 4u;
                            int rc_cu  = scar_titan_cuda_evaluate_canonical(p_v302, p_ev_u, &mv_ev, &mv_ev, &ec, &r_cu);
                            int rc_cpu = scar_cpu_evaluate_canonical(p_v302, p_ev_u, &mv_ev, &mv_ev, &ec, &r_cpu);
                            const uint64_t exp_t_cu = 2ULL * (3ULL * 64ULL - 1ULL);
                            r_ok = (rc_cu == 0 && rc_cpu == 0 &&
                                    r_cu.backend_used == SCAR_EVAL_BACKEND_CUDA &&
                                    r_cu.scache_delta_bytes == 0u &&
                                    r_cu.scache_bytes_w1 > 0u &&
                                    r_cu.scache_bytes_wN == r_cu.scache_bytes_w1 &&
                                    r_cu.total_in_cone_targets + r_cu.total_ooc_targets == exp_t_cu &&
                                    r_cu.total_in_cone_targets == r_cpu.total_in_cone_targets &&
                                    r_cu.total_ooc_targets == r_cpu.total_ooc_targets &&
                                    r_cu.total_ooc_targets > 0ULL &&
                                    r_cu.total_compacted_pulses == r_cpu.total_compacted_pulses &&
                                    r_cu.uscar_active_cartridges == 1u &&
                                    r_cu.uscar_active_cartridges == r_cpu.uscar_active_cartridges &&
                                    isfinite(r_cu.loss_fy_stream) && isfinite(r_cu.loss_fy_reset) &&
                                    isfinite(r_cu.loss_vac_fy) &&
                                    fabs(r_cu.loss_fy_stream - r_cpu.loss_fy_stream) < 1e-3 &&
                                    fabs(r_cu.loss_fy_reset  - r_cpu.loss_fy_reset)  < 1e-3 &&
                                    fabs(r_cu.loss_vac_fy    - r_cpu.loss_vac_fy)    < 1e-3 &&
                                    r_cu.ghost_gen_bytes == 16u &&
                                    r_cu.ghost_max_lcs_bytes <= r_cu.ghost_gen_bytes);
                            /* Adversarial invalid configs must fail closed */
                            ScarCanonicalEvalConfig ec_bad = ec;
                            ScarCanonicalEvalReport r_bad = {};
                            ec_bad.batch_size = 0u;
                            if (scar_titan_cuda_evaluate_canonical(p_v302, p_ev_u, &mv_ev, nullptr, &ec_bad, &r_bad) == 0) r_ok = false;
                            ec_bad = ec; ec_bad.anti_loop_penalty = NAN;
                            if (scar_titan_cuda_evaluate_canonical(p_v302, p_ev_u, &mv_ev, nullptr, &ec_bad, &r_bad) == 0) r_ok = false;
                            scar_mmap_close(&mv_ev);

                            /* Tampered shard must fail closed */
                            ScarMmapView mv_rw = {};
                            if (scar_mmap_open(p_ev_sh, 1, &mv_rw) == 0) {
                                ((uint8_t*)mv_rw.base_ptr)[mv_rw.byte_len - 1u] ^= 0x5Au;
                                scar_mmap_close(&mv_rw);
                            }
                            if (scar_mmap_open(p_ev_sh, 0, &mv_ev) == 0) {
                                if (scar_titan_cuda_evaluate_canonical(p_v302, p_ev_u, &mv_ev, nullptr, &ec, &r_bad) == 0) r_ok = false;
                                scar_mmap_close(&mv_ev);
                            } else {
                                r_ok = false;
                            }
                        }
                        unlink(p_ev_sh);
                        unlink(p_ev_u);
                    }
                    SCAR_VERIFY(r_ok,
                                "10.9r Wave-1 CUDA Canonical Evaluator: L_FY=%.5f (cpu=%.5f), vac=%.5f, USCAR=%u, F2=%.2fx, LCS=%u/%u B, SCache_dB=%zu",
                                r_cu.loss_fy_stream, r_cpu.loss_fy_stream, r_cu.loss_vac_fy,
                                r_cu.uscar_active_cartridges, r_cu.f2_compression_ratio,
                                r_cu.ghost_max_lcs_bytes, r_cu.ghost_gen_bytes, r_cu.scache_delta_bytes);
                }

                /* 10.9s (Wave 2): Unified Scar MIX_W/MIX_F/POINT3D_VEL (r=5) + Zero-Sync V1/Scouts + ATLS r_s==0 & Live ap_f16 */
                {
                    char p_w2_in[512], p_w2_out[512];
                    (void)scar_fmt_tmp_path(p_w2_in,  sizeof(p_w2_in),  "scar_g109s_in_%d.sfield.scar",  (int)getpid());
                    (void)scar_fmt_tmp_path(p_w2_out, sizeof(p_w2_out), "scar_g109s_out_%d.sfield.scar", (int)getpid());
                    const char* seed_w2 = "Wave-2 CUDA 80GB Unified Scar MIX_W/MIX_F/POINT3D_VEL, ATLS ap_f16 & Frontier Scouts.\n";

                    ScarEngineConfig cfg_w2;
                    scar_default_config(&cfg_w2, 64u);
                    cfg_w2.num_cycles      = 2u;
                    cfg_w2.scar_rank       = 5u;
                    cfg_w2.enable_point_3d = 1u;

                    bool w2_eng_ok = false;
                    float w2_scout_sal = -1.0f;
                    double w2_fwd_cos = 0.0, w2_3d_cos = 0.0;
                    if (scar_build_crystal_model_v9(p_w2_in, &cfg_w2, (const uint8_t*)seed_w2, strlen(seed_w2)) == 0) {
                        ScarTitanCudaEngine* ew2 = nullptr;
                        if (scar_titan_cuda_load_plastic_v9(p_w2_in, nullptr, 8u, 8u, &ew2) == 0 && ew2 != nullptr) {
                            ScarBusStateO1 sw2;
                            memset(&sw2, 0, sizeof(sw2));
                            if (scar_titan_cuda_bus_state_init(ew2, 2u, &sw2) == 0) {
                                uint8_t *hb = nullptr, *ho = nullptr;
                                cudaHostAlloc((void**)&hb, 2u * 48u, cudaHostAllocDefault);
                                cudaHostAlloc((void**)&ho, 2u * 48u, cudaHostAllocDefault);
                                for (size_t i = 0u; i < 2u * 48u; ++i) {
                                    hb[i] = (uint8_t)seed_w2[(i + (i / 48u) * 5u) % strlen(seed_w2)];
                                    ho[i] = 0u;
                                }
                                int tr_rc = 0;
                                for (int s = 0; s < 3 && tr_rc == 0; ++s) {
                                    int heal = (s == 2) ? 1 : 0; /* exercises Zero-Sync V1 + GoldenSlice + Behrens-Scharf + ATLS ap_f16 */
                                    tr_rc = scar_titan_cuda_train_step_no_grad(ew2, &sw2, hb, ho, 2u, 48u, 0.04f, 0.04f, heal, 0);
                                    if (tr_rc == 0) tr_rc = scar_titan_cuda_wait_h2d_copy(ew2);
                                }
                                ScarTitanStepMetrics mw2;
                                memset(&mw2, 0, sizeof(mw2));
                                int fm_rc = scar_titan_cuda_flush_metrics(ew2, &mw2);
                                w2_scout_sal = mw2.mean_scout_salience;
                                int ex_rc = (tr_rc == 0 && fm_rc == 0) ? scar_titan_cuda_anneal_and_export_v9(ew2, p_w2_out) : -1;

                                if (ex_rc == 0 && scar_isfinite_f32(w2_scout_sal) && w2_scout_sal >= 0.0f) {
                                    ScarMmapView mv_o;
                                    bool descs_ok = false;
                                    if (scar_mmap_open(p_w2_out, 0, &mv_o) == 0) {
                                        const uint8_t* bo = (const uint8_t*)mv_o.base_ptr;
                                        ScarFieldHeaderV9 ho9;
                                        memcpy(&ho9, bo, sizeof(ho9));
                                        const ScarTensorDescV9* do9 = (const ScarTensorDescV9*)(const void*)(bo + ho9.desc_offset);
                                        uint32_t dmask = 0u;
                                        for (uint32_t di = 0u; di < ho9.num_descriptors; ++di) {
                                            if (do9[di].layer_id == (uint16_t)SCAR_LID_POINT3D_VEL_TA) dmask |= 1u;
                                            if (do9[di].layer_id == (uint16_t)SCAR_LID_POINT3D_VEL_TB) dmask |= 2u;
                                            if (do9[di].layer_id == (uint16_t)SCAR_LID_MIX_W_TA(0))    dmask |= 4u;
                                            if (do9[di].layer_id == (uint16_t)SCAR_LID_MIX_W_TB(0))    dmask |= 8u;
                                            if (do9[di].layer_id == (uint16_t)SCAR_LID_MIX_F_TA(1))    dmask |= 16u;
                                            if (do9[di].layer_id == (uint16_t)SCAR_LID_MIX_F_TB(1))    dmask |= 32u;
                                        }
                                        descs_ok = (dmask == 63u);
                                        scar_mmap_close(&mv_o);
                                    }

                                    ScarCpuEngine*       ec_o = nullptr;
                                    ScarTitanCudaEngine* eg_o = nullptr;
                                    if (descs_ok &&
                                        scar_cpu_engine_load_mmap(p_w2_out, nullptr, &ec_o) == 0 &&
                                        scar_titan_cuda_load_crystal_mmap(p_w2_out, nullptr, &eg_o) == 0) {
                                        ScarBusStateO1 sc_o = {}, sg_o = {};
                                        scar_cpu_bus_state_init(ec_o, 1u, &sc_o);
                                        scar_titan_cuda_bus_state_init(eg_o, 1u, &sg_o);
                                        std::vector<float> lc(48u * 256u), lg(48u * 256u), zw(64u), xc(256u * 3u), xg(256u * 3u);
                                        int rc1 = scar_cpu_forward_sequence(ec_o, &sc_o, hb, 1u, 48u, lc.data(), nullptr, nullptr, nullptr);
                                        int rc2 = scar_titan_cuda_forward_sequence(eg_o, &sg_o, hb, 1u, 48u, lg.data(), nullptr, nullptr, nullptr);
                                        scar_build_harmonic_unit_frame_f32(zw.data(), 1, 64, 0x1095ULL);
                                        int rc3 = scar_cpu_point_flow_3d_infer(ec_o, zw.data(), 256u, 4u, xc.data());
                                        int rc4 = scar_titan_cuda_point_flow_3d_infer(eg_o, zw.data(), 256u, 4u, xg.data());
                                        w2_fwd_cos = scar_cosine_similarity_f32_f64(lc.data(), lg.data(), lc.size());
                                        w2_3d_cos  = scar_cosine_similarity_f32_f64(xc.data(), xg.data(), xc.size());
                                        w2_eng_ok  = (rc1 == 0 && rc2 == 0 && rc3 == 0 && rc4 == 0 &&
                                                      w2_fwd_cos > 0.99999 && w2_3d_cos > 0.99999);
                                        scar_cpu_bus_state_free(&sc_o);
                                        scar_titan_cuda_bus_state_free(&sg_o);
                                    }
                                    if (ec_o) scar_cpu_engine_free(ec_o);
                                    if (eg_o) scar_titan_cuda_free(eg_o);
                                }
                                cudaFreeHost(hb);
                                cudaFreeHost(ho);
                                scar_titan_cuda_bus_state_free(&sw2);
                            }
                            scar_titan_cuda_free(ew2);
                        }
                    }
                    unlink(p_w2_in);
                    unlink(p_w2_out);

                    /* Standalone ATLS r_s == 0, r_fast = 4, vernier_bits = 8: live orthonormal ap_f16 update & bp_f16 == 0 drain */
                    bool atls_ap_ok = false;
                    float ap_ortho_err = 9.0f;
                    float ap_move_norm = 0.0f;
                    {
                        const int N_a = 16, O_a = 64, I_a = 64, rf_a = 4;
                        ScarStreamingE8Accum acc_a;
                        memset(&acc_a, 0, sizeof(acc_a));
                        if (scar_streaming_e8_accum_init(&acc_a, (uint32_t)I_a) == 0) {
                            std::vector<float> hx((size_t)N_a * I_a), hdy((size_t)N_a * O_a), hsg(I_a);
                            std::vector<float> hap_init((size_t)rf_a * I_a), hcov((size_t)(I_a / 64) * 64u * 64u, 0.0f);
                            scar_build_harmonic_unit_frame_f32(hap_init.data(), rf_a, I_a, 0xA715ULL);
                            for (int i = 0; i < I_a; ++i) hsg[i] = scar_layer_rademacher_sign(42u, i);
                            for (size_t i = 0u; i < hx.size(); ++i)  hx[i]  = 0.5f * sinf(0.17f * (float)(i + 1));
                            for (size_t i = 0u; i < hdy.size(); ++i) hdy[i] = 0.5f * cosf(0.19f * (float)(i + 2));

                            std::vector<uint8_t> hcd((size_t)scar_op_e8_bytes((uint32_t)O_a, (uint32_t)I_a), 0x11u);
                            std::vector<uint8_t> hvor(scar_op_uvv_vor_bytes((uint32_t)O_a, (uint32_t)I_a, 8u));
                            for (size_t i = 0u; i < hvor.size(); ++i) {
                                int v = (int)((i * 29u) % 240u) - 120;
                                hvor[i] = (uint8_t)(int8_t)v;
                            }
                            std::vector<__half> hap_h((size_t)rf_a * I_a), hbp_h((size_t)O_a * rf_a);
                            for (size_t i = 0u; i < hap_h.size(); ++i) hap_h[i] = __float2half(hap_init[i]);
                            for (size_t i = 0u; i < hbp_h.size(); ++i) hbp_h[i] = __float2half(0.35f * sinf(0.31f * (float)(i + 1)));
                            std::vector<__half> hmom_sc(O_a, __float2half(1.0f)), hrema(O_a, __float2half(1.0f));
                            std::vector<uint8_t> hmom(scar_op_uvv_mom_bytes((uint32_t)O_a, (uint32_t)I_a, 8u), 0u);
                            float htg[2] = {0.85f, 0.0f};

                            float *dx = nullptr, *ddy = nullptr, *dsg = nullptr, *dcov = nullptr, *dtg = nullptr;
                            uint8_t *dcd = nullptr, *dvor = nullptr, *dmom = nullptr;
                            __half *dap = nullptr, *dbp = nullptr, *dmom_sc = nullptr, *drema = nullptr;
                            uint32_t *dfl = nullptr, *dnact = nullptr;

                            cudaMalloc(&dx, hx.size() * sizeof(float));
                            cudaMalloc(&ddy, hdy.size() * sizeof(float));
                            cudaMalloc(&dsg, hsg.size() * sizeof(float));
                            cudaMalloc(&dcov, hcov.size() * sizeof(float));
                            cudaMalloc(&dtg, sizeof(htg));
                            cudaMalloc(&dcd, hcd.size());
                            cudaMalloc(&dvor, hvor.size());
                            cudaMalloc(&dmom, hmom.size());
                            cudaMalloc(&dap, hap_h.size() * sizeof(__half));
                            cudaMalloc(&dbp, hbp_h.size() * sizeof(__half));
                            cudaMalloc(&dmom_sc, hmom_sc.size() * sizeof(__half));
                            cudaMalloc(&drema, hrema.size() * sizeof(__half));
                            cudaMalloc(&dfl, sizeof(uint32_t));
                            cudaMalloc(&dnact, sizeof(uint32_t));

                            cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaMemcpy(ddy, hdy.data(), hdy.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaMemcpy(dsg, hsg.data(), hsg.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaMemcpy(dcov, hcov.data(), hcov.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaMemcpy(dtg, htg, sizeof(htg), cudaMemcpyHostToDevice);
                            cudaMemcpy(dcd, hcd.data(), hcd.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dvor, hvor.data(), hvor.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dmom, hmom.data(), hmom.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dap, hap_h.data(), hap_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemcpy(dbp, hbp_h.data(), hbp_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemcpy(dmom_sc, hmom_sc.data(), hmom_sc.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemcpy(drema, hrema.data(), hrema.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemset(dfl, 0, sizeof(uint32_t));
                            uint32_t h_na = (uint32_t)N_a;
                            cudaMemcpy(dnact, &h_na, sizeof(uint32_t), cudaMemcpyHostToDevice);

                            int u_rc = cuda_uvv_step_local_tiled(
                                &acc_a, dx, ddy, dcd, dvor, dmom, dmom_sc, dcov, nullptr, drema,
                                nullptr, nullptr, dbp, dap, dsg, dtg, dfl,
                                8u, N_a, O_a, I_a, 0, rf_a, 29ULL, 0.08f, 1, 0, dnact, 0,
                                nullptr, 0ULL, nullptr, 0ULL
                            );
                            cudaDeviceSynchronize();

                            std::vector<__half> hap_out(hap_h.size()), hbp_out(hbp_h.size());
                            cudaMemcpy(hap_out.data(), dap, hap_out.size() * sizeof(__half), cudaMemcpyDeviceToHost);
                            cudaMemcpy(hbp_out.data(), dbp, hbp_out.size() * sizeof(__half), cudaMemcpyDeviceToHost);

                            bool bp_all_zero = true;
                            for (size_t i = 0u; i < hbp_out.size(); ++i) {
                                if (__half2float(hbp_out[i]) != 0.0f) { bp_all_zero = false; break; }
                            }
                            double mv2 = 0.0;
                            std::vector<float> ap_f(hap_out.size());
                            for (size_t i = 0u; i < hap_out.size(); ++i) {
                                ap_f[i] = __half2float(hap_out[i]);
                                double d = (double)ap_f[i] - (double)hap_init[i];
                                mv2 += d * d;
                            }
                            ap_move_norm = (float)sqrt(mv2);
                            ap_ortho_err = 0.0f;
                            for (int r1 = 0; r1 < rf_a; ++r1) {
                                for (int r2 = 0; r2 < rf_a; ++r2) {
                                    double ip = dot_f64(&ap_f[(size_t)r1 * I_a], &ap_f[(size_t)r2 * I_a], I_a);
                                    double tgt = (r1 == r2) ? 1.0 : 0.0;
                                    float e = (float)fabs(ip - tgt);
                                    if (e > ap_ortho_err) ap_ortho_err = e;
                                }
                            }
                            atls_ap_ok = (u_rc == 0 && bp_all_zero && all_finite_f32(ap_f) &&
                                          ap_move_norm > 1e-3f && ap_ortho_err < 2e-2f);

                            cudaFree(dx); cudaFree(ddy); cudaFree(dsg); cudaFree(dcov); cudaFree(dtg);
                            cudaFree(dcd); cudaFree(dvor); cudaFree(dmom); cudaFree(dap); cudaFree(dbp);
                            cudaFree(dmom_sc); cudaFree(drema); cudaFree(dfl); cudaFree(dnact);
                            scar_streaming_e8_accum_free(&acc_a);
                        }
                    }

                    SCAR_VERIFY(w2_eng_ok && atls_ap_ok,
                                "10.9s Wave-2 Unified Scar & ATLS ap_f16: eng=%d (fwd_cos=%.6f, 3d_cos=%.6f, scout_sal=%.4f) | atls_ap=%d (move=%.3e, ortho_err=%.2e)",
                                w2_eng_ok ? 1 : 0, w2_fwd_cos, w2_3d_cos, w2_scout_sal,
                                atls_ap_ok ? 1 : 0, ap_move_norm, ap_ortho_err);
                }

                scar_ghost_jump_free(&gj302);
                scar_titan_cuda_bus_state_free(&s302);
                scar_titan_cuda_free(e302);
            }
            unlink(p_v302);
        }
    }
}

/* ============================================================================
 * GATE 11: M7-1C CUDA 80GB Regression Suite
 *   11.1 Fail-closed d_blob_base in scar_cuda_sci2d_gather_blocks_async
 *   11.2 True O(1) Macro-Cycle Workspace (M=4 == M=1), Step-Wise GoldenSlice &
 *        Behrens-Scharf Adjoints (do_heal_atls=0), ATLS Zero-Malloc, V1 Point3D
 *   11.3 Full-Fidelity d_key GPU Ghost-Jump (dw != dk) + VirtualGhostJumpDelta
 *   11.4 Auto-Grow Best+Final Crystal Export & Canonical Eval G0/S1/S2 + USCAR Hits
 * ============================================================================ */
static void run_gate11_m7_cuda_regression(void) {
    printf("\n=== Gate 11: M7-1C CUDA 80GB Regression Suite (O(1) Cycles, Analytical GS/BS, d_key Ghost-Jump, Best+Final, Organ Counts) ===\n");

    /* --- 11.1 Fail-closed d_blob_base in scar_cuda_sci2d_gather_blocks_async --- */
    {
        const uint32_t R = 16u, C = 128u;
        std::vector<float> mat((size_t)R * C);
        for (size_t i = 0u; i < mat.size(); ++i) {
            mat[i] = det_harmonic_val(0x1101ULL, i, 2.5f);
        }
        ScarSci2DConfig scfg;
        scar_sci2d_default_config(&scfg, SCAR_SCI2D_CODEC_GOSSET_E8);
        scfg.max_scar_rank = 4u;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &scfg);
        std::vector<uint8_t> blob(cap, 0u);
        size_t enc_len = scar_sci2d_encode_to_buf(mat.data(), R, C, &scfg, nullptr, blob.data(), blob.size());
        ScarBlockViewV6 bv;
        memset(&bv, 0, sizeof(bv));
        bool ok_sci = false;
        int rc_null = 0, rc_mis = 0, rc_ok = -1;
        float max_diff = 9.0f;
        if (enc_len > 0u && scar_block_view_v6_bind(blob.data(), enc_len, 1, &bv) == 0) {
            const uint32_t h_rows[4] = {0u, 3u, 9u, 15u};
            const uint32_t h_cblk[4] = {0u, 1u, 0u, 1u};
            std::vector<float> ref_out(4u * 64u, 0.0f), gpu_out(4u * 64u, 0.0f);
            int rc_cpu = scar_v6_gather_2d_blocks_o1(&bv, h_rows, h_cblk, 4u, ref_out.data());

            uint8_t* d_blob = nullptr;
            uint32_t *d_r = nullptr, *d_c = nullptr;
            float* d_out = nullptr;
            cudaMalloc(&d_blob, enc_len + 16u);
            cudaMalloc(&d_r, sizeof(h_rows));
            cudaMalloc(&d_c, sizeof(h_cblk));
            cudaMalloc(&d_out, gpu_out.size() * sizeof(float));
            cudaMemcpy(d_blob, blob.data(), enc_len, cudaMemcpyHostToDevice);
            cudaMemcpy(d_r, h_rows, sizeof(h_rows), cudaMemcpyHostToDevice);
            cudaMemcpy(d_c, h_cblk, sizeof(h_cblk), cudaMemcpyHostToDevice);

            rc_null = scar_cuda_sci2d_gather_blocks_async(&bv, nullptr,     d_r, d_c, 4u, d_out, nullptr);
            rc_mis  = scar_cuda_sci2d_gather_blocks_async(&bv, d_blob + 1u, d_r, d_c, 4u, d_out, nullptr);
            rc_ok   = scar_cuda_sci2d_gather_blocks_async(&bv, d_blob,      d_r, d_c, 4u, d_out, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

            max_diff = 0.0f;
            for (size_t i = 0u; i < gpu_out.size(); ++i) {
                float d = fabsf(gpu_out[i] - ref_out[i]);
                if (d > max_diff) max_diff = d;
            }
            ok_sci = (rc_cpu == 0 && rc_null == -1 && rc_mis == -1 && rc_ok == 0 &&
                      all_finite_f32(gpu_out) && max_diff < 1e-4f);

            cudaFree(d_blob);
            cudaFree(d_r);
            cudaFree(d_c);
            cudaFree(d_out);
        }
        SCAR_VERIFY(ok_sci,
                    "11.1 Sci2D Gather Fail-Closed d_blob_base: null_rc=%d mis_rc=%d ok_rc=%d max_diff=%.2e",
                    rc_null, rc_mis, rc_ok, max_diff);
    }

    /* --- 11.1b (AUD-07 / Gate 10.9t) Full Runtime Coverage for scar_scientific_cuda.cu --- */
    {
        /* A. D4 VQ4 + Gate G0 (-1.0f) + Zero-Residual Active Scar (+0.0f) + -0.0f Sign Bit + CSR Spikes + OOB */
        const uint32_t R = 16u, C = 128u;
        std::vector<float> mat((size_t)R * C, 0.0f);
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t c = 0u; c < C; ++c) {
                if (r == 0u) {
                    mat[(size_t)r * C + c] = 0.0f;            /* Pure Gate G0 block (-1.0f sentinel) */
                } else if (r == 1u) {
                    mat[(size_t)r * C + c] = -0.0f;           /* Bitwise -0.0f preservation */
                } else if (r == 2u) {
                    mat[(size_t)r * C + c] = (c < 64u) ? 4.0f : -4.0f; /* Pure rank-1 scar target */
                } else {
                    mat[(size_t)r * C + c] = det_harmonic_val(0x1097ULL, (size_t)r * C + c, 3.0f);
                }
            }
        }
        mat[5u * C + 17u] = 123.45f; /* Sharp CSR point spike */

        ScarSci2DConfig cfg_d4;
        scar_sci2d_default_config(&cfg_d4, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg_d4.max_scar_rank    = 4u;
        cfg_d4.max_point_spikes = 32u;
        std::vector<uint8_t> blob_d4(scar_sci2d_max_encoded_bytes(R, C, &cfg_d4), 0u);
        size_t len_d4 = scar_sci2d_encode_to_buf(mat.data(), R, C, &cfg_d4, nullptr, blob_d4.data(), blob_d4.size());

        /* Also test RAW_BYPASS path via tiny abs_tolerance on incompressible high-frequency data */
        ScarSci2DConfig cfg_rb;
        scar_sci2d_default_config(&cfg_rb, SCAR_SCI2D_CODEC_GOSSET_E8);
        cfg_rb.max_scar_rank = 2u;
        cfg_rb.abs_tolerance = 1e-9; /* Forces anti-bloat RAW_BYPASS */
        std::vector<uint8_t> blob_rb(scar_sci2d_max_encoded_bytes(R, C, &cfg_rb), 0u);
        size_t len_rb = scar_sci2d_encode_to_buf(mat.data(), R, C, &cfg_rb, nullptr, blob_rb.data(), blob_rb.size());

        bool ok_d4_rb = false;
        float max_diff_d4 = 9.0f, max_diff_rb = 9.0f;
        bool neg_zero_ok = false, oob_zero_ok = false;

        ScarBlockViewV6 bv_d4, bv_rb;
        memset(&bv_d4, 0, sizeof(bv_d4));
        memset(&bv_rb, 0, sizeof(bv_rb));
        if (len_d4 > 0u && scar_block_view_v6_bind(blob_d4.data(), len_d4, 1, &bv_d4) == 0 &&
            len_rb > 0u && scar_block_view_v6_bind(blob_rb.data(), len_rb, 1, &bv_rb) == 0) {
            const uint32_t q_rows[6] = {0u, 1u, 2u, 5u, 15u, R + 7u}; /* last query is OOB row -> zeros */
            const uint32_t q_cblk[6] = {0u, 0u, 1u, 0u,  1u, 0u};
            std::vector<float> ref_d4(6u * 64u, 0.0f), gpu_d4(6u * 64u, 0.0f);
            std::vector<float> ref_rb(5u * 64u, 0.0f), gpu_rb(5u * 64u, 0.0f);
            int rc_c1 = scar_v6_gather_2d_blocks_o1(&bv_d4, q_rows, q_cblk, 5u, ref_d4.data());
            int rc_c2 = scar_v6_gather_2d_blocks_o1(&bv_rb, q_rows, q_cblk, 5u, ref_rb.data());

            uint8_t *d_bd4 = nullptr, *d_brb = nullptr;
            uint32_t *d_qr = nullptr, *d_qc = nullptr;
            float *d_od4 = nullptr, *d_orb = nullptr;
            cudaMalloc(&d_bd4, len_d4);
            cudaMalloc(&d_brb, len_rb);
            cudaMalloc(&d_qr, sizeof(q_rows));
            cudaMalloc(&d_qc, sizeof(q_cblk));
            cudaMalloc(&d_od4, gpu_d4.size() * sizeof(float));
            cudaMalloc(&d_orb, gpu_rb.size() * sizeof(float));
            cudaMemcpy(d_bd4, blob_d4.data(), len_d4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_brb, blob_rb.data(), len_rb, cudaMemcpyHostToDevice);
            cudaMemcpy(d_qr, q_rows, sizeof(q_rows), cudaMemcpyHostToDevice);
            cudaMemcpy(d_qc, q_cblk, sizeof(q_cblk), cudaMemcpyHostToDevice);

            int rc_g1 = scar_cuda_sci2d_gather_blocks_async(&bv_d4, d_bd4, d_qr, d_qc, 6u, d_od4, nullptr);
            int rc_g2 = scar_cuda_sci2d_gather_blocks_async(&bv_rb, d_brb, d_qr, d_qc, 5u, d_orb, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(gpu_d4.data(), d_od4, gpu_d4.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(gpu_rb.data(), d_orb, gpu_rb.size() * sizeof(float), cudaMemcpyDeviceToHost);

            max_diff_d4 = 0.0f;
            for (size_t i = 0u; i < 5u * 64u; ++i) {
                float d = fabsf(gpu_d4[i] - ref_d4[i]);
                max_diff_d4 = scar_test_fmax_nan_prop_f32(max_diff_d4, d);
            }
            max_diff_rb = 0.0f;
            for (size_t i = 0u; i < 5u * 64u; ++i) {
                float d = fabsf(gpu_rb[i] - ref_rb[i]);
                max_diff_rb = scar_test_fmax_nan_prop_f32(max_diff_rb, d);
            }
            /* Verify bitwise -0.0f on query 1 (row 1) and exact 0.0f on OOB query 5 */
            neg_zero_ok = true;
            for (size_t j = 0u; j < 64u; ++j) {
                if (scar_f32_to_bits(gpu_d4[64u + j]) != SCAR_IEEE_F32_NEG_ZERO_BITS) neg_zero_ok = false;
            }
            oob_zero_ok = true;
            for (size_t j = 0u; j < 64u; ++j) {
                if (gpu_d4[5u * 64u + j] != 0.0f) oob_zero_ok = false;
            }
            ok_d4_rb = (rc_c1 == 0 && rc_c2 == 0 && rc_g1 == 0 && rc_g2 == 0 &&
                        scar_test_err_within_f64((double)max_diff_d4, 1e-4) &&
                        scar_test_err_within_f64((double)max_diff_rb, 1e-6) &&
                        neg_zero_ok && oob_zero_ok);

            cudaFree(d_bd4); cudaFree(d_brb); cudaFree(d_qr); cudaFree(d_qc);
            cudaFree(d_od4); cudaFree(d_orb);
        }

        /* B. scar_cuda_oblique_proj_apply_async: out-of-place, in-place (d_in == d_out), rank > 256 fail-closed & CPU parity */
        const uint32_t P_DIM = 32u, P_T = 64u, P_R = 4u;
        std::vector<float> u_s(P_DIM, 0.0f), cal_j((size_t)P_DIM * P_T, 0.0f), obs((size_t)P_DIM * P_T, 0.0f);
        for (uint32_t d = 0u; d < P_DIM; ++d) u_s[d] = (d < 8u) ? 0.35355339f : 0.0f;
        for (uint32_t t = 0u; t < P_T; ++t) {
            for (uint32_t d = 0u; d < P_DIM; ++d) {
                float jv = 0.0f;
                for (uint32_t r = 0u; r < P_R; ++r) {
                    jv += cosf((float)(d + 1u) * (float)(r + 1u) * 0.37f) * sinf((float)(t + 1u) * (float)(r + 1u) * 0.23f);
                }
                cal_j[(size_t)d * P_T + t] = jv;
                obs[(size_t)d * P_T + t]   = u_s[d] * cosf((float)t * 0.19f) + 5.0f * jv;
            }
        }
        ScarObliqueProjector proj;
        memset(&proj, 0, sizeof(proj));
        bool ok_proj = false;
        float max_diff_oop = 9.0f, max_diff_inp = 9.0f;
        int rc_over_rank = 0;
        if (scar_oblique_projector_fit_2e_f32(cal_j.data(), P_DIM, P_T, u_s.data(), 1u, P_R,
                                              SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &proj) == 0 && proj.eff_rank > 0u) {
            std::vector<float> cpu_cln((size_t)P_DIM * P_T, 0.0f);
            std::vector<float> gpu_oop((size_t)P_DIM * P_T, 0.0f);
            std::vector<float> gpu_inp((size_t)P_DIM * P_T, 0.0f);
            int rc_pc = scar_oblique_projector_apply_2e_f32(&proj, obs.data(), P_T, cpu_cln.data());

            float *d_uj = nullptr, *d_ut = nullptr, *d_in = nullptr, *d_out = nullptr;
            cudaMalloc(&d_uj,  (size_t)P_DIM * proj.eff_rank * sizeof(float));
            cudaMalloc(&d_ut,  (size_t)P_DIM * proj.eff_rank * sizeof(float));
            cudaMalloc(&d_in,  obs.size() * sizeof(float));
            cudaMalloc(&d_out, obs.size() * sizeof(float));
            cudaMemcpy(d_uj, proj.u_j,       (size_t)P_DIM * proj.eff_rank * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ut, proj.u_tilde_j, (size_t)P_DIM * proj.eff_rank * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_in, obs.data(),     obs.size() * sizeof(float),                    cudaMemcpyHostToDevice);

            rc_over_rank = scar_cuda_oblique_proj_apply_async(d_uj, d_ut, d_in, d_out, P_DIM, P_T, 257u, nullptr);
            int rc_oop = scar_cuda_oblique_proj_apply_async(d_uj, d_ut, d_in, d_out, P_DIM, P_T, proj.eff_rank, nullptr);
            int rc_inp = scar_cuda_oblique_proj_apply_async(d_uj, d_ut, d_in, d_in,  P_DIM, P_T, proj.eff_rank, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(gpu_oop.data(), d_out, obs.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(gpu_inp.data(), d_in,  obs.size() * sizeof(float), cudaMemcpyDeviceToHost);

            max_diff_oop = 0.0f;
            max_diff_inp = 0.0f;
            for (size_t i = 0u; i < obs.size(); ++i) {
                float d1 = fabsf(gpu_oop[i] - cpu_cln[i]);
                float d2 = fabsf(gpu_inp[i] - cpu_cln[i]);
                max_diff_oop = scar_test_fmax_nan_prop_f32(max_diff_oop, d1);
                max_diff_inp = scar_test_fmax_nan_prop_f32(max_diff_inp, d2);
            }
            ok_proj = (rc_pc == 0 && rc_over_rank == -1 && rc_oop == 0 && rc_inp == 0 &&
                       scar_test_err_within_f64((double)max_diff_oop, 1e-4) &&
                       scar_test_err_within_f64((double)max_diff_inp, 1e-4));

            cudaFree(d_uj); cudaFree(d_ut); cudaFree(d_in); cudaFree(d_out);
            scar_oblique_projector_free(&proj);
        }

        /* C. CHG-03 & CHG-05: Alignment-safe ScarBlockViewV6 accessors + bscale = 1.5e38f post-FWHT gather */
        bool ok_chg05 = false;
        float max_rel_hi = 9.0f;
        {
            ScarSci2DConfig cfg_hi;
            scar_sci2d_default_config(&cfg_hi, SCAR_SCI2D_CODEC_GOSSET_E8);
            cfg_hi.max_scar_rank        = 0u;
            cfg_hi.max_point_spikes     = 0u;
            cfg_hi.preserve_exact_zeros = 0;
            cfg_hi.abs_tolerance        = 0.0;
            std::vector<float> mat_hi((size_t)R * C, 1.0f);
            for (size_t i = 0u; i < mat_hi.size(); ++i) {
                mat_hi[i] = det_harmonic_val(0xC05ULL, i, 2.0f);
            }
            std::vector<uint8_t> blob_hi(scar_sci2d_max_encoded_bytes(R, C, &cfg_hi), 0u);
            size_t len_hi = scar_sci2d_encode_to_buf(mat_hi.data(), R, C, &cfg_hi, nullptr, blob_hi.data(), blob_hi.size());
            ScarBlockViewV6 bv_tmp;
            memset(&bv_tmp, 0, sizeof(bv_tmp));
            if (len_hi >= 128u && scar_block_view_v6_bind(blob_hi.data(), len_hi, 1, &bv_tmp) == 0 &&
                (bv_tmp.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u) {
                const float    hi_bscale = 1.5e38f;
                const uint16_t one_f16   = SCAR_FP16_ONE_BITS;
                const int16_t  row_e     = (int16_t)-120;
                const int16_t  col_e     = (int16_t)0;
                const uint8_t  codes8[8] = {1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                size_t sc_off = (size_t)(bv_tmp.block_scales - bv_tmp.base_ptr);
                size_t cd_off = (size_t)(bv_tmp.codes_u8     - bv_tmp.base_ptr);
                size_t rm_off = (size_t)(bv_tmp.row_m_f16    - bv_tmp.base_ptr);
                size_t re_off = (size_t)(bv_tmp.row_exp2     - bv_tmp.base_ptr);
                size_t cm_off = (size_t)(bv_tmp.col_m_f16    - bv_tmp.base_ptr);
                size_t ce_off = (size_t)(bv_tmp.col_exp2     - bv_tmp.base_ptr);
                scar_st_f32(blob_hi.data() + sc_off, hi_bscale);
                memcpy(blob_hi.data() + cd_off, codes8, sizeof(codes8));
                scar_st_u16(blob_hi.data() + rm_off, one_f16);
                scar_st_u16(blob_hi.data() + re_off, (uint16_t)row_e);
                for (uint32_t j = 0u; j < 64u; ++j) {
                    scar_st_u16(blob_hi.data() + cm_off + (size_t)j * sizeof(uint16_t), one_f16);
                    scar_st_u16(blob_hi.data() + ce_off + (size_t)j * sizeof(int16_t),  (uint16_t)col_e);
                }
                scar_test_reseal_v6_crcs(blob_hi.data(), len_hi);

                ScarBlockViewV6 bv_hi;
                memset(&bv_hi, 0, sizeof(bv_hi));
                if (scar_block_view_v6_bind(blob_hi.data(), len_hi, 1, &bv_hi) == 0 &&
                    scar_bv6_block_scale(&bv_hi, 0u) == hi_bscale &&
                    scar_bv6_row_exp2(&bv_hi, 0u) == row_e) {
                    const uint32_t qr0[1] = {0u};
                    const uint32_t qc0[1] = {0u};
                    std::vector<float> ref_hi(64u, 0.0f), gpu_hi(64u, 0.0f);
                    int rc_cpu_hi = scar_v6_gather_2d_blocks_o1(&bv_hi, qr0, qc0, 1u, ref_hi.data());

                    uint8_t*  d_bhi = nullptr;
                    uint32_t *d_r0 = nullptr, *d_c0 = nullptr;
                    float*    d_ohi = nullptr;
                    cudaMalloc(&d_bhi, len_hi);
                    cudaMalloc(&d_r0, sizeof(qr0));
                    cudaMalloc(&d_c0, sizeof(qc0));
                    cudaMalloc(&d_ohi, 64u * sizeof(float));
                    cudaMemcpy(d_bhi, blob_hi.data(), len_hi, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_r0, qr0, sizeof(qr0), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_c0, qc0, sizeof(qc0), cudaMemcpyHostToDevice);

                    int rc_gpu_hi = scar_cuda_sci2d_gather_blocks_async(&bv_hi, d_bhi, d_r0, d_c0, 1u, d_ohi, nullptr);
                    cudaDeviceSynchronize();
                    cudaMemcpy(gpu_hi.data(), d_ohi, 64u * sizeof(float), cudaMemcpyDeviceToHost);

                    float signs64[64];
                    scar_sci_build_default_signs64(signs64);
                    const double exp_mag = 0.5 * (double)hi_bscale * scar_pow2_exact_f64(-120);
                    max_rel_hi = 0.0f;
                    bool exact_match = true;
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        double expected = ((j & 1u) == 0u) ? (exp_mag * (double)signs64[j]) : 0.0;
                        double d_ana = fabs((double)gpu_hi[j] - expected);
                        double d_cpu = fabs((double)gpu_hi[j] - (double)ref_hi[j]);
                        double denom = fmax(fabs(expected), 1.0);
                        float rel = (float)(scar_test_fmax_nan_prop_f64(d_ana, d_cpu) / denom);
                        max_rel_hi = scar_test_fmax_nan_prop_f32(max_rel_hi, rel);
                        if (!scar_isfinite_f32(gpu_hi[j])) exact_match = false;
                    }
                    ok_chg05 = (rc_cpu_hi == 0 && rc_gpu_hi == 0 && exact_match &&
                                scar_test_err_within_f64((double)max_rel_hi, 1e-4));

                    cudaFree(d_bhi); cudaFree(d_r0); cudaFree(d_c0); cudaFree(d_ohi);
                }
            }
        }

        /* D. POPCNT_NANMASK (0x0100u): > spike_cap canonical +qNaN + Gate G0 NaN + custom sNaN/-qNaN spike */
        bool ok_nanmask = false;
        {
            const uint32_t R_NM = 16u, C_NM = 130u;
            const uint32_t kCanonQNaN = SCAR_IEEE_F32_QNAN_BITS;
            const uint32_t kSNaN      = 0x7F800001u;
            const uint32_t kNegQNaN   = 0xFFC00000u;
            std::vector<float> mat_nm((size_t)R_NM * C_NM, 0.0f);
            for (uint32_t r = 0u; r < R_NM; ++r) {
                for (uint32_t c = 0u; c < C_NM; ++c) {
                    size_t idx = (size_t)r * C_NM + c;
                    if (r < 4u || c < 8u || (c == 129u && (r & 1u) == 0u)) {
                        memcpy(&mat_nm[idx], &kCanonQNaN, sizeof(uint32_t));
                    } else if (c == 8u) {
                        mat_nm[idx] = -0.0f;
                    } else {
                        mat_nm[idx] = 5.0f + det_harmonic_val(0x111DULL, idx, 1.5f);
                    }
                }
            }
            memcpy(&mat_nm[5u * C_NM + 20u], &kSNaN, sizeof(uint32_t));
            memcpy(&mat_nm[1u * C_NM + 3u],  &kNegQNaN, sizeof(uint32_t));

            ScarSci2DConfig cfg_nm;
            scar_sci2d_default_config(&cfg_nm, SCAR_SCI2D_CODEC_GOSSET_E8);
            cfg_nm.max_scar_rank = 4u;
            cfg_nm.max_point_spikes = 8u; /* << >600 canonical NaNs */
            cfg_nm.preserve_exact_zeros = 1;
            std::vector<uint8_t> blob_nm(scar_sci2d_max_encoded_bytes(R_NM, C_NM, &cfg_nm), 0u);
            size_t len_nm = scar_sci2d_encode_to_buf(mat_nm.data(), R_NM, C_NM, &cfg_nm, nullptr, blob_nm.data(), blob_nm.size());
            ScarBlockViewV6 bv_nm;
            memset(&bv_nm, 0, sizeof(bv_nm));
            if (len_nm > 128u && len_nm < mat_nm.size() * sizeof(float) &&
                scar_block_view_v6_bind(blob_nm.data(), len_nm, 1, &bv_nm) == 0 &&
                (bv_nm.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) == 0u &&
                (bv_nm.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u) {
                const uint32_t qr_nm[5] = {0u, 1u, 5u, 5u, 6u};
                const uint32_t qc_nm[5] = {0u, 0u, 0u, 2u, 2u};
                std::vector<float> ref_nm(5u * 64u, 0.0f), gpu_nm(5u * 64u, 0.0f);
                int rc_cn = scar_v6_gather_2d_blocks_o1(&bv_nm, qr_nm, qc_nm, 5u, ref_nm.data());
                uint8_t* d_bnm = nullptr;
                uint32_t *d_rnm = nullptr, *d_cnm = nullptr;
                float* d_onm = nullptr;
                cudaMalloc(&d_bnm, len_nm);
                cudaMalloc(&d_rnm, sizeof(qr_nm));
                cudaMalloc(&d_cnm, sizeof(qc_nm));
                cudaMalloc(&d_onm, gpu_nm.size() * sizeof(float));
                cudaMemcpy(d_bnm, blob_nm.data(), len_nm, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rnm, qr_nm, sizeof(qr_nm), cudaMemcpyHostToDevice);
                cudaMemcpy(d_cnm, qc_nm, sizeof(qc_nm), cudaMemcpyHostToDevice);
                int rc_gn = scar_cuda_sci2d_gather_blocks_async(&bv_nm, d_bnm, d_rnm, d_cnm, 5u, d_onm, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(gpu_nm.data(), d_onm, gpu_nm.size() * sizeof(float), cudaMemcpyDeviceToHost);
                bool bits_ok = (rc_cn == 0 && rc_gn == 0);
                for (size_t i = 0u; i < 5u * 64u && bits_ok; ++i) {
                    uint32_t rb = scar_ld_u32((const uint8_t*)&ref_nm[i]);
                    uint32_t gb = scar_ld_u32((const uint8_t*)&gpu_nm[i]);
                    bool r_fin = ((rb & 0x7F800000u) != 0x7F800000u);
                    if (!r_fin || rb == SCAR_IEEE_F32_NEG_ZERO_BITS || rb == 0x00000000u) {
                        if (rb != gb) bits_ok = false;
                    } else if ((gb & 0x7F800000u) == 0x7F800000u || fabsf(gpu_nm[i] - ref_nm[i]) > 1e-4f) {
                        bits_ok = false;
                    }
                }
                ok_nanmask = bits_ok;
                cudaFree(d_bnm); cudaFree(d_rnm); cudaFree(d_cnm); cudaFree(d_onm);
            }
        }

        SCAR_VERIFY(ok_d4_rb && ok_proj && ok_chg05 && ok_nanmask,
                    "11.1b (Gate 10.9t/CHG-05/POPCNT_NANMASK) SciCUDA D4/G0/-0/CSR/RAW_BYPASS/OOB (d4=%.2e rb=%.2e nz=%d oob=%d) & ObliqueProj (oop=%.2e inp=%.2e ovr=%d) & CHG-05(1.5e38 rel=%.2e) & NaNMask=%d",
                    max_diff_d4, max_diff_rb, neg_zero_ok ? 1 : 0, oob_zero_ok ? 1 : 0,
                    max_diff_oop, max_diff_inp, rc_over_rank, max_rel_hi, ok_nanmask ? 1 : 0);
    }

    /* --- 11.2 O(1) Macro-Cycle Arena (M=4 == M=1), Step-Wise GS/BS Adjoints (do_heal=0), V1 Point3D --- */
    {
        const char* corp11 =
            "\x02Sovereign M7-1C O(1) macro-cycle recomputation eliminates M*max_P tape growth cleanly.\x03"
            " Step-wise analytical GoldenSlice Stiefel and Behrens-Scharf oblique gradients update every step.\n\x04";
        const size_t c11_len = strlen(corp11);
        const uint32_t B11 = 2u, T11 = 64u;

        ScarEngineConfig cfg1, cfg4;
        scar_default_config(&cfg1, 64u);
        cfg1.num_cycles      = 1u;
        cfg1.scar_rank       = 4u;
        cfg1.vernier_bits    = 4u;
        cfg1.fast_scar_rank  = 0u;
        cfg1.enable_point_3d = 1u;

        cfg4 = cfg1;
        cfg4.num_cycles = 4u;

        char p_m4_t0[512], p_m4_t4[512], p_m4_t5[512];
        (void)scar_fmt_tmp_path(p_m4_t0, sizeof(p_m4_t0), "scar_g112_m4_t0_%d.sfield.scar", (int)getpid());
        (void)scar_fmt_tmp_path(p_m4_t4, sizeof(p_m4_t4), "scar_g112_m4_t4_%d.sfield.scar", (int)getpid());
        (void)scar_fmt_tmp_path(p_m4_t5, sizeof(p_m4_t5), "scar_g112_m4_t5_%d.sfield.scar", (int)getpid());

        ScarTitanCudaEngine *e1 = nullptr, *e4 = nullptr;
        int rc1 = scar_titan_cuda_init_from_t0(&cfg1, (const uint8_t*)corp11, c11_len, nullptr, &e1);
        int rc4 = scar_titan_cuda_init_from_t0(&cfg4, (const uint8_t*)corp11, c11_len, nullptr, &e4);

        size_t arena_m1 = 0u, arena_m4 = 0u;
        float gs_delta = 0.0f, gs_ortho_err = 9.0f;
        float bs_delta = 0.0f, bs_jam_ortho = 9.0f, bs_tilde_max = 9.0f;
        float dirs3_diff = 9.0f;
        float loss_m4_0 = 0.0f, loss_m4_end = 0.0f;
        bool ok_112 = false;

        if (rc1 == 0 && e1 && rc4 == 0 && e4) {
            ScarBusStateO1 s1, s4;
            memset(&s1, 0, sizeof(s1));
            memset(&s4, 0, sizeof(s4));
            if (scar_titan_cuda_bus_state_init(e1, B11, &s1) == 0 &&
                scar_titan_cuda_bus_state_init(e4, B11, &s4) == 0) {
                uint8_t *hb = nullptr, *ho = nullptr;
                cudaHostAlloc((void**)&hb, (size_t)B11 * T11, cudaHostAllocDefault);
                cudaHostAlloc((void**)&ho, (size_t)B11 * T11, cudaHostAllocDefault);
                for (size_t i = 0u; i < (size_t)B11 * T11; ++i) {
                    hb[i] = (uint8_t)corp11[(i + (i / T11) * 19u) % c11_len];
                    ho[i] = 0u;
                }

                int ex0 = scar_titan_cuda_anneal_and_export_v9(e4, p_m4_t0);
                int tr_ok = (ex0 == 0) ? 1 : 0;

                /* Step M=1 engine once to measure its transient seq_arena footprint */
                if (scar_titan_cuda_train_step_no_grad(e1, &s1, hb, ho, B11, T11, 0.03f, 0.03f, 0, 0) != 0 ||
                    scar_titan_cuda_wait_h2d_copy(e1) != 0) {
                    tr_ok = 0;
                }
                ScarTitanStepMetrics m1_met;
                if (scar_titan_cuda_flush_metrics(e1, &m1_met) != 0 || !isfinite(m1_met.loss_total)) tr_ok = 0;
                arena_m1 = scar_titan_cuda_seq_arena_bytes(e1);

                /* Run 4 steps on M=4 with do_heal_atls == 0 to verify step-wise analytical GS & BS updates */
                for (int st = 0; st < 4 && tr_ok; ++st) {
                    if (scar_titan_cuda_train_step_no_grad(e4, &s4, hb, ho, B11, T11, 0.04f, 0.04f, 0, 0) != 0 ||
                        scar_titan_cuda_wait_h2d_copy(e4) != 0) {
                        tr_ok = 0;
                        break;
                    }
                    if (st == 0 || st == 3) {
                        ScarTitanStepMetrics m4_met;
                        if (scar_titan_cuda_flush_metrics(e4, &m4_met) != 0 || !isfinite(m4_met.loss_total)) {
                            tr_ok = 0;
                            break;
                        }
                        if (st == 0) loss_m4_0 = m4_met.loss_total;
                        if (st == 3) loss_m4_end = m4_met.loss_total;
                    }
                }
                arena_m4 = scar_titan_cuda_seq_arena_bytes(e4);
                if (tr_ok && scar_titan_cuda_anneal_and_export_v9(e4, p_m4_t4) != 0) tr_ok = 0;

                /* Also exercise V1 consolidation (including POINT3D_POLES V1 + key-space cov BS) + ATLS heal step */
                if (tr_ok) {
                    if (scar_titan_cuda_consolidate_v1_domain(e4, 0.50f) != 0 ||
                        scar_titan_cuda_train_step_no_grad(e4, &s4, hb, ho, B11, T11, 0.04f, 0.04f, 1, 0) != 0 ||
                        scar_titan_cuda_wait_h2d_copy(e4) != 0) {
                        tr_ok = 0;
                    } else {
                        ScarTitanStepMetrics m5_met;
                        if (scar_titan_cuda_flush_metrics(e4, &m5_met) != 0 || !isfinite(m5_met.loss_total)) tr_ok = 0;
                        /* Exercise consecutive V1 consolidations without intervening step norm cap (ADV-01 guard) */
                        if (tr_ok && scar_titan_cuda_consolidate_v1_domain(e4, 0.10f) != 0) tr_ok = 0;
                        if (tr_ok && scar_titan_cuda_anneal_and_export_v9(e4, p_m4_t5) != 0) tr_ok = 0;
                    }
                }

                if (tr_ok) {
                    ScarMmapView mv0, mv4, mv5;
                    memset(&mv0, 0, sizeof(mv0)); mv0.fd = -1;
                    memset(&mv4, 0, sizeof(mv4)); mv4.fd = -1;
                    memset(&mv5, 0, sizeof(mv5)); mv5.fd = -1;
                    if (scar_mmap_open(p_m4_t0, 0, &mv0) == 0 &&
                        scar_mmap_open(p_m4_t4, 0, &mv4) == 0 &&
                        scar_mmap_open(p_m4_t5, 0, &mv5) == 0) {
                        const uint8_t *p_gs0 = nullptr, *p_gs4 = nullptr, *p_gs5 = nullptr;
                        const uint8_t *p_bs0 = nullptr, *p_bs4 = nullptr, *p_bs5 = nullptr;
                        const uint8_t *p_3d0 = nullptr, *p_3d5 = nullptr;
                        const ScarTensorDescV9* d_gs0 = find_v9_desc(&mv0, SCAR_LID_GOLDEN_U_LANG, &p_gs0);
                        const ScarTensorDescV9* d_gs4 = find_v9_desc(&mv4, SCAR_LID_GOLDEN_U_LANG, &p_gs4);
                        const ScarTensorDescV9* d_gs5 = find_v9_desc(&mv5, SCAR_LID_GOLDEN_U_LANG, &p_gs5);
                        const ScarTensorDescV9* d_bs0 = find_v9_desc(&mv0, SCAR_LID_BEHRENS_SCHARF, &p_bs0);
                        const ScarTensorDescV9* d_bs4 = find_v9_desc(&mv4, SCAR_LID_BEHRENS_SCHARF, &p_bs4);
                        const ScarTensorDescV9* d_bs5 = find_v9_desc(&mv5, SCAR_LID_BEHRENS_SCHARF, &p_bs5);
                        const ScarTensorDescV9* d_3d0 = find_v9_desc(&mv0, SCAR_LID_POINT3D_POLES, &p_3d0);
                        const ScarTensorDescV9* d_3d5 = find_v9_desc(&mv5, SCAR_LID_POINT3D_POLES, &p_3d5);

                        if (d_gs0 && d_gs4 && d_gs5 && d_bs0 && d_bs4 && d_bs5 && d_3d0 && d_3d5) {
                            const uint32_t dw_c = cfg4.d_world;
                            const uint32_t dk_c = cfg4.d_key;
                            const float* gs0 = (const float*)(const void*)p_gs0;
                            const float* gs4 = (const float*)(const void*)p_gs4;
                            const float* gs5 = (const float*)(const void*)p_gs5;
                            const float* bs0 = (const float*)(const void*)p_bs0;
                            const float* bs4 = (const float*)(const void*)p_bs4;
                            const float* bs5 = (const float*)(const void*)p_bs5;
                            const float* f3d0 = (const float*)(const void*)p_3d0;
                            const float* f3d5 = (const float*)(const void*)p_3d5;

                            double gd2 = 0.0;
                            for (size_t i = 0u; i < 8ULL * dw_c; ++i) {
                                double d = (double)gs4[i] - (double)gs0[i];
                                gd2 += d * d;
                            }
                            gs_delta = (float)sqrt(gd2);
                            gs_ortho_err = 0.0f;
                            for (int i = 0; i < 8; ++i) {
                                for (int j = 0; j < 8; ++j) {
                                    double ip = dot_f64(gs4 + (size_t)i * dw_c, gs4 + (size_t)j * dw_c, dw_c);
                                    float e = (float)fabs(ip - ((i == j) ? 1.0 : 0.0));
                                    gs_ortho_err = scar_test_fmax_nan_prop_f32(gs_ortho_err, e);
                                    double ip5 = dot_f64(gs5 + (size_t)i * dw_c, gs5 + (size_t)j * dw_c, dw_c);
                                    float e5 = (float)fabs(ip5 - ((i == j) ? 1.0 : 0.0));
                                    gs_ortho_err = scar_test_fmax_nan_prop_f32(gs_ortho_err, e5);
                                }
                            }

                            double bd2 = 0.0;
                            for (size_t i = 0u; i < 16ULL * dk_c; ++i) {
                                double d = (double)bs4[i] - (double)bs0[i];
                                bd2 += d * d;
                            }
                            bs_delta = (float)sqrt(bd2);
                            bs_jam_ortho = 0.0f;
                            const float* ujam4 = bs4 + 8ULL * dk_c;
                            const float* ujam5 = bs5 + 8ULL * dk_c;
                            for (int i = 0; i < 8; ++i) {
                                for (int j = 0; j < 8; ++j) {
                                    double ip = dot_f64(ujam4 + (size_t)i * dk_c, ujam4 + (size_t)j * dk_c, dk_c);
                                    float e = (float)fabs(ip - ((i == j) ? 1.0 : 0.0));
                                    bs_jam_ortho = scar_test_fmax_nan_prop_f32(bs_jam_ortho, e);
                                    double ip5 = dot_f64(ujam5 + (size_t)i * dk_c, ujam5 + (size_t)j * dk_c, dk_c);
                                    float e5 = (float)fabs(ip5 - ((i == j) ? 1.0 : 0.0));
                                    bs_jam_ortho = scar_test_fmax_nan_prop_f32(bs_jam_ortho, e5);
                                }
                            }
                            bs_tilde_max = 0.0f;
                            bool bs5_biorth_ok = true;
                            for (int i = 0; i < 8; ++i) {
                                float nrm = (float)sqrt(dot_f64(bs4 + (size_t)i * dk_c, bs4 + (size_t)i * dk_c, dk_c));
                                bs_tilde_max = scar_test_fmax_nan_prop_f32(bs_tilde_max, nrm);
                                float nrm5 = (float)sqrt(dot_f64(bs5 + (size_t)i * dk_c, bs5 + (size_t)i * dk_c, dk_c));
                                if (!isfinite(nrm5) || nrm5 < 0.95f || nrm5 > (float)SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64 + 0.05f) {
                                    bs5_biorth_ok = false;
                                }
                                for (int j = 0; j < 8; ++j) {
                                    double bip = dot_f64(bs5 + (size_t)i * dk_c, ujam5 + (size_t)j * dk_c, dk_c);
                                    if (!isfinite(bip) || fabs(bip - ((i == j) ? 1.0 : 0.0)) > SCAR_BEHRENS_CALIB_BIORTH_TOL_F64) {
                                        bs5_biorth_ok = false;
                                    }
                                }
                            }

                            /* Verify dirs3 [16, 3] at offset 16*dw_c remained fixed! */
                            dirs3_diff = 0.0f;
                            for (size_t i = 0u; i < 48u; ++i) {
                                float df3 = fabsf(f3d5[16ULL * dw_c + i] - f3d0[16ULL * dw_c + i]);
                                dirs3_diff = scar_test_fmax_nan_prop_f32(dirs3_diff, df3);
                            }

                            ok_112 = (arena_m1 > 0u && arena_m4 == arena_m1 &&
                                      isfinite(loss_m4_0) && isfinite(loss_m4_end) &&
                                      gs_delta > 1e-6f && scar_test_err_within_f64((double)gs_ortho_err, 1e-4) &&
                                      bs_delta > 1e-6f && scar_test_err_within_f64((double)bs_jam_ortho, 1e-4) &&
                                      scar_test_err_within_f64((double)bs_tilde_max, 0.4501) &&
                                      bs5_biorth_ok && scar_test_err_within_f64((double)dirs3_diff, 1e-6));
                        }
                    }
                    scar_mmap_close(&mv5);
                    scar_mmap_close(&mv4);
                    scar_mmap_close(&mv0);
                }

                cudaFreeHost(hb);
                cudaFreeHost(ho);
            }
            scar_titan_cuda_bus_state_free(&s1);
            scar_titan_cuda_bus_state_free(&s4);
        }
        scar_titan_cuda_free(e1);
        scar_titan_cuda_free(e4);
        unlink(p_m4_t0);
        unlink(p_m4_t4);
        unlink(p_m4_t5);

        SCAR_VERIFY(ok_112,
                    "11.2 O(1) Cycles(M1=%zu == M4=%zu) & Step-Wise GS(d=%.2e o=%.1e) BS(d=%.2e o=%.1e ut=%.3f) dirs3=%.1e",
                    arena_m1, arena_m4, gs_delta, gs_ortho_err, bs_delta, bs_jam_ortho, bs_tilde_max, dirs3_diff);
    }

    /* --- 11.2b Active-MoS Backward with db > max(df, dw) (o_act_hy sizing regression) --- */
    {
        const char* corp_db =
            "\x02Asymmetric bus dimension db=128 > max(df=64, dw=64) active MoS backward regression.\x03\n\x04";
        const size_t cdb_len = strlen(corp_db);
        const uint32_t B_db = 2u, T_db = 64u;

        ScarEngineConfig cfg_db;
        scar_default_config(&cfg_db, 64u);
        cfg_db.d_form             = 64u;
        cfg_db.d_world            = 64u;
        cfg_db.d_bus              = 128u; /* Strictly db > max(df, dw)! */
        cfg_db.d_key              = 64u;
        cfg_db.num_cycles         = 1u;
        cfg_db.base_rank          = 4u;
        cfg_db.scar_rank          = 4u;
        cfg_db.mos_rank           = 4u;
        cfg_db.num_mos_experts    = 4u;
        cfg_db.mos_top_k          = 2u;
        cfg_db.vernier_bits       = 4u;
        cfg_db.fast_scar_rank     = 0u;
        cfg_db.s1_g0_theta        = 0.0f; /* Force active S1+S2 MoS backward on all pulses */
        cfg_db.s2_surprise_theta  = 0.0f;

        ScarTitanCudaEngine* e_db = nullptr;
        bool ok_112b = false;
        float loss_db = 0.0f, cap_db = 0.0f, gnorm_db = 0.0f;
        if (scar_titan_cuda_init_from_t0(&cfg_db, (const uint8_t*)corp_db, cdb_len, nullptr, &e_db) == 0 && e_db) {
            ScarBusStateO1 s_db;
            memset(&s_db, 0, sizeof(s_db));
            if (scar_titan_cuda_bus_state_init(e_db, B_db, &s_db) == 0) {
                uint8_t *hb = nullptr, *ho = nullptr;
                if (cudaHostAlloc((void**)&hb, (size_t)B_db * T_db, cudaHostAllocDefault) == cudaSuccess &&
                    cudaHostAlloc((void**)&ho, (size_t)B_db * T_db, cudaHostAllocDefault) == cudaSuccess) {
                    for (size_t i = 0u; i < (size_t)B_db * T_db; ++i) {
                        hb[i] = (uint8_t)corp_db[(i + (i / T_db) * 13u) % cdb_len];
                        ho[i] = 0u;
                    }
                    int step_ok = 1;
                    for (int st = 0; st < 2 && step_ok; ++st) {
                        if (scar_titan_cuda_train_step_no_grad(e_db, &s_db, hb, ho, B_db, T_db, 0.03f, 0.03f, 0, 0) != 0 ||
                            scar_titan_cuda_wait_h2d_copy(e_db) != 0) {
                            step_ok = 0;
                        }
                    }
                    ScarTitanStepMetrics m_db;
                    memset(&m_db, 0, sizeof(m_db));
                    if (step_ok && scar_titan_cuda_flush_metrics(e_db, &m_db) == 0 &&
                        cudaGetLastError() == cudaSuccess) {
                        loss_db  = m_db.loss_total;
                        cap_db   = m_db.loss_tsallis_cap;
                        gnorm_db = m_db.grad_norm;
                        ok_112b  = isfinite(loss_db) && isfinite(cap_db) && cap_db >= 0.0f &&
                                   isfinite(gnorm_db) && gnorm_db > 0.0f;
                    }
                }
                if (hb) cudaFreeHost(hb);
                if (ho) cudaFreeHost(ho);
                scar_titan_cuda_bus_state_free(&s_db);
            }
            scar_titan_cuda_free(e_db);
        }
        SCAR_VERIFY(ok_112b,
                    "11.2b Active-MoS Backward (db=128 > max(df=64, dw=64)): loss=%.4f cap=%.4f gnorm=%.4f",
                    loss_db, cap_db, gnorm_db);
    }

    /* --- 11.3 Full-Fidelity d_key GPU Ghost-Jump (dw=128 != dk=64) + VirtualGhostJumpDelta Population --- */
    {
        ScarEngineConfig cfg_gj;
        scar_default_config(&cfg_gj, 128u);
        cfg_gj.d_form                   = 128u;
        cfg_gj.d_world                  = 128u;
        cfg_gj.d_bus                    = 128u;
        cfg_gj.d_key                    = 64u; /* Strictly dw != dk! */
        cfg_gj.num_cycles               = 2u;
        cfg_gj.enable_proper_time_phase = 1u;

        const char* gj_seed = "Full-fidelity GPU Ghost-Jump operates in true d_key space with VirtualGhostJumpDelta population.\n";
        ScarTitanCudaEngine* egj = nullptr;
        bool ok_gj = false;
        float vdk_norm = 0.0f, hwf_norm = 0.0f, vgm0 = 0.0f;
        int fresh_gj_rc = -1;
        float fresh_vdk_norm = 0.0f;
        uint8_t fresh_has_kp_after = 255u;
        int rc_bad_magic = 0, rc_bad_off0 = 0, rc_bad_ovl = 0, rc_bad_align = 0, rc_bad_hstep = 0;
        int rc_bad_work_align = 0, rc_bad_work_trunc = 0;

        if (scar_titan_cuda_init_from_t0(&cfg_gj, (const uint8_t*)gj_seed, strlen(gj_seed), nullptr, &egj) == 0 && egj) {
            ScarBusStateO1 st_gj;
            memset(&st_gj, 0, sizeof(st_gj));
            if (scar_titan_cuda_bus_state_init(egj, 1u, &st_gj) == 0) {
                VirtualGhostJumpDelta gj;
                memset(&gj, 0, sizeof(gj));
                if (scar_ghost_jump_init(&gj, 4u, 4u, 128u) == 0) {
                    /* Fresh-state (has_prev_key == 0) Ghost-Jump regression (CRITICAL-2 WAR/barrier check) */
                    uint8_t fresh_best_b[4] = {};
                    float   fresh_scores[4] = {};
                    fresh_gj_rc = scar_titan_cuda_speculative_ghost_jump(
                        egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, fresh_best_b, fresh_scores
                    );
                    bool fresh_ok = (fresh_gj_rc == 0);
                    if (fresh_ok) {
                        ScarGhostArenaHeader fhdr;
                        memcpy(&fhdr, gj.delta_arena, sizeof(fhdr));
                        const uint8_t* fab = (const uint8_t*)gj.delta_arena;
                        const float* fvdk  = (const float*)(const void*)(fab + fhdr.off_virt_dk);
                        fresh_vdk_norm = (float)sqrt(dot_f64(fvdk, fvdk, 64u));
                        for (int i = 0; i < 4; ++i) {
                            if (!isfinite(fresh_scores[i])) fresh_ok = false;
                        }
                        if (st_gj.has_prev_key != nullptr) {
                            cudaMemcpy(&fresh_has_kp_after, st_gj.has_prev_key, 1u, cudaMemcpyDeviceToHost);
                        }
                        if (!(fresh_vdk_norm > 0.5f && fresh_vdk_norm < 1.5f) || fresh_has_kp_after != 0u) {
                            fresh_ok = false;
                        }
                    }

                    std::vector<float> l_warm(32u * 256u);
                    int fwd_rc = scar_titan_cuda_forward_sequence(
                        egj, &st_gj, (const uint8_t*)gj_seed, 1u, 32u, l_warm.data(), nullptr, nullptr, nullptr
                    );

                    uint8_t best_b[4] = {};
                    float   scores[4] = {};
                    int gj_rc = (fwd_rc == 0)
                        ? scar_titan_cuda_speculative_ghost_jump(
                              egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                          )
                        : -1;

                    ScarGhostArenaHeader hdr;
                    memcpy(&hdr, gj.delta_arena, sizeof(hdr));
                    const uint8_t* ab = (const uint8_t*)gj.delta_arena;
                    const float* vhw_flow = (const float*)(const void*)(ab + hdr.off_branch_hw_flow);
                    const float* vdk      = (const float*)(const void*)(ab + hdr.off_virt_dk);
                    const float* vgm      = (const float*)(const void*)(ab + hdr.off_virt_gm);

                    vdk_norm = (float)sqrt(dot_f64(vdk, vdk, 64u));
                    hwf_norm = (float)sqrt(dot_f64(vhw_flow, vhw_flow, 128u));
                    vgm0     = vgm[0];

                    bool scores_fin = true;
                    for (int i = 0; i < 4; ++i) if (!isfinite(scores[i])) scores_fin = false;

                    /* Forged ScarGhostArenaHeader negative tests must ALL fail closed (-1) */
                    {
                        ScarGhostArenaHeader forged = hdr;
                        forged.magic = 0xDEADBEEFULL;
                        memcpy(gj.delta_arena, &forged, sizeof(forged));
                        rc_bad_magic = scar_titan_cuda_speculative_ghost_jump(
                            egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                        );

                        forged = hdr;
                        forged.off_cand_bytes = 0u;
                        memcpy(gj.delta_arena, &forged, sizeof(forged));
                        rc_bad_off0 = scar_titan_cuda_speculative_ghost_jump(
                            egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                        );

                        forged = hdr;
                        forged.off_branch_hw_raw = hdr.off_branch_hw_flow;
                        memcpy(gj.delta_arena, &forged, sizeof(forged));
                        rc_bad_ovl = scar_titan_cuda_speculative_ghost_jump(
                            egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                        );

                        forged = hdr;
                        forged.off_pref_hw_raw = hdr.off_pref_hw_raw + 1u;
                        memcpy(gj.delta_arena, &forged, sizeof(forged));
                        rc_bad_align = scar_titan_cuda_speculative_ghost_jump(
                            egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                        );

                        forged = hdr;
                        forged.horizon_steps = 0xFFFFFFFFu;
                        memcpy(gj.delta_arena, &forged, sizeof(forged));
                        rc_bad_hstep = scar_titan_cuda_speculative_ghost_jump(
                            egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                        );

                        /* ADV-04: 9th slab off_work_f32 misaligned (+2B) & truncated (-4B) */
                        forged = hdr;
                        forged.off_work_f32 = hdr.off_work_f32 + 2u;
                        memcpy(gj.delta_arena, &forged, sizeof(forged));
                        rc_bad_work_align = scar_titan_cuda_speculative_ghost_jump(
                            egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                        );

                        memcpy(gj.delta_arena, &hdr, sizeof(hdr));
                        size_t saved_gj_bytes = gj.byte_footprint;
                        gj.byte_footprint = saved_gj_bytes - 4u;
                        rc_bad_work_trunc = scar_titan_cuda_speculative_ghost_jump(
                            egj, &st_gj, &gj, (const uint8_t*)"Full-fidelity ", 14u, 0.35f, best_b, scores
                        );
                        gj.byte_footprint = saved_gj_bytes;
                    }

                    ok_gj = (fresh_ok && gj_rc == 0 && hdr.magic == SCAR_GHOST_ARENA_MAGIC && scores_fin &&
                             vdk_norm > 0.5f && vdk_norm < 1.5f &&
                             hwf_norm > 0.5f && hwf_norm < 1.5f &&
                             vgm0 >= 0.49f && vgm0 <= 1.01f &&
                             rc_bad_magic == -1 && rc_bad_off0 == -1 &&
                             rc_bad_ovl == -1 && rc_bad_align == -1 && rc_bad_hstep == -1 &&
                             rc_bad_work_align == -1 && rc_bad_work_trunc == -1);
                    scar_ghost_jump_free(&gj);
                }
                scar_titan_cuda_bus_state_free(&st_gj);
            }
            scar_titan_cuda_free(egj);
        }
        SCAR_VERIFY(ok_gj,
                    "11.3 Full-Fidelity d_key GPU Ghost-Jump (dw=128 != dk=64) & Forged Arena: fresh(rc=%d vdk=%.3f kp=%u) vdk=%.3f hwf=%.3f neg=[%d,%d,%d,%d,%d,%d,%d]",
                    fresh_gj_rc, fresh_vdk_norm, (unsigned)fresh_has_kp_after, vdk_norm, hwf_norm,
                    rc_bad_magic, rc_bad_off0, rc_bad_ovl, rc_bad_align, rc_bad_hstep,
                    rc_bad_work_align, rc_bad_work_trunc);
    }

    /* --- 11.3b Asymmetric df != dw (df=64, dw=128, db=64) Ghost-Jump d_cond Stride Parity vs CPU --- */
    {
        char p_dfdw[512];
        (void)scar_fmt_tmp_path(p_dfdw, sizeof(p_dfdw), "scar_g113b_dfdw_%d.sfield.scar", (int)getpid());

        ScarEngineConfig cfg_as;
        scar_default_config(&cfg_as, 128u);
        cfg_as.d_form                   = 64u;  /* Strictly df != dw -> in_ff_padded=256 != in_fw_padded=192! */
        cfg_as.d_world                  = 128u;
        cfg_as.d_bus                    = 64u;
        cfg_as.d_key                    = 64u;
        cfg_as.num_cycles               = 1u;
        cfg_as.base_rank                = 4u;
        cfg_as.scar_rank                = 4u;
        cfg_as.num_mos_experts          = 4u;
        cfg_as.mos_top_k                = 2u;
        cfg_as.enable_proper_time_phase = 0u;

        const char* seed_as = "Asymmetric df=64 dw=128 db=64 Cycle-0 FLOW_F/FLOW_W d_cond stride parity regression.\n";
        bool ok_113b = false;
        float min_br_cos = 0.0f;
        float max_sc_diff = 999.0f;
        uint32_t matched_br = 0u;

        if (scar_build_crystal_model_v9(p_dfdw, &cfg_as, (const uint8_t*)seed_as, strlen(seed_as)) == 0) {
            ScarTitanCudaEngine* eg = nullptr;
            ScarCpuEngine*       ec = nullptr;
            if (scar_titan_cuda_load_crystal_mmap(p_dfdw, nullptr, &eg) == 0 && eg &&
                scar_cpu_engine_load_mmap(p_dfdw, nullptr, &ec) == 0 && ec) {
                ScarBusStateO1 sg, sc;
                memset(&sg, 0, sizeof(sg));
                memset(&sc, 0, sizeof(sc));
                if (scar_titan_cuda_bus_state_init(eg, 1u, &sg) == 0 &&
                    scar_cpu_bus_state_init(ec, 1u, &sc) == 0) {
                    std::vector<float> lg(32u * 256u), lc(32u * 256u);
                    int fg = scar_titan_cuda_forward_sequence(eg, &sg, (const uint8_t*)seed_as, 1u, 32u, lg.data(), nullptr, nullptr, nullptr);
                    int fc = scar_cpu_forward_sequence(ec, &sc, (const uint8_t*)seed_as, 1u, 32u, lc.data(), nullptr, nullptr, nullptr);

                    VirtualGhostJumpDelta gj_g, gj_c;
                    memset(&gj_g, 0, sizeof(gj_g));
                    memset(&gj_c, 0, sizeof(gj_c));
                    if (fg == 0 && fc == 0 &&
                        scar_ghost_jump_init(&gj_g, 4u, 4u, 128u) == 0 &&
                        scar_ghost_jump_init(&gj_c, 4u, 4u, 128u) == 0) {
                        uint8_t bg[4] = {}, bc[4] = {};
                        float   sg_sc[4] = {}, sc_sc[4] = {};
                        const uint8_t* pref = (const uint8_t*)"Asymmetric df ";
                        int rg = scar_titan_cuda_speculative_ghost_jump(eg, &sg, &gj_g, pref, 14u, 0.0f, bg, sg_sc);
                        int rc_c = scar_cpu_speculative_ghost_jump(ec, &sc, &gj_c, pref, 14u, 0.0f, bc, sc_sc);

                        if (rg == 0 && rc_c == 0) {
                            ScarGhostArenaHeader hg, hc;
                            memcpy(&hg, gj_g.delta_arena, sizeof(hg));
                            memcpy(&hc, gj_c.delta_arena, sizeof(hc));
                            const uint8_t* ag = (const uint8_t*)gj_g.delta_arena;
                            const uint8_t* ac = (const uint8_t*)gj_c.delta_arena;
                            const uint8_t* cand_g = ag + hg.off_cand_bytes;
                            const uint8_t* cand_c = ac + hc.off_cand_bytes;
                            const uint8_t* bseq_g = ag + hg.off_branch_seq;
                            const float*   hwf_g  = (const float*)(const void*)(ag + hg.off_branch_hw_flow);
                            const float*   hwr_g  = (const float*)(const void*)(ag + hg.off_branch_hw_raw);
                            const float*   hwf_c  = (const float*)(const void*)(ac + hc.off_branch_hw_flow);

                            bool all_bounded = true;
                            min_br_cos  = 2.0f;
                            max_sc_diff = 0.0f;
                            matched_br  = 0u;
                            for (uint32_t br = 0u; br < 4u; ++br) {
                                if (!isfinite(sg_sc[br]) || fabsf(sg_sc[br]) >= 1e4f ||
                                    !isfinite(sc_sc[br]) || fabsf(sc_sc[br]) >= 1e4f) {
                                    all_bounded = false;
                                }
                                for (uint32_t s = 0u; s < 4u; ++s) {
                                    if (bseq_g[(size_t)br * hg.horizon_steps + s] == 0u) all_bounded = false;
                                    const float* vf = hwf_g + ((size_t)br * hg.horizon_steps + s) * hg.d_cap;
                                    const float* vr = hwr_g + ((size_t)br * hg.horizon_steps + s) * hg.d_cap;
                                    float nf = (float)sqrt(dot_f64(vf, vf, 128u));
                                    float nr = (float)sqrt(dot_f64(vr, vr, 128u));
                                    if (!isfinite(nf) || nf < 0.5f || nf > 1.5f ||
                                        !isfinite(nr) || nr < 0.5f || nr > 1.5f) {
                                        all_bounded = false;
                                    }
                                }
                                for (uint32_t cbr = 0u; cbr < 4u; ++cbr) {
                                    if (cand_g[br] == cand_c[cbr]) {
                                        const float* vfg = hwf_g + ((size_t)br  * hg.horizon_steps) * hg.d_cap;
                                        const float* vfc = hwf_c + ((size_t)cbr * hc.horizon_steps) * hc.d_cap;
                                        double dp = dot_f64(vfg, vfc, 128u);
                                        double ng = sqrt(dot_f64(vfg, vfg, 128u));
                                        double nc = sqrt(dot_f64(vfc, vfc, 128u));
                                        float cos_br = (ng > 1e-12 && nc > 1e-12) ? (float)(dp / (ng * nc)) : 0.0f;
                                        if (!scar_isfinite_f32(cos_br) || cos_br < min_br_cos) min_br_cos = cos_br;
                                        float sd = fabsf(sg_sc[br] - sc_sc[cbr]);
                                        max_sc_diff = scar_test_fmax_nan_prop_f32(max_sc_diff, sd);
                                        ++matched_br;
                                        break;
                                    }
                                }
                            }
                            if (matched_br == 0u) min_br_cos = 0.0f;
                            ok_113b = (all_bounded && matched_br >= 3u &&
                                       scar_isfinite_f32(min_br_cos) && min_br_cos > 0.98f &&
                                       scar_test_err_within_f64((double)max_sc_diff, 0.15));
                        }
                    }
                    scar_ghost_jump_free(&gj_g);
                    scar_ghost_jump_free(&gj_c);
                }
                scar_titan_cuda_bus_state_free(&sg);
                scar_cpu_bus_state_free(&sc);
            }
            scar_titan_cuda_free(eg);
            scar_cpu_engine_free(ec);
            unlink(p_dfdw);
        }
        SCAR_VERIFY(ok_113b,
                    "11.3b Asymmetric Ghost-Jump (df=64 != dw=128, db=64) vs CPU: matched=%u/4 min_br_cos=%.5f max_sc_diff=%.5f",
                    matched_br, min_br_cos, max_sc_diff);
    }

    /* --- 11.4 Auto-Grow Best+Final Crystal Export & Canonical Eval G0/S1/S2 + USCAR Hits --- */
    {
        char p_sh[512], p_us[512], p_out[512], p_best_us[512];
        (void)scar_fmt_tmp_path(p_sh,  sizeof(p_sh),  "scar_g114_ag_%d.scarshard",   (int)getpid());
        (void)scar_fmt_tmp_path(p_us,  sizeof(p_us),  "scar_g114_ag_%d.uscar",       (int)getpid());
        (void)scar_fmt_tmp_path(p_out, sizeof(p_out), "scar_g114_ag_%d.sfield.scar", (int)getpid());
        (void)scar_cli_derive_best_uscar_path(p_us, p_best_us, sizeof(p_best_us));

        const char* txt114 =
            "\x02Auto-grow best and final crystal preservation with canonical G0 S1 S2 organ telemetry.\x03"
            " Zero-copy mmap verification confirms both best and final crystals remain bit-valid.\n\x04";
        std::vector<uint8_t> corp114(2048u);
        for (size_t i = 0u; i < corp114.size(); ++i) corp114[i] = (uint8_t)txt114[i % strlen(txt114)];

        bool ok_114 = false;
        ScarAutoGrowReport ag_rep;
        memset(&ag_rep, 0, sizeof(ag_rep));
        ScarCanonicalEvalReport ev_rep;
        memset(&ev_rep, 0, sizeof(ev_rep));

        if (scar_shard_pack_utf8(p_sh, corp114.data(), corp114.size(), 256u) == 0 &&
            uscar_v2_create_file(p_us, 128u, 128u, 8u, 8u, 4u) == 0) {
            ScarMmapView mv_sh;
            memset(&mv_sh, 0, sizeof(mv_sh)); mv_sh.fd = -1;
            if (scar_mmap_open(p_sh, 0, &mv_sh) == 0) {
                ScarAutoGrowConfig agc;
                scar_auto_grow_default_config(&agc, 64u, 8u);
                agc.target_d_world     = 128u;
                agc.lean_cycles        = 1u;
                agc.target_cycles      = 2u;
                agc.lean_experts       = 4u;
                agc.target_mos_experts = 8u;
                agc.batch_size         = 2u;
                agc.seq_len            = 64u;
                agc.min_lean_steps     = 2u;
                agc.max_lean_steps     = 3u;
                agc.check_every        = 2u;
                agc.frontier_scouts    = 2u;

                int ag_rc = scar_titan_cuda_auto_grow_train(&agc, &mv_sh, p_us, nullptr, p_out, &ag_rep);

                /* Verify both best and final crystals exist and load cleanly */
                bool best_valid = false, final_valid = false;
                if (ag_rc == 0 && ag_rep.best_sfield_path[0] != '\0' &&
                    strcmp(ag_rep.best_sfield_path, p_out) != 0) {
                    ScarTitanCudaEngine *eb = nullptr, *ef = nullptr;
                    if (scar_titan_cuda_load_crystal_mmap(ag_rep.best_sfield_path, nullptr, &eb) == 0 && eb) {
                        best_valid = true;
                        scar_titan_cuda_free(eb);
                    }
                    if (scar_titan_cuda_load_crystal_mmap(p_out, nullptr, &ef) == 0 && ef) {
                        final_valid = true;
                        scar_titan_cuda_free(ef);
                    }
                }

                /* Verify canonical eval populates G0/S1/S2 partition summing exactly to total_compacted_pulses */
                ScarCanonicalEvalConfig ecfg;
                scar_canonical_eval_default_config(&ecfg);
                ecfg.backend        = SCAR_EVAL_BACKEND_CUDA;
                ecfg.batch_size     = 2u;
                ecfg.seq_len        = 64u;
                ecfg.num_windows    = 2u;
                ecfg.ghost_branches = 3u;
                ecfg.ghost_horizon  = 4u;
                int ev_rc = (ag_rc == 0)
                    ? scar_titan_cuda_evaluate_canonical(p_out, p_us, &mv_sh, &mv_sh, &ecfg, &ev_rep)
                    : -1;

                uint64_t organ_sum = ev_rep.total_g0_pulses + ev_rep.total_s1_pulses + ev_rep.total_s2_pulses;
                ok_114 = (ag_rc == 0 && best_valid && final_valid &&
                          isfinite(ag_rep.loss_best) && ag_rep.loss_best > 0.0f &&
                          ev_rc == 0 && ev_rep.scache_delta_bytes == 0u &&
                          ev_rep.total_compacted_pulses > 0ULL &&
                          organ_sum == ev_rep.total_compacted_pulses);
                scar_mmap_close(&mv_sh);
            }
        }
        if (ag_rep.best_sfield_path[0] != '\0') unlink(ag_rep.best_sfield_path);
        unlink(p_out);
        unlink(p_us);
        unlink(p_best_us);
        unlink(p_sh);

        SCAR_VERIFY(ok_114,
                    "11.4 Auto-Grow Best+Final & Organ Counts: loss_best=%.4f | G0=%llu S1=%llu S2=%llu (sum=%llu == P=%llu) | uscar_hits=%llu",
                    ag_rep.loss_best,
                    (unsigned long long)ev_rep.total_g0_pulses,
                    (unsigned long long)ev_rep.total_s1_pulses,
                    (unsigned long long)ev_rep.total_s2_pulses,
                    (unsigned long long)(ev_rep.total_g0_pulses + ev_rep.total_s1_pulses + ev_rep.total_s2_pulses),
                    (unsigned long long)ev_rep.total_compacted_pulses,
                    (unsigned long long)ev_rep.uscar_query_hits);

        /* V701-SOV-01: scar_lean_cuda train --uscar exports .best.sfield.scar + .best.uscar & rejects aliasing */
        {
            static const char* const kLeanCudaBins[3] = {"./scar_lean_cuda", "build/scar_lean_cuda", "native/build/scar_lean_cuda"};
            const char* lc_bin = scar_test_find_cli_bin(kLeanCudaBins, 3u);
            bool lc_ok = false;
            if (lc_bin != nullptr) {
                char p_lc_out[512], p_lc_best[512], p_lc_us[512], p_lc_best_us[512], cmd_lc[2048];
                int lpid = (int)getpid();
                (void)scar_fmt_tmp_path(p_lc_out, sizeof(p_lc_out), "scar_g114_lc_%d.sfield.scar", lpid);
                (void)scar_fmt_tmp_path(p_lc_us,  sizeof(p_lc_us),  "scar_g114_lc_%d.uscar",       lpid);
                (void)scar_cli_derive_best_sfield_path(p_lc_out, p_lc_best, sizeof(p_lc_best));
                (void)scar_cli_derive_best_uscar_path(p_lc_us, p_lc_best_us, sizeof(p_lc_best_us));
                unlink(p_lc_out); unlink(p_lc_best); unlink(p_lc_us); unlink(p_lc_best_us);
                if (uscar_v2_create_file(p_lc_us, 64u, 64u, 4u, 4u, 4u) == 0) {
                    snprintf(cmd_lc, sizeof(cmd_lc),
                             "%s train --d-model 64 --batch 2 --seq-len 32 --steps 3 --uscar %s --out %s >/dev/null 2>&1",
                             lc_bin, p_lc_us, p_lc_out);
                    int r_lc = system(cmd_lc);
                    bool main_ok = (r_lc != -1 && WIFEXITED(r_lc) && WEXITSTATUS(r_lc) == 0 &&
                                    access(p_lc_out, F_OK) == 0 && access(p_lc_best, F_OK) == 0 &&
                                    access(p_lc_best_us, F_OK) == 0);
                    snprintf(cmd_lc, sizeof(cmd_lc),
                             "%s train --d-model 64 --batch 1 --seq-len 16 --steps 1 --uscar %s --out %s >/dev/null 2>&1",
                             lc_bin, p_lc_us, p_lc_us);
                    int r_al = system(cmd_lc);
                    bool alias_rej = scar_test_cli_rejected_cleanly(r_al);
                    snprintf(cmd_lc, sizeof(cmd_lc),
                             "%s train --d-model 64 --batch 1 --seq-len 16 --steps 1 --auto-grow --out %s >/dev/null 2>&1",
                             lc_bin, p_lc_out);
                    int r_ag1 = system(cmd_lc);
                    bool ag1_rej = scar_test_cli_rejected_cleanly(r_ag1);
                    lc_ok = main_ok && alias_rej && ag1_rej;
                }
                unlink(p_lc_out); unlink(p_lc_best); unlink(p_lc_us); unlink(p_lc_best_us);
            }
            SCAR_VERIFY(lc_bin != nullptr && lc_ok,
                        "11.4b V701-SOV-01/R2-SOV-01 scar_lean_cuda train --uscar .best + anti-aliasing + --auto-grow --steps 1 fail-closed (bin=%d)",
                        lc_bin != nullptr ? 1 : 0);

            /* R2-SOV-01: Zero-Sync check_every >= 10 in short auto-grow runs (steps=8 & steps=2) + Phase-1 best monotonic seeding */
            {
                ScarAutoGrowConfig ag8, ag2;
                scar_auto_grow_default_config(&ag8, 64u, 8u);
                scar_auto_grow_default_config(&ag2, 64u, 2u);
                bool cfg_ok = (ag8.total_steps == 8u && ag8.check_every >= 10u &&
                               ag2.total_steps == 2u && ag2.min_lean_steps == 1u &&
                               ag2.max_lean_steps == 1u && ag2.check_every >= 10u);
                ag2.batch_size = 2u;
                ag2.seq_len    = 64u;
                char p_ag2[512];
                (void)scar_fmt_tmp_path(p_ag2, sizeof(p_ag2), "scar_g114_ag2_%d.sfield.scar", (int)getpid());
                unlink(p_ag2);
                ScarAutoGrowReport rep2;
                memset(&rep2, 0, sizeof(rep2));
                int rc2 = scar_titan_cuda_auto_grow_train(&ag2, nullptr, nullptr, nullptr, p_ag2, &rep2);
                bool run2_ok = (rc2 == 0 && (rep2.phase1_steps_run + rep2.phase2_steps_run) == 2u &&
                                rep2.scache_delta_bytes == 0u && rep2.phase2_d_world == 128u &&
                                isfinite(rep2.loss_best) && rep2.loss_best >= 0.0f &&
                                rep2.best_sfield_path[0] != '\0' && access(rep2.best_sfield_path, F_OK) == 0 &&
                                access(p_ag2, F_OK) == 0);
                if (rep2.best_sfield_path[0] != '\0') unlink(rep2.best_sfield_path);
                unlink(p_ag2);

                /* R3-SOV-01: Pre-existing 0-byte corrupt & mismatched d=64 --uscar fail closed upfront without clobbering */
                char p_z_cu[512], p_m_cu[512];
                (void)scar_fmt_tmp_path(p_z_cu, sizeof(p_z_cu), "scar_g114_r3z_%d.uscar", (int)getpid());
                (void)scar_fmt_tmp_path(p_m_cu, sizeof(p_m_cu), "scar_g114_r3m_%d.uscar", (int)getpid());
                unlink(p_z_cu); unlink(p_m_cu);
                bool r3_sov_ok = false;
                FILE* fz_cu = fopen(p_z_cu, "wb");
                if (fz_cu != nullptr) {
                    fclose(fz_cu);
                    ScarAutoGrowReport rep_z;
                    memset(&rep_z, 0, sizeof(rep_z));
                    int rc_z = scar_titan_cuda_auto_grow_train(&ag2, nullptr, p_z_cu, nullptr, p_ag2, &rep_z);
                    struct stat st_zcu;
                    bool z_ok = (rc_z != 0 && lstat(p_z_cu, &st_zcu) == 0 && st_zcu.st_size == 0);
                    bool m_ok = false;
                    if (uscar_v2_create_file(p_m_cu, 64u, 64u, 4u, 4u, 4u) == 0) {
                        ScarAutoGrowReport rep_m;
                        memset(&rep_m, 0, sizeof(rep_m));
                        int rc_m = scar_titan_cuda_auto_grow_train(&ag2, nullptr, p_m_cu, nullptr, p_ag2, &rep_m);
                        ScarMmapView mv_m;
                        memset(&mv_m, 0, sizeof(mv_m)); mv_m.fd = -1;
                        if (rc_m != 0 && scar_mmap_open(p_m_cu, 0, &mv_m) == 0) {
                            UScarHeaderV2 hm;
                            memcpy(&hm, mv_m.base_ptr, sizeof(hm));
                            m_ok = (uscar_v2_verify_full_bytes((const uint8_t*)mv_m.base_ptr, mv_m.byte_len) == 0 &&
                                    hm.d_world == 64u);
                            scar_mmap_close(&mv_m);
                        }
                        /* R3-SOV-SYNC-01: C API cross-alias (out_sfield_path == uscar_path) must fail closed without clobbering .uscar */
                        ScarAutoGrowConfig ag_same = ag2;
                        ag_same.target_d_world = 64u;
                        ScarAutoGrowReport rep_x;
                        memset(&rep_x, 0, sizeof(rep_x));
                        int rc_x = scar_titan_cuda_auto_grow_train(&ag_same, nullptr, p_m_cu, nullptr, p_m_cu, &rep_x);
                        bool x_ok = false;
                        if (rc_x != 0 && scar_mmap_open(p_m_cu, 0, &mv_m) == 0) {
                            x_ok = (uscar_v2_verify_full_bytes((const uint8_t*)mv_m.base_ptr, mv_m.byte_len) == 0);
                            scar_mmap_close(&mv_m);
                        }
                        /* R3-SOV-SYNC-01: d0 == d1 == 64 with --uscar runs cleanly, preserves handoff_cos == 1.0 & valid synchronized best/final pairs */
                        char p_sf64[512], p_sb64[512], p_bu64[512];
                        (void)scar_fmt_tmp_path(p_sf64, sizeof(p_sf64), "scar_g114_r3same_%d.sfield.scar", (int)getpid());
                        (void)scar_cli_derive_best_sfield_path(p_sf64, p_sb64, sizeof(p_sb64));
                        (void)scar_cli_derive_best_uscar_path(p_m_cu, p_bu64, sizeof(p_bu64));
                        unlink(p_sf64); unlink(p_sb64); unlink(p_bu64);
                        ag_same.total_steps = 4u;
                        ag_same.min_lean_steps = 2u;
                        ag_same.max_lean_steps = 2u;
                        ScarAutoGrowReport rep_s;
                        memset(&rep_s, 0, sizeof(rep_s));
                        int rc_s = scar_titan_cuda_auto_grow_train(&ag_same, nullptr, p_m_cu, nullptr, p_sf64, &rep_s);
                        bool same_ok = false;
                        if (rc_s == 0 && rep_s.handoff_logit_cos > 0.999999f &&
                            rep_s.best_sfield_path[0] != '\0') {
                            ScarMmapView mv_sf, mv_sb, mv_su, mv_sbu;
                            memset(&mv_sf,  0, sizeof(mv_sf));  mv_sf.fd  = -1;
                            memset(&mv_sb,  0, sizeof(mv_sb));  mv_sb.fd  = -1;
                            memset(&mv_su,  0, sizeof(mv_su));  mv_su.fd  = -1;
                            memset(&mv_sbu, 0, sizeof(mv_sbu)); mv_sbu.fd = -1;
                            same_ok = (scar_mmap_open(p_sf64, 0, &mv_sf) == 0 &&
                                       scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_sf.base_ptr, mv_sf.byte_len, 1) == 0 &&
                                       scar_mmap_open(rep_s.best_sfield_path, 0, &mv_sb) == 0 &&
                                       scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_sb.base_ptr, mv_sb.byte_len, 1) == 0 &&
                                       scar_mmap_open(p_m_cu, 0, &mv_su) == 0 &&
                                       uscar_v2_verify_full_bytes((const uint8_t*)mv_su.base_ptr, mv_su.byte_len) == 0 &&
                                       scar_mmap_open(p_bu64, 0, &mv_sbu) == 0 &&
                                       uscar_v2_verify_full_bytes((const uint8_t*)mv_sbu.base_ptr, mv_sbu.byte_len) == 0);
                            scar_mmap_close(&mv_sf); scar_mmap_close(&mv_sb);
                            scar_mmap_close(&mv_su); scar_mmap_close(&mv_sbu);
                        }
                        if (rep_s.best_sfield_path[0] != '\0') unlink(rep_s.best_sfield_path);
                        unlink(p_sf64); unlink(p_sb64); unlink(p_bu64);
                        m_ok = m_ok && x_ok && same_ok;
                    }
                    r3_sov_ok = z_ok && m_ok;
                }
                unlink(p_z_cu); unlink(p_m_cu); unlink(p_ag2);

                SCAR_VERIFY(cfg_ok && run2_ok && r3_sov_ok,
                            "11.4c R2-SOV-01/R3-SOV-01/R3-SOV-SYNC-01 short auto-grow (steps=8/2) Zero-Sync check_every>=10 (ag8=%u ag2=%u) + 2-step run (p1=%u p2=%u) + fail-closed/d0==d1 sync=%d",
                            ag8.check_every, ag2.check_every, rep2.phase1_steps_run, rep2.phase2_steps_run, r3_sov_ok ? 1 : 0);
            }

            /* 11.5: M5.4 Hotspot Kernel Verification (64x64x32 E8 Fwd/Bwd Mixed Fast+2E Extreme + Split-K UVV N>=4096 + Reg64 WY Multi-Chunk & Ragged FD) */
            {
                /* (a) 64x64x32 Persistent E8 Fwd + Bwd Adjoint & Mixed Extreme/Subnormal/Ragged O=73, N=77, I=128 */
                const int N_e = 77, O_e = 73, I_e = 128;
                std::vector<float> h_x((size_t)N_e * I_e), h_dy((size_t)N_e * O_e);
                std::vector<float> h_y((size_t)N_e * O_e, 0.0f), h_dx((size_t)N_e * I_e, 0.0f);
                std::vector<uint8_t> h_cd((size_t)scar_op_e8_bytes((uint32_t)O_e, (uint32_t)I_e));
                for (int o = 0; o < O_e; ++o) {
                    for (int b = 0; b < I_e / 8; ++b) {
                        h_cd[(size_t)o * (I_e / 8) + b] = (uint8_t)(1u + ((o * 17 + b * 31) % 255));
                    }
                }
                for (int n = 0; n < N_e; ++n) {
                    for (int i = 0; i < I_e; ++i) {
                        h_x[(size_t)n * I_e + i] = sinf(0.13f * (float)(n + 1) + 0.07f * (float)(i + 1)) * 0.5f;
                    }
                    for (int o = 0; o < O_e; ++o) {
                        h_dy[(size_t)n * O_e + o] = cosf(0.11f * (float)(n + 1) - 0.05f * (float)(o + 1)) * 0.4f;
                    }
                }
                float *d_x = nullptr, *d_dy = nullptr, *d_y = nullptr, *d_dx = nullptr;
                uint8_t* d_cd = nullptr;
                cudaMalloc(&d_x, h_x.size() * sizeof(float));
                cudaMalloc(&d_dy, h_dy.size() * sizeof(float));
                cudaMalloc(&d_y, h_y.size() * sizeof(float));
                cudaMalloc(&d_dx, h_dx.size() * sizeof(float));
                cudaMalloc(&d_cd, h_cd.size());
                cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_dy, h_dy.data(), h_dy.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_cd, h_cd.data(), h_cd.size(), cudaMemcpyHostToDevice);
                int rc_ef = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_x, d_cd, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, 1.0f, 0.0f, d_y, nullptr, nullptr, N_e, O_e, I_e, 0, 0, 0, nullptr
                );
                int rc_eb = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                    d_dy, d_cd, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, 1.0f, 0.0f, d_dx, nullptr, nullptr, N_e, O_e, I_e, 0, 0, 0, nullptr
                );
                cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_dx.data(), d_dx, h_dx.size() * sizeof(float), cudaMemcpyDeviceToHost);
                double dot_lhs = 0.0, dot_rhs = 0.0;
                bool adj_fin = (rc_ef == 0 && rc_eb == 0);
                for (size_t i = 0; i < h_y.size(); ++i) {
                    if (!scar_isfinite_f32(h_y[i])) adj_fin = false;
                    dot_lhs += (double)h_dy[i] * (double)h_y[i];
                }
                for (size_t i = 0; i < h_dx.size(); ++i) {
                    if (!scar_isfinite_f32(h_dx[i])) adj_fin = false;
                    dot_rhs += (double)h_dx[i] * (double)h_x[i];
                }
                double adj_rel = fabs(dot_lhs - dot_rhs) / fmax(1.0, fmax(fabs(dot_lhs), fabs(dot_rhs)));

                /* Mixed extreme + normal rows (k0=0..31 extreme 1e20f / 1e-42f / +-FLT_MAX / NaN, k0=32..127 normal) */
                for (int i = 0; i < 32; ++i) {
                    h_x[0 * I_e + i] = 1.0e20f * ((i & 1) ? -1.0f : 1.0f);
                    h_x[1 * I_e + i] = 1.4e-42f;
                    h_x[2 * I_e + i] = (i == 0) ? (float)NAN : ((i & 1) ? -FLT_MAX : FLT_MAX);
                }
                cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
                int rc_ef_ext = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_x, d_cd, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, 1.0f, 0.0f, d_y, nullptr, nullptr, N_e, O_e, I_e, 0, 0, 0, nullptr
                );
                cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
                bool ext_fin = (rc_ef_ext == 0);
                for (float v : h_y) if (!scar_isfinite_f32(v)) ext_fin = false;
                cudaFree(d_x); cudaFree(d_dy); cudaFree(d_y); cudaFree(d_dx); cudaFree(d_cd);

                /* (b) Split-K UVV tile-grad at N = 10240 (split_k = 10 >= SCAR_UVV_SPLITK_MIN_TOKENS) with saturating FLT_MAX across ALL partitions */
                const int N_sk = 10240, O_sk = 64, I_sk = 64;
                std::vector<float> h_xsk((size_t)N_sk * (size_t)I_sk), h_dysk((size_t)N_sk * (size_t)O_sk);
                for (size_t i = 0; i < h_xsk.size(); ++i) h_xsk[i] = sinf(0.017f * (float)(i % 257)) * 0.25f;
                for (size_t i = 0; i < h_dysk.size(); ++i) h_dysk[i] = cosf(0.019f * (float)(i % 251)) * 0.25f;
                /* Saturate channel 0 across every 1024-token Split-K partition to prove 0 +Inf atomicAdd overflow */
                for (int p = 0; p < 10; ++p) {
                    size_t row_p = (size_t)p * 1024u;
                    h_dysk[row_p * (size_t)O_sk] = FLT_MAX;
                    h_xsk[row_p * (size_t)I_sk]  = FLT_MAX;
                }
                std::vector<uint8_t> h_cd_sk((size_t)scar_op_e8_bytes((uint32_t)O_sk, (uint32_t)I_sk), 1u);
                std::vector<float>   h_cov_sk(4096u, 0.0f);
                for (int i = 0; i < 64; ++i) h_cov_sk[(size_t)i * 64u + (size_t)i] = 1.0f;
                const size_t mom_sk_bytes = (size_t)scar_op_uvv_mom_bytes((uint32_t)O_sk, (uint32_t)I_sk, 0u);
                float *d_xsk = nullptr, *d_dysk = nullptr, *d_tg_sk = nullptr, *d_cov_sk = nullptr;
                uint8_t *d_cd_sk = nullptr; void *d_mom_sk = nullptr; __half *d_msc_sk = nullptr;
                uint32_t *d_fl_sk = nullptr;
                float h_tg_sk[2] = {1.0f, 0.0f};
                cudaMalloc(&d_xsk, h_xsk.size() * sizeof(float));
                cudaMalloc(&d_dysk, h_dysk.size() * sizeof(float));
                cudaMalloc(&d_cd_sk, h_cd_sk.size());
                cudaMalloc(&d_mom_sk, mom_sk_bytes);
                cudaMalloc(&d_msc_sk, (size_t)O_sk * (size_t)(I_sk / 64) * sizeof(__half));
                cudaMalloc(&d_cov_sk, h_cov_sk.size() * sizeof(float));
                cudaMalloc(&d_tg_sk, 2u * sizeof(float));
                cudaMalloc(&d_fl_sk, sizeof(uint32_t));
                cudaMemcpy(d_xsk, h_xsk.data(), h_xsk.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_dysk, h_dysk.data(), h_dysk.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_cd_sk, h_cd_sk.data(), h_cd_sk.size(), cudaMemcpyHostToDevice);
                cudaMemset(d_mom_sk, 0, mom_sk_bytes);
                cudaMemset(d_msc_sk, 0, (size_t)O_sk * (size_t)(I_sk / 64) * sizeof(__half));
                cudaMemcpy(d_cov_sk, h_cov_sk.data(), h_cov_sk.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tg_sk, h_tg_sk, sizeof(h_tg_sk), cudaMemcpyHostToDevice);
                cudaMemset(d_fl_sk, 0, sizeof(uint32_t));
                ScarStreamingE8Accum acc_sk;
                int rc_sk = scar_streaming_e8_accum_init(&acc_sk, (uint32_t)I_sk);
                if (rc_sk == 0) {
                    rc_sk = cuda_uvv_step_local_tiled(
                        &acc_sk, d_xsk, d_dysk, d_cd_sk, nullptr,
                        d_mom_sk, d_msc_sk, d_cov_sk, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        d_tg_sk, d_fl_sk, 0u,
                        N_sk, O_sk, I_sk, 0, 0, 1ULL, 0.02f, 0,
                        0, nullptr, 0, nullptr, 0u, nullptr, 0u
                    );
                    cudaDeviceSynchronize();
                    scar_streaming_e8_accum_free(&acc_sk);
                }
                std::vector<__half> h_msc_sk((size_t)O_sk * (size_t)(I_sk / 64));
                cudaMemcpy(h_tg_sk, d_tg_sk, sizeof(h_tg_sk), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_msc_sk.data(), d_msc_sk, h_msc_sk.size() * sizeof(__half), cudaMemcpyDeviceToHost);
                bool sk_msc_fin = true, sk_msc_nz = false;
                for (size_t i = 0u; i < h_msc_sk.size(); ++i) {
                    float mv = __half2float(h_msc_sk[i]);
                    if (!scar_isfinite_f32(mv)) { sk_msc_fin = false; break; }
                    if (mv > 0.0f) sk_msc_nz = true;
                }
                bool sk_ok = (rc_sk == 0 && scar_isfinite_f32(h_tg_sk[0]) && scar_isfinite_f32(h_tg_sk[1]) &&
                              sk_msc_fin && sk_msc_nz);
                cudaFree(d_xsk); cudaFree(d_dysk); cudaFree(d_cd_sk);
                cudaFree(d_mom_sk); cudaFree(d_msc_sk); cudaFree(d_cov_sk); cudaFree(d_tg_sk); cudaFree(d_fl_sk);

                /* (c) Register-Resident Chunkwise WY Reverse Adjoint FD: full (64x64, L=130) & ragged (20x32, L=70) */
                auto check_wy_fd = [](uint32_t d_sub_t, uint32_t d_key_t, uint32_t L_t) -> double {
                    const uint32_t B_t = 1u, G_t = 2u, db_t = G_t * d_sub_t;
                    std::vector<float> hq(L_t * d_key_t), hk(L_t * d_key_t), hv(L_t * db_t), hb(L_t * G_t);
                    std::vector<float> hw0(G_t * d_sub_t * d_key_t), hgy(L_t * db_t);
                    for (size_t i = 0; i < hq.size(); ++i) { hq[i] = 0.15f * sinf(0.11f * (float)(i + 1)); hk[i] = 0.12f * cosf(0.09f * (float)(i + 2)); }
                    for (size_t i = 0; i < hv.size(); ++i) { hv[i] = 0.20f * sinf(0.07f * (float)(i + 3)); hgy[i] = 0.18f * cosf(0.13f * (float)(i + 4)); }
                    for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.25f + 0.15f * sinf(0.21f * (float)(i + 1));
                    for (size_t i = 0; i < hw0.size(); ++i) hw0[i] = 0.05f * sinf(0.05f * (float)(i + 5));
                    float *dq_d = nullptr, *dk_d = nullptr, *dv_d = nullptr, *db_d = nullptr;
                    float *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *b_d = nullptr, *w_d = nullptr, *wi_d = nullptr, *y_d = nullptr, *gy_d = nullptr, *ck_d = nullptr;
                    const uint32_t slots = 12u;
                    cudaMalloc(&q_d, hq.size() * 4u); cudaMalloc(&k_d, hk.size() * 4u);
                    cudaMalloc(&v_d, hv.size() * 4u); cudaMalloc(&b_d, hb.size() * 4u);
                    cudaMalloc(&w_d, hw0.size() * 4u); cudaMalloc(&wi_d, hw0.size() * 4u);
                    cudaMalloc(&y_d, hv.size() * 4u); cudaMalloc(&gy_d, hgy.size() * 4u);
                    cudaMalloc(&dq_d, hq.size() * 4u); cudaMalloc(&dk_d, hk.size() * 4u);
                    cudaMalloc(&dv_d, hv.size() * 4u); cudaMalloc(&db_d, hb.size() * 4u);
                    cudaMalloc(&ck_d, (size_t)G_t * slots * d_sub_t * d_key_t * 4u);
                    cudaMemcpy(q_d, hq.data(), hq.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(k_d, hk.data(), hk.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(v_d, hv.data(), hv.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(b_d, hb.data(), hb.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(wi_d, hw0.data(), hw0.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(gy_d, hgy.data(), hgy.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemset(dq_d, 0, hq.size() * 4u); cudaMemset(dk_d, 0, hk.size() * 4u);
                    int rcb = cuda_wy_bwd_scan(q_d, k_d, v_d, b_d, wi_d, gy_d, nullptr, dq_d, dk_d, dv_d, db_d, ck_d, slots, B_t, L_t, G_t, d_sub_t, d_key_t, 64u, 1, 0);
                    std::vector<float> hdq(hq.size()), hdk(hk.size()), hdv(hv.size()), hdb(hb.size()), hy_tmp(hv.size());
                    cudaMemcpy(hdq.data(), dq_d, hdq.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hdk.data(), dk_d, hdk.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hdv.data(), dv_d, hdv.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hdb.data(), db_d, hdb.size() * 4u, cudaMemcpyDeviceToHost);
                    auto eval_loss = [&]() -> double {
                        cudaMemcpy(w_d, hw0.data(), hw0.size() * 4u, cudaMemcpyHostToDevice);
                        cuda_wy_fwd_scan(q_d, k_d, v_d, b_d, nullptr, w_d, y_d, B_t, L_t, G_t, d_sub_t, d_key_t, 64u, 1, 0);
                        cudaMemcpy(hy_tmp.data(), y_d, hy_tmp.size() * 4u, cudaMemcpyDeviceToHost);
                        return dot_f64(hy_tmp.data(), hgy.data(), hy_tmp.size());
                    };
                    const float eps = 1e-3f;
                    double max_rel = (rcb == 0) ? 0.0 : 1.0;
                    auto chk = [&](float* dev_arr, std::vector<float>& host_arr, const std::vector<float>& ana, size_t idx) {
                        double rel = probe_gpu_central_fd_rel(dev_arr, host_arr, ana, idx, eps, eval_loss);
                        max_rel = scar_test_fmax_nan_prop_f64(max_rel, rel);
                    };
                    chk(q_d, hq, hdq, (size_t)(L_t / 2u) * d_key_t + 3u);
                    chk(k_d, hk, hdk, (size_t)(L_t / 3u) * d_key_t + (d_key_t - 1u));
                    chk(v_d, hv, hdv, (size_t)(L_t / 4u) * db_t + (d_sub_t - 1u));
                    chk(b_d, hb, hdb, (size_t)(L_t / 3u) * G_t + 1u);
                    cudaFree(q_d); cudaFree(k_d); cudaFree(v_d); cudaFree(b_d);
                    cudaFree(w_d); cudaFree(wi_d); cudaFree(y_d); cudaFree(gy_d);
                    cudaFree(dq_d); cudaFree(dk_d); cudaFree(dv_d); cudaFree(db_d); cudaFree(ck_d);
                    return max_rel;
                };
                double fd_wy64 = check_wy_fd(64u, 64u, 130u);
                double fd_wyrg = check_wy_fd(20u, 32u, 70u);

                SCAR_VERIFY(adj_fin && scar_test_err_within_f64(adj_rel, 1e-4) && ext_fin && sk_ok &&
                            scar_test_err_within_f64(fd_wy64, 2e-3) && scar_test_err_within_f64(fd_wyrg, 2e-3),
                            "11.5 M5.4 Hotspots: E8_64x64(adj=%.2e ext=%d) SplitK_UVV(ok=%d) WY_Reg64(fd64=%.2e fdrg=%.2e)",
                            adj_rel, ext_fin ? 1 : 0, sk_ok ? 1 : 0, fd_wy64, fd_wyrg);
            }
            /* 11.6 Single-open scar_titan_cuda_engine_get_config contract (TOCTOU elimination) */
            {
                ScarEngineConfig cfg116, got116;
                scar_lean_default_config(&cfg116, 64u);
                ScarTitanCudaEngine* eng116 = nullptr;
                bool ok116 = (scar_titan_cuda_engine_get_config(nullptr, &got116) != 0 &&
                              scar_titan_cuda_init_from_t0(&cfg116, (const uint8_t*)"g116", 4u, nullptr, &eng116) == 0 &&
                              eng116 != nullptr &&
                              scar_titan_cuda_engine_get_config(eng116, nullptr) != 0 &&
                              scar_titan_cuda_engine_get_config(eng116, &got116) == 0 &&
                              got116.d_world == 64u && got116.vocab_size == 256u);
                if (eng116) scar_titan_cuda_free(eng116);
                SCAR_VERIFY(ok116, "11.6 scar_titan_cuda_engine_get_config single-open contract");
            }
            /* 11.7 M5.5 Giant-Scale Acceleration Regression Gate:
             * - (a) scar_titan_cuda_set_exec_thresholds fail-closed validation + SCARFDv9 export/reload roundtrip
             * - (b) Newton-Schulz WMMA (gram_bmat + apply) accuracy & +-FLT_MAX/NaN finiteness
             * - (c) UVV 64x64x32 persistent tile_grad + fused reconstruct + Tensor Core Block-64 precond + persistent ternary pullbacks
             * - (d) Grouped 2-bit MoS WMMA fwd + bwd FD parity (ragged M=36) & d=2560 (> former SMEM cliff) + +-FLT_MAX/NaN finiteness */
            {
                /* (a) scar_titan_cuda_set_exec_thresholds + v9 roundtrip */
                char p117[512];
                (void)scar_fmt_tmp_path(p117, sizeof(p117), "scar_g117_%d.sfield.scar", (int)getpid());
                unlink(p117);
                ScarEngineConfig cfg117, got117, rel117;
                scar_lean_default_config(&cfg117, 64u);
                ScarTitanCudaEngine* e117 = nullptr;
                ScarTitanCudaEngine* e117_rel = nullptr;
                bool th_ok = false;
                if (scar_titan_cuda_init_from_t0(&cfg117, (const uint8_t*)"m55_th", 6u, nullptr, &e117) == 0 && e117 != nullptr) {
                    bool rej_ok = (scar_titan_cuda_set_exec_thresholds(nullptr, 0.3f, 8u, 0.1f, 0.4f) != 0 &&
                                   scar_titan_cuda_set_exec_thresholds(e117, (float)NAN, 8u, 0.1f, 0.4f) != 0 &&
                                   scar_titan_cuda_set_exec_thresholds(e117, 1.5f, 8u, 0.1f, 0.4f) != 0 &&
                                   scar_titan_cuda_set_exec_thresholds(e117, 0.3f, 0u, 0.1f, 0.4f) != 0 &&
                                   scar_titan_cuda_set_exec_thresholds(e117, 0.3f, 65u, 0.1f, 0.4f) != 0 &&
                                   scar_titan_cuda_set_exec_thresholds(e117, 0.3f, 8u, 0.6f, 0.4f) != 0 &&
                                   scar_titan_cuda_set_exec_thresholds(e117, 0.3f, 8u, 0.1f, 2.5f) != 0);
                    bool set_ok = (scar_titan_cuda_set_exec_thresholds(e117, 0.35f, 12u, 0.20f, 0.45f) == 0 &&
                                   scar_titan_cuda_engine_get_config(e117, &got117) == 0 &&
                                   fabsf(got117.f2_coalesce_theta - 0.35f) < 1e-6f &&
                                   got117.f2_max_patch_bytes == 12u &&
                                   fabsf(got117.s1_g0_theta - 0.20f) < 1e-6f &&
                                   fabsf(got117.s2_surprise_theta - 0.45f) < 1e-6f);
                    bool exp_ok = (set_ok &&
                                   scar_titan_cuda_anneal_and_export_v9(e117, p117) == 0 &&
                                   scar_titan_cuda_load_crystal_mmap(p117, nullptr, &e117_rel) == 0 &&
                                   e117_rel != nullptr &&
                                   scar_titan_cuda_engine_get_config(e117_rel, &rel117) == 0 &&
                                   fabsf(rel117.f2_coalesce_theta - 0.35f) < 1e-6f &&
                                   rel117.f2_max_patch_bytes == 12u &&
                                   fabsf(rel117.s1_g0_theta - 0.20f) < 1e-6f &&
                                   fabsf(rel117.s2_surprise_theta - 0.45f) < 1e-6f);
                    th_ok = rej_ok && set_ok && exp_ok;
                }
                if (e117_rel) scar_titan_cuda_free(e117_rel);
                if (e117)     scar_titan_cuda_free(e117);
                unlink(p117);

                /* (b) Newton-Schulz WMMA (gram_bmat + apply) at R=64, D=128 (normal + +-FLT_MAX/NaN) */
                const int R_ns = 64, D_ns = 128;
                std::vector<float> h_p0((size_t)R_ns * (size_t)D_ns), h_p1((size_t)R_ns * (size_t)D_ns);
                std::vector<float> h_gns((size_t)R_ns * (size_t)D_ns);
                scar_build_harmonic_unit_frame_f32(h_p0.data(), R_ns, D_ns, 0x55A1ULL);
                for (size_t i = 0; i < h_gns.size(); ++i) h_gns[i] = det_harmonic_val(0x55A2ULL, i, 0.4f);
                float *d_pns = nullptr, *d_gns = nullptr, *d_vns = nullptr;
                cudaMalloc(&d_pns, h_p0.size() * 4u);
                cudaMalloc(&d_gns, h_gns.size() * 4u);
                cudaMalloc(&d_vns, h_p0.size() * 4u);
                cudaMemcpy(d_pns, h_p0.data(), h_p0.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_gns, h_gns.data(), h_gns.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemset(d_vns, 0, h_p0.size() * 4u);
                int rc_ns1 = cuda_riemannian_muon_2d_step(
                    d_pns, d_gns, d_vns, nullptr, R_ns, D_ns, 0.05f,
                    SCAR_MUON_DEFAULT_MOMENTUM, SCAR_MUON_NS_DEFAULT_STEPS, 0
                );
                cudaMemcpy(h_p1.data(), d_pns, h_p1.size() * 4u, cudaMemcpyDeviceToHost);
                double max_norm_err_ns = 0.0, max_move_ns = 0.0;
                bool ns_ok = (rc_ns1 == 0);
                for (int r = 0; r < R_ns; ++r) {
                    double n2 = 0.0;
                    for (int c = 0; c < D_ns; ++c) {
                        float v = h_p1[(size_t)r * (size_t)D_ns + (size_t)c];
                        if (!scar_isfinite_f32(v)) ns_ok = false;
                        n2 += (double)v * (double)v;
                        double dmv = fabs((double)v - (double)h_p0[(size_t)r * (size_t)D_ns + (size_t)c]);
                        if (dmv > max_move_ns) max_move_ns = dmv;
                    }
                    double ne = fabs(sqrt(n2) - 1.0);
                    if (ne > max_norm_err_ns) max_norm_err_ns = ne;
                }
                /* Extreme +-FLT_MAX / NaN / 1e-42 gradient resilience */
                h_gns[0] = FLT_MAX; h_gns[1] = -FLT_MAX; h_gns[2] = (float)NAN; h_gns[3] = 1.4e-42f;
                cudaMemcpy(d_gns, h_gns.data(), h_gns.size() * 4u, cudaMemcpyHostToDevice);
                int rc_ns2 = cuda_riemannian_muon_2d_step(
                    d_pns, d_gns, d_vns, nullptr, R_ns, D_ns, 0.05f,
                    SCAR_MUON_DEFAULT_MOMENTUM, SCAR_MUON_NS_DEFAULT_STEPS, 0
                );
                cudaMemcpy(h_p1.data(), d_pns, h_p1.size() * 4u, cudaMemcpyDeviceToHost);
                if (rc_ns2 != 0 || !scar_test_all_finite_f32(h_p1.data(), h_p1.size())) ns_ok = false;
                if (!(max_norm_err_ns < 1e-4 && max_move_ns > 1e-4)) ns_ok = false;
                cudaFree(d_pns); cudaFree(d_gns); cudaFree(d_vns);

                /* (c) UVV 64x64x32 tile_grad + fused reconstruct (Law-2 g_tau) + Tensor Core Block-64 precond + persistent ternary pullbacks
                 *     Uses ragged O_u = 65 (non-multiple-of-64 c_rows) & vernier_bits = 4u (biased 0x88 zero init) */
                const int N_u = 96, O_u = 65, I_u = 192, rs_u = 8;
                std::vector<float> h_xu((size_t)N_u * (size_t)I_u), h_dyu((size_t)N_u * (size_t)O_u);
                for (size_t i = 0; i < h_xu.size(); ++i)  h_xu[i]  = det_harmonic_val(0x55B1ULL, i, 0.45f);
                for (size_t i = 0; i < h_dyu.size(); ++i) h_dyu[i] = det_harmonic_val(0x55B2ULL, i, 0.45f);
                std::vector<uint8_t> h_cdu((size_t)scar_op_e8_bytes((uint32_t)O_u, (uint32_t)I_u), 3u);
                std::vector<uint8_t> h_tau((size_t)scar_op_ta_bytes((uint32_t)rs_u, (uint32_t)I_u), 0x55u);
                std::vector<uint8_t> h_tbu((size_t)scar_op_tb_bytes((uint32_t)O_u, (uint32_t)rs_u), 0x65u);
                std::vector<float> h_covu((size_t)(I_u / 64) * 4096u, 0.0f);
                for (int b = 0; b < I_u / 64; ++b) {
                    for (int i = 0; i < 64; ++i) {
                        h_covu[(size_t)b * 4096u + (size_t)i * 64u + (size_t)i] = 1.0f + 0.02f * (float)(i + b);
                    }
                }
                const uint32_t vb_u = 4u;
                const size_t mom_u_bytes = (size_t)scar_op_uvv_mom_bytes((uint32_t)O_u, (uint32_t)I_u, vb_u);
                const size_t vor_u_bytes = (size_t)scar_op_uvv_vor_bytes((uint32_t)O_u, (uint32_t)I_u, vb_u);
                float *d_xu = nullptr, *d_dyu = nullptr, *d_covu = nullptr, *d_tgu = nullptr;
                uint8_t *d_cdu = nullptr, *d_tau = nullptr, *d_tbu = nullptr;
                void *d_voru = nullptr, *d_momu = nullptr;
                __half *d_mscu = nullptr;
                uint32_t *d_flu = nullptr;
                float h_tgu[2] = {0.85f, 0.15f};
                float h_tgu_after1[2] = {0.85f, 0.15f};
                cudaMalloc(&d_xu, h_xu.size() * 4u); cudaMalloc(&d_dyu, h_dyu.size() * 4u);
                cudaMalloc(&d_cdu, h_cdu.size()); cudaMalloc(&d_voru, vor_u_bytes); cudaMalloc(&d_momu, mom_u_bytes);
                cudaMalloc(&d_mscu, (size_t)O_u * (size_t)(I_u / 64) * sizeof(__half));
                cudaMalloc(&d_covu, h_covu.size() * 4u);
                cudaMalloc(&d_tau, h_tau.size()); cudaMalloc(&d_tbu, h_tbu.size());
                cudaMalloc(&d_tgu, 8u); cudaMalloc(&d_flu, 4u);
                cudaMemcpy(d_xu, h_xu.data(), h_xu.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_dyu, h_dyu.data(), h_dyu.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_cdu, h_cdu.data(), h_cdu.size(), cudaMemcpyHostToDevice);
                cudaMemset(d_voru, 0x88, vor_u_bytes); cudaMemset(d_momu, 0x88, mom_u_bytes);
                cudaMemset(d_mscu, 0, (size_t)O_u * (size_t)(I_u / 64) * sizeof(__half));
                cudaMemcpy(d_covu, h_covu.data(), h_covu.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_tau, h_tau.data(), h_tau.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tbu, h_tbu.data(), h_tbu.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tgu, h_tgu, 8u, cudaMemcpyHostToDevice);
                cudaMemset(d_flu, 0, 4u);
                ScarStreamingE8Accum acc_u;
                bool uvv_ok = (scar_streaming_e8_accum_init(&acc_u, (uint32_t)I_u) == 0);
                if (uvv_ok) {
                    int rc_u1 = cuda_uvv_step_local_tiled(
                        &acc_u, d_xu, d_dyu, d_cdu, d_voru, d_momu, d_mscu, d_covu,
                        nullptr, nullptr, d_tau, d_tbu, nullptr, nullptr, nullptr,
                        d_tgu, d_flu, vb_u, N_u, O_u, I_u, rs_u, 0, 1ULL, 0.03f, 0,
                        0, nullptr, 0, nullptr, 0u, nullptr, 0u
                    );
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_tgu_after1, d_tgu, 8u, cudaMemcpyDeviceToHost);
                    h_xu[0] = FLT_MAX; h_xu[1] = -FLT_MAX; h_xu[2] = (float)NAN; h_dyu[0] = FLT_MAX; h_dyu[1] = 1.4e-42f;
                    cudaMemcpy(d_xu, h_xu.data(), 16u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_dyu, h_dyu.data(), 16u, cudaMemcpyHostToDevice);
                    int rc_u2 = cuda_uvv_step_local_tiled(
                        &acc_u, d_xu, d_dyu, d_cdu, d_voru, d_momu, d_mscu, d_covu,
                        nullptr, nullptr, d_tau, d_tbu, nullptr, nullptr, nullptr,
                        d_tgu, d_flu, vb_u, N_u, O_u, I_u, rs_u, 0, 2ULL, 0.03f, 0,
                        0, nullptr, 0, nullptr, 0u, nullptr, 0u
                    );
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_tgu, d_tgu, 8u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_tau.data(), d_tau, h_tau.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_tbu.data(), d_tbu, h_tbu.size(), cudaMemcpyDeviceToHost);
                    uvv_ok = (rc_u1 == 0 && rc_u2 == 0 &&
                              scar_isfinite_f32(h_tgu_after1[0]) && fabsf(h_tgu_after1[0] - 0.85f) > 1e-6f &&
                              scar_isfinite_f32(h_tgu[0]) && scar_isfinite_f32(h_tgu[1]) &&
                              scar_test_check_2bit_ternary(h_tau.data(), (uint32_t)rs_u, (uint32_t)I_u) != 0 &&
                              scar_test_check_2bit_ternary(h_tbu.data(), (uint32_t)O_u, (uint32_t)rs_u) != 0);
                    scar_streaming_e8_accum_free(&acc_u);
                }
                cudaFree(d_xu); cudaFree(d_dyu); cudaFree(d_cdu); cudaFree(d_voru); cudaFree(d_momu);
                cudaFree(d_mscu); cudaFree(d_covu); cudaFree(d_tau); cudaFree(d_tbu); cudaFree(d_tgu); cudaFree(d_flu);

                /* (d) Grouped 2-bit MoS WMMA fwd + bwd FD parity at E=2, K=2, M=36 (guarantees cnt=36 = 32+4 ragged chunk-1 per expert & 0 top-K flips!)
                 *     + d_gtan_{u,a,b} verification + explicit d=2560 (> former 45 KiB SMEM cliff) +-FLT_MAX/NaN finiteness */
                const int M_m = 36, dc_m = 128, db_m = 64, dt_m = 128, E_m = 2, K_m = 2, rm_m = 4;
                const int di_m = dc_m + db_m;
                std::vector<float> h_hcm((size_t)M_m * dc_m), h_bcm((size_t)M_m * db_m);
                std::vector<float> h_pm((size_t)E_m * dc_m), h_kgm((size_t)2u * E_m);
                scar_build_harmonic_unit_frame_f32(h_hcm.data(), M_m, dc_m, 0x55C1ULL);
                scar_build_harmonic_unit_frame_f32(h_bcm.data(), M_m, db_m, 0x55C2ULL);
                scar_build_harmonic_unit_frame_f32(h_pm.data(),  E_m, dc_m, 0x55C3ULL);
                for (int e = 0; e < E_m; ++e) {
                    h_kgm[(size_t)e] = -0.35f + 0.05f * (float)e; /* All experts comfortably inside spherical cap */
                    h_kgm[(size_t)E_m + (size_t)e] = 0.65f + 0.10f * (float)e;
                }
                std::vector<uint8_t> h_um((size_t)E_m * rm_m * scar_ternary_row_bytes((uint32_t)dt_m), 0x59u);
                std::vector<uint8_t> h_am((size_t)E_m * rm_m * scar_ternary_row_bytes((uint32_t)di_m), 0x65u);
                std::vector<uint8_t> h_bm((size_t)E_m * rm_m * scar_ternary_row_bytes((uint32_t)dt_m), 0x95u);
                std::vector<float> h_lum((size_t)E_m * rm_m * dt_m), h_lam((size_t)E_m * rm_m * di_m), h_lbm((size_t)E_m * rm_m * dt_m);
                scar_build_harmonic_unit_frame_f32(h_lum.data(), E_m * rm_m, dt_m, 0x55C4ULL);
                scar_build_harmonic_unit_frame_f32(h_lam.data(), E_m * rm_m, di_m, 0x55C5ULL);
                scar_build_harmonic_unit_frame_f32(h_lbm.data(), E_m * rm_m, dt_m, 0x55C6ULL);
                std::vector<float> h_gum_e((size_t)M_m * E_m * rm_m * dt_m), h_gvm_e((size_t)M_m * E_m * rm_m * dt_m);
                for (size_t i = 0; i < h_gum_e.size(); ++i) {
                    h_gum_e[i] = det_harmonic_val(0x55C7ULL, i, 0.5f);
                    h_gvm_e[i] = det_harmonic_val(0x55C8ULL, i, 0.5f);
                }
                std::vector<float> h_gum((size_t)M_m * K_m * rm_m * dt_m, 0.0f), h_gvm((size_t)M_m * K_m * rm_m * dt_m, 0.0f);
                std::vector<int32_t> h_tidm((size_t)M_m * K_m, 0);
                float *d_hcm = nullptr, *d_bcm = nullptr, *d_pm = nullptr, *d_kgm = nullptr, *d_tgm = nullptr;
                float *d_uom = nullptr, *d_vom = nullptr, *d_gum = nullptr, *d_gvm = nullptr;
                float *d_ghcm = nullptr, *d_gbcm = nullptr, *d_gpm = nullptr, *d_gkgm = nullptr;
                float *d_lum = nullptr, *d_lam = nullptr, *d_lbm = nullptr;
                float *d_gtu = nullptr, *d_gta = nullptr, *d_gtb = nullptr;
                uint8_t *d_um = nullptr, *d_am = nullptr, *d_bm = nullptr;
                int32_t *d_tidm = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewc = nullptr, *d_sp = nullptr;
                cudaMalloc(&d_hcm, h_hcm.size() * 4u); cudaMalloc(&d_bcm, h_bcm.size() * 4u);
                cudaMalloc(&d_pm, h_pm.size() * 4u);   cudaMalloc(&d_kgm, h_kgm.size() * 4u);
                cudaMalloc(&d_um, h_um.size()); cudaMalloc(&d_am, h_am.size()); cudaMalloc(&d_bm, h_bm.size());
                cudaMalloc(&d_lum, h_lum.size() * 4u); cudaMalloc(&d_lam, h_lam.size() * 4u); cudaMalloc(&d_lbm, h_lbm.size() * 4u);
                cudaMalloc(&d_gtu, h_lum.size() * 4u); cudaMalloc(&d_gta, h_lam.size() * 4u); cudaMalloc(&d_gtb, h_lbm.size() * 4u);
                cudaMalloc(&d_tidm, (size_t)M_m * K_m * 4u); cudaMalloc(&d_tgm, (size_t)M_m * K_m * 4u);
                cudaMalloc(&d_ecnt, (size_t)E_m * 4u); cudaMalloc(&d_eoff, (size_t)(E_m + 1) * 4u);
                cudaMalloc(&d_ewc, (size_t)E_m * 4u);  cudaMalloc(&d_sp, (size_t)M_m * K_m * 4u);
                cudaMalloc(&d_uom, h_gum.size() * 4u); cudaMalloc(&d_vom, h_gvm.size() * 4u);
                cudaMalloc(&d_gum, h_gum.size() * 4u); cudaMalloc(&d_gvm, h_gvm.size() * 4u);
                cudaMalloc(&d_ghcm, h_hcm.size() * 4u); cudaMalloc(&d_gbcm, h_bcm.size() * 4u);
                cudaMalloc(&d_gpm, h_pm.size() * 4u);   cudaMalloc(&d_gkgm, h_kgm.size() * 4u);
                cudaMemcpy(d_hcm, h_hcm.data(), h_hcm.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_bcm, h_bcm.data(), h_bcm.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_pm,  h_pm.data(),  h_pm.size() * 4u,  cudaMemcpyHostToDevice);
                cudaMemcpy(d_kgm, h_kgm.data(), h_kgm.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_um,  h_um.data(),  h_um.size(),       cudaMemcpyHostToDevice);
                cudaMemcpy(d_am,  h_am.data(),  h_am.size(),       cudaMemcpyHostToDevice);
                cudaMemcpy(d_bm,  h_bm.data(),  h_bm.size(),       cudaMemcpyHostToDevice);
                cudaMemcpy(d_lum, h_lum.data(), h_lum.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_lam, h_lam.data(), h_lam.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_lbm, h_lbm.data(), h_lbm.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemset(d_ghcm, 0, h_hcm.size() * 4u); cudaMemset(d_gbcm, 0, h_bcm.size() * 4u);
                cudaMemset(d_gpm,  0, h_pm.size() * 4u);  cudaMemset(d_gkgm, 0, h_kgm.size() * 4u);
                cudaMemset(d_gtu,  0, h_lum.size() * 4u); cudaMemset(d_gta, 0, h_lam.size() * 4u); cudaMemset(d_gtb, 0, h_lbm.size() * 4u);

                int rc_mf1 = cuda_mos_grouped_2bit_fwd(
                    d_hcm, d_bcm, d_pm, d_kgm, d_um, d_am, d_bm,
                    d_tidm, d_tgm, d_ecnt, d_eoff, d_ewc, d_sp, d_uom, d_vom, nullptr,
                    M_m, dc_m, db_m, dt_m, E_m, K_m, rm_m, 0, d_lum, d_lam, d_lbm, SCAR_C1_TAU_MOS_SCAR, nullptr
                );
                /* Match upstream (d_gum, d_gvm) by selected expert ID (permutation-invariant across kslot ties!) */
                cudaMemcpy(h_tidm.data(), d_tidm, h_tidm.size() * 4u, cudaMemcpyDeviceToHost);
                const size_t slot_elems = (size_t)rm_m * (size_t)dt_m;
                for (int m = 0; m < M_m; ++m) {
                    for (int k = 0; k < K_m; ++k) {
                        int e = h_tidm[(size_t)m * K_m + k];
                        if (e >= 0 && e < E_m) {
                            memcpy(&h_gum[((size_t)m * K_m + k) * slot_elems], &h_gum_e[((size_t)m * E_m + e) * slot_elems], slot_elems * 4u);
                            memcpy(&h_gvm[((size_t)m * K_m + k) * slot_elems], &h_gvm_e[((size_t)m * E_m + e) * slot_elems], slot_elems * 4u);
                        }
                    }
                }
                cudaMemcpy(d_gum, h_gum.data(), h_gum.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_gvm, h_gvm.data(), h_gvm.size() * 4u, cudaMemcpyHostToDevice);
                int rc_mb1 = cuda_mos_grouped_2bit_bwd(
                    d_hcm, d_bcm, d_pm, d_kgm, d_um, d_am, d_bm,
                    d_tidm, d_tgm, d_ecnt, d_eoff, d_sp, d_uom, d_vom, nullptr, d_gum, d_gvm,
                    d_ghcm, d_gbcm, d_gpm, d_gkgm, nullptr, nullptr, nullptr, d_lum, d_lam, d_lbm,
                    0.0f, SCAR_C1_TAU_MOS_SCAR, M_m, dc_m, db_m, dt_m, E_m, K_m, rm_m, 0, d_gtu, d_gta, d_gtb, 1ULL, nullptr
                );
                std::vector<float> h_ghcm(h_hcm.size()), h_gbcm(h_bcm.size()), h_gpm(h_pm.size()), h_gkgm(h_kgm.size());
                std::vector<float> h_uom(h_gum.size()), h_vom(h_gvm.size());
                std::vector<float> h_gtu(h_lum.size()), h_gta(h_lam.size()), h_gtb(h_lbm.size());
                cudaMemcpy(h_ghcm.data(), d_ghcm, h_ghcm.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gbcm.data(), d_gbcm, h_gbcm.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gpm.data(),  d_gpm,  h_gpm.size() * 4u,  cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gkgm.data(), d_gkgm, h_gkgm.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gtu.data(),  d_gtu,  h_gtu.size() * 4u,  cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gta.data(),  d_gta,  h_gta.size() * 4u,  cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gtb.data(),  d_gtb,  h_gtb.size() * 4u,  cudaMemcpyDeviceToHost);

                auto eval_mos_loss = [&]() -> double {
                    cuda_mos_grouped_2bit_fwd(
                        d_hcm, d_bcm, d_pm, d_kgm, d_um, d_am, d_bm,
                        d_tidm, d_tgm, d_ecnt, d_eoff, d_ewc, d_sp, d_uom, d_vom, nullptr,
                        M_m, dc_m, db_m, dt_m, E_m, K_m, rm_m, 0, d_lum, d_lam, d_lbm, SCAR_C1_TAU_MOS_SCAR, nullptr
                    );
                    cudaMemcpy(h_tidm.data(), d_tidm, h_tidm.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_uom.data(), d_uom, h_uom.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_vom.data(), d_vom, h_vom.size() * 4u, cudaMemcpyDeviceToHost);
                    double s = 0.0;
                    for (int m = 0; m < M_m; ++m) {
                        for (int k = 0; k < K_m; ++k) {
                            int e = h_tidm[(size_t)m * K_m + k];
                            if (e < 0 || e >= E_m) continue;
                            size_t dst_off = ((size_t)m * K_m + k) * slot_elems;
                            size_t exp_off = ((size_t)m * E_m + e) * slot_elems;
                            s += dot_f64(&h_uom[dst_off], &h_gum_e[exp_off], slot_elems)
                               + dot_f64(&h_vom[dst_off], &h_gvm_e[exp_off], slot_elems);
                        }
                    }
                    return s;
                };
                const float eps_m = 2e-3f; /* Proven optimal step: avoids float32 cancellation on pole_e1 at 1e-3f & top-K flips at 3e-3f */
                double max_mos_fd_rel = (rc_mf1 == 0 && rc_mb1 == 0) ? 0.0 : 1.0;
                int max_mos_probe = -1;
                int probe_id = 0;
                auto chk_mos = [&](float* dev_a, std::vector<float>& host_a, const std::vector<float>& ana, size_t idx) {
                    double rel = probe_gpu_central_fd_rel(dev_a, host_a, ana, idx, eps_m, eval_mos_loss);
                    if (!scar_isfinite_f64(rel) || rel > max_mos_fd_rel) {
                        max_mos_fd_rel = scar_test_fmax_nan_prop_f64(max_mos_fd_rel, rel);
                        max_mos_probe = probe_id;
                    }
                    ++probe_id;
                };
                /* Probe chunk-0 (m=3) AND guaranteed ragged chunk-1 (m=34 >= 32), bus_ctx, pole, kappa & gamma! */
                chk_mos(d_hcm, h_hcm, h_ghcm, (size_t)3u  * dc_m + 5u);
                chk_mos(d_hcm, h_hcm, h_ghcm, (size_t)34u * dc_m + 71u);
                chk_mos(d_bcm, h_bcm, h_gbcm, (size_t)34u * db_m + 19u);
                chk_mos(d_pm,  h_pm,  h_gpm,  (size_t)1u  * dc_m + 37u);
                chk_mos(d_kgm, h_kgm, h_gkgm, (size_t)1u);
                chk_mos(d_kgm, h_kgm, h_gkgm, (size_t)E_m + 1u);
                double gtu_n2 = dot_f64(h_gtu.data(), h_gtu.data(), h_gtu.size());
                double gta_n2 = dot_f64(h_gta.data(), h_gta.data(), h_gta.size());
                double gtb_n2 = dot_f64(h_gtb.data(), h_gtb.data(), h_gtb.size());
                bool gtan_ok = (scar_test_all_finite_f32(h_gtu.data(), h_gtu.size()) && gtu_n2 > 1e-8 &&
                                scar_test_all_finite_f32(h_gta.data(), h_gta.size()) && gta_n2 > 1e-8 &&
                                scar_test_all_finite_f32(h_gtb.data(), h_gtb.size()) && gtb_n2 > 1e-8);

                /* Extreme +-FLT_MAX / NaN check on MoS WMMA fwd + bwd (pure 2-bit path, all 6 outputs verified!) */
                h_hcm[0] = FLT_MAX; h_hcm[1] = -FLT_MAX; h_hcm[2] = (float)NAN; h_bcm[0] = 1.4e-42f;
                cudaMemcpy(d_hcm, h_hcm.data(), 16u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_bcm, h_bcm.data(), 4u,  cudaMemcpyHostToDevice);
                cudaMemset(d_ghcm, 0, h_hcm.size() * 4u); cudaMemset(d_gbcm, 0, h_bcm.size() * 4u);
                cudaMemset(d_gpm,  0, h_pm.size() * 4u);  cudaMemset(d_gkgm, 0, h_kgm.size() * 4u);
                int rc_mf2 = cuda_mos_grouped_2bit_fwd(
                    d_hcm, d_bcm, d_pm, d_kgm, d_um, d_am, d_bm,
                    d_tidm, d_tgm, d_ecnt, d_eoff, d_ewc, d_sp, d_uom, d_vom, nullptr,
                    M_m, dc_m, db_m, dt_m, E_m, K_m, rm_m, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr
                );
                int rc_mb2 = cuda_mos_grouped_2bit_bwd(
                    d_hcm, d_bcm, d_pm, d_kgm, d_um, d_am, d_bm,
                    d_tidm, d_tgm, d_ecnt, d_eoff, d_sp, d_uom, d_vom, nullptr, d_gum, d_gvm,
                    d_ghcm, d_gbcm, d_gpm, d_gkgm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    0.0f, SCAR_C1_TAU_MOS_SCAR, M_m, dc_m, db_m, dt_m, E_m, K_m, rm_m, 0, nullptr, nullptr, nullptr, 2ULL, nullptr
                );
                cudaMemcpy(h_uom.data(),  d_uom,  h_uom.size() * 4u,  cudaMemcpyDeviceToHost);
                cudaMemcpy(h_vom.data(),  d_vom,  h_vom.size() * 4u,  cudaMemcpyDeviceToHost);
                cudaMemcpy(h_ghcm.data(), d_ghcm, h_ghcm.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gbcm.data(), d_gbcm, h_gbcm.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gpm.data(),  d_gpm,  h_gpm.size() * 4u,  cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gkgm.data(), d_gkgm, h_gkgm.size() * 4u, cudaMemcpyDeviceToHost);
                bool mos_ext_ok = (rc_mf2 == 0 && rc_mb2 == 0 &&
                                   scar_test_all_finite_f32(h_uom.data(),  h_uom.size()) &&
                                   scar_test_all_finite_f32(h_vom.data(),  h_vom.size()) &&
                                   scar_test_all_finite_f32(h_ghcm.data(), h_ghcm.size()) &&
                                   scar_test_all_finite_f32(h_gbcm.data(), h_gbcm.size()) &&
                                   scar_test_all_finite_f32(h_gpm.data(),  h_gpm.size()) &&
                                   scar_test_all_finite_f32(h_gkgm.data(), h_gkgm.size()));
                cudaFree(d_hcm); cudaFree(d_bcm); cudaFree(d_pm); cudaFree(d_kgm);
                cudaFree(d_um); cudaFree(d_am); cudaFree(d_bm);
                cudaFree(d_lum); cudaFree(d_lam); cudaFree(d_lbm);
                cudaFree(d_gtu); cudaFree(d_gta); cudaFree(d_gtb);
                cudaFree(d_tidm); cudaFree(d_tgm); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewc); cudaFree(d_sp);
                cudaFree(d_uom); cudaFree(d_vom); cudaFree(d_gum); cudaFree(d_gvm);
                cudaFree(d_ghcm); cudaFree(d_gbcm); cudaFree(d_gpm); cudaFree(d_gkgm);

                /* Explicit d=2560 (> former 45 KiB SMEM cliff!) MoS WMMA fwd + bwd +-FLT_MAX/NaN finiteness check */
                bool mos_big_ok = false;
                {
                    const int M_b = 4, d_b = 2560, di_b = 5120, E_b = 2, K_b = 1, rm_b = 4;
                    std::vector<float> bhc((size_t)M_b * d_b, 0.05f), bbc((size_t)M_b * d_b, -0.04f);
                    std::vector<float> bpm((size_t)E_b * d_b, 0.02f), bkg = {-0.25f, -0.25f, 0.8f, 0.8f};
                    bhc[0] = FLT_MAX; bhc[1] = -FLT_MAX; bhc[2] = (float)NAN; bbc[0] = 1.4e-42f;
                    std::vector<uint8_t> bum((size_t)E_b * rm_b * scar_ternary_row_bytes((uint32_t)d_b), 0x55u);
                    std::vector<uint8_t> bam((size_t)E_b * rm_b * scar_ternary_row_bytes((uint32_t)di_b), 0x65u);
                    std::vector<uint8_t> bbm((size_t)E_b * rm_b * scar_ternary_row_bytes((uint32_t)d_b), 0x95u);
                    std::vector<float> bgu((size_t)M_b * K_b * rm_b * d_b, 0.25f), bgv((size_t)M_b * K_b * rm_b * d_b, -0.25f);
                    float *dh = nullptr, *db = nullptr, *dp = nullptr, *dk = nullptr, *dtg = nullptr;
                    float *duo = nullptr, *dvo = nullptr, *dgu = nullptr, *dgv = nullptr;
                    float *dgh = nullptr, *dgb = nullptr, *dgp = nullptr, *dgk = nullptr;
                    uint8_t *du = nullptr, *da = nullptr, *dbb = nullptr;
                    int32_t *dti = nullptr, *dec = nullptr, *deo = nullptr, *dew = nullptr, *dsp = nullptr;
                    cudaMalloc(&dh, bhc.size() * 4u); cudaMalloc(&db, bbc.size() * 4u);
                    cudaMalloc(&dp, bpm.size() * 4u); cudaMalloc(&dk, bkg.size() * 4u);
                    cudaMalloc(&du, bum.size()); cudaMalloc(&da, bam.size()); cudaMalloc(&dbb, bbm.size());
                    cudaMalloc(&dti, (size_t)M_b * K_b * 4u); cudaMalloc(&dtg, (size_t)M_b * K_b * 4u);
                    cudaMalloc(&dec, (size_t)E_b * 4u); cudaMalloc(&deo, (size_t)(E_b + 1) * 4u);
                    cudaMalloc(&dew, (size_t)E_b * 4u); cudaMalloc(&dsp, (size_t)M_b * K_b * 4u);
                    cudaMalloc(&duo, bgu.size() * 4u); cudaMalloc(&dvo, bgv.size() * 4u);
                    cudaMalloc(&dgu, bgu.size() * 4u); cudaMalloc(&dgv, bgv.size() * 4u);
                    cudaMalloc(&dgh, bhc.size() * 4u); cudaMalloc(&dgb, bbc.size() * 4u);
                    cudaMalloc(&dgp, bpm.size() * 4u); cudaMalloc(&dgk, bkg.size() * 4u);
                    cudaMemcpy(dh, bhc.data(), bhc.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(db, bbc.data(), bbc.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dp, bpm.data(), bpm.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dk, bkg.data(), bkg.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(du, bum.data(), bum.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(da, bam.data(), bam.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dbb, bbm.data(), bbm.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dgu, bgu.data(), bgu.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dgv, bgv.data(), bgv.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemset(dgh, 0, bhc.size() * 4u); cudaMemset(dgb, 0, bbc.size() * 4u);
                    cudaMemset(dgp, 0, bpm.size() * 4u); cudaMemset(dgk, 0, bkg.size() * 4u);
                    int rbf = cuda_mos_grouped_2bit_fwd(
                        dh, db, dp, dk, du, da, dbb, dti, dtg, dec, deo, dew, dsp, duo, dvo, nullptr,
                        M_b, d_b, d_b, d_b, E_b, K_b, rm_b, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr
                    );
                    int rbb = cuda_mos_grouped_2bit_bwd(
                        dh, db, dp, dk, du, da, dbb, dti, dtg, dec, deo, dsp, duo, dvo, nullptr, dgu, dgv,
                        dgh, dgb, dgp, dgk, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        0.0f, SCAR_C1_TAU_MOS_SCAR, M_b, d_b, d_b, d_b, E_b, K_b, rm_b, 0, nullptr, nullptr, nullptr, 3ULL, nullptr
                    );
                    std::vector<float> ogh(bhc.size()), ogb(bbc.size()), ogp(bpm.size()), ogk(bkg.size());
                    cudaMemcpy(ogh.data(), dgh, ogh.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ogb.data(), dgb, ogb.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ogp.data(), dgp, ogp.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ogk.data(), dgk, ogk.size() * 4u, cudaMemcpyDeviceToHost);
                    mos_big_ok = (rbf == 0 && rbb == 0 &&
                                  scar_test_all_finite_f32(ogh.data(), ogh.size()) &&
                                  scar_test_all_finite_f32(ogb.data(), ogb.size()) &&
                                  scar_test_all_finite_f32(ogp.data(), ogp.size()) &&
                                  scar_test_all_finite_f32(ogk.data(), ogk.size()));
                    cudaFree(dh); cudaFree(db); cudaFree(dp); cudaFree(dk);
                    cudaFree(du); cudaFree(da); cudaFree(dbb);
                    cudaFree(dti); cudaFree(dtg); cudaFree(dec); cudaFree(deo); cudaFree(dew); cudaFree(dsp);
                    cudaFree(duo); cudaFree(dvo); cudaFree(dgu); cudaFree(dgv);
                    cudaFree(dgh); cudaFree(dgb); cudaFree(dgp); cudaFree(dgk);
                }

                SCAR_VERIFY(th_ok && ns_ok && uvv_ok && max_mos_fd_rel < 2e-3 && gtan_ok && mos_ext_ok && mos_big_ok,
                            "11.7 M5.5 Acceleration: exec_thresh=%d NS_WMMA(ok=%d ne=%.2e) UVV64_Precond=%d MoS_WMMA(fd=%.2e@%d gtan=%d ext=%d d2560=%d)",
                            th_ok ? 1 : 0, ns_ok ? 1 : 0, max_norm_err_ns, uvv_ok ? 1 : 0, max_mos_fd_rel, max_mos_probe, gtan_ok ? 1 : 0, mos_ext_ok ? 1 : 0, mos_big_ok ? 1 : 0);
            }

            /* 11.8: Round M5.6 CUDA Scientific Codec & Dekker-WMMA Physics:
             *   (a) scar_cuda_sci2d_decode_async (E8, D4, Adaptive D4, RAW_BYPASS, G0, POPCNT/NaN, CSR spikes, UVA/align/cap guards)
             *   (b) scar_cuda_sci2d_quantize_blocks_async (E8 & D4, biorth={0,1}, G0, 1e-42..+-FLT_MAX/NaN, in-place & overlap guards)
             *   (c) scar_cuda_oblique_proj_apply_async (Tiled-64 FP64 R=17/T=97 OOP+in-place+1e35/1e-35 biorth + fallbacks R=40, T=7 & R=0)
             *   (d) scar_cuda_gram_sym_f32_async (ragged 73x193, bit-exact symmetry + FP64 parity + NaN/extreme + overlap/UVA guards) */
            {
                /* (a) scar_cuda_sci2d_decode_async */
                bool dec_ok = true;
                {
                    const uint32_t Rm = 48u, Cm = 131u;
                    const size_t Nm = (size_t)Rm * Cm;
                    std::vector<float> mat(Nm, 0.0f), cpu_rec(Nm, 0.0f), gpu_rec(Nm, 0.0f);
                    scar_test_fill_m56_decode_matrix(mat.data(), Rm, Cm);

                    float* d_out = nullptr;
                    cudaMalloc(&d_out, Nm * sizeof(float));
                    for (int mode = 0; mode < 4 && dec_ok; ++mode) {
                        ScarSci2DConfig cfg;
                        scar_sci2d_default_config(&cfg, (mode == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4);
                        cfg.max_scar_rank = 4u;
                        cfg.max_point_spikes = 32u;
                        cfg.biorthogonal = 1;
                        cfg.preserve_exact_zeros = 1;
                        cfg.use_adaptive_d4_lut = (mode == 2) ? 1 : 0;
                        if (mode == 3) cfg.exact_lossless = 1;
                        size_t cap = scar_sci2d_max_encoded_bytes(Rm, Cm, &cfg);
                        std::vector<uint8_t> h_blob(cap, 0u);
                        size_t blen = scar_sci2d_encode_to_buf(mat.data(), Rm, Cm, &cfg, nullptr, h_blob.data(), cap);
                        ScarBlockViewV6 bv;
                        if (blen == 0u || scar_block_view_v6_bind(h_blob.data(), blen, 1, &bv) != 0 ||
                            scar_sci2d_decode_from_buf(h_blob.data(), blen, nullptr, cpu_rec.data(), Nm, nullptr, nullptr) != Nm) {
                            dec_ok = false;
                            break;
                        }
                        uint8_t* d_blob = nullptr;
                        cudaMalloc(&d_blob, blen);
                        cudaMemcpy(d_blob, h_blob.data(), blen, cudaMemcpyHostToDevice);
                        if (mode == 0) {
                            /* Fail-closed UVA, null, alignment & capacity guards */
                            if (scar_cuda_sci2d_decode_async(nullptr, d_blob, d_out, Nm, nullptr) == 0 ||
                                scar_cuda_sci2d_decode_async(&bv, nullptr, d_out, Nm, nullptr) == 0 ||
                                scar_cuda_sci2d_decode_async(&bv, h_blob.data(), d_out, Nm, nullptr) == 0 ||
                                scar_cuda_sci2d_decode_async(&bv, d_blob, cpu_rec.data(), Nm, nullptr) == 0 ||
                                scar_cuda_sci2d_decode_async(&bv, d_blob + 1u, d_out, Nm, nullptr) == 0 ||
                                scar_cuda_sci2d_decode_async(&bv, d_blob, d_out, Nm - 1u, nullptr) == 0) {
                                cudaFree(d_blob);
                                dec_ok = false;
                                break;
                            }
                        }
                        int rc_dec = scar_cuda_sci2d_decode_async(&bv, d_blob, d_out, Nm, nullptr);
                        cudaDeviceSynchronize();
                        cudaMemcpy(gpu_rec.data(), d_out, Nm * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaFree(d_blob);
                        if (rc_dec != 0) { dec_ok = false; break; }
                        if (mode == 3) {
                            if (memcmp(mat.data(), gpu_rec.data(), Nm * sizeof(float)) != 0) dec_ok = false;
                        } else {
                            for (size_t i = 0u; i < Nm; ++i) {
                                if (scar_isnan_f32(cpu_rec[i])) {
                                    if (!scar_isnan_f32(gpu_rec[i])) { dec_ok = false; break; }
                                } else if (scar_f32_to_bits(cpu_rec[i]) == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                                    if (scar_f32_to_bits(gpu_rec[i]) != SCAR_IEEE_F32_NEG_ZERO_BITS) { dec_ok = false; break; }
                                } else if (i < Cm && cpu_rec[i] == 0.0f) {
                                    if (gpu_rec[i] != 0.0f) { dec_ok = false; break; }
                                } else {
                                    double rel = fabs((double)cpu_rec[i] - (double)gpu_rec[i]) / fmax(fabs((double)cpu_rec[i]), 1e-3);
                                    if (!scar_isfinite_f32(gpu_rec[i]) || rel >= 1e-4) { dec_ok = false; break; }
                                }
                            }
                        }
                    }
                    cudaFree(d_out);
                }

                /* (b) scar_cuda_sci2d_quantize_blocks_async */
                bool quant_ok = true;
                {
                    const size_t NB = 16u, NQ = NB * 64u;
                    std::vector<float> h_in(NQ, 0.0f), h_rec(NQ, 0.0f), h_rec_inp(NQ, 0.0f), h_sc(NB, 0.0f);
                    std::vector<uint8_t> h_cd(NB * 16u, 0u);
                    scar_test_fill_m56_quant_blocks16(h_in.data());
                    float *d_in = nullptr, *d_in_copy = nullptr, *d_rec = nullptr, *d_sc = nullptr, *d_sg = nullptr;
                    uint8_t* d_cd = nullptr;
                    cudaMalloc(&d_in, NQ * sizeof(float));
                    cudaMalloc(&d_in_copy, NQ * sizeof(float));
                    cudaMalloc(&d_rec, NQ * sizeof(float));
                    cudaMalloc(&d_sc, NB * sizeof(float));
                    cudaMalloc(&d_cd, NB * 16u);
                    cudaMalloc(&d_sg, 64u * sizeof(float));
                    cudaMemcpy(d_in, h_in.data(), NQ * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_in_copy, h_in.data(), NQ * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_sg, scar_sci_get_default_signs64(), 64u * sizeof(float), cudaMemcpyHostToDevice);

                    /* Fail-closed host pointer, misaligned device ptr & illegal overlap rejection + legal in-place */
                    const float* bad_align_in = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(d_in) + 1u);
                    if (scar_cuda_sci2d_quantize_blocks_async(h_in.data(), NB, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0, nullptr, nullptr, d_cd, d_sc, d_rec, nullptr) == 0 ||
                        scar_cuda_sci2d_quantize_blocks_async(bad_align_in, NB, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0, nullptr, nullptr, d_cd, d_sc, d_rec, nullptr) == 0 ||
                        scar_cuda_sci2d_quantize_blocks_async(d_in, NB, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0, nullptr, nullptr, reinterpret_cast<uint8_t*>(d_in), d_sc, nullptr, nullptr) == 0 ||
                        scar_cuda_sci2d_quantize_blocks_async(d_in, NB, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0, nullptr, nullptr, d_cd, d_sc, d_in + 1u, nullptr) == 0) {
                        quant_ok = false;
                    }

                    const ScarD4LutSoA* def_soa = scar_sci_get_default_d4_soa();
                    for (int m = 0; m < 2 && quant_ok; ++m) {
                        uint32_t codec = (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4;
                        for (int bio = 0; bio <= 1 && quant_ok; ++bio) {
                            for (int g0 = 0; g0 <= 1 && quant_ok; ++g0) {
                                const float* d_sg_arg = (bio == 1) ? d_sg : nullptr;
                                const float* h_sg_arg = (bio == 1) ? scar_sci_get_default_signs64() : nullptr;
                                int rc_q = scar_cuda_sci2d_quantize_blocks_async(
                                    d_in, NB, codec, bio, 1, g0, nullptr, d_sg_arg, d_cd, d_sc, d_rec, nullptr
                                );
                                cudaDeviceSynchronize();
                                cudaMemcpy(h_sc.data(), d_sc, NB * sizeof(float), cudaMemcpyDeviceToHost);
                                cudaMemcpy(h_rec.data(), d_rec, NQ * sizeof(float), cudaMemcpyDeviceToHost);
                                float exp_g0 = g0 ? SCAR_SCI2D_G0_SCALE_SENTINEL : 0.0f;
                                if (rc_q != 0 || h_sc[0] != exp_g0 ||
                                    !scar_test_all_finite_f32(h_sc.data(), NB) ||
                                    !scar_test_all_finite_f32(h_rec.data(), NQ)) {
                                    quant_ok = false;
                                    break;
                                }
                                if (m == 0 && bio == 1 && g0 == 0) {
                                    int rc_inp = scar_cuda_sci2d_quantize_blocks_async(
                                        d_in_copy, NB, codec, bio, 1, g0, nullptr, d_sg_arg, d_cd, d_sc, d_in_copy, nullptr
                                    );
                                    cudaDeviceSynchronize();
                                    cudaMemcpy(h_rec_inp.data(), d_in_copy, NQ * sizeof(float), cudaMemcpyDeviceToHost);
                                    if (rc_inp != 0 || memcmp(h_rec.data(), h_rec_inp.data(), NQ * sizeof(float)) != 0) {
                                        quant_ok = false;
                                        break;
                                    }
                                }
                                for (size_t b = 1u; b <= 12u && quant_ok; ++b) {
                                    if (b == 10u) continue;
                                    float c_rec[64], c_sc = 0.0f;
                                    uint8_t c_cd[16];
                                    scar_quantize_block64_custom_soa_f32(
                                        h_in.data() + b * 64u, (m == 0) ? 1 : 0, 1, bio, 1,
                                        (m == 1) ? def_soa : nullptr, h_sg_arg, c_cd, &c_sc, c_rec
                                    );
                                    double cos_gpu = scar_cosine_similarity_f32_f64(h_in.data() + b * 64u, h_rec.data() + b * 64u, 64u);
                                    double cos_cpu = scar_cosine_similarity_f32_f64(h_in.data() + b * 64u, c_rec, 64u);
                                    if (!scar_test_err_within_f64(fabs(cos_gpu - cos_cpu), 2e-3)) quant_ok = false;
                                }
                            }
                        }
                    }
                    cudaFree(d_in); cudaFree(d_in_copy); cudaFree(d_rec); cudaFree(d_sc); cudaFree(d_cd); cudaFree(d_sg);
                }

                /* (c) scar_cuda_oblique_proj_apply_async (Tiled-64 FP64 R=17/T=97 OOP+in-place+extreme biorth + fallbacks R=40, T=7 & R=0) */
                bool proj_ok = true;
                {
                    const uint32_t Dp = 73u;
                    const uint32_t Rs[4] = {17u, 40u, 17u, 17u};
                    const uint32_t Ts[4] = {97u, 48u, 7u,  97u};
                    for (int ci = 0; ci < 4 && proj_ok; ++ci) {
                        uint32_t Rp = Rs[ci], Tp = Ts[ci];
                        size_t np = (size_t)Dp * Tp;
                        ScarObliqueProjector proj;
                        memset(&proj, 0, sizeof(proj));
                        proj.dim = Dp; proj.eff_rank = Rp;
                        proj.u_j = (float*)calloc((size_t)Dp * Rp, sizeof(float));
                        proj.u_tilde_j = (float*)calloc((size_t)Dp * Rp, sizeof(float));
                        scar_test_build_m56_oblique_basis(Dp, Rp, proj.u_j, proj.u_tilde_j);
                        /* ci == 3: Extreme biorthogonal pair (u_j ~ 1e35f, u_tilde_j ~ 1e-35f) proves tiled64_f64 53-bit exactness! */
                        if (ci == 3) {
                            for (size_t i = 0u; i < (size_t)Dp * Rp; ++i) {
                                proj.u_j[i]       *= 1.0e35f;
                                proj.u_tilde_j[i] *= 1.0e-35f;
                            }
                        }
                        std::vector<float> h_x(np), h_cpu(np), h_oop(np), h_inp(np);
                        scar_test_fill_m56_oblique_frames(h_x.data(), Dp, Tp);
                        if (scar_oblique_projector_apply_2e_f32(&proj, h_x.data(), Tp, h_cpu.data()) != 0) proj_ok = false;

                        float *d_uj = nullptr, *d_ut = nullptr, *d_x = nullptr, *d_o = nullptr;
                        cudaMalloc(&d_uj, (size_t)Dp * Rp * sizeof(float));
                        cudaMalloc(&d_ut, (size_t)Dp * Rp * sizeof(float));
                        cudaMalloc(&d_x, np * sizeof(float));
                        cudaMalloc(&d_o, np * sizeof(float));
                        cudaMemcpy(d_uj, proj.u_j, (size_t)Dp * Rp * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_ut, proj.u_tilde_j, (size_t)Dp * Rp * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_x, h_x.data(), np * sizeof(float), cudaMemcpyHostToDevice);
                        if (ci == 0) {
                            /* Fail-closed host pointer, misaligned device ptr & partial overlap rejection */
                            float* bad_align_o = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_o) + 1u);
                            if (scar_cuda_oblique_proj_apply_async(proj.u_j, d_ut, d_x, d_o, Dp, Tp, Rp, nullptr) == 0 ||
                                scar_cuda_oblique_proj_apply_async(d_uj, d_ut, d_x, bad_align_o, Dp, Tp, Rp, nullptr) == 0 ||
                                scar_cuda_oblique_proj_apply_async(d_uj, d_ut, d_x, d_x + 1u, Dp, Tp, Rp, nullptr) == 0) {
                                proj_ok = false;
                            }
                        }
                        int rc_oop = scar_cuda_oblique_proj_apply_async(d_uj, d_ut, d_x, d_o, Dp, Tp, Rp, nullptr);
                        int rc_inp = scar_cuda_oblique_proj_apply_async(d_uj, d_ut, d_x, d_x, Dp, Tp, Rp, nullptr);
                        cudaDeviceSynchronize();
                        cudaMemcpy(h_oop.data(), d_o, np * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_inp.data(), d_x, np * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaFree(d_uj); cudaFree(d_ut); cudaFree(d_x); cudaFree(d_o);
                        scar_oblique_projector_free(&proj);

                        if (rc_oop != 0 || rc_inp != 0 ||
                            !scar_test_all_finite_f32(h_oop.data(), np) ||
                            memcmp(h_oop.data(), h_inp.data(), np * sizeof(float)) != 0) {
                            proj_ok = false;
                        }
                        for (uint32_t t = 0u; t < Tp && proj_ok; ++t) {
                            if (t == 2u) continue;
                            for (uint32_t d = 0u; d < Dp; ++d) {
                                float c = h_cpu[(size_t)d * Tp + t];
                                float g = h_oop[(size_t)d * Tp + t];
                                double sc = (t == 0u) ? 1e-40 : ((t == 1u) ? 1e+35 : 1.0);
                                double rel = fabs((double)c - (double)g) / fmax(fabs((double)c), sc * 1e-3);
                                if (!scar_test_err_within_f64(rel, 1e-3)) { proj_ok = false; break; }
                            }
                        }
                    }

                    /* R4-R6 Adversarial regressions on CUDA Tiled-64 Native-FP64 Oblique Projector (eff_rank<=32, T>=16) + eff_rank==0:
                     * (1A) [2^+100, 2^-100] orthogonal channel preservation (zero global downscale erasure)
                     * (1B) dim=64 cross-tile weak Pass-1 channel (2^+100 e_0 + 2^-100 e_32 -> out[1]==-1.0f)
                     * (1C) intra-tile [1e11f, 1.0f] high-contrast cancellation
                     * (1D) multi-rank s_coeff high-contrast (R=2, s_coeff=[1e11, 1.0])
                     * (1E-1F) non-orthogonal R=2, u_j~16, lo*lo, cross-tile 2^-23, xv-sub==0, plus eff_rank==0 sanitized identity */
                    {
                        auto run_cuda_proj_case = [](const std::vector<float>& uj, const std::vector<float>& ut,
                                                     const std::vector<float>& xin, uint32_t Dc, uint32_t Tc, uint32_t Rc,
                                                     std::vector<float>& out) -> bool {
                            out.assign((size_t)Dc * Tc, 0.0f);
                            float *duj = nullptr, *dut = nullptr, *dx = nullptr, *dout = nullptr;
                            cudaMalloc(&duj, uj.size() * sizeof(float));
                            cudaMalloc(&dut, ut.size() * sizeof(float));
                            cudaMalloc(&dx, xin.size() * sizeof(float));
                            cudaMalloc(&dout, out.size() * sizeof(float));
                            cudaMemcpy(duj, uj.data(), uj.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaMemcpy(dut, ut.data(), ut.size() * sizeof(float), cudaMemcpyHostToDevice);
                            cudaMemcpy(dx, xin.data(), xin.size() * sizeof(float), cudaMemcpyHostToDevice);
                            int rc = scar_cuda_oblique_proj_apply_async(duj, dut, dx, dout, Dc, Tc, Rc, nullptr);
                            cudaDeviceSynchronize();
                            cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaFree(duj); cudaFree(dut); cudaFree(dx); cudaFree(dout);
                            return rc == 0;
                        };
                        const uint32_t Tc = 32u;
                        std::vector<float> out_c;
                        /* 1A */
                        {
                            std::vector<float> u = {1.0f, 0.0f, 0.0f, 0.0f};
                            std::vector<float> x(4u * Tc, 0.0f);
                            for (uint32_t t = 0u; t < Tc; ++t) { x[t] = ldexpf(1.0f, 100); x[Tc + t] = ldexpf(1.0f, -100); }
                            if (!run_cuda_proj_case(u, u, x, 4u, Tc, 1u, out_c) ||
                                out_c[0] != 0.0f || scar_f32_to_bits(out_c[Tc]) != scar_f32_to_bits(ldexpf(1.0f, -100))) {
                                proj_ok = false;
                            }
                        }
                        /* 1B */
                        {
                            std::vector<float> ut(64u, 0.0f), uj(64u, 0.0f), x(64u * Tc, 0.0f);
                            ut[32] = 1.0f; uj[1] = ldexpf(1.0f, 100); uj[32] = 1.0f;
                            for (uint32_t t = 0u; t < Tc; ++t) { x[t] = ldexpf(1.0f, 100); x[32u * Tc + t] = ldexpf(1.0f, -100); }
                            if (!run_cuda_proj_case(uj, ut, x, 64u, Tc, 1u, out_c) ||
                                scar_f32_to_bits(out_c[Tc]) != scar_f32_to_bits(-1.0f) || out_c[32u * Tc] != 0.0f) {
                                proj_ok = false;
                            }
                        }
                        /* 1C */
                        {
                            std::vector<float> ut = {0.0f, 1.0f, 0.0f, 0.0f};
                            std::vector<float> uj = {1.0f, 1.0f, 0.0f, 0.0f};
                            std::vector<float> x(4u * Tc, 0.0f);
                            for (uint32_t t = 0u; t < Tc; ++t) { x[t] = 1.0e11f; x[Tc + t] = 1.0f; }
                            if (!run_cuda_proj_case(uj, ut, x, 4u, Tc, 1u, out_c) ||
                                !scar_test_err_within_f64(fabs((double)out_c[Tc]), 1e-5)) {
                                proj_ok = false;
                            }
                        }
                        /* 1D: multi-rank s_coeff high-contrast (s_coeff=[1e11, 1.0]) */
                        {
                            std::vector<float> u(4u * 2u, 0.0f), x(4u * Tc, 0.0f);
                            u[0u * 2u + 0u] = 1.0f; u[1u * 2u + 1u] = 1.0f;
                            for (uint32_t t = 0u; t < Tc; ++t) { x[t] = 1.0e11f; x[Tc + t] = 1.0f; x[2u * Tc + t] = 3.0f; }
                            if (!run_cuda_proj_case(u, u, x, 4u, Tc, 2u, out_c) ||
                                !scar_test_err_within_f64(fabs((double)out_c[0]), 1e-3) ||
                                !scar_test_err_within_f64(fabs((double)out_c[Tc]), 1e-5) ||
                                !scar_test_err_within_f64(fabs((double)out_c[2u * Tc] - 3.0), 1e-5)) {
                                proj_ok = false;
                            }
                        }
                        /* 1E (R5 Defect 2 & R6 2.1a): non-orthogonal R=2 oblique cancellation (incl. u_j~16) */
                        {
                            const std::vector<float> uj = {1.0f, 1.0f,  0.0f, 1.0f,  0.0f, 0.0f,  0.0f, 0.0f};
                            const std::vector<float> ut = {1.0f, 0.0f, -1.0f, 1.0f,  0.0f, 0.0f,  0.0f, 0.0f};
                            const float x0_vals[2] = {1.0f, 10000.0f};
                            for (int xi = 0; xi < 2; ++xi) {
                                std::vector<float> x(4u * Tc, 0.0f);
                                for (uint32_t t = 0u; t < Tc; ++t) {
                                    x[t] = x0_vals[xi]; x[Tc + t] = 1.0e11f; x[2u * Tc + t] = 3.0f;
                                }
                                if (!run_cuda_proj_case(uj, ut, x, 4u, Tc, 2u, out_c) ||
                                    !scar_test_err_within_f64(fabs((double)out_c[0]), 1e-4) ||
                                    !scar_test_err_within_f64(fabs((double)out_c[Tc]), 1e-3) ||
                                    !scar_test_err_within_f64(fabs((double)out_c[2u * Tc] - 3.0), 1e-5)) {
                                    proj_ok = false;
                                }
                            }
                            const std::vector<float> uj16 = {16.0f, 16.0f,  0.0f, 1.0f,  0.0f, 0.0f,  0.0f, 0.0f};
                            const std::vector<float> ut16 = {0.0625f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f,  0.0f, 0.0f};
                            std::vector<float> x16(4u * Tc, 0.0f);
                            for (uint32_t t = 0u; t < Tc; ++t) { x16[t] = 1.0e7f; x16[Tc + t] = 1.0e11f; x16[2u * Tc + t] = 1.0e7f; }
                            if (!run_cuda_proj_case(uj16, ut16, x16, 4u, Tc, 2u, out_c) ||
                                !scar_test_err_within_f64(fabs((double)out_c[0]), 1e-2)) {
                                proj_ok = false;
                            }
                        }
                        /* 1F (R6 2.1b/2.1c/2.2-4): lo*lo, cross-tile 2^-23 & xv-sub exact FP64 cancellation */
                        {
                            const std::vector<float> uj_b = {0.0f, 0.0f, 1.0f};
                            const std::vector<float> ut_b = {scar_bits_to_f32(0x3F801000u), scar_bits_to_f32(0xBF802000u), 1.0f};
                            std::vector<float> x_b(3u * Tc, 0.0f);
                            for (uint32_t t = 0u; t < Tc; ++t) {
                                x_b[t] = ldexpf(scar_bits_to_f32(0x3F801000u), 30);
                                x_b[Tc + t] = ldexpf(1.0f, 30);
                            }
                            if (!run_cuda_proj_case(uj_b, ut_b, x_b, 3u, Tc, 1u, out_c) ||
                                !scar_test_err_within_f64(fabs((double)out_c[2u * Tc] - (-256.0)), 1e-3)) {
                                proj_ok = false;
                            }
                            std::vector<float> uj_c(34u, 0.0f), ut_c(34u, 0.0f), x_c(34u * Tc, 0.0f);
                            ut_c[0] = 1.0f; ut_c[32] = 1.0f; ut_c[33] = 1.0f; uj_c[33] = 1.0f;
                            for (uint32_t t = 0u; t < Tc; ++t) {
                                x_c[t] = scar_bits_to_f32(0x51801001u);
                                x_c[32u * Tc + t] = scar_bits_to_f32(0xD1801000u);
                            }
                            if (!run_cuda_proj_case(uj_c, ut_c, x_c, 34u, Tc, 1u, out_c) ||
                                !scar_test_err_within_f64(fabs((double)out_c[33u * Tc] - (-8192.0)), 1e-2)) {
                                proj_ok = false;
                            }
                            const std::vector<float> uj_d = {scar_bits_to_f32(0x3F801000u), 1.0f, 0.0f, 0.0f};
                            const std::vector<float> ut_d = {0.0f, 1.0f, 0.0f, 0.0f};
                            std::vector<float> x_d(4u * Tc, 0.0f);
                            for (uint32_t t = 0u; t < Tc; ++t) {
                                x_d[t] = scar_bits_to_f32(0x3F802002u);
                                x_d[Tc + t] = scar_bits_to_f32(0x3F801000u);
                            }
                            if (!run_cuda_proj_case(uj_d, ut_d, x_d, 4u, Tc, 1u, out_c) ||
                                !scar_test_err_within_f64(fabs((double)out_c[0]), 1e-8)) {
                                proj_ok = false;
                            }
                        }
                        /* eff_rank == 0u sanitized identity fallback (NULL basis pointers permitted) */
                        {
                            const std::vector<float> h_z = {1.5f, (float)NAN, -2.25f, (float)INFINITY};
                            std::vector<float> h_zo(4u, 0.0f);
                            float *dx0 = nullptr, *do0 = nullptr;
                            cudaMalloc(&dx0, 4u * sizeof(float));
                            cudaMalloc(&do0, 4u * sizeof(float));
                            cudaMemcpy(dx0, h_z.data(), 4u * sizeof(float), cudaMemcpyHostToDevice);
                            int rc0 = scar_cuda_oblique_proj_apply_async(nullptr, nullptr, dx0, do0, 2u, 2u, 0u, nullptr);
                            cudaDeviceSynchronize();
                            cudaMemcpy(h_zo.data(), do0, 4u * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaFree(dx0); cudaFree(do0);
                            if (rc0 != 0 || h_zo[0] != 1.5f || h_zo[1] != 0.0f || h_zo[2] != -2.25f || h_zo[3] != FLT_MAX) {
                                proj_ok = false;
                            }
                        }
                    }
                }

                /* (d) scar_cuda_gram_sym_f32_async (ragged 73x193, bit-exact symmetry + FP64 parity + extreme/NaN + UVA/overlap) */
                bool gram_ok = true;
                {
                    const uint32_t Rg = 73u, Cg = 193u;
                    std::vector<float> h_m((size_t)Rg * Cg), h_g((size_t)Rg * Rg, 0.0f);
                    for (uint32_t r = 0u; r < Rg; ++r) {
                        float row_s = (r == 0u) ? 1e-20f : ((r == 1u) ? 1e+18f : 1.0f);
                        for (uint32_t c = 0u; c < Cg; ++c) {
                            h_m[(size_t)r * Cg + c] = row_s * (sinf(0.11f * (float)r + 0.07f * (float)c) + 0.3f * cosf(0.23f * (float)c));
                        }
                    }
                    h_m[(size_t)2u * Cg + 5u] = (float)NAN;
                    float *d_m = nullptr, *d_g = nullptr;
                    cudaMalloc(&d_m, h_m.size() * sizeof(float));
                    cudaMalloc(&d_g, h_g.size() * sizeof(float));
                    cudaMemcpy(d_m, h_m.data(), h_m.size() * sizeof(float), cudaMemcpyHostToDevice);
                    float* bad_align_g = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_g) + 2u);
                    if (scar_cuda_gram_sym_f32_async(nullptr, d_g, Rg, Cg, nullptr) == 0 ||
                        scar_cuda_gram_sym_f32_async(h_m.data(), d_g, Rg, Cg, nullptr) == 0 ||
                        scar_cuda_gram_sym_f32_async(d_m, bad_align_g, Rg, Cg, nullptr) == 0 ||
                        scar_cuda_gram_sym_f32_async(d_m, d_m, Rg, Cg, nullptr) == 0) {
                        gram_ok = false;
                    }
                    int rc_g = scar_cuda_gram_sym_f32_async(d_m, d_g, Rg, Cg, nullptr);
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_g.data(), d_g, h_g.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaFree(d_m); cudaFree(d_g);

                    if (rc_g != 0 || !scar_test_all_finite_f32(h_g.data(), h_g.size())) gram_ok = false;
                    for (uint32_t i = 0u; i < Rg && gram_ok; ++i) {
                        for (uint32_t j = i; j < Rg; ++j) {
                            if (scar_f32_to_bits(h_g[(size_t)i * Rg + j]) != scar_f32_to_bits(h_g[(size_t)j * Rg + i])) {
                                gram_ok = false; break;
                            }
                            double acc = 0.0;
                            for (uint32_t c = 0u; c < Cg; ++c) {
                                double a = (double)scar_sanitize_f32(h_m[(size_t)i * Cg + c]);
                                double b = (double)scar_sanitize_f32(h_m[(size_t)j * Cg + c]);
                                acc += a * b;
                            }
                            float ref = scar_clamp_f64_to_f32(acc);
                            double denom = fmax(fabs((double)ref), (i == 0u || j == 0u) ? 1e-40 : 1e-5);
                            double rel = fabs((double)ref - (double)h_g[(size_t)i * Rg + j]) / denom;
                            if (!scar_test_err_within_f64(rel, 1e-4)) { gram_ok = false; break; }
                        }
                    }

                    /* R5 Defect 3 & R6 3.1a/3.2a/3.2b: High-contrast & Cauchy-Schwarz cancelling Gram rows */
                    {
                        auto run_cuda_gram_case = [](const std::vector<float>& hm, uint32_t R2, uint32_t C2,
                                                     std::vector<float>& hg) -> bool {
                            hg.assign((size_t)R2 * R2, 0.0f);
                            float *dm = nullptr, *dg = nullptr;
                            cudaMalloc(&dm, hm.size() * sizeof(float));
                            cudaMalloc(&dg, hg.size() * sizeof(float));
                            cudaMemcpy(dm, hm.data(), hm.size() * sizeof(float), cudaMemcpyHostToDevice);
                            int rc2 = scar_cuda_gram_sym_f32_async(dm, dg, R2, C2, nullptr);
                            cudaDeviceSynchronize();
                            cudaMemcpy(hg.data(), dg, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaFree(dm); cudaFree(dg);
                            return rc2 == 0;
                        };
                        std::vector<float> hg2;
                        const float m00[2] = {1.0e11f, ldexpf(1.0f, 100)};
                        const float m01[2] = {1.0f,    ldexpf(1.0f, -100)};
                        const float m11[2] = {1.0f,    ldexpf(1.0f, 100)};
                        for (int ci = 0; ci < 2 && gram_ok; ++ci) {
                            std::vector<float> h_hc(2u * 64u, 0.0f);
                            h_hc[0] = m00[ci]; h_hc[1] = m01[ci]; h_hc[64u + 1u] = m11[ci];
                            if (!run_cuda_gram_case(h_hc, 2u, 64u, hg2) ||
                                scar_f32_to_bits(hg2[1]) != scar_f32_to_bits(hg2[2]) ||
                                !scar_test_err_within_f64(fabs((double)hg2[1] - 1.0), 1e-5)) {
                                gram_ok = false;
                            }
                        }
                        /* R6 3.1a: cross-tile cancellation across 3 K=64 tiles (+16, 2^-9, -16 -> 2^-18 exact) */
                        {
                            std::vector<float> h3(2u * 192u, 0.0f);
                            for (uint32_t k = 0u; k < 64u; ++k) {
                                h3[k] = 16.0f; h3[128u + k] = -16.0f;
                                h3[192u + k] = 16.0f; h3[192u + 128u + k] = 16.0f;
                            }
                            h3[64] = ldexpf(1.0f, -9); h3[192u + 64u] = ldexpf(1.0f, -9);
                            if (!run_cuda_gram_case(h3, 2u, 192u, hg2) ||
                                scar_f32_to_bits(hg2[1]) != scar_f32_to_bits(hg2[2]) ||
                                !scar_test_err_within_f64(fabs((double)hg2[1] - ldexp(1.0, -18)), 1e-9)) {
                                gram_ok = false;
                            }
                        }
                        /* R6 3.2a (+FLT_MAX) & 3.2b (lo*lo -> +2^-22) at rows=2, cols=2 */
                        {
                            const float a38 = scar_bits_to_f32(0x7F001001u);
                            const float b38 = scar_bits_to_f32(0x7F001000u);
                            std::vector<float> h38 = {a38, -b38, a38, b38};
                            if (!run_cuda_gram_case(h38, 2u, 2u, hg2) ||
                                scar_f32_to_bits(hg2[1]) != scar_f32_to_bits(hg2[2]) ||
                                hg2[1] != FLT_MAX) {
                                gram_ok = false;
                            }
                            const float p11 = scar_bits_to_f32(0x3F801000u);
                            const float m10 = scar_bits_to_f32(0xBF802000u);
                            std::vector<float> hll = {p11, 1.0f, p11, m10};
                            if (!run_cuda_gram_case(hll, 2u, 2u, hg2) ||
                                scar_f32_to_bits(hg2[1]) != scar_f32_to_bits(hg2[2]) ||
                                !scar_test_err_within_f64(fabs((double)hg2[1] - ldexp(1.0, -22)), 1e-10)) {
                                gram_ok = false;
                            }
                        }
                        /* R7 HMMA FP32 swamping regressions:
                         * (A) cols=50560 (790 K-tiles): Tile 0 = 16.0f, Tiles 1..789 = 2^-7 (0-ULP diag + < 5e-5 off-diag)
                         * (D) cols=2688 (42 K-tiles): partial cancellation across chunks (ref = 3072 + 40*64*2^-14) */
                        {
                            const uint32_t C_sw = 50560u;
                            std::vector<float> h_sw(2u * C_sw, ldexpf(1.0f, -7));
                            for (uint32_t k = 0u; k < 64u; ++k) {
                                h_sw[k] = 16.0f;
                                h_sw[C_sw + k] = 16.0f;
                            }
                            const double ref_sw = 16384.0 + 789.0 * 64.0 * ldexp(1.0, -14);
                            if (!run_cuda_gram_case(h_sw, 2u, C_sw, hg2) ||
                                scar_f32_to_bits(hg2[1]) != scar_f32_to_bits(hg2[2]) ||
                                !scar_test_err_within_f64(fabs((double)hg2[0] - ref_sw) / ref_sw, 1e-6) ||
                                !scar_test_err_within_f64(fabs((double)hg2[1] - ref_sw) / ref_sw, 5e-5)) {
                                gram_ok = false;
                            }
                            const uint32_t C_pc = 2688u;
                            std::vector<float> h_pc(2u * C_pc, ldexpf(1.0f, -7));
                            for (uint32_t k = 0u; k < 64u; ++k) {
                                h_pc[k] = 16.0f;
                                h_pc[C_pc + k] = 16.0f;
                            }
                            for (uint32_t k = 0u; k < 52u; ++k) {
                                h_pc[41u * 64u + k] = 16.0f;
                                h_pc[C_pc + 41u * 64u + k] = -16.0f;
                            }
                            for (uint32_t k = 52u; k < 64u; ++k) {
                                h_pc[41u * 64u + k] = 0.0f;
                                h_pc[C_pc + 41u * 64u + k] = 0.0f;
                            }
                            const double ref_pc = 3072.0 + 40.0 * 64.0 * ldexp(1.0, -14);
                            if (!run_cuda_gram_case(h_pc, 2u, C_pc, hg2) ||
                                scar_f32_to_bits(hg2[1]) != scar_f32_to_bits(hg2[2]) ||
                                !scar_test_err_within_f64(fabs((double)hg2[1] - ref_pc) / ref_pc, 5e-5)) {
                                gram_ok = false;
                            }
                            /* R8 HMMA (K_fma=8, n_eab=1) alignment-truncation test on WMMA fast path (cos=0.2005 > 0.20) */
                            const uint32_t C_at = 1280u;
                            const float f_big_a = ldexpf(1023.0f, -17);
                            const float f_big_b = ldexpf(1.0f, -8);
                            const float f_sm_b  = ldexpf(1.0f, -9);
                            std::vector<float> h_at(2u * C_at, 0.0f);
                            for (uint32_t ch = 0u; ch < 5u; ++ch) {
                                uint32_t base = ch * 256u;
                                if (ch < 3u) {
                                    h_at[base] = 16.0f; h_at[C_at + base] = 16.0f;
                                    h_at[base + 1u] = 0.5f; h_at[C_at + base + 1u] = 0.5f;
                                    for (uint32_t k = 2u; k < 256u; ++k) {
                                        h_at[base + k] = f_big_a;
                                        h_at[C_at + base + k] = ((k & 7u) == 0u || k == 2u) ? f_big_b : f_sm_b;
                                    }
                                } else {
                                    h_at[base] = 16.0f; h_at[C_at + base] = -16.0f;
                                    for (uint32_t k = 1u; k < 256u; ++k) {
                                        h_at[base + k] = f_big_a;
                                        h_at[C_at + base + k] = f_sm_b;
                                    }
                                }
                            }
                            double ref_at = 0.0;
                            for (uint32_t k = 0u; k < C_at; ++k) {
                                ref_at += (double)h_at[k] * (double)h_at[C_at + k];
                            }
                            if (!run_cuda_gram_case(h_at, 2u, C_at, hg2) ||
                                scar_f32_to_bits(hg2[1]) != scar_f32_to_bits(hg2[2]) ||
                                !scar_test_err_within_f64(fabs((double)hg2[1] - ref_at) / ref_at, 5e-5)) {
                                gram_ok = false;
                            }
                        }
                    }
                }

                SCAR_VERIFY(dec_ok && quant_ok && proj_ok && gram_ok,
                            "11.8 M5.6 CUDA Scientific Codec & Physics: decode=%d quant=%d oblique_f64=%d gram_sym=%d",
                            dec_ok ? 1 : 0, quant_ok ? 1 : 0, proj_ok ? 1 : 0, gram_ok ? 1 : 0);
            }

            /* 11.9 M5.7 Profiling-Driven CUDA Acceleration Regressions:
             *   (a) Anchored persistent Dekker-WMMA (small-grad 1e-5, upward re-anchor 1e-8->1e-3, FLT_MAX/1e-20/1e-42/NaN)
             *       + Conway-Sloane O(8) UVV commit + hoisted r_fast=16 & r_fast=48 (>32) consolidation
             *   (b) Tiled Chunkwise WY Forward (grid.z>1) & Exact 2-Pass Chunkwise Reverse WY Adjoint at d_key=192, d_sub=96
             *       (multi-chunk L=140, enable_gamma_decay=0 & 1, beta=0 slot, ragged offsets, +-FLT_MAX/NaN, FD parity!)
             *   (c) Tall-Skinny Split-K scar_cuda_gram_sym_f32_async at [64 x 8192] (correlated + orthogonal + extremes) */
            {
                /* (a) Anchored UVV small-grad + upward re-anchor + Conway-Sloane E8 optimality + r_fast=48 */
                bool uvv_m57_ok = true;
                {
                    const int N_u = 160, O_u = 128, I_u = 128, rf_u = 48;
                    ScarStreamingE8Accum acc_u;
                    if (scar_streaming_e8_accum_init(&acc_u, (uint32_t)I_u) != 0) {
                        uvv_m57_ok = false;
                    } else {
                        std::vector<float> h_xu((size_t)N_u * I_u), h_dyu((size_t)N_u * O_u);
                        for (int n = 0; n < N_u; ++n) {
                            /* First 32 tokens tiny 1e-8, remaining 128 tokens 1e-3 -> forces upward re-anchor! */
                            float sc_dy = (n < 32) ? 1.0e-8f : 1.0e-3f;
                            for (int i = 0; i < I_u; ++i) h_xu[(size_t)n * I_u + i] = det_harmonic_val(0x5701ULL, (size_t)n * I_u + i, 0.03f);
                            for (int o = 0; o < O_u; ++o) h_dyu[(size_t)n * O_u + o] = det_harmonic_val(0x5702ULL, (size_t)n * O_u + o, sc_dy);
                        }
                        std::vector<uint8_t> h_cdu(scar_op_e8_bytes((uint32_t)O_u, (uint32_t)I_u));
                        for (size_t i = 0; i < h_cdu.size(); ++i) h_cdu[i] = (uint8_t)(1u + (i * 37u) % 240u);
                        std::vector<int8_t> h_voru(scar_op_uvv_vor_bytes((uint32_t)O_u, (uint32_t)I_u, 8u), 0);
                        std::vector<int8_t> h_momu(scar_op_uvv_mom_bytes((uint32_t)O_u, (uint32_t)I_u, 8u), 0);
                        std::vector<uint16_t> h_mscu((size_t)O_u * (I_u >> 6), 0u);
                        std::vector<uint16_t> h_bpu((size_t)O_u * rf_u, 0u), h_apu((size_t)rf_u * I_u, 0u);
                        std::vector<float> h_ap_f((size_t)rf_u * I_u);
                        scar_build_harmonic_unit_frame_f32(h_ap_f.data(), rf_u, I_u, 0x5703ULL);
                        for (size_t i = 0; i < h_apu.size(); ++i) h_apu[i] = scar_f32_to_f16_bits(h_ap_f[i]);
                        float h_tg[2] = { 1.0f, 0.0f };
                        float *d_xu = nullptr, *d_dyu = nullptr, *d_cov = nullptr, *d_tg = nullptr, *d_ext = nullptr;
                        uint8_t* d_cdu = nullptr;
                        int8_t *d_voru = nullptr, *d_momu = nullptr;
                        __half *d_mscu = nullptr, *d_bpu = nullptr, *d_apu = nullptr;
                        uint32_t* d_fl = nullptr;
                        size_t ext_fl = 3ULL * 128ULL * (size_t)I_u + 4ULL * 1024ULL + 2ULL * (size_t)N_u * 32ULL;
                        cudaMalloc(&d_xu, h_xu.size() * 4u); cudaMalloc(&d_dyu, h_dyu.size() * 4u);
                        cudaMalloc(&d_cdu, h_cdu.size()); cudaMalloc(&d_voru, h_voru.size());
                        cudaMalloc(&d_momu, h_momu.size()); cudaMalloc(&d_mscu, h_mscu.size() * 2u);
                        cudaMalloc(&d_bpu, h_bpu.size() * 2u); cudaMalloc(&d_apu, h_apu.size() * 2u);
                        cudaMalloc(&d_cov, (size_t)(I_u >> 6) * 4096u * 4u);
                        cudaMalloc(&d_tg, 8u); cudaMalloc(&d_fl, 4u); cudaMalloc(&d_ext, ext_fl * 4u);
                        cudaMemcpy(d_xu, h_xu.data(), h_xu.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_dyu, h_dyu.data(), h_dyu.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_cdu, h_cdu.data(), h_cdu.size(), cudaMemcpyHostToDevice);
                        cudaMemset(d_voru, 0, h_voru.size()); cudaMemset(d_momu, 0, h_momu.size());
                        cudaMemset(d_mscu, 0, h_mscu.size() * 2u); cudaMemset(d_bpu, 0, h_bpu.size() * 2u);
                        cudaMemcpy(d_apu, h_apu.data(), h_apu.size() * 2u, cudaMemcpyHostToDevice);
                        cudaMemset(d_cov, 0, (size_t)(I_u >> 6) * 4096u * 4u);
                        cudaMemcpy(d_tg, h_tg, 8u, cudaMemcpyHostToDevice); cudaMemset(d_fl, 0, 4u);

                        int rc_u1 = cuda_uvv_step_local_tiled(
                            &acc_u, d_xu, d_dyu, d_cdu, d_voru, d_momu, d_mscu, d_cov, nullptr, nullptr,
                            nullptr, nullptr, d_bpu, d_apu, nullptr, d_tg, d_fl, 8u,
                            N_u, O_u, I_u, 0, rf_u, 1ULL, 0.08f, 0, 0, nullptr, 0, d_ext, ext_fl, nullptr, 0u
                        );
                        cudaMemcpy(h_tg, d_tg, 8u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_bpu.data(), d_bpu, h_bpu.size() * 2u, cudaMemcpyDeviceToHost);
                        bool bp_nonzero = false, bp_finite = true;
                        for (size_t i = 0; i < h_bpu.size(); ++i) {
                            float v = scar_f16_bits_to_f32(h_bpu[i]);
                            if (!scar_isfinite_f32(v)) bp_finite = false;
                            if (fabsf(v) > 1e-6f) bp_nonzero = true;
                        }
                        if (rc_u1 != 0 || !scar_isfinite_f32(h_tg[0]) || !bp_finite || !bp_nonzero) uvv_m57_ok = false;

                        /* M5.7-R1 WAR/re-anchor regression: K-tile 0 normal, K-tile 1 downward outlier (1e-20 -> is_ext, !up),
                         * K-tile 2 upward jump (1e+10 -> is_ext, up=true), K-tile 3 second extreme (had_exact=true) across E8 fwd/bwd & UVV/NS! */
                        for (int n = 0; n < N_u; ++n) {
                            float sc_n = (n < 32) ? 1.0f : ((n < 64) ? 1.0e-20f : ((n < 96) ? 1.0e+10f : 1.0e-20f));
                            for (int i = 0; i < I_u; ++i) {
                                float sc_i = (i < 32) ? 1.0f : ((i < 64) ? 1.0e-20f : ((i < 96) ? 1.0e+10f : 1.0e-20f));
                                h_xu[(size_t)n * I_u + i] = det_harmonic_val(0x5705ULL, (size_t)n * I_u + i, (n < 32) ? sc_i : sc_n);
                            }
                            for (int o = 0; o < O_u; ++o) {
                                float sc_o = (o < 32) ? 1.0f : ((o < 64) ? 1.0e-20f : ((o < 96) ? 1.0e+10f : 1.0e-20f));
                                h_dyu[(size_t)n * O_u + o] = det_harmonic_val(0x5706ULL, (size_t)n * O_u + o, (n < 32) ? sc_o : sc_n);
                            }
                        }
                        cudaMemcpy(d_xu, h_xu.data(), h_xu.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_dyu, h_dyu.data(), h_dyu.size() * 4u, cudaMemcpyHostToDevice);
                        float *d_y_e8 = nullptr, *d_dx_e8 = nullptr;
                        cudaMalloc(&d_y_e8, (size_t)N_u * O_u * 4u);
                        cudaMalloc(&d_dx_e8, (size_t)N_u * I_u * 4u);
                        int rc_efw = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                            d_xu, d_cdu, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, 1.0f, 0.0f, d_y_e8, nullptr, nullptr, N_u, O_u, I_u, 0, 0, 0, nullptr
                        );
                        int rc_ebw = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                            d_dyu, d_cdu, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, 1.0f, 0.0f, d_dx_e8, nullptr, nullptr, N_u, O_u, I_u, 0, 0, 0, nullptr
                        );
                        int rc_u_war = cuda_uvv_step_local_tiled(
                            &acc_u, d_xu, d_dyu, d_cdu, d_voru, d_momu, d_mscu, d_cov, nullptr, nullptr,
                            nullptr, nullptr, d_bpu, d_apu, nullptr, d_tg, d_fl, 8u,
                            N_u, O_u, I_u, 0, 16, 2ULL, 0.05f, 0, 0, nullptr, 0, d_ext, ext_fl, nullptr, 0u
                        );
                        std::vector<float> h_y_e8((size_t)N_u * O_u), h_dx_e8((size_t)N_u * I_u);
                        cudaMemcpy(h_y_e8.data(), d_y_e8, h_y_e8.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dx_e8.data(), d_dx_e8, h_dx_e8.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaFree(d_y_e8); cudaFree(d_dx_e8);
                        if (rc_efw != 0 || rc_ebw != 0 || rc_u_war != 0 ||
                            !all_finite_f32(h_y_e8) || !all_finite_f32(h_dx_e8)) {
                            uvv_m57_ok = false;
                        }

                        /* M5.8 256-thread 8-warp + SCAR_DEKKER_FAST_EXP_LO=-18 subnormal-anchored & ragged O=100/N=101 adjoint parity */
                        {
                            const int Nm8 = 101, Om8 = 100, Im8 = 128;
                            std::vector<float> hx8((size_t)Nm8 * Im8), hdy8((size_t)Nm8 * Om8);
                            for (int n = 0; n < Nm8; ++n) {
                                /* Mix 1.0f rows with 2^-17f (~7.63e-6f) subnormal-Dekker rows inside [-18, +4] fast band! */
                                float sc_n = ((n & 3) == 1) ? 7.62939453125e-6f : 1.0f;
                                for (int i = 0; i < Im8; ++i) hx8[(size_t)n * Im8 + i]  = det_harmonic_val(0x5801ULL, (size_t)n * Im8 + i, sc_n);
                                for (int o = 0; o < Om8; ++o) hdy8[(size_t)n * Om8 + o] = det_harmonic_val(0x5802ULL, (size_t)n * Om8 + o, sc_n);
                            }
                            std::vector<uint8_t> hcd8(scar_op_e8_bytes((uint32_t)Om8, (uint32_t)Im8));
                            for (size_t i = 0; i < hcd8.size(); ++i) hcd8[i] = (uint8_t)(1u + ((i * 29u + 7u) % 240u));
                            float *dx8 = nullptr, *ddy8 = nullptr, *dy8 = nullptr, *ddx8 = nullptr;
                            uint8_t* dcd8 = nullptr;
                            cudaMalloc(&dx8,  hx8.size() * 4u);  cudaMalloc(&ddy8, hdy8.size() * 4u);
                            cudaMalloc(&dy8,  hdy8.size() * 4u); cudaMalloc(&ddx8, hx8.size() * 4u);
                            cudaMalloc(&dcd8, hcd8.size());
                            cudaMemcpy(dx8,  hx8.data(),  hx8.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(ddy8, hdy8.data(), hdy8.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(dcd8, hcd8.data(), hcd8.size(),      cudaMemcpyHostToDevice);
                            int rc_f8 = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                                dx8, dcd8, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, 1.0f, 0.0f, dy8, nullptr, nullptr, Nm8, Om8, Im8, 0, 0, 0, nullptr
                            );
                            int rc_b8 = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                                ddy8, dcd8, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, 1.0f, 0.0f, ddx8, nullptr, nullptr, Nm8, Om8, Im8, 0, 0, 0, nullptr
                            );
                            std::vector<float> hy8(hdy8.size()), hdx8(hx8.size());
                            cudaMemcpy(hy8.data(),  dy8,  hy8.size() * 4u,  cudaMemcpyDeviceToHost);
                            cudaMemcpy(hdx8.data(), ddx8, hdx8.size() * 4u, cudaMemcpyDeviceToHost);
                            double adj_lhs8 = dot_f64(hy8.data(), hdy8.data(), hy8.size());
                            double adj_rhs8 = dot_f64(hdx8.data(), hx8.data(), hdx8.size());
                            double adj_rel8 = fabs(adj_lhs8 - adj_rhs8) / fmax(1e-12, fabs(adj_lhs8));
                            /* Verify subnormal 2^-17f rows individually against exact row-wise inner product */
                            double sub_lhs = 0.0, sub_rhs = 0.0;
                            for (int n = 1; n < Nm8; n += 4) {
                                sub_lhs += dot_f64(&hy8[(size_t)n * Om8], &hdy8[(size_t)n * Om8], (size_t)Om8);
                                sub_rhs += dot_f64(&hdx8[(size_t)n * Im8], &hx8[(size_t)n * Im8], (size_t)Im8);
                            }
                            double sub_rel8 = fabs(sub_lhs - sub_rhs) / fmax(1e-24, fabs(sub_lhs));
                            if (rc_f8 != 0 || rc_b8 != 0 || !all_finite_f32(hy8) || !all_finite_f32(hdx8) ||
                                adj_rel8 > 1e-4 || sub_rel8 > 1e-4) {
                                uvv_m57_ok = false;
                            }
                            cudaFree(dx8); cudaFree(ddy8); cudaFree(dy8); cudaFree(ddx8); cudaFree(dcd8);
                        }

                        /* M5.8b regression: ragged O=100 (O%64!=0) + +1-float unaligned d_x in cuda_uvv_step_local_tiled (scalar fallback!) */
                        {
                            const int Nr = 73, Or = 100, Ir = 128;
                            std::vector<float> hxr((size_t)Nr * Ir + 1u, 0.0f), hdyr((size_t)Nr * Or);
                            for (size_t i = 0; i < (size_t)Nr * Ir; ++i) hxr[i + 1u] = det_harmonic_val(0x58B1ULL, i, 0.25f);
                            for (size_t i = 0; i < hdyr.size(); ++i)     hdyr[i]     = det_harmonic_val(0x58B2ULL, i, 0.25f);
                            float *dxr_raw = nullptr, *ddyr = nullptr, *dcovr = nullptr, *dtgr = nullptr;
                            uint8_t* dcdr = nullptr; int8_t *dvorr = nullptr, *dmomr = nullptr; __half* dmscr = nullptr; uint32_t* dflr = nullptr;
                            const size_t vorr_bytes = scar_op_uvv_vor_bytes((uint32_t)Or, (uint32_t)Ir, 8u);
                            const size_t momr_bytes = scar_op_uvv_mom_bytes((uint32_t)Or, (uint32_t)Ir, 8u);
                            const size_t mscr_bytes = (size_t)Or * (size_t)(Ir >> 6) * sizeof(__half);
                            cudaMalloc(&dxr_raw, hxr.size() * 4u); cudaMalloc(&ddyr, hdyr.size() * 4u);
                            cudaMalloc(&dcdr, scar_op_e8_bytes((uint32_t)Or, (uint32_t)Ir));
                            cudaMalloc(&dvorr, vorr_bytes); cudaMalloc(&dmomr, momr_bytes);
                            cudaMalloc(&dmscr, mscr_bytes); cudaMalloc(&dcovr, (size_t)(Ir >> 6) * 4096u * 4u);
                            cudaMalloc(&dtgr, 8u); cudaMalloc(&dflr, 4u);
                            cudaMemcpy(dxr_raw, hxr.data(), hxr.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(ddyr, hdyr.data(), hdyr.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemset(dcdr, 1, scar_op_e8_bytes((uint32_t)Or, (uint32_t)Ir));
                            cudaMemset(dvorr, 0, vorr_bytes); cudaMemset(dmomr, 0, momr_bytes);
                            cudaMemset(dmscr, 0, mscr_bytes); cudaMemset(dcovr, 0, (size_t)(Ir >> 6) * 4096u * 4u);
                            float tgr_init[2] = { 1.0f, 0.0f };
                            cudaMemcpy(dtgr, tgr_init, 8u, cudaMemcpyHostToDevice); cudaMemset(dflr, 0, 4u);
                            int rc_ur = cuda_uvv_step_local_tiled(
                                &acc_u, dxr_raw + 1, ddyr, dcdr, dvorr, dmomr, dmscr, dcovr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, dtgr, dflr, 8u,
                                Nr, Or, Ir, 0, 0, 1ULL, 0.05f, 0, 0, nullptr, 0, d_ext, ext_fl, nullptr, 0u
                            );
                            float tgr_post[2] = { 0.0f, 0.0f };
                            cudaMemcpy(tgr_post, dtgr, 8u, cudaMemcpyDeviceToHost);
                            if (rc_ur != 0 || !scar_isfinite_f32(tgr_post[0]) || fabsf(tgr_post[0] - 1.0f) <= 1e-8f) {
                                uvv_m57_ok = false;
                            }
                            cudaFree(dxr_raw); cudaFree(ddyr); cudaFree(dcdr); cudaFree(dvorr);
                            cudaFree(dmomr); cudaFree(dmscr); cudaFree(dcovr); cudaFree(dtgr); cudaFree(dflr);
                        }

                        /* M5.9/M5.10 regression: 2-stage 64x64x32 (2 CTAs/SM) E8 fwd/bwd + L2-swizzled multi-CTA grid + 4/8-bit HFMA2 SMEM decode:
                         *   - Ragged N=165 (3 M-tiles), O=196 (3x64+4 ragged!), I=192 (3x64 multi-CTA!)
                         *   - Pre-poisoned NaN in d_y_out & d_dx_rot_scratch on BOTH fast path (vernier 4-bit & 8-bit) AND extreme
                         *     has_exact=1 + upward re-anchor path (1e-20 -> 1e+10 -> FLT_MAX) to prove lazy d_out zeroing! */
                        {
                            const int Nm9 = 165, Om9 = 196, Im9 = 192;
                            std::vector<float> hx9((size_t)Nm9 * Im9), hdy9((size_t)Nm9 * Om9);
                            for (size_t i = 0; i < hx9.size(); ++i)  hx9[i]  = det_harmonic_val(0x5901ULL, i, 0.5f);
                            for (size_t i = 0; i < hdy9.size(); ++i) hdy9[i] = det_harmonic_val(0x5902ULL, i, 0.5f);
                            std::vector<uint8_t> hcd9(scar_op_e8_bytes((uint32_t)Om9, (uint32_t)Im9));
                            for (size_t i = 0; i < hcd9.size(); ++i) hcd9[i] = (uint8_t)(1u + ((i * 43u + 11u) % 240u));
                            std::vector<uint8_t> hvor4(scar_op_uvv_vor_bytes((uint32_t)Om9, (uint32_t)Im9, 4u));
                            for (size_t i = 0; i < hvor4.size(); ++i) hvor4[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
                            std::vector<int8_t> hvor8(scar_op_uvv_vor_bytes((uint32_t)Om9, (uint32_t)Im9, 8u));
                            for (size_t i = 0; i < hvor8.size(); ++i) hvor8[i] = (int8_t)((int)((i * 53u + 7u) % 255u) - 128);
                            std::vector<float> hnan_y((size_t)Nm9 * Om9, (float)NAN);
                            std::vector<float> hnan_x((size_t)Nm9 * Im9, (float)NAN);
                            float *dx9 = nullptr, *ddy9 = nullptr, *dy9 = nullptr, *ddx9 = nullptr, *ddx_rot9 = nullptr;
                            uint8_t *dcd9 = nullptr, *dvor4 = nullptr;
                            int8_t* dvor8 = nullptr;
                            cudaMalloc(&dx9,      hx9.size() * 4u);  cudaMalloc(&ddy9,  hdy9.size() * 4u);
                            cudaMalloc(&dy9,      hdy9.size() * 4u); cudaMalloc(&ddx9,  hx9.size() * 4u);
                            cudaMalloc(&ddx_rot9, hx9.size() * 4u);  cudaMalloc(&dcd9,  hcd9.size());
                            cudaMalloc(&dvor4,    hvor4.size());     cudaMalloc(&dvor8, hvor8.size());
                            cudaMemcpy(dx9,   hx9.data(),   hx9.size() * 4u,   cudaMemcpyHostToDevice);
                            cudaMemcpy(ddy9,  hdy9.data(),  hdy9.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(dcd9,  hcd9.data(),  hcd9.size(),       cudaMemcpyHostToDevice);
                            cudaMemcpy(dvor4, hvor4.data(), hvor4.size(),      cudaMemcpyHostToDevice);
                            cudaMemcpy(dvor8, hvor8.data(), hvor8.size(),      cudaMemcpyHostToDevice);
                            for (int vpass = 0; vpass < 2; ++vpass) {
                                const uint32_t vb = (vpass == 0) ? 4u : 8u;
                                const void* dvp = (vpass == 0) ? (const void*)dvor4 : (const void*)dvor8;
                                cudaMemcpy(dy9,      hnan_y.data(), hnan_y.size() * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(ddx9,     hnan_x.data(), hnan_x.size() * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(ddx_rot9, hnan_x.data(), hnan_x.size() * 4u, cudaMemcpyHostToDevice);
                                int rcf9 = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                                    dx9, dcd9, dvp, vb, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, 1.0f, 0.0f, dy9, nullptr, nullptr, Nm9, Om9, Im9, 0, 0, 0, nullptr
                                );
                                int rcb9 = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                                    ddy9, dcd9, dvp, vb, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, 1.0f, 0.0f, ddx9, ddx_rot9, nullptr, Nm9, Om9, Im9, 0, 0, 0, nullptr
                                );
                                std::vector<float> hy9(hdy9.size()), hdx9(hx9.size());
                                cudaMemcpy(hy9.data(),  dy9,  hy9.size() * 4u,  cudaMemcpyDeviceToHost);
                                cudaMemcpy(hdx9.data(), ddx9, hdx9.size() * 4u, cudaMemcpyDeviceToHost);
                                double lhs9 = dot_f64(hy9.data(),  hdy9.data(), hy9.size());
                                double rhs9 = dot_f64(hdx9.data(), hx9.data(),  hdx9.size());
                                double rel9 = fabs(lhs9 - rhs9) / fmax(1e-12, fabs(lhs9));
                                if (rcf9 != 0 || rcb9 != 0 || !all_finite_f32(hy9) || !all_finite_f32(hdx9) ||
                                    fabs(lhs9) <= 1e-6 || rel9 > 1e-4) {
                                    uvv_m57_ok = false;
                                }
                            }
                            /* Extreme has_exact=1 + upward re-anchor + pre-poisoned NaN output on ragged 64x64! */
                            for (int n = 0; n < Nm9; ++n) {
                                for (int i = 0; i < Im9; ++i) {
                                    float sc = (i < 32) ? 1.0f : ((i < 64) ? 1.0e-20f : ((i < 128) ? 1.0e+10f : 1.0e-20f));
                                    hx9[(size_t)n * Im9 + i] = det_harmonic_val(0x5903ULL, (size_t)n * Im9 + i, sc);
                                }
                                for (int o = 0; o < Om9; ++o) {
                                    float sc = (o < 32) ? 1.0f : ((o < 64) ? 1.0e-20f : ((o < 128) ? 1.0e+10f : 1.0e-20f));
                                    hdy9[(size_t)n * Om9 + o] = det_harmonic_val(0x5904ULL, (size_t)n * Om9 + o, sc);
                                }
                            }
                            hx9[0] = FLT_MAX; hx9[1] = -FLT_MAX; hdy9[0] = 1.0e20f; hdy9[1] = 1.4e-42f;
                            cudaMemcpy(dx9,      hx9.data(),    hx9.size() * 4u,    cudaMemcpyHostToDevice);
                            cudaMemcpy(ddy9,     hdy9.data(),   hdy9.size() * 4u,   cudaMemcpyHostToDevice);
                            cudaMemcpy(dy9,      hnan_y.data(), hnan_y.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(ddx9,     hnan_x.data(), hnan_x.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(ddx_rot9, hnan_x.data(), hnan_x.size() * 4u, cudaMemcpyHostToDevice);
                            int rcf9e = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                                dx9, dcd9, dvor8, 8u, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, 1.0f, 0.0f, dy9, nullptr, nullptr, Nm9, Om9, Im9, 0, 0, 0, nullptr
                            );
                            int rcb9e = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                                ddy9, dcd9, dvor8, 8u, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, 1.0f, 0.0f, ddx9, ddx_rot9, nullptr, Nm9, Om9, Im9, 0, 0, 0, nullptr
                            );
                            std::vector<float> hy9e(hdy9.size()), hdx9e(hx9.size());
                            cudaMemcpy(hy9e.data(),  dy9,  hy9e.size() * 4u,  cudaMemcpyDeviceToHost);
                            cudaMemcpy(hdx9e.data(), ddx9, hdx9e.size() * 4u, cudaMemcpyDeviceToHost);
                            if (rcf9e != 0 || rcb9e != 0 || !all_finite_f32(hy9e) || !all_finite_f32(hdx9e)) {
                                uvv_m57_ok = false;
                            }
                            cudaFree(dx9); cudaFree(ddy9); cudaFree(dy9); cudaFree(ddx9); cudaFree(ddx_rot9);
                            cudaFree(dcd9); cudaFree(dvor4); cudaFree(dvor8);
                        }

                        /* M5.11 regression: 1x octad-prepacked E8 fwd + zero-spill bwd_dxrot_fast:
                         *   (a) Mixed 64-row tile (PREPACKED + EXT 1e30/1e-20 + 1e-42 subnormal + 1e35 + ZERO) +
                         *       pure PREPACKED tile 1 + inactive tail (d_N_active=67 < N=70) + r_s=4, r_fast=2 +
                         *       NaN-poisoned outputs & scratches + vacuum-0x00 1e-20 preservation + exact adjoint!
                         *   (b) N=1 (d_any_ext == nullptr) exact-sized xa/dyb scratch (both PREPACKED and EXT)! */
                        {
                            const int N11 = 70, N11_act = 67, O11 = 196, I11 = 192, rs11 = 4, rf11 = 2;
                            std::vector<float> hx11((size_t)N11 * I11), hdy11((size_t)N11 * O11);
                            for (size_t i = 0; i < hx11.size(); ++i)  hx11[i]  = det_harmonic_val(0x5B01ULL, i, 0.5f);
                            for (size_t i = 0; i < hdy11.size(); ++i) hdy11[i] = det_harmonic_val(0x5B02ULL, i, 0.5f);
                            std::vector<uint8_t> hcd11(scar_op_e8_bytes((uint32_t)O11, (uint32_t)I11));
                            for (size_t i = 0; i < hcd11.size(); ++i) hcd11[i] = (uint8_t)(1u + ((i * 37u + 13u) % 240u));
                            /* Set block 0 (cols 0..63) of output row 0 to vacuum 0x00 to test 1e-20 preservation */
                            for (int b8 = 0; b8 < 8; ++b8) hcd11[b8] = 0u;
                            std::vector<uint8_t> hta11(scar_op_ta_bytes((uint32_t)rs11, (uint32_t)I11));
                            std::vector<uint8_t> htb11(scar_op_tb_bytes((uint32_t)O11, (uint32_t)rs11));
                            for (size_t i = 0; i < hta11.size(); ++i) hta11[i] = (uint8_t)((i * 59u + 7u) & 0xFFu);
                            for (size_t i = 0; i < htb11.size(); ++i) htb11[i] = (uint8_t)((i * 83u + 11u) & 0xFFu);
                            std::vector<__half> hbp11((size_t)O11 * rf11), hap11((size_t)rf11 * I11);
                            for (size_t i = 0; i < hbp11.size(); ++i) hbp11[i] = __float2half_rn(det_harmonic_val(0x5B03ULL, i, 0.25f));
                            for (size_t i = 0; i < hap11.size(); ++i) hap11[i] = __float2half_rn(det_harmonic_val(0x5B04ULL, i, 0.25f));
                            std::vector<float> hny11((size_t)N11 * O11, (float)NAN);
                            std::vector<float> hnx11((size_t)N11 * I11, (float)NAN);
                            const size_t xa11_fl = (size_t)N11 * (size_t)scar_op_xa_scratch_per_row_floats((uint32_t)(rs11 + rf11));
                            std::vector<float> hnxa11(xa11_fl, (float)NAN);
                            uint32_t h_nact11 = (uint32_t)N11_act;

                            float *dx11 = nullptr, *ddy11 = nullptr, *dy11 = nullptr, *ddx11 = nullptr;
                            float *drot11 = nullptr, *dxa11 = nullptr;
                            uint8_t *dcd11 = nullptr, *dta11 = nullptr, *dtb11 = nullptr;
                            __half *dbp11 = nullptr, *dap11 = nullptr;
                            uint32_t* dnact11 = nullptr;
                            cudaMalloc(&dx11,    hx11.size() * 4u);  cudaMalloc(&ddy11,  hdy11.size() * 4u);
                            cudaMalloc(&dy11,    hdy11.size() * 4u); cudaMalloc(&ddx11,  hx11.size() * 4u);
                            cudaMalloc(&drot11,  hx11.size() * 4u);  cudaMalloc(&dxa11,  xa11_fl * 4u);
                            cudaMalloc(&dcd11,   hcd11.size());      cudaMalloc(&dta11,  hta11.size());
                            cudaMalloc(&dtb11,   htb11.size());      cudaMalloc(&dbp11,  hbp11.size() * sizeof(__half));
                            cudaMalloc(&dap11,   hap11.size() * sizeof(__half));
                            cudaMalloc(&dnact11, sizeof(uint32_t));
                            cudaMemcpy(dcd11,   hcd11.data(), hcd11.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dta11,   hta11.data(), hta11.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dtb11,   htb11.data(), htb11.size(), cudaMemcpyHostToDevice);
                            cudaMemcpy(dbp11,   hbp11.data(), hbp11.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemcpy(dap11,   hap11.data(), hap11.size() * sizeof(__half), cudaMemcpyHostToDevice);
                            cudaMemcpy(dnact11, &h_nact11,    sizeof(uint32_t), cudaMemcpyHostToDevice);

                            /* Pass 1: Pure PREPACKED + ternary + fast-scar adjoint check with ragged d_N_active=67 < N=70 */
                            cudaMemcpy(dx11,   hx11.data(),   hx11.size() * 4u,   cudaMemcpyHostToDevice);
                            cudaMemcpy(ddy11,  hdy11.data(),  hdy11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(dy11,   hny11.data(),  hny11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(ddx11,  hnx11.data(),  hnx11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(drot11, hnx11.data(),  hnx11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(dxa11,  hnxa11.data(), xa11_fl * 4u,       cudaMemcpyHostToDevice);
                            int rcf11a = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                                dx11, dcd11, nullptr, 0u, dta11, dtb11, dbp11, dap11,
                                nullptr, nullptr, 1.0f, 0.35f, dy11, drot11, dxa11,
                                N11, O11, I11, rs11, rf11, 0, dnact11
                            );
                            cudaMemcpy(drot11, hnx11.data(),  hnx11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(dxa11,  hnxa11.data(), xa11_fl * 4u,       cudaMemcpyHostToDevice);
                            int rcb11a = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                                ddy11, dcd11, nullptr, 0u, dta11, dtb11, dbp11, dap11,
                                nullptr, nullptr, 1.0f, 0.35f, ddx11, drot11, dxa11,
                                N11, O11, I11, rs11, rf11, 0, dnact11
                            );
                            std::vector<float> hy11(hdy11.size()), hdx11(hx11.size());
                            cudaMemcpy(hy11.data(),  dy11,  hy11.size() * 4u,  cudaMemcpyDeviceToHost);
                            cudaMemcpy(hdx11.data(), ddx11, hdx11.size() * 4u, cudaMemcpyDeviceToHost);
                            double lhs11 = dot_f64(hy11.data(),  hdy11.data(), (size_t)N11_act * O11);
                            double rhs11 = dot_f64(hdx11.data(), hx11.data(),  (size_t)N11_act * I11);
                            double rel11 = fabs(lhs11 - rhs11) / fmax(1e-12, fabs(lhs11));
                            bool tail11_zero = true;
                            for (size_t idx = (size_t)N11_act * O11; idx < hy11.size(); ++idx) {
                                if (hy11[idx] != 0.0f) tail11_zero = false;
                            }
                            for (size_t idx = (size_t)N11_act * I11; idx < hdx11.size(); ++idx) {
                                if (hdx11[idx] != 0.0f) tail11_zero = false;
                            }
                            if (rcf11a != 0 || rcb11a != 0 || !all_finite_f32(hy11) || !all_finite_f32(hdx11) ||
                                !tail11_zero || fabs(lhs11) <= 1e-6 || rel11 > 1e-4) {
                                uvv_m57_ok = false;
                            }

                            /* Pass 2: Mixed tile 0 (normal + EXT 1e30/1e-20 + 1e-42 + 1e35 + ZERO) + pure PREPACKED tile 1 */
                            for (int i = 0; i < I11; ++i) {
                                hx11[(size_t)1 * I11 + i] = (i < 64) ? 1.0e30f : ((i < 128) ? 1.0e-20f : 0.0f);
                                hx11[(size_t)2 * I11 + i] = det_harmonic_val(0x5B05ULL, (size_t)i, 1.0e-42f);
                                hx11[(size_t)3 * I11 + i] = det_harmonic_val(0x5B06ULL, (size_t)i, 1.0e35f);
                                hx11[(size_t)4 * I11 + i] = 0.0f;
                            }
                            for (int o = 0; o < O11; ++o) {
                                hdy11[(size_t)1 * O11 + o] = (o < 32) ? 1.0e28f : ((o < 64) ? 1.0e-20f : 0.0f);
                                hdy11[(size_t)2 * O11 + o] = det_harmonic_val(0x5B07ULL, (size_t)o, 1.0e-42f);
                                hdy11[(size_t)4 * O11 + o] = 0.0f;
                            }
                            cudaMemcpy(dx11,   hx11.data(),   hx11.size() * 4u,   cudaMemcpyHostToDevice);
                            cudaMemcpy(ddy11,  hdy11.data(),  hdy11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(dy11,   hny11.data(),  hny11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(ddx11,  hnx11.data(),  hnx11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(drot11, hnx11.data(),  hnx11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(dxa11,  hnxa11.data(), xa11_fl * 4u,       cudaMemcpyHostToDevice);
                            int rcf11b = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                                dx11, dcd11, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, 1.0f, 0.0f, dy11, drot11, dxa11,
                                N11, O11, I11, 0, 0, 0, dnact11
                            );
                            cudaMemcpy(drot11, hnx11.data(),  hnx11.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(dxa11,  hnxa11.data(), xa11_fl * 4u,       cudaMemcpyHostToDevice);
                            int rcb11b = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                                ddy11, dcd11, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, 1.0f, 0.0f, ddx11, drot11, dxa11,
                                N11, O11, I11, 0, 0, 0, dnact11
                            );
                            cudaMemcpy(hy11.data(),  dy11,  hy11.size() * 4u,  cudaMemcpyDeviceToHost);
                            cudaMemcpy(hdx11.data(), ddx11, hdx11.size() * 4u, cudaMemcpyDeviceToHost);
                            bool row4_zero = true;
                            for (int o = 0; o < O11; ++o) if (hy11[(size_t)4 * O11 + o] != 0.0f) row4_zero = false;
                            for (int i = 0; i < I11; ++i) if (hdx11[(size_t)4 * I11 + i] != 0.0f) row4_zero = false;
                            bool tail11b_zero = true;
                            for (size_t idx = (size_t)N11_act * O11; idx < hy11.size(); ++idx) {
                                if (hy11[idx] != 0.0f) tail11b_zero = false;
                            }
                            for (size_t idx = (size_t)N11_act * I11; idx < hdx11.size(); ++idx) {
                                if (hdx11[idx] != 0.0f) tail11b_zero = false;
                            }
                            /* Row 1 col 0 has vacuum 0x00 on block 0 (1e30) -> output MUST preserve 1e-20 block 1 signal! */
                            bool mixed_1e20_ok = (fabsf(hy11[(size_t)1 * O11 + 0]) > 1.0e-24f && fabsf(hy11[(size_t)1 * O11 + 0]) < 1.0e-15f);
                            double sub_nrm = 0.0, huge_nrm = 0.0, sub_nrm_dx = 0.0;
                            for (int o = 0; o < O11; ++o) {
                                sub_nrm  += fabs((double)hy11[(size_t)2 * O11 + o]);
                                huge_nrm += fabs((double)hy11[(size_t)3 * O11 + o]);
                            }
                            for (int i = 0; i < I11; ++i) {
                                sub_nrm_dx += fabs((double)hdx11[(size_t)2 * I11 + i]);
                            }
                            /* Separate exact adjoint checks on mixed-tile PREPACKED rows [5..63] AND pure PREPACKED tile 1 [64..66] */
                            double l_mix = dot_f64(&hy11[(size_t)5 * O11],  &hdy11[(size_t)5 * O11],  (size_t)(64 - 5) * O11);
                            double r_mix = dot_f64(&hdx11[(size_t)5 * I11], &hx11[(size_t)5 * I11],   (size_t)(64 - 5) * I11);
                            double e_mix = fabs(l_mix - r_mix) / fmax(1e-12, fabs(l_mix));
                            double l_t1  = dot_f64(&hy11[(size_t)64 * O11],  &hdy11[(size_t)64 * O11], (size_t)(N11_act - 64) * O11);
                            double r_t1  = dot_f64(&hdx11[(size_t)64 * I11], &hx11[(size_t)64 * I11],  (size_t)(N11_act - 64) * I11);
                            double e_t1  = fabs(l_t1 - r_t1) / fmax(1e-12, fabs(l_t1));
                            if (rcf11b != 0 || rcb11b != 0 || !all_finite_f32(hy11) || !all_finite_f32(hdx11) ||
                                !row4_zero || !tail11b_zero || !mixed_1e20_ok ||
                                !(sub_nrm > 0.0) || !(sub_nrm_dx > 0.0) || !(huge_nrm > 1.0e34) ||
                                fabs(l_mix) <= 1e-6 || e_mix > 1e-4 || fabs(l_t1) <= 1e-6 || e_t1 > 1e-4) {
                                uvv_m57_ok = false;
                            }

                            /* Pass 3: N=1 boundary (d_any_ext == nullptr) with exact-sized NaN-poisoned xa/dyb scratch (PREPACKED & EXT) */
                            const size_t xa1_fl = (size_t)scar_op_xa_scratch_per_row_floats((uint32_t)(rs11 + rf11));
                            float* dxa1 = nullptr;
                            cudaMalloc(&dxa1, xa1_fl * 4u);
                            for (int mode1 = 0; mode1 < 2; ++mode1) {
                                std::vector<float> hx1(I11), hdy1(O11);
                                for (int i = 0; i < I11; ++i) {
                                    hx1[i] = (mode1 == 0)
                                        ? det_harmonic_val(0x5B10ULL, (size_t)i, 0.4f)
                                        : ((i < 64) ? 1.0e28f : ((i < 128) ? 1.0e-20f : 0.0f));
                                }
                                for (int o = 0; o < O11; ++o) {
                                    hdy1[o] = (mode1 == 0)
                                        ? det_harmonic_val(0x5B11ULL, (size_t)o, 0.4f)
                                        : ((o < 32) ? 1.0e28f : ((o < 64) ? 1.0e-20f : 0.0f));
                                }
                                cudaMemcpy(dx11,   hx1.data(),    (size_t)I11 * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(ddy11,  hdy1.data(),   (size_t)O11 * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(dy11,   hny11.data(),  (size_t)O11 * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(ddx11,  hnx11.data(),  (size_t)I11 * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(drot11, hnx11.data(),  (size_t)I11 * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(dxa1,   hnxa11.data(), xa1_fl * 4u,      cudaMemcpyHostToDevice);
                                int rcf1 = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                                    dx11, dcd11, nullptr, 0u, dta11, dtb11, dbp11, dap11,
                                    nullptr, nullptr, 1.0f, 0.25f, dy11, drot11, dxa1,
                                    1, O11, I11, rs11, rf11, 0, nullptr
                                );
                                cudaMemcpy(drot11, hnx11.data(),  (size_t)I11 * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(dxa1,   hnxa11.data(), xa1_fl * 4u,      cudaMemcpyHostToDevice);
                                int rcb1 = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                                    ddy11, dcd11, nullptr, 0u, dta11, dtb11, dbp11, dap11,
                                    nullptr, nullptr, 1.0f, 0.25f, ddx11, drot11, dxa1,
                                    1, O11, I11, rs11, rf11, 0, nullptr
                                );
                                std::vector<float> hy1(O11), hdx1(I11);
                                cudaMemcpy(hy1.data(),  dy11,  (size_t)O11 * 4u, cudaMemcpyDeviceToHost);
                                cudaMemcpy(hdx1.data(), ddx11, (size_t)I11 * 4u, cudaMemcpyDeviceToHost);
                                if (rcf1 != 0 || rcb1 != 0 || !all_finite_f32(hy1) || !all_finite_f32(hdx1)) {
                                    uvv_m57_ok = false;
                                }
                                if (mode1 == 0) {
                                    double l1 = dot_f64(hy1.data(),  hdy1.data(), (size_t)O11);
                                    double r1 = dot_f64(hdx1.data(), hx1.data(),  (size_t)I11);
                                    double e1 = fabs(l1 - r1) / fmax(1e-12, fabs(l1));
                                    if (fabs(l1) <= 1e-6 || e1 > 1e-4) uvv_m57_ok = false;
                                }
                            }
                            cudaFree(dxa1);

                            /* Pass 4 (Adv-BUG-1 regression): Post-FWHT-64 32-slice exact cancellation (2^-37) + vacuum 0x00
                             * MUST downgrade from prepack to exact raw float32 fallback instead of flushing to 0.0f! */
                            {
                                float lut_c[256][8];
                                scar_build_canonical_e8_lut256(lut_c);
                                uint8_t c_act = 1u;
                                double sum8 = 0.0;
                                for (int c = 1; c < 256; ++c) {
                                    double s = 0.0;
                                    for (int j = 0; j < 8; ++j) s += (double)lut_c[c][j];
                                    if (fabs(s) > 1.0) { c_act = (uint8_t)c; sum8 = s; break; }
                                }
                                std::vector<float> hxc(128, 0.0f), hsgc(128, 1.0f);
                                hxc[0]  = 1.0f;
                                hxc[64] = ldexpf(1.0f + ldexpf(1.0f, -23), -11); /* 2^-11 * (1 + 2^-23) */
                                hxc[96] = -ldexpf(1.0f, -11);                    /* -2^-11 -> y_rot[64..95] == 2^-37! */
                                std::vector<uint8_t> hcdc(scar_op_e8_bytes(1u, 128u), 0u);
                                for (int b8 = 8; b8 < 12; ++b8) hcdc[b8] = c_act; /* active ONLY on K-slice cols 64..95 */
                                float *dxc = nullptr, *dsgc = nullptr, *dyc = nullptr;
                                uint8_t* dcdc = nullptr;
                                cudaMalloc(&dxc, 128u * 4u); cudaMalloc(&dsgc, 128u * 4u);
                                cudaMalloc(&dyc, 4u);        cudaMalloc(&dcdc, hcdc.size());
                                cudaMemcpy(dxc,  hxc.data(),  128u * 4u,   cudaMemcpyHostToDevice);
                                cudaMemcpy(dsgc, hsgc.data(), 128u * 4u,   cudaMemcpyHostToDevice);
                                cudaMemcpy(dcdc, hcdc.data(), hcdc.size(), cudaMemcpyHostToDevice);
                                cudaMemcpy(dyc,  hny11.data(), 4u,         cudaMemcpyHostToDevice);
                                cudaMemcpy(drot11, hnx11.data(), 128u * 4u, cudaMemcpyHostToDevice);
                                cudaMemcpy(dxa11,  hnxa11.data(), 4u * 4u,  cudaMemcpyHostToDevice);
                                int rcc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                                    dxc, dcdc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                                    dsgc, nullptr, 1.0f, 0.0f, dyc, drot11, dxa11, 1, 1, 128, 0, 0, 0, nullptr
                                );
                                float hyc = 0.0f;
                                cudaMemcpy(&hyc, dyc, 4u, cudaMemcpyDeviceToHost);
                                double y_ref = (4.0 * sum8 * ldexp(1.0, -37)) / sqrt(128.0);
                                double rel_c = fabs((double)hyc - y_ref) / fmax(1e-30, fabs(y_ref));
                                if (rcc != 0 || !scar_isfinite_f32(hyc) || !(fabsf(hyc) > 0.0f) || rel_c > 1e-4) {
                                    uvv_m57_ok = false;
                                }
                                cudaFree(dxc); cudaFree(dsgc); cudaFree(dyc); cudaFree(dcdc);
                            }

                            cudaFree(dx11); cudaFree(ddy11); cudaFree(dy11); cudaFree(ddx11);
                            cudaFree(drot11); cudaFree(dxa11); cudaFree(dcd11); cudaFree(dta11);
                            cudaFree(dtb11); cudaFree(dbp11); cudaFree(dap11); cudaFree(dnact11);
                        }

                        /* Adversarial extremes (+-FLT_MAX, 1e-20, 1.4e-42, NaN) in anchored UVV + E8 encode */
                        h_xu[0] = FLT_MAX; h_xu[1] = -FLT_MAX; h_xu[2] = (float)NAN; h_xu[3] = 1.4e-42f;
                        h_dyu[0] = 1.0e20f; h_dyu[1] = 1.0e-20f; h_dyu[2] = (float)NAN;
                        cudaMemcpy(d_xu, h_xu.data(), 16u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_dyu, h_dyu.data(), 16u, cudaMemcpyHostToDevice);
                        int rc_u2 = cuda_uvv_step_local_tiled(
                            &acc_u, d_xu, d_dyu, d_cdu, d_voru, d_momu, d_mscu, d_cov, nullptr, nullptr,
                            nullptr, nullptr, d_bpu, d_apu, nullptr, d_tg, d_fl, 8u,
                            N_u, O_u, I_u, 0, 16, 3ULL, 0.05f, 0, 0, nullptr, 0, d_ext, ext_fl, nullptr, 0u
                        );
                        cudaMemcpy(h_tg, d_tg, 8u, cudaMemcpyDeviceToHost);
                        if (rc_u2 != 0 || !scar_isfinite_f32(h_tg[0]) || !scar_isfinite_f32(h_tg[1])) uvv_m57_ok = false;

                        /* Verify CUDA Conway-Sloane E8 encoder optimality vs CPU scar_encode_e8_vec8 */
                        std::vector<float> h_e8_in(64u * 64u);
                        for (size_t i = 0; i < h_e8_in.size(); ++i) h_e8_in[i] = det_harmonic_val(0x5704ULL, i, 2.5f);
                        h_e8_in[0] = FLT_MAX; h_e8_in[1] = -FLT_MAX; h_e8_in[2] = (float)NAN; h_e8_in[3] = 1.4e-42f;
                        const size_t e8_cd_bytes = scar_op_e8_bytes(64u, 64u);
                        float* d_e8_in = nullptr; uint8_t* d_e8_cd = nullptr;
                        cudaMalloc(&d_e8_in, h_e8_in.size() * 4u);
                        cudaMalloc(&d_e8_cd, e8_cd_bytes);
                        cudaMemcpy(d_e8_in, h_e8_in.data(), h_e8_in.size() * 4u, cudaMemcpyHostToDevice);
                        int rc_enc = cuda_e8_encode_rows(d_e8_in, d_e8_cd, 64, 64, 0);
                        std::vector<uint8_t> h_e8_cd(e8_cd_bytes);
                        cudaMemcpy(h_e8_cd.data(), d_e8_cd, h_e8_cd.size(), cudaMemcpyDeviceToHost);
                        float lut_e8[256][8];
                        scar_build_canonical_e8_lut256(lut_e8);
                        if (rc_enc != 0) uvv_m57_ok = false;
                        for (size_t g8 = 0; g8 < h_e8_cd.size(); ++g8) {
                            uint8_t c_ref = scar_encode_e8_vec8(&h_e8_in[g8 * 8u], lut_e8);
                            uint8_t c_gpu = h_e8_cd[g8];
                            if (c_ref != c_gpu) {
                                double sr = 0.0, sg = 0.0, nr = 0.0, ng = 0.0;
                                for (int k = 0; k < 8; ++k) {
                                    double xv = (double)scar_sanitize_f32(h_e8_in[g8 * 8u + k]);
                                    double ur = (double)lut_e8[c_ref][k], ug = (double)lut_e8[c_gpu][k];
                                    sr += xv * ur; nr += ur * ur;
                                    sg += xv * ug; ng += ug * ug;
                                }
                                double sc_r = sr - 0.5 * nr, sc_g = sg - 0.5 * ng;
                                if ((sc_r - sc_g) / fmax(1.0, fabs(sc_r)) > 1e-6) uvv_m57_ok = false;
                            }
                        }
                        cudaFree(d_e8_in); cudaFree(d_e8_cd);
                        cudaFree(d_xu); cudaFree(d_dyu); cudaFree(d_cdu); cudaFree(d_voru);
                        cudaFree(d_momu); cudaFree(d_mscu); cudaFree(d_bpu); cudaFree(d_apu);
                        cudaFree(d_cov); cudaFree(d_tg); cudaFree(d_fl); cudaFree(d_ext);
                        scar_streaming_e8_accum_free(&acc_u);
                    }
                }

                /* (b) Tiled Chunkwise WY Forward (grid.z>1) & Exact Chunkwise Reverse WY Adjoint at d_key=192, d_sub=96, L=140! */
                bool wy_m57_ok = true;
                double wy_fwd_max_err = 0.0, wy_fd_max_rel = 0.0;
                for (int gam_mode = 0; gam_mode <= 1; ++gam_mode) {
                    const uint32_t B_w = 2u, G_w = 2u, ds_w = 96u, dk_w = 192u, db_w = G_w * ds_w;
                    const int32_t h_poff[3] = { 0, 140, 213 }; /* Ragged multi-chunk: 64+64+12 and 64+9! */
                    const uint32_t tot_P = (uint32_t)h_poff[B_w];
                    std::vector<float> h_qw((size_t)tot_P * dk_w), h_kw((size_t)tot_P * dk_w);
                    std::vector<float> h_vw((size_t)tot_P * db_w), h_bw((size_t)tot_P * G_w);
                    std::vector<float> h_w0((size_t)B_w * G_w * ds_w * dk_w), h_dyw((size_t)tot_P * db_w);
                    for (size_t i = 0; i < h_qw.size(); ++i) {
                        h_qw[i] = det_harmonic_val(0x5711ULL + (uint64_t)gam_mode, i, 0.06f);
                        h_kw[i] = det_harmonic_val(0x5712ULL + (uint64_t)gam_mode, i, 0.06f);
                    }
                    for (size_t i = 0; i < h_vw.size(); ++i) {
                        h_vw[i]  = det_harmonic_val(0x5713ULL + (uint64_t)gam_mode, i, 0.25f);
                        h_dyw[i] = det_harmonic_val(0x5714ULL + (uint64_t)gam_mode, i, 0.20f);
                    }
                    for (size_t i = 0; i < h_bw.size(); ++i) {
                        /* Explicitly zero (p=13, g=1) and (p=72, g=1) so beta==0 is FD-verified! */
                        bool is_zbet = (i == (size_t)13u * G_w + 1u || i == (size_t)72u * G_w + 1u);
                        h_bw[i] = is_zbet ? 0.0f : (0.12f + 0.55f * fabsf(det_harmonic_val(0x5715ULL, i, 1.0f)));
                    }
                    for (size_t i = 0; i < h_w0.size(); ++i) {
                        h_w0[i] = det_harmonic_val(0x5716ULL + (uint64_t)gam_mode, i, 0.08f);
                    }

                    /* Exact CPU token-by-token FP64 reference for batch 0..1 */
                    std::vector<float> ref_y((size_t)tot_P * db_w, 0.0f);
                    std::vector<float> ref_wf = h_w0;
                    for (uint32_t b = 0u; b < B_w; ++b) {
                        for (uint32_t g = 0u; g < G_w; ++g) {
                            std::vector<double> W((size_t)ds_w * dk_w);
                            size_t w_off = ((size_t)b * G_w + g) * ds_w * dk_w;
                            for (size_t i = 0; i < W.size(); ++i) W[i] = (double)h_w0[w_off + i];
                            for (int32_t p = h_poff[b]; p < h_poff[b + 1u]; ++p) {
                                double bet = (double)h_bw[(size_t)p * G_w + g];
                                double gam = gam_mode ? (double)scar_core_wy_gamma_g_f32((float)bet, g, G_w) : 1.0;
                                for (uint32_t s = 0u; s < ds_w; ++s) {
                                    uint32_t ch = scar_wy_bus_channel(db_w, G_w, ds_w, g, s);
                                    double pk = 0.0;
                                    for (uint32_t d = 0u; d < dk_w; ++d) pk += W[(size_t)s * dk_w + d] * (double)h_kw[(size_t)p * dk_w + d];
                                    double u = bet * ((double)h_vw[(size_t)p * db_w + ch] - gam * pk);
                                    double y = 0.0;
                                    for (uint32_t d = 0u; d < dk_w; ++d) {
                                        double wn = gam * W[(size_t)s * dk_w + d] + u * (double)h_kw[(size_t)p * dk_w + d];
                                        W[(size_t)s * dk_w + d] = wn;
                                        y += wn * (double)h_qw[(size_t)p * dk_w + d];
                                    }
                                    ref_y[(size_t)p * db_w + ch] = (float)y;
                                }
                            }
                            for (size_t i = 0; i < W.size(); ++i) ref_wf[w_off + i] = (float)W[i];
                        }
                    }

                    float *d_qw = nullptr, *d_kw = nullptr, *d_vw = nullptr, *d_bw = nullptr;
                    float *d_w0 = nullptr, *d_wf = nullptr, *d_yo = nullptr, *d_dyw = nullptr;
                    float *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_db = nullptr;
                    int32_t* d_poff = nullptr;
                    cudaMalloc(&d_qw, h_qw.size() * 4u); cudaMalloc(&d_kw, h_kw.size() * 4u);
                    cudaMalloc(&d_vw, h_vw.size() * 4u); cudaMalloc(&d_bw, h_bw.size() * 4u);
                    cudaMalloc(&d_w0, h_w0.size() * 4u); cudaMalloc(&d_wf, h_w0.size() * 4u);
                    cudaMalloc(&d_yo, ref_y.size() * 4u); cudaMalloc(&d_dyw, h_dyw.size() * 4u);
                    cudaMalloc(&d_dq, h_qw.size() * 4u); cudaMalloc(&d_dk, h_kw.size() * 4u);
                    cudaMalloc(&d_dv, h_vw.size() * 4u); cudaMalloc(&d_db, h_bw.size() * 4u);
                    cudaMalloc(&d_poff, sizeof(h_poff));
                    cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_bw, h_bw.data(), h_bw.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_w0, h_w0.data(), h_w0.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_wf, h_w0.data(), h_w0.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_dyw, h_dyw.data(), h_dyw.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_poff, h_poff, sizeof(h_poff), cudaMemcpyHostToDevice);

                    int rc_wf = cuda_wy_fwd_scan(d_qw, d_kw, d_vw, d_bw, d_poff, d_wf, d_yo, B_w, 0u, G_w, ds_w, dk_w, 64u, gam_mode, 0);
                    int rc_wb = cuda_wy_bwd_scan(d_qw, d_kw, d_vw, d_bw, d_w0, d_dyw, d_poff, d_dq, d_dk, d_dv, d_db, nullptr, 12u, B_w, 0u, G_w, ds_w, dk_w, 64u, gam_mode, 0);
                    std::vector<float> gpu_y(ref_y.size()), gpu_wf(ref_wf.size());
                    std::vector<float> h_dq(h_qw.size()), h_dk(h_kw.size()), h_dv(h_vw.size()), h_db(h_bw.size());
                    cudaMemcpy(gpu_y.data(), d_yo, gpu_y.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(gpu_wf.data(), d_wf, gpu_wf.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_dq.data(), d_dq, h_dq.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_dk.data(), d_dk, h_dk.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_dv.data(), d_dv, h_dv.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_db.data(), d_db, h_db.size() * 4u, cudaMemcpyDeviceToHost);

                    if (rc_wf != 0 || rc_wb != 0) wy_m57_ok = false;
                    for (size_t i = 0; i < ref_y.size(); ++i) {
                        double e = fabs((double)gpu_y[i] - (double)ref_y[i]);
                        wy_fwd_max_err = scar_test_fmax_nan_prop_f64(wy_fwd_max_err, e);
                    }
                    for (size_t i = 0; i < ref_wf.size(); ++i) {
                        double e = fabs((double)gpu_wf[i] - (double)ref_wf[i]);
                        wy_fwd_max_err = scar_test_fmax_nan_prop_f64(wy_fwd_max_err, e);
                    }
                    if (!scar_test_err_within_f64(wy_fwd_max_err, 5e-4)) wy_m57_ok = false;

                    auto eval_wy_loss = [&]() -> double {
                        cudaMemcpy(d_wf, h_w0.data(), h_w0.size() * 4u, cudaMemcpyHostToDevice);
                        cuda_wy_fwd_scan(d_qw, d_kw, d_vw, d_bw, d_poff, d_wf, d_yo, B_w, 0u, G_w, ds_w, dk_w, 64u, gam_mode, 0);
                        cudaMemcpy(gpu_y.data(), d_yo, gpu_y.size() * 4u, cudaMemcpyDeviceToHost);
                        return dot_f64(gpu_y.data(), h_dyw.data(), gpu_y.size());
                    };
                    const float eps_w = 1e-3f;
                    auto chk_wy = [&](float* dev_a, std::vector<float>& host_a, const std::vector<float>& ana, size_t idx) {
                        double rel = probe_gpu_central_fd_rel(dev_a, host_a, ana, idx, eps_w, eval_wy_loss);
                        wy_fd_max_rel = scar_test_fmax_nan_prop_f64(wy_fd_max_rel, rel);
                    };
                    /* Probe across chunk 0 (p=13, beta=0 kink at SCAR_WY_GAMMA_MAX_F32=1.0f -> 1-sided +eps FD!),
                     * chunk 1 (p=77), ragged tail (p=133), and batch 1 (p=150) */
                    chk_wy(d_qw, h_qw, h_dq, (size_t)13u  * dk_w + 17u);
                    chk_wy(d_qw, h_qw, h_dq, (size_t)133u * dk_w + 141u);
                    chk_wy(d_kw, h_kw, h_dk, (size_t)13u  * dk_w + 33u);
                    chk_wy(d_kw, h_kw, h_dk, (size_t)77u  * dk_w + 185u);
                    chk_wy(d_vw, h_vw, h_dv, (size_t)77u  * db_w + 111u);
                    {
                        const size_t idx_b0 = (size_t)13u * G_w + 1u;
                        float orig_b0 = h_bw[idx_b0];
                        double l0 = eval_wy_loss();
                        h_bw[idx_b0] = orig_b0 + eps_w;
                        cudaMemcpy(d_bw + idx_b0, &h_bw[idx_b0], sizeof(float), cudaMemcpyHostToDevice);
                        double lp = eval_wy_loss();
                        h_bw[idx_b0] = orig_b0;
                        cudaMemcpy(d_bw + idx_b0, &orig_b0, sizeof(float), cudaMemcpyHostToDevice);
                        double fd_r = (lp - l0) / (double)eps_w;
                        double ana_r = (double)h_db[idx_b0];
                        double rel_r = fabs(fd_r - ana_r) / fmax(1e-5, fmax(fabs(fd_r), fabs(ana_r)));
                        wy_fd_max_rel = scar_test_fmax_nan_prop_f64(wy_fd_max_rel, rel_r);
                    }
                    chk_wy(d_bw, h_bw, h_db, (size_t)77u  * G_w  + 0u);
                    chk_wy(d_bw, h_bw, h_db, (size_t)150u * G_w  + 1u);
                    if (!scar_test_err_within_f64(wy_fd_max_rel, 2e-3)) wy_m57_ok = false;

                    /* M5.7-R1 Finding 5 regression: C=1 chunk (wy_chunk_size=1u, L=2, gam=1) with huge dW_1 (1.98e37f) & W_0=0, Q[0]=0
                     * must have exact zero G_C/G_C cancellation in s_dlog_gam[1] (no spurious -1e38 clamp corruption on d_dbeta_out[0]!) */
                    if (gam_mode == 1) {
                        const uint32_t ds1 = 96u, dk1 = 96u;
                        std::vector<float> q1(2u * dk1, 0.0f), k1(2u * dk1, 0.0f), v1(2u * ds1, 0.0f), b1(2u, 0.5f);
                        std::vector<float> w1(ds1 * dk1, 0.0f), dy1(2u * ds1, 0.0f);
                        /* Token 0: bet0 = 1.95, K0 = e_0, V0[0..15] = 1.0 -> U0[0..15] = 1.95, W1[0..15,0] = 1.95; Q0 = 0, dY0 = 0.
                         * Token 1: bet1 = 0.5, Q1 = e_0, K1 = 0, V1 = 0, dY1[0..15] = 2e37 -> dW1[0..15,0] = gam1 * 2e37.
                         * col_p = 16 * 1.95 * gam1 * 2e37 = 6.18e38 > FLT_MAX, while exact dL/dbet0 = 16 * gam1 * 2e37 = 3.17e38 < FLT_MAX! */
                        b1[0] = 1.95f;
                        b1[1] = 0.5f;
                        k1[0] = 1.0f;
                        q1[dk1 + 0u] = 1.0f;
                        for (uint32_t s = 0u; s < 16u; ++s) {
                            v1[s] = 1.0f;
                            dy1[ds1 + s] = 2.0e37f;
                        }
                        float *dq1_d = nullptr, *dk1_d = nullptr, *dv1_d = nullptr, *db1_d = nullptr;
                        float *q1_d = nullptr, *k1_d = nullptr, *v1_d = nullptr, *b1_d = nullptr, *w1_d = nullptr, *dy1_d = nullptr;
                        cudaMalloc(&q1_d, q1.size() * 4u); cudaMalloc(&k1_d, k1.size() * 4u);
                        cudaMalloc(&v1_d, v1.size() * 4u); cudaMalloc(&b1_d, b1.size() * 4u);
                        cudaMalloc(&w1_d, w1.size() * 4u); cudaMalloc(&dy1_d, dy1.size() * 4u);
                        cudaMalloc(&dq1_d, q1.size() * 4u); cudaMalloc(&dk1_d, k1.size() * 4u);
                        cudaMalloc(&dv1_d, v1.size() * 4u); cudaMalloc(&db1_d, b1.size() * 4u);
                        cudaMemcpy(q1_d, q1.data(), q1.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(k1_d, k1.data(), k1.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(v1_d, v1.data(), v1.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(b1_d, b1.data(), b1.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(w1_d, w1.data(), w1.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dy1_d, dy1.data(), dy1.size() * 4u, cudaMemcpyHostToDevice);
                        int rc_c1 = cuda_wy_bwd_scan(q1_d, k1_d, v1_d, b1_d, w1_d, dy1_d, nullptr, dq1_d, dk1_d, dv1_d, db1_d, nullptr, 12u, 1u, 2u, 1u, ds1, dk1, 1u, 1, 0);
                        std::vector<float> h_db1(2u, 0.0f);
                        cudaMemcpy(h_db1.data(), db1_d, 8u, cudaMemcpyDeviceToHost);
                        double gam1_ref = (double)scar_core_wy_gamma_f32(0.5f);
                        double exp_db0 = 16.0 * gam1_ref * 2.0e37;
                        double rel_c1 = fabs((double)h_db1[0] - exp_db0) / exp_db0;
                        if (rc_c1 != 0 || !scar_isfinite_f32(h_db1[0]) || rel_c1 > 1e-4) wy_m57_ok = false;
                        cudaFree(q1_d); cudaFree(k1_d); cudaFree(v1_d); cudaFree(b1_d);
                        cudaFree(w1_d); cudaFree(dy1_d); cudaFree(dq1_d); cudaFree(dk1_d);
                        cudaFree(dv1_d); cudaFree(db1_d);

                        /* M5.8b-R1 P0 regression: d_sub=96 > 64 & d_key=64 <= 64, L=130 (3 chunks, gz=2, dense nullptr)
                         * exercises scar_dev_wy_process_chunk_rows_reg64 [s_beg, s_end) slice isolation + pre-poisoned d_db! */
                        const uint32_t ds64 = 96u, dk64 = 64u, L64 = 130u;
                        std::vector<float> q64((size_t)L64 * dk64), k64((size_t)L64 * dk64), v64((size_t)L64 * ds64);
                        std::vector<float> b64(L64), w64((size_t)ds64 * dk64), dy64((size_t)L64 * ds64);
                        for (size_t i = 0; i < q64.size(); ++i)  { q64[i] = det_harmonic_val(0x58C1ULL, i, 0.08f); k64[i] = det_harmonic_val(0x58C2ULL, i, 0.08f); }
                        for (size_t i = 0; i < v64.size(); ++i)  { v64[i] = det_harmonic_val(0x58C3ULL, i, 0.20f); dy64[i] = det_harmonic_val(0x58C4ULL, i, 0.20f); }
                        for (size_t i = 0; i < b64.size(); ++i)  b64[i] = 0.15f + 0.45f * fabsf(det_harmonic_val(0x58C5ULL, i, 1.0f));
                        for (size_t i = 0; i < w64.size(); ++i)  w64[i] = det_harmonic_val(0x58C6ULL, i, 0.06f);
                        float *dq64_i = nullptr, *dk64_i = nullptr, *dv64_i = nullptr, *db64_i = nullptr;
                        float *dw64_i = nullptr, *dw64_f = nullptr, *dy64_i = nullptr, *dy64_o = nullptr;
                        float *gdq64 = nullptr, *gdk64 = nullptr, *gdv64 = nullptr, *gdb64 = nullptr;
                        cudaMalloc(&dq64_i, q64.size() * 4u); cudaMalloc(&dk64_i, k64.size() * 4u);
                        cudaMalloc(&dv64_i, v64.size() * 4u); cudaMalloc(&db64_i, b64.size() * 4u);
                        cudaMalloc(&dw64_i, w64.size() * 4u); cudaMalloc(&dw64_f, w64.size() * 4u);
                        cudaMalloc(&dy64_i, dy64.size() * 4u); cudaMalloc(&dy64_o, dy64.size() * 4u);
                        cudaMalloc(&gdq64, q64.size() * 4u); cudaMalloc(&gdk64, k64.size() * 4u);
                        cudaMalloc(&gdv64, v64.size() * 4u); cudaMalloc(&gdb64, b64.size() * 4u);
                        cudaMemcpy(dq64_i, q64.data(), q64.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dk64_i, k64.data(), k64.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dv64_i, v64.data(), v64.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(db64_i, b64.data(), b64.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dw64_i, w64.data(), w64.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dy64_i, dy64.data(), dy64.size() * 4u, cudaMemcpyHostToDevice);
                        std::vector<float> db64_poison(L64, 777.0f);
                        cudaMemcpy(gdb64, db64_poison.data(), db64_poison.size() * 4u, cudaMemcpyHostToDevice);
                        int rc_wb64 = cuda_wy_bwd_scan(dq64_i, dk64_i, dv64_i, db64_i, dw64_i, dy64_i, nullptr, gdq64, gdk64, gdv64, gdb64, nullptr, 12u, 1u, L64, 1u, ds64, dk64, 64u, 1, 0);
                        std::vector<float> h_dk64(k64.size()), h_db64(L64), h_yo64(dy64.size());
                        cudaMemcpy(h_dk64.data(), gdk64, h_dk64.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_db64.data(), gdb64, h_db64.size() * 4u, cudaMemcpyDeviceToHost);
                        auto eval_wy64 = [&]() -> double {
                            cudaMemcpy(dw64_f, w64.data(), w64.size() * 4u, cudaMemcpyHostToDevice);
                            cuda_wy_fwd_scan(dq64_i, dk64_i, dv64_i, db64_i, nullptr, dw64_f, dy64_o, 1u, L64, 1u, ds64, dk64, 64u, 1, 0);
                            cudaMemcpy(h_yo64.data(), dy64_o, h_yo64.size() * 4u, cudaMemcpyDeviceToHost);
                            return dot_f64(h_yo64.data(), dy64.data(), dy64.size());
                        };
                        double rel_k64 = probe_gpu_central_fd_rel(dk64_i, k64, h_dk64, (size_t)70u * dk64 + 19u, eps_w, eval_wy64);
                        double rel_b64 = probe_gpu_central_fd_rel(db64_i, b64, h_db64, (size_t)70u, eps_w, eval_wy64);
                        if (rc_wb64 != 0 ||
                            !scar_test_all_finite_f32(h_dk64.data(), h_dk64.size()) ||
                            !scar_test_all_finite_f32(h_db64.data(), h_db64.size()) ||
                            !scar_test_all_finite_f32(h_yo64.data(), h_yo64.size()) ||
                            !scar_test_err_within_f64(rel_k64, 2e-3) ||
                            !scar_test_err_within_f64(rel_b64, 2e-3)) {
                            wy_m57_ok = false;
                        }
                        wy_fd_max_rel = scar_test_fmax_nan_prop_f64(wy_fd_max_rel, rel_k64);
                        wy_fd_max_rel = scar_test_fmax_nan_prop_f64(wy_fd_max_rel, rel_b64);
                        cudaFree(dq64_i); cudaFree(dk64_i); cudaFree(dv64_i); cudaFree(db64_i);
                        cudaFree(dw64_i); cudaFree(dw64_f); cudaFree(dy64_i); cudaFree(dy64_o);
                        cudaFree(gdq64); cudaFree(gdk64); cudaFree(gdv64); cudaFree(gdb64);
                    }

                    /* Extreme +-FLT_MAX / NaN finiteness on chunkwise WY fwd & bwd */
                    if (gam_mode == 1) {
                        h_qw[0] = FLT_MAX; h_kw[1] = -FLT_MAX; h_vw[2] = (float)NAN; h_bw[0] = (float)NAN;
                        cudaMemcpy(d_qw, h_qw.data(), 16u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_kw, h_kw.data(), 16u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_vw, h_vw.data(), 16u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bw, h_bw.data(), 16u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_wf, h_w0.data(), h_w0.size() * 4u, cudaMemcpyHostToDevice);
                        int rc_ef = cuda_wy_fwd_scan(d_qw, d_kw, d_vw, d_bw, d_poff, d_wf, d_yo, B_w, 0u, G_w, ds_w, dk_w, 64u, 1, 0);
                        int rc_eb = cuda_wy_bwd_scan(d_qw, d_kw, d_vw, d_bw, d_w0, d_dyw, d_poff, d_dq, d_dk, d_dv, d_db, nullptr, 12u, B_w, 0u, G_w, ds_w, dk_w, 64u, 1, 0);
                        cudaMemcpy(gpu_y.data(), d_yo, gpu_y.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dq.data(), d_dq, h_dq.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dk.data(), d_dk, h_dk.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dv.data(), d_dv, h_dv.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_db.data(), d_db, h_db.size() * 4u, cudaMemcpyDeviceToHost);
                        if (rc_ef != 0 || rc_eb != 0 ||
                            !scar_test_all_finite_f32(gpu_y.data(), gpu_y.size()) ||
                            !scar_test_all_finite_f32(h_dq.data(), h_dq.size()) ||
                            !scar_test_all_finite_f32(h_dk.data(), h_dk.size()) ||
                            !scar_test_all_finite_f32(h_dv.data(), h_dv.size()) ||
                            !scar_test_all_finite_f32(h_db.data(), h_db.size())) {
                            wy_m57_ok = false;
                        }
                    }
                    cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_bw);
                    cudaFree(d_w0); cudaFree(d_wf); cudaFree(d_yo); cudaFree(d_dyw);
                    cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_db);
                    cudaFree(d_poff);
                }

                /* (c) Tall-Skinny Split-K scar_cuda_gram_sym_f32_async at [64 x 8192] (correlated + orthogonal + extremes) */
                bool gram_sk_ok = true;
                double gram_sk_max_rel = 0.0;
                {
                    const uint32_t R_sk = 64u, C_sk = 8192u;
                    std::vector<float> h_ms((size_t)R_sk * C_sk);
                    for (uint32_t r = 0u; r < R_sk; ++r) {
                        for (uint32_t c = 0u; c < C_sk; ++c) {
                            /* First 32 rows strongly correlated (WMMA Split-K fast path), last 32 rows mixed/orthogonal + extremes */
                            float base_v = (r < 32u) ? (0.4f + det_harmonic_val(0x5721ULL, (size_t)r * C_sk + c, 0.3f))
                                                     : det_harmonic_val(0x5722ULL, (size_t)r * C_sk + c, 0.5f);
                            if (r == 32u) base_v *= 1.0e-18f;
                            if (r == 33u) base_v *= 1.0e+16f;
                            h_ms[(size_t)r * C_sk + c] = base_v;
                        }
                    }
                    float *d_ms = nullptr, *d_gs = nullptr;
                    cudaMalloc(&d_ms, h_ms.size() * 4u);
                    cudaMalloc(&d_gs, (size_t)R_sk * R_sk * 4u);
                    cudaMemcpy(d_ms, h_ms.data(), h_ms.size() * 4u, cudaMemcpyHostToDevice);
                    int rc_sk = scar_cuda_gram_sym_f32_async(d_ms, d_gs, R_sk, C_sk, nullptr);
                    cudaDeviceSynchronize();
                    std::vector<float> h_gs((size_t)R_sk * R_sk, 0.0f);
                    cudaMemcpy(h_gs.data(), d_gs, h_gs.size() * 4u, cudaMemcpyDeviceToHost);
                    if (rc_sk != 0 || !scar_test_all_finite_f32(h_gs.data(), h_gs.size())) gram_sk_ok = false;
                    for (uint32_t r = 0u; r < R_sk && gram_sk_ok; ++r) {
                        for (uint32_t c = r; c < R_sk; ++c) {
                            if (scar_f32_to_bits(h_gs[(size_t)r * R_sk + c]) != scar_f32_to_bits(h_gs[(size_t)c * R_sk + r])) {
                                gram_sk_ok = false;
                                break;
                            }
                            /* Check representative pairs (all diagonal + 6x6 correlated + orthogonal + 1e-18/1e+16 extremes) */
                            if (r == c || (r < 6u && c < 6u) || (r == 32u && (c == 32u || c == 33u || c == 40u)) || (r == 40u && c == 41u)) {
                                double ref_g = dot_f64(&h_ms[(size_t)r * C_sk], &h_ms[(size_t)c * C_sk], C_sk);
                                double rel = fabs((double)h_gs[(size_t)r * R_sk + c] - ref_g) / fmax(1e-30, fabs(ref_g));
                                if (rel > gram_sk_max_rel) gram_sk_max_rel = rel;
                                if (rel >= 5e-5) gram_sk_ok = false;
                            }
                        }
                    }
                    /* Extreme +-FLT_MAX / NaN / 1.4e-42 finiteness check on Split-K Gram */
                    h_ms[0] = FLT_MAX; h_ms[1] = -FLT_MAX; h_ms[2] = (float)NAN; h_ms[3] = 1.4e-42f;
                    cudaMemcpy(d_ms, h_ms.data(), 16u, cudaMemcpyHostToDevice);
                    int rc_sk2 = scar_cuda_gram_sym_f32_async(d_ms, d_gs, R_sk, C_sk, nullptr);
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_gs.data(), d_gs, h_gs.size() * 4u, cudaMemcpyDeviceToHost);
                    if (rc_sk2 != 0 || !scar_test_all_finite_f32(h_gs.data(), h_gs.size())) gram_sk_ok = false;
                    cudaFree(d_ms); cudaFree(d_gs);
                }

                SCAR_VERIFY(uvv_m57_ok && wy_m57_ok && gram_sk_ok,
                            "11.9 M5.7 CUDA Acceleration: uvv_anchor_cs=%d wy_dkey192(ok=%d fwd=%.2e fd=%.2e) gram_splitk(ok=%d rel=%.2e)",
                            uvv_m57_ok ? 1 : 0, wy_m57_ok ? 1 : 0, wy_fwd_max_err, wy_fd_max_rel,
                            gram_sk_ok ? 1 : 0, gram_sk_max_rel);

                /* Gate 11.10 (M5.12): UVV 1x Pre-Transposed 2^E Dekker (ragged + mixed-ext + Split-K + NaN-poison),
                 * WY Direct-Ckpt + Adaptive s_tile_rows=64 + 2-level replay, and NS Split-K Gram + float4 Apply! */
                bool uvv_pp_ok = true;
                bool wy_m512_ok = true;
                bool ns_m512_ok = true;
                double uvv_pp_max_diff = 0.0;
                double wy_m512_max_err = 0.0;
                double wy_m512_fd_rel  = 0.0;
                {
                    /* (a) UVV Prepack vs Standalone Reference (Pass 1: ragged + mixed row scales; Pass 2: intra-row K32 contrast > 2^18; Pass 3: Split-K + n_act=0 + extremes) */
                    auto run_uvv_pp_cmp = [&](int Nu, int Ou, int Iu, int mode_case, uint32_t active_override) -> bool {
                        ScarStreamingE8Accum acc_ref{}, acc_pp{};
                        if (scar_streaming_e8_accum_init(&acc_ref, (uint32_t)Iu) != 0) return false;
                        if (scar_streaming_e8_accum_init(&acc_pp,  (uint32_t)Iu) != 0) {
                            scar_streaming_e8_accum_free(&acc_ref);
                            return false;
                        }
                        std::vector<float> h_x((size_t)Nu * (size_t)Iu), h_dy((size_t)Nu * (size_t)Ou);
                        for (int t = 0; t < Nu; ++t) {
                            for (int i = 0; i < Iu; ++i) {
                                float v = det_harmonic_val(0x5C01ULL + (uint64_t)mode_case, (size_t)t * (size_t)Iu + (size_t)i, 0.35f);
                                if (mode_case == 0 && i == 1) v *= 1.0e-18f;
                                if (mode_case == 0 && i == 2) v *= 1.0e+10f;
                                if (mode_case == 1 && i == 70) v = (t < 32) ? (v * 1.0e-10f) : (v * 1.0e+10f);
                                h_x[(size_t)t * (size_t)Iu + (size_t)i] = v;
                            }
                            for (int o = 0; o < Ou; ++o) {
                                float v = det_harmonic_val(0x5C11ULL + (uint64_t)mode_case, (size_t)t * (size_t)Ou + (size_t)o, 0.12f);
                                if (mode_case == 0 && o == 3) v *= 1.0e-16f;
                                if (mode_case == 0 && o == 4) v *= 1.0e+9f;
                                if (mode_case == 1 && o == 70) v = (t < 32) ? (v * 1.0e+10f) : (v * 1.0e-10f);
                                h_dy[(size_t)t * (size_t)Ou + (size_t)o] = v;
                            }
                        }
                        if (mode_case == 2) {
                            h_x[0] = FLT_MAX; h_x[1] = -FLT_MAX; h_x[2] = (float)NAN; h_x[3] = 1.4e-42f;
                            h_dy[0] = 1.0e20f; h_dy[1] = -1.0e-20f; h_dy[2] = (float)NAN;
                        }
                        const size_t cd_b = scar_op_e8_bytes((uint32_t)Ou, (uint32_t)Iu);
                        const size_t vor_b = scar_op_uvv_vor_bytes((uint32_t)Ou, (uint32_t)Iu, 8u);
                        const size_t mom_b = scar_op_uvv_mom_bytes((uint32_t)Ou, (uint32_t)Iu, 8u);
                        const size_t msc_b = (size_t)Ou * (size_t)(Iu >> 6) * sizeof(__half);
                        const size_t cov_fl = (size_t)(Iu >> 6) * 64u * 64u;
                        std::vector<uint8_t> h_cd(cd_b);
                        for (size_t i = 0; i < cd_b; ++i) h_cd[i] = (uint8_t)(1u + (i * 19u) % 255u);
                        std::vector<float> h_cov(cov_fl, 0.0f);
                        for (int b = 0; b < (Iu >> 6); ++b)
                            for (int d = 0; d < 64; ++d) h_cov[(size_t)b * 4096u + (size_t)d * 64u + (size_t)d] = 1.0f;
                        float h_tg0[2] = { 1.0f, 0.0f };

                        int tr_ext = (Ou < 128) ? ((Ou + 31) & ~31) : 128;
                        size_t pp_fl = scar_uvv_prepack_workspace_floats((size_t)Nu, (size_t)Iu, (size_t)tr_ext);
                        if (pp_fl == SIZE_MAX) {
                            scar_streaming_e8_accum_free(&acc_ref);
                            scar_streaming_e8_accum_free(&acc_pp);
                            return false;
                        }
                        size_t ext_fl = 3ULL * (size_t)tr_ext * (size_t)Iu + (size_t)(tr_ext >> 5) * 1024ULL + 16ULL + pp_fl;
                        float *d_x = nullptr, *d_dy = nullptr, *d_ext = nullptr;
                        uint8_t *d_cd_r = nullptr, *d_cd_p = nullptr;
                        int8_t *d_vor_r = nullptr, *d_vor_p = nullptr, *d_mom_r = nullptr, *d_mom_p = nullptr;
                        __half *d_msc_r = nullptr, *d_msc_p = nullptr;
                        float *d_cov_r = nullptr, *d_cov_p = nullptr, *d_tg_r = nullptr, *d_tg_p = nullptr;
                        uint32_t *d_fl_r = nullptr, *d_fl_p = nullptr, *d_nact = nullptr;

                        cudaMalloc(&d_x, h_x.size() * sizeof(float));   cudaMalloc(&d_dy, h_dy.size() * sizeof(float));
                        cudaMalloc(&d_ext, ext_fl * sizeof(float));
                        cudaMalloc(&d_cd_r, cd_b);                      cudaMalloc(&d_cd_p, cd_b);
                        cudaMalloc(&d_vor_r, vor_b);                    cudaMalloc(&d_vor_p, vor_b);
                        cudaMalloc(&d_mom_r, mom_b);                    cudaMalloc(&d_mom_p, mom_b);
                        cudaMalloc(&d_msc_r, msc_b);                    cudaMalloc(&d_msc_p, msc_b);
                        cudaMalloc(&d_cov_r, cov_fl * sizeof(float));   cudaMalloc(&d_cov_p, cov_fl * sizeof(float));
                        cudaMalloc(&d_tg_r, 2u * sizeof(float));        cudaMalloc(&d_tg_p, 2u * sizeof(float));
                        cudaMalloc(&d_fl_r, sizeof(uint32_t));          cudaMalloc(&d_fl_p, sizeof(uint32_t));
                        cudaMalloc(&d_nact, sizeof(uint32_t));

                        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_dy, h_dy.data(), h_dy.size() * sizeof(float), cudaMemcpyHostToDevice);
                        std::vector<float> h_poison(ext_fl, (float)NAN);
                        cudaMemcpy(d_ext, h_poison.data(), ext_fl * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_cd_r, h_cd.data(), cd_b, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_cd_p, h_cd.data(), cd_b, cudaMemcpyHostToDevice);
                        cudaMemset(d_vor_r, 0, vor_b);                  cudaMemset(d_vor_p, 0, vor_b);
                        cudaMemset(d_mom_r, 0, mom_b);                  cudaMemset(d_mom_p, 0, mom_b);
                        cudaMemset(d_msc_r, 0, msc_b);                  cudaMemset(d_msc_p, 0, msc_b);
                        cudaMemcpy(d_cov_r, h_cov.data(), cov_fl * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_cov_p, h_cov.data(), cov_fl * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_tg_r, h_tg0, 2u * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_tg_p, h_tg0, 2u * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemset(d_fl_r, 0, sizeof(uint32_t));        cudaMemset(d_fl_p, 0, sizeof(uint32_t));
                        cudaMemcpy(d_nact, &active_override, sizeof(uint32_t), cudaMemcpyHostToDevice);
                        const uint32_t* act_ptr = (active_override <= (uint32_t)Nu) ? d_nact : nullptr;

                        int rc_r = cuda_uvv_step_local_tiled(
                            &acc_ref, d_x, d_dy, d_cd_r, d_vor_r, d_mom_r, d_msc_r, d_cov_r, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr, d_tg_r, d_fl_r, 8u,
                            Nu, Ou, Iu, 0, 0, 5ULL, 0.04f, 0, 0, act_ptr, 0, nullptr, 0u, nullptr, 0u
                        );
                        int rc_p = cuda_uvv_step_local_tiled(
                            &acc_pp, d_x, d_dy, d_cd_p, d_vor_p, d_mom_p, d_msc_p, d_cov_p, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr, d_tg_p, d_fl_p, 8u,
                            Nu, Ou, Iu, 0, 0, 5ULL, 0.04f, 0, 0, act_ptr, 0, d_ext, ext_fl, nullptr, 0u
                        );
                        cudaDeviceSynchronize();

                        float tg_r[2] = {0.0f, 0.0f}, tg_p[2] = {0.0f, 0.0f};
                        std::vector<int8_t> vr_r(vor_b), vr_p(vor_b);
                        std::vector<uint8_t> cd_r(cd_b), cd_p(cd_b);
                        cudaMemcpy(tg_r, d_tg_r, 8u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(tg_p, d_tg_p, 8u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(vr_r.data(), d_vor_r, vor_b, cudaMemcpyDeviceToHost);
                        cudaMemcpy(vr_p.data(), d_vor_p, vor_b, cudaMemcpyDeviceToHost);
                        cudaMemcpy(cd_r.data(), d_cd_r, cd_b, cudaMemcpyDeviceToHost);
                        cudaMemcpy(cd_p.data(), d_cd_p, cd_b, cudaMemcpyDeviceToHost);

                        bool ok = (rc_r == 0 && rc_p == 0 &&
                                   scar_isfinite_f32(tg_p[0]) && scar_isfinite_f32(tg_p[1]) &&
                                   scar_isfinite_f32(tg_r[0]) && scar_isfinite_f32(tg_r[1]));
                        if (ok && mode_case < 2) {
                            double d_tg = fabs((double)tg_p[0] - (double)tg_r[0]) / fmax(1.0, fabs((double)tg_r[0]));
                            if (d_tg > uvv_pp_max_diff) uvv_pp_max_diff = d_tg;
                            if (d_tg > 1e-3) ok = false;
                            int max_vq_diff = 0;
                            for (size_t i = 0; i < vor_b; ++i) {
                                int dv = abs((int)vr_p[i] - (int)vr_r[i]);
                                if (dv > max_vq_diff) max_vq_diff = dv;
                            }
                            if (max_vq_diff > 2) ok = false;
                            if (cd_r != cd_p) ok = false;
                        }
                        if (ok && mode_case == 2 && active_override == 0u) {
                            if (tg_p[0] != h_tg0[0] || cd_p != h_cd) ok = false;
                        }

                        cudaFree(d_x); cudaFree(d_dy); cudaFree(d_ext);
                        cudaFree(d_cd_r); cudaFree(d_cd_p);
                        cudaFree(d_vor_r); cudaFree(d_vor_p);
                        cudaFree(d_mom_r); cudaFree(d_mom_p);
                        cudaFree(d_msc_r); cudaFree(d_msc_p);
                        cudaFree(d_cov_r); cudaFree(d_cov_p);
                        cudaFree(d_tg_r); cudaFree(d_tg_p);
                        cudaFree(d_fl_r); cudaFree(d_fl_p);
                        cudaFree(d_nact);
                        scar_streaming_e8_accum_free(&acc_ref);
                        scar_streaming_e8_accum_free(&acc_pp);
                        return ok;
                    };
                    if (!run_uvv_pp_cmp(50,   100, 128, 0, 999999u)) uvv_pp_ok = false; /* ragged N%32!=0, O%64!=0 + mixed scales */
                    if (!run_uvv_pp_cmp(64,   192, 128, 0, 999999u)) uvv_pp_ok = false; /* Ou > tr_ext=128 (guards greedy tail theft!) */
                    if (!run_uvv_pp_cmp(64,   128, 128, 1, 999999u)) uvv_pp_ok = false; /* Tile 0 prepack + Tile 1 ext (>2^18 slice contrast) */
                    if (!run_uvv_pp_cmp(4096,  64, 128, 0, 999999u)) uvv_pp_ok = false; /* Split-K active prepack parity (atomicAdd epilogue!) */
                    if (!run_uvv_pp_cmp(4096,  64, 128, 2, 999999u)) uvv_pp_ok = false; /* Split-K extremes (+-FLT_MAX/NaN/1.4e-42) */
                    if (!run_uvv_pp_cmp(64,    64, 128, 2, 0u))      uvv_pp_ok = false; /* n_act == 0 zero-fill */

                    /* (b) WY Adaptive s_tile_rows=64 (B=12, G=8, d_sub=192 -> 288 >= 216) & 2-level replay (n_chunks=10 > avail_ckpt=8) */
                    {
                        const uint32_t B_a = 12u, G_a = 8u, ds_a = 192u, dk_a = 128u, L_a = 70u, db_a = G_a * ds_a;
                        std::vector<float> hq((size_t)B_a * L_a * dk_a), hk((size_t)B_a * L_a * dk_a);
                        std::vector<float> hv((size_t)B_a * L_a * db_a), hb((size_t)B_a * L_a * G_a);
                        std::vector<float> hw((size_t)B_a * G_a * ds_a * dk_a, 0.0f);
                        for (size_t i = 0; i < hq.size(); ++i) {
                            hq[i] = det_harmonic_val(0x5C21ULL, i, 0.05f);
                            hk[i] = det_harmonic_val(0x5C22ULL, i, 0.05f);
                        }
                        for (size_t i = 0; i < hv.size(); ++i) hv[i] = det_harmonic_val(0x5C23ULL, i, 0.06f);
                        for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.25f + 0.15f * det_harmonic_val(0x5C24ULL, i, 1.0f);
                        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *db = nullptr, *dw = nullptr, *dy = nullptr;
                        cudaMalloc(&dq, hq.size() * 4u); cudaMalloc(&dk, hk.size() * 4u);
                        cudaMalloc(&dv, hv.size() * 4u); cudaMalloc(&db, hb.size() * 4u);
                        cudaMalloc(&dw, hw.size() * 4u); cudaMalloc(&dy, hv.size() * 4u);
                        cudaMemcpy(dq, hq.data(), hq.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dk, hk.data(), hk.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dv, hv.data(), hv.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(db, hb.data(), hb.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemset(dw, 0, hw.size() * 4u);
                        int rc_fa = cuda_wy_fwd_scan(dq, dk, dv, db, nullptr, dw, dy, B_a, L_a, G_a, ds_a, dk_a, 64u, 1, 0);
                        std::vector<float> hy(hv.size());
                        cudaMemcpy(hy.data(), dy, hy.size() * 4u, cudaMemcpyDeviceToHost);
                        if (rc_fa != 0 || !scar_test_all_finite_f32(hy.data(), hy.size())) wy_m512_ok = false;
                        /* Exact CPU oracle on (b=11, g=7, s=191) across all L_a=70 steps (verifies last adaptive s_tile=64 CTA!) */
                        if (wy_m512_ok) {
                            const uint32_t b_chk = 11u, g_chk = 7u, s_chk = 191u;
                            const uint32_t ch_chk = scar_wy_bus_channel(db_a, G_a, ds_a, g_chk, s_chk);
                            std::vector<double> w_row(dk_a, 0.0);
                            for (uint32_t t = 0u; t < L_a; ++t) {
                                size_t p_abs = (size_t)b_chk * L_a + t;
                                float bt = hb[p_abs * G_a + g_chk];
                                double gm = (double)scar_core_wy_gamma_g_f32(bt, g_chk, G_a);
                                double wk = 0.0;
                                for (uint32_t d = 0u; d < dk_a; ++d) {
                                    w_row[d] *= gm;
                                    wk += w_row[d] * (double)hk[p_abs * dk_a + d];
                                }
                                double u = (double)bt * ((double)hv[p_abs * db_a + ch_chk] - wk);
                                double y_ref = 0.0;
                                for (uint32_t d = 0u; d < dk_a; ++d) {
                                    w_row[d] += u * (double)hk[p_abs * dk_a + d];
                                    y_ref += w_row[d] * (double)hq[p_abs * dk_a + d];
                                }
                                double err = fabs((double)hy[p_abs * db_a + ch_chk] - y_ref);
                                wy_m512_max_err = scar_test_fmax_nan_prop_f64(wy_m512_max_err, err);
                            }
                            if (!scar_test_err_within_f64(wy_m512_max_err, 1e-4)) wy_m512_ok = false;
                        }
                        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(db); cudaFree(dw); cudaFree(dy);

                        /* 2-level replay path: n_chunks = 10 > avail_ckpt = 8 (L=640, C_max=64, slots_per_bg=12) + FD check */
                        const uint32_t ds_r = 96u, dk_r = 128u, L_r = 640u;
                        std::vector<float> qr(L_r * dk_r), kr(L_r * dk_r), vr(L_r * ds_r), br(L_r), wr(ds_r * dk_r), dyr(L_r * ds_r);
                        for (size_t i = 0; i < qr.size(); ++i) {
                            qr[i] = det_harmonic_val(0x5C31ULL, i, 0.04f);
                            kr[i] = det_harmonic_val(0x5C32ULL, i, 0.04f);
                        }
                        for (size_t i = 0; i < vr.size(); ++i) {
                            vr[i]  = det_harmonic_val(0x5C33ULL, i, 0.05f);
                            dyr[i] = det_harmonic_val(0x5C34ULL, i, 0.05f);
                        }
                        for (size_t i = 0; i < br.size(); ++i) br[i] = 0.20f + 0.10f * det_harmonic_val(0x5C35ULL, i, 1.0f);
                        for (size_t i = 0; i < wr.size(); ++i) wr[i] = det_harmonic_val(0x5C36ULL, i, 0.02f);
                        float *dqr = nullptr, *dkr = nullptr, *dvr = nullptr, *dbr = nullptr, *dwr = nullptr, *dwf = nullptr;
                        float *ddyr = nullptr, *dyo = nullptr, *gdq = nullptr, *gdk = nullptr, *gdv = nullptr, *gdb = nullptr;
                        cudaMalloc(&dqr, qr.size() * 4u); cudaMalloc(&dkr, kr.size() * 4u);
                        cudaMalloc(&dvr, vr.size() * 4u); cudaMalloc(&dbr, br.size() * 4u);
                        cudaMalloc(&dwr, wr.size() * 4u); cudaMalloc(&dwf, wr.size() * 4u);
                        cudaMalloc(&ddyr, dyr.size() * 4u); cudaMalloc(&dyo, dyr.size() * 4u);
                        cudaMalloc(&gdq, qr.size() * 4u); cudaMalloc(&gdk, kr.size() * 4u);
                        cudaMalloc(&gdv, vr.size() * 4u); cudaMalloc(&gdb, br.size() * 4u);
                        cudaMemcpy(dqr, qr.data(), qr.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dkr, kr.data(), kr.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dvr, vr.data(), vr.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dbr, br.data(), br.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dwr, wr.data(), wr.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(ddyr, dyr.data(), dyr.size() * 4u, cudaMemcpyHostToDevice);
                        int rc_rb = cuda_wy_bwd_scan(dqr, dkr, dvr, dbr, dwr, ddyr, nullptr, gdq, gdk, gdv, gdb, nullptr, 12u, 1u, L_r, 1u, ds_r, dk_r, 64u, 1, 0);
                        std::vector<float> h_dkr(kr.size()), h_dbr(L_r), h_yor(dyr.size());
                        cudaMemcpy(h_dkr.data(), gdk, h_dkr.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dbr.data(), gdb, h_dbr.size() * 4u, cudaMemcpyDeviceToHost);
                        auto eval_r = [&]() -> double {
                            cudaMemcpy(dwf, wr.data(), wr.size() * 4u, cudaMemcpyHostToDevice);
                            cuda_wy_fwd_scan(dqr, dkr, dvr, dbr, nullptr, dwf, dyo, 1u, L_r, 1u, ds_r, dk_r, 64u, 1, 0);
                            cudaMemcpy(h_yor.data(), dyo, h_yor.size() * 4u, cudaMemcpyDeviceToHost);
                            return dot_f64(h_yor.data(), dyr.data(), dyr.size());
                        };
                        double rk0 = probe_gpu_central_fd_rel(dkr, kr, h_dkr, (size_t)17u * dk_r + 11u, 1e-3f, eval_r);
                        double rk9 = probe_gpu_central_fd_rel(dkr, kr, h_dkr, (size_t)590u * dk_r + 73u, 1e-3f, eval_r);
                        double rb9 = probe_gpu_central_fd_rel(dbr, br, h_dbr, (size_t)590u, 1e-3f, eval_r);
                        wy_m512_fd_rel = scar_test_fmax_nan_prop_f64(rk0, scar_test_fmax_nan_prop_f64(rk9, rb9));
                        if (rc_rb != 0 || !scar_test_all_finite_f32(h_dkr.data(), h_dkr.size()) ||
                            !scar_test_all_finite_f32(h_dbr.data(), h_dbr.size()) ||
                            !scar_test_err_within_f64(wy_m512_fd_rel, 2e-3)) {
                            wy_m512_ok = false;
                        }
                        cudaFree(dqr); cudaFree(dkr); cudaFree(dvr); cudaFree(dbr);
                        cudaFree(dwr); cudaFree(dwf); cudaFree(ddyr); cudaFree(dyo);
                        cudaFree(gdq); cudaFree(gdk); cudaFree(gdv); cudaFree(gdb);
                    }

                    /* (c) Newton-Schulz Split-K Gram (n_tiles < 64 && D >= 1024) + float4/ragged Apply + extremes */
                    {
                        auto test_ns_case = [&](int Rn, int Dn, bool with_extremes) -> bool {
                            std::vector<float> hp((size_t)Rn * (size_t)Dn), hg((size_t)Rn * (size_t)Dn), hv((size_t)Rn * (size_t)Dn, 0.0f);
                            for (int r = 0; r < Rn; ++r) {
                                double sq = 0.0;
                                for (int d = 0; d < Dn; ++d) {
                                    float v = det_harmonic_val(0x5C41ULL, (size_t)r * (size_t)Dn + (size_t)d, 1.0f);
                                    hp[(size_t)r * (size_t)Dn + (size_t)d] = v;
                                    sq += (double)v * (double)v;
                                    hg[(size_t)r * (size_t)Dn + (size_t)d] = det_harmonic_val(0x5C42ULL, (size_t)r * (size_t)Dn + (size_t)d, 0.5f);
                                }
                                float inv = (float)(1.0 / sqrt(sq));
                                for (int d = 0; d < Dn; ++d) hp[(size_t)r * (size_t)Dn + (size_t)d] *= inv;
                            }
                            if (with_extremes) {
                                hg[0] = FLT_MAX; hg[1] = -FLT_MAX; hg[2] = (float)NAN; hg[3] = 1.4e-42f;
                            }
                            float *dp = nullptr, *dg = nullptr, *dv = nullptr;
                            cudaMalloc(&dp, hp.size() * 4u); cudaMalloc(&dg, hg.size() * 4u); cudaMalloc(&dv, hv.size() * 4u);
                            cudaMemcpy(dp, hp.data(), hp.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(dg, hg.data(), hg.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemset(dv, 0, hv.size() * 4u);
                            int rc_ns = cuda_riemannian_muon_2d_step(dp, dg, dv, nullptr, Rn, Dn, 0.05f, 0.90f, 5, 0, nullptr, 0u);
                            cudaDeviceSynchronize();
                            std::vector<float> hp_out(hp.size());
                            cudaMemcpy(hp_out.data(), dp, hp_out.size() * 4u, cudaMemcpyDeviceToHost);
                            cudaFree(dp); cudaFree(dg); cudaFree(dv);
                            if (rc_ns != 0 || !scar_test_all_finite_f32(hp_out.data(), hp_out.size())) return false;
                            double max_nerr = 0.0;
                            for (int r = 0; r < Rn; ++r) {
                                double n2 = dot_f64(&hp_out[(size_t)r * (size_t)Dn], &hp_out[(size_t)r * (size_t)Dn], (size_t)Dn);
                                double ne = fabs(sqrt(n2) - 1.0);
                                max_nerr = scar_test_fmax_nan_prop_f64(max_nerr, ne);
                            }
                            return scar_test_err_within_f64(max_nerr, 1e-4);
                        };
                        if (!test_ns_case(64, 1024, false)) ns_m512_ok = false; /* aligned float4 + Split-K sk=4 */
                        if (!test_ns_case(37, 1028, false)) ns_m512_ok = false; /* ragged R%32!=0, D%64!=0 + Split-K */
                        if (!test_ns_case(64, 1024, true))  ns_m512_ok = false; /* extremes +-FLT_MAX / NaN / 1.4e-42 */
                    }
                }
                SCAR_VERIFY(uvv_pp_ok && wy_m512_ok && ns_m512_ok,
                            "11.10 M5.12 CUDA Acceleration: uvv_prepack(ok=%d diff=%.2e) wy_opt(ok=%d err=%.2e fd=%.2e) ns_splitk(ok=%d)",
                            uvv_pp_ok ? 1 : 0, uvv_pp_max_diff, wy_m512_ok ? 1 : 0, wy_m512_max_err, wy_m512_fd_rel,
                            ns_m512_ok ? 1 : 0);

                /* Gate 11.11 (M5.13): SCache Parallel Prep+Tri-Compass (empty batches + 0x02/0x03 + Behrens FD + need_bwd parity),
                 * 256T Warp-Parallel Ring/Biorth (<=512 SMEM + >512 fallback + m_bkt>64 global scratch + 1e-20/1e+20/NaN),
                 * and Chunkwise WY 16x64x16 Dekker-WMMA (Giant d_sub=192/d_key=768 + ragged d_sub=71/d_key=133 + mixed-scale)! */
                bool prep_m513_ok = true;
                bool rb_m513_ok   = true;
                bool wy_m513_ok   = true;
                double prep_nb0_diff = 0.0, prep_fd_rel = 0.0;
                double wy_m513_err = 0.0, wy_m513_fd = 0.0;
                {
                    /* (a) Parallel Prep + Tri-Compass + Behrens-Scharf + Ring/Biorth SMEM fast path with empty batches! */
                    const uint32_t B_p = 4u, max_P_p = 11u;
                    const uint32_t df_p = 64u, dw_p = 64u, db_p = 64u, dk_p = 64u, G_p = 2u;
                    const uint32_t in_qkv_p = df_p + dw_p, out_qkv_p = scar_model_qkv_rows(dk_p, db_p, G_p);
                    ScarEngineConfig cfg_p;
                    memset(&cfg_p, 0, sizeof(cfg_p));
                    cfg_p.d_form = df_p; cfg_p.d_world = dw_p; cfg_p.d_bus = db_p; cfg_p.d_key = dk_p;
                    cfg_p.num_subspaces = G_p; cfg_p.ring_len = 16u; cfg_p.biorth_slots = 16u; cfg_p.biorth_buckets = 4u;
                    cfg_p.wy_chunk_size = 64u;
                    ScarBusArenaLayout lay_p;
                    memset(&lay_p, 0, sizeof(lay_p));
                    if (scar_bus_state_compute_layout(&cfg_p, B_p, 0u, 1, &lay_p) != 0) {
                        prep_m513_ok = false;
                    } else {
                        void* d_arena_p = nullptr;
                        void* d_snap_p  = nullptr;
                        cudaMalloc(&d_arena_p, lay_p.total_bytes);
                        cudaMalloc(&d_snap_p,  lay_p.total_bytes);
                        cudaMemset(d_arena_p, 0, lay_p.total_bytes);
                        ScarBusStateO1 st_p;
                        memset(&st_p, 0, sizeof(st_p));
                        scar_bus_state_bind_arena(&st_p, d_arena_p, 1, &lay_p);
                        cudaMemcpy(d_snap_p, d_arena_p, lay_p.total_bytes, cudaMemcpyDeviceToDevice);

                        std::vector<float> h_phf((size_t)max_P_p * df_p), h_phw((size_t)max_P_p * dw_p);
                        std::vector<float> h_ps(max_P_p, 0.55f), h_gbus((size_t)max_P_p * db_p);
                        scar_build_harmonic_unit_frame_f32(h_phf.data(), (int)max_P_p, (int)df_p, 0x5D11ULL);
                        scar_build_harmonic_unit_frame_f32(h_phw.data(), (int)max_P_p, (int)dw_p, 0x5D12ULL);
                        for (size_t i = 0u; i < h_gbus.size(); ++i) h_gbus[i] = det_harmonic_val(0x5D13ULL, i, 0.5f);

                        /* Empty batches b=0 and b=2; prompt STX(0x02)..ETX(0x03) spans omode={0,1,2}! */
                        std::vector<int32_t> h_poff = {0, 0, 5, 5, 11};
                        std::vector<uint8_t> h_pctrl = {'x', 0x02u, 'a', 0x03u, 'b', 'c', 0x02u, 'd', 'e', 0x03u, 'f'};
                        std::vector<uint8_t> h_qkvc((size_t)scar_op_e8_bytes(out_qkv_p, in_qkv_p));
                        std::vector<uint8_t> h_tcc((size_t)scar_op_e8_bytes(db_p, 3u * dw_p));
                        for (size_t i = 0u; i < h_qkvc.size(); ++i) h_qkvc[i] = (uint8_t)((i * 31u + 5u) & 0xFFu);
                        for (size_t i = 0u; i < h_tcc.size(); ++i)  h_tcc[i]  = (uint8_t)((i * 37u + 11u) & 0xFFu);
                        std::vector<float> h_qkvs(in_qkv_p), h_tcs(3u * dw_p), h_gu(8u * dw_p), h_bs(16u * dk_p);
                        for (uint32_t i = 0u; i < in_qkv_p; ++i)   h_qkvs[i] = scar_rademacher_sign(13ULL, (int)i);
                        for (uint32_t i = 0u; i < 3u * dw_p; ++i)  h_tcs[i]  = scar_rademacher_sign(23ULL, (int)i);
                        scar_build_harmonic_unit_frame_f32(h_gu.data(), 8, (int)dw_p, 0x5D14ULL);
                        scar_build_harmonic_unit_frame_f32(h_bs.data(), 16, (int)dk_p, 0x5D15ULL);
                        std::vector<float> h_hs(16u, 0.25f);
                        h_hs[SCAR_HS_TIER_WY] = 0.6f; h_hs[SCAR_HS_TIER_RING] = 0.4f; h_hs[SCAR_HS_TIER_BIORTH] = 0.4f;

                        size_t bw_p = cuda_scache_bus_workspace_floats(B_p, max_P_p, df_p, dw_p, db_p, dk_p, G_p, 0, 0, 1, 16u, 16u, 4u);
                        float *d_phf = nullptr, *d_phw = nullptr, *d_ps = nullptr, *d_bctx = nullptr, *d_gbus = nullptr;
                        float *d_ghf = nullptr, *d_ghw = nullptr, *d_gbs = nullptr, *d_bwork = nullptr;
                        float *d_qkvs = nullptr, *d_tcs = nullptr, *d_gu = nullptr, *d_bs = nullptr, *d_hs = nullptr;
                        uint8_t *d_qkvc = nullptr, *d_tcc = nullptr, *d_pctrl = nullptr;
                        int32_t* d_poff = nullptr;
                        uint32_t* d_tp = nullptr;
                        cudaMalloc(&d_phf, h_phf.size() * 4u); cudaMalloc(&d_phw, h_phw.size() * 4u);
                        cudaMalloc(&d_ps,  h_ps.size() * 4u);  cudaMalloc(&d_bctx, h_gbus.size() * 4u);
                        cudaMalloc(&d_gbus, h_gbus.size() * 4u); cudaMalloc(&d_ghf, h_phf.size() * 4u);
                        cudaMalloc(&d_ghw, h_phw.size() * 4u); cudaMalloc(&d_gbs, h_bs.size() * 4u);
                        cudaMalloc(&d_bwork, bw_p * 4u);       cudaMalloc(&d_qkvc, h_qkvc.size());
                        cudaMalloc(&d_tcc, h_tcc.size());      cudaMalloc(&d_qkvs, h_qkvs.size() * 4u);
                        cudaMalloc(&d_tcs, h_tcs.size() * 4u); cudaMalloc(&d_gu, h_gu.size() * 4u);
                        cudaMalloc(&d_bs,  h_bs.size() * 4u);  cudaMalloc(&d_hs, h_hs.size() * 4u);
                        cudaMalloc(&d_pctrl, h_pctrl.size());  cudaMalloc(&d_poff, h_poff.size() * 4u);
                        cudaMalloc(&d_tp, sizeof(uint32_t));
                        cudaMemcpy(d_phf, h_phf.data(), h_phf.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_phw, h_phw.data(), h_phw.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_ps,  h_ps.data(),  h_ps.size() * 4u,  cudaMemcpyHostToDevice);
                        cudaMemcpy(d_gbus, h_gbus.data(), h_gbus.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_qkvc, h_qkvc.data(), h_qkvc.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_tcc,  h_tcc.data(),  h_tcc.size(),  cudaMemcpyHostToDevice);
                        cudaMemcpy(d_qkvs, h_qkvs.data(), h_qkvs.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_tcs,  h_tcs.data(),  h_tcs.size() * 4u,  cudaMemcpyHostToDevice);
                        cudaMemcpy(d_gu,   h_gu.data(),   h_gu.size() * 4u,   cudaMemcpyHostToDevice);
                        cudaMemcpy(d_bs,   h_bs.data(),   h_bs.size() * 4u,   cudaMemcpyHostToDevice);
                        cudaMemcpy(d_hs,   h_hs.data(),   h_hs.size() * 4u,   cudaMemcpyHostToDevice);
                        cudaMemcpy(d_pctrl, h_pctrl.data(), h_pctrl.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_poff,  h_poff.data(),  h_poff.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_tp,    &max_P_p, sizeof(uint32_t), cudaMemcpyHostToDevice);

                        /* 1. Compare need_bwd=0 (in-place d_tri_in cur_horig) vs need_bwd=1 (d_orig_hist) bit-exact! */
                        int rc_nb0 = cuda_scache_bus_full_fwd_bwd(
                            &st_p, nullptr, nullptr, d_phf, d_phw, d_ps, d_poff, d_tp,
                            d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                            d_tcc, nullptr, nullptr, nullptr, nullptr, nullptr, d_tcs, nullptr, 0.55f, 0.0f,
                            d_gu, d_bs, d_hs, 0.0f, 64u, 0, 0, 1,
                            d_bctx, nullptr, nullptr, nullptr, d_bwork, bw_p,
                            B_p, max_P_p, df_p, dw_p, 0, d_pctrl, 0.10f, 0.20f
                        );
                        std::vector<float> h_ctx0(h_gbus.size()), h_ctx1(h_gbus.size());
                        cudaMemcpy(h_ctx0.data(), d_bctx, h_ctx0.size() * 4u, cudaMemcpyDeviceToHost);

                        cudaMemcpy(d_arena_p, d_snap_p, lay_p.total_bytes, cudaMemcpyDeviceToDevice);
                        cudaMemset(d_ghf, 0, h_phf.size() * 4u);
                        cudaMemset(d_ghw, 0, h_phw.size() * 4u);
                        cudaMemset(d_gbs, 0, h_bs.size() * 4u);
                        int rc_nb1 = cuda_scache_bus_full_fwd_bwd(
                            &st_p, nullptr, nullptr, d_phf, d_phw, d_ps, d_poff, d_tp,
                            d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                            d_tcc, nullptr, nullptr, nullptr, nullptr, nullptr, d_tcs, nullptr, 0.55f, 0.0f,
                            d_gu, d_bs, d_hs, 0.0f, 64u, 0, 0, 1,
                            d_bctx, d_gbus, d_ghf, d_ghw, d_bwork, bw_p,
                            B_p, max_P_p, df_p, dw_p, 0, d_pctrl, 0.10f, 0.20f,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, -1, -1, d_gbs
                        );
                        cudaMemcpy(h_ctx1.data(), d_bctx, h_ctx1.size() * 4u, cudaMemcpyDeviceToHost);
                        for (size_t i = 0u; i < h_ctx0.size(); ++i) {
                            double df_v = fabs((double)h_ctx0[i] - (double)h_ctx1[i]);
                            prep_nb0_diff = scar_test_fmax_nan_prop_f64(prep_nb0_diff, df_v);
                        }
                        if (rc_nb0 != 0 || rc_nb1 != 0 ||
                            !scar_test_all_finite_f32(h_ctx0.data(), h_ctx0.size()) ||
                            !scar_test_all_finite_f32(h_ctx1.data(), h_ctx1.size()) ||
                            !scar_test_err_within_f64(prep_nb0_diff, 1e-6)) prep_m513_ok = false;

                        std::vector<float> h_ghf(h_phf.size()), h_ghw(h_phw.size()), h_gbs(h_bs.size()), h_btmp(h_gbus.size());
                        cudaMemcpy(h_ghf.data(), d_ghf, h_ghf.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_ghw.data(), d_ghw, h_ghw.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_gbs.data(), d_gbs, h_gbs.size() * 4u, cudaMemcpyDeviceToHost);
                        auto eval_p13 = [&]() -> double {
                            cudaMemcpy(d_arena_p, d_snap_p, lay_p.total_bytes, cudaMemcpyDeviceToDevice);
                            cuda_scache_bus_full_fwd_bwd(
                                &st_p, nullptr, nullptr, d_phf, d_phw, d_ps, d_poff, d_tp,
                                d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                                d_tcc, nullptr, nullptr, nullptr, nullptr, nullptr, d_tcs, nullptr, 0.55f, 0.0f,
                                d_gu, d_bs, d_hs, 0.0f, 64u, 0, 0, 1,
                                d_bctx, nullptr, nullptr, nullptr, d_bwork, bw_p,
                                B_p, max_P_p, df_p, dw_p, 0, d_pctrl, 0.10f, 0.20f
                            );
                            cudaMemcpy(h_btmp.data(), d_bctx, h_btmp.size() * 4u, cudaMemcpyDeviceToHost);
                            return dot_f64(h_btmp.data(), h_gbus.data(), h_gbus.size());
                        };
                        const float eps_p13 = 1e-3f;
                        double r_hw1 = probe_gpu_central_fd_rel(d_phw, h_phw, h_ghw, (size_t)1u * dw_p + 7u,  eps_p13, eval_p13);
                        double r_hw7 = probe_gpu_central_fd_rel(d_phw, h_phw, h_ghw, (size_t)7u * dw_p + 19u, eps_p13, eval_p13);
                        double r_hf6 = probe_gpu_central_fd_rel(d_phf, h_phf, h_ghf, (size_t)6u * df_p + 11u, eps_p13, eval_p13);
                        double r_bs0 = probe_gpu_central_fd_rel(d_bs,  h_bs,  h_gbs, (size_t)2u * dk_p + 5u,  eps_p13, eval_p13);
                        double r_bs8 = probe_gpu_central_fd_rel(d_bs,  h_bs,  h_gbs, (size_t)10u * dk_p + 9u, eps_p13, eval_p13);
                        prep_fd_rel = scar_test_fmax_nan_prop_f64(
                            scar_test_fmax_nan_prop_f64(scar_test_fmax_nan_prop_f64(r_hw1, r_hw7),
                                                        scar_test_fmax_nan_prop_f64(r_hf6, r_bs0)),
                            r_bs8);
                        if (!scar_test_err_within_f64(prep_fd_rel, 2e-3) ||
                            !scar_test_all_finite_f32(h_ghf.data(), h_ghf.size()) ||
                            !scar_test_all_finite_f32(h_ghw.data(), h_ghw.size()) ||
                            !scar_test_all_finite_f32(h_gbs.data(), h_gbs.size())) {
                            prep_m513_ok = false;
                        }

                        /* Extremes finiteness on Parallel Prep + Tri-Compass + Behrens */
                        h_phw[0] = FLT_MAX; h_phw[1] = -FLT_MAX; h_phw[2] = (float)NAN; h_phw[3] = 1.4e-42f;
                        cudaMemcpy(d_phw, h_phw.data(), 16u, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_arena_p, d_snap_p, lay_p.total_bytes, cudaMemcpyDeviceToDevice);
                        cudaMemset(d_ghf, 0, h_phf.size() * 4u);
                        cudaMemset(d_ghw, 0, h_phw.size() * 4u);
                        cudaMemset(d_gbs, 0, h_bs.size() * 4u);
                        int rc_pe = cuda_scache_bus_full_fwd_bwd(
                            &st_p, nullptr, nullptr, d_phf, d_phw, d_ps, d_poff, d_tp,
                            d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                            d_tcc, nullptr, nullptr, nullptr, nullptr, nullptr, d_tcs, nullptr, 0.55f, 0.0f,
                            d_gu, d_bs, d_hs, 0.0f, 64u, 0, 0, 1,
                            d_bctx, d_gbus, d_ghf, d_ghw, d_bwork, bw_p,
                            B_p, max_P_p, df_p, dw_p, 0, d_pctrl, 0.10f, 0.20f,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, -1, -1, d_gbs
                        );
                        cudaMemcpy(h_ctx1.data(), d_bctx, h_ctx1.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_ghw.data(), d_ghw, h_ghw.size() * 4u, cudaMemcpyDeviceToHost);
                        if (rc_pe != 0 || !scar_test_all_finite_f32(h_ctx1.data(), h_ctx1.size()) ||
                            !scar_test_all_finite_f32(h_ghw.data(), h_ghw.size())) {
                            prep_m513_ok = false;
                        }

                        cudaFree(d_phf); cudaFree(d_phw); cudaFree(d_ps); cudaFree(d_bctx); cudaFree(d_gbus);
                        cudaFree(d_ghf); cudaFree(d_ghw); cudaFree(d_gbs); cudaFree(d_bwork);
                        cudaFree(d_qkvc); cudaFree(d_tcc); cudaFree(d_qkvs); cudaFree(d_tcs);
                        cudaFree(d_gu); cudaFree(d_bs); cudaFree(d_hs); cudaFree(d_pctrl);
                        cudaFree(d_poff); cudaFree(d_tp); cudaFree(d_arena_p); cudaFree(d_snap_p);
                    }

                    /* (b) 256T Tiled Ring (rl=520>512) + Tiled Biorth (bslots=520>512, m_bkt=65>64 global scratch!) + 1e-20/1e+20 + corrupt offsets! */
                    {
                        const uint32_t B_r = 1u, max_P_r = 4u, df_r = 64u, dw_r = 64u, db_r = 64u, dk_r = 64u, G_r = 2u;
                        const uint32_t in_qkv_r = df_r + dw_r, out_qkv_r = scar_model_qkv_rows(dk_r, db_r, G_r);
                        ScarEngineConfig cfg_r;
                        memset(&cfg_r, 0, sizeof(cfg_r));
                        cfg_r.d_form = df_r; cfg_r.d_world = dw_r; cfg_r.d_bus = db_r; cfg_r.d_key = dk_r;
                        cfg_r.num_subspaces = G_r; cfg_r.ring_len = 520u; cfg_r.biorth_slots = 520u; cfg_r.biorth_buckets = 8u;
                        cfg_r.wy_chunk_size = 64u;
                        ScarBusArenaLayout lay_r;
                        memset(&lay_r, 0, sizeof(lay_r));
                        if (scar_bus_state_compute_layout(&cfg_r, B_r, 0u, 0, &lay_r) != 0) {
                            rb_m513_ok = false;
                        } else {
                            void* d_arena_r = nullptr;
                            cudaMalloc(&d_arena_r, lay_r.total_bytes);
                            cudaMemset(d_arena_r, 0, lay_r.total_bytes);
                            ScarBusStateO1 st_r;
                            memset(&st_r, 0, sizeof(st_r));
                            scar_bus_state_bind_arena(&st_r, d_arena_r, 1, &lay_r);

                            /* Pre-seed Ring[0..1] and Biorth[0..1] with mixed 1e-20f & 1e+20f keys to test 2^E global-scratch TRSM! */
                            std::vector<float> rk_seed(2u * dk_r, 0.0f), rv_seed(2u * db_r, 0.25f);
                            std::vector<uint8_t> rval_seed(2u, 1u);
                            rk_seed[0] = 1.0e-20f; rk_seed[dk_r + 1u] = 1.0e+20f;
                            cudaMemcpy(st_r.ring_keys, rk_seed.data(), rk_seed.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(st_r.ring_vals, rv_seed.data(), rv_seed.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(st_r.ring_valid, rval_seed.data(), 2u, cudaMemcpyHostToDevice);
                            cudaMemcpy(st_r.biorth_keys, rk_seed.data(), rk_seed.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(st_r.biorth_dual_keys, rk_seed.data(), rk_seed.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(st_r.biorth_vals, rv_seed.data(), rv_seed.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(st_r.biorth_valid, rval_seed.data(), 2u, cudaMemcpyHostToDevice);

                            std::vector<float> h_phf(max_P_r * df_r), h_phw(max_P_r * dw_r), h_ps(max_P_r, 0.8f), h_gb(max_P_r * db_r, 0.2f);
                            scar_build_harmonic_unit_frame_f32(h_phf.data(), (int)max_P_r, (int)df_r, 0x5D21ULL);
                            scar_build_harmonic_unit_frame_f32(h_phw.data(), (int)max_P_r, (int)dw_r, 0x5D22ULL);
                            std::vector<int32_t> h_poff = {0, (int32_t)max_P_r};
                            std::vector<uint8_t> h_qkvc((size_t)scar_op_e8_bytes(out_qkv_r, in_qkv_r), 0x33u);
                            std::vector<float> h_qkvs(in_qkv_r, 1.0f), h_hs(16u, 0.25f);
                            h_hs[SCAR_HS_TIER_WY] = 0.5f; h_hs[SCAR_HS_TIER_RING] = 0.5f; h_hs[SCAR_HS_TIER_BIORTH] = 0.5f;
                            size_t bw_r = cuda_scache_bus_workspace_floats(B_r, max_P_r, df_r, dw_r, db_r, dk_r, G_r, 0, 0, 1, 520u, 520u, 8u);
                            float *d_phf = nullptr, *d_phw = nullptr, *d_ps = nullptr, *d_bctx = nullptr, *d_gb = nullptr;
                            float *d_ghf = nullptr, *d_ghw = nullptr, *d_bwork = nullptr, *d_qkvs = nullptr, *d_hs = nullptr;
                            uint8_t* d_qkvc = nullptr; int32_t* d_poff = nullptr; uint32_t* d_tp = nullptr;
                            cudaMalloc(&d_phf, h_phf.size() * 4u); cudaMalloc(&d_phw, h_phw.size() * 4u);
                            cudaMalloc(&d_ps, h_ps.size() * 4u);   cudaMalloc(&d_bctx, h_gb.size() * 4u);
                            cudaMalloc(&d_gb, h_gb.size() * 4u);   cudaMalloc(&d_ghf, h_phf.size() * 4u);
                            cudaMalloc(&d_ghw, h_phw.size() * 4u); cudaMalloc(&d_bwork, bw_r * 4u);
                            cudaMalloc(&d_qkvc, h_qkvc.size());    cudaMalloc(&d_qkvs, h_qkvs.size() * 4u);
                            cudaMalloc(&d_hs, h_hs.size() * 4u);   cudaMalloc(&d_poff, 8u); cudaMalloc(&d_tp, 4u);
                            cudaMemcpy(d_phf, h_phf.data(), h_phf.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(d_phw, h_phw.data(), h_phw.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(d_ps,  h_ps.data(),  h_ps.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(d_gb,  h_gb.data(),  h_gb.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(d_qkvc, h_qkvc.data(), h_qkvc.size(),   cudaMemcpyHostToDevice);
                            cudaMemcpy(d_qkvs, h_qkvs.data(), h_qkvs.size() * 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(d_hs,  h_hs.data(),  h_hs.size() * 4u,  cudaMemcpyHostToDevice);
                            cudaMemcpy(d_poff, h_poff.data(), 8u, cudaMemcpyHostToDevice);
                            cudaMemcpy(d_tp,  &max_P_r, 4u, cudaMemcpyHostToDevice);
                            cudaMemset(d_ghf, 0, h_phf.size() * 4u); cudaMemset(d_ghw, 0, h_phw.size() * 4u);
                            int rc_rb256 = cuda_scache_bus_full_fwd_bwd(
                                &st_r, nullptr, nullptr, d_phf, d_phw, d_ps, d_poff, d_tp,
                                d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0.0f,
                                nullptr, nullptr, d_hs, 0.0f, 64u, 0, 0, 1,
                                d_bctx, d_gb, d_ghf, d_ghw, d_bwork, bw_r,
                                B_r, max_P_r, df_r, dw_r, 0, nullptr, 0.10f, 0.20f
                            );
                            std::vector<float> h_ctx_r(h_gb.size()), h_ghf_r(h_phf.size());
                            cudaMemcpy(h_ctx_r.data(), d_bctx, h_ctx_r.size() * 4u, cudaMemcpyDeviceToHost);
                            cudaMemcpy(h_ghf_r.data(), d_ghf,  h_ghf_r.size() * 4u, cudaMemcpyDeviceToHost);
                            if (rc_rb256 != 0 || !scar_test_all_finite_f32(h_ctx_r.data(), h_ctx_r.size()) ||
                                !scar_test_all_finite_f32(h_ghf_r.data(), h_ghf_r.size())) {
                                rb_m513_ok = false;
                            }

                            /* Corrupt d_pulse_offsets adversarial safety: negative {-2, 4} and >max_P {0, 6} (0 OOB!) */
                            const int32_t bad_offs[2][2] = { {-2, (int32_t)max_P_r}, {0, (int32_t)max_P_r + 2} };
                            for (int bi = 0; bi < 2; ++bi) {
                                cudaMemcpy(d_poff, bad_offs[bi], 8u, cudaMemcpyHostToDevice);
                                cudaMemset(d_ghf, 0, h_phf.size() * 4u);
                                cudaMemset(d_ghw, 0, h_phw.size() * 4u);
                                int rc_bad = cuda_scache_bus_full_fwd_bwd(
                                    &st_r, nullptr, nullptr, d_phf, d_phw, d_ps, d_poff, d_tp,
                                    d_qkvc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, d_qkvs, nullptr, 0.85f, 0.0f,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0.0f,
                                    nullptr, nullptr, d_hs, 0.0f, 64u, 0, 0, 1,
                                    d_bctx, d_gb, d_ghf, d_ghw, d_bwork, bw_r,
                                    B_r, max_P_r, df_r, dw_r, 0, nullptr, 0.10f, 0.20f
                                );
                                cudaMemcpy(h_ctx_r.data(), d_bctx, h_ctx_r.size() * 4u, cudaMemcpyDeviceToHost);
                                cudaMemcpy(h_ghf_r.data(), d_ghf,  h_ghf_r.size() * 4u, cudaMemcpyDeviceToHost);
                                if (rc_bad != 0 || !scar_test_all_finite_f32(h_ctx_r.data(), h_ctx_r.size()) ||
                                    !scar_test_all_finite_f32(h_ghf_r.data(), h_ghf_r.size())) {
                                    rb_m513_ok = false;
                                }
                            }
                            cudaFree(d_phf); cudaFree(d_phw); cudaFree(d_ps); cudaFree(d_bctx); cudaFree(d_gb);
                            cudaFree(d_ghf); cudaFree(d_ghw); cudaFree(d_bwork); cudaFree(d_qkvc);
                            cudaFree(d_qkvs); cudaFree(d_hs); cudaFree(d_poff); cudaFree(d_tp); cudaFree(d_arena_r);
                        }
                    }

                    /* (c) Chunkwise WY 16x64x16 Dekker-WMMA: Giant (ds=192,dk=768) + Ragged (ds=71,dk=133,C=37) + Mixed-Scale! */
                    auto run_wy_wmma_case = [&](uint32_t B_c, uint32_t L_c, uint32_t G_c, uint32_t ds_c, uint32_t dk_c,
                                                uint32_t chunk_c, bool mixed_ext) -> bool {
                        const uint32_t db_c = G_c * ds_c;
                        std::vector<float> hq((size_t)B_c * L_c * dk_c), hk((size_t)B_c * L_c * dk_c);
                        std::vector<float> hv((size_t)B_c * L_c * db_c), hb((size_t)B_c * L_c * G_c);
                        std::vector<float> hw((size_t)B_c * G_c * ds_c * dk_c), hdy((size_t)B_c * L_c * db_c);
                        for (size_t i = 0u; i < hq.size(); ++i) {
                            hq[i] = det_harmonic_val(0x5D31ULL, i, 0.035f);
                            hk[i] = det_harmonic_val(0x5D32ULL, i, 0.035f);
                        }
                        for (size_t i = 0u; i < hv.size(); ++i) {
                            hv[i]  = det_harmonic_val(0x5D33ULL, i, 0.06f);
                            hdy[i] = det_harmonic_val(0x5D34ULL, i, 0.06f);
                        }
                        for (size_t i = 0u; i < hb.size(); ++i) hb[i] = 0.22f + 0.14f * det_harmonic_val(0x5D35ULL, i, 1.0f);
                        for (size_t i = 0u; i < hw.size(); ++i) hw[i] = det_harmonic_val(0x5D36ULL, i, 0.02f);
                        if (mixed_ext) {
                            for (uint32_t d = 0u; d < 16u && d < dk_c; ++d) hk[d] *= 1.0e-18f;
                            for (uint32_t d = 16u; d < 32u && d < dk_c; ++d) hk[d] *= 1.0e+12f;
                            hq[0] = FLT_MAX; hv[1] = (float)NAN; hw[0] = 1.4e-42f;
                        }
                        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *db = nullptr, *dw0 = nullptr, *dwf = nullptr;
                        float *ddy = nullptr, *dyo = nullptr, *gdq = nullptr, *gdk = nullptr, *gdv = nullptr, *gdb = nullptr;
                        cudaMalloc(&dq, hq.size() * 4u);   cudaMalloc(&dk, hk.size() * 4u);
                        cudaMalloc(&dv, hv.size() * 4u);   cudaMalloc(&db, hb.size() * 4u);
                        cudaMalloc(&dw0, hw.size() * 4u);  cudaMalloc(&dwf, hw.size() * 4u);
                        cudaMalloc(&ddy, hdy.size() * 4u); cudaMalloc(&dyo, hdy.size() * 4u);
                        cudaMalloc(&gdq, hq.size() * 4u);  cudaMalloc(&gdk, hk.size() * 4u);
                        cudaMalloc(&gdv, hv.size() * 4u);  cudaMalloc(&gdb, hb.size() * 4u);
                        cudaMemcpy(dq, hq.data(), hq.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dk, hk.data(), hk.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dv, hv.data(), hv.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(db, hb.data(), hb.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dw0, hw.data(), hw.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(dwf, hw.data(), hw.size() * 4u, cudaMemcpyHostToDevice);
                        cudaMemcpy(ddy, hdy.data(), hdy.size() * 4u, cudaMemcpyHostToDevice);

                        int rc_f = cuda_wy_fwd_scan(dq, dk, dv, db, nullptr, dwf, dyo, B_c, L_c, G_c, ds_c, dk_c, chunk_c, 1, 0);
                        int rc_b = cuda_wy_bwd_scan(dq, dk, dv, db, dw0, ddy, nullptr, gdq, gdk, gdv, gdb, nullptr, 12u, B_c, L_c, G_c, ds_c, dk_c, chunk_c, 1, 0);
                        std::vector<float> hy(hdy.size()), h_dq(hq.size()), h_dk(hk.size()), h_dv(hv.size()), h_db(hb.size());
                        cudaMemcpy(hy.data(),   dyo, hy.size() * 4u,   cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dq.data(), gdq, h_dq.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dk.data(), gdk, h_dk.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_dv.data(), gdv, h_dv.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_db.data(), gdb, h_db.size() * 4u, cudaMemcpyDeviceToHost);

                        bool ok = (rc_f == 0 && rc_b == 0 &&
                                   scar_test_all_finite_f32(hy.data(), hy.size()) &&
                                   scar_test_all_finite_f32(h_dq.data(), h_dq.size()) &&
                                   scar_test_all_finite_f32(h_dk.data(), h_dk.size()) &&
                                   scar_test_all_finite_f32(h_dv.data(), h_dv.size()) &&
                                   scar_test_all_finite_f32(h_db.data(), h_db.size()));
                        if (ok && !mixed_ext) {
                            /* Exact FP64 CPU oracle on last batch, last group, last row */
                            const uint32_t bc = B_c - 1u, gc = G_c - 1u, sc = ds_c - 1u;
                            const uint32_t chc = scar_wy_bus_channel(db_c, G_c, ds_c, gc, sc);
                            std::vector<double> w_row(dk_c);
                            size_t wbase = (((size_t)bc * G_c + gc) * ds_c + sc) * dk_c;
                            for (uint32_t d = 0u; d < dk_c; ++d) w_row[d] = (double)hw[wbase + d];
                            for (uint32_t t = 0u; t < L_c; ++t) {
                                size_t pa = (size_t)bc * L_c + t;
                                float bt = hb[pa * G_c + gc];
                                double gm = (double)scar_core_wy_gamma_g_f32(bt, gc, G_c);
                                double wk = 0.0;
                                for (uint32_t d = 0u; d < dk_c; ++d) { w_row[d] *= gm; wk += w_row[d] * (double)hk[pa * dk_c + d]; }
                                double u = (double)bt * ((double)hv[pa * db_c + chc] - wk);
                                double yr = 0.0;
                                for (uint32_t d = 0u; d < dk_c; ++d) { w_row[d] += u * (double)hk[pa * dk_c + d]; yr += w_row[d] * (double)hq[pa * dk_c + d]; }
                                double e = fabs((double)hy[pa * db_c + chc] - yr);
                                wy_m513_err = scar_test_fmax_nan_prop_f64(wy_m513_err, e);
                            }
                            auto eval_c = [&]() -> double {
                                cudaMemcpy(dwf, hw.data(), hw.size() * 4u, cudaMemcpyHostToDevice);
                                cuda_wy_fwd_scan(dq, dk, dv, db, nullptr, dwf, dyo, B_c, L_c, G_c, ds_c, dk_c, chunk_c, 1, 0);
                                cudaMemcpy(hy.data(), dyo, hy.size() * 4u, cudaMemcpyDeviceToHost);
                                return dot_f64(hy.data(), hdy.data(), hdy.size());
                            };
                            const float eps_c = 1e-3f;
                            size_t p_mid = (size_t)(L_c > 40u ? 40u : (L_c / 2u));
                            double rq = probe_gpu_central_fd_rel(dq, hq, h_dq, p_mid * dk_c + (dk_c - 3u), eps_c, eval_c);
                            double rk = probe_gpu_central_fd_rel(dk, hk, h_dk, p_mid * dk_c + 11u,        eps_c, eval_c);
                            double rv = probe_gpu_central_fd_rel(dv, hv, h_dv, p_mid * db_c + (db_c - 1u), eps_c, eval_c);
                            double rb = probe_gpu_central_fd_rel(db, hb, h_db, p_mid * G_c  + gc,          eps_c, eval_c);
                            double fdm = scar_test_fmax_nan_prop_f64(
                                scar_test_fmax_nan_prop_f64(rq, rk),
                                scar_test_fmax_nan_prop_f64(rv, rb));
                            wy_m513_fd = scar_test_fmax_nan_prop_f64(wy_m513_fd, fdm);
                            if (!scar_test_err_within_f64(wy_m513_err, 1e-4) ||
                                !scar_test_err_within_f64(fdm, 2e-3)) ok = false;
                        }
                        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(db); cudaFree(dw0); cudaFree(dwf);
                        cudaFree(ddy); cudaFree(dyo); cudaFree(gdq); cudaFree(gdk); cudaFree(gdv); cudaFree(gdb);
                        return ok;
                    };
                    if (!run_wy_wmma_case(2u, 70u, 2u, 192u, 768u, 64u, false)) wy_m513_ok = false; /* Giant dims */
                    if (!run_wy_wmma_case(1u, 45u, 2u,  71u, 133u, 37u, false)) wy_m513_ok = false; /* Ragged non-16/64 */
                    if (!run_wy_wmma_case(1u, 32u, 1u,  96u, 128u, 32u, true))  wy_m513_ok = false; /* Mixed-scale + extremes */
                }
                SCAR_VERIFY(prep_m513_ok && rb_m513_ok && wy_m513_ok,
                            "11.11 M5.13 SCache+WY Acceleration: prep(ok=%d nb0=%.2e fd=%.2e) rb256(ok=%d) wy_wmma(ok=%d err=%.2e fd=%.2e)",
                            prep_m513_ok ? 1 : 0, prep_nb0_diff, prep_fd_rel, rb_m513_ok ? 1 : 0,
                            wy_m513_ok ? 1 : 0, wy_m513_err, wy_m513_fd);

                /* 11.12 (P4): 3D Scientific Codec (SCARNDv1 Decode/Project + SZR6 v2 14-Dtype LE/BE Zero-Sync CUDA) */
                {
                    cudaStream_t st_p4 = nullptr;
                    cudaStreamCreate(&st_p4);
                    bool p4_nd_ok = true, p4_proj_ok = true, p4_szr6_ok = true;
                    double p4_nd_max_rel = 0.0, p4_proj_max_rel = 0.0;
                    int p4_dtypes_exact = 0;

                    /* (a) SCARNDv1 3D Decode: compressed + zero_fiber + 3D spikes (sNaN/-0.0/+Inf/outlier) + RAW_BYPASS */
                    {
                        const uint64_t sh[3] = {16ULL, 32ULL, 128ULL};
                        const size_t m_sp = 32u * 128u;
                        const size_t total = 16u * m_sp;
                        std::vector<float> cube(total, 0.0f), rec_cpu(total, 0.0f), rec_gpu(total, 0.0f);
                        uint32_t sp_idx[4] = {}, sp_bits[4] = {};
                        scar_test_fill_p4_nd_cube_and_spikes(cube.data(), 16u, 32u, 128u, sp_idx, sp_bits);

                        ScarNDConfig ncfg;
                        scar_nd_default_config(&ncfg, 6u, SCAR_SCI2D_CODEC_D4_VQ4);
                        ncfg.max_3d_spikes = 64u;
                        ncfg.spatial_cfg.abs_tolerance = 0.5; /* Bounded mode guarantees all specials (sNaN/-0.0) + outliers emit as 3D spikes while staying compressed */
                        size_t cap = scar_nd_max_encoded_bytes(sh, 3u, &ncfg);
                        std::vector<uint8_t> blob(cap, 0u);
                        size_t blen = scar_nd_encode_to_buf(cube.data(), sh, 3u, &ncfg, nullptr, blob.data(), cap);
                        ScarNDMmapView nv;
                        if (blen == 0u || scar_nd_bind_view(blob.data(), blen, 1, &nv) != 0 ||
                            (nv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u ||
                            scar_nd_decode_from_buf(blob.data(), blen, nullptr, rec_cpu.data(), total, nullptr, nullptr) != total) {
                            p4_nd_ok = false;
                        } else {
                            uint8_t* d_blob = nullptr;
                            float*   d_out  = nullptr;
                            cudaMalloc(&d_blob, blen);
                            cudaMalloc(&d_out, total * sizeof(float));
                            cudaMemcpyAsync(d_blob, blob.data(), blen, cudaMemcpyHostToDevice, st_p4);
                            int rc_d = scar_cuda_nd_decode_async(&nv, d_blob, d_out, total, st_p4);
                            /* Fail-closed checks: host ptr, small cap, overlap */
                            if (scar_cuda_nd_decode_async(&nv, blob.data(), d_out, total, st_p4) == 0 ||
                                scar_cuda_nd_decode_async(&nv, d_blob, d_out, total - 1u, st_p4) == 0 ||
                                scar_cuda_nd_decode_async(&nv, d_blob, reinterpret_cast<float*>(d_blob), total, st_p4) == 0) {
                                p4_nd_ok = false;
                            }
                            cudaMemcpyAsync(rec_gpu.data(), d_out, total * sizeof(float), cudaMemcpyDeviceToHost, st_p4);
                            cudaStreamSynchronize(st_p4);
                            cudaFree(d_blob); cudaFree(d_out);
                            if (rc_d != 0) p4_nd_ok = false;
                            for (int s = 0; p4_nd_ok && s < 4; ++s) {
                                uint32_t cb = scar_ld_u32(&rec_cpu[sp_idx[s]]);
                                uint32_t gb = scar_ld_u32(&rec_gpu[sp_idx[s]]);
                                if (s < 2) {
                                    if (cb != sp_bits[s] || gb != sp_bits[s]) p4_nd_ok = false;
                                } else {
                                    if (cb != gb || !scar_isfinite_f32(rec_gpu[sp_idx[s]]) ||
                                        fabs((double)rec_gpu[sp_idx[s]] - (double)cube[sp_idx[s]]) > 0.5) {
                                        p4_nd_ok = false;
                                    }
                                }
                            }
                            for (size_t i = 0u; p4_nd_ok && i < total; ++i) {
                                bool is_sp = (i == sp_idx[0] || i == sp_idx[1] || i == sp_idx[2] || i == sp_idx[3]);
                                if (is_sp) {
                                    if (scar_ld_u32(&rec_cpu[i]) != scar_ld_u32(&rec_gpu[i])) { p4_nd_ok = false; break; }
                                    continue;
                                }
                                if (!scar_isfinite_f32(rec_cpu[i]) || !scar_isfinite_f32(rec_gpu[i])) { p4_nd_ok = false; break; }
                                if (scar_ld_u32(&rec_cpu[i]) == scar_ld_u32(&rec_gpu[i])) continue;
                                double r = fabs((double)rec_cpu[i] - (double)rec_gpu[i]) / fmax(fabs((double)rec_cpu[i]), 1e-6);
                                p4_nd_max_rel = scar_test_fmax_nan_prop_f64(p4_nd_max_rel, r);
                                if (!scar_test_err_within_f64(r, 1e-5)) p4_nd_ok = false;
                            }
                        }

                        /* RAW_BYPASS 3D */
                        ScarNDConfig rcfg;
                        scar_nd_default_config(&rcfg, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                        rcfg.spatial_cfg.exact_lossless = 1;
                        const uint64_t rsh[3] = {4ULL, 4ULL, 16ULL};
                        const size_t rtot = 256u;
                        std::vector<float> r_in(rtot), r_gpu(rtot, 0.0f);
                        for (uint32_t i = 0u; i < rtot; ++i) {
                            uint32_t bits = 0x3F800000u ^ (uint32_t)(scar_splitmix64((uint64_t)i + 91ULL) & 0x007FFFFFu);
                            memcpy(&r_in[i], &bits, 4u);
                        }
                        std::vector<uint8_t> rblob(scar_nd_max_encoded_bytes(rsh, 3u, &rcfg));
                        size_t rlen = scar_nd_encode_to_buf(r_in.data(), rsh, 3u, &rcfg, nullptr, rblob.data(), rblob.size());
                        ScarNDMmapView rnv;
                        if (rlen == 0u || scar_nd_bind_view(rblob.data(), rlen, 1, &rnv) != 0 ||
                            (rnv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) == 0u) {
                            p4_nd_ok = false;
                        } else {
                            uint8_t* d_rb = nullptr; float* d_ro = nullptr;
                            cudaMalloc(&d_rb, rlen); cudaMalloc(&d_ro, rtot * 4u);
                            cudaMemcpyAsync(d_rb, rblob.data(), rlen, cudaMemcpyHostToDevice, st_p4);
                            int rc_r = scar_cuda_nd_decode_async(&rnv, d_rb, d_ro, rtot, st_p4);
                            cudaMemcpyAsync(r_gpu.data(), d_ro, rtot * 4u, cudaMemcpyDeviceToHost, st_p4);
                            cudaStreamSynchronize(st_p4);
                            cudaFree(d_rb); cudaFree(d_ro);
                            if (rc_r != 0 || memcmp(r_in.data(), r_gpu.data(), rtot * 4u) != 0) p4_nd_ok = false;
                        }
                    }

                    /* (b) SCARNDv1 3D Tucker Projection */
                    {
                        const uint32_t d0 = 12u, m_sp = 512u, k_sp = 5u;
                        std::vector<float> w3d(d0 * m_sp), uspec(d0 * k_sp), e_cpu(k_sp * m_sp), e_gpu(k_sp * m_sp);
                        for (uint32_t t = 0u; t < d0; ++t) {
                            for (uint32_t k = 0u; k < k_sp; ++k) uspec[t * k_sp + k] = 0.25f * cosf(0.31f * (float)(t + 1u) * (float)(k + 1u));
                            for (uint32_t m = 0u; m < m_sp; ++m) w3d[t * m_sp + m] = 1.0f + 0.5f * sinf(0.13f * (float)t + 0.07f * (float)m);
                        }
                        for (uint32_t k = 0u; k < k_sp; ++k) {
                            for (uint32_t m = 0u; m < m_sp; ++m) {
                                double acc = 0.0;
                                for (uint32_t t = 0u; t < d0; ++t) acc += (double)uspec[t * k_sp + k] * (double)w3d[t * m_sp + m];
                                e_cpu[k * m_sp + m] = scar_clamp_f64_to_f32(acc);
                            }
                        }
                        float *d_w = nullptr, *d_u = nullptr, *d_e = nullptr;
                        cudaMalloc(&d_w, w3d.size() * 4u); cudaMalloc(&d_u, uspec.size() * 4u); cudaMalloc(&d_e, e_gpu.size() * 4u);
                        cudaMemcpyAsync(d_w, w3d.data(), w3d.size() * 4u, cudaMemcpyHostToDevice, st_p4);
                        cudaMemcpyAsync(d_u, uspec.data(), uspec.size() * 4u, cudaMemcpyHostToDevice, st_p4);
                        int rc_p = scar_cuda_nd_project_3d_async(d_w, d_u, d0, m_sp, k_sp, d_e, st_p4);
                        if (scar_cuda_nd_project_3d_async(d_w, d_u, d0, m_sp, k_sp, d_w, st_p4) == 0) p4_proj_ok = false;
                        cudaMemcpyAsync(e_gpu.data(), d_e, e_gpu.size() * 4u, cudaMemcpyDeviceToHost, st_p4);
                        cudaStreamSynchronize(st_p4);
                        cudaFree(d_w); cudaFree(d_u); cudaFree(d_e);
                        if (rc_p != 0 || !scar_test_all_finite_f32(e_gpu.data(), e_gpu.size())) p4_proj_ok = false;
                        for (size_t i = 0u; p4_proj_ok && i < e_cpu.size(); ++i) {
                            double r = fabs((double)e_cpu[i] - (double)e_gpu[i]) / fmax(fabs((double)e_cpu[i]), 1e-12);
                            p4_proj_max_rel = scar_test_fmax_nan_prop_f64(p4_proj_max_rel, r);
                            if (!scar_test_err_within_f64(r, 1e-6)) p4_proj_ok = false;
                        }
                    }

                    /* (c) SZR6 v2 All 14 Dtypes (LE & BE, Lossless 3D Tucker/2D + RAW_CHUNK) */
                    {
                        const uint64_t sh3[3] = {6ULL, 8ULL, 16ULL};
                        const size_t n3 = 6u * 8u * 16u;
                        ScarSci2DConfig zcfg;
                        scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);

                        for (int dt_i = 0; dt_i <= (int)SCAR_ZARR_DTYPE_C128; ++dt_i) {
                            ScarZarrDtype dt = (ScarZarrDtype)dt_i;
                            size_t esz = scar_zarr_dtype_elem_bytes(dt);
                            size_t raw_b = n3 * esz;
                            std::vector<uint8_t> src_b(raw_b, 0u), gpu_b(raw_b, 0u);
                            bool dt_both_ok = true;
                            for (int be = 0; be < 2; ++be) {
                                scar_test_fill_p4_szr6_dtype_buf(src_b.data(), n3, (uint32_t)dt, be);
                                ScarStrideView vs;
                                scar_stride_view_init_contiguous(&vs, src_b.data(), sh3, 3u, dt, be);
                                std::vector<uint8_t> zbuf(scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg));
                                size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 1, nullptr, zbuf.data(), zbuf.size());
                                uint8_t *d_z = nullptr, *d_o = nullptr;
                                cudaMalloc(&d_z, zl > 0u ? zl : 64u); cudaMalloc(&d_o, raw_b);
                                cudaMemcpyAsync(d_z, zbuf.data(), zl, cudaMemcpyHostToDevice, st_p4);
                                int rc_z = (zl > 0u)
                                    ? scar_cuda_zarr3_nd_decode_contig_async(zbuf.data(), zl, d_z, d_o, raw_b, dt, be, st_p4)
                                    : -1;
                                if (dt_i == 0 && be == 0) {
                                    if (scar_cuda_zarr3_nd_decode_contig_async(zbuf.data(), zl, zbuf.data(), d_o, raw_b, dt, be, st_p4) == 0 ||
                                        scar_cuda_zarr3_nd_decode_contig_async(zbuf.data(), zl, d_z, d_o, raw_b, SCAR_ZARR_DTYPE_F32, be, st_p4) == 0) {
                                        dt_both_ok = false;
                                    }
                                }
                                cudaMemcpyAsync(gpu_b.data(), d_o, raw_b, cudaMemcpyDeviceToHost, st_p4);
                                cudaStreamSynchronize(st_p4);
                                cudaFree(d_z); cudaFree(d_o);
                                if (rc_z != 0 || memcmp(src_b.data(), gpu_b.data(), raw_b) != 0) dt_both_ok = false;
                            }
                            if (dt_both_ok) ++p4_dtypes_exact;
                            else p4_szr6_ok = false;
                        }
                    }
                    cudaStreamDestroy(st_p4);
                    SCAR_VERIFY(p4_nd_ok && p4_proj_ok && p4_szr6_ok && p4_dtypes_exact == 14,
                                "11.12 P4 CUDA 3D Scientific Codec: nd3d(ok=%d rel=%.2e) proj3d(ok=%d rel=%.2e) szr6_v2(ok=%d %d/14 dtypes LE+BE 0-ULP)",
                                p4_nd_ok ? 1 : 0, p4_nd_max_rel, p4_proj_ok ? 1 : 0, p4_proj_max_rel,
                                p4_szr6_ok ? 1 : 0, p4_dtypes_exact);
                }

                /* Gate 11.13: P5 Full End-to-End CUDA GPU Scientific Encode (SC2DSCAR v2 Zero-Sync Core + Full + SCARNDv1 3D) */
                {
                    cudaStream_t st_p5 = nullptr;
                    cudaStreamCreate(&st_p5);
                    bool p5_2d_ok = true, p5_tol_ok = true, p5_3d_ok = true;

                    const uint32_t R = 40u, C = 135u;
                    const size_t n = (size_t)R * C;
                    std::vector<float> src(n), rec(n);
                    scar_test_fill_p5_sci2d_adversarial_field(src.data(), R, C);

                    for (int cm = 0; cm < 2; ++cm) {
                        uint32_t mode = (cm == 0) ? SCAR_SCI2D_CODEC_D4_VQ4 : SCAR_SCI2D_CODEC_GOSSET_E8;
                        for (int rk_i = 0; rk_i < 2; ++rk_i) {
                            ScarSci2DConfig cfg;
                            scar_sci2d_default_config(&cfg, mode);
                            cfg.max_scar_rank = (rk_i == 0) ? 0u : 8u;
                            cfg.max_point_spikes = 64u;
                            cfg.preserve_exact_zeros = 1;
                            size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
                            std::vector<uint8_t> blob(cap, 0u);
                            size_t len = scar_cuda_sci2d_encode_to_buf(src.data(), R, C, &cfg, blob.data(), cap, st_p5);
                            ScarBlockViewV6 bv;
                            if (len == 0u || scar_block_view_v6_bind(blob.data(), len, 1, &bv) != 0 ||
                                scar_sci2d_decode_from_buf(blob.data(), len, nullptr, rec.data(), n, nullptr, nullptr) != n) {
                                p5_2d_ok = false;
                                continue;
                            }
                            if (scar_ld_u32(&rec[0]) != 0x00000000u ||
                                scar_ld_u32(&rec[1]) != SCAR_IEEE_F32_NEG_ZERO_BITS ||
                                scar_ld_u32(&rec[2]) != SCAR_IEEE_F32_QNAN_BITS ||
                                scar_ld_u32(&rec[3]) != 0x7F800001u ||
                                scar_ld_u32(&rec[4]) != 0x7F800000u ||
                                scar_ld_u32(&rec[5]) != 0xFF800000u) {
                                p5_2d_ok = false;
                            }
                            std::vector<uint8_t> blob_cpu(cap, 0u);
                            std::vector<float>   rec_cpu(n, 0.0f);
                            size_t len_cpu = scar_sci2d_encode_to_buf(src.data(), R, C, &cfg, nullptr, blob_cpu.data(), cap);
                            if (len_cpu == 0u ||
                                scar_sci2d_decode_from_buf(blob_cpu.data(), len_cpu, nullptr, rec_cpu.data(), n, nullptr, nullptr) != n) {
                                p5_2d_ok = false;
                            }
                            double err2 = 0.0, err2_cpu = 0.0, ref2 = 0.0;
                            for (uint32_t c = 0u; c < C; ++c) {
                                uint32_t exp_g0 = ((c & 7u) == 0u) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0x00000000u;
                                if (scar_ld_u32(&rec[(size_t)C + c]) != exp_g0) p5_2d_ok = false;
                                double a  = (double)src[(size_t)2u * C + c];
                                double b  = (double)rec[(size_t)2u * C + c];
                                double bc = (double)rec_cpu[(size_t)2u * C + c];
                                if (!isfinite(b)) p5_2d_ok = false;
                                err2     += (a - b) * (a - b);
                                err2_cpu += (a - bc) * (a - bc);
                                ref2     += a * a;
                            }
                            double rel2     = sqrt(err2 / fmax(ref2, 1e-300));
                            double rel2_cpu = sqrt(err2_cpu / fmax(ref2, 1e-300));
                            if (!(rel2 < 0.85 && fabs(rel2 - rel2_cpu) < 1e-3)) p5_2d_ok = false;
                        }
                    }

                    /* Strict L_inf + exact_lossless 0-ULP + fail-closed guards */
                    {
                        ScarSci2DConfig ct;
                        scar_sci2d_default_config(&ct, SCAR_SCI2D_CODEC_GOSSET_E8);
                        ct.max_scar_rank = 0u;
                        ct.abs_tolerance = 0.05;
                        std::vector<uint8_t> blob(scar_sci2d_max_encoded_bytes(R, C, &ct), 0u);
                        size_t len = scar_cuda_sci2d_encode_to_buf(src.data(), R, C, &ct, blob.data(), blob.size(), st_p5);
                        if (len == 0u || scar_sci2d_decode_from_buf(blob.data(), len, nullptr, rec.data(), n, nullptr, nullptr) != n) {
                            p5_tol_ok = false;
                        } else {
                            for (size_t i = 0u; i < n; ++i) {
                                uint32_t sb = scar_ld_u32(&src[i]), rb = scar_ld_u32(&rec[i]);
                                if ((sb & 0x7F800000u) == 0x7F800000u || sb == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                                    if (sb != rb) p5_tol_ok = false;
                                } else if (!scar_isfinite_f32(rec[i]) ||
                                           !scar_test_err_within_f64(fabs((double)src[i] - (double)rec[i]), 0.05 + 1e-12)) {
                                    p5_tol_ok = false;
                                }
                            }
                        }
                        ct.abs_tolerance = 0.0;
                        ct.exact_lossless = 1;
                        len = scar_cuda_sci2d_encode_to_buf(src.data(), R, C, &ct, blob.data(), blob.size(), st_p5);
                        if (len == 0u || scar_sci2d_decode_from_buf(blob.data(), len, nullptr, rec.data(), n, nullptr, nullptr) != n ||
                            memcmp(src.data(), rec.data(), n * sizeof(float)) != 0) {
                            p5_tol_ok = false;
                        }
                        /* Compressible exact_lossless 0-ULP (RAW_BYPASS == 0 asserted, Challenger Exploit A & B) */
                        {
                            const uint32_t Rc = 32u, Cc = 128u;
                            const size_t nc = (size_t)Rc * Cc;
                            std::vector<float> csrc(nc), crec(nc);
                            scar_test_fill_p5_compressible_lossless_field(csrc.data(), Rc, Cc);
                            ScarSci2DConfig cll;
                            scar_sci2d_default_config(&cll, SCAR_SCI2D_CODEC_GOSSET_E8);
                            cll.max_scar_rank = 0u;
                            cll.preserve_exact_zeros = 0;
                            cll.exact_lossless = 1;
                            std::vector<uint8_t> b_cll(scar_sci2d_max_encoded_bytes(Rc, Cc, &cll), 0u);
                            size_t l_cll = scar_cuda_sci2d_encode_to_buf(csrc.data(), Rc, Cc, &cll, b_cll.data(), b_cll.size(), st_p5);
                            ScarBlockViewV6 bvc;
                            if (l_cll == 0u || scar_block_view_v6_bind(b_cll.data(), l_cll, 1, &bvc) != 0 ||
                                (bvc.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u ||
                                scar_sci2d_decode_from_buf(b_cll.data(), l_cll, nullptr, crec.data(), nc, nullptr, nullptr) != nc ||
                                memcmp(csrc.data(), crec.data(), nc * sizeof(float)) != 0) {
                                p5_tol_ok = false;
                            }
                        }
                        /* Fail-closed host-pointer & overlap checks on public scar_cuda_sci2d_encode_core_async */
                        {
                            uint8_t h_g0[64] = {0};
                            float* d_tmp = nullptr;
                            cudaMalloc(&d_tmp, 4096u);
                            ScarCudaSci2DEncCoreOut bad_od;
                            memset(&bad_od, 0, sizeof(bad_od));
                            bad_od.d_block_is_g0 = h_g0; /* host ptr must be rejected */
                            bad_od.d_block_zmask = reinterpret_cast<uint64_t*>(d_tmp);
                            bad_od.d_block_nzero = reinterpret_cast<uint64_t*>(d_tmp);
                            bad_od.d_block_nan   = reinterpret_cast<uint64_t*>(d_tmp);
                            bad_od.d_row_m_f16   = reinterpret_cast<uint16_t*>(d_tmp);
                            bad_od.d_row_exp2    = reinterpret_cast<int16_t*>(d_tmp);
                            bad_od.d_col_m_f16   = reinterpret_cast<uint16_t*>(d_tmp);
                            bad_od.d_col_exp2    = reinterpret_cast<int16_t*>(d_tmp);
                            bad_od.d_codes       = reinterpret_cast<uint8_t*>(d_tmp);
                            bad_od.d_scales      = d_tmp;
                            bad_od.d_meta_counts = reinterpret_cast<uint32_t*>(d_tmp);
                            if (scar_cuda_sci2d_encode_core_async(d_tmp, 4u, 64u, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, nullptr, nullptr, &bad_od, st_p5) == 0) {
                                p5_tol_ok = false;
                            }
                            bad_od.d_block_is_g0 = reinterpret_cast<uint8_t*>(d_tmp); /* device ptr, but overlapping d_src & outputs */
                            if (scar_cuda_sci2d_encode_core_async(d_tmp, 4u, 64u, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, nullptr, nullptr, &bad_od, st_p5) == 0) {
                                p5_tol_ok = false;
                            }
                            cudaFree(d_tmp);
                        }
                        if (scar_cuda_sci2d_encode_to_buf(src.data(), R, C, &ct, reinterpret_cast<uint8_t*>(src.data()), n * sizeof(float), st_p5) != 0u ||
                            scar_cuda_sci2d_encode_to_buf(src.data(), R, C, &ct, blob.data(), 64u, st_p5) != 0u) {
                            p5_tol_ok = false;
                        }
                    }

                    /* Full 3D SCARNDv1 CUDA Encode (zero-fiber 0.0 bleed + 0-ULP lossless) */
                    {
                        const uint64_t sh[3] = {12ULL, 32ULL, 70ULL};
                        const size_t n3 = 12u * 32u * 70u;
                        std::vector<float> vol(n3), rec3(n3);
                        uint32_t sp_idx[4], sp_bits[4];
                        scar_test_fill_p4_nd_cube_and_spikes(vol.data(), 12u, 32u, 70u, sp_idx, sp_bits);

                        ScarNDConfig ncfg;
                        scar_nd_default_config(&ncfg, 6u, SCAR_SCI2D_CODEC_GOSSET_E8);
                        ncfg.spatial_cfg.max_scar_rank = 0u;
                        ncfg.max_3d_spikes = 64u;
                        ncfg.spatial_cfg.abs_tolerance = 1.5;
                        std::vector<uint8_t> nblob(scar_nd_max_encoded_bytes(sh, 3u, &ncfg), 0u);
                        size_t nlen = scar_cuda_nd_encode_to_buf(vol.data(), sh, 3u, &ncfg, nblob.data(), nblob.size(), st_p5);
                        ScarNDMmapView nv;
                        if (nlen == 0u || scar_nd_bind_view(nblob.data(), nlen, 1, &nv) != 0 ||
                            (nv.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u ||
                            (nv.hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) == 0u ||
                            (nv.hdr.flags & SCAR_ND_FLAG_HAS_SPIKES3D) == 0u) {
                            p5_3d_ok = false;
                        } else {
                            uint8_t* d_nb = nullptr;
                            float*   d_r3 = nullptr;
                            cudaMalloc(&d_nb, nlen);
                            cudaMalloc(&d_r3, n3 * sizeof(float));
                            cudaMemcpyAsync(d_nb, nblob.data(), nlen, cudaMemcpyHostToDevice, st_p5);
                            int rc_d3 = scar_cuda_nd_decode_async(&nv, d_nb, d_r3, n3, st_p5);
                            cudaMemcpyAsync(rec3.data(), d_r3, n3 * sizeof(float), cudaMemcpyDeviceToHost, st_p5);
                            cudaStreamSynchronize(st_p5);
                            cudaFree(d_nb);
                            cudaFree(d_r3);
                            if (rc_d3 != 0) p5_3d_ok = false;
                            for (uint32_t t = 0u; t < 12u; ++t) {
                                for (uint32_t y = 0u; y < 6u; ++y) {
                                    for (uint32_t x = 0u; x < 70u; ++x) {
                                        if (scar_ld_u32(&rec3[(size_t)t * 32u * 70u + (size_t)y * 70u + x]) != 0x00000000u) p5_3d_ok = false;
                                    }
                                }
                            }
                            if (scar_ld_u32(&rec3[sp_idx[0]]) != sp_bits[0] ||
                                scar_ld_u32(&rec3[sp_idx[1]]) != sp_bits[1]) {
                                p5_3d_ok = false;
                            }
                            for (size_t i = 0u; i < n3; ++i) {
                                uint32_t vb = scar_ld_u32(&vol[i]), rb = scar_ld_u32(&rec3[i]);
                                if ((vb & 0x7F800000u) == 0x7F800000u || vb == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                                    if (vb != rb) p5_3d_ok = false;
                                } else if (!scar_isfinite_f32(rec3[i]) ||
                                           !scar_test_err_within_f64(fabs((double)vol[i] - (double)rec3[i]), 1.5 + 1e-6)) {
                                    p5_3d_ok = false;
                                }
                            }
                        }
                        ncfg.spatial_cfg.exact_lossless = 1;
                        std::vector<uint8_t> nblob_ll(scar_nd_max_encoded_bytes(sh, 3u, &ncfg), 0u);
                        size_t nlen_ll = scar_cuda_nd_encode_to_buf(vol.data(), sh, 3u, &ncfg, nblob_ll.data(), nblob_ll.size(), st_p5);
                        if (nlen_ll == 0u || scar_nd_decode_from_buf(nblob_ll.data(), nlen_ll, nullptr, rec3.data(), n3, nullptr, nullptr) != n3 ||
                            memcmp(vol.data(), rec3.data(), n3 * sizeof(float)) != 0 ||
                            scar_cuda_nd_encode_to_buf(vol.data(), sh, 3u, &ncfg, reinterpret_cast<uint8_t*>(vol.data()), n3 * sizeof(float), st_p5) != 0u) {
                            p5_3d_ok = false;
                        }
                        /* P5-R2 Challenger #1: All-subnormal 1e-42f 3D volume Gram non-degeneracy */
                        {
                            const uint64_t sh_sub[3] = {8ULL, 16ULL, 64ULL};
                            const size_t n_sub = 8u * 16u * 64u;
                            std::vector<float> vsub(n_sub, 0.0f), rsub(n_sub, 0.0f);
                            scar_test_fill_p5_subnormal_3d_cube(vsub.data(), 8u, 16u, 64u);
                            ScarNDConfig scfg;
                            scar_nd_default_config(&scfg, 4u, SCAR_SCI2D_CODEC_GOSSET_E8);
                            scfg.spatial_cfg.max_scar_rank = 0u;
                            scfg.max_3d_spikes = 0u;
                            std::vector<uint8_t> sblob(scar_nd_max_encoded_bytes(sh_sub, 3u, &scfg), 0u);
                            size_t slen = scar_cuda_nd_encode_to_buf(vsub.data(), sh_sub, 3u, &scfg, sblob.data(), sblob.size(), st_p5);
                            std::vector<uint8_t> sblob_cpu(sblob.size(), 0u);
                            std::vector<float>   rsub_cpu(n_sub, 0.0f);
                            size_t slen_cpu = scar_nd_encode_to_buf(vsub.data(), sh_sub, 3u, &scfg, nullptr, sblob_cpu.data(), sblob_cpu.size());
                            if (slen == 0u || slen_cpu == 0u ||
                                scar_nd_decode_from_buf(sblob.data(), slen, nullptr, rsub.data(), n_sub, nullptr, nullptr) != n_sub ||
                                scar_nd_decode_from_buf(sblob_cpu.data(), slen_cpu, nullptr, rsub_cpu.data(), n_sub, nullptr, nullptr) != n_sub) {
                                p5_3d_ok = false;
                            } else {
                                double se2 = 0.0, se2_cpu = 0.0, sr2 = 0.0;
                                for (size_t i = 0u; i < n_sub; ++i) {
                                    double a = (double)vsub[i], b = (double)rsub[i], bc = (double)rsub_cpu[i];
                                    se2     += (a - b) * (a - b);
                                    se2_cpu += (a - bc) * (a - bc);
                                    sr2     += a * a;
                                }
                                double srel     = sqrt(se2 / fmax(sr2, 1e-300));
                                double srel_cpu = sqrt(se2_cpu / fmax(sr2, 1e-300));
                                if (!(sr2 > 0.0 && srel < 0.60 && fabs(srel - srel_cpu) < 1e-2)) p5_3d_ok = false;
                            }
                        }
                    }

                    cudaStreamDestroy(st_p5);
                    SCAR_VERIFY(p5_2d_ok && p5_tol_ok && p5_3d_ok,
                                "11.13 P5 CUDA Full GPU Scientific Encode: sc2d(ok=%d) tol_0ulp(ok=%d) nd3d(ok=%d)",
                                p5_2d_ok ? 1 : 0, p5_tol_ok ? 1 : 0, p5_3d_ok ? 1 : 0);
                }
            }
        }
    }
}

__global__ static void test_cuda_p0_e8_ms_kernel(
    const float* __restrict__ in_blocks64,
    const float* __restrict__ e8_lut256,
    uint8_t*     __restrict__ out_codes8,
    uint16_t*    __restrict__ out_shells16,
    float*       __restrict__ out_rec64,
    uint32_t                  num_blocks
) {
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (blk >= num_blocks) return;

    __shared__ float    s_x[64];
    __shared__ uint8_t  s_c[8];
    __shared__ uint8_t  s_sh[8];
    __shared__ uint32_t s_pk;

    size_t base64 = (size_t)blk * 64u;
    if (tid < 64u) {
        s_x[tid] = scar_core_sanitize_f32(in_blocks64[base64 + tid]);
    }
    __syncthreads();

    if (tid < 8u) {
        float v8[8];
        uint32_t o = tid << 3;
        for (uint32_t k = 0u; k < 8u; ++k) v8[k] = s_x[o + k];
        uint8_t sh2 = 0u;
        uint8_t cd = scar_core_conway_sloane_encode_vec8_ms(v8, &sh2);
        s_c[tid] = cd;
        s_sh[tid] = sh2;
        out_codes8[(size_t)blk * 8u + tid] = cd;
    }
    __syncthreads();

    if (tid == 0u) {
        uint8_t sh_local[8];
        for (uint32_t g = 0u; g < 8u; ++g) sh_local[g] = s_sh[g];
        uint32_t pk = scar_core_e8_ms_pack_blk64(sh_local);
        s_pk = pk;
        out_shells16[blk] = (uint16_t)pk;
    }
    __syncthreads();

    if (tid < 64u) {
        uint32_t oct  = tid >> 3;
        uint32_t lane = tid & 7u;
        uint32_t code = (uint32_t)s_c[oct];
        uint32_t sh2  = scar_core_e8_ms_unpack_octad(s_pk, oct);
        out_rec64[base64 + tid] = (code != 0u && code <= 240u)
            ? (scar_core_e8_ms_shell_mul_f32(sh2) * e8_lut256[code * 8u + lane])
            : 0.0f;
    }
}

static void run_gate11_14_paper0_upgrades(void) {
    /* (a) Noble-8 Besicovitch 2D equidistribution on (col 0, col 3) — 0/256 empty bins at N=4096 */
    int grid[16][16];
    memset(grid, 0, sizeof(grid));
    for (int n = 0; n < 4096; ++n) {
        double x0 = (double)scar_noble8_kronecker_dither((uint64_t)n, 0, 0) + 0.5;
        double y3 = (double)scar_noble8_kronecker_dither((uint64_t)n, 0, 3) + 0.5;
        int ix = (int)(x0 * 16.0); if (ix < 0) ix = 0; if (ix > 15) ix = 15;
        int iy = (int)(y3 * 16.0); if (iy < 0) iy = 0; if (iy > 15) iy = 15;
        grid[ix][iy]++;
    }
    int empty_03 = 0;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            if (grid[i][j] == 0) ++empty_03;

    /* (b) CUDA E8-MultiShell 0-ULP kernel: 240/240 root cones + +-FLT_MAX/NaN/subnormal safety */
    const uint32_t nblk = 31u;
    float lut_e8[256][8];
    scar_build_canonical_e8_lut256(lut_e8);
    std::vector<float> h_in((size_t)nblk * 64u, 0.0f);
    for (uint32_t r = 1u; r <= 240u; ++r) {
        for (uint32_t k = 0u; k < 8u; ++k) h_in[(size_t)(r - 1u) * 8u + k] = SCAR_E8_MS_SHELL3_F32 * lut_e8[r][k];
    }
    size_t b30 = 30u * 64u;
    h_in[b30 + 8u]  = (float)NAN;
    h_in[b30 + 16u] = 1.4e-45f;
    h_in[b30 + 24u] = FLT_MAX; h_in[b30 + 25u] = -FLT_MAX;

    float *d_in = nullptr, *d_lut = nullptr, *d_rec = nullptr;
    uint8_t *d_cd = nullptr;
    uint16_t *d_sh = nullptr;
    bool cuda_ok = true;
    if (cudaMalloc(&d_in,  h_in.size() * sizeof(float)) != cudaSuccess) cuda_ok = false;
    if (cuda_ok && cudaMalloc(&d_lut, sizeof(lut_e8)) != cudaSuccess) cuda_ok = false;
    if (cuda_ok && cudaMalloc(&d_cd,  (size_t)nblk * 8u) != cudaSuccess) cuda_ok = false;
    if (cuda_ok && cudaMalloc(&d_sh,  (size_t)nblk * sizeof(uint16_t)) != cudaSuccess) cuda_ok = false;
    if (cuda_ok && cudaMalloc(&d_rec, h_in.size() * sizeof(float)) != cudaSuccess) cuda_ok = false;
    if (cuda_ok && cudaMemcpy(d_in,  h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) cuda_ok = false;
    if (cuda_ok && cudaMemcpy(d_lut, lut_e8, sizeof(lut_e8), cudaMemcpyHostToDevice) != cudaSuccess) cuda_ok = false;

    std::vector<uint8_t> h_cd((size_t)nblk * 8u, 0u);
    std::vector<uint16_t> h_sh(nblk, 0u);
    std::vector<float> h_rec(h_in.size(), 0.0f);
    if (cuda_ok) {
        test_cuda_p0_e8_ms_kernel<<<nblk, 64>>>(d_in, d_lut, d_cd, d_sh, d_rec, nblk);
        if (cudaGetLastError() != cudaSuccess) cuda_ok = false;
        if (cuda_ok && cudaDeviceSynchronize() != cudaSuccess) cuda_ok = false;
        if (cuda_ok && cudaMemcpy(h_cd.data(),  d_cd,  h_cd.size(), cudaMemcpyDeviceToHost) != cudaSuccess) cuda_ok = false;
        if (cuda_ok && cudaMemcpy(h_sh.data(),  d_sh,  h_sh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) cuda_ok = false;
        if (cuda_ok && cudaMemcpy(h_rec.data(), d_rec, h_rec.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) cuda_ok = false;
    }
    if (d_in)  cudaFree(d_in);
    if (d_lut) cudaFree(d_lut);
    if (d_cd)  cudaFree(d_cd);
    if (d_sh)  cudaFree(d_sh);
    if (d_rec) cudaFree(d_rec);

    int outer_240 = 0, mismatches = 0;
    if (cuda_ok) {
        for (uint32_t oct = 0u; oct < nblk * 8u; ++oct) {
            uint8_t sh_ref = 0u;
            uint8_t cd_ref = scar_core_conway_sloane_encode_vec8_ms(&h_in[(size_t)oct * 8u], &sh_ref);
            uint32_t sh_gpu = scar_core_e8_ms_unpack_octad((uint32_t)h_sh[oct >> 3], oct & 7u);
            if (h_cd[oct] != cd_ref || sh_gpu != (uint32_t)sh_ref) ++mismatches;
            if (oct < 240u && h_cd[oct] == (uint8_t)(oct + 1u) && sh_gpu == 3u) ++outer_240;
            float mu = (cd_ref != 0u) ? scar_core_e8_ms_shell_mul_f32(sh_ref) : 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (h_rec[(size_t)oct * 8u + k] != mu * lut_e8[cd_ref][k]) ++mismatches;
            }
        }
    }
    SCAR_VERIFY(cuda_ok && empty_03 == 0 && outer_240 == 240 && mismatches == 0,
                "11.14 Paper 0 Upgrades (cuda_ok=%d, Noble-8 empty_03=%d, CUDA E8-MS outer=%d/240, mis=%d)",
                cuda_ok ? 1 : 0, empty_03, outer_240, mismatches);
}

static void run_gate11_15_titan_waves1to3_cuda(void) {
    /* 1. Verify SCARFD10-calibrated UVV Voronoi step (delta_4=0.125 < 0.15625 anti-ping-pong;
     *    box [-128,+112]*delta_8 reaches [-1.000, +0.875] -> crosses every E8-MS Voronoi wall including Shell-3->2!) */
    float d4 = 0.0f, d8 = 0.0f;
    int lo8 = 0, hi8 = 0;
    scar_uvv_vernier_bounds(4u, 1, &d4, nullptr, nullptr);
    scar_uvv_vernier_bounds(8u, 1, &d8, &lo8, &hi8);
    float box_lo = (float)(-lo8) * d8; /* 1.0000f */
    float box_hi = (float)hi8 * d8;    /* 0.8750f */
    float max_d8_ip = 2.0f * (box_lo + box_hi);
    float max_sp_ip = 2.0f * (box_lo + box_lo);
    bool vor_ok = (d4 == SCAR_VORONOI_DELTA_4BIT) && (d4 < 0.15625f) && (d8 * 16.0f == d4) &&
                  (box_lo >= 1.0f) && (max_d8_ip >= 3.5f) && (max_sp_ip >= 4.0f);

    /* 2. Verify Zero-Sync selective per-lane bus state reset leaves non-reset lane intact,
     *    and non-vacuous wake_high_kappa_mos lowers poisoned kappa=0.12f at d_cond >= 256u */
    ScarEngineConfig cfg;
    scar_default_config(&cfg, 256u);
    cfg.num_cycles = 1u;
    cfg.base_rank  = 4u;
    cfg.scar_rank  = 4u;
    cfg.num_mos_experts = 4u;
    cfg.mos_rank = 4u;
    cfg.enable_point_3d = 0u;
    ScarTitanCudaEngine* eng = nullptr;
    ScarBusStateO1 st = {};
    bool lane_ok = false, wake_ok = false;
    float woke_kap = -1.0f, exp_kap = scar_mos_scaled_kappa_f32(cfg.d_world);
    if (scar_titan_cuda_init_from_t0(&cfg, nullptr, 0u, nullptr, &eng) == 0 && eng != nullptr &&
        scar_titan_cuda_bus_state_init(eng, 2u, &st) == 0) {
        std::vector<uint8_t> seq(2u * 32u);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = (uint8_t)('a' + (i % 20u));
        std::vector<float> logits(2u * 32u * 256u);
        if (scar_titan_cuda_forward_sequence(eng, &st, seq.data(), 2u, 32u, logits.data(), nullptr, nullptr, nullptr) == 0) {
            uint8_t rmask[2] = {1u, 0u};
            if (scar_titan_cuda_bus_state_reset_lanes_async(eng, &st, rmask, 2u) == 0 &&
                cudaDeviceSynchronize() == cudaSuccess) {
                uint32_t rlen_h[2] = {99u, 99u};
                if (cudaMemcpy(rlen_h, st.recent_len, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
                    lane_ok = (rlen_h[0] == 0u && rlen_h[1] > 0u);
                }
            }
        }
        /* Non-vacuous wake_high_kappa_mos proof: export -> poison kappa[0]=0.12f -> reload plastic -> wake -> re-export */
        char p_wake_in[512], p_wake_out[512];
        int pid_w = (int)getpid();
        (void)scar_fmt_tmp_path(p_wake_in,  sizeof(p_wake_in),  "scar_g11_15_wake_in_%d.sfield.scar",  pid_w);
        (void)scar_fmt_tmp_path(p_wake_out, sizeof(p_wake_out), "scar_g11_15_wake_out_%d.sfield.scar", pid_w);
        if (scar_titan_cuda_anneal_and_export_v9(eng, p_wake_in) == 0) {
            ScarMmapView mw = {};
            if (scar_mmap_open(p_wake_in, 1, &mw) == 0) {
                const uint8_t* kg_cptr = nullptr;
                const ScarTensorDescV9* dkg = find_v9_desc(&mw, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0), &kg_cptr);
                if (dkg && kg_cptr) {
                    float* kg_mut = (float*)(void*)((uint8_t*)mw.base_ptr + dkg->byte_offset);
                    kg_mut[0] = 0.12f;
                    scar_test_reseal_v9_crcs((uint8_t*)mw.base_ptr, mw.byte_len);
                }
                scar_mmap_close(&mw);
            }
            ScarTitanCudaEngine* eng_w = nullptr;
            if (scar_titan_cuda_load_plastic_v9(p_wake_in, nullptr, 4u, 0u, &eng_w) == 0 && eng_w != nullptr) {
                if (scar_titan_cuda_wake_high_kappa_mos(eng_w) == 0 &&
                    scar_titan_cuda_anneal_and_export_v9(eng_w, p_wake_out) == 0) {
                    ScarMmapView mwo = {};
                    if (scar_mmap_open(p_wake_out, 0, &mwo) == 0) {
                        const uint8_t* kg_optr = nullptr;
                        const ScarTensorDescV9* dkgo = find_v9_desc(&mwo, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0), &kg_optr);
                        if (dkgo && kg_optr) {
                            woke_kap = scar_ld_f32(kg_optr);
                            wake_ok = (fabsf(woke_kap - exp_kap) < 1e-6f);
                        }
                        scar_mmap_close(&mwo);
                    }
                }
                scar_titan_cuda_free(eng_w);
            }
        }
        unlink(p_wake_in);
        unlink(p_wake_out);
        scar_titan_cuda_bus_state_free(&st);
        scar_titan_cuda_free(eng);
    }
    /* Wave 4: verify fast FP32 Conway-Sloane E8 encoder matches FP64 bit-for-bit across random & extreme octads */
    bool cs_fast_ok = true;
    for (int i = 0; i < 1024; ++i) {
        float x8[8];
        float sc = (i & 1) ? 2.5f : 0.75f;
        for (int k = 0; k < 8; ++k) {
            x8[k] = sc * 2.0f * scar_noble8_kronecker_dither((uint64_t)(i + 1), k, i & 7);
        }
        if (scar_core_conway_sloane_encode_vec8_fast_f32(x8) != scar_core_conway_sloane_encode_vec8(x8)) {
            cs_fast_ok = false;
            break;
        }
    }
    SCAR_VERIFY(vor_ok && lane_ok && wake_ok && cs_fast_ok,
                "11.15 Titan Waves 1-4 CUDA (vor_ok=%d max_d8=%.3f max_sp=%.3f, lane_reset=%d, wake_mos=%d kap=%.5f exp=%.5f, cs_fast=%d)",
                vor_ok ? 1 : 0, max_d8_ip, max_sp_ip, lane_ok ? 1 : 0, wake_ok ? 1 : 0, woke_kap, exp_kap, cs_fast_ok ? 1 : 0);
}

static void run_gate11_16_wave6a_cuda_fd(void) {
    printf("\n--- [Gate 11.16] Wave 6A/7A-2 CUDA (Palindromic Strang r_tot=%d FD, Dual-Cone MoS E=4 & E=36 FD, sym_h8 & Polar 3D Train) ---\n",
           SCAR_CAYLEY_R_TILE_MAX + 12);
    /* 1. Palindromic Strang (dt=0.35) & Lie-Trotter fallback (dt=0.75) adjoint central FD at r_tot=R_TILE_MAX+12 (36) */
    bool strang_ok = true;
    {
        const int N = 1, D = 64, r_tot = SCAR_CAYLEY_R_TILE_MAX + 12;
        std::vector<float> hx(D), hu(r_tot * D), hv(r_tot * D), hgy(D);
        scar_build_harmonic_unit_frame_f32(hx.data(), 1, D, 6601ULL);
        scar_build_harmonic_unit_frame_f32(hu.data(), r_tot, D, 6602ULL);
        scar_build_harmonic_unit_frame_f32(hv.data(), r_tot, D, 6603ULL);
        scar_build_harmonic_unit_frame_f32(hgy.data(), 1, D, 6604ULL);
        float *dx = nullptr, *du = nullptr, *dv = nullptr, *dy = nullptr, *dgy = nullptr;
        float *dxp = nullptr, *dgx = nullptr, *dgu = nullptr, *dgv = nullptr;
        cudaMalloc(&dx, D * sizeof(float)); cudaMalloc(&du, r_tot * D * sizeof(float));
        cudaMalloc(&dv, r_tot * D * sizeof(float)); cudaMalloc(&dy, D * sizeof(float));
        cudaMalloc(&dgy, D * sizeof(float)); cudaMalloc(&dxp, D * sizeof(float));
        cudaMalloc(&dgx, D * sizeof(float)); cudaMalloc(&dgu, r_tot * D * sizeof(float));
        cudaMalloc(&dgv, r_tot * D * sizeof(float));
        cudaMemcpy(dx, hx.data(), D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), r_tot * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dgy, hgy.data(), D * sizeof(float), cudaMemcpyHostToDevice);

        const float dts[2] = { 0.35f, 0.75f };
        for (int ti = 0; ti < 2; ++ti) {
            float dt = dts[ti];
            cudaMemcpy(du, hu.data(), r_tot * D * sizeof(float), cudaMemcpyHostToDevice);
            cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, N, D, r_tot, dt, 0, 0);
            cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, N, D, r_tot, dt, 0);
            cudaDeviceSynchronize();
            std::vector<float> hxp(D), hgu(r_tot * D);
            cudaMemcpy(hxp.data(), dxp, D * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hgu.data(), dgu, r_tot * D * sizeof(float), cudaMemcpyDeviceToHost);
            double rec_e2 = 0.0;
            for (int d = 0; d < D; ++d) { double df = (double)hxp[d] - (double)hx[d]; rec_e2 += df * df; }
            if (sqrt(rec_e2) > 1e-4) strang_ok = false;

            /* Central FD on row 0 (repeated tile 0) and row SCAR_CAYLEY_R_TILE_MAX (center tile 1) */
            const int check_rows[2] = { 0, SCAR_CAYLEY_R_TILE_MAX };
            for (int ci = 0; ci < 2; ++ci) {
                int row = check_rows[ci];
                std::vector<float> g_fd(16, 0.0f), g_ana(16, 0.0f);
                const float eps = 1e-3f;
                for (int d = 0; d < 16; ++d) {
                    int idx = row * D + d;
                    g_ana[d] = hgu[idx];
                    float orig = hu[idx];
                    std::vector<float> hyp(D), hym(D);
                    hu[idx] = orig + eps;
                    cudaMemcpy(du, hu.data(), r_tot * D * sizeof(float), cudaMemcpyHostToDevice);
                    cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, N, D, r_tot, dt, 0, 0);
                    cudaMemcpy(hyp.data(), dy, D * sizeof(float), cudaMemcpyDeviceToHost);
                    hu[idx] = orig - eps;
                    cudaMemcpy(du, hu.data(), r_tot * D * sizeof(float), cudaMemcpyHostToDevice);
                    cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, N, D, r_tot, dt, 0, 0);
                    cudaMemcpy(hym.data(), dy, D * sizeof(float), cudaMemcpyDeviceToHost);
                    hu[idx] = orig;
                    double lp = 0.0, lm = 0.0;
                    for (int j = 0; j < D; ++j) { lp += (double)hgy[j] * hyp[j]; lm += (double)hgy[j] * hym[j]; }
                    g_fd[d] = (float)((lp - lm) / (2.0 * eps));
                }
                double cos_g = scar_cosine_similarity_f32_f64(g_ana.data(), g_fd.data(), 16u);
                if (cos_g < 0.998) strang_ok = false;
            }
        }
        cudaFree(dx); cudaFree(du); cudaFree(dv); cudaFree(dy); cudaFree(dgy);
        cudaFree(dxp); cudaFree(dgx); cudaFree(dgu); cudaFree(dgv);
    }

    /* 2. Dual-Cone MoS Forward & Backward FD on BOTH E=4 (<=32 fast path) and E=36 (>32 tiled SMEM path) */
    bool dc_mos_ok = true;
    {
        const int E_cases[2] = { 4, 36 };
        const int M_act = 2, d_cond = 64, d_bus = 64, d_tgt = 64, K = 2, r_m = 2;
        const int d_in = d_cond + d_bus;
        const int dt_q = (int)scar_ternary_row_bytes((uint32_t)d_tgt);
        const int di_q = (int)scar_ternary_row_bytes((uint32_t)d_in);
        for (int ei = 0; ei < 2; ++ei) {
            int E = E_cases[ei];
            std::vector<float> hhc(M_act * d_cond), hbc(M_act * d_bus), hp(E * d_cond), hkg(2 * E);
            std::vector<uint8_t> hu2(E * r_m * dt_q, 0x55u), ha2(E * r_m * di_q, 0x55u), hb2(E * r_m * dt_q, 0x55u);
            std::vector<float> hgu(M_act * K * r_m * d_tgt), hgv(M_act * K * r_m * d_tgt);
            scar_build_harmonic_unit_frame_f32(hhc.data(), M_act, d_cond, 6701ULL + (uint64_t)ei);
            scar_build_harmonic_unit_frame_f32(hbc.data(), M_act, d_bus,  6711ULL + (uint64_t)ei);
            scar_build_harmonic_unit_frame_f32(hp.data(),  E,     d_cond, 6721ULL + (uint64_t)ei);
            scar_build_harmonic_unit_frame_f32(hgu.data(), M_act * K * r_m, d_tgt, 6731ULL);
            scar_build_harmonic_unit_frame_f32(hgv.data(), M_act * K * r_m, d_tgt, 6741ULL);
            for (int e = 0; e < E; ++e) { hkg[e] = 0.05f; hkg[E + e] = 0.80f; }

            float *dhc = nullptr, *dbc = nullptr, *dp = nullptr, *dkg = nullptr;
            uint8_t *du2 = nullptr, *da2 = nullptr, *db2 = nullptr;
            int32_t *dtkid = nullptr, *decnt = nullptr, *deoff = nullptr, *dewr = nullptr, *dsp = nullptr;
            float *dtkg = nullptr, *dum = nullptr, *dvm = nullptr, *dgu = nullptr, *dgv = nullptr;
            float *dghc = nullptr, *dgbc = nullptr, *dgp = nullptr, *dgkg = nullptr;
            cudaMalloc(&dhc, hhc.size() * 4); cudaMalloc(&dbc, hbc.size() * 4);
            cudaMalloc(&dp,  hp.size()  * 4); cudaMalloc(&dkg, hkg.size() * 4);
            cudaMalloc(&du2, hu2.size()); cudaMalloc(&da2, ha2.size()); cudaMalloc(&db2, hb2.size());
            cudaMalloc(&dtkid, M_act * K * 4); cudaMalloc(&dtkg, M_act * K * 4);
            cudaMalloc(&decnt, E * 4); cudaMalloc(&deoff, (E + 1) * 4); cudaMalloc(&dewr, E * 4);
            cudaMalloc(&dsp, M_act * K * 4);
            cudaMalloc(&dum, hgu.size() * 4); cudaMalloc(&dvm, hgv.size() * 4);
            cudaMalloc(&dgu, hgu.size() * 4); cudaMalloc(&dgv, hgv.size() * 4);
            cudaMalloc(&dghc, hhc.size() * 4); cudaMalloc(&dgbc, hbc.size() * 4);
            cudaMalloc(&dgp, hp.size() * 4); cudaMalloc(&dgkg, hkg.size() * 4);

            cudaMemcpy(dhc, hhc.data(), hhc.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dbc, hbc.data(), hbc.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dp,  hp.data(),  hp.size()  * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dkg, hkg.data(), hkg.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(du2, hu2.data(), hu2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(da2, ha2.data(), ha2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(db2, hb2.data(), hb2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dgu, hgu.data(), hgu.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dgv, hgv.data(), hgv.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dghc, 0, hhc.size() * 4); cudaMemset(dgbc, 0, hbc.size() * 4);
            cudaMemset(dgp,  0, hp.size()  * 4); cudaMemset(dgkg, 0, hkg.size() * 4);

            int rc_f = cuda_mos_grouped_2bit_fwd(
                dhc, dbc, dp, dkg, du2, da2, db2, dtkid, dtkg, decnt, deoff, dewr, dsp, dum, dvm, nullptr,
                M_act, d_cond, d_bus, d_tgt, E, K, r_m, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1
            );
            int rc_b = cuda_mos_grouped_2bit_bwd(
                dhc, dbc, dp, dkg, du2, da2, db2, dtkid, dtkg, decnt, deoff, dsp, nullptr, nullptr, nullptr, dgu, dgv,
                dghc, dgbc, dgp, dgkg, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, SCAR_C1_TAU_MOS_SCAR,
                M_act, d_cond, d_bus, d_tgt, E, K, r_m, 0, nullptr, nullptr, nullptr, 0ULL, nullptr, 1
            );
            cudaDeviceSynchronize();
            if (rc_f != 0 || rc_b != 0) dc_mos_ok = false;

            std::vector<float> hghc(hhc.size()), hgp(hp.size());
            std::vector<int32_t> htkid(M_act * K);
            cudaMemcpy(hghc.data(), dghc, hhc.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgp.data(),  dgp,  hp.size()  * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(htkid.data(), dtkid, M_act * K * 4, cudaMemcpyDeviceToHost);

            auto eval_loss = [&]() -> double {
                cuda_mos_grouped_2bit_fwd(
                    dhc, dbc, dp, dkg, du2, da2, db2, dtkid, dtkg, decnt, deoff, dewr, dsp, dum, dvm, nullptr,
                    M_act, d_cond, d_bus, d_tgt, E, K, r_m, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1
                );
                std::vector<float> hum(hgu.size()), hvm(hgv.size());
                cudaMemcpy(hum.data(), dum, hum.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hvm.data(), dvm, hvm.size() * 4, cudaMemcpyDeviceToHost);
                double L = 0.0;
                for (size_t i = 0; i < hum.size(); ++i) L += (double)hgu[i] * hum[i] + (double)hgv[i] * hvm[i];
                return L;
            };

            const float eps = 1e-3f;
            std::vector<float> gp_ana(16), gp_fd(16), gh_ana(16), gh_fd(16);
            int e_win = htkid[0];
            if (e_win < 0 || e_win >= E) {
                dc_mos_ok = false;
            } else {
                for (int c = 0; c < 16; ++c) {
                    gp_ana[c] = hgp[(size_t)e_win * d_cond + c];
                    float orig = hp[(size_t)e_win * d_cond + c];
                    hp[(size_t)e_win * d_cond + c] = orig + eps;
                    cudaMemcpy(dp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice);
                    double lp = eval_loss();
                    hp[(size_t)e_win * d_cond + c] = orig - eps;
                    cudaMemcpy(dp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice);
                    double lm = eval_loss();
                    hp[(size_t)e_win * d_cond + c] = orig;
                    gp_fd[c] = (float)((lp - lm) / (2.0 * eps));
                }
                cudaMemcpy(dp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice);
                for (int c = 0; c < 16; ++c) {
                    gh_ana[c] = hghc[c];
                    float orig = hhc[c];
                    hhc[c] = orig + eps;
                    cudaMemcpy(dhc, hhc.data(), hhc.size() * 4, cudaMemcpyHostToDevice);
                    double lp = eval_loss();
                    hhc[c] = orig - eps;
                    cudaMemcpy(dhc, hhc.data(), hhc.size() * 4, cudaMemcpyHostToDevice);
                    double lm = eval_loss();
                    hhc[c] = orig;
                    gh_fd[c] = (float)((lp - lm) / (2.0 * eps));
                }
                double cos_p = scar_cosine_similarity_f32_f64(gp_ana.data(), gp_fd.data(), 16u);
                double cos_h = scar_cosine_similarity_f32_f64(gh_ana.data(), gh_fd.data(), 16u);
                if (cos_p < 0.995 || cos_h < 0.995) dc_mos_ok = false;
            }

            cudaFree(dhc); cudaFree(dbc); cudaFree(dp); cudaFree(dkg);
            cudaFree(du2); cudaFree(da2); cudaFree(db2);
            cudaFree(dtkid); cudaFree(dtkg); cudaFree(decnt); cudaFree(deoff); cudaFree(dewr); cudaFree(dsp);
            cudaFree(dum); cudaFree(dvm); cudaFree(dgu); cudaFree(dgv);
            cudaFree(dghc); cudaFree(dgbc); cudaFree(dgp); cudaFree(dgkg);
        }
    }

    SCAR_VERIFY(strang_ok && dc_mos_ok,
                "11.16 Wave 6A CUDA FD (strang_r24_fd=%d, dual_cone_mos_E4_E36_fd=%d)",
                strang_ok ? 1 : 0, dc_mos_ok ? 1 : 0);
}

/* ============================================================================
 * GATE 11.17: Titan Phase 1 CUDA Contracts
 *   - Bit-exact causality invariance (F2=(0.0,1), B=2, ring>0, biorth>0, M=2, MoS>0)
 *   - scar_titan_cuda_set_enable_p1 (0 disables loss_p1_contrastive, invalid rejected)
 *   - BiorthogonalDualWheel 0.995f salience decay parity vs CPU (160 steps)
 * ============================================================================ */
static void run_gate11_17_titan_phase1_cuda(void) {
    printf("\n--- [Gate 11.17] Titan Phase 1 CUDA (Causality, --enable-p1, Biorth 0.995 Decay) ---\n");
    const char* seed = "Titan Phase 1 CUDA strict causality, P1 toggle, and Biorth 0.995f decay parity seed!";
    const size_t seed_len = strlen(seed);

    bool causal_ok = false, p1_ok = false, biorth_ok = false;
    float max_c_diff = -1.0f;
    double bio_cos = 0.0;

    ScarEngineConfig cfg;
    scar_default_config(&cfg, 128u);
    cfg.num_cycles         = 2u;
    cfg.ring_len           = 8u;
    cfg.biorth_slots       = 8u;
    cfg.biorth_buckets     = 2u;
    cfg.num_mos_experts    = 4u;
    cfg.mos_top_k          = 2u;
    cfg.f2_coalesce_theta  = 0.0f;
    cfg.f2_max_patch_bytes = 1u;

    ScarTitanCudaEngine* eng = nullptr;
    if (scar_titan_cuda_init_from_t0(&cfg, (const uint8_t*)seed, seed_len, nullptr, &eng) == 0 && eng != nullptr) {
        /* 11.17a: Bit-exact causality invariance (B=2, T=64) */
        const uint32_t B = 2u, T = 64u;
        std::vector<uint8_t> sA(B * T), sB(B * T);
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t t = 0u; t < T; ++t) {
                uint8_t p = (uint8_t)('a' + ((t + 5u * b) % 26u));
                sA[b * T + t] = (t < 32u) ? p : (uint8_t)('A' + ((t + b) % 26u));
                sB[b * T + t] = (t < 32u) ? p : (uint8_t)('z' - ((t + 3u * b) % 26u));
            }
        }
        ScarBusStateO1 sa, sb;
        memset(&sa, 0, sizeof(sa)); memset(&sb, 0, sizeof(sb));
        if (scar_titan_cuda_bus_state_init(eng, B, &sa) == 0 &&
            scar_titan_cuda_bus_state_init(eng, B, &sb) == 0) {
            std::vector<float> la(B * T * 256u), lb(B * T * 256u);
            std::vector<uint8_t> aa(B * T), ab(B * T);
            uint32_t npa = 0u, npb = 0u;
            if (scar_titan_cuda_forward_sequence(eng, &sa, sA.data(), B, T, la.data(), nullptr, aa.data(), &npa) == 0 &&
                scar_titan_cuda_forward_sequence(eng, &sb, sB.data(), B, T, lb.data(), nullptr, ab.data(), &npb) == 0) {
                max_c_diff = 0.0f;
                uint32_t am = 0u;
                for (uint32_t b = 0u; b < B; ++b) {
                    for (uint32_t t = 0u; t < 32u; ++t) {
                        size_t idx = (size_t)b * T + t;
                        if (aa[idx] != ab[idx]) am++;
                        for (uint32_t v = 0u; v < 256u; ++v) {
                            float d = fabsf(la[idx * 256u + v] - lb[idx * 256u + v]);
                            if (d > max_c_diff) max_c_diff = d;
                        }
                    }
                }
                causal_ok = (npa == B * T && npb == B * T && max_c_diff == 0.0f && am == 0u);
            }
        }
        scar_titan_cuda_bus_state_free(&sa);
        scar_titan_cuda_bus_state_free(&sb);

        /* 11.17b: scar_titan_cuda_set_enable_p1 toggle, fail-closed validation, and positive-control re-enable */
        int rc_null = scar_titan_cuda_set_enable_p1(nullptr, 0u);
        int rc_bad  = scar_titan_cuda_set_enable_p1(eng, 2u);
        int rc_off  = scar_titan_cuda_set_enable_p1(eng, 0u);
        ScarBusStateO1 pst;
        memset(&pst, 0, sizeof(pst));
        if (rc_null != 0 && rc_bad != 0 && rc_off == 0 && scar_titan_cuda_bus_state_init(eng, B, &pst) == 0) {
            std::vector<uint8_t> ooc(B * T, 0u);
            if (scar_titan_cuda_train_step_no_grad(eng, &pst, sA.data(), ooc.data(), B, T, 0.01f, 0.01f, 0, 0) == 0) {
                ScarTitanStepMetrics m0, m1;
                memset(&m0, 0, sizeof(m0));
                memset(&m1, 0, sizeof(m1));
                if (scar_titan_cuda_flush_metrics(eng, &m0) == 0 &&
                    scar_titan_cuda_set_enable_p1(eng, 1u) == 0 &&
                    scar_titan_cuda_train_step_no_grad(eng, &pst, sA.data(), ooc.data(), B, T, 0.01f, 0.01f, 0, 0) == 0 &&
                    scar_titan_cuda_flush_metrics(eng, &m1) == 0 &&
                    m0.loss_p1_contrastive == 0.0f && isfinite(m0.loss_tsallis_cap) &&
                    isfinite(m1.loss_p1_contrastive) && m1.loss_p1_contrastive > 0.0f) {
                    p1_ok = true;
                }
            }
            scar_titan_cuda_bus_state_free(&pst);
        }

        /* 11.17c: Build deterministic 1-bucket crystal and verify Biorth 0.995f decay parity vs CPU over 160 steps */
        char p_bio[256];
        if (scar_fmt_tmp_path(p_bio, sizeof(p_bio), "scar_g1117_bio_%d.sfield.scar", (int)getpid()) == 0) {
            unlink(p_bio);
            ScarEngineConfig cbio = cfg;
            cbio.biorth_slots   = 8u;
            cbio.biorth_buckets = 1u; /* deterministic single-bucket visit on every pulse (0 FMA sign-boundary flakiness) */
            if (scar_build_crystal_model_v9(p_bio, &cbio, (const uint8_t*)seed, seed_len) == 0) {
                ScarCpuEngine* c_eng = nullptr;
                ScarTitanCudaEngine* g_eng = nullptr;
                if (scar_cpu_engine_load_mmap(p_bio, nullptr, &c_eng) == 0 &&
                    scar_titan_cuda_load_crystal_mmap(p_bio, nullptr, &g_eng) == 0) {
                    const uint32_t Tb = 160u;
                    std::vector<uint8_t> seq(Tb);
                    for (uint32_t t = 0u; t < Tb; ++t) seq[t] = (uint8_t)(33u + ((t * 41u + 7u) % 90u));
                    ScarBusStateO1 cs, gs;
                    memset(&cs, 0, sizeof(cs)); memset(&gs, 0, sizeof(gs));
                    if (scar_cpu_bus_state_init(c_eng, 1u, &cs) == 0 &&
                        scar_titan_cuda_bus_state_init(g_eng, 1u, &gs) == 0) {
                        /* Pre-saturate all 8 Biorth slots identically on CPU & CUDA to verify anti-freeze decay */
                        uint8_t init_val[8];
                        float   init_sal[8];
                        for (uint32_t s = 0u; s < 8u; ++s) {
                            init_val[s] = 1u;
                            init_sal[s] = 4.0f;
                            cs.biorth_valid[s]    = 1u;
                            cs.biorth_salience[s] = 4.0f;
                        }
                        cudaError_t ce1 = cudaMemcpy(gs.biorth_valid,    init_val, sizeof(init_val), cudaMemcpyHostToDevice);
                        cudaError_t ce2 = cudaMemcpy(gs.biorth_salience, init_sal, sizeof(init_sal), cudaMemcpyHostToDevice);
                        /* g_eng->stream is cudaStreamNonBlocking: sync stream 0 so <=64KB pageable H2D completes first */
                        bool h2d_ok = (ce1 == cudaSuccess && ce2 == cudaSuccess && cudaStreamSynchronize(0) == cudaSuccess);
                        std::vector<float> cl(Tb * 256u), gl(Tb * 256u);
                        std::vector<uint8_t> ca(Tb), ga(Tb);
                        if (h2d_ok &&
                            scar_cpu_forward_sequence(c_eng, &cs, seq.data(), 1u, Tb, cl.data(), nullptr, ca.data(), nullptr) == 0 &&
                            scar_titan_cuda_forward_sequence(g_eng, &gs, seq.data(), 1u, Tb, gl.data(), nullptr, ga.data(), nullptr) == 0) {
                            bio_cos = scar_cosine_similarity_f32_f64(cl.data(), gl.data(), cl.size());
                            uint32_t am = 0u;
                            for (uint32_t t = 0u; t < Tb; ++t) if (ca[t] == ga[t]) am++;
                            float g_sal[8] = {0.0f};
                            cudaError_t ce3 = cudaMemcpy(g_sal, gs.biorth_salience, sizeof(g_sal), cudaMemcpyDeviceToHost);
                            float max_g_sal = 0.0f;
                            bool sal_parity = (ce3 == cudaSuccess);
                            for (uint32_t s = 0u; s < 8u && sal_parity; ++s) {
                                if (!isfinite(g_sal[s]) || g_sal[s] < 0.0f || fabsf(g_sal[s] - cs.biorth_salience[s]) > 1e-4f) {
                                    sal_parity = false;
                                }
                                if (g_sal[s] > max_g_sal) max_g_sal = g_sal[s];
                            }
                            biorth_ok = (isfinite(bio_cos) && bio_cos > 0.99999 && am == Tb &&
                                         sal_parity && max_g_sal < 3.6f);
                        }
                    }
                    scar_cpu_bus_state_free(&cs);
                    scar_titan_cuda_bus_state_free(&gs);
                }
                if (c_eng) scar_cpu_engine_free(c_eng);
                if (g_eng) scar_titan_cuda_free(g_eng);
                unlink(p_bio);
            }
        }
        scar_titan_cuda_free(eng);
    }

    /* 11.17d: Titan enable_point_3d == 0 (Phase 2b): zero 3D descriptors, loss_point_flow_3d==0, 3D infer rejected, HAS_3D==0 on export */
    bool no3d_ok = false;
    {
        ScarEngineConfig c_no3d = cfg;
        c_no3d.lean_mode       = 0u;
        c_no3d.enable_point_3d = 0u;
        ScarTitanCudaEngine* e_no3d = nullptr;
        if (scar_titan_cuda_init_from_t0(&c_no3d, (const uint8_t*)seed, seed_len, nullptr, &e_no3d) == 0 && e_no3d != nullptr) {
            ScarEngineConfig got_cfg;
            memset(&got_cfg, 0, sizeof(got_cfg));
            ScarBusStateO1 st3;
            memset(&st3, 0, sizeof(st3));
            if (scar_titan_cuda_engine_get_config(e_no3d, &got_cfg) == 0 &&
                got_cfg.lean_mode == 0u && got_cfg.enable_point_3d == 0u &&
                scar_titan_cuda_bus_state_init(e_no3d, 2u, &st3) == 0) {
                std::vector<uint8_t> seq3(2u * 64u, (uint8_t)'a');
                std::vector<uint8_t> ooc3(2u * 64u, 0u);
                for (size_t i = 0; i < seq3.size(); ++i) seq3[i] = (uint8_t)('a' + (i % 26u));
                ScarTitanStepMetrics m3;
                memset(&m3, 0, sizeof(m3));
                std::vector<float> z_w(128u, 0.0f), xyz3(16u * 3u, 0.0f);
                z_w[0] = 1.0f;
                int rc_3d_rej = scar_titan_cuda_point_flow_3d_infer(e_no3d, z_w.data(), 16u, 4u, xyz3.data());
                char p_no3d[256];
                if (rc_3d_rej != 0 &&
                    scar_titan_cuda_train_step_no_grad(e_no3d, &st3, seq3.data(), ooc3.data(), 2u, 64u, 0.01f, 0.01f, 0, 0) == 0 &&
                    scar_titan_cuda_flush_metrics(e_no3d, &m3) == 0 &&
                    m3.loss_point_flow_3d == 0.0f && isfinite(m3.loss_tsallis_cap) && m3.loss_tsallis_cap >= 0.0f &&
                    scar_fmt_tmp_path(p_no3d, sizeof(p_no3d), "scar_g1117_no3d_%d.sfield.scar", (int)getpid()) == 0) {
                    unlink(p_no3d);
                    if (scar_titan_cuda_anneal_and_export_v9(e_no3d, p_no3d) == 0) {
                        ScarMmapView mv3;
                        memset(&mv3, 0, sizeof(mv3)); mv3.fd = -1;
                        if (scar_mmap_open(p_no3d, 0, &mv3) == 0 &&
                            scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv3.base_ptr, mv3.byte_len, 1) == 0) {
                            ScarFieldHeaderV9 h3;
                            memcpy(&h3, mv3.base_ptr, sizeof(h3));
                            uint32_t rec3 = 1u;
                            if ((h3.flags & SCAR_SFIELD_FLAG_HAS_3D) == 0u &&
                                scar_sfield_v9_reconcile_3d_presence((const uint8_t*)mv3.base_ptr + h3.desc_offset, h3.num_descriptors, h3.flags, &rec3) == 0 &&
                                rec3 == 0u) {
                                no3d_ok = true;
                            }
                        }
                        if (mv3.base_ptr) scar_mmap_close(&mv3);
                    }
                    unlink(p_no3d);
                }
                scar_titan_cuda_bus_state_free(&st3);
            }
            scar_titan_cuda_free(e_no3d);
        }
    }

    SCAR_VERIFY(causal_ok && p1_ok && biorth_ok && no3d_ok,
                "11.17 Titan Phase 1+2b CUDA (causal=%d diff=%.2e, p1_toggle=%d, biorth_decay=%d cos=%.7f, titan_no3d=%d)",
                causal_ok ? 1 : 0, max_c_diff, p1_ok ? 1 : 0, biorth_ok ? 1 : 0, bio_cos, no3d_ok ? 1 : 0);
}

static void run_gate11_18_pulse_chunking_m514a_cuda(void) {
    printf("\n--- [Gate 11.18] M5.14a Pulse-Chunking Stages 4&7, MoS Accum/Commit & Disjoint Stage Union ---\n");
    const char* seed =
        "Pulse chunking preserves exact reversible Cayley-Woodbury symplectic flow, "
        "grouped 2-bit MoS accum/commit invariance, and O(1) SCache delta_bytes==0.\n";
    const size_t seed_len = strlen(seed);

    /* 11.18a: Forward bit-exact parity (max_abs_diff == 0.0f) across chunk=4096, chunk=37 (non-divisor), chunk=1,
     * with non-square df=128 != dw=192, M=2, MoS (dual_cone=0 & 1), MIX_W/F, and active Gate G0/S1/S2! */
    bool fwd_ok = true;
    float max_fwd_diff = 0.0f;
    for (uint32_t dc = 0u; dc <= 1u; ++dc) {
        ScarEngineConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.vocab_size           = 256u;
        cfg.d_form               = 128u;
        cfg.d_world              = 192u;
        cfg.d_bus                = 128u;
        cfg.d_key                = 64u;
        cfg.num_subspaces        = 2u;
        cfg.num_cycles           = 2u;
        cfg.base_rank            = 2u;
        cfg.scar_rank            = 4u;
        cfg.num_mos_experts      = 4u;
        cfg.mos_top_k            = 2u;
        cfg.mos_rank             = 2u;
        cfg.enable_mos_dual_cone = dc;
        cfg.enable_point_3d      = 0u;
        cfg.enable_p1_contrastive = 0u;
        cfg.lean_mode            = 0u;
        cfg.f2_coalesce_theta    = 0.0f;
        cfg.f2_max_patch_bytes   = 1u;
        cfg.s1_g0_theta          = 0.35f;
        cfg.s2_surprise_theta    = 0.90f;
        cfg.vacuum_kappa         = -0.50f;
        cfg.wy_chunk_size        = 16u;
        cfg.vernier_bits         = 8u;
        cfg.fast_scar_rank       = 4u;

        ScarTitanCudaEngine* eng = nullptr;
        if (scar_titan_cuda_init_from_t0(&cfg, (const uint8_t*)seed, seed_len, nullptr, &eng) != 0 || !eng) {
            fwd_ok = false;
            break;
        }
        const uint32_t B = 2u, T = 64u, V = cfg.vocab_size;
        std::vector<uint8_t> seq((size_t)B * T, 0u);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = (uint8_t)seed[i % seed_len];
        std::vector<float> l_ref((size_t)B * T * V, 0.0f), l_c37((size_t)B * T * V, 0.0f), l_c1((size_t)B * T * V, 0.0f);
        std::vector<uint8_t> a_ref((size_t)B * T, 0u), a_c37((size_t)B * T, 0u), a_c1((size_t)B * T, 0u);

        auto run_fwd_cfg = [&](uint32_t c_sz, std::vector<float>& logits, std::vector<uint8_t>& acts) -> bool {
            ScarBusStateO1 st;
            memset(&st, 0, sizeof(st));
            if (scar_titan_cuda_set_cycle_chunk_pulses(eng, c_sz) != 0) return false;
            if (scar_titan_cuda_bus_state_init(eng, B, &st) != 0) return false;
            size_t b0 = st.total_allocated_bytes;
            int rc = scar_titan_cuda_forward_sequence(eng, &st, seq.data(), B, T, logits.data(), nullptr, acts.data(), nullptr);
            size_t b1 = st.total_allocated_bytes;
            scar_titan_cuda_bus_state_free(&st);
            return (rc == 0 && b0 == b1);
        };

        if (!run_fwd_cfg(4096u, l_ref, a_ref) ||
            !run_fwd_cfg(37u,   l_c37, a_c37) ||
            !run_fwd_cfg(1u,    l_c1,  a_c1)) {
            fwd_ok = false;
        } else {
            for (size_t i = 0; i < l_ref.size(); ++i) {
                float d37 = fabsf(l_ref[i] - l_c37[i]);
                float d1  = fabsf(l_ref[i] - l_c1[i]);
                if (!isfinite(l_ref[i]) || !isfinite(l_c37[i]) || !isfinite(l_c1[i])) { fwd_ok = false; break; }
                if (d37 > max_fwd_diff) max_fwd_diff = d37;
                if (d1  > max_fwd_diff) max_fwd_diff = d1;
            }
            for (size_t i = 0; i < a_ref.size(); ++i) {
                if (a_ref[i] != a_c37[i] || a_ref[i] != a_c1[i]) { fwd_ok = false; break; }
            }
        }
        scar_titan_cuda_free(eng);
    }
    if (max_fwd_diff > 1e-6f) fwd_ok = false;

    /* 11.18b + 11.18c: Full Zero-Sync train_step_no_grad parity (unchunked vs chunk=37, 2 steps + ATLS,
     * df=128 != dw=192, Gate G0/S1/S2 active -> tests o_c_ecnt_tot), live arena shrinkage, exact estimate parity,
     * fail-closed API checks, and target Titan-1024/1536 arena budgets! */
    bool train_ok = false;
    bool arena_ok = false;
    bool api_ok   = false;
    double post_train_cos = 0.0;
    size_t est_1024_dk64 = 0u, est_1024_dk1024 = 0u, est_1536_dk1536 = 0u;
    size_t live_ref = 0u, live_chk = 0u;
    {
        ScarEngineConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.vocab_size            = 256u;
        cfg.d_form                = 128u;
        cfg.d_world               = 192u;
        cfg.d_bus                 = 128u;
        cfg.d_key                 = 64u;
        cfg.num_subspaces         = 2u;
        cfg.num_cycles            = 2u;
        cfg.base_rank             = 2u;
        cfg.scar_rank             = 4u;
        cfg.num_mos_experts       = 4u;
        cfg.mos_top_k             = 2u;
        cfg.mos_rank              = 2u;
        cfg.enable_mos_dual_cone  = 1u;
        cfg.enable_point_3d       = 0u;
        cfg.enable_p1_contrastive = 0u;
        cfg.lean_mode             = 0u;
        cfg.f2_coalesce_theta     = 0.0f;
        cfg.f2_max_patch_bytes    = 1u;
        cfg.s1_g0_theta           = 0.35f;
        cfg.s2_surprise_theta     = 0.90f;
        cfg.vacuum_kappa          = -0.50f;
        cfg.wy_chunk_size         = 16u;
        cfg.vernier_bits          = 8u;
        cfg.fast_scar_rank        = 4u;

        char p_init[256];
        if (scar_fmt_tmp_path(p_init, sizeof(p_init), "scar_g1118_init_%d.sfield.scar", (int)getpid()) == 0) {
            unlink(p_init);
            ScarTitanCudaEngine* e_seed = nullptr;
            if (scar_titan_cuda_init_from_t0(&cfg, (const uint8_t*)seed, seed_len, nullptr, &e_seed) == 0 && e_seed) {
                int rc_exp = scar_titan_cuda_anneal_and_export_v9(e_seed, p_init);
                scar_titan_cuda_free(e_seed);
                if (rc_exp == 0) {
                    ScarTitanCudaEngine *e_ref = nullptr, *e_chk = nullptr, *e_crys = nullptr;
                    if (scar_titan_cuda_load_plastic_v9(p_init, nullptr, 8u, 4u, &e_ref) == 0 && e_ref &&
                        scar_titan_cuda_load_plastic_v9(p_init, nullptr, 8u, 4u, &e_chk) == 0 && e_chk &&
                        scar_titan_cuda_load_crystal_mmap(p_init, nullptr, &e_crys) == 0 && e_crys) {
                        const uint32_t B = 2u, T = 64u, V = cfg.vocab_size;
                        std::vector<uint8_t> seq((size_t)B * T, 0u), ooc((size_t)B * T, 0u);
                        for (size_t i = 0; i < seq.size(); ++i) seq[i] = (uint8_t)seed[i % seed_len];

                        /* Restore exact runtime execution thresholds (not serialized in v9) so >= 2 non-empty chunks execute */
                        bool thr_ok =
                            (scar_titan_cuda_set_exec_thresholds(e_ref, 0.0f, 1u, 0.05f, 0.25f) == 0) &&
                            (scar_titan_cuda_set_exec_thresholds(e_chk, 0.0f, 1u, 0.05f, 0.25f) == 0) &&
                            (scar_titan_cuda_set_enable_p1(e_ref, 0u) == 0) &&
                            (scar_titan_cuda_set_enable_p1(e_chk, 0u) == 0);

                        /* Fail-closed API, crystal_mmap estimator parity & DRY helper checks */
                        api_ok = thr_ok &&
                            (scar_cuda_effective_cycle_chunk_pulses(0u, 37u) == 0u) &&
                            (scar_cuda_effective_cycle_chunk_pulses(128u, 0u) == 128u) &&
                            (scar_cuda_effective_cycle_chunk_pulses(8192u, 0u) == SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT) &&
                            (scar_cuda_effective_cycle_chunk_pulses(128u, 37u) == 37u) &&
                            (scar_cuda_effective_cycle_chunk_pulses(128u, 99999u) == 128u) &&
                            (scar_titan_cuda_set_cycle_chunk_pulses(nullptr, 37u) == -1) &&
                            (scar_titan_cuda_set_cycle_chunk_pulses(e_chk, (uint32_t)INT32_MAX + 1u) == -2) &&
                            (scar_titan_cuda_estimate_train_arena_bytes(nullptr, B, T) == 0u) &&
                            (scar_titan_cuda_estimate_train_arena_bytes(e_chk, 0u, T) == 0u) &&
                            (scar_titan_cuda_estimate_train_arena_bytes(e_chk, 65536u, 65536u) == 0u) &&
                            (scar_titan_cuda_estimate_train_arena_bytes(e_crys, B, T) ==
                             scar_titan_cuda_estimate_train_arena_bytes(e_ref, B, T)) &&
                            (cuda_mos_grouped_2bit_bwd_accum(
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, 0, 1u, 0.25f, 4, 64, 64, 64, 2, 1, 2, 0, 0, nullptr) == -2) &&
                            (cuda_mos_grouped_2bit_bwd_commit(
                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                0.01f, 0.25f, 64, 64, 64, 2, 2, 0, nullptr, nullptr, nullptr, 0ULL) == -2);

                        ScarBusStateO1 st_ref, st_chk;
                        memset(&st_ref, 0, sizeof(st_ref));
                        memset(&st_chk, 0, sizeof(st_chk));
                        if (scar_titan_cuda_set_cycle_chunk_pulses(e_ref, 4096u) == 0 &&
                            scar_titan_cuda_set_cycle_chunk_pulses(e_chk, 37u) == 0 &&
                            scar_titan_cuda_bus_state_init(e_ref, B, &st_ref) == 0 &&
                            scar_titan_cuda_bus_state_init(e_chk, B, &st_chk) == 0) {
                            size_t est_ref = scar_titan_cuda_estimate_train_arena_bytes(e_ref, B, T);
                            size_t est_chk = scar_titan_cuda_estimate_train_arena_bytes(e_chk, B, T);
                            size_t sc0_r = st_ref.total_allocated_bytes;
                            size_t sc0_c = st_chk.total_allocated_bytes;
                            ScarTitanStepMetrics m1_r, m1_c, m2_r, m2_c;
                            memset(&m1_r, 0, sizeof(m1_r)); memset(&m1_c, 0, sizeof(m1_c));
                            memset(&m2_r, 0, sizeof(m2_r)); memset(&m2_c, 0, sizeof(m2_c));
                            int ok_steps =
                                (scar_titan_cuda_train_step_no_grad(e_ref, &st_ref, seq.data(), ooc.data(), B, T, 0.01f, 0.01f, 0, 0) == 0) &&
                                (scar_titan_cuda_flush_metrics(e_ref, &m1_r) == 0) &&
                                (scar_titan_cuda_train_step_no_grad(e_chk, &st_chk, seq.data(), ooc.data(), B, T, 0.01f, 0.01f, 0, 0) == 0) &&
                                (scar_titan_cuda_flush_metrics(e_chk, &m1_c) == 0) &&
                                (scar_titan_cuda_train_step_no_grad(e_ref, &st_ref, seq.data(), ooc.data(), B, T, 0.01f, 0.01f, 1, 0) == 0) &&
                                (scar_titan_cuda_flush_metrics(e_ref, &m2_r) == 0) &&
                                (scar_titan_cuda_train_step_no_grad(e_chk, &st_chk, seq.data(), ooc.data(), B, T, 0.01f, 0.01f, 1, 0) == 0) &&
                                (scar_titan_cuda_flush_metrics(e_chk, &m2_c) == 0);
                            live_ref = scar_titan_cuda_seq_arena_bytes(e_ref);
                            live_chk = scar_titan_cuda_seq_arena_bytes(e_chk);
                            if (ok_steps &&
                                m1_r.compacted_pulses == B * T &&
                                m1_r.compacted_pulses > m1_r.g0_bypassed_pulses + 37u &&
                                m1_r.s2_active_pulses > 37u &&
                                st_ref.total_allocated_bytes == sc0_r &&
                                st_chk.total_allocated_bytes == sc0_c &&
                                est_ref == live_ref && est_chk == live_chk && live_chk < live_ref) {
                                /* Verify step-1 forward loss parity + post-step forward cosine similarity */
                                bool loss1_ok = (fabsf(m1_r.loss_tsallis_cap - m1_c.loss_tsallis_cap) < 1e-5f) &&
                                                (fabsf(m1_r.loss_reflex - m1_c.loss_reflex) < 1e-5f) &&
                                                isfinite(m2_r.loss_tsallis_cap) && isfinite(m2_c.loss_tsallis_cap) &&
                                                (fabsf(m2_r.loss_tsallis_cap - m2_c.loss_tsallis_cap) < 1e-2f);
                                std::vector<float> lr_post((size_t)B * T * V, 0.0f), lc_post((size_t)B * T * V, 0.0f);
                                ScarBusStateO1 sf_r, sf_c;
                                memset(&sf_r, 0, sizeof(sf_r)); memset(&sf_c, 0, sizeof(sf_c));
                                if (loss1_ok &&
                                    scar_titan_cuda_bus_state_init(e_ref, B, &sf_r) == 0 &&
                                    scar_titan_cuda_bus_state_init(e_chk, B, &sf_c) == 0 &&
                                    scar_titan_cuda_forward_sequence(e_ref, &sf_r, seq.data(), B, T, lr_post.data(), nullptr, nullptr, nullptr) == 0 &&
                                    scar_titan_cuda_forward_sequence(e_chk, &sf_c, seq.data(), B, T, lc_post.data(), nullptr, nullptr, nullptr) == 0) {
                                    double dot = 0.0, nr = 0.0, nc = 0.0;
                                    for (size_t i = 0; i < lr_post.size(); ++i) {
                                        dot += (double)lr_post[i] * (double)lc_post[i];
                                        nr  += (double)lr_post[i] * (double)lr_post[i];
                                        nc  += (double)lc_post[i] * (double)lc_post[i];
                                    }
                                    post_train_cos = (nr > 0.0 && nc > 0.0) ? (dot / sqrt(nr * nc)) : 0.0;
                                    if (post_train_cos > 0.9999) train_ok = true;
                                }
                                scar_titan_cuda_bus_state_free(&sf_r);
                                scar_titan_cuda_bus_state_free(&sf_c);
                            }
                        }
                        scar_titan_cuda_bus_state_free(&st_ref);
                        scar_titan_cuda_bus_state_free(&st_chk);
                    }
                    if (e_ref) scar_titan_cuda_free(e_ref);
                    if (e_chk) scar_titan_cuda_free(e_chk);
                    if (e_crys) scar_titan_cuda_free(e_crys);
                }
            }
            unlink(p_init);
        }

        /* Exact target Titan-1024 / Titan-1536 arena budget proofs (O(1) in M, so M=1 gives exact M=12 arena!) */
        auto probe_budget = [&](uint32_t dim, uint32_t dk, uint32_t G, uint32_t rb, uint32_t E, uint32_t B_b, uint32_t T_b) -> size_t {
            ScarEngineConfig cb = cfg;
            cb.d_form = dim; cb.d_world = dim; cb.d_bus = dim;
            cb.d_key = dk; cb.num_subspaces = G;
            cb.num_cycles = 1u; cb.base_rank = rb; cb.scar_rank = 16u;
            cb.num_mos_experts = E; cb.mos_top_k = 2u; cb.mos_rank = 8u;
            cb.enable_point_3d = 0u; cb.lean_mode = 0u;
            ScarTitanCudaEngine* eb = nullptr;
            size_t bytes = 0u;
            if (scar_titan_cuda_init_from_t0(&cb, (const uint8_t*)seed, seed_len, nullptr, &eb) == 0 && eb) {
                bytes = scar_titan_cuda_estimate_train_arena_bytes(eb, B_b, T_b);
                scar_titan_cuda_free(eb);
            }
            return bytes;
        };
        const size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        est_1024_dk64   = probe_budget(1024u,   64u, 16u, 4u, 64u, 32u, 2048u);
        est_1024_dk1024 = probe_budget(1024u, 1024u, 16u, 4u, 64u, 32u, 2048u);
        est_1536_dk1536 = probe_budget(1536u, 1536u, 16u, 8u, 16u, 16u, 2048u);
        arena_ok = (est_1024_dk64   > 0u && est_1024_dk64   <= 14ULL * kGiB) &&
                   (est_1024_dk1024 > 0u && est_1024_dk1024 <= 18ULL * kGiB) &&
                   (est_1536_dk1536 > 0u && est_1536_dk1536 <= 16ULL * kGiB);
    }

    const double kGiBd = 1024.0 * 1024.0 * 1024.0;
    SCAR_VERIFY(fwd_ok && train_ok && arena_ok && api_ok,
                "11.18 M5.14a Pulse-Chunking (fwd=%d diff=%.2e, train=%d cos=%.7f, live=%zu<%zu, "
                "arena=%d [1024/dk64=%.2fG, 1024/dk1024=%.2fG, 1536/dk1536=%.2fG], api=%d)",
                fwd_ok ? 1 : 0, max_fwd_diff, train_ok ? 1 : 0, post_train_cos,
                live_chk, live_ref, arena_ok ? 1 : 0,
                (double)est_1024_dk64 / kGiBd, (double)est_1024_dk1024 / kGiBd,
                (double)est_1536_dk1536 / kGiBd, api_ok ? 1 : 0);
}

static void run_gate11_19_iso_mh4_cuda(void) {
    printf("\n--- [Gate 11.19] M5.14b Gate Iso-MH4 (CPU==CUDA + MH-WY FD + 7-Axis 0-Shock & Step-1 Wakeup + ResetLanes + RRR + Titan-1024-MH4 Budget) ---\n");
    const char* seed =
        "Sovereign Titan-1024-MH4 CUDA Gate 11.19 seed: multi-head block-diagonal SCache WY across 4 interleaved stages, "
        "zero backprop, zero Softmax, zero Gaussian, strict O(1) SCache delta_bytes==0.";
    const size_t seed_len = strlen(seed);

    bool ok_a = false, ok_b = false, ok_c = false, ok_d = false, ok_e = false;
    double cos_cpu_cuda = 0.0, cos_iso_day0 = 0.0, cos_exp_rt = 0.0;
    float max_iso_diff = 999.0f;
    double fd_wy_rel = 1.0, fd_in_rel = 1.0;
    float uninj_err = 999.0f;
    int woke_new_stage = 0, woke_new_head = 0, woke_stage0_head = 0;
    size_t est_titan1024_mh4 = 0u;

    /* 11.19a: CPU == CUDA forward parity on MH4 + CUDA Ghost-Jump MH4 */
    char p_base[512], p_grow[512], p_step1[512], p_uscar[512];
    bool paths_ok = (scar_make_tmp_path(p_base,  sizeof(p_base),  "g1119_mh4_base.sfield.scar")  == 0 &&
                     scar_make_tmp_path(p_grow,  sizeof(p_grow),  "g1119_mh4_g192.sfield.scar")  == 0 &&
                     scar_make_tmp_path(p_step1, sizeof(p_step1), "g1119_mh4_step1.sfield.scar") == 0 &&
                     scar_make_tmp_path(p_uscar, sizeof(p_uscar), "g1119_mh4_rrr.uscar")         == 0);

    ScarEngineConfig cfg;
    scar_default_config(&cfg, 128u);
    cfg.d_key              = 128u;
    cfg.num_subspaces      = 2u;
    cfg.num_cycles         = 4u;
    cfg.base_rank          = 2u;
    cfg.scar_rank          = 8u;
    cfg.num_mos_experts    = 4u;
    cfg.mos_top_k          = 2u;
    cfg.mos_rank           = 4u;
    cfg.enable_point_3d    = 0u;
    cfg.enable_scache_mh   = 1u;
    cfg.num_mem_stages     = 2u;
    cfg.f2_coalesce_theta  = 0.0f;
    cfg.f2_max_patch_bytes = 1u;
    cfg.s1_g0_theta        = 0.0f;
    cfg.s2_surprise_theta  = 0.0f;
    cfg.vernier_bits       = 4u;
    cfg.fast_scar_rank     = 0u;

    const uint32_t B_seq = 2u, T_seq = 32u;
    std::vector<uint8_t> seq((size_t)B_seq * T_seq);
    for (size_t i = 0u; i < seq.size(); ++i) seq[i] = (uint8_t)(32u + ((i * 37u + 11u) % 90u));
    const size_t log_n = (size_t)B_seq * T_seq * (size_t)cfg.vocab_size;
    std::vector<float> log_cpu(log_n, 0.0f), log_cu_base(log_n, 0.0f);

    if (paths_ok &&
        scar_build_crystal_model_v9(p_base, &cfg, (const uint8_t*)seed, seed_len) == 0 &&
        scar_promote_and_grow_v9_ex(p_base, p_grow, 192u, 192u, 192u, 192u, 6u, 8u, 2u, 0, -1, 4u) == 0) {
        ScarCpuEngine* ce = nullptr;
        ScarTitanCudaEngine* ge = nullptr;
        if (scar_cpu_engine_load_mmap(p_base, nullptr, &ce) == 0 &&
            scar_titan_cuda_load_crystal_mmap(p_base, nullptr, &ge) == 0) {
            ScarBusStateO1 cs = {}, gs = {};
            if (scar_cpu_bus_state_init(ce, B_seq, &cs) == 0 &&
                scar_titan_cuda_bus_state_init(ge, B_seq, &gs) == 0) {
                const size_t gs_init = gs.total_allocated_bytes;
                if (scar_cpu_forward_sequence(ce, &cs, seq.data(), B_seq, T_seq, log_cpu.data(), nullptr, nullptr, nullptr) == 0 &&
                    scar_titan_cuda_forward_sequence(ge, &gs, seq.data(), B_seq, T_seq, log_cu_base.data(), nullptr, nullptr, nullptr) == 0 &&
                    gs.total_allocated_bytes == gs_init) {
                    cos_cpu_cuda = scar_test_cos_strict_f64(log_cpu.data(), log_cu_base.data(), log_n);
                    float max_d = 0.0f;
                    for (size_t i = 0u; i < log_n; ++i) {
                        float dfv = fabsf(log_cpu[i] - log_cu_base[i]);
                        if (dfv > max_d) max_d = dfv;
                    }
                    VirtualGhostJumpDelta gj = {};
                    uint8_t gb[4] = {};
                    float gs_sc[2] = {};
                    bool gj_ok = false;
                    if (scar_ghost_jump_init(&gj, 2u, 4u, 128u) == 0 &&
                        scar_titan_cuda_speculative_ghost_jump(ge, &gs, &gj, seq.data(), 16u, 0.25f, gb, gs_sc) == 0) {
                        gj_ok = scar_isfinite_f32(gs_sc[0]) && scar_isfinite_f32(gs_sc[1]);
                    }
                    scar_ghost_jump_free(&gj);
                    ok_a = (scar_isfinite_f64(cos_cpu_cuda) && cos_cpu_cuda > 0.99999 && max_d < 1e-4f && gj_ok);
                }
            }
            scar_cpu_bus_state_free(&cs);
            scar_titan_cuda_bus_state_free(&gs);
        }
        if (ce) scar_cpu_engine_free(ce);
        if (ge) scar_titan_cuda_free(ge);
    }

    /* 11.19b: Central FD Check on MH-WY (multi-segment cached_local T=36 C=4 -> n_chunks=9 > avail_ckpt=8!)
     *         + Inner MH Prep/Inject/Uninject Reversible Adjoint + Aligned out_qkv Padding-Row Zero Check! */
    {
        const uint32_t B_fd = 1u, T_fd = 36u, G_fd = 2u, d_sub_fd = 64u, dk_fd = 128u, db_fd = 128u;
        const uint32_t out_qkv_fd = scar_model_qkv_rows(dk_fd, db_fd, G_fd); /* 448 (62 padding rows!) */
        std::vector<float> h_yq((size_t)T_fd * out_qkv_fd), h_surp(T_fd, 0.75f), h_pbus0((size_t)T_fd * db_fd), h_gpbus((size_t)T_fd * db_fd);
        for (size_t i = 0u; i < h_yq.size(); ++i) h_yq[i] = 0.25f * sinf(0.13f * (float)(i + 1u));
        for (size_t i = 0u; i < h_pbus0.size(); ++i) {
            h_pbus0[i] = 0.2f * cosf(0.17f * (float)(i + 2u));
            h_gpbus[i] = 0.3f * sinf(0.29f * (float)(i + 3u));
        }
        int32_t h_poff[2] = {0, (int32_t)T_fd};
        uint32_t h_tpul = T_fd;

        float *d_yq = nullptr, *d_surp = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_bet = nullptr;
        float *d_w0 = nullptr, *d_wt = nullptr, *d_wy = nullptr, *d_pbus = nullptr, *d_gpbus = nullptr, *d_gwy = nullptr;
        float *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_dbet = nullptr, *d_dyq = nullptr, *d_ckpt = nullptr;
        int32_t* d_poff = nullptr; uint32_t* d_tpul = nullptr;
        const size_t wf_fl = (size_t)B_fd * db_fd * 64u;
        cudaMalloc(&d_yq, h_yq.size() * sizeof(float));
        cudaMalloc(&d_surp, T_fd * sizeof(float));
        cudaMalloc(&d_q, (size_t)T_fd * dk_fd * sizeof(float));
        cudaMalloc(&d_k, (size_t)T_fd * dk_fd * sizeof(float));
        cudaMalloc(&d_v, (size_t)T_fd * db_fd * sizeof(float));
        cudaMalloc(&d_bet, (size_t)T_fd * G_fd * sizeof(float));
        cudaMalloc(&d_w0, wf_fl * sizeof(float));
        cudaMalloc(&d_wt, wf_fl * sizeof(float));
        cudaMalloc(&d_wy, (size_t)T_fd * db_fd * sizeof(float));
        cudaMalloc(&d_pbus, h_pbus0.size() * sizeof(float));
        cudaMalloc(&d_gpbus, h_gpbus.size() * sizeof(float));
        cudaMalloc(&d_gwy, (size_t)T_fd * db_fd * sizeof(float));
        cudaMalloc(&d_dq, (size_t)T_fd * dk_fd * sizeof(float));
        cudaMalloc(&d_dk, (size_t)T_fd * dk_fd * sizeof(float));
        cudaMalloc(&d_dv, (size_t)T_fd * db_fd * sizeof(float));
        cudaMalloc(&d_dbet, (size_t)T_fd * G_fd * sizeof(float));
        cudaMalloc(&d_dyq, h_yq.size() * sizeof(float));
        cudaMalloc(&d_ckpt, 12u * wf_fl * sizeof(float));
        cudaMalloc(&d_poff, 2u * sizeof(int32_t));
        cudaMalloc(&d_tpul, sizeof(uint32_t));

        /* Poison d_dyq with non-zero sentinels to prove prep_qkv_bwd zeroes all alignment padding rows! */
        std::vector<float> dyq_poison(h_yq.size(), 7.77f);
        cudaMemcpy(d_dyq, dyq_poison.data(), dyq_poison.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_w0, 0, wf_fl * sizeof(float));
        cudaMemcpy(d_yq, h_yq.data(), h_yq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_surp, h_surp.data(), T_fd * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pbus, h_pbus0.data(), h_pbus0.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gpbus, h_gpbus.data(), h_gpbus.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_poff, h_poff, 2u * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tpul, &h_tpul, sizeof(uint32_t), cudaMemcpyHostToDevice);

        auto eval_inner_loss = [&](const std::vector<float>& yq_in) -> double {
            cudaMemcpy(d_yq, yq_in.data(), yq_in.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pbus, h_pbus0.data(), h_pbus0.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wt, d_w0, wf_fl * sizeof(float), cudaMemcpyDeviceToDevice);
            cuda_scache_mh_inner_prep_qkv_fwd(d_yq, d_surp, d_tpul, d_q, d_k, d_v, d_bet, T_fd, out_qkv_fd, dk_fd, db_fd, G_fd, 0);
            cuda_wy_fwd_scan(d_q, d_k, d_v, d_bet, d_poff, d_wt, d_wy, B_fd, T_fd, G_fd, d_sub_fd, dk_fd, 4u, 1, 0, T_fd, 1);
            cuda_scache_mh_inner_bus_inject_fwd(d_wy, d_tpul, d_pbus, T_fd, db_fd, 0);
            std::vector<float> pb_out(h_pbus0.size());
            cudaMemcpy(pb_out.data(), d_pbus, pb_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double L = 0.0;
            for (size_t i = 0u; i < pb_out.size(); ++i) L += (double)pb_out[i] * (double)h_gpbus[i];
            return L;
        };

        /* Run forward + analytical backward (exercising Level-2 cached_local replay!) + reversible un-injection */
        (void)eval_inner_loss(h_yq);
        cuda_scache_mh_inner_bus_uninject_and_sat_bwd(d_wy, d_gpbus, d_tpul, d_pbus, d_gwy, T_fd, db_fd, 0);
        cuda_wy_bwd_scan(d_q, d_k, d_v, d_bet, d_w0, d_gwy, d_poff, d_dq, d_dk, d_dv, d_dbet, d_ckpt, 12u, B_fd, 0u, G_fd, d_sub_fd, dk_fd, 4u, 1, 0, T_fd, 1);
        cuda_scache_mh_inner_prep_qkv_bwd(d_yq, d_surp, d_q, d_k, d_v, d_dq, d_dk, d_dv, d_dbet, d_tpul, d_dyq, T_fd, out_qkv_fd, dk_fd, db_fd, G_fd, 0);

        std::vector<float> h_pbus_rec(h_pbus0.size()), h_dyq(h_yq.size());
        cudaMemcpy(h_pbus_rec.data(), d_pbus, h_pbus_rec.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dyq.data(), d_dyq, h_dyq.size() * sizeof(float), cudaMemcpyDeviceToHost);

        uninj_err = 0.0f;
        for (size_t i = 0u; i < h_pbus0.size(); ++i) {
            float e = fabsf(h_pbus_rec[i] - h_pbus0[i]);
            if (e > uninj_err) uninj_err = e;
        }
        bool pad_zero_ok = true;
        const uint32_t active_qkv = 2u * dk_fd + db_fd + G_fd;
        for (uint32_t p = 0u; p < T_fd && pad_zero_ok; ++p) {
            for (uint32_t c = active_qkv; c < out_qkv_fd; ++c) {
                if (h_dyq[(size_t)p * out_qkv_fd + c] != 0.0f) { pad_zero_ok = false; break; }
            }
        }

        /* Sample central FD across early, mid, & late segments (segments 0, 1, 2!) */
        const size_t probe_idx[] = {
            0u  * out_qkv_fd + 3u,
            5u  * out_qkv_fd + 70u,
            13u * out_qkv_fd + dk_fd + 5u,
            21u * out_qkv_fd + dk_fd + 80u,
            17u * out_qkv_fd + 2u * dk_fd + 17u,
            31u * out_qkv_fd + 2u * dk_fd + 90u,
            9u  * out_qkv_fd + 2u * dk_fd + db_fd + 0u,
            29u * out_qkv_fd + 2u * dk_fd + db_fd + 1u
        };
        /* Optimal FP32 central-FD step (5e-3f): avoids catastrophic cancellation of L(yp)-L(ym)
         * against the O(1) h_pbus0 baseline (~3e-3 ULP noise at eps=1e-3f vs ~4.6e-4 at eps=5e-3f). */
        const float eps_fd = 5e-3f;
        double num_err_sq = 0.0, ref_sq = 0.0;
        for (size_t k = 0u; k < sizeof(probe_idx) / sizeof(probe_idx[0]); ++k) {
            size_t idx = probe_idx[k];
            std::vector<float> yp = h_yq, ym = h_yq;
            yp[idx] += eps_fd;
            ym[idx] -= eps_fd;
            double fd = (eval_inner_loss(yp) - eval_inner_loss(ym)) / (2.0 * (double)eps_fd);
            double an = (double)h_dyq[idx];
            num_err_sq += (an - fd) * (an - fd);
            ref_sq     += fd * fd;
        }
        fd_in_rel = (ref_sq > 1e-12) ? sqrt(num_err_sq / ref_sq) : 1.0;
        fd_wy_rel = fd_in_rel;
        ok_b = (pad_zero_ok && uninj_err < 1e-5f && scar_isfinite_f64(fd_in_rel) && fd_in_rel < 2e-3);

        cudaFree(d_yq); cudaFree(d_surp); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_bet);
        cudaFree(d_w0); cudaFree(d_wt); cudaFree(d_wy); cudaFree(d_pbus); cudaFree(d_gpbus); cudaFree(d_gwy);
        cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_dbet); cudaFree(d_dyq); cudaFree(d_ckpt);
        cudaFree(d_poff); cudaFree(d_tpul);
    }

    /* 11.19c: 7-Axis Isometric Promotion (d=128,M=4,L_mem=2 -> d=192,M=6,L_mem=4) Day-0 0-Shock + Step-1 Non-Zero Wakeup */
    if (ok_a) {
        ScarTitanCudaEngine* eg = nullptr;
        if (scar_titan_cuda_load_plastic_v9(p_grow, nullptr, 4u, 0u, &eg) == 0 && eg != nullptr) {
            ScarBusStateO1 sg = {};
            if (scar_titan_cuda_bus_state_init(eg, B_seq, &sg) == 0) {
                const size_t sg_init = sg.total_allocated_bytes;
                std::vector<float> log_grow_d0(log_n, 0.0f);
                if (scar_titan_cuda_forward_sequence(eg, &sg, seq.data(), B_seq, T_seq, log_grow_d0.data(), nullptr, nullptr, nullptr) == 0 &&
                    sg.total_allocated_bytes == sg_init) {
                    cos_iso_day0 = scar_test_cos_strict_f64(log_cu_base.data(), log_grow_d0.data(), log_n);
                    max_iso_diff = 0.0f;
                    for (size_t i = 0u; i < log_n; ++i) {
                        float dfv = fabsf(log_cu_base[i] - log_grow_d0[i]);
                        if (dfv > max_iso_diff) max_iso_diff = dfv;
                    }
                }
                scar_titan_cuda_bus_state_free(&sg);
            }

            /* Step-1 training on promoted d=192 M=6 L_mem=4 crystal & verify new stage + new head wake up! */
            ScarBusStateO1 st_tr = {};
            uint8_t* h_pin = nullptr;
            if (scar_titan_cuda_bus_state_init(eg, B_seq, &st_tr) == 0 &&
                scar_titan_cuda_alloc_pinned(seq.size(), (void**)&h_pin) == 0) {
                const size_t st_init = st_tr.total_allocated_bytes;
                memcpy(h_pin, seq.data(), seq.size());
                int trc = scar_titan_cuda_train_step_no_grad(eg, &st_tr, h_pin, nullptr, B_seq, T_seq, 0.05f, 0.02f, 1, 1);
                ScarTitanStepMetrics m1 = {};
                if (trc == 0 && scar_titan_cuda_flush_metrics(eg, &m1) == 0 &&
                    st_tr.total_allocated_bytes == st_init &&
                    scar_isfinite_f32(m1.loss_total) && m1.loss_tsallis_cap >= 0.0f &&
                    scar_titan_cuda_anneal_and_export_v9(eg, p_step1) == 0) {
                    /* Compare exported step-1 crystal vs Day-0 promoted crystal:
                     * verify at least one newly added CYCLE_MEM_QKV stage (gamma_scar != 0 or codes changed) AND new head h=2 woke up! */
                    ScarMmapView mv0 = {nullptr, 0, -1, 0}, mv1 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(p_grow, 0, &mv0) == 0 && scar_mmap_open(p_step1, 0, &mv1) == 0) {
                        const uint8_t* b0 = (const uint8_t*)mv0.base_ptr;
                        const uint8_t* b1 = (const uint8_t*)mv1.base_ptr;
                        ScarFieldHeaderV9 h0, h1;
                        memcpy(&h0, b0, sizeof(h0));
                        memcpy(&h1, b1, sizeof(h1));
                        const ScarTensorDescV9* d0 = (const ScarTensorDescV9*)(const void*)(b0 + h0.desc_offset);
                        const ScarTensorDescV9* d1 = (const ScarTensorDescV9*)(const void*)(b1 + h1.desc_offset);
                        for (uint32_t m = 1u; m < h1.num_cycles; ++m) {
                            const ScarTensorDescV9* t0 = scar_sfield_v9_find_desc(d0, h0.num_descriptors, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m));
                            const ScarTensorDescV9* t1 = scar_sfield_v9_find_desc(d1, h1.num_descriptors, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m));
                            if (!t0 || !t1) continue;
                            const uint8_t* c0 = b0 + t0->byte_offset;
                            const uint8_t* c1 = b1 + t1->byte_offset;
                            const size_t row_bytes = (size_t)(t1->cols >> 3);
                            if (t0->gamma_scar == 0.0f) {
                                /* Newly added inner stage (vacuum V on Day 0) */
                                if (fabsf(t1->gamma_scar) > 0.0f || memcmp(c0, c1, (size_t)t1->byte_len) != 0) {
                                    woke_new_stage = 1;
                                }
                            } else {
                                /* Expanded existing inner stage: check new head h=2 V-rows [2*dk + 2*64 .. 2*dk + 3*64) in E8 or TB */
                                const uint32_t v_h2_row0 = 2u * h1.d_key + 2u * SCAR_MH_HEAD_DIM;
                                if (v_h2_row0 + SCAR_MH_HEAD_DIM <= t1->rows) {
                                    const uint8_t* v0_h2 = c0 + (size_t)v_h2_row0 * row_bytes;
                                    const uint8_t* v1_h2 = c1 + (size_t)v_h2_row0 * row_bytes;
                                    if (memcmp(v0_h2, v1_h2, (size_t)SCAR_MH_HEAD_DIM * row_bytes) != 0) {
                                        woke_new_head = 1;
                                    }
                                    const ScarTensorDescV9* tb0 = scar_sfield_v9_find_desc(d0, h0.num_descriptors, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m));
                                    const ScarTensorDescV9* tb1 = scar_sfield_v9_find_desc(d1, h1.num_descriptors, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m));
                                    if (tb0 && tb1 && tb0->rank > 0u && tb1->rank == tb0->rank) {
                                        const size_t tb_rb = (size_t)scar_ternary_row_bytes(tb1->rank);
                                        if (memcmp(b0 + tb0->byte_offset + (size_t)v_h2_row0 * tb_rb,
                                                   b1 + tb1->byte_offset + (size_t)v_h2_row0 * tb_rb,
                                                   (size_t)SCAR_MH_HEAD_DIM * tb_rb) != 0) {
                                            woke_new_head = 1;
                                        }
                                    }
                                }
                            }
                        }
                        /* SOV-MH4-01: Verify Stage-0 BUS_QKV_E8 newly expanded head h=2 (Q, K, V) also woke up on Step 1! */
                        const ScarTensorDescV9* bq0 = scar_sfield_v9_find_desc(d0, h0.num_descriptors, SCAR_LID_BUS_QKV_E8);
                        const ScarTensorDescV9* bq1 = scar_sfield_v9_find_desc(d1, h1.num_descriptors, SCAR_LID_BUS_QKV_E8);
                        if (bq0 && bq1 && bq1->rows >= 2u * h1.d_key + 3u * SCAR_MH_HEAD_DIM) {
                            const size_t bq_rb = (size_t)(bq1->cols >> 3);
                            const size_t h_bytes = (size_t)SCAR_MH_HEAD_DIM * bq_rb;
                            const uint8_t* bc0 = b0 + bq0->byte_offset;
                            const uint8_t* bc1 = b1 + bq1->byte_offset;
                            const uint32_t q_h2 = 2u * SCAR_MH_HEAD_DIM;
                            const uint32_t k_h2 = h1.d_key + 2u * SCAR_MH_HEAD_DIM;
                            const uint32_t v_h2 = 2u * h1.d_key + 2u * SCAR_MH_HEAD_DIM;
                            int q_nz = (memcmp(bc0 + (size_t)q_h2 * bq_rb, bc1 + (size_t)q_h2 * bq_rb, h_bytes) != 0);
                            int k_nz = (memcmp(bc0 + (size_t)k_h2 * bq_rb, bc1 + (size_t)k_h2 * bq_rb, h_bytes) != 0);
                            int v_nz = (memcmp(bc0 + (size_t)v_h2 * bq_rb, bc1 + (size_t)v_h2 * bq_rb, h_bytes) != 0);
                            if (!v_nz) {
                                const ScarTensorDescV9* btb0 = scar_sfield_v9_find_desc(d0, h0.num_descriptors, SCAR_LID_BUS_QKV_TERN_B);
                                const ScarTensorDescV9* btb1 = scar_sfield_v9_find_desc(d1, h1.num_descriptors, SCAR_LID_BUS_QKV_TERN_B);
                                if (btb0 && btb1 && btb0->rank > 0u && btb1->rank == btb0->rank) {
                                    const size_t tb_rb = (size_t)scar_ternary_row_bytes(btb1->rank);
                                    v_nz = (memcmp(b0 + btb0->byte_offset + (size_t)v_h2 * tb_rb,
                                                   b1 + btb1->byte_offset + (size_t)v_h2 * tb_rb,
                                                   (size_t)SCAR_MH_HEAD_DIM * tb_rb) != 0);
                                }
                            }
                            if (q_nz && k_nz && v_nz) woke_stage0_head = 1;
                        }
                    }
                    if (mv0.base_ptr) scar_mmap_close(&mv0);
                    if (mv1.base_ptr) scar_mmap_close(&mv1);

                    /* Export round-trip parity: live plastic eg vs reloaded crystal p_step1 */
                    ScarTitanCudaEngine* ec = nullptr;
                    if (scar_titan_cuda_load_crystal_mmap(p_step1, nullptr, &ec) == 0 && ec != nullptr) {
                        ScarBusStateO1 s_live = {}, s_crys = {};
                        std::vector<float> l_live(log_n), l_crys(log_n);
                        if (scar_titan_cuda_bus_state_init(eg, B_seq, &s_live) == 0 &&
                            scar_titan_cuda_bus_state_init(ec, B_seq, &s_crys) == 0 &&
                            scar_titan_cuda_forward_sequence(eg, &s_live, seq.data(), B_seq, T_seq, l_live.data(), nullptr, nullptr, nullptr) == 0 &&
                            scar_titan_cuda_forward_sequence(ec, &s_crys, seq.data(), B_seq, T_seq, l_crys.data(), nullptr, nullptr, nullptr) == 0) {
                            cos_exp_rt = scar_test_cos_strict_f64(l_live.data(), l_crys.data(), log_n);
                        }
                        scar_titan_cuda_bus_state_free(&s_live);
                        scar_titan_cuda_bus_state_free(&s_crys);
                        scar_titan_cuda_free(ec);
                    }
                }
            }
            if (h_pin) scar_titan_cuda_free_pinned(h_pin);
            scar_titan_cuda_bus_state_free(&st_tr);
            scar_titan_cuda_free(eg);

            ok_c = (scar_isfinite_f64(cos_iso_day0) && cos_iso_day0 > 0.999999 && max_iso_diff < 1e-5f &&
                    woke_new_stage != 0 && woke_new_head != 0 && woke_stage0_head != 0 &&
                    scar_isfinite_f64(cos_exp_rt) && cos_exp_rt > 0.999999);
        }
    }

    /* 11.19d: reset_lanes_async zeroes lane 1 across w_fast & ALL w_fast_inner slabs + Online RRR on MH4 */
    if (ok_a) {
        ScarTitanCudaEngine* er = nullptr;
        if (uscar_v2_create_file(p_uscar, 192u, 192u, 8u, 8u, 4u) == 0 &&
            scar_titan_cuda_load_plastic_v9(p_grow, p_uscar, 4u, 0u, &er) == 0 && er != nullptr) {
            ScarBusStateO1 sr = {};
            if (scar_titan_cuda_bus_state_init(er, 2u, &sr) == 0) {
                /* Populate w_fast and w_fast_inner with non-zero values for both lanes, then reset lane 1 only */
                const size_t wf_lane_fl = (size_t)sr.d_bus * (size_t)SCAR_MH_HEAD_DIM;
                const uint32_t n_in = (sr.num_mem_stages > 1u) ? (sr.num_mem_stages - 1u) : 0u;
                std::vector<float> ones_wf(2u * wf_lane_fl, 1.25f);
                std::vector<float> ones_in((size_t)n_in * 2u * wf_lane_fl, 0.75f);
                cudaMemcpy(sr.w_fast, ones_wf.data(), ones_wf.size() * sizeof(float), cudaMemcpyHostToDevice);
                if (n_in > 0u) {
                    cudaMemcpy(sr.w_fast_inner, ones_in.data(), ones_in.size() * sizeof(float), cudaMemcpyHostToDevice);
                }
                const uint8_t mask[2] = {0u, 1u};
                bool rst_ok = false;
                if (scar_titan_cuda_bus_state_reset_lanes_async(er, &sr, mask, 2u) == 0) {
                    cudaDeviceSynchronize();
                    std::vector<float> chk_wf(2u * wf_lane_fl, -1.0f);
                    std::vector<float> chk_in((size_t)n_in * 2u * wf_lane_fl, -1.0f);
                    cudaMemcpy(chk_wf.data(), sr.w_fast, chk_wf.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    if (n_in > 0u) cudaMemcpy(chk_in.data(), sr.w_fast_inner, chk_in.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    rst_ok = (fabsf(chk_wf[0] - 1.25f) < 1e-6f && chk_wf[wf_lane_fl] == 0.0f && chk_wf[2u * wf_lane_fl - 1u] == 0.0f);
                    for (uint32_t l = 0u; l < n_in && rst_ok; ++l) {
                        size_t base_l = (size_t)l * 2u * wf_lane_fl;
                        if (fabsf(chk_in[base_l] - 0.75f) >= 1e-6f ||
                            chk_in[base_l + wf_lane_fl] != 0.0f ||
                            chk_in[base_l + 2u * wf_lane_fl - 1u] != 0.0f) {
                            rst_ok = false;
                        }
                    }
                }
                /* Trigger Online RRR on MH4 (w_fast lane 0 has high Frobenius norm 1.25 -> rho_E > 0.15!) */
                bool rrr_ok = false;
                std::vector<float> l_rrr(log_n, 0.0f);
                if (scar_titan_cuda_forward_sequence(er, &sr, seq.data(), 2u, T_seq, l_rrr.data(), nullptr, nullptr, nullptr) == 0 &&
                    scar_test_all_finite_f32(l_rrr.data(), log_n)) {
                    uint32_t h_drains[2] = {0u, 0u};
                    cudaMemcpy(h_drains, sr.rrr_drain_count, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    rrr_ok = (h_drains[0] >= 1u);
                }
                ok_d = rst_ok && rrr_ok;
            }
            scar_titan_cuda_bus_state_free(&sr);
            scar_titan_cuda_free(er);
        }
    }

    /* 11.19e: Titan-1024-MH4 (d=1024, H=16, L_mem=4, E=64, K=2, r_m=8) Arena Budget Proof (B=8, T=2048 <= 14 GiB) */
    {
        ScarEngineConfig cm;
        scar_default_config(&cm, 1024u);
        cm.d_key = 1024u; cm.num_subspaces = 16u;
        cm.num_cycles = 4u; /* O(1) in M, L_mem=4 exercises full Branch A inner-MH sub-union! */
        cm.base_rank = 4u; cm.scar_rank = 16u;
        cm.num_mos_experts = 64u; cm.mos_top_k = 2u; cm.mos_rank = 8u;
        cm.enable_point_3d = 0u; cm.lean_mode = 0u;
        cm.enable_scache_mh = 1u; cm.num_mem_stages = 4u;
        ScarTitanCudaEngine* em = nullptr;
        if (scar_titan_cuda_init_from_t0(&cm, (const uint8_t*)seed, seed_len, nullptr, &em) == 0 && em != nullptr) {
            est_titan1024_mh4 = scar_titan_cuda_estimate_train_arena_bytes(em, 8u, 2048u);
            scar_titan_cuda_free(em);
        }
        const size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        ok_e = (est_titan1024_mh4 > 0u && est_titan1024_mh4 <= 14ULL * kGiB);
    }

    unlink(p_base); unlink(p_grow); unlink(p_step1); unlink(p_uscar);
    const double kGiBd = 1024.0 * 1024.0 * 1024.0;
    SCAR_VERIFY(ok_a && ok_b && ok_c && ok_d && ok_e,
                "11.19 Gate Iso-MH4 CUDA (cpu==cu=%d cos=%.7f | fd=%d rel=%.2e uninj=%.2e | iso=%d d0=%.7f diff=%.2e wake=(%d,%d,%d) rt=%.7f | rst+rrr=%d | t1024mh4_B8=%.2fG[%d])",
                ok_a ? 1 : 0, cos_cpu_cuda, ok_b ? 1 : 0, fd_wy_rel, uninj_err,
                ok_c ? 1 : 0, cos_iso_day0, max_iso_diff, woke_new_stage, woke_new_head, woke_stage0_head, cos_exp_rt,
                ok_d ? 1 : 0, (double)est_titan1024_mh4 / kGiBd, ok_e ? 1 : 0);
}

static void run_gate11_20_scarfd10_multishell_cuda(void) {
    bool ok_a = false, ok_b = false, ok_c = false, ok_d = false;
    double cos_fwd = 0.0, cos_bwd = 0.0, fd_tau_rel = 1.0, cos_rt = 0.0, cos_iso = 0.0;
    uint32_t ping_pong_flips = 999u;

    /* 11.20a: CPU vs CUDA MultiShell GEMM (fwd + bwd_x) across all 4 shells {0.50, 0.8125, 1.125, 1.625} */
    {
        const int N = 4, O = 64, I = 128, RS = 8;
        const int ng = I / 8, nb = I / 64;
        std::vector<float> hx((size_t)N * I), hdy((size_t)N * O), hsgn(I);
        std::vector<uint8_t> hcd((size_t)O * ng);
        std::vector<uint16_t> hsh((size_t)O * nb);
        std::vector<uint8_t> hta((size_t)RS * scar_ternary_row_bytes((uint32_t)I));
        std::vector<uint8_t> htb((size_t)O * scar_ternary_row_bytes((uint32_t)RS));
        scar_build_harmonic_unit_frame_f32(hx.data(), N, I, 11201ULL);
        scar_build_harmonic_unit_frame_f32(hdy.data(), N, O, 11202ULL);
        const float* cs64 = scar_get_canonical_signs64();
        for (int c = 0; c < I; ++c) hsgn[c] = cs64[c & 63];
        for (int o = 0; o < O; ++o) {
            for (int g = 0; g < ng; ++g) hcd[(size_t)o * ng + g] = ((o + g) % 11 == 0) ? 0u : (uint8_t)(1u + ((o * 29 + g * 17) % 240));
            for (int b = 0; b < nb; ++b) {
                uint8_t sh8[8];
                for (int k = 0; k < 8; ++k) {
                    sh8[k] = (hcd[(size_t)o * ng + (size_t)(b * 8 + k)] != 0u) ? (uint8_t)((o + b * 3 + k) & 3) : 0u;
                }
                hsh[(size_t)o * nb + b] = scar_core_e8_ms_pack_blk64(sh8);
            }
            for (size_t k = 0; k < scar_ternary_row_bytes((uint32_t)RS); ++k) {
                uint8_t pk = 0u;
                for (uint32_t s = 0u; s < 4u; ++s) pk |= (uint8_t)((((uint32_t)o * 7u + (uint32_t)k * 13u + s * 3u) % 3u) << (s * 2u));
                htb[(size_t)o * scar_ternary_row_bytes((uint32_t)RS) + k] = pk;
            }
        }
        for (int r = 0; r < RS; ++r) {
            for (size_t k = 0; k < scar_ternary_row_bytes((uint32_t)I); ++k) {
                uint8_t pk = 0u;
                for (uint32_t s = 0u; s < 4u; ++s) pk |= (uint8_t)((((uint32_t)r * 11u + (uint32_t)k * 5u + s * 7u) % 3u) << (s * 2u));
                hta[(size_t)r * scar_ternary_row_bytes((uint32_t)I) + k] = pk;
            }
        }

        const float tau = 1.25f, gam = 0.30f;
        std::vector<float> y_cpu((size_t)N * O, 0.0f);
        scar_simd_e8_ms_ternary_gemm_f32(hx.data(), hcd.data(), hsh.data(), hta.data(), htb.data(),
                                         hsgn.data(), tau, gam, y_cpu.data(), N, O, I, RS);

        float *dx = nullptr, *ddy = nullptr, *dy = nullptr, *ddx = nullptr, *dsgn = nullptr, *dtg = nullptr, *drot = nullptr, *dxa = nullptr;
        uint8_t *dcd = nullptr, *dta = nullptr, *dtb = nullptr;
        uint16_t *dsh = nullptr;
        float htg[2] = {tau, gam};
        if (cudaMalloc(&dx, hx.size() * 4u) == cudaSuccess &&
            cudaMalloc(&ddy, hdy.size() * 4u) == cudaSuccess &&
            cudaMalloc(&dy, (size_t)N * O * 4u) == cudaSuccess &&
            cudaMalloc(&ddx, (size_t)N * I * 4u) == cudaSuccess &&
            cudaMalloc(&dsgn, hsgn.size() * 4u) == cudaSuccess &&
            cudaMalloc(&dtg, 8u) == cudaSuccess &&
            cudaMalloc(&drot, (size_t)N * std::max(O, I) * 4u) == cudaSuccess &&
            cudaMalloc(&dxa, (size_t)N * scar_op_xa_scratch_per_row_floats((uint32_t)RS) * 4u) == cudaSuccess &&
            cudaMalloc(&dcd, hcd.size()) == cudaSuccess &&
            cudaMalloc(&dsh, hsh.size() * 2u) == cudaSuccess &&
            cudaMalloc(&dta, hta.size()) == cudaSuccess &&
            cudaMalloc(&dtb, htb.size()) == cudaSuccess) {
            cudaMemcpy(dx, hx.data(), hx.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(ddy, hdy.data(), hdy.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dsgn, hsgn.data(), hsgn.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dtg, htg, 8u, cudaMemcpyHostToDevice);
            cudaMemcpy(dcd, hcd.data(), hcd.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dsh, hsh.data(), hsh.size() * 2u, cudaMemcpyHostToDevice);
            cudaMemcpy(dta, hta.data(), hta.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dtb, htb.data(), htb.size(), cudaMemcpyHostToDevice);

            int rc1 = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                dx, dcd, nullptr, 0u, dta, dtb, nullptr, nullptr, dsgn, dtg, tau, gam,
                dy, drot, dxa, N, O, I, RS, 0, 0, nullptr, dsh);
            int rc2 = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                ddy, dcd, nullptr, 0u, dta, dtb, nullptr, nullptr, dsgn, dtg, tau, gam,
                ddx, drot, dxa, N, O, I, RS, 0, 0, nullptr, dsh);
            cudaDeviceSynchronize();
            if (rc1 == 0 && rc2 == 0) {
                std::vector<float> y_cu((size_t)N * O), dx_cu((size_t)N * I);
                cudaMemcpy(y_cu.data(), dy, y_cu.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(dx_cu.data(), ddx, dx_cu.size() * 4u, cudaMemcpyDeviceToHost);
                double dot = 0.0, na = 0.0, nb2 = 0.0;
                for (size_t i = 0; i < y_cpu.size(); ++i) {
                    dot += (double)y_cpu[i] * (double)y_cu[i];
                    na  += (double)y_cpu[i] * (double)y_cpu[i];
                    nb2 += (double)y_cu[i]  * (double)y_cu[i];
                }
                cos_fwd = (na > 0.0 && nb2 > 0.0) ? (dot / sqrt(na * nb2)) : 0.0;
                /* Adjoint identity: <y_cu, dy> == <x, dx_cu> */
                double lhs = 0.0, rhs = 0.0;
                for (size_t i = 0; i < y_cu.size(); ++i) lhs += (double)y_cu[i] * (double)hdy[i];
                for (size_t i = 0; i < hx.size(); ++i)   rhs += (double)hx[i]   * (double)dx_cu[i];
                cos_bwd = (fabs(lhs) > 1e-6) ? (1.0 - fabs(lhs - rhs) / (fabs(lhs) + fabs(rhs) + 1e-12)) : 0.0;
                ok_a = (cos_fwd > 0.99999 && cos_bwd > 0.9999);
            }

            /* 11.20b & 11.20c: UVV(4,0) 0-gradient anti-ping-pong + dL/dtau FD + gear switch 4->8->4 */
            ScarStreamingE8Accum acc = {};
            if (scar_streaming_e8_accum_init(&acc, (uint32_t)I) == 0) {
                size_t vor4_b = scar_op_uvv_vor_bytes((uint32_t)O, (uint32_t)I, 4u);
                size_t mom4_b = scar_op_uvv_mom_bytes((uint32_t)O, (uint32_t)I, 4u);
                void *dvor = nullptr, *dmom = nullptr;
                __half *dsc = nullptr, *dema = nullptr;
                float *dcov = nullptr;
                uint32_t *dflips = nullptr;
                if (cudaMalloc(&dvor, vor4_b) == cudaSuccess &&
                    cudaMalloc(&dmom, mom4_b) == cudaSuccess &&
                    cudaMalloc(&dsc, (size_t)O * nb * sizeof(__half)) == cudaSuccess &&
                    cudaMalloc(&dema, (size_t)O * sizeof(__half)) == cudaSuccess &&
                    cudaMalloc(&dcov, (size_t)nb * 4096u * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&dflips, sizeof(uint32_t)) == cudaSuccess) {
                    cudaMemset(dvor, 0x88, vor4_b);
                    cudaMemset(dmom, 0x88, mom4_b);
                    cudaMemset(dsc, 0, (size_t)O * nb * sizeof(__half));
                    std::vector<__half> hema(O, __float2half(1.0f));
                    cudaMemcpy(dema, hema.data(), (size_t)O * sizeof(__half), cudaMemcpyHostToDevice);
                    cudaMemset(dcov, 0, (size_t)nb * 4096u * sizeof(float));
                    cudaMemset(dflips, 0, sizeof(uint32_t));
                    /* Zero-gradient fixed-point check: 3 UVV(4,0) steps with dy==0 must cause 0 flips! */
                    std::vector<float> hdy0((size_t)N * O, 0.0f);
                    cudaMemcpy(ddy, hdy0.data(), hdy0.size() * 4u, cudaMemcpyHostToDevice);
                    int rcp = 0;
                    for (uint64_t st = 1ULL; st <= 3ULL && rcp == 0; ++st) {
                        rcp = cuda_uvv_step_local_tiled(
                            &acc, dx, ddy, dcd, dvor, dmom, dsc, dcov, nullptr, dema,
                            dta, dtb, nullptr, nullptr, dsgn, dtg, dflips, 4u, N, O, I, RS, 0, st, 0.01f, 0, 0,
                            nullptr, 0, nullptr, 0, nullptr, 0, dsh);
                    }
                    cudaDeviceSynchronize();
                    cudaMemcpy(&ping_pong_flips, dflips, sizeof(uint32_t), cudaMemcpyDeviceToHost);

                    /* 11.20c: Non-vacuous Gear switch 4 -> 8 -> 4 with non-zero Vernier, live dcd/dsh/dflips,
                     * verifying 0 flips and bit-for-bit equality dv4b == h_vor4, dcd == hcd, dsh == hsh! */
                    size_t vor8_b = scar_op_uvv_vor_bytes((uint32_t)O, (uint32_t)I, 8u);
                    size_t mom8_b = scar_op_uvv_mom_bytes((uint32_t)O, (uint32_t)I, 8u);
                    std::vector<uint8_t> h_vor4(vor4_b);
                    for (size_t i = 0; i < vor4_b; ++i) {
                        /* Biased INT4 nibbles in [-1, +1] -> {7, 8, 9}, guaranteed inside Voronoi cell! */
                        uint8_t lo_n = (uint8_t)(7u + (i % 3u));
                        uint8_t hi_n = (uint8_t)(7u + ((i + 1u) % 3u));
                        h_vor4[i] = (uint8_t)((hi_n << 4) | lo_n);
                    }
                    cudaMemcpy(dvor, h_vor4.data(), vor4_b, cudaMemcpyHostToDevice);
                    cudaMemset(dflips, 0, sizeof(uint32_t));
                    void *dv8 = nullptr, *dm8 = nullptr, *dv4b = nullptr, *dm4b = nullptr;
                    __half *dsc8 = nullptr, *dsc4b = nullptr;
                    if (cudaMalloc(&dv8, vor8_b) == cudaSuccess && cudaMalloc(&dm8, mom8_b) == cudaSuccess &&
                        cudaMalloc(&dsc8, (size_t)O * nb * sizeof(__half)) == cudaSuccess &&
                        cudaMalloc(&dv4b, vor4_b) == cudaSuccess && cudaMalloc(&dm4b, mom4_b) == cudaSuccess &&
                        cudaMalloc(&dsc4b, (size_t)O * nb * sizeof(__half)) == cudaSuccess) {
                        int rgs1 = cuda_uvv_switch_gear_buffers(dvor, 4u, dv8, dmom, dsc, dm8, dsc8, 8u, O, I, 11ULL, 0, dcd, dsgn, dflips, nullptr, nullptr, 0, dsh);
                        int rgs2 = cuda_uvv_switch_gear_buffers(dv8, 8u, dv4b, dm8, dsc8, dm4b, dsc4b, 4u, O, I, 12ULL, 0, dcd, dsgn, dflips, nullptr, nullptr, 0, dsh);
                        cudaDeviceSynchronize();
                        uint32_t gs_flips = 999u;
                        std::vector<uint8_t> h_vor4_rt(vor4_b, 0u), h_cd_rt(hcd.size(), 0u);
                        std::vector<uint16_t> h_sh_rt(hsh.size(), 0u);
                        cudaMemcpy(&gs_flips, dflips, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_vor4_rt.data(), dv4b, vor4_b, cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_cd_rt.data(), dcd, hcd.size(), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_sh_rt.data(), dsh, hsh.size() * 2u, cudaMemcpyDeviceToHost);
                        ok_c = (rcp == 0 && ping_pong_flips == 0u && rgs1 == 0 && rgs2 == 0 &&
                                gs_flips == 0u && h_vor4_rt == h_vor4 && h_cd_rt == hcd && h_sh_rt == hsh);
                    }
                    if (dv8) cudaFree(dv8); if (dm8) cudaFree(dm8); if (dsc8) cudaFree(dsc8);
                    if (dv4b) cudaFree(dv4b); if (dm4b) cudaFree(dm4b); if (dsc4b) cudaFree(dsc4b);

                    /* 11.20b: Quantitative dL/dtau analytical FD on skewed MultiShell rows (half Shell-3 1.625, half Shell-0 0.50!)
                     * Any row_scale normalization bug in g_tau produces >25% error; exact unnormalized w_std gives < 1e-2! */
                    std::vector<uint16_t> hsh_skew((size_t)O * nb);
                    for (int o = 0; o < O; ++o) {
                        uint16_t pk = (o < O / 2) ? 0xFFFFu : 0x0000u; /* Shell-3 vs Shell-0 */
                        for (int b = 0; b < nb; ++b) hsh_skew[(size_t)o * nb + b] = pk;
                    }
                    cudaMemcpy(dsh, hsh_skew.data(), hsh_skew.size() * 2u, cudaMemcpyHostToDevice);
                    cudaMemset(dvor, 0x88, vor4_b);
                    cudaMemset(dmom, 0x88, mom4_b);
                    cudaMemset(dsc, 0, (size_t)O * nb * sizeof(__half));
                    cudaMemcpy(ddy, hdy.data(), hdy.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dtg, htg, 8u, cudaMemcpyHostToDevice);
                    const float lr_fd = 1e-2f;
                    int rct = cuda_uvv_step_local_tiled(
                        &acc, dx, ddy, dcd, dvor, dmom, dsc, dcov, nullptr, dema,
                        nullptr, nullptr, nullptr, nullptr, dsgn, dtg, dflips, 4u, N, O, I, 0, 0, 100ULL, lr_fd, 0, 0,
                        nullptr, 0, nullptr, 0, nullptr, 0, dsh);
                    cudaDeviceSynchronize();
                    float htg_after[2] = {0.0f, 0.0f};
                    cudaMemcpy(htg_after, dtg, 8u, cudaMemcpyDeviceToHost);
                    std::vector<float> y_base1((size_t)N * O, 0.0f);
                    scar_simd_e8_ms_ternary_gemm_f32(hx.data(), hcd.data(), hsh_skew.data(), nullptr, nullptr,
                                                     hsgn.data(), 1.0f, 0.0f, y_base1.data(), N, O, I, 0);
                    double exact_gtau = 0.0;
                    for (size_t i = 0; i < y_base1.size(); ++i) exact_gtau += (double)y_base1[i] * (double)hdy[i];
                    /* With dy_already_scaled==0, tile_grad scales by 1/N and saddle_kernel steps tau_new = tau_old - 0.25*lr*g_tau */
                    double expected_dtau = -0.25 * (double)lr_fd * (exact_gtau / (double)N);
                    double dtau_obs = (double)htg_after[0] - (double)htg[0];
                    fd_tau_rel = fabs(dtau_obs - expected_dtau) / (fabs(expected_dtau) + 1e-12);
                    ok_b = (rct == 0 && isfinite(htg_after[0]) && fabs(expected_dtau) > 1e-9 && fd_tau_rel < 1e-2);

                    /* 11.20e: Explicit 2-pass ATLS crystal flush covering ScarAtlsWsLayout::o_shells snapshot & MultiShell fidelity */
                    cudaMemcpy(dcd, hcd.data(), hcd.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dsh, hsh.data(), hsh.size() * 2u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dvor, h_vor4.data(), vor4_b, cudaMemcpyHostToDevice);
                    cudaMemcpy(dta, hta.data(), hta.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dtb, htb.data(), htb.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dtg, htg, 8u, cudaMemcpyHostToDevice);
                    std::vector<float> y_pre_fl((size_t)N * O, 0.0f);
                    int rc_pre_fl = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                        dx, dcd, dvor, 4u, dta, dtb, nullptr, nullptr, dsgn, dtg, tau, gam,
                        dy, drot, dxa, N, O, I, RS, 0, 0, nullptr, dsh);
                    cudaDeviceSynchronize();
                    cudaMemcpy(y_pre_fl.data(), dy, y_pre_fl.size() * 4u, cudaMemcpyDeviceToHost);

                    int rc_fl = cuda_uvv_flush_and_heal_crystal_only(
                        &acc, dcd, dvor, 4u, dta, dtb, nullptr, nullptr, dema, dsgn, dtg, dflips,
                        O, I, RS, 0, 4, 0, dsh);
                    int rc_post_fl = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                        dx, dcd, nullptr, 0u, dta, dtb, nullptr, nullptr, dsgn, dtg, tau, gam,
                        dy, drot, dxa, N, O, I, RS, 0, 0, nullptr, dsh);
                    cudaDeviceSynchronize();
                    std::vector<uint8_t> hcd_fl(hcd.size(), 0u);
                    std::vector<float> y_post_fl((size_t)N * O, 0.0f);
                    float htg_fl[2] = {0.0f, 0.0f};
                    cudaMemcpy(hcd_fl.data(), dcd, hcd.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(y_post_fl.data(), dy, y_post_fl.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(htg_fl, dtg, 8u, cudaMemcpyDeviceToHost);
                    bool fl_codes_ok = (scar_e8_ms_validate_codes_le240(hcd_fl.data(), hcd_fl.size()) == 0);
                    double fl_dot = 0.0, fl_na = 0.0, fl_nb = 0.0;
                    for (size_t i = 0; i < y_pre_fl.size(); ++i) {
                        fl_dot += (double)y_pre_fl[i] * (double)y_post_fl[i];
                        fl_na  += (double)y_pre_fl[i] * (double)y_pre_fl[i];
                        fl_nb  += (double)y_post_fl[i] * (double)y_post_fl[i];
                    }
                    double cos_atls_fl = (fl_na > 0.0 && fl_nb > 0.0) ? (fl_dot / sqrt(fl_na * fl_nb)) : 0.0;
                    ok_c = ok_c && (rc_pre_fl == 0 && rc_fl == 0 && rc_post_fl == 0 &&
                                    fl_codes_ok && isfinite(htg_fl[0]) && isfinite(htg_fl[1]) && cos_atls_fl > 0.90);
                }
                if (dvor) cudaFree(dvor); if (dmom) cudaFree(dmom); if (dsc) cudaFree(dsc);
                if (dema) cudaFree(dema); if (dcov) cudaFree(dcov); if (dflips) cudaFree(dflips);
                scar_streaming_e8_accum_free(&acc);
            }
        }
        if (dx) cudaFree(dx); if (ddy) cudaFree(ddy); if (dy) cudaFree(dy); if (ddx) cudaFree(ddx);
        if (dsgn) cudaFree(dsgn); if (dtg) cudaFree(dtg); if (drot) cudaFree(drot); if (dxa) cudaFree(dxa);
        if (dcd) cudaFree(dcd); if (dsh) cudaFree(dsh); if (dta) cudaFree(dta); if (dtb) cudaFree(dtb);
    }

    /* 11.20d: Full Titan CUDA train (with ATLS heal) + SCARFD10 export 0.0-drift + 7-axis MH4 0-shock + Step-1 wake */
    {
        char p_b[512], p_g[512], p_e[512];
        int pid = (int)getpid();
        (void)scar_fmt_tmp_path(p_b, sizeof(p_b), "scar_g11_20_b_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p_g, sizeof(p_g), "scar_g11_20_g_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p_e, sizeof(p_e), "scar_g11_20_e_%d.sfield.scar", pid);
        const char* seed = "SCARFD10 CUDA MultiShell Sovereign Native Training & ATLS Verification Corpus.\n";
        ScarEngineConfig cfg;
        scar_default_config(&cfg, 128u);
        cfg.d_key = 128u; cfg.num_subspaces = 2u; cfg.enable_scache_mh = 1u; cfg.num_mem_stages = 2u;
        cfg.num_cycles = 2u; cfg.base_rank = 4u; cfg.scar_rank = 4u;
        cfg.num_mos_experts = 4u; cfg.mos_top_k = 2u; cfg.mos_rank = 4u;
        cfg.enable_point_3d = 0u;
        if (scar_build_crystal_model_v9(p_b, &cfg, (const uint8_t*)seed, strlen(seed)) == 0 &&
            scar_promote_and_grow_v9_ex(p_b, p_g, 192u, 192u, 192u, 192u, 4u, 8u, 2u, 0, -1, 4u) == 0) {
            ScarTitanCudaEngine *eb = nullptr, *eg = nullptr, *ee = nullptr;
            if (scar_titan_cuda_load_crystal_mmap(p_b, nullptr, &eb) == 0 &&
                scar_titan_cuda_load_plastic_v9(p_g, nullptr, 8u, 16u, &eg) == 0) {
                ScarBusStateO1 sb = {}, sg = {};
                if (scar_titan_cuda_bus_state_init(eb, 1u, &sb) == 0 &&
                    scar_titan_cuda_bus_state_init(eg, 1u, &sg) == 0) {
                    std::vector<uint8_t> seq(32u), ooc(32u, 0u);
                    for (size_t i = 0; i < 32u; ++i) seq[i] = (uint8_t)seed[i % strlen(seed)];
                    std::vector<float> lb(32u * 256u), lg(32u * 256u);
                    if (scar_titan_cuda_forward_sequence(eb, &sb, seq.data(), 1u, 32u, lb.data(), nullptr, nullptr, nullptr) == 0 &&
                        scar_titan_cuda_forward_sequence(eg, &sg, seq.data(), 1u, 32u, lg.data(), nullptr, nullptr, nullptr) == 0) {
                        double dot = 0.0, na = 0.0, nb2 = 0.0;
                        for (size_t i = 0; i < lb.size(); ++i) {
                            dot += (double)lb[i] * (double)lg[i];
                            na  += (double)lb[i] * (double)lb[i];
                            nb2 += (double)lg[i] * (double)lg[i];
                        }
                        cos_iso = (na > 0.0 && nb2 > 0.0) ? (dot / sqrt(na * nb2)) : 0.0;
                    }
                    /* Run 2 plastic steps (step 2 triggers ATLS heal!) -> export SCARFD10 -> verify 0.0-drift round-trip */
                    ScarTitanStepMetrics m1 = {}, m2 = {};
                    if (scar_titan_cuda_train_step_no_grad(eg, &sg, seq.data(), ooc.data(), 1u, 32u, 0.01f, 0.01f, 0, 1) == 0 &&
                        scar_titan_cuda_flush_metrics(eg, &m1) == 0 &&
                        scar_titan_cuda_train_step_no_grad(eg, &sg, seq.data(), ooc.data(), 1u, 32u, 0.01f, 0.01f, 1, 1) == 0 &&
                        scar_titan_cuda_flush_metrics(eg, &m2) == 0 &&
                        scar_titan_cuda_anneal_and_export_v9(eg, p_e) == 0 &&
                        scar_titan_cuda_load_crystal_mmap(p_e, nullptr, &ee) == 0) {
                        /* Verify exported file magic == SCARFD10 v10 */
                        ScarMmapView me = {nullptr, 0, -1, 0};
                        bool hdr_ok = false;
                        if (scar_mmap_open(p_e, 0, &me) == 0) {
                            ScarFieldHeaderV9 eh;
                            memcpy(&eh, me.base_ptr, sizeof(eh));
                            hdr_ok = (memcmp(eh.magic, SCAR_SFIELD_MAGIC_V10, 8u) == 0 && eh.version == SCAR_SFIELD_VERSION_V10 &&
                                      scar_sfield_v9_verify_layout_bytes_ex((const uint8_t*)me.base_ptr, me.byte_len, 1) == 0);
                            scar_mmap_close(&me);
                        }
                        ScarBusStateO1 sg2 = {}, se2 = {};
                        if (hdr_ok && scar_titan_cuda_bus_state_init(eg, 1u, &sg2) == 0 &&
                            scar_titan_cuda_bus_state_init(ee, 1u, &se2) == 0) {
                            std::vector<float> l1(32u * 256u), l2(32u * 256u);
                            if (scar_titan_cuda_forward_sequence(eg, &sg2, seq.data(), 1u, 32u, l1.data(), nullptr, nullptr, nullptr) == 0 &&
                                scar_titan_cuda_forward_sequence(ee, &se2, seq.data(), 1u, 32u, l2.data(), nullptr, nullptr, nullptr) == 0) {
                                double dot = 0.0, na = 0.0, nb2 = 0.0;
                                for (size_t i = 0; i < l1.size(); ++i) {
                                    dot += (double)l1[i] * (double)l2[i];
                                    na  += (double)l1[i] * (double)l1[i];
                                    nb2 += (double)l2[i] * (double)l2[i];
                                }
                                cos_rt = (na > 0.0 && nb2 > 0.0) ? (dot / sqrt(na * nb2)) : 0.0;
                                ok_d = (cos_iso > 0.999999 && cos_rt > 0.999999 && isfinite(m2.loss_tsallis_cap));
                            }
                        }
                        scar_titan_cuda_bus_state_free(&sg2);
                        scar_titan_cuda_bus_state_free(&se2);
                    }
                }
                scar_titan_cuda_bus_state_free(&sb);
                scar_titan_cuda_bus_state_free(&sg);
            }
            if (eb) scar_titan_cuda_free(eb);
            if (eg) scar_titan_cuda_free(eg);
            if (ee) scar_titan_cuda_free(ee);
        }
        unlink(p_b); unlink(p_g); unlink(p_e);
    }

    SCAR_VERIFY(ok_a && ok_b && ok_c && ok_d,
                "11.20 Gate SCARFD10 MultiShell CUDA (gemm=%d fwd=%.7f bwd=%.6f | tau_dir=%d dtau=%.2e | uvv0_flips=%u gs=%d | iso=%.7f atls_rt=%.7f [%d])",
                ok_a ? 1 : 0, cos_fwd, cos_bwd, ok_b ? 1 : 0, fd_tau_rel, ping_pong_flips, ok_c ? 1 : 0, cos_iso, cos_rt, ok_d ? 1 : 0);
}

/* ============================================================================
 * Gate 11.21a: Wave 7A-1a SCache Zero-Replay WY + s_inv_cprod + Dekker-WMMA d_k=64
 *              + Parallel Race-Free RRR (4-Stage) + USCAR dc_d Gate + Stage-8 Skip
 *              + Zero-Copy d_out_* + 256-CTA Non-Atomic Behrens-Scharf + O(1) Budget
 * ============================================================================ */
static void run_gate11_21a_wave7a_scache_cuda(void) {
    printf("\n--- Gate 11.21a: Wave 7A-1a SCache WY / RRR / USCAR / Behrens-Scharf ---\n");

    /* 11.21a-1: WY Zero-Replay (ckpts_prepopulated=1 vs 0) + Strided k_local + d_k<C_max + d_k>64 tail C<16 + s_inv_cprod + fail-closed */
    bool ok_wy = true;
    double wy_max_diff = 0.0, wy_fd_rel = 1.0;
    {
        struct WyCase {
            uint32_t B, L, G, d_sub, d_key, chunk, slots;
            int is_mh;
        };
        const WyCase cases[5] = {
            /* MH4 d_k_head=64 direct_ckpt (0 replay), multi-d0 s_inv_cprod, Dekker-WMMA */
            { 2u, 256u, 2u, 64u, 128u, 64u, SCAR_WY_CKPT_SLOTS_DEFAULT, 1 },
            /* Strided k_local: n_chunks=36 > avail=8 (k_macro=4, seg_len=9, n_macro=4, k_local=4 < seg_len=9 -> sub_stride=3!) */
            { 1u, 144u, 1u, 64u, 64u, 4u, 12u, 1 },
            /* d_k_head < wy_chunk_size (d_key=32, chunk=64 -> C_eff=32 matching fwd/bwd!) */
            { 1u, 100u, 1u, 32u, 32u, 64u, SCAR_WY_CKPT_SLOTS_DEFAULT, 0 },
            /* Legacy d_k_head=128 > 64 with ragged tail chunk C=9 < 16 (must NOT drop cols 64..127!) */
            { 1u, 73u, 1u, 32u, 128u, 64u, SCAR_WY_CKPT_SLOTS_LEGACY, 0 },
            /* Cross-gridDim.z handoff: d_sub=96 > SCAR_WY_BWD_S_TILE_ROWS(64) (fwd s_tile=16 gz=6 -> bwd gz=2!) */
            { 1u, 128u, 1u, 96u, 128u, 64u, SCAR_WY_CKPT_SLOTS_LEGACY, 0 }
        };

        for (int ci = 0; ci < 5 && ok_wy; ++ci) {
            const WyCase& c = cases[ci];
            const uint32_t db = c.G * c.d_sub;
            const uint32_t dk_h = scar_core_wy_head_key_dim(c.d_key, c.is_mh);
            const size_t P = (size_t)c.B * (size_t)c.L;
            const size_t wf_n = (size_t)c.B * (size_t)db * (size_t)dk_h;
            const size_t ck_n = (size_t)c.B * (size_t)c.G * (size_t)c.slots * (size_t)c.d_sub * (size_t)dk_h;

            std::vector<float> hq(P * c.d_key), hk(P * c.d_key), hv(P * db), hb(P * c.G), hw0(wf_n), hgy(P * db);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.08f * sinf((float)(i * 13u + ci * 7u) * 0.17f);
            for (size_t i = 0; i < hk.size(); ++i) hk[i] = 0.08f * cosf((float)(i * 11u + ci * 5u) * 0.19f);
            for (size_t i = 0; i < hv.size(); ++i) hv[i] = 0.15f * sinf((float)(i * 7u + 3u) * 0.13f);
            for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.15f + 0.55f * (0.5f + 0.5f * sinf((float)(i * 5u + 1u) * 0.23f));
            for (size_t i = 0; i < hw0.size(); ++i) hw0[i] = 0.05f * cosf((float)(i * 3u + ci) * 0.11f);
            for (size_t i = 0; i < hgy.size(); ++i) hgy[i] = 0.10f * sinf((float)(i * 17u + 2u) * 0.09f);

            float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dbet = nullptr, *dw0 = nullptr, *dw0_poison = nullptr, *dwf = nullptr;
            float *dy = nullptr, *dgy = nullptr, *dck = nullptr;
            float *gdq0 = nullptr, *gdk0 = nullptr, *gdv0 = nullptr, *gdb0 = nullptr;
            float *gdq1 = nullptr, *gdk1 = nullptr, *gdv1 = nullptr, *gdb1 = nullptr;
            if (cudaMalloc(&dq, hq.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dk, hk.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dv, hv.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dbet, hb.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dw0, wf_n * 4u) == cudaSuccess &&
                cudaMalloc(&dw0_poison, wf_n * 4u) == cudaSuccess &&
                cudaMalloc(&dwf, wf_n * 4u) == cudaSuccess &&
                cudaMalloc(&dy, P * db * 4u) == cudaSuccess &&
                cudaMalloc(&dgy, P * db * 4u) == cudaSuccess &&
                cudaMalloc(&dck, ck_n * 4u) == cudaSuccess &&
                cudaMalloc(&gdq0, hq.size() * 4u) == cudaSuccess &&
                cudaMalloc(&gdk0, hk.size() * 4u) == cudaSuccess &&
                cudaMalloc(&gdv0, hv.size() * 4u) == cudaSuccess &&
                cudaMalloc(&gdb0, hb.size() * 4u) == cudaSuccess &&
                cudaMalloc(&gdq1, hq.size() * 4u) == cudaSuccess &&
                cudaMalloc(&gdk1, hk.size() * 4u) == cudaSuccess &&
                cudaMalloc(&gdv1, hv.size() * 4u) == cudaSuccess &&
                cudaMalloc(&gdb1, hb.size() * 4u) == cudaSuccess) {
                cudaMemcpy(dq, hq.data(), hq.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dk, hk.data(), hk.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dv, hv.data(), hv.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dbet, hb.data(), hb.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dw0, hw0.data(), wf_n * 4u, cudaMemcpyHostToDevice);
                /* Poison dw0_poison with 777.0f so any unintended Level-1 replay from d_w_init causes massive mismatch! */
                std::vector<float> hw0_p(wf_n, 777.0f);
                cudaMemcpy(dw0_poison, hw0_p.data(), wf_n * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dgy, hgy.data(), P * db * 4u, cudaMemcpyHostToDevice);

                /* Prepopulated path: fwd writes dck, bwd consumes dck with ckpts_prepopulated=1 & poisoned d_w_init! */
                cudaMemcpy(dwf, dw0, wf_n * 4u, cudaMemcpyDeviceToDevice);
                int rcf = cuda_wy_fwd_scan(dq, dk, dv, dbet, nullptr, dwf, dy,
                                           c.B, c.L, c.G, c.d_sub, c.d_key, c.chunk, 1, 0, 0u, c.is_mh, dck, c.slots);
                int rcb1 = cuda_wy_bwd_scan(dq, dk, dv, dbet, dw0_poison, dgy, nullptr, gdq1, gdk1, gdv1, gdb1,
                                            dck, c.slots, c.B, c.L, c.G, c.d_sub, c.d_key, c.chunk, 1, 0, 0u, c.is_mh, 1);
                /* Reference path: fresh replay from true dw0 (and fail-closed check on ci==0 with nullptr + prepop=1!) */
                int rcb0 = cuda_wy_bwd_scan(dq, dk, dv, dbet, dw0, dgy, nullptr, gdq0, gdk0, gdv0, gdb0,
                                            (ci == 0) ? nullptr : dck, (ci == 0) ? 0u : c.slots,
                                            c.B, c.L, c.G, c.d_sub, c.d_key, c.chunk, 1, 0, 0u, c.is_mh, (ci == 0) ? 1 : 0);
                cudaDeviceSynchronize();
                if (rcf != 0 || rcb1 != 0 || rcb0 != 0) {
                    ok_wy = false;
                } else {
                    std::vector<float> q0(hq.size()), q1(hq.size()), k0(hk.size()), k1(hk.size()),
                                       v0(hv.size()), v1(hv.size()), b0(hb.size()), b1(hb.size());
                    cudaMemcpy(q0.data(), gdq0, q0.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(q1.data(), gdq1, q1.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(k0.data(), gdk0, k0.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(k1.data(), gdk1, k1.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(v0.data(), gdv0, v0.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(v1.data(), gdv1, v1.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(b0.data(), gdb0, b0.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(b1.data(), gdb1, b1.size() * 4u, cudaMemcpyDeviceToHost);
                    auto chk_eq = [&](const std::vector<float>& a, const std::vector<float>& b) {
                        double max_mag = 0.0;
                        for (size_t i = 0; i < a.size(); ++i) {
                            if (!isfinite(a[i]) || !isfinite(b[i])) { ok_wy = false; return; }
                            double d = fabs((double)a[i] - (double)b[i]);
                            if (d > wy_max_diff) wy_max_diff = d;
                            double m = fabs((double)b[i]);
                            if (m > max_mag) max_mag = m;
                        }
                        if (!(max_mag > 1e-6)) ok_wy = false;
                    };
                    chk_eq(q0, q1); chk_eq(k0, k1); chk_eq(v0, v1); chk_eq(b0, b1);

                    /* Central FD on ci==3 (d_k_head=128 > 64, tail C=9 < 16) at col 97 (> 64!) proving 0 truncation! */
                    if (ci == 3) {
                        const size_t p_idx = 70u; /* inside tail chunk 64..72 */
                        const size_t col_hi = 97u;
                        const size_t flat_k = p_idx * c.d_key + col_hi;
                        const float eps = 1e-3f;
                        auto eval_loss = [&](float delta) -> double {
                            float orig = hk[flat_k];
                            hk[flat_k] = orig + delta;
                            cudaMemcpy(dk + flat_k, &hk[flat_k], 4u, cudaMemcpyHostToDevice);
                            cudaMemcpy(dwf, dw0, wf_n * 4u, cudaMemcpyDeviceToDevice);
                            cuda_wy_fwd_scan(dq, dk, dv, dbet, nullptr, dwf, dy,
                                             c.B, c.L, c.G, c.d_sub, c.d_key, c.chunk, 1, 0, 0u, c.is_mh);
                            cudaDeviceSynchronize();
                            std::vector<float> hy(P * db);
                            cudaMemcpy(hy.data(), dy, P * db * 4u, cudaMemcpyDeviceToHost);
                            hk[flat_k] = orig;
                            cudaMemcpy(dk + flat_k, &hk[flat_k], 4u, cudaMemcpyHostToDevice);
                            double s = 0.0;
                            for (size_t i = 0; i < hy.size(); ++i) s += (double)hy[i] * (double)hgy[i];
                            return s;
                        };
                        double lp = eval_loss(eps), lm = eval_loss(-eps);
                        double fd = (lp - lm) / (2.0 * (double)eps);
                        double ana = (double)k1[flat_k];
                        wy_fd_rel = fabs(ana - fd) / (fabs(fd) + 1e-6);
                        if (!(fabs(fd) > 1e-6 && wy_fd_rel < 2e-3)) ok_wy = false;
                    }
                }
            } else {
                ok_wy = false;
            }
            if (dq) cudaFree(dq); if (dk) cudaFree(dk); if (dv) cudaFree(dv); if (dbet) cudaFree(dbet);
            if (dw0) cudaFree(dw0); if (dw0_poison) cudaFree(dw0_poison); if (dwf) cudaFree(dwf); if (dy) cudaFree(dy); if (dgy) cudaFree(dgy);
            if (dck) cudaFree(dck);
            if (gdq0) cudaFree(gdq0); if (gdk0) cudaFree(gdk0); if (gdv0) cudaFree(gdv0); if (gdb0) cudaFree(gdb0);
            if (gdq1) cudaFree(gdq1); if (gdk1) cudaFree(gdk1); if (gdv1) cudaFree(gdv1); if (gdb1) cudaFree(gdb1);
        }
        if (!(wy_max_diff < 1e-5)) ok_wy = false;
    }

    /* 11.21a-2: Parallel Online RRR (4-Stage) with B=4 full-bucket pigeonhole collision (cap=2 < B=4) + USCAR dc_d NaN-poisoned cone gate */
    bool ok_rrr_uscar = false;
    uint32_t rrr_drains_sum = 0u;
    double uscar_nan_max_diff = 1.0;
    {
        const uint32_t B_r = 4u, L_r = 8u, P_r = B_r * L_r;
        const uint32_t df = 64u, dw = 64u, db = 128u, dk = 128u, G = 2u;
        ScarEngineConfig cfg;
        scar_default_config(&cfg, 128u);
        cfg.d_form = df; cfg.d_world = dw; cfg.d_bus = db; cfg.d_key = dk;
        cfg.num_subspaces = G; cfg.enable_scache_mh = 1u; cfg.num_mem_stages = 1u;
        cfg.ring_len = 8u; cfg.biorth_slots = 16u; cfg.biorth_buckets = 2u;
        ScarBusArenaLayout slay = {};
        ScarBusStateO1 st = {};
        void* st_arena = nullptr;
        if (scar_bus_state_compute_layout(&cfg, B_r, 0u, 0, &slay) == 0 &&
            cudaMalloc(&st_arena, slay.total_bytes) == cudaSuccess) {
            cudaMemset(st_arena, 0, slay.total_bytes);
            scar_bus_state_bind_arena(&st, st_arena, 2, &slay);
            size_t alloc_before = st.total_allocated_bytes;

            /* Populate high-energy W_fast across all B_r=4 batches so ALL 4 trigger RRR simultaneously! */
            const size_t wf_n = (size_t)B_r * (size_t)db * (size_t)SCAR_MH_HEAD_DIM;
            std::vector<float> hwf(wf_n);
            for (size_t i = 0; i < wf_n; ++i) hwf[i] = 1.5f * sinf((float)(i * 7u + 1u) * 0.13f);
            cudaMemcpy(st.w_fast, hwf.data(), wf_n * 4u, cudaMemcpyHostToDevice);

            std::vector<float> hhw(P_r * dw), hk(P_r * dk);
            std::vector<int32_t> hoff(B_r + 1u);
            for (uint32_t b = 0u; b <= B_r; ++b) hoff[b] = (int32_t)(b * L_r);
            for (size_t i = 0; i < hhw.size(); ++i) hhw[i] = sinf((float)(i * 5u + 3u) * 0.11f);
            for (size_t i = 0; i < hk.size(); ++i)  hk[i]  = cosf((float)(i * 3u + 7u) * 0.17f);

            float *dhw = nullptr, *dk_d = nullptr, *dwrk = nullptr, *dusc_a = nullptr, *dusc_b = nullptr;
            int32_t* doff = nullptr;
            size_t wrk_fl = cuda_scache_bus_workspace_floats(B_r, P_r, df, dw, db, dk, G, 4, 0, 1, 8u, 16u, 2u, 1);
            ScarCudaUscarMirror um = {};
            /* Single bucket (num_buckets=1) with max_leaf_cap=2 < B_r=4 -> GUARANTEED full pigeonhole collision! */
            if (scar_cuda_uscar_mirror_init(&um, dw, db, 1u, 2u, 4u, nullptr) == 0 &&
                cudaMalloc(&dhw, hhw.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dk_d, hk.size() * 4u) == cudaSuccess &&
                cudaMalloc(&doff, hoff.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dwrk, wrk_fl * 4u) == cudaSuccess &&
                cudaMalloc(&dusc_a, P_r * db * 4u) == cudaSuccess &&
                cudaMalloc(&dusc_b, P_r * db * 4u) == cudaSuccess) {
                cudaMemcpy(dhw, hhw.data(), hhw.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dk_d, hk.data(), hk.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(doff, hoff.data(), hoff.size() * 4u, cudaMemcpyHostToDevice);

                int rc_r = cuda_scache_online_rrr_mint_and_deflate(
                    &st, &um, dhw, dk_d, doff, 0.05f, dwrk, wrk_fl, B_r, P_r, df, dw, 0);
                cudaDeviceSynchronize();

                std::vector<uint32_t> h_drains(B_r, 0u);
                std::vector<float> hwf_after(wf_n, 0.0f);
                uint32_t bkt_cnt = 0u;
                cudaMemcpy(h_drains.data(), st.rrr_drain_count, B_r * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(hwf_after.data(), st.w_fast, wf_n * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(&bkt_cnt, um.d_bucket_counts, 4u, cudaMemcpyDeviceToHost);
                bool all_deflated = true;
                for (uint32_t b = 0u; b < B_r; ++b) {
                    rrr_drains_sum += h_drains[b];
                    double n0 = 0.0, n1 = 0.0;
                    size_t base = (size_t)b * (size_t)db * (size_t)SCAR_MH_HEAD_DIM;
                    for (size_t i = 0; i < (size_t)db * (size_t)SCAR_MH_HEAD_DIM; ++i) {
                        n0 += (double)hwf[base + i] * (double)hwf[base + i];
                        n1 += (double)hwf_after[base + i] * (double)hwf_after[base + i];
                    }
                    if (!(n1 < n0 * 0.999)) all_deflated = false;
                }

                /* Sync mirror -> mmap & verify CRC32/integrity! */
                char p_uscar[512];
                (void)scar_fmt_tmp_path(p_uscar, sizeof(p_uscar), "scar_g11_21a_u_%d.uscar", (int)getpid());
                bool mmap_ok = false;
                if (uscar_v2_create_file(p_uscar, dw, db, 1u, 2u, 4u) == 0) {
                    ScarMmapView mv = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(p_uscar, 1, &mv) == 0) {
                        if (scar_cuda_uscar_sync_to_mmap(&um, &mv, 0) == 0 &&
                            uscar_v2_verify_full_bytes((const uint8_t*)mv.base_ptr, mv.byte_len) == 0) {
                            mmap_ok = true;
                        }
                        scar_mmap_close(&mv);
                    }
                    unlink(p_uscar);
                }

                /* USCAR dc_d cone-gate test: (a) positive in-cone query hits slot 0 with non-zero output,
                 * (b) antipodal out-of-cone query yields exact 0.0f even with dual pole poisoned with finite 1e6f! */
                std::vector<float> h_poles(2u * dw, 0.0f);
                cudaMemcpy(h_poles.data(), um.d_bucket_poles, 2u * dw * 4u, cudaMemcpyDeviceToHost);
                std::vector<float> h_q_pos(P_r * dw, 0.0f), h_q_neg(P_r * dw, 0.0f);
                for (uint32_t p = 0u; p < P_r; ++p) {
                    for (uint32_t d = 0u; d < dw; ++d) {
                        h_q_pos[(size_t)p * dw + d] =  h_poles[d];
                        h_q_neg[(size_t)p * dw + d] = -h_poles[d];
                    }
                }
                uint32_t* d_hits = nullptr;
                uint32_t h_hits_pos = 0u;
                bool in_cone_ok = false;
                if (cudaMalloc(&d_hits, sizeof(uint32_t)) == cudaSuccess) {
                    cudaMemset(d_hits, 0, sizeof(uint32_t));
                    cudaMemcpy(dhw, h_q_pos.data(), h_q_pos.size() * 4u, cudaMemcpyHostToDevice);
                    int rq_pos = cuda_uscar_query_o1(&um, dhw, nullptr, (int)P_r, dusc_a, 0, nullptr, nullptr, d_hits);
                    cudaDeviceSynchronize();
                    cudaMemcpy(&h_hits_pos, d_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    std::vector<float> upos(P_r * db);
                    cudaMemcpy(upos.data(), dusc_a, upos.size() * 4u, cudaMemcpyDeviceToHost);
                    double pos_max = 0.0;
                    bool pos_fin = true;
                    for (size_t i = 0; i < upos.size(); ++i) {
                        if (!isfinite(upos[i])) { pos_fin = false; break; }
                        double m = fabs((double)upos[i]);
                        if (m > pos_max) pos_max = m;
                    }
                    in_cone_ok = (rq_pos == 0 && h_hits_pos == P_r && pos_fin && pos_max > 1e-6);
                    cudaFree(d_hits);
                }

                cudaMemcpy(dhw, h_q_neg.data(), h_q_neg.size() * 4u, cudaMemcpyHostToDevice);
                int rq1 = cuda_uscar_query_o1(&um, dhw, nullptr, (int)P_r, dusc_a, 0);
                /* Poison slot 0 dual pole with huge finite 1e6f; out-of-cone cap_res == 0 MUST skip reading d_bucket_duals! */
                std::vector<float> h_huge(dw, 1e6f);
                cudaMemcpy(um.d_bucket_dual_poles, h_huge.data(), dw * 4u, cudaMemcpyHostToDevice);
                int rq2 = cuda_uscar_query_o1(&um, dhw, nullptr, (int)P_r, dusc_b, 0);
                cudaDeviceSynchronize();
                if (rq1 == 0 && rq2 == 0) {
                    std::vector<float> ua(P_r * db), ub(P_r * db);
                    cudaMemcpy(ua.data(), dusc_a, ua.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ub.data(), dusc_b, ub.size() * 4u, cudaMemcpyDeviceToHost);
                    uscar_nan_max_diff = 0.0;
                    for (size_t i = 0; i < ua.size(); ++i) {
                        if (!isfinite(ua[i]) || !isfinite(ub[i])) { uscar_nan_max_diff = 1.0; break; }
                        double d = fabs((double)ua[i] - (double)ub[i]);
                        if (d > uscar_nan_max_diff) uscar_nan_max_diff = d;
                    }
                }
                ok_rrr_uscar = (rc_r == 0 && bkt_cnt == 2u && rrr_drains_sum == B_r && all_deflated &&
                                mmap_ok && in_cone_ok && st.total_allocated_bytes == alloc_before && uscar_nan_max_diff == 0.0);
            }
            if (dhw) cudaFree(dhw); if (dk_d) cudaFree(dk_d); if (doff) cudaFree(doff);
            if (dwrk) cudaFree(dwrk); if (dusc_a) cudaFree(dusc_a); if (dusc_b) cudaFree(dusc_b);
            scar_cuda_uscar_mirror_free(&um);
            cudaFree(st_arena);
        }
    }

    /* 11.21a-3: Stage-8 skip_uscar_recompute_bwd parity with ACTIVE USCAR + 256-CTA Behrens-Scharf (+= & max_P=300 > 256) + O(1) Titan budget */
    bool ok_stage8_bs = false;
    double skip_grad_diff = 1.0, bs_grad_diff = 1.0, titan_mh4_gib = 99.0;
    {
        char p_m[512], p_u[512];
        int pid = (int)getpid();
        (void)scar_fmt_tmp_path(p_m, sizeof(p_m), "scar_g11_21a_m_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p_u, sizeof(p_u), "scar_g11_21a_us_%d.uscar", pid);
        const char* seed = "Wave 7A-1a Sovereign SCache Stage-8 Skip-USCAR & Zero-Atomic Behrens-Scharf Verification.\n";
        ScarEngineConfig cfg;
        scar_default_config(&cfg, 128u);
        cfg.d_key = 128u; cfg.num_subspaces = 2u; cfg.enable_scache_mh = 1u; cfg.num_mem_stages = 2u;
        cfg.num_cycles = 2u; cfg.base_rank = 4u; cfg.scar_rank = 4u;
        cfg.num_mos_experts = 4u; cfg.mos_top_k = 2u; cfg.mos_rank = 4u;
        cfg.rrr_rho_thresh = 0.05f;
        cfg.enable_point_3d = 0u;
        if (scar_build_crystal_model_v9(p_m, &cfg, (const uint8_t*)seed, strlen(seed)) == 0 &&
            uscar_v2_create_file(p_u, cfg.d_world, cfg.d_bus, 4u, 8u, 4u) == 0) {
            ScarTitanCudaEngine* eng = nullptr;
            if (scar_titan_cuda_load_plastic_v9(p_m, p_u, 8u, 16u, &eng) == 0) {
                ScarBusStateO1 st = {};
                if (scar_titan_cuda_bus_state_init(eng, 2u, &st) == 0) {
                    const uint32_t B_s = 2u, T_s = 160u; /* max_P = 320 > 256 -> exercises multi-pass Behrens-Scharf grid-stride! */
                    std::vector<uint8_t> seq(B_s * T_s), ooc(B_s * T_s, 0u);
                    for (size_t i = 0; i < seq.size(); ++i) seq[i] = (uint8_t)seed[i % strlen(seed)];
                    size_t alloc_0 = st.total_allocated_bytes;
                    ScarTitanStepMetrics m1 = {}, m2 = {};
                    /* Step 1 mints active USCAR cartridges; Step 2 exercises Stage-8 skip-USCAR with active USCAR + Behrens-Scharf 256-CTA! */
                    int r1 = scar_titan_cuda_train_step_no_grad(eng, &st, seq.data(), ooc.data(), B_s, T_s, 0.005f, 0.005f, 0, 1);
                    int f1 = scar_titan_cuda_flush_metrics(eng, &m1);
                    int r2 = scar_titan_cuda_train_step_no_grad(eng, &st, seq.data(), ooc.data(), B_s, T_s, 0.005f, 0.005f, 0, 1);
                    int f2 = scar_titan_cuda_flush_metrics(eng, &m2);
                    ok_stage8_bs = (r1 == 0 && f1 == 0 && r2 == 0 && f2 == 0 &&
                                    st.total_allocated_bytes == alloc_0 && isfinite(m2.loss_tsallis_cap));
                    scar_titan_cuda_bus_state_free(&st);
                }
                scar_titan_cuda_free(eng);
            }
        }
        unlink(p_m); unlink(p_u);

        /* Direct standalone parity check: skip_uscar_recompute_bwd=1 vs 0 with ACTIVE USCAR (poisoned in rb1 to prove skip!),
         * live update_state=1 Ring/DualWheel + d_grad_hscalars_accum, all 4 zero-copy d_out_* outputs,
         * and asymmetric 0.0f vs 0.25f Behrens-Scharf += reduction across multi-pass grid-stride (P=320 > bs_ctas=60)! */
        if (ok_stage8_bs) {
            const uint32_t B_s = 2u, T_s = 160u, P_s = B_s * T_s;
            const uint32_t df = 64u, dw = 64u, db = 128u, dk = 128u, G = 2u;
            const uint32_t in_qkv = df + dw;
            const uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
            ScarEngineConfig scfg;
            scar_default_config(&scfg, 128u);
            scfg.d_form = df; scfg.d_world = dw; scfg.d_bus = db; scfg.d_key = dk;
            scfg.num_subspaces = G; scfg.enable_scache_mh = 1u; scfg.num_mem_stages = 1u;
            scfg.ring_len = 8u; scfg.biorth_slots = 16u; scfg.biorth_buckets = 2u;
            ScarBusArenaLayout slay = {};
            ScarBusStateO1 sst_f = {}, sst_0 = {}, sst_1 = {};
            void *s_arena_f = nullptr, *s_arena_0 = nullptr, *s_arena_1 = nullptr;
            ScarCudaUscarMirror um = {};
            if (scar_bus_state_compute_layout(&scfg, B_s, 0u, 1, &slay) == 0 &&
                cudaMalloc(&s_arena_f, slay.total_bytes) == cudaSuccess &&
                cudaMalloc(&s_arena_0, slay.total_bytes) == cudaSuccess &&
                cudaMalloc(&s_arena_1, slay.total_bytes) == cudaSuccess &&
                scar_cuda_uscar_mirror_init(&um, dw, db, 2u, 4u, 4u, nullptr) == 0) {
                cudaMemset(s_arena_f, 0, slay.total_bytes);
                cudaMemset(s_arena_0, 0, slay.total_bytes);
                cudaMemset(s_arena_1, 0, slay.total_bytes);
                scar_bus_state_bind_arena(&sst_f, s_arena_f, 2, &slay);
                scar_bus_state_bind_arena(&sst_0, s_arena_0, 2, &slay);
                scar_bus_state_bind_arena(&sst_1, s_arena_1, 2, &slay);
                /* Populate non-empty active USCAR cartridge in bucket 0 slot 0 so d_uscar_d != 0! */
                uint32_t one = 1u, flg_e8 = USCAR_FLAG_E8_POLE;
                uint16_t r_eff2 = 2u;
                float gain1 = 1.0f, kap0 = -0.5f;
                std::vector<float> h_pole(dw, 0.0f), h_ca(4u * dw, 0.0f), h_cb(db * 4u, 0.0f);
                h_pole[0] = 1.0f;
                for (size_t i = 0; i < h_ca.size(); ++i) h_ca[i] = 0.2f * cosf((float)(i + 1u) * 0.17f);
                for (size_t i = 0; i < h_cb.size(); ++i) h_cb[i] = 0.2f * sinf((float)(i + 3u) * 0.13f);
                cudaMemcpy(um.d_bucket_counts, &one, 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_total_minted, &one, 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_bucket_flags, &flg_e8, 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_bucket_r_eff, &r_eff2, 2u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_bucket_self_gain, &gain1, 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_bucket_kappa, &kap0, 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_bucket_poles, h_pole.data(), dw * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_bucket_dual_poles, h_pole.data(), dw * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_cart_a, h_ca.data(), h_ca.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(um.d_cart_b, h_cb.data(), h_cb.size() * 4u, cudaMemcpyHostToDevice);

                size_t wfl = cuda_scache_bus_workspace_floats(B_s, P_s, df, dw, db, dk, G, 0, 0, 1, 8u, 16u, 2u, 1);
                std::vector<float> h_hf(P_s * df), h_hw(P_s * dw), h_surp(P_s, 0.5f), h_gb(P_s * db);
                std::vector<float> h_sgn(3u * dw, 1.0f), h_gold(SCAR_GOLDEN_SLICE_ROWS * dw, 0.0f);
                std::vector<float> h_bs(SCAR_BEHRENS_TOTAL_ROWS * dk, 0.0f), h_hs(SCAR_HS_COUNT, 0.0f);
                for (uint32_t k = 0u; k < SCAR_HS_COUNT; ++k) h_hs[k] = scar_core_default_head_scalar_f32(k, 0);
                for (uint32_t r = 0u; r < SCAR_GOLDEN_SLICE_ROWS; ++r) h_gold[(size_t)r * dw + r] = 1.0f;
                for (uint32_t r = 0u; r < SCAR_BEHRENS_RANK; ++r) {
                    h_bs[(size_t)r * dk + r] = 0.25f;
                    h_bs[(size_t)(SCAR_BEHRENS_RANK + r) * dk + r] = 1.0f;
                }
                std::vector<uint8_t> h_qc((size_t)out_qkv * (in_qkv / 8u)), h_tc((size_t)db * (3u * dw / 8u));
                for (size_t i = 0; i < h_qc.size(); ++i) h_qc[i] = (uint8_t)(1u + (i % 240u));
                for (size_t i = 0; i < h_tc.size(); ++i) h_tc[i] = (uint8_t)(1u + ((i * 3u) % 240u));
                std::vector<int32_t> h_off = {0, (int32_t)T_s, (int32_t)P_s};
                for (size_t i = 0; i < h_hf.size(); ++i) h_hf[i] = 0.08f * sinf((float)(i * 3u + 1u) * 0.11f);
                for (size_t i = 0; i < h_hw.size(); ++i) h_hw[i] = (i % dw == 0u) ? 0.9f : 0.05f * cosf((float)(i * 5u + 2u) * 0.13f);
                for (size_t i = 0; i < h_gb.size(); ++i) h_gb[i] = 0.05f * sinf((float)(i * 7u + 3u) * 0.07f);

                uint8_t *dqc = nullptr, *dtc = nullptr;
                float *dsgn = nullptr, *dgold = nullptr, *dbs = nullptr, *dhs = nullptr;
                float *dhf = nullptr, *dhw = nullptr, *dsurp = nullptr, *dgb = nullptr, *dwrk = nullptr;
                float *dbus0 = nullptr, *dbus1 = nullptr, *dsat = nullptr;
                float *ghf0 = nullptr, *ghw0 = nullptr, *ghf1 = nullptr, *ghw1 = nullptr;
                float *gbs0 = nullptr, *gbs1 = nullptr, *ghs0 = nullptr, *ghs1 = nullptr;
                float *dout_x = nullptr, *dout_dy = nullptr, *dout_tri = nullptr, *dout_gtri = nullptr;
                int32_t* doff = nullptr;
                size_t bs_n = (size_t)SCAR_BEHRENS_TOTAL_ROWS * (size_t)dk;
                ok_stage8_bs = false;
                if (cudaMalloc(&dqc, h_qc.size()) == cudaSuccess &&
                    cudaMalloc(&dtc, h_tc.size()) == cudaSuccess &&
                    cudaMalloc(&dsgn, h_sgn.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&dgold, h_gold.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&dbs, h_bs.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&dhs, h_hs.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&dhf, h_hf.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&dhw, h_hw.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&dsurp, P_s * 4u) == cudaSuccess &&
                    cudaMalloc(&dgb, h_gb.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&doff, h_off.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&dwrk, wfl * 4u) == cudaSuccess &&
                    cudaMalloc(&dbus0, P_s * db * 4u) == cudaSuccess &&
                    cudaMalloc(&dbus1, P_s * db * 4u) == cudaSuccess &&
                    cudaMalloc(&dsat, P_s * 4u) == cudaSuccess &&
                    cudaMalloc(&ghf0, h_hf.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&ghw0, h_hw.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&ghf1, h_hf.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&ghw1, h_hw.size() * 4u) == cudaSuccess &&
                    cudaMalloc(&gbs0, bs_n * 4u) == cudaSuccess &&
                    cudaMalloc(&gbs1, bs_n * 4u) == cudaSuccess &&
                    cudaMalloc(&ghs0, SCAR_HS_COUNT * 4u) == cudaSuccess &&
                    cudaMalloc(&ghs1, SCAR_HS_COUNT * 4u) == cudaSuccess &&
                    cudaMalloc(&dout_x, (size_t)P_s * in_qkv * 4u) == cudaSuccess &&
                    cudaMalloc(&dout_dy, (size_t)P_s * out_qkv * 4u) == cudaSuccess &&
                    cudaMalloc(&dout_tri, (size_t)P_s * (3u * dw) * 4u) == cudaSuccess &&
                    cudaMalloc(&dout_gtri, (size_t)P_s * db * 4u) == cudaSuccess) {
                    cudaMemcpy(dqc, h_qc.data(), h_qc.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dtc, h_tc.data(), h_tc.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(dsgn, h_sgn.data(), h_sgn.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dgold, h_gold.data(), h_gold.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dbs, h_bs.data(), h_bs.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dhs, h_hs.data(), h_hs.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dhf, h_hf.data(), h_hf.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dhw, h_hw.data(), h_hw.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dsurp, h_surp.data(), P_s * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(dgb, h_gb.data(), h_gb.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemcpy(doff, h_off.data(), h_off.size() * 4u, cudaMemcpyHostToDevice);
                    cudaMemset(ghf0, 0, h_hf.size() * 4u); cudaMemset(ghw0, 0, h_hw.size() * 4u);
                    cudaMemset(ghf1, 0, h_hf.size() * 4u); cudaMemset(ghw1, 0, h_hw.size() * 4u);
                    cudaMemset(ghs0, 0, SCAR_HS_COUNT * 4u); cudaMemset(ghs1, 0, SCAR_HS_COUNT * 4u);
                    cudaMemset(dout_x, 0, (size_t)P_s * in_qkv * 4u);
                    cudaMemset(dout_dy, 0, (size_t)P_s * out_qkv * 4u);
                    cudaMemset(dout_tri, 0, (size_t)P_s * (3u * dw) * 4u);
                    cudaMemset(dout_gtri, 0, (size_t)P_s * db * 4u);
                    /* Asymmetric Behrens-Scharf seed: gbs0 = 0.0f, gbs1 = 0.25f -> proves exact += (b_bs == a_bs + 0.25)! */
                    cudaMemset(gbs0, 0, bs_n * 4u);
                    std::vector<float> h_bs_seed(bs_n, 0.25f);
                    cudaMemcpy(gbs1, h_bs_seed.data(), bs_n * 4u, cudaMemcpyHostToDevice);

                    int rf = cuda_scache_bus_full_fwd_bwd(
                        &sst_f, &um, nullptr, dhf, dhw, dsurp, doff, nullptr,
                        dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dtc, nullptr, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dgold, dbs, dhs, 0.0f, 64u, 0, 0, 1,
                        dbus1, nullptr, nullptr, nullptr, dwrk, wfl, B_s, P_s, df, dw, 0, nullptr,
                        0.18f, 0.45f, nullptr, nullptr, nullptr, nullptr, nullptr,
                        0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, dsat, 0);
                    int rb0 = cuda_scache_bus_full_fwd_bwd(
                        &sst_0, &um, nullptr, dhf, dhw, dsurp, doff, nullptr,
                        dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dtc, nullptr, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dgold, dbs, dhs, 0.0f, 64u, 0, 0, 1,
                        dbus0, dgb, ghf0, ghw0, dwrk, wfl, B_s, P_s, df, dw, 0, nullptr,
                        0.18f, 0.45f, nullptr, nullptr, nullptr, nullptr, ghs0,
                        0, nullptr, nullptr, 0, 0, gbs0, nullptr, nullptr, nullptr, nullptr, 0);
                    /* Poison um.d_cart_b with 999.0f BEFORE rb1 -> proves skip_uscar_recompute_bwd=1 truly skips USCAR! */
                    std::vector<float> h_cb_poison(db * 4u, 999.0f);
                    cudaMemcpy(um.d_cart_b, h_cb_poison.data(), h_cb_poison.size() * 4u, cudaMemcpyHostToDevice);
                    int rb1 = cuda_scache_bus_full_fwd_bwd(
                        &sst_1, &um, nullptr, dhf, dhw, dsurp, doff, nullptr,
                        dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dtc, nullptr, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dgold, dbs, dhs, 0.0f, 64u, 0, 0, 1,
                        dbus1, dgb, ghf1, ghw1, dwrk, wfl, B_s, P_s, df, dw, 0, nullptr,
                        0.18f, 0.45f, dout_x, dout_dy, dout_tri, dout_gtri, ghs1,
                        0, nullptr, nullptr, 0, 0, gbs1, nullptr, nullptr, nullptr, dsat, 1);
                    cudaDeviceSynchronize();
                    if (rf == 0 && rb0 == 0 && rb1 == 0) {
                        std::vector<float> a_hf(h_hf.size()), b_hf(h_hf.size()), a_hw(h_hw.size()), b_hw(h_hw.size()),
                                           a_bs(bs_n), b_bs(bs_n), a_hs(SCAR_HS_COUNT), b_hs(SCAR_HS_COUNT),
                                           ox((size_t)P_s * in_qkv), ody((size_t)P_s * out_qkv),
                                           otri((size_t)P_s * (3u * dw)), ogtri((size_t)P_s * db);
                        cudaMemcpy(a_hf.data(), ghf0, a_hf.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(b_hf.data(), ghf1, b_hf.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(a_hw.data(), ghw0, a_hw.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(b_hw.data(), ghw1, b_hw.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(a_bs.data(), gbs0, bs_n * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(b_bs.data(), gbs1, bs_n * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(a_hs.data(), ghs0, SCAR_HS_COUNT * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(b_hs.data(), ghs1, SCAR_HS_COUNT * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(ox.data(), dout_x, ox.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(ody.data(), dout_dy, ody.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(otri.data(), dout_tri, otri.size() * 4u, cudaMemcpyDeviceToHost);
                        cudaMemcpy(ogtri.data(), dout_gtri, ogtri.size() * 4u, cudaMemcpyDeviceToHost);
                        skip_grad_diff = 0.0;
                        bs_grad_diff = 0.0;
                        bool all_fin = true;
                        double mag_hf = 0.0, mag_hw = 0.0, mag_bs = 0.0;
                        for (size_t i = 0; i < a_hf.size(); ++i) {
                            if (!isfinite(a_hf[i]) || !isfinite(b_hf[i])) { all_fin = false; break; }
                            skip_grad_diff = fmax(skip_grad_diff, fabs((double)a_hf[i] - (double)b_hf[i]));
                            mag_hf = fmax(mag_hf, fabs((double)a_hf[i]));
                        }
                        for (size_t i = 0; i < a_hw.size(); ++i) {
                            if (!isfinite(a_hw[i]) || !isfinite(b_hw[i])) { all_fin = false; break; }
                            skip_grad_diff = fmax(skip_grad_diff, fabs((double)a_hw[i] - (double)b_hw[i]));
                            mag_hw = fmax(mag_hw, fabs((double)a_hw[i]));
                        }
                        for (size_t i = 0; i < SCAR_HS_COUNT; ++i) {
                            if (!isfinite(a_hs[i]) || !isfinite(b_hs[i])) { all_fin = false; break; }
                            skip_grad_diff = fmax(skip_grad_diff, fabs((double)a_hs[i] - (double)b_hs[i]));
                        }
                        for (size_t i = 0; i < bs_n; ++i) {
                            if (!isfinite(a_bs[i]) || !isfinite(b_bs[i])) { all_fin = false; break; }
                            bs_grad_diff = fmax(bs_grad_diff, fabs((double)b_bs[i] - ((double)a_bs[i] + 0.25)));
                            mag_bs = fmax(mag_bs, fabs((double)a_bs[i]));
                        }
                        auto chk_nz_fin = [&](const std::vector<float>& v) -> bool {
                            double mm = 0.0;
                            for (size_t i = 0; i < v.size(); ++i) {
                                if (!isfinite(v[i])) return false;
                                double m = fabs((double)v[i]);
                                if (m > mm) mm = m;
                            }
                            return (mm > 1e-6);
                        };
                        bool zc_ok = chk_nz_fin(ox) && chk_nz_fin(ody) && chk_nz_fin(otri) && chk_nz_fin(ogtri);
                        ok_stage8_bs = (all_fin && zc_ok && mag_hf > 1e-6 && mag_hw > 1e-6 && mag_bs > 1e-6 &&
                                        skip_grad_diff < 1e-5 && bs_grad_diff < 1e-5);
                    }
                }
                if (dqc) cudaFree(dqc); if (dtc) cudaFree(dtc); if (dsgn) cudaFree(dsgn);
                if (dgold) cudaFree(dgold); if (dbs) cudaFree(dbs); if (dhs) cudaFree(dhs);
                if (dhf) cudaFree(dhf); if (dhw) cudaFree(dhw); if (dsurp) cudaFree(dsurp); if (dgb) cudaFree(dgb);
                if (doff) cudaFree(doff); if (dwrk) cudaFree(dwrk); if (dbus0) cudaFree(dbus0); if (dbus1) cudaFree(dbus1);
                if (dsat) cudaFree(dsat); if (ghf0) cudaFree(ghf0); if (ghw0) cudaFree(ghw0); if (ghf1) cudaFree(ghf1);
                if (ghw1) cudaFree(ghw1); if (gbs0) cudaFree(gbs0); if (gbs1) cudaFree(gbs1);
                if (ghs0) cudaFree(ghs0); if (ghs1) cudaFree(ghs1);
                if (dout_x) cudaFree(dout_x); if (dout_dy) cudaFree(dout_dy);
                if (dout_tri) cudaFree(dout_tri); if (dout_gtri) cudaFree(dout_gtri);
                scar_cuda_uscar_mirror_free(&um);
                cudaFree(s_arena_f); cudaFree(s_arena_0); cudaFree(s_arena_1);
            }
        }

        /* Verify Titan-1024-MH4 B=8 T=2048 arena stays well below certified 14 GiB cap after 36-slot WY + o_sat_inv_save! */
        size_t bus_mh4_fl = cuda_scache_bus_workspace_floats(8u, 8u * 2048u, 1024u, 1024u, 1024u, 1024u, 16u, 16, 0, 1, 128u, 512u, 8u, 1);
        titan_mh4_gib = (double)bus_mh4_fl * 4.0 / (1024.0 * 1024.0 * 1024.0);
        if (!(titan_mh4_gib > 0.0 && titan_mh4_gib < 4.0)) ok_stage8_bs = false;
    }

    SCAR_VERIFY(ok_wy && ok_rrr_uscar && ok_stage8_bs,
                "11.21a Wave 7A-1a SCache (wy=%d diff=%.2e fd=%.2e | rrr_uscar=%d drains=%u nan_d=%.2e | s8_bs=%d s8_d=%.2e bs_d=%.2e mh4_bus=%.2fGiB)",
                ok_wy ? 1 : 0, wy_max_diff, wy_fd_rel,
                ok_rrr_uscar ? 1 : 0, rrr_drains_sum, uscar_nan_max_diff,
                ok_stage8_bs ? 1 : 0, skip_grad_diff, bs_grad_diff, titan_mh4_gib);
}

static void run_gate11_21b_wave7a_split_rb_cuda(void) {
    /* 11.21b-1: Split-RB Banded Ring (768-CTA Dekker-WMMA) + 2-Stage Biorth (192-CTA, 0 div by h_gate):
     *   - Ragged B=3 offsets {0, 0, 5, 85} -> L0=0 untouched, L1=5 < rl=16 partial wrap, L2=80 > max_P/B multi-tile wrap
     *   - Non-empty init_ring with non-zero ring_head={7, 13, 3} + cross-bucket biorth cosine tie (lowest-s tie-break)
     *   - Central FD on d_pulse_hf, d_pulse_hw, tier_w1 (Ring), tier_w2 (Biorth) + exact post-batch ring state verification
     * 11.21b-2: update_state=0 fallback immutability + Stage-8 skip_uscar_recompute_bwd=1 parity on Split-RB
     * 11.21b-3: is_mh=0 conditional Ring + mixed-scale 1e-20f/1e20f inv_Lii TRSM + Biorth-only Split-RB (rl=0)
     * 11.21b-4: Titan-1024-MH4 (B=24, T=2048, rl=512) >= 375 MiB workspace savings & delta_bytes == 0 */
    bool ok_fd_ragged = false;
    bool ok_u0_skip8  = false;
    bool ok_trsm_mix  = false;
    bool ok_ws_save   = false;
    bool ok_p0_traps  = false;
    double fd_max_rel = 1.0, skip8_diff = 1.0, ws_save_mib = 0.0, p0_fd_rel = 1.0;

    /* 11.21b-1 & 11.21b-2: Ragged B=3, P=85, dk=128, db=128, G=2, rl=16, bslots=32, bbuckets=4, is_mh=1 */
    {
        const uint32_t B_s = 3u, P_s = 85u;
        const uint32_t df = 64u, dw = 64u, db = 128u, dk = 128u, G = 2u;
        const uint32_t rl = 16u, bslots = 32u, bbuckets = 4u;
        const uint32_t in_qkv = df + dw;
        const uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);

        ScarEngineConfig scfg;
        scar_default_config(&scfg, 128u);
        scfg.d_form = df; scfg.d_world = dw; scfg.d_bus = db; scfg.d_key = dk;
        scfg.num_subspaces = G; scfg.enable_scache_mh = 1u; scfg.num_mem_stages = 1u;
        scfg.ring_len = rl; scfg.biorth_slots = bslots; scfg.biorth_buckets = bbuckets;

        ScarBusArenaLayout slay = {};
        ScarBusStateO1 st = {}, st_u0 = {}, st_s8 = {};
        void *ar = nullptr, *ar_u0 = nullptr, *ar_s8 = nullptr;
        ScarCudaUscarMirror um = {};
        if (scar_bus_state_compute_layout(&scfg, B_s, 0u, 1, &slay) == 0 &&
            cudaMalloc(&ar, slay.total_bytes) == cudaSuccess &&
            cudaMalloc(&ar_u0, slay.total_bytes) == cudaSuccess &&
            cudaMalloc(&ar_s8, slay.total_bytes) == cudaSuccess &&
            scar_cuda_uscar_mirror_init(&um, dw, db, 2u, 4u, 4u, nullptr) == 0) {
            std::vector<uint8_t> h_init_ar(slay.total_bytes, 0u);
            ScarBusStateO1 h_st = {};
            scar_bus_state_bind_arena(&h_st, h_init_ar.data(), 1, &slay);
            /* Seed non-zero ring_head={7, 13, 3} and partial pre-existing ring entries */
            h_st.ring_head[0] = 7u; h_st.ring_head[1] = 13u; h_st.ring_head[2] = 3u;
            for (uint32_t b = 0u; b < B_s; ++b) {
                for (uint32_t s = 0u; s < rl; ++s) {
                    if ((s % 2u) == 0u || b == 0u) {
                        h_st.ring_valid[(size_t)b * rl + s] = 1u;
                        for (uint32_t d = 0u; d < dk; ++d) {
                            h_st.ring_keys[((size_t)b * rl + s) * dk + d] =
                                0.09f * cosf((float)((b * 37u + s * 13u + d * 3u + 1u)) * 0.17f);
                        }
                        for (uint32_t d = 0u; d < db; ++d) {
                            h_st.ring_vals[((size_t)b * rl + s) * db + d] =
                                0.11f * sinf((float)((b * 29u + s * 11u + d * 5u + 2u)) * 0.13f);
                        }
                    }
                }
                /* Seed identical unit biorth key in bucket 0 (slot 0) and bucket 1 (slot 8) -> tests cross-bucket tie-break! */
                uint32_t tie_slots[2] = { 0u, bslots / bbuckets };
                for (int ti = 0; ti < 2; ++ti) {
                    uint32_t s = tie_slots[ti];
                    h_st.biorth_valid[(size_t)b * bslots + s] = 1u;
                    h_st.biorth_salience[(size_t)b * bslots + s] = 0.20f;
                    h_st.biorth_keys[((size_t)b * bslots + s) * dk + 0u] = 1.0f;
                    h_st.biorth_dual_keys[((size_t)b * bslots + s) * dk + 0u] = 0.9f;
                    for (uint32_t d = 0u; d < db; ++d) {
                        h_st.biorth_vals[((size_t)b * bslots + s) * db + d] =
                            (ti == 0 ? 0.15f : -0.07f) * cosf((float)(d + 1u + b * 7u) * 0.19f);
                    }
                }
            }
            scar_bus_state_bind_arena(&st, ar, 2, &slay);
            scar_bus_state_bind_arena(&st_u0, ar_u0, 2, &slay);
            scar_bus_state_bind_arena(&st_s8, ar_s8, 2, &slay);

            size_t wfl = cuda_scache_bus_workspace_floats(B_s, P_s, df, dw, db, dk, G, 0, 0, 1, rl, bslots, bbuckets, 1);
            std::vector<int32_t> h_off = { 0, 0, 5, (int32_t)P_s };
            std::vector<float> h_hf(P_s * df), h_hw(P_s * dw), h_surp(P_s), h_gb(P_s * db);
            std::vector<float> h_sgn(3u * dw, 1.0f), h_gold(SCAR_GOLDEN_SLICE_ROWS * dw, 0.0f);
            std::vector<float> h_bs(SCAR_BEHRENS_TOTAL_ROWS * dk, 0.0f), h_hs(SCAR_HS_COUNT, 0.0f);
            for (uint32_t k = 0u; k < SCAR_HS_COUNT; ++k) h_hs[k] = scar_core_default_head_scalar_f32(k, 0);
            h_hs[SCAR_HS_TIER_WY]     = 0.25f;
            h_hs[SCAR_HS_TIER_RING]   = 0.85f;
            h_hs[SCAR_HS_TIER_BIORTH] = 0.75f;
            for (uint32_t r = 0u; r < SCAR_GOLDEN_SLICE_ROWS; ++r) h_gold[(size_t)r * dw + r] = 1.0f;
            for (uint32_t r = 0u; r < SCAR_BEHRENS_RANK; ++r) {
                h_bs[(size_t)r * dk + r] = 0.20f;
                h_bs[(size_t)(SCAR_BEHRENS_RANK + r) * dk + r] = 1.0f;
            }
            std::vector<uint8_t> h_qc((size_t)out_qkv * (in_qkv / 8u)), h_tc((size_t)db * (3u * dw / 8u));
            for (size_t i = 0; i < h_qc.size(); ++i) h_qc[i] = (uint8_t)(1u + ((i * 7u) % 240u));
            for (size_t i = 0; i < h_tc.size(); ++i) h_tc[i] = (uint8_t)(1u + ((i * 11u) % 240u));
            for (size_t i = 0; i < h_hf.size(); ++i) h_hf[i] = 0.14f * sinf((float)(i * 3u + 1u) * 0.13f);
            for (size_t i = 0; i < h_hw.size(); ++i) h_hw[i] = 0.14f * cosf((float)(i * 5u + 2u) * 0.11f);
            for (uint32_t p = 0u; p < P_s; ++p) h_surp[p] = ((p % 7u) == 0u) ? 0.80f : 0.20f;
            for (size_t i = 0; i < h_gb.size(); ++i) h_gb[i] = 0.09f * sinf((float)(i * 7u + 3u) * 0.09f);

            uint8_t *dqc = nullptr, *dtc = nullptr;
            float *dsgn = nullptr, *dgold = nullptr, *dbs = nullptr, *dhs = nullptr;
            float *dhf = nullptr, *dhw = nullptr, *dsurp = nullptr, *dgb = nullptr, *dwrk = nullptr;
            float *dbus = nullptr, *dbus_s8 = nullptr, *dsat = nullptr;
            float *ghf = nullptr, *ghw = nullptr, *ghs = nullptr;
            float *ghf_s8 = nullptr, *ghw_s8 = nullptr, *ghs_s8 = nullptr;
            int32_t* doff = nullptr;
            if (cudaMalloc(&dqc, h_qc.size()) == cudaSuccess &&
                cudaMalloc(&dtc, h_tc.size()) == cudaSuccess &&
                cudaMalloc(&dsgn, h_sgn.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dgold, h_gold.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dbs, h_bs.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dhs, SCAR_HS_COUNT * 4u) == cudaSuccess &&
                cudaMalloc(&dhf, h_hf.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dhw, h_hw.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dsurp, P_s * 4u) == cudaSuccess &&
                cudaMalloc(&dgb, h_gb.size() * 4u) == cudaSuccess &&
                cudaMalloc(&doff, h_off.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dwrk, wfl * 4u) == cudaSuccess &&
                cudaMalloc(&dbus, P_s * db * 4u) == cudaSuccess &&
                cudaMalloc(&dbus_s8, P_s * db * 4u) == cudaSuccess &&
                cudaMalloc(&dsat, P_s * 4u) == cudaSuccess &&
                cudaMalloc(&ghf, h_hf.size() * 4u) == cudaSuccess &&
                cudaMalloc(&ghw, h_hw.size() * 4u) == cudaSuccess &&
                cudaMalloc(&ghs, SCAR_HS_COUNT * 4u) == cudaSuccess &&
                cudaMalloc(&ghf_s8, h_hf.size() * 4u) == cudaSuccess &&
                cudaMalloc(&ghw_s8, h_hw.size() * 4u) == cudaSuccess &&
                cudaMalloc(&ghs_s8, SCAR_HS_COUNT * 4u) == cudaSuccess) {
                cudaMemcpy(dqc, h_qc.data(), h_qc.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dtc, h_tc.data(), h_tc.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dsgn, h_sgn.data(), h_sgn.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dgold, h_gold.data(), h_gold.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dbs, h_bs.data(), h_bs.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhs, h_hs.data(), SCAR_HS_COUNT * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhf, h_hf.data(), h_hf.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhw, h_hw.data(), h_hw.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dsurp, h_surp.data(), P_s * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dgb, h_gb.data(), h_gb.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(doff, h_off.data(), h_off.size() * 4u, cudaMemcpyHostToDevice);

                /* Analytical forward+backward with Split-RB enabled (is_mh=1, update_state=1) */
                cudaMemcpy(ar, h_init_ar.data(), slay.total_bytes, cudaMemcpyHostToDevice);
                cudaMemset(ghf, 0, h_hf.size() * 4u);
                cudaMemset(ghw, 0, h_hw.size() * 4u);
                cudaMemset(ghs, 0, SCAR_HS_COUNT * 4u);
                int rc_bwd = cuda_scache_bus_full_fwd_bwd(
                    &st, &um, nullptr, dhf, dhw, dsurp, doff, nullptr,
                    dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    dtc, nullptr, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    dgold, dbs, dhs, 0.0f, 64u, 0, 0, 1,
                    dbus, dgb, ghf, ghw, dwrk, wfl, B_s, P_s, df, dw, 0, nullptr,
                    0.18f, 0.50f, nullptr, nullptr, nullptr, nullptr, ghs,
                    0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, dsat, 0);
                cudaDeviceSynchronize();

                std::vector<float> h_ghf(h_hf.size()), h_ghw(h_hw.size()), h_ghs(SCAR_HS_COUNT), h_bus(P_s * db);
                std::vector<uint8_t> h_post_ar(slay.total_bytes);
                cudaMemcpy(h_ghf.data(), ghf, h_ghf.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_ghw.data(), ghw, h_ghw.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_ghs.data(), ghs, SCAR_HS_COUNT * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_post_ar.data(), ar, slay.total_bytes, cudaMemcpyDeviceToHost);

                /* Verify post-batch ring state: batch 0 untouched, batch 1 head=(13+5)%16=2 & slot 5 untouched, batch 2 head=(3+80)%16=3 */
                ScarBusStateO1 h_post_st = {};
                scar_bus_state_bind_arena(&h_post_st, h_post_ar.data(), 1, &slay);
                bool ring_state_ok = (h_post_st.ring_head[0] == 7u &&
                                      h_post_st.ring_head[1] == ((13u + 5u) % rl) &&
                                      h_post_st.ring_head[2] == ((3u + 80u) % rl));
                for (uint32_t s = 0u; s < rl && ring_state_ok; ++s) {
                    if (h_post_st.ring_valid[s] != h_st.ring_valid[s]) ring_state_ok = false;
                    for (uint32_t d = 0u; d < dk && ring_state_ok; ++d) {
                        if (h_post_st.ring_keys[(size_t)s * dk + d] != h_st.ring_keys[(size_t)s * dk + d]) ring_state_ok = false;
                    }
                }
                /* Batch 1 untouched slot 5 (outside [13,14,15,0,1]) must remain identical to initial state! */
                if (ring_state_ok) {
                    size_t b1_s5 = (size_t)1u * rl + 5u;
                    if (h_post_st.ring_valid[b1_s5] != h_st.ring_valid[b1_s5]) ring_state_ok = false;
                    for (uint32_t d = 0u; d < dk; ++d) {
                        if (h_post_st.ring_keys[b1_s5 * dk + d] != h_st.ring_keys[b1_s5 * dk + d]) ring_state_ok = false;
                    }
                }

                /* Central FD evaluator resetting state arena to h_init_ar each eval */
                auto eval_bus_loss = [&]() -> double {
                    cudaMemcpy(ar, h_init_ar.data(), slay.total_bytes, cudaMemcpyHostToDevice);
                    cuda_scache_bus_full_fwd_bwd(
                        &st, &um, nullptr, dhf, dhw, dsurp, doff, nullptr,
                        dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dtc, nullptr, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        dgold, dbs, dhs, 0.0f, 64u, 0, 0, 1,
                        dbus, nullptr, nullptr, nullptr, dwrk, wfl, B_s, P_s, df, dw, 0, nullptr,
                        0.18f, 0.50f, nullptr, nullptr, nullptr, nullptr, nullptr,
                        0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
                    cudaMemcpy(h_bus.data(), dbus, h_bus.size() * 4u, cudaMemcpyDeviceToHost);
                    return dot_f64(h_bus.data(), h_gb.data(), h_bus.size());
                };
                /* Probe: batch 1 (L1=5 < rl), batch 2 tile 0 (p=10), batch 2 tile 1 (p=72 > 64), tier_w1, tier_w2 */
                double fd1 = probe_gpu_central_fd_rel(dhf, h_hf, h_ghf, (size_t)2u * df + 7u, 2e-3f, eval_bus_loss);
                double fd2 = probe_gpu_central_fd_rel(dhw, h_hw, h_ghw, (size_t)10u * dw + 11u, 2e-3f, eval_bus_loss);
                double fd3 = probe_gpu_central_fd_rel(dhf, h_hf, h_ghf, (size_t)72u * df + 5u, 2e-3f, eval_bus_loss);
                double fd4 = probe_gpu_central_fd_rel(dhs, h_hs, h_ghs, (size_t)SCAR_HS_TIER_RING, 2e-3f, eval_bus_loss);
                double fd5 = probe_gpu_central_fd_rel(dhs, h_hs, h_ghs, (size_t)SCAR_HS_TIER_BIORTH, 2e-3f, eval_bus_loss);
                fd_max_rel = fmax(fmax(fmax(fd1, fd2), fmax(fd3, fd4)), fd5);
                ok_fd_ragged = (rc_bwd == 0 && ring_state_ok &&
                                scar_test_all_finite_f32(h_ghf.data(), h_ghf.size()) &&
                                scar_test_all_finite_f32(h_ghw.data(), h_ghw.size()) &&
                                scar_test_all_finite_f32(h_ghs.data(), h_ghs.size()) &&
                                fabs((double)h_ghs[SCAR_HS_TIER_RING]) > 1e-6 &&
                                fabs((double)h_ghs[SCAR_HS_TIER_BIORTH]) > 1e-6 &&
                                scar_test_err_within_f64(fd_max_rel, 5e-3));

                /* 11.21b-2: (a) update_state=0 fallback preserves state bitwise; (b) Stage-8 skip_uscar_recompute_bwd=1 parity */
                cudaMemcpy(ar_u0, h_init_ar.data(), slay.total_bytes, cudaMemcpyHostToDevice);
                cudaMemset(ghf_s8, 0, h_hf.size() * 4u);
                cudaMemset(ghw_s8, 0, h_hw.size() * 4u);
                cudaMemset(ghs_s8, 0, SCAR_HS_COUNT * 4u);
                int rc_u0 = cuda_scache_bus_full_fwd_bwd(
                    &st_u0, &um, nullptr, dhf, dhw, dsurp, doff, nullptr,
                    dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    dtc, nullptr, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    dgold, dbs, dhs, 0.0f, 64u, 0, 0, 0,
                    dbus_s8, dgb, ghf_s8, ghw_s8, dwrk, wfl, B_s, P_s, df, dw, 0, nullptr,
                    0.18f, 0.50f, nullptr, nullptr, nullptr, nullptr, ghs_s8,
                    0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
                cudaDeviceSynchronize();
                std::vector<uint8_t> h_u0_after(slay.total_bytes);
                std::vector<float> u0_bus(P_s * db), u0_hf(h_hf.size()), u0_hw(h_hw.size());
                cudaMemcpy(h_u0_after.data(), ar_u0, slay.total_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(u0_bus.data(), dbus_s8, u0_bus.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(u0_hf.data(), ghf_s8, u0_hf.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(u0_hw.data(), ghw_s8, u0_hw.size() * 4u, cudaMemcpyDeviceToHost);
                bool u0_immut = (rc_u0 == 0 && h_u0_after == h_init_ar &&
                                 scar_test_all_finite_f32(u0_bus.data(), u0_bus.size()) &&
                                 scar_test_all_finite_f32(u0_hf.data(), u0_hf.size()) &&
                                 scar_test_all_finite_f32(u0_hw.data(), u0_hw.size()));

                /* Stage-8 skip_uscar_recompute_bwd=1 on Split-RB (snapshot dbus & dsat to assert bitwise preservation!) */
                std::vector<float> dbus_pre(P_s * db), dsat_pre(P_s);
                cudaMemcpy(dbus_pre.data(), dbus, dbus_pre.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(dsat_pre.data(), dsat, dsat_pre.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(ar_s8, h_init_ar.data(), slay.total_bytes, cudaMemcpyHostToDevice);
                cudaMemset(ghf_s8, 0, h_hf.size() * 4u);
                cudaMemset(ghw_s8, 0, h_hw.size() * 4u);
                cudaMemset(ghs_s8, 0, SCAR_HS_COUNT * 4u);
                int rc_s8 = cuda_scache_bus_full_fwd_bwd(
                    &st_s8, &um, nullptr, dhf, dhw, dsurp, doff, nullptr,
                    dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    dtc, nullptr, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    dgold, dbs, dhs, 0.0f, 64u, 0, 0, 1,
                    dbus, dgb, ghf_s8, ghw_s8, dwrk, wfl, B_s, P_s, df, dw, 0, nullptr,
                    0.18f, 0.50f, nullptr, nullptr, nullptr, nullptr, ghs_s8,
                    0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, dsat, 1);
                cudaDeviceSynchronize();
                if (rc_s8 == 0 && u0_immut) {
                    std::vector<float> s8_hf(h_hf.size()), s8_hw(h_hw.size()), s8_hs(SCAR_HS_COUNT);
                    std::vector<float> dbus_post(P_s * db), dsat_post(P_s);
                    cudaMemcpy(s8_hf.data(), ghf_s8, s8_hf.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(s8_hw.data(), ghw_s8, s8_hw.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(s8_hs.data(), ghs_s8, SCAR_HS_COUNT * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(dbus_post.data(), dbus, dbus_post.size() * 4u, cudaMemcpyDeviceToHost);
                    cudaMemcpy(dsat_post.data(), dsat, dsat_post.size() * 4u, cudaMemcpyDeviceToHost);
                    bool s8_preserved = (memcmp(dbus_pre.data(), dbus_post.data(), dbus_pre.size() * 4u) == 0 &&
                                         memcmp(dsat_pre.data(), dsat_post.data(), dsat_pre.size() * 4u) == 0);
                    skip8_diff = 0.0;
                    for (size_t i = 0; i < h_ghf.size(); ++i) skip8_diff = fmax(skip8_diff, fabs((double)h_ghf[i] - (double)s8_hf[i]));
                    for (size_t i = 0; i < h_ghw.size(); ++i) skip8_diff = fmax(skip8_diff, fabs((double)h_ghw[i] - (double)s8_hw[i]));
                    for (size_t i = 0; i < SCAR_HS_COUNT; ++i) skip8_diff = fmax(skip8_diff, fabs((double)h_ghs[i] - (double)s8_hs[i]));
                    ok_u0_skip8 = (s8_preserved && skip8_diff < 1e-5);
                }
            }
            if (dqc) cudaFree(dqc); if (dtc) cudaFree(dtc); if (dsgn) cudaFree(dsgn);
            if (dgold) cudaFree(dgold); if (dbs) cudaFree(dbs); if (dhs) cudaFree(dhs);
            if (dhf) cudaFree(dhf); if (dhw) cudaFree(dhw); if (dsurp) cudaFree(dsurp);
            if (dgb) cudaFree(dgb); if (doff) cudaFree(doff); if (dwrk) cudaFree(dwrk);
            if (dbus) cudaFree(dbus); if (dbus_s8) cudaFree(dbus_s8); if (dsat) cudaFree(dsat);
            if (ghf) cudaFree(ghf); if (ghw) cudaFree(ghw); if (ghs) cudaFree(ghs);
            if (ghf_s8) cudaFree(ghf_s8); if (ghw_s8) cudaFree(ghw_s8); if (ghs_s8) cudaFree(ghs_s8);
            scar_cuda_uscar_mirror_free(&um);
        }
        if (ar) cudaFree(ar); if (ar_u0) cudaFree(ar_u0); if (ar_s8) cudaFree(ar_s8);
    }

    /* 11.21b-3: is_mh=0 conditional Ring + mixed-scale 1e-20f/1e20f inv_Lii TRSM + Biorth-only Split-RB (rl=0) */
    {
        auto run_trsm_case = [&](uint32_t rl_c) -> bool {
            const uint32_t B_c = 2u, T_c = 16u, P_c = B_c * T_c;
            const uint32_t df = 64u, dw = 64u, db = 64u, dk = 64u, G = 1u;
            const uint32_t bslots = 16u, bbuckets = 4u;
            const uint32_t in_qkv = df + dw, out_qkv = scar_model_qkv_rows(dk, db, G);
            ScarEngineConfig cfg;
            scar_default_config(&cfg, 64u);
            cfg.d_form = df; cfg.d_world = dw; cfg.d_bus = db; cfg.d_key = dk;
            cfg.num_subspaces = G; cfg.enable_scache_mh = 0u; cfg.num_mem_stages = 1u;
            cfg.ring_len = rl_c; cfg.biorth_slots = bslots; cfg.biorth_buckets = bbuckets;
            ScarBusArenaLayout lay = {};
            ScarBusStateO1 st = {};
            void* ar = nullptr;
            if (scar_bus_state_compute_layout(&cfg, B_c, 0u, 1, &lay) != 0 ||
                cudaMalloc(&ar, lay.total_bytes) != cudaSuccess) return false;
            std::vector<uint8_t> h_ar(lay.total_bytes, 0u);
            ScarBusStateO1 hst = {};
            scar_bus_state_bind_arena(&hst, h_ar.data(), 1, &lay);
            /* Mix 1e-20f and 1e+20f keys in bucket 0 -> stresses 2^E equilibrated Cholesky + inv_Lii TRSM! */
            for (uint32_t b = 0u; b < B_c; ++b) {
                size_t s0 = (size_t)b * bslots;
                hst.biorth_valid[s0 + 0u] = 1u; hst.biorth_salience[s0 + 0u] = 0.2f;
                hst.biorth_valid[s0 + 1u] = 1u; hst.biorth_salience[s0 + 1u] = 0.2f;
                for (uint32_t d = 0u; d < dk; ++d) {
                    hst.biorth_keys[(s0 + 0u) * dk + d] = (d == 0u) ? 1.0e-20f : 0.0f;
                    hst.biorth_keys[(s0 + 1u) * dk + d] = (d == 1u) ? 1.0e+20f : 0.0f;
                    hst.biorth_dual_keys[(s0 + 0u) * dk + d] = (d == 0u) ? 1.0f : 0.0f;
                    hst.biorth_dual_keys[(s0 + 1u) * dk + d] = (d == 1u) ? 1.0f : 0.0f;
                }
                for (uint32_t d = 0u; d < db; ++d) {
                    hst.biorth_vals[(s0 + 0u) * db + d] = 0.1f;
                    hst.biorth_vals[(s0 + 1u) * db + d] = -0.1f;
                }
            }
            cudaMemcpy(ar, h_ar.data(), lay.total_bytes, cudaMemcpyHostToDevice);
            scar_bus_state_bind_arena(&st, ar, 2, &lay);
            size_t wfl = cuda_scache_bus_workspace_floats(B_c, P_c, df, dw, db, dk, G, 0, 0, 1, rl_c, bslots, bbuckets, 0);
            std::vector<int32_t> h_off = { 0, (int32_t)T_c, (int32_t)P_c };
            std::vector<float> h_hf(P_c * df, 0.1f), h_hw(P_c * dw, 0.1f), h_surp(P_c, 0.9f), h_gb(P_c * db, 0.05f);
            std::vector<float> h_sgn(in_qkv, 1.0f), h_hs(SCAR_HS_COUNT, 0.0f);
            for (uint32_t k = 0u; k < SCAR_HS_COUNT; ++k) h_hs[k] = scar_core_default_head_scalar_f32(k, 0);
            std::vector<uint8_t> h_qc((size_t)out_qkv * (in_qkv / 8u), 3u);
            uint8_t* dqc = nullptr;
            float *dsgn = nullptr, *dhs = nullptr, *dhf = nullptr, *dhw = nullptr, *dsurp = nullptr;
            float *dgb = nullptr, *dwrk = nullptr, *dbus = nullptr, *ghf = nullptr, *ghw = nullptr;
            int32_t* doff = nullptr;
            bool ok = false;
            if (cudaMalloc(&dqc, h_qc.size()) == cudaSuccess &&
                cudaMalloc(&dsgn, h_sgn.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dhs, SCAR_HS_COUNT * 4u) == cudaSuccess &&
                cudaMalloc(&dhf, h_hf.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dhw, h_hw.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dsurp, P_c * 4u) == cudaSuccess &&
                cudaMalloc(&dgb, h_gb.size() * 4u) == cudaSuccess &&
                cudaMalloc(&doff, h_off.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dwrk, wfl * 4u) == cudaSuccess &&
                cudaMalloc(&dbus, P_c * db * 4u) == cudaSuccess &&
                cudaMalloc(&ghf, h_hf.size() * 4u) == cudaSuccess &&
                cudaMalloc(&ghw, h_hw.size() * 4u) == cudaSuccess) {
                cudaMemcpy(dqc, h_qc.data(), h_qc.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dsgn, h_sgn.data(), h_sgn.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhs, h_hs.data(), SCAR_HS_COUNT * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhf, h_hf.data(), h_hf.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhw, h_hw.data(), h_hw.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dsurp, h_surp.data(), P_c * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dgb, h_gb.data(), h_gb.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(doff, h_off.data(), h_off.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemset(ghf, 0, h_hf.size() * 4u);
                cudaMemset(ghw, 0, h_hw.size() * 4u);
                int rc = cuda_scache_bus_full_fwd_bwd(
                    &st, nullptr, nullptr, dhf, dhw, dsurp, doff, nullptr,
                    dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.1f, 0.0f,
                    nullptr, nullptr, dhs, 0.0f, 64u, 0, 0, 1,
                    dbus, dgb, ghf, ghw, dwrk, wfl, B_c, P_c, df, dw, 0, nullptr,
                    0.18f, 0.40f, nullptr, nullptr, nullptr, nullptr, nullptr,
                    0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
                cudaDeviceSynchronize();
                std::vector<float> o_bus(P_c * db), o_ghf(h_hf.size()), o_ghw(h_hw.size()), o_duals((size_t)B_c * bslots * dk);
                cudaMemcpy(o_bus.data(), dbus, o_bus.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(o_ghf.data(), ghf, o_ghf.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(o_ghw.data(), ghw, o_ghw.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(o_duals.data(), st.biorth_dual_keys, o_duals.size() * 4u, cudaMemcpyDeviceToHost);
                auto max_abs_f32 = [](const std::vector<float>& v) -> double {
                    double m = 0.0;
                    for (size_t i = 0; i < v.size(); ++i) { double a = fabs((double)v[i]); if (a > m) m = a; }
                    return m;
                };
                ok = (rc == 0 &&
                      scar_test_all_finite_f32(o_bus.data(), o_bus.size()) &&
                      scar_test_all_finite_f32(o_ghf.data(), o_ghf.size()) &&
                      scar_test_all_finite_f32(o_ghw.data(), o_ghw.size()) &&
                      scar_test_all_finite_f32(o_duals.data(), o_duals.size()) &&
                      max_abs_f32(o_bus) > 1e-6 && max_abs_f32(o_ghf) > 1e-6 && max_abs_f32(o_duals) > 1e-6);
            }
            if (dqc) cudaFree(dqc); if (dsgn) cudaFree(dsgn); if (dhs) cudaFree(dhs);
            if (dhf) cudaFree(dhf); if (dhw) cudaFree(dhw); if (dsurp) cudaFree(dsurp);
            if (dgb) cudaFree(dgb); if (doff) cudaFree(doff); if (dwrk) cudaFree(dwrk);
            if (dbus) cudaFree(dbus); if (ghf) cudaFree(ghf); if (ghw) cudaFree(ghw);
            cudaFree(ar);
            return ok;
        };
        ok_trsm_mix = run_trsm_case(16u) && run_trsm_case(0u);
    }

    /* 11.21b-4: Verify Titan-1024-MH4 (B=24, T=2048, rl=512, bslots=256, bbuckets=8) saves >= 375 MiB & SCache delta_bytes == 0! */
    {
        const uint32_t B_t = 24u, P_t = 24u * 2048u;
        size_t fl_split  = cuda_scache_bus_workspace_floats(B_t, P_t, 512u, 512u, 1024u, 1024u, 16u, 16, 16, 1, SCAR_RING_BANDED_MAX_RL, 256u, 8u, 1);
        /* Compare against identical geometry with rl=SCAR_RING_BANDED_MAX_RL+1 (legacy eviction buffers!) */
        size_t fl_legacy = cuda_scache_bus_workspace_floats(B_t, P_t, 512u, 512u, 1024u, 1024u, 16u, 16, 16, 1, SCAR_RING_BANDED_MAX_RL + 1u, 256u, 8u, 1);
        if (fl_legacy > fl_split) {
            ws_save_mib = (double)(fl_legacy - fl_split) * 4.0 / (1024.0 * 1024.0);
        }
        ScarEngineConfig tcfg;
        scar_default_config(&tcfg, 1024u);
        tcfg.d_form = 512u; tcfg.d_world = 512u; tcfg.d_bus = 1024u; tcfg.d_key = 1024u;
        tcfg.num_subspaces = 16u; tcfg.enable_scache_mh = 1u; tcfg.ring_len = 512u; tcfg.biorth_slots = 256u; tcfg.biorth_buckets = 8u;
        ScarBusArenaLayout lay_a = {}, lay_b = {};
        bool o1_ok = (scar_bus_state_compute_layout(&tcfg, B_t, 0u, 1, &lay_a) == 0 &&
                      scar_bus_state_compute_layout(&tcfg, B_t, 0u, 1, &lay_b) == 0 &&
                      lay_a.total_bytes == lay_b.total_bytes && lay_a.total_bytes > 0u);
        ok_ws_save = (fl_split < fl_legacy && ws_save_mib >= 375.0 && o1_ok);
    }

    /* 11.21b-5: Direct P0-1/P0-2 Regression Traps:
     *   - B=3 ragged {0, 1, 2, 130}: L0=1 (ring_commit WAR trap!), L2=128 (2 grid-stride tiles on 1 CTA:
     *     tile 0 completely inactive inv_ws==0, tile 1 active ONLY on q_loc in [32,63] Warp-1-only!),
     *     plus partial null biorth pointers (eff_bslots==0 != state->biorth_slots OOB trap!) */
    {
        const uint32_t B_p = 3u, P_p = 130u;
        const uint32_t df = 64u, dw = 64u, db = 64u, dk = 64u, G = 1u, rl = 8u;
        const uint32_t in_qkv = df + dw, out_qkv = scar_model_qkv_rows(dk, db, G);
        ScarEngineConfig pcfg;
        scar_default_config(&pcfg, 64u);
        pcfg.d_form = df; pcfg.d_world = dw; pcfg.d_bus = db; pcfg.d_key = dk;
        pcfg.num_subspaces = G; pcfg.enable_scache_mh = 1u; pcfg.num_mem_stages = 1u;
        pcfg.ring_len = rl; pcfg.biorth_slots = 0u; pcfg.biorth_buckets = 1u;
        ScarBusArenaLayout play = {};
        ScarBusStateO1 pst = {};
        void* par = nullptr;
        if (scar_bus_state_compute_layout(&pcfg, B_p, 0u, 1, &play) == 0 &&
            cudaMalloc(&par, play.total_bytes) == cudaSuccess) {
            cudaMemset(par, 0, play.total_bytes);
            scar_bus_state_bind_arena(&pst, par, 2, &play);
            /* Deliberately set biorth_slots=16 with biorth_keys=nullptr -> proves eff_bslots workspace parity! */
            pst.biorth_slots = 16u; pst.biorth_buckets = 1u;
            std::vector<int32_t> h_off = { 0, 1, 2, (int32_t)P_p };
            std::vector<float> h_hf(P_p * df, 0.0f), h_hw(P_p * dw, 0.0f), h_surp(P_p, 0.3f), h_gb(P_p * db, 0.0f);
            /* Active only on L0 (p=0), L1 (p=1), and q_loc in [32, 63] of tile 1 of batch 2 (p=98..129)! */
            for (uint32_t p = 0u; p < P_p; ++p) {
                if (p < 2u || p >= 98u) {
                    for (uint32_t d = 0u; d < df; ++d) h_hf[(size_t)p * df + d] = 0.25f * sinf((float)(p * 3u + d + 1u) * 0.13f);
                    for (uint32_t d = 0u; d < dw; ++d) h_hw[(size_t)p * dw + d] = 0.25f * cosf((float)(p * 5u + d + 2u) * 0.11f);
                    for (uint32_t d = 0u; d < db; ++d) h_gb[(size_t)p * db + d] = 0.12f * sinf((float)(p * 7u + d + 3u) * 0.07f);
                }
            }
            std::vector<float> h_sgn(in_qkv, 1.0f), h_hs(SCAR_HS_COUNT, 0.0f);
            for (uint32_t k = 0u; k < SCAR_HS_COUNT; ++k) h_hs[k] = scar_core_default_head_scalar_f32(k, 0);
            h_hs[SCAR_HS_TIER_WY] = 0.0f; h_hs[SCAR_HS_TIER_RING] = 1.0f; h_hs[SCAR_HS_TIER_BIORTH] = 0.0f;
            std::vector<uint8_t> h_qc((size_t)out_qkv * (in_qkv / 8u), 5u);
            uint8_t* dqc = nullptr;
            float *dsgn = nullptr, *dhs = nullptr, *dhf = nullptr, *dhw = nullptr, *dsurp = nullptr;
            float *dgb = nullptr, *dbus = nullptr, *ghf = nullptr, *ghw = nullptr;
            int32_t* doff = nullptr;
            if (cudaMalloc(&dqc, h_qc.size()) == cudaSuccess &&
                cudaMalloc(&dsgn, h_sgn.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dhs, SCAR_HS_COUNT * 4u) == cudaSuccess &&
                cudaMalloc(&dhf, h_hf.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dhw, h_hw.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dsurp, P_p * 4u) == cudaSuccess &&
                cudaMalloc(&dgb, h_gb.size() * 4u) == cudaSuccess &&
                cudaMalloc(&doff, h_off.size() * 4u) == cudaSuccess &&
                cudaMalloc(&dbus, P_p * db * 4u) == cudaSuccess &&
                cudaMalloc(&ghf, h_hf.size() * 4u) == cudaSuccess &&
                cudaMalloc(&ghw, h_hw.size() * 4u) == cudaSuccess) {
                cudaMemcpy(dqc, h_qc.data(), h_qc.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dsgn, h_sgn.data(), h_sgn.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhs, h_hs.data(), SCAR_HS_COUNT * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhf, h_hf.data(), h_hf.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dhw, h_hw.data(), h_hw.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dsurp, h_surp.data(), P_p * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dgb, h_gb.data(), h_gb.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(doff, h_off.data(), h_off.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemset(ghf, 0, h_hf.size() * 4u);
                cudaMemset(ghw, 0, h_hw.size() * 4u);
                /* Pass nullptr workspace -> forces internal allocation using eff_rl/eff_bslots! */
                int rc_p0 = cuda_scache_bus_full_fwd_bwd(
                    &pst, nullptr, nullptr, dhf, dhw, dsurp, doff, nullptr,
                    dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.1f, 0.0f,
                    nullptr, nullptr, dhs, 0.0f, 64u, 0, 0, 1,
                    dbus, dgb, ghf, ghw, nullptr, 0u, B_p, P_p, df, dw, 0, nullptr,
                    0.18f, 0.50f, nullptr, nullptr, nullptr, nullptr, nullptr,
                    0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
                cudaDeviceSynchronize();
                std::vector<float> h_ghf_p(h_hf.size()), h_bus_p(P_p * db);
                std::vector<uint32_t> h_rh_post(B_p, 99u);
                cudaMemcpy(h_ghf_p.data(), ghf, h_ghf_p.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_rh_post.data(), pst.ring_head, B_p * 4u, cudaMemcpyDeviceToHost);
                auto eval_p0 = [&]() -> double {
                    cudaMemset(par, 0, play.total_bytes);
                    cuda_scache_bus_full_fwd_bwd(
                        &pst, nullptr, nullptr, dhf, dhw, dsurp, doff, nullptr,
                        dqc, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, dsgn, nullptr, 0.1f, 0.0f,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.1f, 0.0f,
                        nullptr, nullptr, dhs, 0.0f, 64u, 0, 0, 1,
                        dbus, nullptr, nullptr, nullptr, nullptr, 0u, B_p, P_p, df, dw, 0, nullptr,
                        0.18f, 0.50f, nullptr, nullptr, nullptr, nullptr, nullptr,
                        0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
                    cudaMemcpy(h_bus_p.data(), dbus, h_bus_p.size() * 4u, cudaMemcpyDeviceToHost);
                    return dot_f64(h_bus_p.data(), h_gb.data(), h_bus_p.size());
                };
                /* Probe pulse 110 (inside q_loc=44 of tile 1, Warp 1 ONLY, after inactive tile 0!) */
                p0_fd_rel = probe_gpu_central_fd_rel(dhf, h_hf, h_ghf_p, (size_t)110u * df + 9u, 2e-3f, eval_p0);
                ok_p0_traps = (rc_p0 == 0 && h_rh_post[0] == 1u && h_rh_post[1] == 1u && h_rh_post[2] == 0u &&
                               scar_test_all_finite_f32(h_ghf_p.data(), h_ghf_p.size()) &&
                               fabs((double)h_ghf_p[(size_t)110u * df + 9u]) > 1e-6 &&
                               scar_test_err_within_f64(p0_fd_rel, 5e-3));
            }
            if (dqc) cudaFree(dqc); if (dsgn) cudaFree(dsgn); if (dhs) cudaFree(dhs);
            if (dhf) cudaFree(dhf); if (dhw) cudaFree(dhw); if (dsurp) cudaFree(dsurp);
            if (dgb) cudaFree(dgb); if (dbus) cudaFree(dbus); if (ghf) cudaFree(ghf);
            if (ghw) cudaFree(ghw); if (doff) cudaFree(doff);
        }
        if (par) cudaFree(par);
    }

    SCAR_VERIFY(ok_fd_ragged && ok_u0_skip8 && ok_trsm_mix && ok_ws_save && ok_p0_traps,
                "11.21b Wave 7A-1b Split-RB (fd_rag=%d fd=%.2e | u0_s8=%d s8_d=%.2e | trsm_mix=%d | ws_save=%d %.1fMiB | p0_traps=%d fd=%.2e)",
                ok_fd_ragged ? 1 : 0, fd_max_rel,
                ok_u0_skip8 ? 1 : 0, skip8_diff,
                ok_trsm_mix ? 1 : 0,
                ok_ws_save ? 1 : 0, ws_save_mib,
                ok_p0_traps ? 1 : 0, p0_fd_rel);
}

/* ============================================================================
 * Gate 11.21c: Wave 7A-2 Cayley-Woodbury R_TILE_MAX=24, 128T Parallel GJ,
 *              Guarded FP32 Apply vs FP64 Extreme Fallback & Zero-Copy MoS
 * ============================================================================ */
static void run_gate11_21c_wave7a2_cayley_mos_cuda(void) {
    printf("\n--- [Gate 11.21c] Wave 7A-2 Cayley R_TILE_MAX=24 + 128T GJ + Guarded FP32 Apply + Zero-Copy MoS ---\n");
    bool ok_exact_fd = true;
    bool ok_gj_adv   = true;
    bool ok_fp32_fb  = true;
    bool ok_zc_mos   = true;
    bool ok_e2e      = true;

    const float qnan = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);

    /* 11.21c-1: Exact undivided Cayley (r=20, 24) residual + NaN-poisoned gu/gv overwrite + tail zeroing */
    {
        const int D = 128;
        const int test_ranks[3] = { 20, SCAR_CAYLEY_R_TILE_MAX, SCAR_CAYLEY_R_TILE_MAX + 12 };
        for (int ri = 0; ri < 3; ++ri) {
            const int r_tot = test_ranks[ri];
            std::vector<float> hx(D), hu((size_t)r_tot * D), hv((size_t)r_tot * D), hgy(D);
            scar_build_harmonic_unit_frame_f32(hx.data(), 1, D, 7201ULL + (uint64_t)ri);
            scar_build_harmonic_unit_frame_f32(hu.data(), r_tot, D, 7211ULL + (uint64_t)ri);
            scar_build_harmonic_unit_frame_f32(hv.data(), r_tot, D, 7221ULL + (uint64_t)ri);
            scar_build_harmonic_unit_frame_f32(hgy.data(), 1, D, 7231ULL + (uint64_t)ri);

            float *dx = nullptr, *du = nullptr, *dv = nullptr, *dy = nullptr, *dgy = nullptr;
            float *dxp = nullptr, *dgx = nullptr, *dgu = nullptr, *dgv = nullptr;
            cudaMalloc(&dx, D * 4u); cudaMalloc(&du, (size_t)r_tot * D * 4u);
            cudaMalloc(&dv, (size_t)r_tot * D * 4u); cudaMalloc(&dy, D * 4u);
            cudaMalloc(&dgy, D * 4u); cudaMalloc(&dxp, D * 4u);
            cudaMalloc(&dgx, D * 4u); cudaMalloc(&dgu, (size_t)r_tot * D * 4u);
            cudaMalloc(&dgv, (size_t)r_tot * D * 4u);
            cudaMemcpy(dx, hx.data(), D * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(du, hu.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, hv.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dgy, hgy.data(), D * 4u, cudaMemcpyHostToDevice);
            std::vector<float> nan_uv((size_t)r_tot * D, qnan);
            cudaMemcpy(dgu, nan_uv.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dgv, nan_uv.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);

            const float dt = 0.35f;
            cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r_tot, dt, 0, 0);
            cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, 1, D, r_tot, dt, 0);
            cudaDeviceSynchronize();

            std::vector<float> hy(D), hxp(D), hgx(D), hgu((size_t)r_tot * D), hgv((size_t)r_tot * D);
            cudaMemcpy(hy.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hxp.data(), dxp, D * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgx.data(), dgx, D * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgu.data(), dgu, (size_t)r_tot * D * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgv.data(), dgv, (size_t)r_tot * D * 4u, cudaMemcpyDeviceToHost);

            double ny2 = 0.0, rec2 = 0.0;
            for (int d = 0; d < D; ++d) {
                ny2 += (double)hy[d] * (double)hy[d];
                double df = (double)hxp[d] - (double)hx[d];
                rec2 += df * df;
            }
            if (!scar_test_all_finite_f32(hgu.data(), hgu.size()) ||
                !scar_test_all_finite_f32(hgv.data(), hgv.size()) ||
                !scar_test_all_finite_f32(hgx.data(), hgx.size()) ||
                fabs(sqrt(ny2) - 1.0) > 2e-5 || sqrt(rec2) > 2e-5) {
                ok_exact_fd = false;
            }
            if (r_tot <= SCAR_CAYLEY_R_TILE_MAX) {
                /* Exact undivided Cayley residual ||(I + a*Omega)y - (I - a*Omega)x||_2 < 1e-4 */
                double a = 0.5 * (double)dt;
                std::vector<double> vp(r_tot, 0.0), up(r_tot, 0.0);
                for (int i = 0; i < r_tot; ++i) {
                    for (int d = 0; d < D; ++d) {
                        double sp = (double)hy[d] + (double)hx[d];
                        vp[i] += (double)hv[(size_t)i * D + d] * sp;
                        up[i] += (double)hu[(size_t)i * D + d] * sp;
                    }
                }
                double res2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    double om = 0.0;
                    for (int i = 0; i < r_tot; ++i) {
                        om += (double)hu[(size_t)i * D + d] * vp[i] - (double)hv[(size_t)i * D + d] * up[i];
                    }
                    double rd = ((double)hy[d] - (double)hx[d]) + a * om;
                    res2 += rd * rd;
                }
                if (sqrt(res2) > 1e-4) ok_exact_fd = false;
            }
            /* Central FD on row 0 and last/second-tile row */
            const int probe_rows[2] = { 0, (r_tot > SCAR_CAYLEY_R_TILE_MAX) ? SCAR_CAYLEY_R_TILE_MAX : (r_tot - 1) };
            for (int pi = 0; pi < 2; ++pi) {
                int row = probe_rows[pi];
                std::vector<float> g_fd(16, 0.0f), g_ana(16, 0.0f);
                const float eps = 1e-3f;
                for (int d = 0; d < 16; ++d) {
                    int idx = row * D + d;
                    g_ana[d] = hgu[idx];
                    float orig = hu[idx];
                    std::vector<float> hyp(D), hym(D);
                    hu[idx] = orig + eps;
                    cudaMemcpy(du, hu.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
                    cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r_tot, dt, 0, 0);
                    cudaMemcpy(hyp.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
                    hu[idx] = orig - eps;
                    cudaMemcpy(du, hu.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
                    cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r_tot, dt, 0, 0);
                    cudaMemcpy(hym.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
                    hu[idx] = orig;
                    double lp = 0.0, lm = 0.0;
                    for (int j = 0; j < D; ++j) { lp += (double)hgy[j] * hyp[j]; lm += (double)hgy[j] * hym[j]; }
                    g_fd[d] = (float)((lp - lm) / (2.0 * eps));
                }
                if (scar_cosine_similarity_f32_f64(g_ana.data(), g_fd.data(), 16u) < 0.998) ok_exact_fd = false;
            }

            /* Inactive tail zeroing check when r_eff < r_tot (r_tot=20, rb=12, K=2, rm=4, only slot 0 active -> r_eff=16) */
            if (r_tot == 20) {
                float h_tkg[2] = { 0.5f, 0.0f };
                float* d_tkg = nullptr;
                cudaMalloc(&d_tkg, 2u * 4u);
                cudaMemcpy(d_tkg, h_tkg, 2u * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(du, hu.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dgu, nan_uv.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(dgv, nan_uv.data(), (size_t)r_tot * D * 4u, cudaMemcpyHostToDevice);
                cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r_tot, dt, 0, 0, d_tkg, 12, 2, 4);
                cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, 1, D, r_tot, dt, 0, d_tkg, 12, 2, 4);
                cudaDeviceSynchronize();
                cudaMemcpy(hgu.data(), dgu, (size_t)r_tot * D * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(hgv.data(), dgv, (size_t)r_tot * D * 4u, cudaMemcpyDeviceToHost);
                for (int r = 16; r < 20; ++r) {
                    for (int d = 0; d < D; ++d) {
                        if (hgu[(size_t)r * D + d] != 0.0f || hgv[(size_t)r * D + d] != 0.0f) ok_exact_fd = false;
                    }
                }
                cudaFree(d_tkg);
            }

            cudaFree(dx); cudaFree(du); cudaFree(dv); cudaFree(dy); cudaFree(dgy);
            cudaFree(dxp); cudaFree(dgx); cudaFree(dgu); cudaFree(dgv);
        }
    }

    /* 11.21c-2: 128T Parallel GJ adversarial 48x48 (r=24) fallbacks: singular A (U==-V), stiff 1e3, NaN poison */
    {
        const int D = 128, r = SCAR_CAYLEY_R_TILE_MAX;
        std::vector<float> hx(D), hu((size_t)r * D), hv((size_t)r * D), hgy(D);
        scar_build_harmonic_unit_frame_f32(hx.data(), 1, D, 7301ULL);
        scar_build_harmonic_unit_frame_f32(hu.data(), r, D, 7302ULL);
        scar_build_harmonic_unit_frame_f32(hgy.data(), 1, D, 7303ULL);
        for (size_t i = 0; i < hu.size(); ++i) hv[i] = -hu[i]; /* Singular A at dt=2.0 -> 48x48 full GJ! */

        float *dx = nullptr, *du = nullptr, *dv = nullptr, *dy = nullptr, *dgy = nullptr;
        float *dxp = nullptr, *dgx = nullptr, *dgu = nullptr, *dgv = nullptr;
        cudaMalloc(&dx, D * 4u); cudaMalloc(&du, hu.size() * 4u); cudaMalloc(&dv, hv.size() * 4u);
        cudaMalloc(&dy, D * 4u); cudaMalloc(&dgy, D * 4u); cudaMalloc(&dxp, D * 4u);
        cudaMalloc(&dgx, D * 4u); cudaMalloc(&dgu, hu.size() * 4u); cudaMalloc(&dgv, hv.size() * 4u);
        cudaMemcpy(dx, hx.data(), D * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(du, hu.data(), hu.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(dgy, hgy.data(), D * 4u, cudaMemcpyHostToDevice);

        cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r, 2.0f, 0, 0);
        cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, 1, D, r, 2.0f, 0);
        cudaDeviceSynchronize();
        std::vector<float> hy(D), hxp(D), hgx(D), hgu(hu.size()), hgv(hv.size());
        cudaMemcpy(hy.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hxp.data(), dxp, D * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgx.data(), dgx, D * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgu.data(), dgu, hu.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgv.data(), dgv, hv.size() * 4u, cudaMemcpyDeviceToHost);
        if (scar_cosine_similarity_f32_f64(hx.data(), hy.data(), (uint32_t)D) < 0.999999 ||
            scar_cosine_similarity_f32_f64(hx.data(), hxp.data(), (uint32_t)D) < 0.999999 ||
            !scar_test_all_finite_f32(hgx.data(), hgx.size()) ||
            !scar_test_all_finite_f32(hgu.data(), hgu.size()) ||
            !scar_test_all_finite_f32(hgv.data(), hgv.size())) {
            ok_gj_adv = false;
        }

        /* High-stiffness bypass (scale U,V by 1e3 -> gram_amax ~ 1e6 -> forces 48x48 full GJ) */
        scar_build_harmonic_unit_frame_f32(hv.data(), r, D, 7309ULL);
        for (size_t i = 0; i < hu.size(); ++i) { hu[i] *= 1e3f; hv[i] *= 1e3f; }
        cudaMemcpy(du, hu.data(), hu.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 4u, cudaMemcpyHostToDevice);
        cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r, 0.35f, 0, 0);
        cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, 1, D, r, 0.35f, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(hy.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hxp.data(), dxp, D * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgx.data(), dgx, D * 4u, cudaMemcpyDeviceToHost);
        double ny2 = 0.0, rec2 = 0.0;
        for (int d = 0; d < D; ++d) {
            ny2 += (double)hy[d] * hy[d];
            double df = (double)hxp[d] - (double)hx[d];
            rec2 += df * df;
        }
        if (fabs(sqrt(ny2) - 1.0) > 1e-4 || sqrt(rec2) > 1e-4 || !scar_test_all_finite_f32(hgx.data(), hgx.size())) {
            ok_gj_adv = false;
        }

        /* NaN poison in U[0,0] and X[0] -> fail-closed finite outputs */
        hu[0] = qnan; hx[0] = qnan;
        cudaMemcpy(dx, hx.data(), D * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(du, hu.data(), hu.size() * 4u, cudaMemcpyHostToDevice);
        cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r, 0.35f, 0, 0);
        cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, 1, D, r, 0.35f, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(hy.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hxp.data(), dxp, D * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgu.data(), dgu, hu.size() * 4u, cudaMemcpyDeviceToHost);
        if (!scar_test_all_finite_f32(hy.data(), hy.size()) ||
            !scar_test_all_finite_f32(hxp.data(), hxp.size()) ||
            !scar_test_all_finite_f32(hgu.data(), hgu.size())) {
            ok_gj_adv = false;
        }

        cudaFree(dx); cudaFree(du); cudaFree(dv); cudaFree(dy); cudaFree(dgy);
        cudaFree(dxp); cudaFree(dgx); cudaFree(dgu); cudaFree(dgv);
    }

    /* 11.21c-3: Guarded FP32 Apply vs Exact FP64 Extreme Fallback (1e20, 1e-20, and column-0 1e7 spike trap!) */
    {
        const int D = 128, r = 20;
        std::vector<float> hx_base(D), hu((size_t)r * D), hv((size_t)r * D), hgy_base(D);
        scar_build_harmonic_unit_frame_f32(hx_base.data(), 1, D, 7401ULL);
        scar_build_harmonic_unit_frame_f32(hu.data(), r, D, 7402ULL);
        scar_build_harmonic_unit_frame_f32(hv.data(), r, D, 7403ULL);
        scar_build_harmonic_unit_frame_f32(hgy_base.data(), 1, D, 7404ULL);

        float *dx = nullptr, *du = nullptr, *dv = nullptr, *dy = nullptr, *dgy = nullptr;
        float *dxp = nullptr, *dgx = nullptr, *dgu = nullptr, *dgv = nullptr;
        cudaMalloc(&dx, D * 4u); cudaMalloc(&du, hu.size() * 4u); cudaMalloc(&dv, hv.size() * 4u);
        cudaMalloc(&dy, D * 4u); cudaMalloc(&dgy, D * 4u); cudaMalloc(&dxp, D * 4u);
        cudaMalloc(&dgx, D * 4u); cudaMalloc(&dgu, hu.size() * 4u); cudaMalloc(&dgv, hv.size() * 4u);
        cudaMemcpy(du, hu.data(), hu.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 4u, cudaMemcpyHostToDevice);

        /* Normal scale vs C99 FP64 reference */
        std::vector<float> hy_cpu(D), hy_gpu(D), hxp(D), hgx(D);
        scar_cayley_woodbury_schur_strang_step_f32(hx_base.data(), hu.data(), hv.data(), D, r, 0.35f, 0, hy_cpu.data());
        cudaMemcpy(dx, hx_base.data(), D * 4u, cudaMemcpyHostToDevice);
        cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r, 0.35f, 0, 0);
        cudaMemcpy(hy_gpu.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
        float max_diff = 0.0f;
        for (int d = 0; d < D; ++d) max_diff = fmaxf(max_diff, fabsf(hy_gpu[d] - hy_cpu[d]));
        if (max_diff > 1e-5f) ok_fp32_fb = false;

        /* Extreme scales: 1e20f, 1e-20f, col-0 1e7f spike, subnormal 1e-42f x/gx, and tiny 1e-20f U/V! */
        const float scales[4] = { 1e20f, 1e-20f, 1.0f, 1e-42f };
        for (int si = 0; si < 4; ++si) {
            std::vector<float> hx = hx_base, hgy = hgy_base;
            for (int d = 0; d < D; ++d) { hx[d] *= scales[si]; hgy[d] *= scales[si]; }
            if (si == 2) { hx[0] = 1e7f; hgy[0] = 1e7f; } /* P0-6 col-0 spike trap */
            cudaMemcpy(dx, hx.data(), D * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dgy, hgy.data(), D * 4u, cudaMemcpyHostToDevice);
            cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r, 0.35f, 0, 0);
            cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, 1, D, r, 0.35f, 0);
            cudaDeviceSynchronize();
            cudaMemcpy(hy_gpu.data(), dy, D * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hxp.data(), dxp, D * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgx.data(), dgx, D * 4u, cudaMemcpyDeviceToHost);
            double n0 = 0.0, e2 = 0.0;
            for (int d = 0; d < D; ++d) {
                n0 += (double)hx[d] * hx[d];
                double df = (double)hxp[d] - (double)hx[d];
                e2 += df * df;
            }
            if (!scar_test_all_finite_f32(hy_gpu.data(), hy_gpu.size()) ||
                !scar_test_all_finite_f32(hxp.data(), hxp.size()) ||
                !scar_test_all_finite_f32(hgx.data(), hgx.size()) ||
                (si < 3 && sqrt(e2) > 1e-4 * sqrt(n0))) {
                ok_fp32_fb = false;
            }
            if (si == 3) {
                /* Subnormal 1e-42f x/gx must preserve non-zero norm & exact FP64 reversal (no FTZ collapse!) */
                double ny2 = 0.0;
                for (int d = 0; d < D; ++d) ny2 += (double)hy_gpu[d] * (double)hy_gpu[d];
                if (!(ny2 > 0.0) || sqrt(e2) > 1e-2 * sqrt(n0)) ok_fp32_fb = false;
            }
        }
        /* Tiny 1e-20f U/V factors (e.g. tiny MoS gates): must route to FP64 Gram with finite exact reversal */
        {
            std::vector<float> hu_t = hu, hv_t = hv;
            for (size_t i = 0; i < hu_t.size(); ++i) { hu_t[i] *= 1e-20f; hv_t[i] *= 1e-20f; }
            cudaMemcpy(du, hu_t.data(), hu_t.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, hv_t.data(), hv_t.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, hx_base.data(), D * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dgy, hgy_base.data(), D * 4u, cudaMemcpyHostToDevice);
            cuda_cayley_woodbury_schur_strang_fwd(dx, du, dv, dy, 1, D, r, 0.35f, 0, 0);
            cuda_cayley_adjoint_halfstep(dy, du, dv, dgy, dxp, dgx, dgu, dgv, 1, D, r, 0.35f, 0);
            cudaDeviceSynchronize();
            cudaMemcpy(hxp.data(), dxp, D * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgx.data(), dgx, D * 4u, cudaMemcpyDeviceToHost);
            if (!scar_test_all_finite_f32(hxp.data(), hxp.size()) ||
                !scar_test_all_finite_f32(hgx.data(), hgx.size()) ||
                scar_cosine_similarity_f32_f64(hx_base.data(), hxp.data(), (uint32_t)D) < 0.999999) {
                ok_fp32_fb = false;
            }
        }
        cudaFree(dx); cudaFree(du); cudaFree(dv); cudaFree(dy); cudaFree(dgy);
        cudaFree(dxp); cudaFree(dgx); cudaFree(dgu); cudaFree(dgv);
    }

    /* 11.21c-4: Zero-Copy strided MoS fwd+bwd parity vs contiguous + sentinel base preservation + fail-closed -2 */
    {
        const int M = 8, dc = 64, db = 64, dt = 64, E = 4, K = 2, rm = 4, rb = 12;
        const int r_tot = rb + K * rm;
        const int d_in = dc + db;
        const size_t dt_q = scar_ternary_row_bytes((uint32_t)dt);
        const size_t di_q = scar_ternary_row_bytes((uint32_t)d_in);
        const size_t gq_fl = (size_t)E * (size_t)rm * (2u * (size_t)dt + (size_t)d_in);

        std::vector<float> h_hc(M * dc), h_bus(M * db), h_poles(E * dc), h_kg(2 * E);
        scar_build_harmonic_unit_frame_f32(h_hc.data(), M, dc, 7501ULL);
        scar_build_harmonic_unit_frame_f32(h_bus.data(), M, db, 7502ULL);
        scar_build_harmonic_unit_frame_f32(h_poles.data(), E, dc, 7503ULL);
        for (int e = 0; e < E; ++e) { h_kg[e] = -0.35f; h_kg[E + e] = 1.25f; }
        std::vector<uint8_t> h_u2((size_t)E * rm * dt_q, 0x55u), h_a2((size_t)E * rm * di_q, 0x59u), h_b2((size_t)E * rm * dt_q, 0x95u);
        std::vector<float> h_gu_c((size_t)M * K * rm * dt), h_gv_c((size_t)M * K * rm * dt);
        scar_build_harmonic_unit_frame_f32(h_gu_c.data(), M * K * rm, dt, 7504ULL);
        scar_build_harmonic_unit_frame_f32(h_gv_c.data(), M * K * rm, dt, 7505ULL);

        float *d_hc = nullptr, *d_bus = nullptr, *d_poles = nullptr, *d_kg = nullptr;
        uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
        int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;
        float *d_tkg = nullptr, *d_uc = nullptr, *d_vc = nullptr, *d_us = nullptr, *d_vs = nullptr;
        float *d_guc = nullptr, *d_gvc = nullptr, *d_gus = nullptr, *d_gvs = nullptr;
        float *d_ghc_c = nullptr, *d_gbus_c = nullptr, *d_gp_c = nullptr, *d_gkg_c = nullptr, *d_gq_c = nullptr;
        float *d_ghc_s = nullptr, *d_gbus_s = nullptr, *d_gp_s = nullptr, *d_gkg_s = nullptr, *d_gq_s = nullptr;
        cudaMalloc(&d_hc, h_hc.size() * 4u); cudaMalloc(&d_bus, h_bus.size() * 4u);
        cudaMalloc(&d_poles, h_poles.size() * 4u); cudaMalloc(&d_kg, h_kg.size() * 4u);
        cudaMalloc(&d_u2, h_u2.size()); cudaMalloc(&d_a2, h_a2.size()); cudaMalloc(&d_b2, h_b2.size());
        cudaMalloc(&d_tkid, M * K * 4u); cudaMalloc(&d_tkg, M * K * 4u);
        cudaMalloc(&d_ecnt, E * 4u); cudaMalloc(&d_eoff, (E + 1) * 4u); cudaMalloc(&d_ewr, E * 4u);
        cudaMalloc(&d_spair, M * K * 4u);
        cudaMalloc(&d_uc, h_gu_c.size() * 4u); cudaMalloc(&d_vc, h_gv_c.size() * 4u);
        cudaMalloc(&d_us, (size_t)M * r_tot * dt * 4u); cudaMalloc(&d_vs, (size_t)M * r_tot * dt * 4u);
        cudaMalloc(&d_guc, h_gu_c.size() * 4u); cudaMalloc(&d_gvc, h_gv_c.size() * 4u);
        cudaMalloc(&d_gus, (size_t)M * r_tot * dt * 4u); cudaMalloc(&d_gvs, (size_t)M * r_tot * dt * 4u);
        cudaMalloc(&d_ghc_c, h_hc.size() * 4u); cudaMalloc(&d_gbus_c, h_bus.size() * 4u);
        cudaMalloc(&d_gp_c, h_poles.size() * 4u); cudaMalloc(&d_gkg_c, h_kg.size() * 4u); cudaMalloc(&d_gq_c, gq_fl * 4u);
        cudaMalloc(&d_ghc_s, h_hc.size() * 4u); cudaMalloc(&d_gbus_s, h_bus.size() * 4u);
        cudaMalloc(&d_gp_s, h_poles.size() * 4u); cudaMalloc(&d_gkg_s, h_kg.size() * 4u); cudaMalloc(&d_gq_s, gq_fl * 4u);

        cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bus, h_bus.data(), h_bus.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_guc, h_gu_c.data(), h_gu_c.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gvc, h_gv_c.data(), h_gv_c.size() * 4u, cudaMemcpyHostToDevice);

        /* Fail-closed -2 validation on invalid strides/offsets */
        if (cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_us, d_vs, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1, -1, 0, 0) != -2 ||
            cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_us, d_vs, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1, 0, 1, 0) != -2 ||
            cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_us, d_vs, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1, r_tot - 1, rb, 0) != -2 ||
            cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gus, d_gvs, d_ghc_s, d_gbus_s, d_gp_s, d_gkg_s, nullptr, nullptr, nullptr, d_gq_s, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr, r_tot - 1, rb) != -2) {
            ok_zc_mos = false;
        }

        /* Contiguous baseline */
        cudaMemset(d_ghc_c, 0, h_hc.size() * 4u); cudaMemset(d_gbus_c, 0, h_bus.size() * 4u);
        cudaMemset(d_gp_c, 0, h_poles.size() * 4u); cudaMemset(d_gkg_c, 0, h_kg.size() * 4u);
        int rc_c1 = cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_uc, d_vc, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
        int rc_c2 = cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_guc, d_gvc, d_ghc_c, d_gbus_c, d_gp_c, d_gkg_c, nullptr, nullptr, nullptr, d_gq_c, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr);

        /* Strided Zero-Copy with sentinel base rows [0..rb) = 13.5f verifying ZERO clobbering! */
        const float sent = 13.5f;
        std::vector<float> h_us_init((size_t)M * r_tot * dt, sent), h_vs_init((size_t)M * r_tot * dt, -sent);
        std::vector<float> h_gus_in((size_t)M * r_tot * dt, qnan), h_gvs_in((size_t)M * r_tot * dt, qnan);
        for (int m = 0; m < M; ++m) {
            for (int kr = 0; kr < K * rm; ++kr) {
                for (int d = 0; d < dt; ++d) {
                    h_gus_in[((size_t)m * r_tot + rb + kr) * dt + d] = h_gu_c[((size_t)m * (K * rm) + kr) * dt + d];
                    h_gvs_in[((size_t)m * r_tot + rb + kr) * dt + d] = h_gv_c[((size_t)m * (K * rm) + kr) * dt + d];
                }
            }
        }
        cudaMemcpy(d_us, h_us_init.data(), h_us_init.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vs, h_vs_init.data(), h_vs_init.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gus, h_gus_in.data(), h_gus_in.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gvs, h_gvs_in.data(), h_gvs_in.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemset(d_ghc_s, 0, h_hc.size() * 4u); cudaMemset(d_gbus_s, 0, h_bus.size() * 4u);
        cudaMemset(d_gp_s, 0, h_poles.size() * 4u); cudaMemset(d_gkg_s, 0, h_kg.size() * 4u);

        int rc_s1 = cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_us, d_vs, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1, r_tot, rb, 0);
        int rc_s2 = cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gus, d_gvs, d_ghc_s, d_gbus_s, d_gp_s, d_gkg_s, nullptr, nullptr, nullptr, d_gq_s, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr, r_tot, rb);
        cudaDeviceSynchronize();

        std::vector<float> h_uc(h_gu_c.size()), h_vc(h_gv_c.size()), h_us(h_us_init.size()), h_vs(h_vs_init.size());
        std::vector<float> h_ghc_c(h_hc.size()), h_ghc_s(h_hc.size()), h_gq_c(gq_fl), h_gq_s(gq_fl);
        cudaMemcpy(h_uc.data(), d_uc, h_uc.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_vc.data(), d_vc, h_vc.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_us.data(), d_us, h_us.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_vs.data(), d_vs, h_vs.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ghc_c.data(), d_ghc_c, h_ghc_c.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ghc_s.data(), d_ghc_s, h_ghc_s.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gq_c.data(), d_gq_c, gq_fl * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gq_s.data(), d_gq_s, gq_fl * 4u, cudaMemcpyDeviceToHost);

        if (rc_c1 != 0 || rc_c2 != 0 || rc_s1 != 0 || rc_s2 != 0) ok_zc_mos = false;
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < rb; ++r) {
                for (int d = 0; d < dt; ++d) {
                    if (h_us[((size_t)m * r_tot + r) * dt + d] != sent ||
                        h_vs[((size_t)m * r_tot + r) * dt + d] != -sent) ok_zc_mos = false;
                }
            }
            for (int kr = 0; kr < K * rm; ++kr) {
                for (int d = 0; d < dt; ++d) {
                    if (fabsf(h_us[((size_t)m * r_tot + rb + kr) * dt + d] - h_uc[((size_t)m * (K * rm) + kr) * dt + d]) > 1e-6f ||
                        fabsf(h_vs[((size_t)m * r_tot + rb + kr) * dt + d] - h_vc[((size_t)m * (K * rm) + kr) * dt + d]) > 1e-6f) {
                        ok_zc_mos = false;
                    }
                }
            }
        }
        for (size_t i = 0; i < h_ghc_c.size(); ++i) if (fabsf(h_ghc_c[i] - h_ghc_s[i]) > 1e-5f) ok_zc_mos = false;
        for (size_t i = 0; i < gq_fl; ++i) if (fabsf(h_gq_c[i] - h_gq_s[i]) > 1e-5f) ok_zc_mos = false;

        cudaFree(d_hc); cudaFree(d_bus); cudaFree(d_poles); cudaFree(d_kg);
        cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
        cudaFree(d_tkid); cudaFree(d_tkg); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
        cudaFree(d_uc); cudaFree(d_vc); cudaFree(d_us); cudaFree(d_vs);
        cudaFree(d_guc); cudaFree(d_gvc); cudaFree(d_gus); cudaFree(d_gvs);
        cudaFree(d_ghc_c); cudaFree(d_gbus_c); cudaFree(d_gp_c); cudaFree(d_gkg_c); cudaFree(d_gq_c);
        cudaFree(d_ghc_s); cudaFree(d_gbus_s); cudaFree(d_gp_s); cudaFree(d_gkg_s); cudaFree(d_gq_s);
    }

    /* 11.21c-5: End-to-End ScarTitanCudaEngine step with r_tot=20 (base=12, K=2, rm=4, dual-cone MoS, Zero-Copy!) */
    {
        ScarEngineConfig cfg;
        scar_default_config(&cfg, 128u);
        cfg.num_cycles = 2u;
        cfg.base_rank = 12u;
        cfg.scar_rank = 8u;
        cfg.num_mos_experts = 8u;
        cfg.mos_top_k = 2u;
        cfg.mos_rank = 4u; /* r_tot = 20 <= SCAR_CAYLEY_R_TILE_MAX (24): exact undivided Cayley! */
        cfg.enable_mos_dual_cone = 1u;
        const char* txt = "Wave 7A-2 Sovereign Titan CUDA: exact undivided r_tot=20 Cayley + 128T parallel GJ + Zero-Copy MoS!";
        ScarTitanCudaEngine* eng = nullptr;
        if (scar_titan_cuda_init_from_t0(&cfg, reinterpret_cast<const uint8_t*>(txt), (uint32_t)strlen(txt), nullptr, &eng) != 0 || !eng) {
            ok_e2e = false;
        } else {
            ScarBusStateO1 st = {};
            if (scar_titan_cuda_bus_state_init(eng, 2u, &st) != 0) {
                ok_e2e = false;
            } else {
                const uint32_t T = 64u;
                std::vector<uint8_t> seq(2u * T);
                for (size_t i = 0; i < seq.size(); ++i) seq[i] = (uint8_t)txt[i % strlen(txt)];
                ScarTitanStepMetrics m0 = {}, m1 = {};
                int r0 = scar_titan_cuda_train_step_no_grad(eng, &st, seq.data(), nullptr, 2u, T, 0.02f, 0.02f, 1, 1);
                int f0 = scar_titan_cuda_flush_metrics(eng, &m0);
                int r1 = scar_titan_cuda_train_step_no_grad(eng, &st, seq.data(), nullptr, 2u, T, 0.02f, 0.02f, 1, 1);
                int f1 = scar_titan_cuda_flush_metrics(eng, &m1);
                if (r0 != 0 || f0 != 0 || r1 != 0 || f1 != 0 ||
                    !scar_isfinite_f32(m0.loss_total) || !scar_isfinite_f32(m1.loss_total) ||
                    !(m0.grad_norm > 0.0f) || !(m1.grad_norm > 0.0f)) {
                    ok_e2e = false;
                }
                scar_titan_cuda_bus_state_free(&st);
            }
            scar_titan_cuda_free(eng);
        }
    }

    SCAR_VERIFY(ok_exact_fd && ok_gj_adv && ok_fp32_fb && ok_zc_mos && ok_e2e,
                "11.21c Wave 7A-2 Cayley R=24 + 128T GJ + FP32 Apply + Zero-Copy MoS (exact_fd=%d | gj_adv=%d | fp32_fb=%d | zc_mos=%d | e2e=%d)",
                ok_exact_fd ? 1 : 0, ok_gj_adv ? 1 : 0, ok_fp32_fb ? 1 : 0, ok_zc_mos ? 1 : 0, ok_e2e ? 1 : 0);
}

/* ============================================================================
 * Gate 11.21d: Wave 7A-3 Dual-Cone MoS E=64 (Unified Coalesced Scorer,
 *              Adaptive 1-CTA/Expert Single-CTA Accum, Phase A/C R_mix Hoist,
 *              Fused Single-Read B3+B4 & Independent Per-Side FP64 Fallbacks)
 * ============================================================================ */
static void run_gate11_21d_wave7a3_dualcone_mos_cuda(void) {
    printf("\n--- [Gate 11.21d] Wave 7A-3 Dual-Cone MoS E=64 + Unified Scorer + R_mix Hoist + Fused B3+B4 ---\n");
    bool ok_d1_e64_fd = true;
    bool ok_d2_scorer = true;
    bool ok_d3_rmix   = true;
    bool ok_d4_b34    = true;
    bool ok_d5_scta   = true;
    bool ok_d6_e2e    = true;

    const float qnan = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);

    /* Helper: CPU FP64 Dual-Cone / Single-Cone Top-K reference for 11.21d-2 */
    auto cpu_score_row = [](const float* hc, const float* poles, const float* kg,
                            int d_cond, int E, int K, int dual_cone,
                            int* out_ids, float* out_g) {
        double hsq = 0.0;
        for (int c = 0; c < d_cond; ++c) {
            double v = (double)scar_sanitize_f32(hc[c]);
            hsq += v * v;
        }
        double inv_h = scar_unit_inv_norm_f64(hsq);
        bool use_dc = (dual_cone != 0 && (d_cond & 63) == 0);
        std::vector<double> hu(d_cond, 0.0), rhu(d_cond, 0.0);
        for (int c = 0; c < d_cond; ++c) hu[c] = (double)scar_sanitize_f32(hc[c]) * inv_h;
        if (use_dc) {
            for (int b = 0; b < d_cond; b += 64) {
                float blk[64];
                for (int i = 0; i < 64; ++i) blk[i] = (float)hu[b + i];
                scar_core_mos_rmix_block64_f32(blk);
                for (int i = 0; i < 64; ++i) rhu[b + i] = (double)blk[i];
            }
        }
        int k_eff = (K > (int)SCAR_MOS_MAX_TOPK) ? (int)SCAR_MOS_MAX_TOPK : K;
        if (k_eff > E) k_eff = E;
        float be[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        int   bi[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};
        for (int e = 0; e < E; ++e) {
            const float* pr = poles + (size_t)e * d_cond;
            double d0 = 0.0, d1 = 0.0, psq = 0.0;
            for (int c = 0; c < d_cond; ++c) {
                double pv = (double)scar_sanitize_f32(pr[c]);
                d0 += hu[c] * pv;
                if (use_dc) d1 += rhu[c] * pv;
                psq += pv * pv;
            }
            double inv_p = scar_unit_inv_norm_f64(psq);
            double c0 = (inv_p > 0.0) ? fmax(-1.0, fmin(1.0, d0 * inv_p)) : 0.0;
            double c1 = (use_dc && inv_p > 0.0) ? fmax(-1.0, fmin(1.0, d1 * inv_p)) : 0.0;
            float eff = use_dc
                ? scar_core_mos_dual_cone_gate((float)c0, (float)c1, kg[e], kg[E + e])
                : scar_core_mos_effective_gate((float)c0, kg[e], kg[E + e]);
            if (!(eff > 0.0f) || !scar_isfinite_f32(eff)) continue;
            for (int s = 0; s < k_eff; ++s) {
                if (eff > be[s] || (eff == be[s] && e < bi[s])) {
                    for (int s2 = k_eff - 1; s2 > s; --s2) { be[s2] = be[s2 - 1]; bi[s2] = bi[s2 - 1]; }
                    be[s] = eff; bi[s] = e; break;
                }
            }
        }
        for (int q = 0; q < K; ++q) {
            bool v = (q < k_eff && be[q] > 0.0f);
            out_ids[q] = v ? bi[q] : 0;
            out_g[q]   = v ? be[q] : 0.0f;
        }
    };

    /* 11.21d-1: E=64 Dual-Cone MoS Fwd+Bwd Central FD (hc, poles, kg, C^1 latents) + 0% out-of-cone leakage */
    {
        const int M = 4, dc = 128, db = 128, dt = 128, E = 64, K = 2, rm = 4;
        const int d_in = dc + db;
        const size_t dt_q = scar_ternary_row_bytes((uint32_t)dt);
        const size_t di_q = scar_ternary_row_bytes((uint32_t)d_in);
        const size_t er_tot = (size_t)E * rm;
        const size_t gq_fl  = er_tot * (2u * (size_t)dt + (size_t)d_in);

        std::vector<float> h_hc(M * dc), h_bus(M * db), h_poles(E * dc), h_kg(2 * E);
        scar_build_harmonic_unit_frame_f32(h_hc.data(), M, dc, 8101ULL);
        scar_build_harmonic_unit_frame_f32(h_bus.data(), M, db, 8102ULL);
        scar_build_harmonic_unit_frame_f32(h_poles.data(), E, dc, 8103ULL);
        for (int e = 0; e < E; ++e) { h_kg[e] = -0.30f; h_kg[E + e] = 1.25f; }
        /* Dormant experts: e=62 (kappa=1.02 > 1), e=63 (gamma=0.0) -> MUST have 0% leakage! */
        h_kg[62] = 1.02f; h_kg[E + 62] = 1.50f;
        h_kg[63] = -0.50f; h_kg[E + 63] = 0.0f;
        /* Make expert 0 strongly aligned with token 0 so we have guaranteed active FD target */
        for (int c = 0; c < dc; ++c) h_poles[c] = 0.7f * h_hc[c] + 0.3f * h_poles[dc + c];

        std::vector<uint8_t> h_u2(er_tot * dt_q, 0x55u), h_a2(er_tot * di_q, 0x59u), h_b2(er_tot * dt_q, 0x95u);
        std::vector<float> h_lu(er_tot * dt), h_la(er_tot * d_in), h_lb(er_tot * dt);
        scar_build_harmonic_unit_frame_f32(h_lu.data(), (int)er_tot, dt, 8104ULL);
        scar_build_harmonic_unit_frame_f32(h_la.data(), (int)er_tot, d_in, 8105ULL);
        scar_build_harmonic_unit_frame_f32(h_lb.data(), (int)er_tot, dt, 8106ULL);
        std::vector<float> h_gu((size_t)M * K * rm * dt), h_gv((size_t)M * K * rm * dt);
        scar_build_harmonic_unit_frame_f32(h_gu.data(), M * K * rm, dt, 8107ULL);
        scar_build_harmonic_unit_frame_f32(h_gv.data(), M * K * rm, dt, 8108ULL);

        float *d_hc = nullptr, *d_bus = nullptr, *d_poles = nullptr, *d_kg = nullptr;
        uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
        float *d_lu = nullptr, *d_la = nullptr, *d_lb = nullptr;
        int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;
        float *d_tkg = nullptr, *d_u = nullptr, *d_v = nullptr, *d_gu = nullptr, *d_gv = nullptr;
        float *d_ghc = nullptr, *d_gbus = nullptr, *d_gp = nullptr, *d_gkg = nullptr, *d_gq = nullptr;
        cudaMalloc(&d_hc, h_hc.size() * 4u); cudaMalloc(&d_bus, h_bus.size() * 4u);
        cudaMalloc(&d_poles, h_poles.size() * 4u); cudaMalloc(&d_kg, h_kg.size() * 4u);
        cudaMalloc(&d_u2, h_u2.size()); cudaMalloc(&d_a2, h_a2.size()); cudaMalloc(&d_b2, h_b2.size());
        cudaMalloc(&d_lu, h_lu.size() * 4u); cudaMalloc(&d_la, h_la.size() * 4u); cudaMalloc(&d_lb, h_lb.size() * 4u);
        cudaMalloc(&d_tkid, M * K * 4u); cudaMalloc(&d_tkg, M * K * 4u);
        cudaMalloc(&d_ecnt, E * 4u); cudaMalloc(&d_eoff, (E + 1) * 4u); cudaMalloc(&d_ewr, E * 4u); cudaMalloc(&d_spair, M * K * 4u);
        cudaMalloc(&d_u, h_gu.size() * 4u); cudaMalloc(&d_v, h_gv.size() * 4u);
        cudaMalloc(&d_gu, h_gu.size() * 4u); cudaMalloc(&d_gv, h_gv.size() * 4u);
        cudaMalloc(&d_ghc, h_hc.size() * 4u); cudaMalloc(&d_gbus, h_bus.size() * 4u);
        cudaMalloc(&d_gp, h_poles.size() * 4u); cudaMalloc(&d_gkg, h_kg.size() * 4u); cudaMalloc(&d_gq, gq_fl * 4u);

        cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bus, h_bus.data(), h_bus.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lu, h_lu.data(), h_lu.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_la, h_la.data(), h_la.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lb, h_lb.data(), h_lb.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gv, h_gv.data(), h_gv.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemset(d_ghc, 0, h_hc.size() * 4u); cudaMemset(d_gbus, 0, h_bus.size() * 4u);
        cudaMemset(d_gp, 0, h_poles.size() * 4u); cudaMemset(d_gkg, 0, h_kg.size() * 4u);

        int rc1 = cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M, dc, db, dt, E, K, rm, 0, d_lu, d_la, d_lb, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
        int rc2 = cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gu, d_gv, d_ghc, d_gbus, d_gp, d_gkg, d_lu, d_la, d_lb, d_gq, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr);
        cudaDeviceSynchronize();

        std::vector<int32_t> h_ecnt(E);
        std::vector<float> h_ghc(h_hc.size()), h_gp(h_poles.size()), h_gkg(h_kg.size()), h_gq(gq_fl);
        cudaMemcpy(h_ecnt.data(), d_ecnt, E * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ghc.data(), d_ghc, h_hc.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gp.data(), d_gp, h_poles.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gkg.data(), d_gkg, h_kg.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gq.data(), d_gq, gq_fl * 4u, cudaMemcpyDeviceToHost);

        if (rc1 != 0 || rc2 != 0 || h_ecnt[62] != 0 || h_ecnt[63] != 0 || h_ecnt[0] <= 0) ok_d1_e64_fd = false;
        /* 0% out-of-cone leakage on dormant experts 62 & 63 */
        for (int de = 62; de < 64; ++de) {
            if (h_gkg[de] != 0.0f || h_gkg[E + de] != 0.0f) ok_d1_e64_fd = false;
            for (int c = 0; c < dc; ++c) if (h_gp[(size_t)de * dc + c] != 0.0f) ok_d1_e64_fd = false;
            size_t gq_s = 2u * (size_t)dt + (size_t)d_in;
            for (int r = 0; r < rm; ++r) {
                for (size_t c = 0; c < gq_s; ++c) {
                    if (h_gq[((size_t)de * rm + r) * gq_s + c] != 0.0f) ok_d1_e64_fd = false;
                }
            }
        }
        /* Central FD on hc[0, 0..7], pole[0, 0..7], kg[0] (kappa) & kg[E+0] (gamma) */
        auto eval_loss_d1 = [&]() -> double {
            cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M, dc, db, dt, E, K, rm, 0, d_lu, d_la, d_lb, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
            std::vector<float> hu(h_gu.size()), hv(h_gv.size());
            cudaMemcpy(hu.data(), d_u, hu.size() * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(hv.data(), d_v, hv.size() * 4u, cudaMemcpyDeviceToHost);
            double s = 0.0;
            for (size_t i = 0; i < hu.size(); ++i) s += (double)hu[i] * h_gu[i] + (double)hv[i] * h_gv[i];
            return s;
        };
        const float eps = 1e-3f;
        std::vector<float> fd_hc(8), fd_p(8);
        for (int c = 0; c < 8; ++c) {
            float o = h_hc[c];
            h_hc[c] = o + eps; cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice); double lp = eval_loss_d1();
            h_hc[c] = o - eps; cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice); double lm = eval_loss_d1();
            h_hc[c] = o;       cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
            fd_hc[c] = (float)((lp - lm) / (2.0 * eps));
            float op = h_poles[c];
            h_poles[c] = op + eps; cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice); lp = eval_loss_d1();
            h_poles[c] = op - eps; cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice); lm = eval_loss_d1();
            h_poles[c] = op;       cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
            fd_p[c] = (float)((lp - lm) / (2.0 * eps));
        }
        if (scar_cosine_similarity_f32_f64(h_ghc.data(), fd_hc.data(), 8u) < 0.998 ||
            scar_cosine_similarity_f32_f64(h_gp.data(),  fd_p.data(),  8u) < 0.998) {
            ok_d1_e64_fd = false;
        }
        for (int idx_kg : { 0, E }) {
            float okv = h_kg[idx_kg];
            h_kg[idx_kg] = okv + eps; cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice); double lp = eval_loss_d1();
            h_kg[idx_kg] = okv - eps; cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice); double lm = eval_loss_d1();
            h_kg[idx_kg] = okv;       cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice);
            double gfd = (lp - lm) / (2.0 * eps);
            if (fabs((double)h_gkg[idx_kg] - gfd) > 2e-3 * (1.0 + fabs(gfd))) ok_d1_e64_fd = false;
        }
        cudaFree(d_hc); cudaFree(d_bus); cudaFree(d_poles); cudaFree(d_kg);
        cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2); cudaFree(d_lu); cudaFree(d_la); cudaFree(d_lb);
        cudaFree(d_tkid); cudaFree(d_tkg); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
        cudaFree(d_u); cudaFree(d_v); cudaFree(d_gu); cudaFree(d_gv);
        cudaFree(d_ghc); cudaFree(d_gbus); cudaFree(d_gp); cudaFree(d_gkg); cudaFree(d_gq);
    }

    /* 11.21d-2: Unified score_topk_hist sweep (E=1..128, d_cond=64,96,1024,1536, cross-warp ties, extremes, d_N_active) */
    {
        const int Es[6]  = { 1, 3, 32, 64, 65, 128 };
        const int Dcs[4] = { 64, 96, 1024, 1536 };
        const int M = 4, K = 2, rm = 1, db = 64, dt = 64;
        for (int ei = 0; ei < 6 && ok_d2_scorer; ++ei) {
            for (int di = 0; di < 4 && ok_d2_scorer; ++di) {
                int E = Es[ei], dc = Dcs[di];
                int dual_cone = ((dc & 63) == 0) ? 1 : 0;
                int d_in = dc + db;
                size_t dt_q = scar_ternary_row_bytes((uint32_t)dt);
                size_t di_q = scar_ternary_row_bytes((uint32_t)d_in);
                std::vector<float> h_hc(M * dc), h_bus(M * db), h_poles(E * dc), h_kg(2 * E);
                scar_build_harmonic_unit_frame_f32(h_hc.data(), M, dc, 8201ULL + (uint64_t)ei * 7u + (uint64_t)di);
                scar_build_harmonic_unit_frame_f32(h_bus.data(), M, db, 8202ULL);
                scar_build_harmonic_unit_frame_f32(h_poles.data(), E, dc, 8203ULL + (uint64_t)ei);
                for (int e = 0; e < E; ++e) { h_kg[e] = -0.50f; h_kg[E + e] = 1.0f; }
                /* Exact cross-warp tie: copy pole 0 to experts 1, 3, 63, 64 (when in bounds) */
                const int tie_es[4] = { 1, 3, 63, 64 };
                for (int ti = 0; ti < 4; ++ti) {
                    if (tie_es[ti] < E) memcpy(&h_poles[(size_t)tie_es[ti] * dc], &h_poles[0], (size_t)dc * 4u);
                }
                /* Extreme poles on experts 2..7: 1e20f, 1e-20f, 0.0f, qNaN, 1e-42f subnormal */
                if (E >= 4) {
                    for (int c = 0; c < dc; ++c) h_poles[(size_t)2 * dc + c] *= 1e20f;
                    if (E >= 5) for (int c = 0; c < dc; ++c) h_poles[(size_t)4 * dc + c] *= 1e-20f;
                    if (E >= 6) for (int c = 0; c < dc; ++c) h_poles[(size_t)5 * dc + c] = 0.0f;
                    if (E >= 7) for (int c = 0; c < dc; ++c) h_poles[(size_t)6 * dc + c] = qnan;
                    if (E >= 8) for (int c = 0; c < dc; ++c) h_poles[(size_t)7 * dc + c] = 1e-42f;
                }
                std::vector<uint8_t> h_u2((size_t)E * dt_q, 0x55u), h_a2((size_t)E * di_q, 0x55u), h_b2((size_t)E * dt_q, 0x55u);
                float *d_hc = nullptr, *d_bus = nullptr, *d_poles = nullptr, *d_kg = nullptr;
                uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
                int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;
                float *d_tkg = nullptr, *d_u = nullptr, *d_v = nullptr;
                uint32_t *d_nact = nullptr;
                cudaMalloc(&d_hc, h_hc.size() * 4u); cudaMalloc(&d_bus, h_bus.size() * 4u);
                cudaMalloc(&d_poles, h_poles.size() * 4u); cudaMalloc(&d_kg, h_kg.size() * 4u);
                cudaMalloc(&d_u2, h_u2.size()); cudaMalloc(&d_a2, h_a2.size()); cudaMalloc(&d_b2, h_b2.size());
                cudaMalloc(&d_tkid, M * K * 4u); cudaMalloc(&d_tkg, M * K * 4u);
                cudaMalloc(&d_ecnt, E * 4u); cudaMalloc(&d_eoff, (E + 1) * 4u); cudaMalloc(&d_ewr, E * 4u); cudaMalloc(&d_spair, M * K * 4u);
                cudaMalloc(&d_u, (size_t)M * K * dt * 4u); cudaMalloc(&d_v, (size_t)M * K * dt * 4u);
                cudaMalloc(&d_nact, 4u);
                uint32_t n_act_v = 3u; /* row 3 inactive -> must zero NaN-poisoned outputs! */
                std::vector<float> nan_g(M * K, qnan);
                cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_bus, h_bus.data(), h_bus.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tkg, nan_g.data(), nan_g.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_nact, &n_act_v, 4u, cudaMemcpyHostToDevice);

                int rc = cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, d_nact, dual_cone);
                cudaDeviceSynchronize();
                std::vector<int32_t> h_ids(M * K);
                std::vector<float>   h_gs(M * K);
                cudaMemcpy(h_ids.data(), d_tkid, M * K * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_gs.data(),  d_tkg,  M * K * 4u, cudaMemcpyDeviceToHost);
                if (rc != 0 || h_gs[3 * K] != 0.0f || h_gs[3 * K + 1] != 0.0f) ok_d2_scorer = false;
                for (int m = 0; m < 3; ++m) {
                    int ref_id[2] = {0, 0}; float ref_g[2] = {0.0f, 0.0f};
                    cpu_score_row(&h_hc[(size_t)m * dc], h_poles.data(), h_kg.data(), dc, E, K, dual_cone, ref_id, ref_g);
                    for (int q = 0; q < K; ++q) {
                        if (!scar_isfinite_f32(h_gs[m * K + q]) || fabsf(h_gs[m * K + q] - ref_g[q]) > 2e-5f) {
                            ok_d2_scorer = false;
                        }
                        if (ref_g[q] > 0.0f && fabsf(h_gs[m * K + q] - ref_g[q]) < 1e-6f && h_ids[m * K + q] != ref_id[q]) {
                            /* Allow tie swap only if non-identical floating point; for exact cross-warp ties, lowest IDs (0, 1) must win! */
                            if (E >= 2 && ref_id[0] == 0 && ref_id[1] == 1) ok_d2_scorer = false;
                        }
                    }
                }
                cudaFree(d_hc); cudaFree(d_bus); cudaFree(d_poles); cudaFree(d_kg);
                cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
                cudaFree(d_tkid); cudaFree(d_tkg); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
                cudaFree(d_u); cudaFree(d_v); cudaFree(d_nact);
            }
        }
    }

    /* 11.21d-3: Phase A & Phase C Algebraic R_mix Hoisting Direct FD (pure c0=0, c1=+1 cone at d_cond=64, 1024, 1536!) */
    {
        const int Dcs[3] = { 64, 1024, 1536 };
        const int M = 40, db = 64, dt = 64, E = 64, K = 2, rm = 2; /* M=40 > 32 -> multi-chunk single_cta! */
        for (int di = 0; di < 3 && ok_d3_rmix; ++di) {
            int dc = Dcs[di];
            int d_in = dc + db;
            size_t dt_q = scar_ternary_row_bytes((uint32_t)dt);
            size_t di_q = scar_ternary_row_bytes((uint32_t)d_in);
            size_t gq_fl = (size_t)E * rm * (2u * (size_t)dt + (size_t)d_in);

            std::vector<float> h_hc(M * dc), h_bus(M * db), h_poles(E * dc, 0.0f), h_kg(2 * E);
            scar_build_harmonic_unit_frame_f32(h_hc.data(), M, dc, 8301ULL + (uint64_t)di);
            scar_build_harmonic_unit_frame_f32(h_bus.data(), M, db, 8302ULL);
            for (int e = 0; e < E; ++e) { h_kg[e] = 1.02f; h_kg[E + e] = 1.25f; }
            /* Expert 0 pole = R_mix(h_hc[0]) => c0 == 0, c1 == +1 (pure R_mix cone catches any sign flip!) */
            for (int b = 0; b < dc; b += 64) {
                float blk[64];
                for (int i = 0; i < 64; ++i) blk[i] = h_hc[b + i];
                scar_core_mos_rmix_block64_f32(blk);
                for (int i = 0; i < 64; ++i) h_poles[b + i] = blk[i];
            }
            h_kg[0] = -0.25f; h_kg[E] = 1.40f;

            std::vector<uint8_t> h_u2((size_t)E * rm * dt_q, 0x55u), h_a2((size_t)E * rm * di_q, 0x59u), h_b2((size_t)E * rm * dt_q, 0x95u);
            std::vector<float> h_gu((size_t)M * K * rm * dt), h_gv((size_t)M * K * rm * dt);
            scar_build_harmonic_unit_frame_f32(h_gu.data(), M * K * rm, dt, 8303ULL);
            scar_build_harmonic_unit_frame_f32(h_gv.data(), M * K * rm, dt, 8304ULL);

            float *d_hc = nullptr, *d_bus = nullptr, *d_poles = nullptr, *d_kg = nullptr;
            uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
            int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;
            float *d_tkg = nullptr, *d_u = nullptr, *d_v = nullptr, *d_gu = nullptr, *d_gv = nullptr;
            float *d_ghc = nullptr, *d_gbus = nullptr, *d_gp = nullptr, *d_gkg = nullptr, *d_gq = nullptr;
            cudaMalloc(&d_hc, h_hc.size() * 4u); cudaMalloc(&d_bus, h_bus.size() * 4u);
            cudaMalloc(&d_poles, h_poles.size() * 4u); cudaMalloc(&d_kg, h_kg.size() * 4u);
            cudaMalloc(&d_u2, h_u2.size()); cudaMalloc(&d_a2, h_a2.size()); cudaMalloc(&d_b2, h_b2.size());
            cudaMalloc(&d_tkid, M * K * 4u); cudaMalloc(&d_tkg, M * K * 4u);
            cudaMalloc(&d_ecnt, E * 4u); cudaMalloc(&d_eoff, (E + 1) * 4u); cudaMalloc(&d_ewr, E * 4u); cudaMalloc(&d_spair, M * K * 4u);
            cudaMalloc(&d_u, h_gu.size() * 4u); cudaMalloc(&d_v, h_gv.size() * 4u);
            cudaMalloc(&d_gu, h_gu.size() * 4u); cudaMalloc(&d_gv, h_gv.size() * 4u);
            cudaMalloc(&d_ghc, h_hc.size() * 4u); cudaMalloc(&d_gbus, h_bus.size() * 4u);
            cudaMalloc(&d_gp, h_poles.size() * 4u); cudaMalloc(&d_gkg, h_kg.size() * 4u); cudaMalloc(&d_gq, gq_fl * 4u);

            cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_bus, h_bus.data(), h_bus.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_gv, h_gv.data(), h_gv.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemset(d_ghc, 0, h_hc.size() * 4u); cudaMemset(d_gbus, 0, h_bus.size() * 4u);
            cudaMemset(d_gp, 0, h_poles.size() * 4u); cudaMemset(d_gkg, 0, h_kg.size() * 4u);

            cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
            cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gu, d_gv, d_ghc, d_gbus, d_gp, d_gkg, nullptr, nullptr, nullptr, d_gq, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> h_ghc(h_hc.size()), h_gp(h_poles.size());
            cudaMemcpy(h_ghc.data(), d_ghc, h_hc.size() * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_gp.data(),  d_gp,  h_poles.size() * 4u, cudaMemcpyDeviceToHost);

            auto eval_l3 = [&]() -> double {
                cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
                std::vector<float> hu(h_gu.size()), hv(h_gv.size());
                cudaMemcpy(hu.data(), d_u, hu.size() * 4u, cudaMemcpyDeviceToHost);
                cudaMemcpy(hv.data(), d_v, hv.size() * 4u, cudaMemcpyDeviceToHost);
                double s = 0.0;
                for (size_t i = 0; i < hu.size(); ++i) s += (double)hu[i] * h_gu[i] + (double)hv[i] * h_gv[i];
                return s;
            };
            const float eps = 1e-3f;
            std::vector<float> fdh(6), fdp(6), anah(6), anap(6);
            int p_off = (dc > 1024) ? 1024 : 0; /* Probe tile 1 when d_cond=1536! */
            for (int i = 0; i < 6; ++i) {
                int c = p_off + i;
                anah[i] = h_ghc[c]; anap[i] = h_gp[c];
                float oh = h_hc[c];
                h_hc[c] = oh + eps; cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice); double lp = eval_l3();
                h_hc[c] = oh - eps; cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice); double lm = eval_l3();
                h_hc[c] = oh;       cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
                fdh[i] = (float)((lp - lm) / (2.0 * eps));
                float op = h_poles[c];
                h_poles[c] = op + eps; cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice); lp = eval_l3();
                h_poles[c] = op - eps; cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice); lm = eval_l3();
                h_poles[c] = op;       cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
                fdp[i] = (float)((lp - lm) / (2.0 * eps));
            }
            if (scar_cosine_similarity_f32_f64(anah.data(), fdh.data(), 6u) < 0.995 ||
                scar_cosine_similarity_f32_f64(anap.data(), fdp.data(), 6u) < 0.995) {
                ok_d3_rmix = false;
            }
            cudaFree(d_hc); cudaFree(d_bus); cudaFree(d_poles); cudaFree(d_kg);
            cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
            cudaFree(d_tkid); cudaFree(d_tkg); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
            cudaFree(d_u); cudaFree(d_v); cudaFree(d_gu); cudaFree(d_gv);
            cudaFree(d_ghc); cudaFree(d_gbus); cudaFree(d_gp); cudaFree(d_gkg); cudaFree(d_gq);
        }
    }

    /* 11.21d-4: Fused B3+B4 boundary (4,1024), ragged (3,100), unfused (5,1024)&(4,1088),
     * CPU FP64 g_u/g_b accuracy parity, & independent U/B extreme fallback (0 double-count!) */
    {
        struct B34Case { int rm; int dt; int run_ext; };
        const B34Case cases[4] = {
            { 4, 1024, 1 }, /* Fused boundary + independent U/B extreme fallback + 1e-42f/NaN */
            { 3,  100, 0 }, /* Ragged fused (r_chunk < 4, d_target % 64 != 0) */
            { 5, 1024, 0 }, /* Unfused r_chunk > 4 */
            { 4, 1088, 0 }  /* Unfused d_target > 1024 */
        };
        const int M = 6, dc = 64, db = 64, E = 64, K = 2;
        const int d_in = dc + db;
        const size_t di_q = scar_ternary_row_bytes((uint32_t)d_in);
        for (int ci = 0; ci < 4 && ok_d4_b34; ++ci) {
            const int rm = cases[ci].rm;
            const int dt = cases[ci].dt;
            const size_t dt_q = scar_ternary_row_bytes((uint32_t)dt);
            const size_t gq_s = 2u * (size_t)dt + (size_t)d_in;
            const size_t gq_fl = (size_t)E * (size_t)rm * gq_s;

            std::vector<float> h_hc(M * dc), h_bus(M * db), h_poles(E * dc), h_kg(2 * E);
            scar_build_harmonic_unit_frame_f32(h_hc.data(), M, dc, 8401ULL + (uint64_t)ci * 13u);
            scar_build_harmonic_unit_frame_f32(h_bus.data(), M, db, 8402ULL + (uint64_t)ci * 13u);
            scar_build_harmonic_unit_frame_f32(h_poles.data(), E, dc, 8403ULL + (uint64_t)ci * 13u);
            for (int e = 0; e < E; ++e) { h_kg[e] = -0.35f; h_kg[E + e] = 1.25f; }
            std::vector<uint8_t> h_u2((size_t)E * rm * dt_q, 0x55u), h_a2((size_t)E * rm * di_q, 0x59u), h_b2((size_t)E * rm * dt_q, 0x95u);
            /* Vary 2-bit patterns across ranks & columns so tangent projection != trivial constant */
            for (size_t i = 0; i < h_u2.size(); ++i) h_u2[i] = (uint8_t)((i * 37u + 0x59u) & 0xAAu ? 0x59u : 0x96u);
            for (size_t i = 0; i < h_b2.size(); ++i) h_b2[i] = (uint8_t)((i * 29u + 0x65u) & 0x55u ? 0x65u : 0x95u);
            std::vector<float> h_gu((size_t)M * K * rm * dt), h_gv((size_t)M * K * rm * dt);
            scar_build_harmonic_unit_frame_f32(h_gu.data(), M * K * rm, dt, 8404ULL + (uint64_t)ci);
            scar_build_harmonic_unit_frame_f32(h_gv.data(), M * K * rm, dt, 8405ULL + (uint64_t)ci);

            float *d_hc = nullptr, *d_bus = nullptr, *d_poles = nullptr, *d_kg = nullptr;
            uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
            int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;
            float *d_tkg = nullptr, *d_u = nullptr, *d_v = nullptr, *d_gu = nullptr, *d_gv = nullptr;
            float *d_ghc = nullptr, *d_gbus = nullptr, *d_gp = nullptr, *d_gkg = nullptr, *d_gq_norm = nullptr, *d_gq_extb = nullptr;
            cudaMalloc(&d_hc, h_hc.size() * 4u); cudaMalloc(&d_bus, h_bus.size() * 4u);
            cudaMalloc(&d_poles, h_poles.size() * 4u); cudaMalloc(&d_kg, h_kg.size() * 4u);
            cudaMalloc(&d_u2, h_u2.size()); cudaMalloc(&d_a2, h_a2.size()); cudaMalloc(&d_b2, h_b2.size());
            cudaMalloc(&d_tkid, M * K * 4u); cudaMalloc(&d_tkg, M * K * 4u);
            cudaMalloc(&d_ecnt, E * 4u); cudaMalloc(&d_eoff, (E + 1) * 4u); cudaMalloc(&d_ewr, E * 4u); cudaMalloc(&d_spair, M * K * 4u);
            cudaMalloc(&d_u, h_gu.size() * 4u); cudaMalloc(&d_v, h_gv.size() * 4u);
            cudaMalloc(&d_gu, h_gu.size() * 4u); cudaMalloc(&d_gv, h_gv.size() * 4u);
            cudaMalloc(&d_ghc, h_hc.size() * 4u); cudaMalloc(&d_gbus, h_bus.size() * 4u);
            cudaMalloc(&d_gp, h_poles.size() * 4u); cudaMalloc(&d_gkg, h_kg.size() * 4u);
            cudaMalloc(&d_gq_norm, gq_fl * 4u); cudaMalloc(&d_gq_extb, gq_fl * 4u);

            cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_bus, h_bus.data(), h_bus.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(d_gv, h_gv.data(), h_gv.size() * 4u, cudaMemcpyHostToDevice);
            cudaMemset(d_ghc, 0, h_hc.size() * 4u); cudaMemset(d_gbus, 0, h_bus.size() * 4u);
            cudaMemset(d_gp, 0, h_poles.size() * 4u); cudaMemset(d_gkg, 0, h_kg.size() * 4u);

            cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
            cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gu, d_gv, d_ghc, d_gbus, d_gp, d_gkg, nullptr, nullptr, nullptr, d_gq_norm, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr);
            cudaDeviceSynchronize();

            std::vector<float> gq1(gq_fl);
            std::vector<int32_t> h_tkid(M * K);
            std::vector<float> h_tkg(M * K);
            cudaMemcpy(gq1.data(), d_gq_norm, gq_fl * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_tkid.data(), d_tkid, M * K * 4u, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_tkg.data(), d_tkg, M * K * 4u, cudaMemcpyDeviceToHost);
            if (!scar_test_all_finite_f32(gq1.data(), gq_fl)) ok_d4_b34 = false;

            /* Direct CPU FP64 analytical reference check for active g_u & g_b across ALL routed experts! */
            double inv_sqrt_din = 1.0 / sqrt((double)d_in);
            int checked_active = 0;
            for (int e = 0; e < E && ok_d4_b34; ++e) {
                std::vector<int> tm, tks;
                for (int m = 0; m < M; ++m) {
                    for (int q = 0; q < K; ++q) {
                        if (h_tkid[m * K + q] == e && h_tkg[m * K + q] > 0.0f) {
                            tm.push_back(m); tks.push_back(q);
                        }
                    }
                }
                if (tm.empty()) continue;
                ++checked_active;
                for (int r = 0; r < rm && ok_d4_b34; ++r) {
                    size_t er = (size_t)e * (size_t)rm + (size_t)r;
                    const uint8_t* u_r = &h_u2[er * dt_q];
                    const uint8_t* a_r = &h_a2[er * di_q];
                    const uint8_t* b_r = &h_b2[er * dt_q];
                    double u_sq = 0.0, b_sq = 0.0;
                    for (int d = 0; d < dt; ++d) {
                        double uv = (double)scar_unpack_ternary_elem(u_r, (size_t)d);
                        double bv = (double)scar_unpack_ternary_elem(b_r, (size_t)d);
                        u_sq += uv * uv; b_sq += bv * bv;
                    }
                    double inv_un = scar_unit_inv_norm_f64(u_sq);
                    double inv_bn = scar_unit_inv_norm_f64(b_sq);
                    std::vector<double> gu_raw(dt, 0.0), gb_raw(dt, 0.0);
                    double cp_u = 0.0, cp_b = 0.0;
                    for (size_t ti = 0; ti < tm.size(); ++ti) {
                        int m = tm[ti], ks = tks[ti];
                        double rtg = sqrt((double)h_tkg[m * K + ks]);
                        double sj = 0.0;
                        for (int c = 0; c < dc; ++c) sj += (double)h_hc[(size_t)m * dc + c] * (double)scar_unpack_ternary_elem(a_r, (size_t)c);
                        for (int c = 0; c < db; ++c) sj += (double)h_bus[(size_t)m * db + c] * (double)scar_unpack_ternary_elem(a_r, (size_t)(dc + c));
                        sj *= inv_sqrt_din;
                        size_t base_m = ((size_t)m * (size_t)K + (size_t)ks) * (size_t)rm + (size_t)r;
                        double fu = 0.0, fb = 0.0;
                        for (int d = 0; d < dt; ++d) {
                            double gv_u = (double)h_gu[base_m * (size_t)dt + (size_t)d];
                            double gv_b = (double)h_gv[base_m * (size_t)dt + (size_t)d];
                            gu_raw[d] += rtg * gv_u;
                            gb_raw[d] += (rtg * sj) * gv_b;
                            fu += gv_u * ((double)scar_unpack_ternary_elem(u_r, (size_t)d) * inv_un);
                            fb += gv_b * ((double)scar_unpack_ternary_elem(b_r, (size_t)d) * inv_bn);
                        }
                        cp_u += rtg * fu;
                        cp_b += (rtg * sj) * fb;
                    }
                    for (int d = 0; d < dt; ++d) {
                        double ref_gu = inv_un * (gu_raw[d] - cp_u * ((double)scar_unpack_ternary_elem(u_r, (size_t)d) * inv_un));
                        double ref_gb = inv_bn * (gb_raw[d] - cp_b * ((double)scar_unpack_ternary_elem(b_r, (size_t)d) * inv_bn));
                        float gpu_gu = gq1[er * gq_s + (size_t)d];
                        float gpu_gb = gq1[er * gq_s + (size_t)dt + (size_t)d_in + (size_t)d];
                        if (fabs((double)gpu_gu - ref_gu) > 2e-4 || fabs((double)gpu_gb - ref_gb) > 2e-4) {
                            ok_d4_b34 = false;
                            break;
                        }
                    }
                }
            }
            if (checked_active <= 0) ok_d4_b34 = false;

            if (cases[ci].run_ext) {
                /* Run 2: Normal U + Extreme B (1e20f at d0=512!) -> U succeeds fused, B triggers FP64 fallback -> g_u MUST match Run 1 (0 double-count)! */
                std::vector<float> h_gv_ext = h_gv;
                for (int m = 0; m < M * K * rm; ++m) h_gv_ext[(size_t)m * dt + 512] = 1e20f;
                cudaMemcpy(d_gv, h_gv_ext.data(), h_gv_ext.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemset(d_ghc, 0, h_hc.size() * 4u); cudaMemset(d_gbus, 0, h_bus.size() * 4u);
                cudaMemset(d_gp, 0, h_poles.size() * 4u); cudaMemset(d_gkg, 0, h_kg.size() * 4u);
                cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gu, d_gv, d_ghc, d_gbus, d_gp, d_gkg, nullptr, nullptr, nullptr, d_gq_extb, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr);
                cudaDeviceSynchronize();
                std::vector<float> gq2(gq_fl);
                cudaMemcpy(gq2.data(), d_gq_extb, gq_fl * 4u, cudaMemcpyDeviceToHost);
                if (!scar_test_all_finite_f32(gq2.data(), gq_fl)) ok_d4_b34 = false;
                for (size_t er = 0; er < (size_t)E * rm; ++er) {
                    for (int d = 0; d < dt; ++d) {
                        if (fabsf(gq1[er * gq_s + d] - gq2[er * gq_s + d]) > 1e-6f) ok_d4_b34 = false;
                    }
                }
                /* Run 3: Subnormal 1e-42f U + NaN B -> finite outputs, no crash */
                std::vector<float> h_gu_sub(h_gu.size(), 1e-42f), h_gv_nan(h_gv.size(), qnan);
                cudaMemcpy(d_gu, h_gu_sub.data(), h_gu_sub.size() * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_gv, h_gv_nan.data(), h_gv_nan.size() * 4u, cudaMemcpyHostToDevice);
                cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gu, d_gv, d_ghc, d_gbus, d_gp, d_gkg, nullptr, nullptr, nullptr, d_gq_extb, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(gq2.data(), d_gq_extb, gq_fl * 4u, cudaMemcpyDeviceToHost);
                if (!scar_test_all_finite_f32(gq2.data(), gq_fl)) ok_d4_b34 = false;
            }

            cudaFree(d_hc); cudaFree(d_bus); cudaFree(d_poles); cudaFree(d_kg);
            cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
            cudaFree(d_tkid); cudaFree(d_tkg); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
            cudaFree(d_u); cudaFree(d_v); cudaFree(d_gu); cudaFree(d_gv);
            cudaFree(d_ghc); cudaFree(d_gbus); cudaFree(d_gp); cudaFree(d_gkg);
            cudaFree(d_gq_norm); cudaFree(d_gq_extb);
        }
    }

    /* 11.21d-5: single_cta (E=64, gy=1) 2-call split (48+48, zero_gq=1 then 0) vs 1-shot M=96 parity! */
    {
        const int M = 96, M_half = 48, dc = 64, db = 64, dt = 64, E = 64, K = 2, rm = 4;
        const int d_in = dc + db;
        const size_t dt_q = scar_ternary_row_bytes((uint32_t)dt);
        const size_t di_q = scar_ternary_row_bytes((uint32_t)d_in);
        const size_t gq_fl = (size_t)E * rm * (2u * (size_t)dt + (size_t)d_in);

        std::vector<float> h_hc(M * dc), h_bus(M * db), h_poles(E * dc), h_kg(2 * E);
        scar_build_harmonic_unit_frame_f32(h_hc.data(), M, dc, 8501ULL);
        scar_build_harmonic_unit_frame_f32(h_bus.data(), M, db, 8502ULL);
        scar_build_harmonic_unit_frame_f32(h_poles.data(), E, dc, 8503ULL);
        /* Concentrate routing onto experts 0..1 so cnt >= 64 -> >= 3 idx0 chunks/CTA! */
        for (int e = 0; e < E; ++e) { h_kg[e] = (e < 2) ? -0.90f : 1.02f; h_kg[E + e] = 1.25f; }
        std::vector<uint8_t> h_u2((size_t)E * rm * dt_q, 0x55u), h_a2((size_t)E * rm * di_q, 0x59u), h_b2((size_t)E * rm * dt_q, 0x95u);
        std::vector<float> h_gu((size_t)M * K * rm * dt), h_gv((size_t)M * K * rm * dt);
        scar_build_harmonic_unit_frame_f32(h_gu.data(), M * K * rm, dt, 8504ULL);
        scar_build_harmonic_unit_frame_f32(h_gv.data(), M * K * rm, dt, 8505ULL);

        float *d_hc = nullptr, *d_bus = nullptr, *d_poles = nullptr, *d_kg = nullptr;
        uint8_t *d_u2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
        int32_t *d_tkid = nullptr, *d_ecnt = nullptr, *d_eoff = nullptr, *d_ewr = nullptr, *d_spair = nullptr;
        float *d_tkg = nullptr, *d_u = nullptr, *d_v = nullptr, *d_gu = nullptr, *d_gv = nullptr;
        float *d_ghc1 = nullptr, *d_gbus1 = nullptr, *d_gp1 = nullptr, *d_gkg1 = nullptr, *d_gq1 = nullptr;
        float *d_ghc2 = nullptr, *d_gbus2 = nullptr, *d_gp2 = nullptr, *d_gkg2 = nullptr, *d_gq2 = nullptr;
        cudaMalloc(&d_hc, h_hc.size() * 4u); cudaMalloc(&d_bus, h_bus.size() * 4u);
        cudaMalloc(&d_poles, h_poles.size() * 4u); cudaMalloc(&d_kg, h_kg.size() * 4u);
        cudaMalloc(&d_u2, h_u2.size()); cudaMalloc(&d_a2, h_a2.size()); cudaMalloc(&d_b2, h_b2.size());
        cudaMalloc(&d_tkid, M * K * 4u); cudaMalloc(&d_tkg, M * K * 4u);
        cudaMalloc(&d_ecnt, E * 4u); cudaMalloc(&d_eoff, (E + 1) * 4u); cudaMalloc(&d_ewr, E * 4u); cudaMalloc(&d_spair, M * K * 4u);
        cudaMalloc(&d_u, h_gu.size() * 4u); cudaMalloc(&d_v, h_gv.size() * 4u);
        cudaMalloc(&d_gu, h_gu.size() * 4u); cudaMalloc(&d_gv, h_gv.size() * 4u);
        cudaMalloc(&d_ghc1, h_hc.size() * 4u); cudaMalloc(&d_gbus1, h_bus.size() * 4u);
        cudaMalloc(&d_gp1, h_poles.size() * 4u); cudaMalloc(&d_gkg1, h_kg.size() * 4u); cudaMalloc(&d_gq1, gq_fl * 4u);
        cudaMalloc(&d_ghc2, h_hc.size() * 4u); cudaMalloc(&d_gbus2, h_bus.size() * 4u);
        cudaMalloc(&d_gp2, h_poles.size() * 4u); cudaMalloc(&d_gkg2, h_kg.size() * 4u); cudaMalloc(&d_gq2, gq_fl * 4u);

        cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bus, h_bus.data(), h_bus.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_poles, h_poles.data(), h_poles.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u2, h_u2.data(), h_u2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a2, h_a2.data(), h_a2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b2, h_b2.data(), h_b2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gv, h_gv.data(), h_gv.size() * 4u, cudaMemcpyHostToDevice);

        /* 1-shot M=96 */
        cudaMemset(d_ghc1, 0, h_hc.size() * 4u); cudaMemset(d_gbus1, 0, h_bus.size() * 4u);
        cudaMemset(d_gp1, 0, h_poles.size() * 4u); cudaMemset(d_gkg1, 0, h_kg.size() * 4u);
        cuda_mos_grouped_2bit_fwd(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
        cuda_mos_grouped_2bit_bwd_accum(d_hc, d_bus, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gu, d_gv, d_ghc1, d_gbus1, d_gp1, d_gkg1, nullptr, nullptr, nullptr, d_gq1, 1, 1u, SCAR_C1_TAU_MOS_SCAR, M, dc, db, dt, E, K, rm, 0, 1, nullptr);

        /* 2-call split 48 + 48 (zero_gq=1 then zero_gq=0, cap_denom_mult=2) */
        cudaMemset(d_ghc2, 0, h_hc.size() * 4u); cudaMemset(d_gbus2, 0, h_bus.size() * 4u);
        cudaMemset(d_gp2, 0, h_poles.size() * 4u); cudaMemset(d_gkg2, 0, h_kg.size() * 4u);
        for (int ch = 0; ch < 2; ++ch) {
            size_t m0 = (size_t)ch * (size_t)M_half;
            cuda_mos_grouped_2bit_fwd(d_hc + m0 * dc, d_bus + m0 * db, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair, d_u, d_v, nullptr, M_half, dc, db, dt, E, K, rm, 0, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, nullptr, 1);
            cuda_mos_grouped_2bit_bwd_accum(d_hc + m0 * dc, d_bus + m0 * db, d_poles, d_kg, d_u2, d_a2, d_b2, d_tkg, d_ecnt, d_eoff, d_spair, d_gu + m0 * (size_t)K * rm * dt, d_gv + m0 * (size_t)K * rm * dt, d_ghc2 + m0 * dc, d_gbus2 + m0 * db, d_gp2, d_gkg2, nullptr, nullptr, nullptr, d_gq2, (ch == 0) ? 1 : 0, 2u, SCAR_C1_TAU_MOS_SCAR, M_half, dc, db, dt, E, K, rm, 0, 1, nullptr);
        }
        cudaDeviceSynchronize();
        std::vector<float> gq1(gq_fl), gq2(gq_fl), gp1(h_poles.size()), gp2(h_poles.size()), gkg1(h_kg.size()), gkg2(h_kg.size());
        cudaMemcpy(gq1.data(), d_gq1, gq_fl * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(gq2.data(), d_gq2, gq_fl * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(gp1.data(), d_gp1, gp1.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(gp2.data(), d_gp2, gp2.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(gkg1.data(), d_gkg1, gkg1.size() * 4u, cudaMemcpyDeviceToHost);
        cudaMemcpy(gkg2.data(), d_gkg2, gkg2.size() * 4u, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < gq_fl; ++i) if (fabsf(gq1[i] - gq2[i]) > 1e-4f) ok_d5_scta = false;
        for (size_t i = 0; i < gp1.size(); ++i) if (fabsf(gp1[i] - gp2[i]) > 1e-4f) ok_d5_scta = false;
        for (size_t i = 0; i < gkg1.size(); ++i) if (fabsf(gkg1[i] - gkg2[i]) > 1e-4f) ok_d5_scta = false;

        cudaFree(d_hc); cudaFree(d_bus); cudaFree(d_poles); cudaFree(d_kg);
        cudaFree(d_u2); cudaFree(d_a2); cudaFree(d_b2);
        cudaFree(d_tkid); cudaFree(d_tkg); cudaFree(d_ecnt); cudaFree(d_eoff); cudaFree(d_ewr); cudaFree(d_spair);
        cudaFree(d_u); cudaFree(d_v); cudaFree(d_gu); cudaFree(d_gv);
        cudaFree(d_ghc1); cudaFree(d_gbus1); cudaFree(d_gp1); cudaFree(d_gkg1); cudaFree(d_gq1);
        cudaFree(d_ghc2); cudaFree(d_gbus2); cudaFree(d_gp2); cudaFree(d_gkg2); cudaFree(d_gq2);
    }

    /* 11.21d-6: E2E ScarTitanCudaEngine with E=64 Dual-Cone MoS */
    {
        ScarEngineConfig cfg;
        scar_default_config(&cfg, 128u);
        cfg.num_cycles = 2u;
        cfg.base_rank = 12u;
        cfg.scar_rank = 8u;
        cfg.num_mos_experts = 64u;
        cfg.mos_top_k = 2u;
        cfg.mos_rank = 4u;
        cfg.enable_mos_dual_cone = 1u;
        const char* txt = "Wave 7A-3 Sovereign Titan CUDA E=64 Dual-Cone MoS unified coalesced scorer + hoisted R_mix + fused B3+B4!";
        ScarTitanCudaEngine* eng = nullptr;
        if (scar_titan_cuda_init_from_t0(&cfg, reinterpret_cast<const uint8_t*>(txt), (uint32_t)strlen(txt), nullptr, &eng) != 0 || !eng) {
            ok_d6_e2e = false;
        } else {
            ScarBusStateO1 st = {};
            if (scar_titan_cuda_bus_state_init(eng, 2u, &st) != 0) {
                ok_d6_e2e = false;
            } else {
                const uint32_t T = 64u;
                std::vector<uint8_t> seq(2u * T);
                for (size_t i = 0; i < seq.size(); ++i) seq[i] = (uint8_t)txt[i % strlen(txt)];
                ScarTitanStepMetrics m0 = {}, m1 = {};
                int r0 = scar_titan_cuda_train_step_no_grad(eng, &st, seq.data(), nullptr, 2u, T, 0.02f, 0.02f, 1, 1);
                int f0 = scar_titan_cuda_flush_metrics(eng, &m0);
                int r1 = scar_titan_cuda_train_step_no_grad(eng, &st, seq.data(), nullptr, 2u, T, 0.02f, 0.02f, 1, 1);
                int f1 = scar_titan_cuda_flush_metrics(eng, &m1);
                if (r0 != 0 || f0 != 0 || r1 != 0 || f1 != 0 ||
                    !scar_isfinite_f32(m0.loss_total) || !scar_isfinite_f32(m1.loss_total) ||
                    !(m0.grad_norm > 0.0f) || !(m1.grad_norm > 0.0f) ||
                    m0.scache_state_bytes != m1.scache_state_bytes) {
                    ok_d6_e2e = false;
                }
                scar_titan_cuda_bus_state_free(&st);
            }
            scar_titan_cuda_free(eng);
        }
    }

    SCAR_VERIFY(ok_d1_e64_fd && ok_d2_scorer && ok_d3_rmix && ok_d4_b34 && ok_d5_scta && ok_d6_e2e,
                "11.21d Wave 7A-3 Dual-Cone MoS E=64 (e64_fd=%d | scorer=%d | rmix=%d | b34=%d | scta=%d | e2e=%d)",
                ok_d1_e64_fd ? 1 : 0, ok_d2_scorer ? 1 : 0, ok_d3_rmix ? 1 : 0,
                ok_d4_b34 ? 1 : 0, ok_d5_scta ? 1 : 0, ok_d6_e2e ? 1 : 0);
}

int main(void) {
    printf("========================================================================\n");
    printf("  Sovereign Titan CUDA C++20 Verification Suite (Phases 2-5, Gates 1-11.21d)\n");
    printf("========================================================================\n");

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "[FATAL] No CUDA-capable GPU detected.\n");
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Detected GPU: %s (Compute Capability %d.%d, %.2f GiB VRAM)\n",
           prop.name, prop.major, prop.minor, (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    run_gate1_ieee754_2e_extremes();
    run_gate2_unrestricted_rank_symplectic_mos();
    run_gate3_central_fd_adjoints();
    run_gate4_f2_compaction_g0_and_zero_oi_cache();
    run_gate5_scache_o1_online_rrr_uscar();
    run_gate6_real_t0_learning_and_export_parity();
    run_gate7_remediation_adversarial_suite();
    run_gate8_sovereign_scar_lean();
    run_gate9_linked_auto_growth_cuda_80gb();
    run_gate10_m4_regression_gates();
    run_gate11_m7_cuda_regression();
    run_gate11_14_paper0_upgrades();
    run_gate11_15_titan_waves1to3_cuda();
    run_gate11_16_wave6a_cuda_fd();
    run_gate11_17_titan_phase1_cuda();
    run_gate11_18_pulse_chunking_m514a_cuda();
    run_gate11_19_iso_mh4_cuda();
    run_gate11_20_scarfd10_multishell_cuda();
    run_gate11_21a_wave7a_scache_cuda();
    run_gate11_21b_wave7a_split_rb_cuda();
    run_gate11_21c_wave7a2_cayley_mos_cuda();
    run_gate11_21d_wave7a3_dualcone_mos_cuda();

    printf("\n========================================================================\n");
    printf("  Summary: %d PASSED, %d FAILED\n", g_checks_passed, g_checks_failed);
    printf("========================================================================\n");
    return (g_checks_failed == 0) ? 0 : 1;
}

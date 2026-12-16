/*
 * bench_paper0_math.c
 *
 * Self-contained C11 numerical verification harness for Paper 0:
 *   "Unified Numerical Operators for Finite-Precision Geometry:
 *    Exact 2^E Equilibration, Gosset E8 Multi-Shell Quantization,
 *    Symplectic Cayley-Woodbury Flows, Oblique Projectors, and
 *    Sparse Tsallis-1.5 Simplices"
 *
 * Links exclusively against native/build/libscar_codec.{dylib,so} + libm.
 * Zero third-party dependencies, zero Gaussian primitives, deterministic seeds.
 * Emits 9 TSV tables in <out_dir>/ directly verifying Theorems 1--8.
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Non-disableable runtime assertion (immune to -DNDEBUG) */
#define SCAR_REQUIRE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FATAL ASSERTION FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

#include "scar_api.h"
#include "scar_codec_internal.h"
#include "scar_math_2e.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"
#include "scar_scientific_codec.h"

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void median_iqr(double* vals, int n, double* out_med, double* out_iqr) {
    qsort(vals, (size_t)n, sizeof(double), cmp_double);
    double med = (n & 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    double q25 = vals[(n * 25) / 100];
    double q75 = vals[(n * 75) / 100];
    *out_med = med;
    *out_iqr = q75 - q25;
}

static uint64_t next_u64(uint64_t* state) {
    *state += 0x9E3779B97F4A7C15ULL;
    return scar_splitmix64(*state);
}

/* Deterministic uniform double in (0, 1) via SplitMix64 (Zero-Gaussian) */
static double next_u01(uint64_t* state) {
    uint64_t r = next_u64(state);
    return ((double)(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static FILE* open_tsv(const char* out_dir, const char* name) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", out_dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        fprintf(stderr, "FATAL: path too long for %s\n", name);
        exit(1);
    }
    FILE* f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "FATAL: cannot open %s for writing\n", path);
        exit(1);
    }
    return f;
}

/* ============================================================================
 * EXP 1: Theorem 1 — Zero-ULP Two-Step 2^E Equilibration, FTZ Immunity,
 *        Bit-Exact uint64 ldexp, Bilateral Ruiz, and 2^E Unit-Sphere Pullback
 * ============================================================================ */
static void run_exp1_2e_bit_exact(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp1_2e_bit_exact.tsv");
    fprintf(f, "test_case\ttotal_checked\tbit_or_ulp_failures\tmax_abs_err\tmetric_detail\tpass\n");

    /* 1a. Exhaustive sweep across all 277 nonzero binary32 exponent bins (2^-149 .. FLT_MAX) */
    uint64_t rng = 0x1111222233334444ULL;
    uint64_t checked_bins = 0, ulp_fails = 0;
    int max_abs_e_half = 0;
    for (int e = -149; e <= 127; ++e) {
        for (int sample = 0; sample < 64; ++sample) {
            uint32_t mant = (uint32_t)(next_u64(&rng) & 0x007FFFFFu);
            float x;
            if (e < -126) {
                /* Construct exact subnormal with MSB at bit (e + 149) */
                int bit_pos = e + 149; /* 0..22 */
                uint32_t sub = (1u << bit_pos) | (mant & ((1u << bit_pos) - 1u));
                x = scar_bits_to_f32(sub);
            } else {
                uint32_t u = ((uint32_t)(e + 127) << 23) | mant;
                x = scar_bits_to_f32(u);
            }
            float s1, s2, inv1, inv2;
            int e_out, is_z;
            scar_pow2_scales_from_amax_2e(x, &s1, &s2, &inv1, &inv2, &e_out, &is_z);
            float scaled = (x * s1) * s2;
            float restored = (scaled * inv1) * inv2;
            int e1 = (-e_out) / 2;
            int e2 = (-e_out) - e1;
            if (abs(e1) > max_abs_e_half) max_abs_e_half = abs(e1);
            if (abs(e2) > max_abs_e_half) max_abs_e_half = abs(e2);
            /* Must land strictly in [1.0, 2.0) and restore bit-identically with 0 ULP! */
            if (is_z != 0 || e_out != e || !(scaled >= 1.0f && scaled < 2.0f) ||
                scar_f32_to_bits(restored) != scar_f32_to_bits(x)) {
                ++ulp_fails;
            }
            ++checked_bins;
        }
    }
    SCAR_REQUIRE(ulp_fails == 0 && max_abs_e_half == 75);
    fprintf(f, "pow2_2step_all_277_exp_bins\t%llu\t%llu\t0.000000e+00\tmax_half_exp=%d_le_126\t1\n",
            (unsigned long long)checked_bins, (unsigned long long)ulp_fails, max_abs_e_half);

    /* 1b. Bit-exact uint64 ldexp((double)v, exp2) verification across 120,000+ cases */
    uint64_t ldexp_checked = 0, ldexp_fails = 0;
    const int test_exps[] = {-1200, -1074, -1022, -950, -500, -149, -127, -1, 0, 1, 127, 500, 900, 1023, 1100};
    const int n_exps = (int)(sizeof(test_exps) / sizeof(test_exps[0]));
    /* Special edge binary32 values */
    const uint32_t edge_bits[] = {
        0x00000000u, 0x80000000u, /* +-0.0 */
        0x00000001u, 0x80000001u, /* +-2^-149 */
        0x00400000u, 0x007FFFFFu, /* subnormals */
        0x00800000u, 0x3F800000u, /* 2^-126, 1.0 */
        0x3FC00001u, 0x7F7FFFFFu, /* odd mantissa, FLT_MAX */
        0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, /* -FLT_MAX, +-Inf */
        0x7FC00000u, 0x7FC01234u  /* qNaN payloads */
    };
    const int n_edge = (int)(sizeof(edge_bits) / sizeof(edge_bits[0]));
    for (int i = 0; i < n_edge; ++i) {
        float v = scar_bits_to_f32(edge_bits[i]);
        for (int j = 0; j < n_exps; ++j) {
            int de = test_exps[j];
            uint64_t got = scar_core_f32_ldexp_to_f64_bits(v, de, 0);
            double ref_d = ldexp((double)v, de);
            uint64_t ref = scar_f64_to_bits(ref_d);
            int ok = 0;
            if (isnan(v)) {
                /* Quiet NaN preservation: quiet bit + sign bit + shifted 23-bit payload */
                uint64_t exp_nan = ((uint64_t)(edge_bits[i] >> 31) << 63) |
                                   0x7FF8000000000000ULL |
                                   ((uint64_t)(edge_bits[i] & 0x007FFFFFu) << 29);
                ok = (got == exp_nan);
            } else {
                ok = (got == ref);
            }
            if (!ok) ++ldexp_fails;
            ++ldexp_checked;
        }
    }
    for (int t = 0; t < 120000; ++t) {
        uint32_t ub = (uint32_t)(next_u64(&rng) & 0xFFFFFFFFu);
        if ((ub & 0x7F800000u) == 0x7F800000u) ub &= 0x7F7FFFFFu;
        float v = scar_bits_to_f32(ub);
        int de = (int)((next_u64(&rng) % 2401ULL)) - 1200;
        uint64_t got = scar_core_f32_ldexp_to_f64_bits(v, de, 0);
        uint64_t ref = scar_f64_to_bits(ldexp((double)v, de));
        if (got != ref) ++ldexp_fails;
        ++ldexp_checked;
    }
    SCAR_REQUIRE(ldexp_fails == 0);
    fprintf(f, "u64_ldexp_bit_exact\t%llu\t%llu\t0.000000e+00\trange=[-1200,+1200]_incl_subnormal_RNE\t1\n",
            (unsigned long long)ldexp_checked, (unsigned long long)ldexp_fails);

    /* 1c. Bilateral 2^E + FP16 monotonicity, RNE carry, and -0.0 preservation */
    uint64_t eq_checked = 0, eq_fails = 0;
    double prev_val = 0.0;
    for (int e = -300; e <= 130; ++e) {
        const double ms[5] = {1.0, 1.25, 1.5, 1.9990234375, 1.999999};
        for (int k = 0; k < 5; ++k) {
            double x = ldexp(ms[k], e);
            uint16_t mf16 = 0;
            int16_t e_out = 0;
            float mq = 0.0f;
            scar_equilibrate_amax_2e_f64_f16(x, &mf16, &e_out, &mq);
            double recon = ldexp((double)mq, (int)e_out);
            if (scar_decode_bilateral_equilibration_2e_f16(mf16, e_out, NULL) != 0 ||
                recon < prev_val || e_out < -300 || e_out > 130 || mf16 >= SCAR_FP16_TWO_BITS) {
                ++eq_fails;
            }
            prev_val = recon;
            ++eq_checked;
        }
    }
    /* Check -0.0 sign preservation in scar_unscale_bilateral_2e_f64 */
    float negz = scar_unscale_bilateral_2e_f64(-0.0, 1.5f, -200, 1.25f, -150);
    float sub_under = scar_unscale_bilateral_2e_f64(-1.0, 1.0f, -600, 1.0f, -500);
    if (scar_f32_to_bits(negz) != SCAR_IEEE_F32_NEG_ZERO_BITS ||
        scar_f32_to_bits(sub_under) != SCAR_IEEE_F32_NEG_ZERO_BITS) {
        ++eq_fails;
    }
    eq_checked += 2;
    SCAR_REQUIRE(eq_fails == 0);
    fprintf(f, "bilateral_2e_f64_f16_monotone\t%llu\t%llu\t0.000000e+00\texp=[-300,+130]_RNE_carry_neg0_ok\t1\n",
            (unsigned long long)eq_checked, (unsigned long long)eq_fails);

    /* 1d. Unit-sphere 2^E forward & pullback tangency across 73 decades vs naive FP32 */
    const double scales[] = {1e-38, 1e-20, 1e-6, 1.0, 1e6, 1e20, 1e35};
    const int n_sc = (int)(sizeof(scales) / sizeof(scales[0]));
    const int D = 64;
    float base_x[64], base_dy[64], u_ref[64], dx_ref[64];
    for (int i = 0; i < D; ++i) {
        base_x[i] = (float)(2.0 * next_u01(&rng) - 1.0);
        base_dy[i] = (float)(2.0 * next_u01(&rng) - 1.0);
    }
    scar_unit_row_2e_f32(base_x, u_ref, D, 1e-12f);
    scar_unit_row_bwd_2e_f32(base_x, u_ref, base_dy, dx_ref, D, 1e-12f);

    double max_u_err = 0.0, max_tan_dot = 0.0;
    int naive_fails = 0;
    for (int s = 0; s < n_sc; ++s) {
        float xs[64], u_s[64], dx_s[64];
        double naive_sq = 0.0;
        for (int i = 0; i < D; ++i) {
            xs[i] = (float)((double)base_x[i] * scales[s]);
            float nsq = xs[i] * xs[i];
            naive_sq += (double)nsq;
        }
        if (!(naive_sq > 0.0) || !isfinite(naive_sq)) ++naive_fails;
        scar_unit_row_2e_f32(xs, u_s, D, 1e-12f);
        scar_unit_row_bwd_2e_f32(xs, u_s, base_dy, dx_s, D, 1e-12f);
        double dot_ux = 0.0, nrm_dx = 0.0;
        for (int i = 0; i < D; ++i) {
            double ue = fabs((double)u_s[i] - (double)u_ref[i]);
            if (ue > max_u_err) max_u_err = ue;
            dot_ux += (double)u_s[i] * (double)dx_s[i];
            nrm_dx += (double)dx_s[i] * (double)dx_s[i];
        }
        double rel_tan = (nrm_dx > 0.0) ? fabs(dot_ux) / sqrt(nrm_dx) : 0.0;
        if (rel_tan > max_tan_dot) max_tan_dot = rel_tan;
        SCAR_REQUIRE(rel_tan < 1e-5);
    }
    SCAR_REQUIRE(max_u_err < 1e-6 && naive_fails >= 3);
    fprintf(f, "unit_row_2e_73dec_pullback\t%d\t0\t%.6e\tmax_tan=%.3e;naive_fp32_fails=%d/%d\t1\n",
            n_sc, max_u_err, max_tan_dot, naive_fails, n_sc);
    fclose(f);
}

/* ============================================================================
 * EXP 2: Theorem 2 — O(8) Conway-Sloane Exactness, H_8 Dead-Zone Theorem
 *        (225/240 = 93.75%), and Dyadic 0-ULP E8-MultiShell SQNR & Efficiency
 * ============================================================================ */
static void run_exp2_e8_deadzone_multishell(const char* out_dir) {
    float lut[256][8];
    scar_build_canonical_e8_lut256(lut);

    /* 2a. Verify O(8) Conway-Sloane matches brute-force Euclidean optimum across 200,000 vectors */
    uint64_t rng = 0x2222333344445555ULL;
    uint64_t cs_checked = 0, cs_subopt = 0;
    const double test_amps[5] = {1e-20, 0.5, 2.0, 1e7, 1e37};
    for (int t = 0; t < 200000; ++t) {
        float x[8];
        double amp = test_amps[t % 5];
        for (int k = 0; k < 8; ++k) {
            x[k] = (float)((2.0 * next_u01(&rng) - 1.0) * amp);
        }
        uint8_t c_cs = scar_core_conway_sloane_encode_vec8(x);
        uint8_t c_bf = scar_encode_e8_vec8(x, (const float (*)[8])lut);
        /* Compare exact score = <x, u> - 0.5 ||u||^2 in FP64 */
        double s_cs = 0.0, s_bf = 0.0, n_cs = 0.0, n_bf = 0.0;
        for (int k = 0; k < 8; ++k) {
            double xd = (double)x[k];
            double u1 = (double)lut[c_cs][k];
            double u2 = (double)lut[c_bf][k];
            s_cs += xd * u1; n_cs += u1 * u1;
            s_bf += xd * u2; n_bf += u2 * u2;
        }
        double obj_cs = s_cs - 0.5 * n_cs;
        double obj_bf = s_bf - 0.5 * n_bf;
        double tol = 1e-5 * (fabs(obj_bf) + 1.0);
        if (obj_cs + tol < obj_bf) ++cs_subopt;
        ++cs_checked;
    }
    SCAR_REQUIRE(cs_subopt == 0);

    /* 2b. Verify H_8 Dead-Zone Theorem across all 240 E8 minimal root rays */
    int dead_rays = 0, alive_rays = 0;
    double max_rho_err = 0.0, mean_rho_c = 0.0;
    const double rho_crit_theory = 5.0 / sqrt(2.0);
    for (int r = 1; r <= 240; ++r) {
        double nrm = sqrt(8.0);
        int ever_h8 = 0;
        for (int step = 1; step <= 2000; ++step) {
            double rho = (step <= 1000) ? (0.01 * (double)step) : (10.0 + 0.1 * (double)(step - 1000));
            float x[8];
            for (int k = 0; k < 8; ++k) x[k] = (float)(rho * (double)lut[r][k] / nrm);
            uint8_t c = scar_core_conway_sloane_encode_vec8(x);
            if (c >= 241u) {
                ever_h8 = 1;
                break;
            }
        }
        if (ever_h8) {
            ++alive_rays;
            /* Bisect exact transition radius on every alive ray */
            double lo = 3.0, hi = 4.0;
            for (int it = 0; it < 40; ++it) {
                double mid = 0.5 * (lo + hi);
                float x[8];
                for (int k = 0; k < 8; ++k) x[k] = (float)(mid * (double)lut[r][k] / nrm);
                if (scar_core_conway_sloane_encode_vec8(x) >= 241u) hi = mid;
                else lo = mid;
            }
            double rho_r = 0.5 * (lo + hi);
            double r_err = fabs(rho_r - rho_crit_theory);
            SCAR_REQUIRE(r_err < 1e-5);
            if (r_err > max_rho_err) max_rho_err = r_err;
            mean_rho_c += rho_r;
        } else {
            ++dead_rays;
        }
    }
    SCAR_REQUIRE(dead_rays == 225 && alive_rays == 15);
    mean_rho_c /= (double)alive_rays;

    /* 2c. Quantization SQNR & radial efficiency: E8 1-shell vs E8+H8 vs Dyadic 0-ULP E8-MultiShell vs D4 VQ4 */
    /* Generate 100,000 deterministic 8D vectors under 3 zero-Gaussian radial distributions:
     *   (i)   fwht_isotropic: FWHT-64 applied to uniform [-sqrt(3), sqrt(3)] (unit variance, near-isotropic)
     *   (ii)  laplace_heavy:  signed -log(u)/sqrt(2) (unit variance, heavy-tailed)
     *   (iii) burst_mix_3x:   intra-block 3x burst on octade 0 of 8 (12.5% of octades), 1x on octades 1..7 */
    static const double ms_shells[4] = {0.50, 0.8125, 1.125, 1.625};
    /* Verify 0-ULP exactness of dyadic shells in FP16 and FP32 */
    for (int s = 0; s < 4; ++s) {
        uint16_t h16 = scar_f32_to_f16_bits((float)ms_shells[s]);
        float back = scar_f16_bits_to_f32(h16);
        SCAR_REQUIRE((double)back == ms_shells[s]);
    }

    FILE* f = open_tsv(out_dir, "exp2_e8_deadzone_multishell.tsv");
    fprintf(f, "section\tdistribution\tcodec\tbpp\tsqnr_db\tradial_eff\th8_hit_pct\textra_metric\n");
    fprintf(f, "cs_exactness\tall_5_scales\tConwaySloane_O8\t1.00\t0.0000\t1.000000\t0.0000\tchecked=%llu;subopt=%llu\n",
            (unsigned long long)cs_checked, (unsigned long long)cs_subopt);
    fprintf(f, "h8_deadzone\tall_240_roots\tE8_plus_H8\t1.00\t0.0000\t0.062500\t6.2500\tdead=%d/240(93.75%%);rho_c=%.6f(theory=%.6f;max_err=%.2e)\n",
            dead_rays, mean_rho_c, rho_crit_theory, max_rho_err);

    const char* dist_names[3] = {"fwht_isotropic", "laplace_heavy", "burst_mix_3x"};
    const int N_BLOCKS = 12500; /* 12,500 x 64 = 800,000 elements = 100,000 octades */
    scar_ensure_global_luts();
    const float (*d4_lut)[4] = scar_get_d4_lut256();

    for (int di = 0; di < 3; ++di) {
        uint64_t drng = 0x55550000ULL + (uint64_t)di * 0x1234567ULL;
        double sig_e = 0.0;
        double err_e8_1s = 0.0, err_e8_h8 = 0.0, err_e8_ms = 0.0, err_d4 = 0.0;
        double r_eff_1s_num = 0.0, r_eff_h8_num = 0.0, r_eff_ms_num = 0.0;
        uint64_t h8_hits = 0, total_oct = 0;

        for (int b = 0; b < N_BLOCKS; ++b) {
            float blk[64];
            for (int i = 0; i < 64; ++i) {
                double u = next_u01(&drng);
                if (di == 0) {
                    blk[i] = (float)((2.0 * u - 1.0) * sqrt(3.0));
                } else if (di == 1) {
                    double sgn = (next_u64(&drng) & 1ULL) ? 1.0 : -1.0;
                    blk[i] = (float)(sgn * (-log(u)) / sqrt(2.0));
                } else {
                    double sgn = (next_u64(&drng) & 1ULL) ? 1.0 : -1.0;
                    /* Intra-block 3x burst on octade 0 (12.5% of octades), 1x on octades 1..7 */
                    double mult = (i < 8) ? 3.0 : 1.0;
                    blk[i] = (float)(sgn * (0.2 + 1.4 * u) * mult);
                }
            }
            if (di == 0) {
                scar_fwht64_inplace(blk);
                for (int i = 0; i < 64; ++i) blk[i] *= 0.125f;
            }
            /* Compute block RMS for per-64 block scaling (exact Block-64 operational regime) */
            double blk_sq = 0.0;
            for (int i = 0; i < 64; ++i) blk_sq += (double)blk[i] * (double)blk[i];
            double blk_rms = sqrt(blk_sq / 64.0);
            if (blk_rms < 1e-12) continue;
            sig_e += blk_sq;

            /* Evaluate each of 8 octades inside the 64-element block */
            for (int oct = 0; oct < 8; ++oct) {
                float x[8];
                double xn2 = 0.0;
                for (int k = 0; k < 8; ++k) {
                    x[k] = (float)((double)blk[oct * 8 + k] / blk_rms);
                    xn2 += (double)x[k] * (double)x[k];
                }
                double x_rms = sqrt(xn2 / 8.0);
                ++total_oct;

                /* (1) E8+H8 canonical Conway-Sloane */
                uint8_t c_h8 = scar_core_conway_sloane_encode_vec8(x);
                if (c_h8 >= 241u) ++h8_hits;
                double e_h8 = 0.0, uh8_n2 = 0.0;
                for (int k = 0; k < 8; ++k) {
                    double u = (double)lut[c_h8][k];
                    double d = (double)blk[oct * 8 + k] - blk_rms * u;
                    e_h8 += d * d;
                    uh8_n2 += u * u;
                }
                err_e8_h8 += e_h8;
                double dr_h8 = x_rms - sqrt(uh8_n2 / 8.0);
                r_eff_h8_num += 8.0 * dr_h8 * dr_h8 * blk_rms * blk_rms;

                /* (2) E8 single-shell (0 + 240 roots only, no H8) */
                double best_1s = 0.0;
                int best_c1 = 0;
                for (int c = 1; c <= 240; ++c) {
                    double dot = 0.0;
                    for (int k = 0; k < 8; ++k) dot += (double)x[k] * (double)lut[c][k];
                    double sc = dot - 4.0;
                    if (sc > best_1s) { best_1s = sc; best_c1 = c; }
                }
                double e_1s = 0.0, u1_n2 = (best_c1 > 0) ? 8.0 : 0.0;
                for (int k = 0; k < 8; ++k) {
                    double d = (double)blk[oct * 8 + k] - blk_rms * (double)lut[best_c1][k];
                    e_1s += d * d;
                }
                err_e8_1s += e_1s;
                double dr_1s = x_rms - sqrt(u1_n2 / 8.0);
                r_eff_1s_num += 8.0 * dr_1s * dr_1s * blk_rms * blk_rms;

                /* (3) E8-MultiShell: 240 E8 roots x 4 dyadic 0-ULP shells {0.50, 0.8125, 1.125, 1.625} + 0x00 vacuum
                 * Exact directional root is invariant under positive radial scaling:
                 * maximize <x, u> over 240 roots via O(8) D8+Spinor, then pick exact optimal shell mu in {0.50,0.8125,1.125,1.625} or 0x00! */
                double best_dot_240 = 0.0;
                int best_r240 = 0;
                /* Use D8 + Spinor exact max dot (O(8)!) */
                int i1 = 0, i2 = 1;
                double ax[8], sum_abs = 0.0;
                for (int k = 0; k < 8; ++k) { ax[k] = fabs((double)x[k]); sum_abs += ax[k]; }
                if (ax[1] > ax[0]) { i1 = 1; i2 = 0; }
                for (int k = 2; k < 8; ++k) {
                    if (ax[k] > ax[i1]) { i2 = i1; i1 = k; }
                    else if (ax[k] > ax[i2]) { i2 = k; }
                }
                double dot_d8 = 2.0 * (ax[i1] + ax[i2]);
                int ia = (i1 < i2) ? i1 : i2, ib = (i1 < i2) ? i2 : i1;
                int pair_idx = (ia * (15 - ia)) / 2 + (ib - ia - 1);
                int s_bits = ((x[ia] < 0.0f) ? 2 : 0) | ((x[ib] < 0.0f) ? 1 : 0);
                best_dot_240 = dot_d8;
                best_r240 = 1 + 4 * pair_idx + s_bits;

                int mask = 0, pop = 0, min_idx = 0;
                double min_abs = ax[0];
                for (int k = 0; k < 8; ++k) {
                    if (x[k] < 0.0f) { mask |= (1 << k); pop ^= 1; }
                    if (ax[k] < min_abs) { min_abs = ax[k]; min_idx = k; }
                }
                double dot_sp = sum_abs - (pop ? 2.0 * min_abs : 0.0);
                if (dot_sp > best_dot_240) {
                    best_dot_240 = dot_sp;
                    int even_mask = pop ? (mask ^ (1 << min_idx)) : mask;
                    best_r240 = 113 + (even_mask >> 1);
                }

                double best_ms_score = 0.0; /* vacuum 0x00 */
                double best_mu = 0.0;
                for (int sh = 0; sh < 4; ++sh) {
                    double mu = ms_shells[sh];
                    double sc = mu * best_dot_240 - 4.0 * mu * mu;
                    if (sc > best_ms_score) {
                        best_ms_score = sc;
                        best_mu = mu;
                    }
                }
                double e_ms = 0.0;
                for (int k = 0; k < 8; ++k) {
                    double d = (double)blk[oct * 8 + k] - blk_rms * best_mu * (double)lut[best_r240][k];
                    e_ms += d * d;
                }
                err_e8_ms += e_ms;
                double dr_ms = x_rms - best_mu;
                r_eff_ms_num += 8.0 * dr_ms * dr_ms * blk_rms * blk_rms;
            }

            /* (4) D4 VQ4 (2.00 bpp, 5-shell canonical LUT256) at identical block RMS scale */
            for (int q = 0; q < 16; ++q) {
                float x4[4];
                for (int k = 0; k < 4; ++k) x4[k] = (float)((double)blk[q * 4 + k] / blk_rms);
                uint8_t c4 = scar_encode_d4_vec4(x4);
                for (int k = 0; k < 4; ++k) {
                    double d = (double)blk[q * 4 + k] - blk_rms * (double)d4_lut[c4][k];
                    err_d4 += d * d;
                }
            }
        }

        double sqnr_1s = 10.0 * log10(sig_e / err_e8_1s);
        double sqnr_h8 = 10.0 * log10(sig_e / err_e8_h8);
        double sqnr_ms = 10.0 * log10(sig_e / err_e8_ms);
        double sqnr_d4 = 10.0 * log10(sig_e / err_d4);
        double reff_1s = 1.0 - r_eff_1s_num / sig_e;
        double reff_h8 = 1.0 - r_eff_h8_num / sig_e;
        double reff_ms = 1.0 - r_eff_ms_num / sig_e;
        double h8_pct  = 100.0 * (double)h8_hits / (double)total_oct;

        SCAR_REQUIRE(sqnr_ms > sqnr_h8);
        fprintf(f, "sqnr\t%s\tE8_1shell\t1.00\t%.4f\t%.6f\t0.0000\tdelta_vs_1s=+0.0000dB\n",
                dist_names[di], sqnr_1s, reff_1s);
        fprintf(f, "sqnr\t%s\tE8_plus_H8\t1.00\t%.4f\t%.6f\t%.4f\tdelta_vs_1s=%+.4fdB\n",
                dist_names[di], sqnr_h8, reff_h8, h8_pct, sqnr_h8 - sqnr_1s);
        fprintf(f, "sqnr\t%s\tE8_MultiShell_0ULP\t1.25\t%.4f\t%.6f\t0.0000\tdelta_vs_H8=%+.4fdB\n",
                dist_names[di], sqnr_ms, reff_ms, sqnr_ms - sqnr_h8);
        fprintf(f, "sqnr\t%s\tD4_VQ4_5shell\t2.00\t%.4f\t1.000000\t0.0000\tdelta_vs_H8=%+.4fdB\n",
                dist_names[di], sqnr_d4, sqnr_d4 - sqnr_h8);
    }
    fclose(f);
}

/* ============================================================================
 * EXP 3: Theorem 3 — Rational C^1 Ternary Surrogate Smoothness, Exact
 *        Lipschitz Bound (2^(4/3)/3) * tau^(-2/3), and Subnormal/Extreme Safety
 * ============================================================================ */
static void run_exp3_c1_ternary_smoothness(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp3_c1_ternary_smoothness.tsv");
    fprintf(f, "tau\tz_peak_theory\tlipschitz_theory\tlipschitz_measured\tmax_fd_err\textreme_nonfinite_f64\tnaive_f32_nonfinite\tpass\n");

    const double taus[5] = {0.10, 0.35, 0.50, 1.00, 2.00};
    const double coeff_L = pow(2.0, 4.0 / 3.0) / 3.0; /* 0.8399473665965817 */
    for (int ti = 0; ti < 5; ++ti) {
        double tau = taus[ti];
        double z_star = cbrt(0.5 * tau * tau);
        double L_theory = coeff_L * pow(tau, -2.0 / 3.0);
        double L_meas = (double)scar_rational_c1_ternary_psi_prime((float)z_star, (float)tau);

        /* Grid sweep verifying Lipschitz bound and exact central FD derivative match */
        double max_fd_err = 0.0;
        for (int k = -2000; k <= 2000; ++k) {
            double z = 0.005 * (double)k * tau;
            double p_an = (double)scar_rational_c1_ternary_psi_prime((float)z, (float)tau);
            SCAR_REQUIRE(p_an <= L_theory + 1e-4);
            SCAR_REQUIRE(p_an >= 0.0);
            if (fabs(z) > 1e-3 && fabs(z) < 5.0 * tau) {
                double h = 1e-5 * tau;
                /* Evaluate exact FP64 psi for high-precision FD reference */
                double zp = z + h, zm = z - h;
                double psip = (zp * fabs(zp) * fabs(zp)) / (tau * tau + fabs(zp) * fabs(zp) * fabs(zp));
                double psim = (zm * fabs(zm) * fabs(zm)) / (tau * tau + fabs(zm) * fabs(zm) * fabs(zm));
                double fd = (psip - psim) / (2.0 * h);
                double err = fabs(p_an - fd);
                if (err > max_fd_err) max_fd_err = err;
            }
        }
        SCAR_REQUIRE(fabs(L_meas - L_theory) < 1e-4 * L_theory);
        SCAR_REQUIRE(max_fd_err < 1e-4);

        /* Extreme IEEE-754 inputs: subnormal 2^-149, 1e-38, 1e-20, 1e15, 1e20, FLT_MAX */
        const float extremes[8] = {
            scar_bits_to_f32(1u), -scar_bits_to_f32(1u), 1e-38f, 1e-20f,
            1e15f, 1e20f, FLT_MAX, -FLT_MAX
        };
        int nonfin_f64 = 0, nonfin_naive_f32 = 0;
        for (int e = 0; e < 8; ++e) {
            float z = extremes[e];
            float p1 = scar_rational_c1_ternary_psi(z, (float)tau);
            float p2 = scar_rational_c1_ternary_psi_prime(z, (float)tau);
            if (!scar_isfinite_f32(p1) || !scar_isfinite_f32(p2)) ++nonfin_f64;
            /* Compare against naive single-precision evaluation */
            float az = fabsf(z);
            float z3 = az * az * az;
            float den = (float)tau * (float)tau + z3;
            float n1 = (z * az * az) / den;
            float n2 = (3.0f * (float)tau * (float)tau * az * az) / (den * den);
            if (!scar_isfinite_f32(n1) || !scar_isfinite_f32(n2)) ++nonfin_naive_f32;
        }
        SCAR_REQUIRE(nonfin_f64 == 0 && nonfin_naive_f32 >= 4);
        fprintf(f, "%.2f\t%.6f\t%.6f\t%.6f\t%.3e\t%d\t%d\t1\n",
                tau, z_star, L_theory, L_meas, max_fd_err, nonfin_f64, nonfin_naive_f32);
    }
    /* Explicit cross-extreme (z, tau) corner checks for Theorem 3(3) */
    {
        const float corner_vals[4] = {scar_bits_to_f32(1u), 1e-38f, 1e20f, FLT_MAX};
        for (int iz = 0; iz < 4; ++iz) {
            for (int it = 0; it < 4; ++it) {
                float p1 = scar_rational_c1_ternary_psi(corner_vals[iz], corner_vals[it]);
                float p2 = scar_rational_c1_ternary_psi_prime(corner_vals[iz], corner_vals[it]);
                SCAR_REQUIRE(scar_isfinite_f32(p1) && scar_isfinite_f32(p2) && p2 >= 0.0f);
            }
        }
    }
    fclose(f);
}

/* Dense O(D^3) Cayley reference solve for timing comparison: (I + alpha Omega) y = (I - alpha Omega) x */
static void dense_cayley_ref_f64(const float* x, const float* u, const float* v, int D, int r, double dt, float* y_out) {
    double* mat = (double*)calloc((size_t)D * (size_t)D, sizeof(double));
    double* rhs = (double*)calloc((size_t)D, sizeof(double));
    SCAR_REQUIRE(mat && rhs);
    double alpha = 0.5 * dt;
    for (int i = 0; i < D; ++i) {
        double rhs_i = (double)x[i];
        for (int j = 0; j < D; ++j) {
            double om = 0.0;
            for (int k = 0; k < r; ++k) {
                om += (double)u[(size_t)k * D + i] * (double)v[(size_t)k * D + j]
                    - (double)v[(size_t)k * D + i] * (double)u[(size_t)k * D + j];
            }
            mat[(size_t)i * D + j] = ((i == j) ? 1.0 : 0.0) + alpha * om;
            rhs_i -= alpha * om * (double)x[j];
        }
        rhs[i] = rhs_i;
    }
    double piv = scar_gauss_jordan_f64_inline(D, 1, mat, rhs);
    SCAR_REQUIRE(piv > 0.0);
    for (int i = 0; i < D; ++i) y_out[i] = (float)rhs[i];
    free(mat);
    free(rhs);
}

/* ============================================================================
 * EXP 4: Theorem 4 — Cayley-Woodbury Orthogonality, Adversarial U=-V Fallback,
 *        Multi-Layer O(1) Reversal, and O(rD + K r_tile^3) vs Dense O(D^3)
 * ============================================================================ */
static void run_exp4_cayley_woodbury_symplectic(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp4_cayley_woodbury_symplectic.tsv");
    fprintf(f, "regime\tD\tr_tot\tlayers\tdt\tmax_norm_drift\tmax_rev_err\twoodbury_us\tdense_us\tspeedup\tpass\n");

    uint64_t rng = 0x4444555566667777ULL;
    const int configs[][4] = {
        {64,  4,  1, 0},
        {64, 16,  1, 0},
        {64, 32,  1, 0},
        {128, 16, 1, 0},
        {256, 16, 1, 0},
        {256, 64, 1, 0},
        {512, 16, 1, 0},
        {512, 64, 1, 0},
        /* Adversarial U == -V at alpha == 1.0 (dt == 2.0) forcing singular A -> 2r x 2r fallback! */
        {64,  8,  1, 1},
        /* Multi-layer O(1) activation stack reversal (L = 1, 8, 32, 128 layers) */
        {256, 16, 8,  2},
        {256, 16, 32, 2},
        {256, 16, 128, 2}
    };
    const int n_cfg = (int)(sizeof(configs) / sizeof(configs[0]));

    for (int ci = 0; ci < n_cfg; ++ci) {
        int D = configs[ci][0];
        int r = configs[ci][1];
        int L = configs[ci][2];
        int mode = configs[ci][3];
        float dt = (mode == 1) ? 2.0f : 0.35f;

        float* x0 = (float*)calloc((size_t)D, sizeof(float));
        float* xf = (float*)calloc((size_t)D, sizeof(float));
        float* xr = (float*)calloc((size_t)D, sizeof(float));
        float* U  = (float*)calloc((size_t)L * (size_t)r * (size_t)D, sizeof(float));
        float* V  = (float*)calloc((size_t)L * (size_t)r * (size_t)D, sizeof(float));
        SCAR_REQUIRE(x0 && xf && xr && U && V);

        for (int d = 0; d < D; ++d) x0[d] = (float)(2.0 * next_u01(&rng) - 1.0);
        scar_unit_row_2e_f32(x0, x0, D, 1e-12f);

        for (int l = 0; l < L; ++l) {
            float* Ul = U + (size_t)l * (size_t)r * (size_t)D;
            float* Vl = V + (size_t)l * (size_t)r * (size_t)D;
            scar_build_harmonic_unit_frame_f32(Ul, r, D, 0xCAFE0000ULL + (uint64_t)l * 31ULL);
            if (mode == 1) {
                /* Adversarial: make first half of V equal -U (so V^T U = -I => A = I + 1*(-I) = 0 singular!),
                 * and slightly perturb 2nd vector so Omega != 0 while det(A) == 0! */
                for (int i = 0; i < r * D; ++i) Vl[i] = -Ul[i];
                for (int d = 0; d < D; ++d) {
                    Vl[d] += 0.5f * Ul[D + d]; /* keeps det(A)==0 on rows 2..r-1 while Omega != 0! */
                }
            } else {
                scar_build_harmonic_unit_frame_f32(Vl, r, D, 0xBEEF0000ULL + (uint64_t)l * 97ULL);
            }
        }

        /* Forward through L layers */
        memcpy(xf, x0, (size_t)D * sizeof(float));
        for (int l = 0; l < L; ++l) {
            const float* Ul = U + (size_t)l * (size_t)r * (size_t)D;
            const float* Vl = V + (size_t)l * (size_t)r * (size_t)D;
            scar_cayley_woodbury_schur_strang_step_f32(xf, Ul, Vl, D, r, dt, 0, xf);
        }
        double nrm0 = 0.0, nrmf = 0.0;
        for (int d = 0; d < D; ++d) { nrm0 += (double)x0[d] * x0[d]; nrmf += (double)xf[d] * xf[d]; }
        double norm_drift = fabs(sqrt(nrmf) - sqrt(nrm0));

        /* Exact reverse through L layers in reverse order with -dt and reverse_strang=1 */
        memcpy(xr, xf, (size_t)D * sizeof(float));
        for (int l = L - 1; l >= 0; --l) {
            const float* Ul = U + (size_t)l * (size_t)r * (size_t)D;
            const float* Vl = V + (size_t)l * (size_t)r * (size_t)D;
            scar_cayley_woodbury_schur_strang_step_f32(xr, Ul, Vl, D, r, -dt, 1, xr);
        }
        double rev_err_sq = 0.0;
        for (int d = 0; d < D; ++d) {
            double dd = (double)xr[d] - (double)x0[d];
            rev_err_sq += dd * dd;
        }
        double rev_err = sqrt(rev_err_sq);
        SCAR_REQUIRE(norm_drift < 1e-4 && rev_err < 1e-4);

        /* Verify exact match vs dense Cayley on single-tile (r <= 16, L == 1) */
        double dense_us = 0.0, wb_us = 0.0, speedup = 0.0;
        const int wb_batch = (L == 1 && D <= 128 && r <= 8) ? 32 : 1;
        double times_wb[25];
        for (int w = 0; w < 5; ++w) {
            memcpy(xr, x0, (size_t)D * sizeof(float));
            for (int l = 0; l < L; ++l)
                scar_cayley_woodbury_schur_strang_step_f32(xr, U + (size_t)l * r * D, V + (size_t)l * r * D, D, r, dt, 0, xr);
        }
        for (int rep = 0; rep < 25; ++rep) {
            double acc = 0.0;
            for (int b = 0; b < wb_batch; ++b) {
                memcpy(xr, x0, (size_t)D * sizeof(float));
                double t0 = now_us();
                for (int l = 0; l < L; ++l)
                    scar_cayley_woodbury_schur_strang_step_f32(xr, U + (size_t)l * r * D, V + (size_t)l * r * D, D, r, dt, 0, xr);
                acc += (now_us() - t0);
            }
            times_wb[rep] = acc / (double)wb_batch;
        }
        double wb_iqr = 0.0;
        median_iqr(times_wb, 25, &wb_us, &wb_iqr);

        if (L == 1 && r <= 16 && D <= 256) {
            float* yd = (float*)calloc((size_t)D, sizeof(float));
            double times_d[7];
            for (int rep = 0; rep < 7; ++rep) {
                double t0 = now_us();
                dense_cayley_ref_f64(x0, U, V, D, r, (double)dt, yd);
                times_d[rep] = now_us() - t0;
            }
            double d_iqr = 0.0;
            median_iqr(times_d, 7, &dense_us, &d_iqr);
            double diff_sq = 0.0;
            for (int d = 0; d < D; ++d) { double dd = (double)yd[d] - (double)xf[d]; diff_sq += dd * dd; }
            SCAR_REQUIRE(sqrt(diff_sq) < 1e-5);
            speedup = dense_us / fmax(wb_us, 1e-6);
            free(yd);
        }

        const char* rname = (mode == 1) ? "adversarial_singular_A" : ((mode == 2) ? "multilayer_o1_stack" : "standard_flow");
        fprintf(f, "%s\t%d\t%d\t%d\t%.2f\t%.3e\t%.3e\t%.2f\t%.2f\t%.1f\t1\n",
                rname, D, r, L, dt, norm_drift, rev_err, wb_us, dense_us, speedup);

        free(x0); free(xf); free(xr); free(U); free(V);
    }
    fclose(f);
}

/* ============================================================================
 * EXP 5: Theorem 5 — Behrens-Scharf Oblique Projector Thermal-Noise Bound
 *        (1/sin^2(theta_min)), Ridge Convexity, and Branch C Contraction
 * ============================================================================ */
static void run_exp5_behrens_scharf_branchc(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp5_behrens_scharf_branchc.tsv");
    fprintf(f, "branch\tangle_deg_or_sjr\tlambda\ttarget_err\tjammer_leak\tthermal_gain_emp\tthermal_bound_theory\tbranch_selected\tpass\n");

    const uint32_t D = 64u, rS = 4u, rJ = 4u, T_cal = 256u, T_noise = 2000u;
    float* frame = (float*)calloc((size_t)(rS + rJ) * D, sizeof(float));
    scar_build_harmonic_unit_frame_f32(frame, (int)(rS + rJ), (int)D, 0xB5001234ULL);
    /* Columns of US [D, rS] and orthogonal complement Q [D, rJ] */
    float* US = (float*)calloc((size_t)D * rS, sizeof(float));
    float* Q  = (float*)calloc((size_t)D * rJ, sizeof(float));
    for (uint32_t d = 0; d < D; ++d) {
        for (uint32_t s = 0; s < rS; ++s) US[d * rS + s] = frame[s * D + d];
        for (uint32_t j = 0; j < rJ; ++j) Q[d * rJ + j]  = frame[(rS + j) * D + d];
    }

    uint64_t rng = 0x5555666677778888ULL;
    /* Isotropic unit-variance bipolar test noise [D, T_noise] (zero Gaussian!) */
    float* noise_orig = (float*)calloc((size_t)D * T_noise, sizeof(float));
    for (size_t i = 0; i < (size_t)D * T_noise; ++i) {
        noise_orig[i] = (next_u64(&rng) & 1ULL) ? 1.0f : -1.0f;
    }

    /* 5a. Clean jammer-only calibration (Branch B) sweeping principal angle theta and ridge lambda */
    const double angles_deg[7] = {5.0, 10.0, 15.0, 25.0, 45.0, 60.0, 90.0};
    const double lambdas[2]    = {0.0, 1e-2};
    for (int ai = 0; ai < 7; ++ai) {
        double deg = angles_deg[ai];
        double rad = deg * (3.14159265358979323846 / 180.0);
        double ct = cos(rad), st = sin(rad);

        /* Construct jammer basis UJ_true[:, j] = cos(theta)*US[:, j] + sin(theta)*Q[:, j] */
        float* UJ_true = (float*)calloc((size_t)D * rJ, sizeof(float));
        for (uint32_t d = 0; d < D; ++d) {
            for (uint32_t j = 0; j < rJ; ++j) {
                UJ_true[d * rJ + j] = (float)(ct * (double)US[d * rS + j] + st * (double)Q[d * rJ + j]);
            }
        }
        /* Calibration frames: pure jammer realization C_cal [D, T_cal] */
        float* C_cal = (float*)calloc((size_t)D * T_cal, sizeof(float));
        for (uint32_t t = 0; t < T_cal; ++t) {
            double coef[4];
            for (uint32_t j = 0; j < rJ; ++j) coef[j] = (next_u64(&rng) & 1ULL) ? 10.0 : -10.0;
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t j = 0; j < rJ; ++j) acc += (double)UJ_true[d * rJ + j] * coef[j];
                C_cal[d * T_cal + t] = (float)acc;
            }
        }

        for (int li = 0; li < 2; ++li) {
            float lam = (float)lambdas[li];
            ScarObliqueProjector proj;
            memset(&proj, 0, sizeof(proj));
            /* Set min_sin_theta = 0.05 (2.86 deg) so all 5..90 deg angles are kept and tested */
            int rc = scar_oblique_projector_fit_2e_f32(
                C_cal, D, T_cal, US, rS, rJ,
                SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, lam, 0.05f, &proj);
            SCAR_REQUIRE(rc == 0 && proj.selected_branch == 2 && proj.eff_rank == rJ);

            /* Measure exact target preservation ||P US - US||_F / ||US||_F */
            float* US_out = (float*)calloc((size_t)D * rS, sizeof(float));
            SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, US, rS, US_out) == 0);
            double t_err2 = 0.0;
            for (size_t i = 0; i < (size_t)D * rS; ++i) {
                double dd = (double)US_out[i] - (double)US[i];
                t_err2 += dd * dd;
            }
            double target_err = sqrt(t_err2 / (double)rS);

            /* Measure exact jammer leakage ||P UJ_true||_F / ||UJ_true||_F */
            float* UJ_out = (float*)calloc((size_t)D * rJ, sizeof(float));
            SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, UJ_true, rJ, UJ_out) == 0);
            double j_err2 = 0.0;
            for (size_t i = 0; i < (size_t)D * rJ; ++i) j_err2 += (double)UJ_out[i] * UJ_out[i];
            double jammer_leak = sqrt(j_err2 / (double)rJ);

            /* Measure actual empirical worst-case thermal noise power gain by applying C11 projector
             * to the exact right singular vector v_max = [v0, v1]^T of B_m(lam) in span(US[:,0], Q[:,0])! */
            double b = -ct * st / (st * st + (double)lam);
            double d2 = (double)lam / (st * st + (double)lam);
            double tr = 1.0 + b * b + d2 * d2;
            double op_norm_sq = 0.5 * (tr + sqrt(fmax(0.0, tr * tr - 4.0 * d2 * d2)));
            /* Right singular vector of B = [[1, b],[0, d2]]: eigenvector of B^T B = [[1, b],[b, b^2+d2^2]] */
            double v0 = b, v1 = op_norm_sq - 1.0;
            double vn = sqrt(v0 * v0 + v1 * v1);
            if (vn < 1e-12) { v0 = 1.0; v1 = 0.0; } else { v0 /= vn; v1 /= vn; }
            float* w_vec = (float*)calloc((size_t)D, sizeof(float));
            for (uint32_t d = 0; d < D; ++d) {
                w_vec[d] = (float)(v0 * (double)US[d * rS + 0] + v1 * (double)Q[d * rJ + 0]);
            }
            SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, w_vec, 1u, w_vec) == 0);
            double worst_gain_emp = 0.0;
            for (uint32_t d = 0; d < D; ++d) worst_gain_emp += (double)w_vec[d] * w_vec[d];
            double bound_sq = 1.0 / (st * st);
            /* Verify exact theorem: target_err ~ 0, jammer_leak ~ lam/(sin^2+lam), worst_gain_emp == op_norm_sq <= 1/sin^2 */
            double leak_theory = (double)lam / (st * st + (double)lam);
            SCAR_REQUIRE(target_err < 1e-4);
            SCAR_REQUIRE(fabs(jammer_leak - leak_theory) < 5e-4);
            SCAR_REQUIRE(op_norm_sq <= bound_sq + 1e-9);
            SCAR_REQUIRE(fabs(worst_gain_emp - op_norm_sq) <= 1e-3 * op_norm_sq + 1e-4);

            fprintf(f, "BranchB_BS\t%.1fdeg\t%.4f\t%.3e\t%.6f\t%.6f\t%.6f\t%d\t1\n",
                    deg, (double)lam, target_err, jammer_leak, worst_gain_emp, bound_sq, proj.selected_branch);

            free(w_vec); free(US_out); free(UJ_out);
            scar_oblique_projector_free(&proj);
        }
        free(C_cal);
        free(UJ_true);
    }

    /* 5a-mixed. Multi-mode non-uniform angles (1, 6, 15, 30 deg) at lambda = 0.01:
     * Explicitly verifies Theorem 5(2) mode-wise max bound (and AM-GM ceiling) where
     * mode 2 (6 deg) dominates mode 1 (1 deg), proving the non-monotonicity of f(sin theta). */
    {
        const double mix_deg[4] = {1.0, 6.0, 15.0, 30.0};
        const double lam = 1e-2;
        float* UJ_mix = (float*)calloc((size_t)D * rJ, sizeof(float));
        for (uint32_t d = 0; d < D; ++d) {
            for (uint32_t j = 0; j < rJ; ++j) {
                double rad = mix_deg[j] * (3.14159265358979323846 / 180.0);
                UJ_mix[d * rJ + j] = (float)(cos(rad) * (double)US[d * rS + j] + sin(rad) * (double)Q[d * rJ + j]);
            }
        }
        float* C_cal = (float*)calloc((size_t)D * T_cal, sizeof(float));
        for (uint32_t t = 0; t < T_cal; ++t) {
            double coef[4];
            for (uint32_t j = 0; j < rJ; ++j) coef[j] = (next_u64(&rng) & 1ULL) ? 10.0 : -10.0;
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t j = 0; j < rJ; ++j) acc += (double)UJ_mix[d * rJ + j] * coef[j];
                C_cal[d * T_cal + t] = (float)acc;
            }
        }
        ScarObliqueProjector proj;
        memset(&proj, 0, sizeof(proj));
        int rc = scar_oblique_projector_fit_2e_f32(
            C_cal, D, T_cal, US, rS, rJ,
            SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, (float)lam, 0.01f, &proj);
        SCAR_REQUIRE(rc == 0 && proj.selected_branch == 2 && proj.eff_rank == rJ);

        float* US_out = (float*)calloc((size_t)D * rS, sizeof(float));
        SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, US, rS, US_out) == 0);
        double t_err2 = 0.0;
        for (size_t i = 0; i < (size_t)D * rS; ++i) {
            double dd = (double)US_out[i] - (double)US[i];
            t_err2 += dd * dd;
        }
        double target_err = sqrt(t_err2 / (double)rS);

        double max_emp_gain = 0.0, max_mode_bound_sq = 0.0, mode1_bound_sq = 0.0;
        double min_sin = sin(mix_deg[0] * (3.14159265358979323846 / 180.0));
        double amgm_bound = 1.0 + (1.0 - min_sin) / (2.0 * sqrt(lam));
        double amgm_bound_sq = amgm_bound * amgm_bound;
        for (uint32_t j = 0; j < rJ; ++j) {
            double rad = mix_deg[j] * (3.14159265358979323846 / 180.0);
            double ct = cos(rad), st = sin(rad);
            double b = -ct * st / (st * st + lam);
            double d2 = lam / (st * st + lam);
            double tr = 1.0 + b * b + d2 * d2;
            double op_sq = 0.5 * (tr + sqrt(fmax(0.0, tr * tr - 4.0 * d2 * d2)));
            double v0 = b, v1 = op_sq - 1.0;
            double vn = sqrt(v0 * v0 + v1 * v1);
            if (vn < 1e-12) { v0 = 1.0; v1 = 0.0; } else { v0 /= vn; v1 /= vn; }
            float* w_vec = (float*)calloc((size_t)D, sizeof(float));
            for (uint32_t d = 0; d < D; ++d) {
                w_vec[d] = (float)(v0 * (double)US[d * rS + j] + v1 * (double)Q[d * rJ + j]);
            }
            SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, w_vec, 1u, w_vec) == 0);
            double g_emp = 0.0;
            for (uint32_t d = 0; d < D; ++d) g_emp += (double)w_vec[d] * w_vec[d];
            if (g_emp > max_emp_gain) max_emp_gain = g_emp;
            double tm = (st * st) / (st * st + lam);
            double fm = (1.0 - tm) + tm / st;
            if (j == 0) mode1_bound_sq = fm * fm;
            if (fm * fm > max_mode_bound_sq) max_mode_bound_sq = fm * fm;
            free(w_vec);
        }
        /* Mode 2 (6 deg) genuinely exceeds mode 1's convex bound, while respecting mode-wise max and AM-GM! */
        SCAR_REQUIRE(target_err < 1e-4);
        SCAR_REQUIRE(max_emp_gain > mode1_bound_sq);
        SCAR_REQUIRE(max_emp_gain <= max_mode_bound_sq + 1e-2);
        SCAR_REQUIRE(max_emp_gain <= amgm_bound_sq + 1e-2);
        fprintf(f, "BranchB_Mixed\t1,6,15,30deg\t%.4f\t%.3e\t0.000000\t%.6f\t%.6f\t%d\t1\n",
                lam, target_err, max_emp_gain, max_mode_bound_sq, proj.selected_branch);
        free(US_out); free(C_cal); free(UJ_mix);
        scar_oblique_projector_free(&proj);
    }

    /* 5b. Blind signal-contaminated coexistence (Branch C) across SJR = 0.01 .. 10000 */
    const double sjrs[5] = {0.01, 1.0, 10.0, 100.0, 10000.0};
    for (int si = 0; si < 5; ++si) {
        double sig_amp = sqrt(sjrs[si]);
        double jam_amp = 10.0;
        float* C_cal = (float*)calloc((size_t)D * T_cal, sizeof(float));
        for (uint32_t t = 0; t < T_cal; ++t) {
            double sc[4], jc[4];
            for (uint32_t k = 0; k < 4; ++k) {
                sc[k] = (next_u64(&rng) & 1ULL) ? sig_amp : -sig_amp;
                jc[k] = (next_u64(&rng) & 1ULL) ? jam_amp : -jam_amp;
            }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                /* Contaminated calibration: strong signal in US + jammer in Q + weak ambient noise 0.05 */
                for (uint32_t k = 0; k < 4; ++k) {
                    acc += (double)US[d * rS + k] * sc[k] * jam_amp + (double)Q[d * rJ + k] * jc[k];
                }
                acc += 0.05 * ((next_u64(&rng) & 1ULL) ? 1.0 : -1.0);
                C_cal[d * T_cal + t] = (float)acc;
            }
        }
        ScarObliqueProjector proj;
        memset(&proj, 0, sizeof(proj));
        int rc = scar_oblique_projector_fit_2e_f32(
            C_cal, D, T_cal, US, rS, rJ,
            SCAR_PROJ_MODE_OBLIQUE_BLIND, 1e-4f, 0.25f, &proj);
        SCAR_REQUIRE(rc == 0 && proj.selected_branch == 3 && proj.eff_rank == rJ);

        /* Verify target preservation and exact <= 1.00x thermal noise gain */
        float* US_out = (float*)calloc((size_t)D * rS, sizeof(float));
        SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, US, rS, US_out) == 0);
        double t_err2 = 0.0;
        for (size_t i = 0; i < (size_t)D * rS; ++i) {
            double dd = (double)US_out[i] - (double)US[i];
            t_err2 += dd * dd;
        }
        double target_err = sqrt(t_err2 / (double)rS);

        float* Q_out = (float*)calloc((size_t)D * rJ, sizeof(float));
        SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, Q, rJ, Q_out) == 0);
        double q_err2 = 0.0;
        for (size_t i = 0; i < (size_t)D * rJ; ++i) q_err2 += (double)Q_out[i] * Q_out[i];
        double jam_leak = sqrt(q_err2 / (double)rJ);

        float* n_buf = (float*)calloc((size_t)D * T_noise, sizeof(float));
        SCAR_REQUIRE(scar_oblique_projector_apply_2e_f32(&proj, noise_orig, T_noise, n_buf) == 0);
        double n_in = 0.0, n_out = 0.0;
        for (size_t i = 0; i < (size_t)D * T_noise; ++i) {
            n_in += (double)noise_orig[i] * noise_orig[i];
            n_out += (double)n_buf[i] * n_buf[i];
        }
        double therm_ratio = n_out / n_in; /* Orthogonal projector reduces ambient noise to (D - rJ)/D = 60/64 <= 1.00 */
        SCAR_REQUIRE(target_err < 1e-5 && jam_leak < 2e-2 && therm_ratio <= 1.0001 && proj.max_thermal_gain == 1.0f);

        fprintf(f, "BranchC_Blind\tSJR=%.2g\t0.0001\t%.3e\t%.6f\t%.6f\t1.000000\t%d\t1\n",
                sjrs[si], target_err, jam_leak, therm_ratio, proj.selected_branch);

        free(n_buf); free(Q_out); free(US_out); free(C_cal);
        scar_oblique_projector_free(&proj);
    }

    free(noise_orig); free(Q); free(US); free(frame);
    fclose(f);
}

/* ============================================================================
 * EXP 6: Theorem 6 — Shift-Invariant Tsallis-1.5 Simplex & Exact Fenchel-Young
 *        Identities, Bisection Convergence, Gradient Check, and Extreme Logits
 * ============================================================================ */
static void run_exp6_tsallis15_fenchel_young(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp6_tsallis15_fenchel_young.tsv");
    fprintf(f, "test_case\tV\tloss_measured\tloss_theory\tabs_err\tsum_p\tsupport_cnt\tmax_grad_err\tpass\n");

    /* 6a. Exact uniform identity L_FY(0, y) = (4/3)*(1 - 1/sqrt(V)) across V in [2..65535] */
    const uint32_t Vs[6] = {2u, 16u, 64u, 256u, 4096u, 65535u};
    for (int vi = 0; vi < 6; ++vi) {
        uint32_t V = Vs[vi];
        float* z = (float*)calloc(V, sizeof(float));
        float* p = (float*)calloc(V, sizeof(float));
        uint32_t sup = 0;
        double loss = scar_tsallis15_fenchel_young_loss_f64(z, V, 0u, p, &sup);
        double theory = (4.0 / 3.0) * (1.0 - 1.0 / sqrt((double)V));
        double sum_p = 0.0;
        for (uint32_t i = 0; i < V; ++i) sum_p += (double)p[i];
        double err = fabs(loss - theory);
        SCAR_REQUIRE(err < 1e-12 && fabs(sum_p - 1.0) < 1e-5 && sup == V);
        fprintf(f, "uniform_zero\t%u\t%.12f\t%.12f\t%.3e\t%.8f\t%u\t0.000e+00\t1\n",
                V, loss, theory, err, sum_p, sup);
        free(z); free(p);
    }

    /* 6b. Exact one-hot margin identity: z_y - max_{j != y} z_j = 2.0 -> L_FY = 0.0 exact */
    {
        uint32_t V = 256u;
        float z[256], p[256];
        for (uint32_t i = 0; i < V; ++i) z[i] = 0.0f;
        z[7] = 2.0f;
        uint32_t sup = 0;
        double loss = scar_tsallis15_fenchel_young_loss_f64(z, V, 7u, p, &sup);
        SCAR_REQUIRE(fabs(loss) < 1e-14 && fabs((double)p[7] - 1.0) < 1e-7 && sup == 1u);
        fprintf(f, "exact_margin_2\t%u\t%.12f\t0.000000000000\t%.3e\t%.8f\t%u\t0.000e+00\t1\n",
                V, loss, fabs(loss), (double)p[7], sup);
    }

    /* 6c. Shift invariance & exact gradient dL_FY/dz_i = p_i - e_{y,i} + extreme tied +-FLT_MAX */
    {
        uint64_t rng = 0x6666777788889999ULL;
        uint32_t V = 256u;
        float z[256], z_sh[256], p[256], p_sh[256];
        for (uint32_t i = 0; i < V; ++i) {
            /* Dyadic multiples of 2^-3 in [-4, +4] so +65536.0f shift has 0-ULP FP32 truncation */
            double raw = 3.0 * (2.0 * next_u01(&rng) - 1.0);
            z[i] = (float)(floor(raw * 8.0) * 0.125);
            z_sh[i] = z[i] + 65536.0f;
        }
        uint32_t y = 42u, sup = 0, sup_sh = 0;
        double l0 = scar_tsallis15_fenchel_young_loss_f64(z, V, y, p, &sup);
        double lsh = scar_tsallis15_fenchel_young_loss_f64(z_sh, V, y, p_sh, &sup_sh);
        double max_grad_err = 0.0;
        const double h = 1e-3;
        for (uint32_t i = 0; i < V; ++i) {
            float orig = z[i];
            z[i] = (float)((double)orig + h);
            double lp = scar_tsallis15_fenchel_young_loss_f64(z, V, y, NULL, NULL);
            z[i] = (float)((double)orig - h);
            double lm = scar_tsallis15_fenchel_young_loss_f64(z, V, y, NULL, NULL);
            z[i] = orig;
            double fd = (lp - lm) / (2.0 * h);
            double an = (double)p[i] - ((i == y) ? 1.0 : 0.0);
            double ge = fabs(fd - an);
            if (ge > max_grad_err) max_grad_err = ge;
        }
        double sum_p = 0.0;
        for (uint32_t i = 0; i < V; ++i) sum_p += (double)p[i];
        SCAR_REQUIRE(l0 >= 0.0 && fabs(l0 - lsh) < 1e-5 && max_grad_err < 1e-4 && sup < V);
        fprintf(f, "sparse_grad_and_shift\t%u\t%.12f\t%.12f\t%.3e\t%.8f\t%u\t%.3e\t1\n",
                V, l0, lsh, fabs(l0 - lsh), sum_p, sup, max_grad_err);

        /* Extreme tied +FLT_MAX across all 256 logits (triggers exact tie fallback without NaN/Inf!) */
        for (uint32_t i = 0; i < V; ++i) z[i] = FLT_MAX;
        double l_ext = scar_tsallis15_fenchel_young_loss_f64(z, V, 0u, p, &sup);
        double sp_ext = 0.0;
        for (uint32_t i = 0; i < V; ++i) sp_ext += (double)p[i];
        SCAR_REQUIRE(fabs(l_ext - 1.25) < 1e-12 && fabs(sp_ext - 1.0) < 1e-6 && sup == V);
        fprintf(f, "tied_FLT_MAX_all256\t%u\t%.12f\t1.250000000000\t%.3e\t%.8f\t%u\t0.000e+00\t1\n",
                V, l_ext, fabs(l_ext - 1.25), sp_ext, sup);
    }

    /* 6d. Bisection convergence curve across iterations k = 4, 8, 12, 16, 20, 28, 36, 52 */
    FILE* fb = open_tsv(out_dir, "exp6b_tsallis15_bisection.tsv");
    fprintf(fb, "iters_k\ttau_err_measured\ttau_bound_theory\tsum_p_raw_err\tloss_norm_err\n");
    {
        uint64_t rng = 0x61616161ULL;
        const uint32_t V = 256u;
        double z[256], zmax = -1e300;
        for (uint32_t i = 0; i < V; ++i) {
            z[i] = 3.0 * (2.0 * next_u01(&rng) - 1.0);
            if (z[i] > zmax) zmax = z[i];
        }
        /* Reference tau* via 100 bisection steps in FP64 */
        double lo = -2.0, hi = -2.0 / sqrt((double)V);
        for (int it = 0; it < 100; ++it) {
            double mid = 0.5 * (lo + hi), s = 0.0;
            for (uint32_t i = 0; i < V; ++i) {
                double d = 0.5 * ((z[i] - zmax) - mid);
                if (d > 0.0) s += d * d;
            }
            if (s > 1.0) lo = mid; else hi = mid;
        }
        double tau_star = 0.5 * (lo + hi);
        double u2r = 0.0, u3r = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            double u = 0.5 * ((z[i] - zmax) - tau_star);
            if (u > 0.0) { u2r += u * u; u3r += u * u * u; }
        }
        double loss_ref = scar_tsallis15_fy_from_tau_f64(tau_star, u2r, u3r, z[0] - zmax);

        const int ks[8] = {4, 8, 12, 16, 20, 28, 36, 52};
        for (int ki = 0; ki < 8; ++ki) {
            int K = ks[ki];
            double l = -2.0, h = -2.0 / sqrt((double)V);
            for (int it = 0; it < K; ++it) {
                double mid = 0.5 * (l + h), s = 0.0;
                for (uint32_t i = 0; i < V; ++i) {
                    double d = 0.5 * ((z[i] - zmax) - mid);
                    if (d > 0.0) s += d * d;
                }
                if (s > 1.0) l = mid; else h = mid;
            }
            double tau_k = 0.5 * (l + h);
            double u2 = 0.0, u3 = 0.0;
            for (uint32_t i = 0; i < V; ++i) {
                double u = 0.5 * ((z[i] - zmax) - tau_k);
                if (u > 0.0) { u2 += u * u; u3 += u * u * u; }
            }
            double loss_k = scar_tsallis15_fy_from_tau_f64(tau_k, u2, u3, z[0] - zmax);
            double bound = (1.0 - 1.0 / sqrt((double)V)) * ldexp(1.0, 1 - K);
            double terr = fabs(tau_k - tau_star);
            SCAR_REQUIRE(terr <= bound + 1e-15);
            fprintf(fb, "%d\t%.3e\t%.3e\t%.3e\t%.3e\n", K, terr, bound, fabs(u2 - 1.0), fabs(loss_k - loss_ref));
        }
    }
    fclose(fb);
    fclose(f);
}

/* ============================================================================
 * EXP 7: Theorem 7 — GF(2) Incremental CRC32 Bit-Exactness & O(log N) Scaling
 *        + Worst-Case O(N log N) Disjoint-Span Heapsort Verification
 * ============================================================================ */
static void run_exp7_gf2_crc32_and_spans(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp7_gf2_crc32_and_spans.tsv");
    fprintf(f, "section\tsize_or_N\tbit_mismatches\tdelta_or_verify_us\tfull_or_adv_us\tspeedup_or_verdict\tpass\n");

    uint64_t rng = 0x777788889999AAAAULL;
    const size_t sizes[4] = {1024u, 65536u, 1048576u, 16777216u};
    const size_t patch_len = 256u;

    for (int si = 0; si < 4; ++si) {
        size_t N = sizes[si];
        uint8_t* buf = (uint8_t*)malloc(N);
        SCAR_REQUIRE(buf);
        for (size_t i = 0; i < N; ++i) buf[i] = (uint8_t)(next_u64(&rng) & 0xFFu);
        uint32_t crc_orig = scar_crc32_compute(buf, N, 0xFFFFFFFFu);

        uint8_t old_patch[256], new_patch[256];
        size_t off = (N / 3u) & ~(size_t)7u;
        size_t trailing = N - off - patch_len;
        memcpy(old_patch, buf + off, patch_len);
        memset(new_patch, 0, patch_len); /* Surgical 0x00 wipe patch */

        /* Verify exact GF(2) linearity bit-for-bit across 16 offsets */
        int mismatches = 0;
        for (int p = 0; p < 16; ++p) {
            size_t po = ((size_t)p * (N - patch_len)) / 15u;
            size_t tr = N - po - patch_len;
            uint8_t save[256];
            memcpy(save, buf + po, patch_len);
            uint32_t delta = scar_crc32_delta_region(save, new_patch, patch_len, tr);
            uint32_t crc_inc = crc_orig ^ delta;
            memset(buf + po, 0, patch_len);
            uint32_t crc_full = scar_crc32_compute(buf, N, 0xFFFFFFFFu);
            if (crc_inc != crc_full) ++mismatches;
            memcpy(buf + po, save, patch_len);
        }
        SCAR_REQUIRE(mismatches == 0);

        /* Benchmark incremental GF(2) vs full-file CRC32 (batched for small N to avoid 0.000 us clock quantization) */
        const int batch_inc  = 64;
        const int batch_full = (N <= 65536u) ? 256 : 1;
        double t_inc[25], t_full[15];
        volatile uint32_t sink = 0;
        for (int w = 0; w < 5; ++w) sink ^= scar_crc32_delta_region(old_patch, new_patch, patch_len, trailing);
        for (int rep = 0; rep < 25; ++rep) {
            double t0 = now_us();
            for (int b = 0; b < batch_inc; ++b)
                sink ^= scar_crc32_delta_region(old_patch, new_patch, patch_len, trailing);
            t_inc[rep] = (now_us() - t0) / (double)batch_inc;
        }
        for (int rep = 0; rep < 15; ++rep) {
            double t0 = now_us();
            for (int b = 0; b < batch_full; ++b)
                sink ^= scar_crc32_compute(buf, N, 0xFFFFFFFFu);
            t_full[rep] = (now_us() - t0) / (double)batch_full;
        }
        double inc_med, inc_iqr, full_med, full_iqr;
        median_iqr(t_inc, 25, &inc_med, &inc_iqr);
        median_iqr(t_full, 15, &full_med, &full_iqr);
        (void)sink;
        fprintf(f, "gf2_crc32\t%zu\t%d\t%.3f\t%.3f\t%.2fx\t1\n",
                N, mismatches, inc_med, full_med, full_med / fmax(inc_med, 1e-6));
        free(buf);
    }

    /* 7b. Worst-case O(N log N) scar_spans64_verify_disjoint on adversarial inputs */
    const size_t ns[4] = {16u, 256u, 4096u, 65536u};
    for (int ni = 0; ni < 4; ++ni) {
        size_t N = ns[ni];
        ScarSpan64* sp = (ScarSpan64*)malloc(N * sizeof(ScarSpan64));
        SCAR_REQUIRE(sp);
        /* Reverse-sorted touching intervals (valid), batched for small N */
        const int sp_batch = (N <= 256u) ? 128 : 1;
        ScarSpan64* sp_src = (ScarSpan64*)malloc(N * sizeof(ScarSpan64));
        SCAR_REQUIRE(sp_src);
        for (size_t i = 0; i < N; ++i) {
            size_t k = N - 1u - i;
            sp_src[i].lo = (uint64_t)k * 64ULL;
            sp_src[i].hi = (uint64_t)(k + 1u) * 64ULL;
        }
        double t_ok[15];
        for (int rep = 0; rep < 15; ++rep) {
            double acc_us = 0.0;
            for (int b = 0; b < sp_batch; ++b) {
                memcpy(sp, sp_src, N * sizeof(ScarSpan64));
                double t0 = now_us();
                int ok = scar_spans64_verify_disjoint(sp, N);
                acc_us += (now_us() - t0);
                SCAR_REQUIRE(ok == 1);
            }
            t_ok[rep] = acc_us / (double)sp_batch;
        }
        /* Adversarial 1-byte overlap at midpoint -> must reject (return 0) */
        for (size_t i = 0; i < N; ++i) {
            sp_src[i].lo = (uint64_t)i * 64ULL;
            sp_src[i].hi = (uint64_t)(i + 1u) * 64ULL;
        }
        sp_src[N / 2u].hi += 1ULL;
        double t_adv_arr[15];
        for (int rep = 0; rep < 15; ++rep) {
            double t_adv_acc = 0.0;
            for (int b = 0; b < sp_batch; ++b) {
                memcpy(sp, sp_src, N * sizeof(ScarSpan64));
                double t0 = now_us();
                int rej_ov = scar_spans64_verify_disjoint(sp, N);
                t_adv_acc += (now_us() - t0);
                SCAR_REQUIRE(rej_ov == 0);
            }
            t_adv_arr[rep] = t_adv_acc / (double)sp_batch;
        }
        double t_adv = 0.0, t_adv_iqr = 0.0;
        median_iqr(t_adv_arr, 15, &t_adv, &t_adv_iqr);
        /* Adversarial inverted span hi < lo -> must reject */
        memcpy(sp, sp_src, N * sizeof(ScarSpan64));
        sp[N / 2u].hi = sp[N / 2u].lo - 1ULL;
        SCAR_REQUIRE(scar_spans64_verify_disjoint(sp, N) == 0);
        free(sp_src);

        double med_ok, iqr_ok;
        median_iqr(t_ok, 15, &med_ok, &iqr_ok);
        fprintf(f, "disjoint_spans\t%zu\t0\t%.3f\t%.3f\tvalid=1;overlap=0;inv=0\t1\n",
                N, med_ok, t_adv);
        free(sp);
    }
    fclose(f);
}

/* Exact 1D star discrepancy D_N* of points u[0..N-1] in [0, 1) */
static double star_discrepancy_1d(double* u, int N) {
    qsort(u, (size_t)N, sizeof(double), cmp_double);
    double dmax = 0.0;
    for (int i = 0; i < N; ++i) {
        double a = fabs((double)(i + 1) / (double)N - u[i]);
        double b = fabs(u[i] - (double)i / (double)N);
        if (a > dmax) dmax = a;
        if (b > dmax) dmax = b;
    }
    return dmax;
}

/* ============================================================================
 * EXP 8: Theorem 8 — Deterministic Zero-Gaussian Frames: FWHT-64 Incoherence,
 *        Fresnel+MGS2 Orthonormality, GF(8) Kerdock Coherence vs Welch Bound,
 *        and Noble-8 Kronecker QMC Discrepancy (incl. alpha_3 = 2*alpha_0 - 1!)
 * ============================================================================ */
static void run_exp8_zero_gaussian_frames(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp8_zero_gaussian_frames.tsv");
    fprintf(f, "section\tconfig\tmetric_a\tmetric_b\treference_bound\tratio_or_note\tpass\n");

    /* 8a. FWHT-64 orthogonality ||R^T R - I||_F and exact 8x peak flattening */
    {
        float R[64][64];
        double max_peak = 0.0;
        for (int j = 0; j < 64; ++j) {
            float v[64];
            memset(v, 0, sizeof(v));
            v[j] = 1.0f;
            float sgn = scar_rademacher_sign(0xABCDEFULL, j);
            v[j] *= sgn;
            scar_fwht64_inplace(v);
            for (int i = 0; i < 64; ++i) {
                R[j][i] = v[i] * 0.125f;
                if (fabs((double)R[j][i]) > max_peak) max_peak = fabs((double)R[j][i]);
            }
        }
        double orth_err2 = 0.0;
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                double dot = 0.0;
                for (int k = 0; k < 64; ++k) dot += (double)R[i][k] * (double)R[j][k];
                double dd = dot - ((i == j) ? 1.0 : 0.0);
                orth_err2 += dd * dd;
            }
        }
        double orth_frob = sqrt(orth_err2);
        SCAR_REQUIRE(orth_frob < 1e-12 && fabs(max_peak - 0.125) < 1e-7);
        fprintf(f, "fwht64_orth\td=64\t%.3e\t%.6f\t0.125000\t8.0x_peak_flatten\t1\n",
                orth_frob, max_peak);
    }

    /* 8b. Fresnel+MGS2 intra-block orthonormality and overcomplete GF(8) Kerdock coherence vs Welch bound */
    const int frame_cfgs[][2] = {
        {64, 64}, {128, 128}, {256, 256},
        {128, 64}, {256, 64}, {512, 128}
    };
    for (int ci = 0; ci < 6; ++ci) {
        int R = frame_cfgs[ci][0], C = frame_cfgs[ci][1];
        float* M = (float*)calloc((size_t)R * (size_t)C, sizeof(float));
        SCAR_REQUIRE(M);
        scar_build_harmonic_unit_frame_f32(M, R, C, 0x9001FACEULL + (uint64_t)ci * 13ULL);
        double max_off = 0.0, frob_err = 0.0, sum_abs_off = 0.0;
        uint64_t pairs = 0;
        for (int i = 0; i < R; ++i) {
            for (int j = i; j < R; ++j) {
                double dot = 0.0;
                for (int c = 0; c < C; ++c) dot += (double)M[(size_t)i * C + c] * (double)M[(size_t)j * C + c];
                if (i == j) {
                    double dd = dot - 1.0;
                    frob_err += dd * dd;
                } else {
                    double ad = fabs(dot);
                    if (ad > max_off) max_off = ad;
                    sum_abs_off += ad;
                    ++pairs;
                    if (R <= C) frob_err += 2.0 * dot * dot;
                }
            }
        }
        double mean_off = (pairs > 0) ? (sum_abs_off / (double)pairs) : 0.0;
        double welch = (R > C) ? sqrt((double)(R - C) / ((double)C * (double)(R - 1))) : 0.0;
        if (R <= C) {
            SCAR_REQUIRE(sqrt(frob_err) < 1e-4 && max_off < 1e-5);
            fprintf(f, "harmonic_orth\t%dx%d\t%.3e\t%.3e\t0.000000\tfrob_err_and_max_off\t1\n",
                    R, C, sqrt(frob_err), max_off);
        } else {
            SCAR_REQUIRE(max_off >= welch - 1e-6); /* Welch bound is a mathematical lower bound! */
            fprintf(f, "overcomplete_gf8\t%dx%d\t%.6f\t%.6f\t%.6f\tmean_mu=%.4f;ratio=%.2fx_welch\t1\n",
                    R, C, max_off, mean_off, welch, mean_off, max_off / welch);
        }
        free(M);
    }

    /* 8c. Noble-8 Kronecker QMC 1D star discrepancy vs PRNG Monte Carlo + candid 2D (alpha_0, alpha_3) audit */
    const int Ns[5] = {64, 256, 1024, 4096, 16384};
    for (int ni = 0; ni < 5; ++ni) {
        int N = Ns[ni];
        double* u_qmc = (double*)malloc((size_t)N * sizeof(double));
        double* u_mc  = (double*)malloc((size_t)N * sizeof(double));
        SCAR_REQUIRE(u_qmc && u_mc);

        double max_d_qmc = 0.0, mean_d_qmc = 0.0;
        for (int col = 0; col < 8; ++col) {
            for (int n = 0; n < N; ++n) {
                float d = scar_noble8_kronecker_dither((uint64_t)n, 0, col);
                u_qmc[n] = (double)d + 0.5;
            }
            double ds = star_discrepancy_1d(u_qmc, N);
            if (ds > max_d_qmc) max_d_qmc = ds;
            mean_d_qmc += ds / 8.0;
        }
        /* Compare against SplitMix64 uniform PRNG (averaged over 8 streams) */
        double mean_d_mc = 0.0;
        for (int col = 0; col < 8; ++col) {
            uint64_t prng = 0x80800000ULL + (uint64_t)col * 99991ULL;
            for (int n = 0; n < N; ++n) u_mc[n] = next_u01(&prng);
            mean_d_mc += star_discrepancy_1d(u_mc, N) / 8.0;
        }
        double log_over_n = log((double)N) / (double)N;
        SCAR_REQUIRE(mean_d_qmc < mean_d_mc);
        fprintf(f, "noble8_disc_1d\tN=%d\t%.6e\t%.6e\t%.6e\tqmc_gain=%.1fx_vs_mc;max8=%.3e\t1\n",
                N, mean_d_qmc, mean_d_mc, log_over_n, mean_d_mc / mean_d_qmc, max_d_qmc);
        free(u_qmc); free(u_mc);
    }

    /* 8d. 2D discrepancy audit calling live scar_noble8_kronecker_dither vs proposed sqrt(7)-2 fix */
    {
        const int N = 4096;
        int grid_curr[16][16], grid_fix[16][16];
        memset(grid_curr, 0, sizeof(grid_curr));
        memset(grid_fix, 0, sizeof(grid_fix));
        const double a3_fix = sqrt(7.0) - 2.0; /* Q-independent replacement for alpha_3 */
        for (int n = 0; n < N; ++n) {
            /* Call live C11 scar_noble8_kronecker_dither on columns 0 and 3 (step = n -> s32 = n + 1) */
            double x0 = (double)scar_noble8_kronecker_dither((uint64_t)n, 0, 0) + 0.5;
            double y_curr = (double)scar_noble8_kronecker_dither((uint64_t)n, 0, 3) + 0.5;
            double v_fix = (double)(n + 1) * a3_fix;
            double y_fix = v_fix - floor(v_fix);
            int ix = (int)(x0 * 16.0); if (ix < 0) ix = 0; if (ix > 15) ix = 15;
            int iy1 = (int)(y_curr * 16.0); if (iy1 < 0) iy1 = 0; if (iy1 > 15) iy1 = 15;
            int iy2 = (int)(y_fix  * 16.0); if (iy2 < 0) iy2 = 0; if (iy2 > 15) iy2 = 15;
            grid_curr[ix][iy1]++;
            grid_fix[ix][iy2]++;
        }
        int empty_curr = 0, empty_fix = 0;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                if (grid_curr[i][j] == 0) ++empty_curr;
                if (grid_fix[i][j]  == 0) ++empty_fix;
            }
        }
        SCAR_REQUIRE(empty_curr > 200 && empty_fix == 0);
        fprintf(f, "noble8_2d_audit\t16x16_N=4096\t%d.0\t%d.0\t0.0\tempty_bins_a0_a3=%d/256;with_sqrt7=%d/256\t1\n",
                empty_curr, empty_fix, empty_curr, empty_fix);
    }
    fclose(f);
}

int main(int argc, char** argv) {
    const char* out_dir = (argc > 1 && argv[1][0] != '\0') ? argv[1] : "out";
    printf("[Paper 0 Math Suite] Running 8 theorem verification suites -> %s/\n", out_dir);
    run_exp1_2e_bit_exact(out_dir);
    printf("  [PASS] Exp 1: Theorem 1 (2^E 0-ULP, uint64 ldexp, bilateral Ruiz, 73-dec pullback)\n");
    run_exp2_e8_deadzone_multishell(out_dir);
    printf("  [PASS] Exp 2: Theorem 2 (Conway-Sloane O(8), H_8 Dead-Zone 225/240, E8-MultiShell)\n");
    run_exp3_c1_ternary_smoothness(out_dir);
    printf("  [PASS] Exp 3: Theorem 3 (Rational C^1 ternary smoothness & exact Lipschitz bound)\n");
    run_exp4_cayley_woodbury_symplectic(out_dir);
    printf("  [PASS] Exp 4: Theorem 4 (Cayley-Woodbury orthogonality, U=-V fallback, L-layer reversal)\n");
    run_exp5_behrens_scharf_branchc(out_dir);
    printf("  [PASS] Exp 5: Theorem 5 (Behrens-Scharf 1/sin^2 bound, ridge convexity, Branch C)\n");
    run_exp6_tsallis15_fenchel_young(out_dir);
    printf("  [PASS] Exp 6: Theorem 6 (Tsallis-1.5 bracket, Fenchel-Young identities & gradient)\n");
    run_exp7_gf2_crc32_and_spans(out_dir);
    printf("  [PASS] Exp 7: Theorem 7 (GF(2) incremental CRC32 & O(N log N) disjoint spans)\n");
    run_exp8_zero_gaussian_frames(out_dir);
    printf("  [PASS] Exp 8: Theorem 8 (FWHT-64, Fresnel-MGS2, GF(8) Welch & Noble-8 QMC audit)\n");
    printf("[Paper 0 Math Suite] ALL 8 THEOREM SUITES PASSED WITH ZERO FAILURES!\n");
    return 0;
}

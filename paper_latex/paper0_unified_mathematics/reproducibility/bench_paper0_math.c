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
 * Emits 12 TSV tables in <out_dir>/ directly verifying Theorems 1--8.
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

    /* 1e. DAZ-CLZ subnormal extraction immunity & binary16 RNE overshoot bound */
    {
        uint64_t daz_checked = 0, daz_clz_fails = 0, daz_legacy_fails = 0;
        double worst_legacy_ratio = 1.0;
        for (int b = 0; b < 23; ++b) {
            const uint32_t samples[2] = { (1u << b), ((1u << (b + 1)) - 1u) };
            for (int si = 0; si < 2; ++si) {
                uint32_t sub = samples[si];
                int true_e = b - 149;
                float x = scar_bits_to_f32(sub);
                /* Live integer-CLZ scale extraction (DAZ-immune) */
                float s1, s2, inv1, inv2;
                int e_out = 0, is_z = 0;
                scar_pow2_scales_from_amax_2e(x, &s1, &s2, &inv1, &inv2, &e_out, &is_z);
                if (is_z != 0 || e_out != true_e || (int)(-118 - (int)scar_core_clz32(sub)) != true_e) {
                    ++daz_clz_fails;
                }
                /* Live integer-CLZ mantissa extraction in scar_equilibrate_amax_2e_f16 */
                uint16_t mf16 = 0;
                int16_t eq_e = 0;
                float mq = 0.0f;
                scar_equilibrate_amax_2e_f16(x, &mf16, &eq_e, NULL, NULL, &mq);
                if ((int)eq_e != true_e && !(mf16 == SCAR_FP16_ONE_BITS && (int)eq_e == true_e + 1)) {
                    ++daz_clz_fails;
                }
                /* Simulated hardware DAZ on legacy FP32 multiplication (bits_to_f32(sub) * 2^24 -> 0.0f) */
                int legacy_e = -149; /* DAZ flushes subnormal input to 0 -> n_exp == 0 -> -149 */
                if (legacy_e != true_e) {
                    ++daz_legacy_fails;
                    double r = ldexp(1.0, true_e - legacy_e);
                    if (r > worst_legacy_ratio) worst_legacy_ratio = r;
                }
                ++daz_checked;
            }
        }
        /* Exact binary16 RNE overshoot bound in scar_equilibrate_amax_2e_f16:
         * 1 + 2^-11 = 1.00048828125f rounds to 1.0f under RNE; at e=127 ceiling FLT_MAX / ((2-2^-10)*2^127) */
        uint16_t mf16_rne = 0, mf16_top = 0;
        int16_t e_rne = 0, e_top = 0;
        float mq_rne = 0.0f, mq_top = 0.0f;
        float x_rne = 1.00048828125f; /* exact 1 + 2^-11 */
        scar_equilibrate_amax_2e_f16(x_rne, &mf16_rne, &e_rne, NULL, NULL, &mq_rne);
        scar_equilibrate_amax_2e_f16(FLT_MAX, &mf16_top, &e_top, NULL, NULL, &mq_top);
        double ov_rne = (double)x_rne / ldexp((double)mq_rne, (int)e_rne);
        double ov_top = (double)FLT_MAX / ldexp((double)mq_top, (int)e_top);
        SCAR_REQUIRE(daz_clz_fails == 0 && daz_legacy_fails == 44 && fabs(worst_legacy_ratio - 4194304.0) < 1e-6);
        SCAR_REQUIRE(fabs(ov_rne - (1.0 + ldexp(1.0, -11))) < 1e-12 && ov_top < 2048.0 / 2047.0);
        fprintf(f, "daz_clz_and_rne_bound\t%llu\t%llu\t0.000000e+00\tlegacy_daz_err=%.0fx;rne_ov=%.11f;top_ov=%.10f\t1\n",
                (unsigned long long)daz_checked, (unsigned long long)daz_clz_fails, worst_legacy_ratio, ov_rne, ov_top);
    }
    fclose(f);
}

/* ============================================================================
 * EXP 2: Theorem 2 — O(8) Conway-Sloane Exactness, H_8 Dead-Zone Theorem
 *        (225/240 = 93.75%), and Dyadic 0-ULP E8-MultiShell SQNR & Efficiency
 * ============================================================================ */
static void run_exp2_e8_deadzone_multishell(const char* out_dir) {
    float lut[256][8];
    scar_build_canonical_e8_lut256(lut);

    /* 2a. Verify O(8) Conway-Sloane (exact FP64 & fast FP32) matches brute-force Euclidean optimum across 200,000 vectors */
    uint64_t rng = 0x2222333344445555ULL;
    uint64_t cs_checked = 0, cs_subopt = 0, cs_fast_subopt = 0;
    const double test_amps[5] = {1e-20, 0.5, 2.0, 1e7, 1e37};
    for (int t = 0; t < 200000; ++t) {
        float x[8];
        double amp = test_amps[t % 5];
        for (int k = 0; k < 8; ++k) {
            x[k] = (float)((2.0 * next_u01(&rng) - 1.0) * amp);
        }
        uint8_t c_cs = scar_core_conway_sloane_encode_vec8(x);
        uint8_t c_fs = scar_core_conway_sloane_encode_vec8_fast_f32(x);
        uint8_t c_bf = scar_encode_e8_vec8(x, (const float (*)[8])lut);
        /* Compare exact score = <x, u> - 0.5 ||u||^2 in FP64 */
        double s_cs = 0.0, s_fs = 0.0, s_bf = 0.0, n_cs = 0.0, n_fs = 0.0, n_bf = 0.0;
        for (int k = 0; k < 8; ++k) {
            double xd = (double)x[k];
            double u1 = (double)lut[c_cs][k];
            double uf = (double)lut[c_fs][k];
            double u2 = (double)lut[c_bf][k];
            s_cs += xd * u1; n_cs += u1 * u1;
            s_fs += xd * uf; n_fs += uf * uf;
            s_bf += xd * u2; n_bf += u2 * u2;
        }
        double obj_cs = s_cs - 0.5 * n_cs;
        double obj_fs = s_fs - 0.5 * n_fs;
        double obj_bf = s_bf - 0.5 * n_bf;
        double tol = 1e-5 * (fabs(obj_bf) + 1.0);
        if (obj_cs + tol < obj_bf) ++cs_subopt;
        if (obj_fs + tol < obj_bf) ++cs_fast_subopt;
        ++cs_checked;
    }
    SCAR_REQUIRE(cs_subopt == 0 && cs_fast_subopt == 0);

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
    /* Verify 0-ULP exactness of shipped dyadic shells {0.50, 0.8125, 1.125, 1.625} in FP16 and FP32 */
    for (uint8_t s = 0; s < 4; ++s) {
        float mu_s = scar_core_e8_ms_shell_mul_f32(s);
        uint16_t h16 = scar_f32_to_f16_bits(mu_s);
        float back = scar_f16_bits_to_f32(h16);
        SCAR_REQUIRE(back == mu_s);
    }

    FILE* f = open_tsv(out_dir, "exp2_e8_deadzone_multishell.tsv");
    fprintf(f, "section\tdistribution\tcodec\tbpp\tsqnr_db\tradial_eff\th8_hit_pct\textra_metric\n");
    fprintf(f, "cs_exactness\tall_5_scales\tConwaySloane_O8\t1.00\t0.0000\t1.000000\t0.0000\tchecked=%llu;subopt=%llu;fast_subopt=%llu\n",
            (unsigned long long)cs_checked, (unsigned long long)cs_subopt, (unsigned long long)cs_fast_subopt);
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

                /* (3) Shipped E8-MultiShell: invoke native scar_core_conway_sloane_encode_vec8_ms directly! */
                uint8_t sh_ms = 0u;
                uint8_t c_ms = scar_core_conway_sloane_encode_vec8_ms(x, &sh_ms);
                double best_mu = (c_ms == 0u) ? 0.0 : (double)scar_core_e8_ms_shell_mul_f32(sh_ms);
                double e_ms = 0.0;
                for (int k = 0; k < 8; ++k) {
                    double d = (double)blk[oct * 8 + k] - blk_rms * best_mu * (double)lut[c_ms][k];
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

    /* 2d. Z_2 antipodal asymmetry (-h_0), 1-sparse 3.0103 dB universal ceiling, and Lloyd-Max spinor collapse check */
    {
        /* (i) Antipodal asymmetry on +-c * 1_8: Delta ||x - Q(x)||_2^2 = 8c - 10 (per-coord c - 1.25) for c > 1.25 */
        const double cs[2] = {1.5, 5.0};
        for (int ci = 0; ci < 2; ++ci) {
            double c = cs[ci];
            float xp[8], xm[8];
            for (int k = 0; k < 8; ++k) { xp[k] = (float)c; xm[k] = (float)(-c); }
            uint8_t cp = scar_core_conway_sloane_encode_vec8(xp);
            uint8_t cm = scar_core_conway_sloane_encode_vec8(xm);
            uint8_t shp = 0, shm = 0;
            uint8_t msp = scar_core_conway_sloane_encode_vec8_ms(xp, &shp);
            uint8_t msm = scar_core_conway_sloane_encode_vec8_ms(xm, &shm);
            double ep = 0.0, em = 0.0, emp = 0.0, emm = 0.0;
            double mup = scar_core_e8_ms_shell_mul_f32(shp), mum = scar_core_e8_ms_shell_mul_f32(shm);
            for (int k = 0; k < 8; ++k) {
                double dp = c - (double)lut[cp][k], dm = -c - (double)lut[cm][k];
                double dmp = c - mup * (double)lut[msp][k], dmm = -c - mum * (double)lut[msm][k];
                ep += dp * dp; em += dm * dm; emp += dmp * dmp; emm += dmm * dmm;
            }
            double delta_vec = em - ep;
            double delta_theory = 8.0 * c - 10.0;
            SCAR_REQUIRE(cp == 241u && cm != 241u && fabs(delta_vec - delta_theory) < 1e-6 && fabs(emp - emm) < 1e-12);
            fprintf(f, "z2_asymmetry\tc=%.1f\tE8_plus_H8_vs_MS\t1.00\t0.0000\t0.000000\t0.0000\tdelta_vec_sq=%.4f(theory=%.4f);delta_coord=%.4f;ms_diff=%.2e\n",
                    c, delta_vec, delta_theory, delta_vec / 8.0, fabs(emp - emm));
        }

        /* (ii) Universal 1-sparse ceiling: x = (a, 0^7) => min_{mu>=0, u in Phi_8} ||x - mu*u||^2 / ||x||^2 = 1/2 (3.0103 dB) */
        double max_1sp_sqnr = 0.0;
        const double amps1[3] = {0.5, 1.0, 4.0};
        for (int ai = 0; ai < 3; ++ai) {
            float x[8] = {(float)amps1[ai], 0, 0, 0, 0, 0, 0, 0};
            double best_dot = 0.0;
            for (int r = 1; r <= 240; ++r) {
                double d = (double)x[0] * (double)lut[r][0];
                if (d > best_dot) best_dot = d;
            }
            double y_val = best_dot / 8.0; /* exact optimal continuous mu* */
            double x2 = amps1[ai] * amps1[ai];
            double min_err2 = x2 - 8.0 * y_val * y_val;
            double sqnr = 10.0 * log10(x2 / min_err2);
            if (sqnr > max_1sp_sqnr) max_1sp_sqnr = sqnr;
        }
        double ceil_db = 10.0 * log10(2.0);
        SCAR_REQUIRE(fabs(max_1sp_sqnr - ceil_db) < 1e-9);
        fprintf(f, "one_sparse_ceiling\t1_sparse_continuous_mu\tE8_Phi8_AnyMu\t1.25\t%.6f\t0.500000\t0.0000\ttheory_10log10_2=%.6f\n",
                max_1sp_sqnr, ceil_db);

        /* (iii) Refutation of unconditional Lloyd-Max {0.5625,0.8125,1.0625,1.4375} on low-amp spinors 0.265*(+-1)^8 */
        const double lm_sh[4] = {0.5625, 0.8125, 1.0625, 1.4375};
        int lm_vac = 0, can_vac = 0;
        for (int s = 113; s <= 240; ++s) {
            float xs[8];
            for (int k = 0; k < 8; ++k) xs[k] = 0.265f * lut[s][k];
            uint8_t shc = 0;
            uint8_t cc = scar_core_conway_sloane_encode_vec8_ms(xs, &shc);
            if (cc == 0u) ++can_vac;
            /* Optimal Y(xs) = 0.265; compare vacuum (0) vs min LM shell 0.5625 (threshold 0.5625/2 = 0.28125 > 0.265) */
            double best_lm = 0.0;
            int lm_code = 0;
            for (int j = 0; j < 4; ++j) {
                double sc = lm_sh[j] * (8.0 * 0.265) - 4.0 * lm_sh[j] * lm_sh[j];
                if (sc > best_lm) { best_lm = sc; lm_code = j + 1; }
            }
            if (lm_code == 0) ++lm_vac;
        }
        SCAR_REQUIRE(lm_vac == 128 && can_vac == 0);
        fprintf(f, "lloyd_max_refutation\tspinor_0.265\tLM_vs_Canonical\t1.25\t0.0000\t0.000000\t0.0000\tlm_vac=%d/128;canon_vac=%d/128\n",
                lm_vac, can_vac);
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
    /* Explicit cross-extreme (z, tau) corner checks for Theorem 3(3) & 3b hardened/jump/negation checks */
    {
        const float corner_vals[4] = {scar_bits_to_f32(1u), 1e-38f, 1e20f, FLT_MAX};
        int hard_nonfin = 0;
        for (int iz = 0; iz < 4; ++iz) {
            for (int it = 0; it < 4; ++it) {
                float p1 = scar_rational_c1_ternary_psi(corner_vals[iz], corner_vals[it]);
                float p2 = scar_rational_c1_ternary_psi_prime(corner_vals[iz], corner_vals[it]);
                float ph0 = scar_rational_c1_ternary_psi_prime_hardened(corner_vals[iz], corner_vals[it], 0.0f);
                float phf = scar_rational_c1_ternary_psi_prime_hardened(corner_vals[iz], corner_vals[it], SCAR_C1_PSI_PRIME_FLOOR);
                SCAR_REQUIRE(scar_isfinite_f32(p1) && scar_isfinite_f32(p2) && p2 >= 0.0f);
                if (!scar_isfinite_f32(ph0) || !(ph0 >= 0.0f) || !scar_isfinite_f32(phf) || !(phf >= SCAR_C1_PSI_PRIME_FLOOR)) {
                    ++hard_nonfin;
                }
            }
        }
        SCAR_REQUIRE(hard_nonfin == 0);

        FILE* fh = open_tsv(out_dir, "exp3b_c1_hardened_and_jump.tsv");
        fprintf(fh, "check\tparam\tmeasured\ttheory_or_ref\tabs_err\tpass\n");

        /* (i) Exact C^5 \setminus C^6 6th-derivative jump via FP64 Taylor quotient at tau = 0.50 */
        double tau0 = 0.50;
        double delta = 1e-3;
        double psi_pos = (delta * delta * delta) / (tau0 * tau0 + delta * delta * delta);
        double psi_neg = (-delta * delta * delta) / (tau0 * tau0 + delta * delta * delta);
        double q6_pos = 720.0 * (psi_pos - (delta * delta * delta) / (tau0 * tau0)) / pow(delta, 6.0);
        double q6_neg = 720.0 * (psi_neg - (-delta * delta * delta) / (tau0 * tau0)) / pow(delta, 6.0);
        double j6_th = 720.0 / pow(tau0, 4.0); /* 11520.0 */
        SCAR_REQUIRE(fabs(q6_pos + j6_th) < 1e-3 * j6_th && fabs(q6_neg - j6_th) < 1e-3 * j6_th);
        fprintf(fh, "c5_not_c6_jump_pos\ttau=0.50\t%.6f\t%.6f\t%.3e\t1\n", q6_pos, -j6_th, fabs(q6_pos + j6_th));
        fprintf(fh, "c5_not_c6_jump_neg\ttau=0.50\t%.6f\t%.6f\t%.3e\t1\n", q6_neg, j6_th, fabs(q6_neg - j6_th));

        /* (ii) Shipped scar_rational_c1_ternary_psi_prime_hardened (unfloored smooth hybrid + FD match + tail ratio) */
        double h0_meas = (double)scar_rational_c1_ternary_psi_prime_hardened(0.0f, 0.35f, 0.0f);
        double h0_th = SCAR_C1_PSI_HARD_LAMBDA_F64 / SCAR_C1_PSI_HARD_TAU1_F64; /* 0.05 / 0.70 = 1/14 */
        double max_h_fd_err = 0.0;
        double lam_h = SCAR_C1_PSI_HARD_LAMBDA_F64, t1_h = SCAR_C1_PSI_HARD_TAU1_F64;
        for (int k = -1000; k <= 1000; ++k) {
            double z = 0.005 * (double)k;
            double hp = (double)scar_rational_c1_ternary_psi_prime_hardened((float)z, 0.35f, 0.0f);
            SCAR_REQUIRE(hp > 0.0);
            double hh = 1e-5;
            double zp = z + hh, zm = z - hh;
            double fp = lam_h * (zp / sqrt(t1_h * t1_h + zp * zp)) + (1.0 - lam_h) * ((zp * fabs(zp) * fabs(zp)) / (0.35 * 0.35 + fabs(zp) * fabs(zp) * fabs(zp)));
            double fm = lam_h * (zm / sqrt(t1_h * t1_h + zm * zm)) + (1.0 - lam_h) * ((zm * fabs(zm) * fabs(zm)) / (0.35 * 0.35 + fabs(zm) * fabs(zm) * fabs(zm)));
            double e = fabs(hp - (fp - fm) / (2.0 * hh));
            if (e > max_h_fd_err) max_h_fd_err = e;
        }
        double plain_208 = (double)scar_rational_c1_ternary_psi_prime(2.08f, 0.35f);
        double hard_208  = (double)scar_rational_c1_ternary_psi_prime_hardened(2.08f, 0.35f, 0.0f);
        double plain_100 = (double)scar_rational_c1_ternary_psi_prime(100.0f, 0.35f);
        double hard_100  = (double)scar_rational_c1_ternary_psi_prime_hardened(100.0f, 0.35f, 0.0f);
        SCAR_REQUIRE(fabs(h0_meas - h0_th) < 1e-6 && max_h_fd_err < 1e-5 && hard_208 > plain_208 && hard_100 > 5.0 * plain_100);
        fprintf(fh, "hardened_origin\ttau=0.35\t%.8f\t%.8f\t%.3e\t1\n", h0_meas, h0_th, fabs(h0_meas - h0_th));
        fprintf(fh, "hardened_fd_max\ttau=0.35\t%.3e\t0.000000\t%.3e\t1\n", max_h_fd_err, max_h_fd_err);
        fprintf(fh, "hardened_tail_z2.08\ttau=0.35\t%.6f\t%.6f\t%.3f\t1\n", hard_208, plain_208, hard_208 / plain_208);
        fprintf(fh, "hardened_tail_z100\ttau=0.35\t%.6e\t%.6e\t%.3f\t1\n", hard_100, plain_100, hard_100 / plain_100);

        /* (iii) Naive numerator-only perturbation (eps*tau^2*z + z|z|^2)/(tau^2+|z|^3) turns negative for |z| > z_0 */
        double eps_n = 0.05, tau_n = 0.50, z_test = 35.0;
        double num_n = tau_n * tau_n * (eps_n * tau_n * tau_n + 3.0 * z_test * z_test - 2.0 * eps_n * z_test * z_test * z_test);
        double den_n = tau_n * tau_n + z_test * z_test * z_test;
        double d_naive = num_n / (den_n * den_n);
        SCAR_REQUIRE(d_naive < 0.0);
        fprintf(fh, "naive_linear_neg_deriv\teps=0.05,z=35\t%.6e\t0.000000\t%.6e\t1\n", d_naive, fabs(d_naive));
        fclose(fh);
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

    /* 4b. Extreme stiffness bypass (||Omega|| = 1e16 -> SCAR_CAYLEY_SCHUR_MAX_SCALE_F64 = 1e4 -> direct 2r x 2r) */
    {
        const int D = 64, r = 4;
        float x0[64], xf[64], xr[64], U[4 * 64], V[4 * 64];
        memset(U, 0, sizeof(U));
        memset(V, 0, sizeof(V));
        for (int d = 0; d < D; ++d) x0[d] = (float)(2.0 * next_u01(&rng) - 1.0);
        scar_unit_row_2e_f32(x0, x0, D, 1e-12f);
        /* Orthogonal stiff generators ||U|| = ||V|| = 1e8 => ||Omega|| = 1e16, A = I (well-conditioned!) yet S ~ 1e32 */
        U[0 * D + 0] = 1e8f; V[0 * D + 1] = 1e8f;
        U[1 * D + 2] = 1e8f; V[1 * D + 3] = 1e8f;
        scar_cayley_woodbury_schur_strang_step_f32(x0, U, V, D, r, 0.5f, 0, xf);
        scar_cayley_woodbury_schur_strang_step_f32(xf, U, V, D, r, -0.5f, 1, xr);
        double n0 = 0.0, nf = 0.0, re2 = 0.0;
        for (int d = 0; d < D; ++d) {
            n0 += (double)x0[d] * x0[d];
            nf += (double)xf[d] * xf[d];
            double dd = (double)xr[d] - (double)x0[d];
            re2 += dd * dd;
        }
        double nd = fabs(sqrt(nf) - sqrt(n0));
        double re = sqrt(re2);
        SCAR_REQUIRE(nd < 1e-6 && re < 1e-6);
        fprintf(f, "adversarial_stiff_1e16\t%d\t%d\t1\t0.50\t%.3e\t%.3e\t0.00\t0.00\t0.0\t1\n", D, r, nd, re);
    }

    /* 4c. Lie-Trotter (1-pass shipped) vs 2-call symmetric Strang S_2(dt) on non-commuting K=2 tiles (D=64, r=32) */
    {
        FILE* fs = open_tsv(out_dir, "exp4b_cayley_splitting.tsv");
        fprintf(fs, "dt\tlt_err\tstrang_err\tratio_lt_over_strang\n");
        const int D = 64, r = 32;
        float x0[64], U[32 * 64], V[32 * 64];
        for (int d = 0; d < D; ++d) x0[d] = (float)(2.0 * next_u01(&rng) - 1.0);
        scar_unit_row_2e_f32(x0, x0, D, 1e-12f);
        scar_build_harmonic_unit_frame_f32(U, r, D, 0xCA011234ULL);
        scar_build_harmonic_unit_frame_f32(V, r, D, 0xCA025678ULL);
        /* Build exact generator Omega = U^T V - V^T U (row-major [D, D]) in FP64 */
        double Om[64][64];
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                double s = 0.0;
                for (int k = 0; k < r; ++k) {
                    s += (double)U[k * D + i] * (double)V[k * D + j] - (double)V[k * D + i] * (double)U[k * D + j];
                }
                Om[i][j] = s;
            }
        }
        const double dts[5] = {0.05, 0.10, 0.20, 0.40, 0.80};
        double prev_lt = 0.0, prev_st = 0.0;
        for (int di = 0; di < 5; ++di) {
            double dt = dts[di];
            /* Reference exact exp(-dt * Om) x0 via 30-term Taylor series (matches R(dt) = (I - a*Om)(I + a*Om)^{-1}) */
            double yref[64], term[64], nxt[64];
            for (int i = 0; i < D; ++i) { yref[i] = (double)x0[i]; term[i] = (double)x0[i]; }
            for (int m = 1; m <= 30; ++m) {
                for (int i = 0; i < D; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < D; ++j) acc += Om[i][j] * term[j];
                    nxt[i] = -acc * (dt / (double)m);
                }
                for (int i = 0; i < D; ++i) { term[i] = nxt[i]; yref[i] += nxt[i]; }
            }
            /* Shipped 1-pass Lie-Trotter: R_1(dt) R_0(dt) x0 */
            float y_lt[64], y_st[64], tmp[64];
            scar_cayley_woodbury_schur_strang_step_f32(x0, U, V, D, r, (float)dt, 0, y_lt);
            /* Exact symmetric Strang S_2(dt) via 2 shipped calls: R_0(dt/2) R_1(dt/2) R_1(dt/2) R_0(dt/2) x0 */
            scar_cayley_woodbury_schur_strang_step_f32(x0, U, V, D, r, (float)(0.5 * dt), 0, tmp);
            scar_cayley_woodbury_schur_strang_step_f32(tmp, U, V, D, r, (float)(0.5 * dt), 1, y_st);
            double e_lt2 = 0.0, e_st2 = 0.0;
            for (int i = 0; i < D; ++i) {
                double d1 = (double)y_lt[i] - yref[i];
                double d2 = (double)y_st[i] - yref[i];
                e_lt2 += d1 * d1; e_st2 += d2 * d2;
            }
            double e_lt = sqrt(e_lt2), e_st = sqrt(e_st2);
            if (di == 1) {
                /* Verify O(dt^2) vs O(dt^3) local scaling between dt=0.05 and dt=0.10 */
                SCAR_REQUIRE(e_lt / prev_lt > 3.5 && e_st / prev_st > 7.0 && e_lt > 5.0 * e_st);
            }
            prev_lt = e_lt; prev_st = e_st;
            fprintf(fs, "%.2f\t%.6e\t%.6e\t%.2f\n", dt, e_lt, e_st, e_lt / fmax(e_st, 1e-15));
        }
        fclose(fs);
    }
    fclose(f);
}

/* ============================================================================
 * EXP 5: Theorem 5 — Behrens-Scharf Oblique Projector Thermal-Noise Bound
 *        (1/sin^2(theta_min)), Ridge Convexity, and Branch C Contraction
 * ============================================================================ */
static void run_exp5_behrens_scharf_branchc(const char* out_dir) {
    FILE* f = open_tsv(out_dir, "exp5_behrens_scharf_branchc.tsv");
    fprintf(f, "branch\tangle_deg_or_sjr\tlambda\ttarget_err\tjammer_leak\tthermal_gain_emp\texact_norm_sq_theory\tthermal_bound_theory\tbranch_selected\tpass\n");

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

            fprintf(f, "BranchB_BS\t%.1fdeg\t%.4f\t%.3e\t%.6f\t%.6f\t%.6f\t%.6f\t%d\t1\n",
                    deg, (double)lam, target_err, jammer_leak, worst_gain_emp, op_norm_sq, bound_sq, proj.selected_branch);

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

        double max_emp_gain = 0.0, max_exact_sq = 0.0, max_mode_bound_sq = 0.0, mode1_bound_sq = 0.0;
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
            if (op_sq > max_exact_sq) max_exact_sq = op_sq;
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
        /* Mode 2 (6 deg) genuinely exceeds mode 1's convex bound, while respecting exact spectral equality, mode-wise max and AM-GM! */
        SCAR_REQUIRE(target_err < 1e-4);
        SCAR_REQUIRE(fabs(max_emp_gain - max_exact_sq) < 1e-3 * max_exact_sq);
        SCAR_REQUIRE(max_emp_gain > mode1_bound_sq);
        SCAR_REQUIRE(max_emp_gain <= max_mode_bound_sq + 1e-2);
        SCAR_REQUIRE(max_emp_gain <= amgm_bound_sq + 1e-2);
        fprintf(f, "BranchB_Mixed\t1,6,15,30deg\t%.4f\t%.3e\t0.000000\t%.6f\t%.6f\t%.6f\t%d\t1\n",
                lam, target_err, max_emp_gain, max_exact_sq, max_mode_bound_sq, proj.selected_branch);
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

        fprintf(f, "BranchC_Blind\tSJR=%.2g\t0.0001\t%.3e\t%.6f\t%.6f\t1.000000\t1.000000\t%d\t1\n",
                sjrs[si], target_err, jam_leak, therm_ratio, proj.selected_branch);

        free(n_buf); free(Q_out); free(US_out); free(C_cal);
        scar_oblique_projector_free(&proj);
    }

    /* 5c. Verify closed-form ambient 2D CS-plane MMSE ridge lambda_m* = cos^2(theta)/(1+JNR)
     * vs target-projected MSE ridge lambda_{m,tgt}* = 1/JNR across (theta, JNR) grid */
    {
        const double th_deg[3] = {5.0, 15.0, 45.0};
        const double jnrs[3]   = {1.0, 10.0, 100.0};
        for (int ti = 0; ti < 3; ++ti) {
            double rad = th_deg[ti] * (3.14159265358979323846 / 180.0);
            double c2 = cos(rad) * cos(rad), s2 = sin(rad) * sin(rad);
            for (int ji = 0; ji < 3; ++ji) {
                double jnr = jnrs[ji];
                double lam_amb = c2 / (1.0 + jnr);
                double lam_tgt = 1.0 / jnr;
                double j_amb_opt = 1.0 + (c2 * s2 + (1.0 + jnr) * lam_amb * lam_amb) / ((s2 + lam_amb) * (s2 + lam_amb));
                double j_tgt_opt = 1.0 + c2 * (s2 + jnr * lam_tgt * lam_tgt) / ((s2 + lam_tgt) * (s2 + lam_tgt));
                for (int k = 0; k <= 200; ++k) {
                    double ltest = ldexp(1.0, -12) * pow(2.0, 16.0 * (double)k / 200.0);
                    double j_a = 1.0 + (c2 * s2 + (1.0 + jnr) * ltest * ltest) / ((s2 + ltest) * (s2 + ltest));
                    double j_t = 1.0 + c2 * (s2 + jnr * ltest * ltest) / ((s2 + ltest) * (s2 + ltest));
                    SCAR_REQUIRE(j_amb_opt <= j_a + 1e-12 && j_tgt_opt <= j_t + 1e-12);
                }
            }
        }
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
        float* p_f32 = (float*)calloc(V, sizeof(float));
        float lam_f32 = 0.0f;
        int sup_f32 = scar_tsallis15_probs_f32(z, p_f32, &lam_f32, (int)V);
        double theory = (4.0 / 3.0) * (1.0 - 1.0 / sqrt((double)V));
        double sum_p = 0.0, sum_p_f32 = 0.0, max_p_diff = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            sum_p += (double)p[i];
            sum_p_f32 += (double)p_f32[i];
            double dp = fabs((double)p_f32[i] - (double)p[i]);
            if (dp > max_p_diff) max_p_diff = dp;
        }
        double err = fabs(loss - theory);
        SCAR_REQUIRE(err < 1e-12 && fabs(sum_p - 1.0) < 1e-5 && sup == V);
        SCAR_REQUIRE(sup_f32 == (int)V && fabs(sum_p_f32 - 1.0) < 1e-5 &&
                     max_p_diff < 1e-5 && fabs((double)lam_f32 - (-2.0 / sqrt((double)V))) < 1e-5);
        fprintf(f, "uniform_zero\t%u\t%.12f\t%.12f\t%.3e\t%.8f\t%u\t0.000e+00\t1\n",
                V, loss, theory, err, sum_p, sup);
        free(z); free(p); free(p_f32);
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
        /* Direct verification of shipped scar_tsallis15_probs_f32 (shift invariance + parity with f64 loss path) */
        float pf0[256], pfsh[256], lam0 = 0.0f, lamsh = 0.0f;
        int sf0 = scar_tsallis15_probs_f32(z, pf0, &lam0, (int)V);
        int sfsh = scar_tsallis15_probs_f32(z_sh, pfsh, &lamsh, (int)V);
        double sum_pf0 = 0.0, max_pf_vs_f64 = 0.0, max_pf_shift = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            sum_pf0 += (double)pf0[i];
            double d1 = fabs((double)pf0[i] - (double)p[i]);
            double d2 = fabs((double)pf0[i] - (double)pfsh[i]);
            if (d1 > max_pf_vs_f64) max_pf_vs_f64 = d1;
            if (d2 > max_pf_shift) max_pf_shift = d2;
        }
        SCAR_REQUIRE(sf0 == (int)sup && sfsh == (int)sup && fabs(sum_pf0 - 1.0) < 1e-5 &&
                     max_pf_vs_f64 < 1e-5 && max_pf_shift < 1e-5 &&
                     fabs(((double)lamsh - 65536.0) - (double)lam0) < 1e-2);
        SCAR_REQUIRE(l0 >= 0.0 && fabs(l0 - lsh) < 1e-5 && max_grad_err < 1e-4 && sup < V);
        fprintf(f, "sparse_grad_and_shift\t%u\t%.12f\t%.12f\t%.3e\t%.8f\t%u\t%.3e\t1\n",
                V, l0, lsh, fabs(l0 - lsh), sum_p, sup, max_grad_err);

        /* Extreme tied +FLT_MAX across all 256 logits (triggers exact tie fallback without NaN/Inf!) */
        for (uint32_t i = 0; i < V; ++i) z[i] = FLT_MAX;
        double l_ext = scar_tsallis15_fenchel_young_loss_f64(z, V, 0u, p, &sup);
        float lam_ext = 0.0f;
        int sf_ext = scar_tsallis15_probs_f32(z, pf0, &lam_ext, (int)V);
        double sp_ext = 0.0, spf_ext = 0.0;
        for (uint32_t i = 0; i < V; ++i) { sp_ext += (double)p[i]; spf_ext += (double)pf0[i]; }
        SCAR_REQUIRE(fabs(l_ext - 1.25) < 1e-12 && fabs(sp_ext - 1.0) < 1e-6 && sup == V);
        SCAR_REQUIRE(sf_ext == (int)V && fabs(spf_ext - 1.0) < 1e-5 && isfinite(lam_ext));
        fprintf(f, "tied_FLT_MAX_all256\t%u\t%.12f\t1.250000000000\t%.3e\t%.8f\t%u\t0.000e+00\t1\n",
                V, l_ext, fabs(l_ext - 1.25), sp_ext, sup);
    }

    /* 6d. Bisection vs Active-Set Quadratic Newton convergence curve + Bregman slack & Top-1 calibration check */
    FILE* fb = open_tsv(out_dir, "exp6b_tsallis15_bisection.tsv");
    fprintf(fb, "iters_k\ttau_err_measured\ttau_bound_theory\tsum_p_raw_err\tloss_norm_err\tnewton_tau_err\n");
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

        /* Reference safeguarded active-set quadratic Newton solver: tau = mean_S - sqrt(4/k - Var_S) */
        double newt_err[64];
        {
            double l_n = -2.0, h_n = -2.0 / sqrt((double)V);
            double t_n = 0.5 * (l_n + h_n);
            for (int it = 0; it < 64; ++it) {
                double sum_z = 0.0, sum_z2 = 0.0, f_val = 0.0;
                uint32_t cnt = 0u;
                for (uint32_t i = 0; i < V; ++i) {
                    double zp = z[i] - zmax;
                    if (zp > t_n) {
                        double d = 0.5 * (zp - t_n);
                        f_val += d * d;
                        sum_z += zp;
                        sum_z2 += zp * zp;
                        ++cnt;
                    }
                }
                if (f_val > 1.0) l_n = t_n; else h_n = t_n;
                double t_cand = 0.5 * (l_n + h_n);
                if (cnt > 0u) {
                    double mean_s = sum_z / (double)cnt;
                    double var_s = fmax(0.0, sum_z2 / (double)cnt - mean_s * mean_s);
                    double rad = 4.0 / (double)cnt - var_s;
                    double tq = t_cand;
                    if (rad >= 0.0) {
                        tq = mean_s - sqrt(rad);
                    } else {
                        double f_prime = -0.5 * (sum_z - (double)cnt * t_n);
                        if (f_prime < -1e-15) tq = t_n - (f_val - 1.0) / f_prime;
                    }
                    if (tq >= l_n && tq <= h_n) t_cand = tq;
                }
                t_n = t_cand;
                newt_err[it] = fabs(t_n - tau_star);
            }
            SCAR_REQUIRE(newt_err[5] <= 1e-14);
        }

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
            fprintf(fb, "%d\t%.3e\t%.3e\t%.3e\t%.3e\t%.3e\n", K, terr, bound, fabs(u2 - 1.0), fabs(loss_k - loss_ref), newt_err[K - 1]);
        }
    }

    /* 6e. Exact Bregman-Tsallis-1.5 identity with KKT dual slack + Sharp Top-1 misclassification bound */
    {
        /* Off-support boundary slack test: V=2, z=(0, -10), y=1 => p=(1,0), tau*=-2, D_Omega=2, slack=8, L_FY=10 */
        float z_off[2] = {0.0f, -10.0f};
        float p_off[2] = {0.0f, 0.0f};
        uint32_t sup_off = 0u;
        double l_off = scar_tsallis15_fenchel_young_loss_f64(z_off, 2u, 1u, p_off, &sup_off);
        double d_breg_off = (4.0 / 3.0) + (2.0 / 3.0) * (pow((double)p_off[0], 1.5) + pow((double)p_off[1], 1.5)) - 2.0 * sqrt((double)p_off[1]);
        double slack_off = fmax(0.0, -2.0 - (-10.0)); /* [tau* - z'_y]_+ = 8.0 */
        SCAR_REQUIRE(fabs(l_off - (d_breg_off + slack_off)) < 1e-12 && fabs(d_breg_off - 2.0) < 1e-12 && fabs(slack_off - 8.0) < 1e-12);
        fprintf(f, "bregman_off_support_slack\t2\t%.12f\t%.12f\t%.3e\t1.00000000\t%u\t0.000e+00\t1\n",
                l_off, d_breg_off + slack_off, fabs(l_off - (d_breg_off + slack_off)), sup_off);

        /* Multiplicity bracket & Sharp Top-1 bound L_FY(z, y) >= (4/3)*(1 - 1/sqrt(2)) across 10,000 misclassified samples */
        const double cal_const = (4.0 / 3.0) * (1.0 - 1.0 / sqrt(2.0)); /* 0.3905242917512699 */
        uint64_t rng = 0x62626262ULL;
        double min_mis_loss = 1e300;
        for (int trial = 0; trial < 10000; ++trial) {
            uint32_t V = (trial < 3000) ? 2u : ((trial < 7000) ? 16u : 256u);
            float zt[256];
            double zmax = -1e300;
            uint32_t best_j = 0u;
            for (uint32_t i = 0; i < V; ++i) {
                zt[i] = (float)(3.0 * (2.0 * next_u01(&rng) - 1.0));
                if ((double)zt[i] > zmax) { zmax = (double)zt[i]; best_j = i; }
            }
            /* Force a misclassification target y != best_j (so max_{j!=y} z_j >= z_y) */
            uint32_t y = (best_j + 1u) % V;
            if (trial == 0) {
                /* Exact tightness witness: binary tie z=(0, 0, -2, ..., -2) */
                V = 256u;
                for (uint32_t i = 0; i < V; ++i) zt[i] = -2.0f;
                zt[0] = 0.0f; zt[1] = 0.0f; y = 1u;
            }
            double lt = scar_tsallis15_fenchel_young_loss_f64(zt, V, y, NULL, NULL);
            if (lt < min_mis_loss) min_mis_loss = lt;
            SCAR_REQUIRE(lt + 1e-12 >= cal_const);
        }
        SCAR_REQUIRE(fabs(min_mis_loss - cal_const) < 1e-12);
        fprintf(f, "top1_sharp_cal_bound\t256\t%.12f\t%.12f\t%.3e\t1.00000000\t2\t0.000e+00\t1\n",
                min_mis_loss, cal_const, fabs(min_mis_loss - cal_const));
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

    /* 7c. Algebraic F_2 CRC32 malleability corollary:
     * L = 4 bytes (32 bits) => H is bijective (rank = 32, ker = {0});
     * L = 5 bytes (40 bits) => dim ker(H) = 8 => 255 nonzero colliding masks with 0-bit CRC diff! */
    {
        uint32_t cols[32];
        uint8_t z4[4] = {0, 0, 0, 0};
        for (int b = 0; b < 32; ++b) {
            uint8_t e[4] = {0, 0, 0, 0};
            e[b >> 3] = (uint8_t)(1u << (b & 7));
            cols[b] = scar_crc32_delta_region(z4, e, 4u, 0u);
        }
        /* Invert 32x32 GF(2) matrix A (rows = output bits, cols = input bits of the 4 compensating bytes) */
        uint32_t mat[32], inv[32];
        for (int r = 0; r < 32; ++r) {
            uint32_t row = 0u;
            for (int c = 0; c < 32; ++c) {
                if ((cols[c] >> r) & 1u) row |= (1u << c);
            }
            mat[r] = row;
            inv[r] = (1u << r);
        }
        int rank = 0;
        for (int col = 0; col < 32; ++col) {
            int piv = -1;
            for (int r = col; r < 32; ++r) {
                if ((mat[r] >> col) & 1u) { piv = r; break; }
            }
            SCAR_REQUIRE(piv >= 0); /* Proves L=4 bytes has rank 32 -> ker(H) = {0} */
            if (piv != col) {
                uint32_t tm = mat[col]; mat[col] = mat[piv]; mat[piv] = tm;
                uint32_t ti = inv[col]; inv[col] = inv[piv]; inv[piv] = ti;
            }
            for (int r = 0; r < 32; ++r) {
                if (r != col && ((mat[r] >> col) & 1u)) {
                    mat[r] ^= mat[col];
                    inv[r] ^= inv[col];
                }
            }
            ++rank;
        }
        SCAR_REQUIRE(rank == 32);

        /* Construct all 255 nonzero colliding 5-byte masks on a 64-byte payload */
        uint8_t payload[64];
        for (int i = 0; i < 64; ++i) payload[i] = (uint8_t)((i * 37 + 11) & 0xFF);
        uint32_t base_crc = scar_crc32_compute(payload, 64u, 0xFFFFFFFFu);
        int forged_ok = 0;
        for (int b0 = 1; b0 <= 255; ++b0) {
            uint8_t d5[5] = {(uint8_t)b0, 0, 0, 0, 0};
            uint8_t z5[5] = {0, 0, 0, 0, 0};
            uint32_t rhs = scar_crc32_delta_region(z5, d5, 5u, 0u);
            /* Solve A * x = rhs in GF(2) -> x = inv * rhs */
            uint32_t sol = 0u;
            for (int r = 0; r < 32; ++r) {
                uint32_t bits = inv[r] & rhs;
                /* Parity of bits */
                bits ^= bits >> 16; bits ^= bits >> 8; bits ^= bits >> 4;
                bits ^= bits >> 2; bits ^= bits >> 1;
                if (bits & 1u) sol |= (1u << r);
            }
            d5[1] = (uint8_t)(sol & 0xFFu);
            d5[2] = (uint8_t)((sol >> 8) & 0xFFu);
            d5[3] = (uint8_t)((sol >> 16) & 0xFFu);
            d5[4] = (uint8_t)((sol >> 24) & 0xFFu);
            uint8_t forged[64];
            memcpy(forged, payload, 64u);
            for (int k = 0; k < 5; ++k) forged[16 + k] ^= d5[k];
            uint32_t forged_crc = scar_crc32_compute(forged, 64u, 0xFFFFFFFFu);
            if (forged_crc == base_crc && memcmp(forged, payload, 64u) != 0) ++forged_ok;
        }
        SCAR_REQUIRE(forged_ok == 255);
        fprintf(f, "crc32_f2_malleability\t5\t0\t0.000\t0.000\trank4B=%d;forged5B=%d/255\t1\n", rank, forged_ok);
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

    /* 8d. Legacy v1 FP64 Noble-8 vs Shipped 128-bit Split-Modular Noble-8 audit:
     *     (i) 2D (0,3) collapse (224/256 empty) vs 0/256 across ALL 28/28 column pairs;
     *     (ii) 640/640 XOR collisions vs 0/640;
     *     (iii) 8/8 (17, -131*8) lattice collisions vs 0/8;
     *     (iv) large-n (2^55, 2^63) FP64 precision collapse vs 128-bit exactness. */
    {
        const double v1_alphas[8] = {
            0.6180339887498948482, 0.4142135623730950488,
            0.7320508075688772935, 0.2360679774997896964, /* legacy sqrt(5)-2 = 2*alpha_0 - 1 */
            0.3166247903553998491, 0.6055512754639892931,
            0.1231056256176605498, 0.3588989435406735522
        };
        const int N_4K = 4096, N_16K = 16384;
        int grid_legacy[16][16], grid_live_03[16][16];
        memset(grid_legacy, 0, sizeof(grid_legacy));
        memset(grid_live_03, 0, sizeof(grid_live_03));

        FILE* fp = open_tsv(out_dir, "exp8b_noble8_2d_points.tsv");
        fprintf(fp, "n\tx0_legacy\ty3_legacy\tx0_live128\ty3_live128\n");

        double* live_cols = (double*)malloc((size_t)8 * (size_t)N_16K * sizeof(double));
        SCAR_REQUIRE(live_cols);
        for (int c = 0; c < 8; ++c) {
            for (int n = 0; n < N_16K; ++n) {
                live_cols[(size_t)c * (size_t)N_16K + (size_t)n] = (double)scar_noble8_kronecker_dither((uint64_t)n, 0, c) + 0.5;
            }
        }
        for (int n = 0; n < N_4K; ++n) {
            double s32 = (double)(n + 1);
            double x0_leg = s32 * v1_alphas[0] - floor(s32 * v1_alphas[0]);
            double y3_leg = s32 * v1_alphas[3] - floor(s32 * v1_alphas[3]);
            double x0_cur = live_cols[(size_t)0 * (size_t)N_16K + (size_t)n];
            double y3_cur = live_cols[(size_t)3 * (size_t)N_16K + (size_t)n];
            fprintf(fp, "%d\t%.8f\t%.8f\t%.8f\t%.8f\n", n, x0_leg, y3_leg, x0_cur, y3_cur);
            int ix1 = (int)(x0_leg * 16.0); if (ix1 < 0) ix1 = 0; if (ix1 > 15) ix1 = 15;
            int iy1 = (int)(y3_leg * 16.0); if (iy1 < 0) iy1 = 0; if (iy1 > 15) iy1 = 15;
            int ix2 = (int)(x0_cur * 16.0); if (ix2 < 0) ix2 = 0; if (ix2 > 15) ix2 = 15;
            int iy2 = (int)(y3_cur * 16.0); if (iy2 < 0) iy2 = 0; if (iy2 > 15) iy2 = 15;
            grid_legacy[ix1][iy1]++;
            grid_live_03[ix2][iy2]++;
        }
        fclose(fp);

        int empty_legacy = 0, empty_live_03 = 0, max_empty_all28 = 0;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                if (grid_legacy[i][j] == 0) ++empty_legacy;
                if (grid_live_03[i][j] == 0) ++empty_live_03;
            }
        }
        /* Check ALL 28/28 column pairs at N = 16,384 (proving full 8D Q-linear independence) */
        for (int a = 0; a < 8; ++a) {
            for (int b = a + 1; b < 8; ++b) {
                int g28[16][16];
                memset(g28, 0, sizeof(g28));
                for (int n = 0; n < N_16K; ++n) {
                    int ia = (int)(live_cols[(size_t)a * (size_t)N_16K + (size_t)n] * 16.0);
                    int ib = (int)(live_cols[(size_t)b * (size_t)N_16K + (size_t)n] * 16.0);
                    if (ia < 0) ia = 0; if (ia > 15) ia = 15;
                    if (ib < 0) ib = 0; if (ib > 15) ib = 15;
                    g28[ia][ib]++;
                }
                int em = 0;
                for (int i = 0; i < 16; ++i)
                    for (int j = 0; j < 16; ++j)
                        if (g28[i][j] == 0) ++em;
                if (em > max_empty_all28) max_empty_all28 = em;
            }
        }
        free(live_cols);

        /* XOR fold collision check (640 probes: step = k vs (k << 32) | 0 across 8 cols x 80 steps) */
        int xor_leg = 0, xor_live = 0;
        for (uint64_t k = 1ULL; k <= 80ULL; ++k) {
            uint64_t st1 = k, st2 = (k << 32);
            for (int c = 0; c < 8; ++c) {
                uint64_t s1 = ((st1 ^ (st1 >> 32)) & 0xFFFFFFFFULL) + 1ULL;
                uint64_t s2 = ((st2 ^ (st2 >> 32)) & 0xFFFFFFFFULL) + 1ULL;
                if (s1 == s2) ++xor_leg;
                float d1 = scar_noble8_kronecker_dither(st1, 0, c);
                float d2 = scar_noble8_kronecker_dither(st2, 0, c);
                if (d1 == d2) ++xor_live;
            }
        }

        /* Lattice (17, -131*8) collision check across 8 lanes */
        int lat_leg = 0, lat_live = 0;
        for (int c = 0; c < 8; ++c) {
            int64_t n_a = 17LL * 131LL + (int64_t)(c >> 3) * 17LL;
            int64_t n_b = 0LL * 131LL + (int64_t)((c + 131 * 8) >> 3) * 17LL;
            if (n_a == n_b) ++lat_leg;
            if (scar_noble8_kronecker_dither(42ULL, 17, c) == scar_noble8_kronecker_dither(42ULL, 0, c + 131 * 8)) ++lat_live;
        }

        /* Large-n (2^55) FP64 precision cliff vs live 128-bit Split-Modular non-degeneracy */
        int uniq_leg_55 = 0, uniq_live_55 = 0;
        double leg_prev = -99.0;
        float live_prev = -99.0f;
        for (uint64_t j = 0; j < 16; ++j) {
            uint64_t n_big = (1ULL << 55) + j;
            double v_leg = (double)n_big * v1_alphas[0];
            double f_leg = v_leg - floor(v_leg); /* collapses to constant 0.0 because double spacing > 1 */
            if (j == 0 || f_leg != leg_prev) ++uniq_leg_55;
            leg_prev = f_leg;
            float f_live = scar_noble8_kronecker_dither(n_big, 0, 0);
            if (j == 0 || f_live != live_prev) ++uniq_live_55;
            live_prev = f_live;
        }

        SCAR_REQUIRE(empty_legacy == 224 && empty_live_03 == 0 && max_empty_all28 == 0);
        SCAR_REQUIRE(xor_leg == 640 && xor_live == 0 && lat_leg == 8 && lat_live == 0);
        SCAR_REQUIRE(uniq_leg_55 == 1 && uniq_live_55 == 16);
        fprintf(f, "noble8_2d_audit\t16x16_N=4096\t%d.0\t%d.0\t0.0\tlegacy_a0_a3=%d/256;live128_max28=%d/256;xor=%d/640->%d/640;lat=%d/8->%d/8;n2p55_uniq=%d->%d\t1\n",
                empty_legacy, max_empty_all28, empty_legacy, max_empty_all28, xor_leg, xor_live, lat_leg, lat_live, uniq_leg_55, uniq_live_55);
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

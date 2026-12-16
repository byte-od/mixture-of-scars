/*
 * paper_latex/paper1_scientific_scarcodec/reproducibility/bench_paper1_native.c
 *
 * Self-contained, path-independent C11 reproduction harness for Paper 1:
 *   - Exports bit-identical float32/float64 tensors across all 16 Legacy v2 + 9 Modern v3
 *     SHA-256-verified public physical archives using native pure-C11 parsers.
 *   - Measures ScarCodec (SC2DSCAR v2/v3, SCARNDv1, SZR6 v2) on Modern v3, Legacy v2,
 *     all 5/5 Raw-NaN FITS archives (including finite-pixel RMSE), and LIGO pre-compression
 *     Behrens-Scharf projector ceilings.
 *   - Executes a 6-step C11 component ablation ladder on 4 real observatory archives
 *     plus bilateral 2^E ablation on the controlled 18-decade [32x77] matrix.
 *   - Measures multi-run timing statistics (explicit warmups + repeated runs -> median, IQR,
 *     min, max) for CPU 1T/8T, Apple Metal Zero-Copy (matched k_spec=4 and k_spec=8),
 *     pure-C libzfp 1.0.1 (4x4, 4x16 equal-64f, 1x64), and .uscar v2 RAM mmap 0x00 erasure.
 *   - Evaluates O(1) SCache transparently across PhysioNet EEG (both high-surprise and
 *     unbiased uniform stride), MIT-BIH 119 (444 cardiologist PVCs), NASA Space Shuttle
 *     Class-5 (comparing FD rank-4, surprise-gated prototype reservoir, and SCache), and
 *     the 50,000-frame recency sanity check.
 *   - Provides exact C11 DSP evaluators (--ligo-cos, --stalta-noto, --whiten, --stalta)
 *     so external competitors are judged with identical signal-processing pipelines.
 */
#define _POSIX_C_SOURCE 200809L

#include "scar_api.h"
#include "scar_cli_args.h"
#include "scar_codec_internal.h"
#include "scar_math_2e.h"
#include "scar_operator_core.h"
#include "scar_physics_lab.h"
#include "scar_scientific_codec.h"

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Utilities: Monotonic Timing, Robust Stats (Median / IQR), Binary I/O
 * ============================================================================ */

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef struct {
    double median;
    double q25;
    double q75;
    double iqr;
    double vmin;
    double vmax;
} StatSummary;

static StatSummary summarize_d(const double* vals, int n) {
    StatSummary s;
    memset(&s, 0, sizeof(s));
    if (n <= 0) return s;
    double tmp[64];
    int m = (n > 64) ? 64 : n;
    for (int i = 0; i < m; ++i) tmp[i] = vals[i];
    qsort(tmp, (size_t)m, sizeof(double), cmp_double);
    s.vmin = tmp[0];
    s.vmax = tmp[m - 1];
    s.median = (m & 1) ? tmp[m / 2] : 0.5 * (tmp[m / 2 - 1] + tmp[m / 2]);
    s.q25 = tmp[m / 4];
    s.q75 = tmp[(3 * m) / 4];
    s.iqr = s.q75 - s.q25;
    return s;
}

static uint64_t xorshift64(uint64_t* st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static int write_bin(const char* path, const void* data, size_t nbytes) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = fwrite(data, 1u, nbytes, f);
    fclose(f);
    return (w == nbytes) ? 0 : -1;
}

static int read_bin(const char* path, void* data, size_t nbytes) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    size_t r = fread(data, 1u, nbytes, f);
    fclose(f);
    return (r == nbytes) ? 0 : -1;
}

static void mkdir_p(const char* p) {
    (void)mkdir(p, 0755);
}

/* ============================================================================
 * Canonical Metrics (Identical to scar_physics_bench.c)
 * ============================================================================ */

typedef struct {
    double ratio_x;
    double bpp;
    double rmse;
    double fin_rmse;
    double linf;
    double top32;
    double zero_bleed;
    double enc_mbs;
    double dec_mbs;
    double enc_ms_med;
    double dec_ms_med;
    double extra_cos;
    double bs_ceil_cos;
    size_t raw_bytes;
    size_t comp_bytes;
} MetricRow;

static void compute_metrics_f32(
    const float* gt,
    const float* rec,
    size_t n,
    const float* spatial_mask,
    size_t m_sp,
    const uint8_t* fov_mask,
    MetricRow* m
) {
    double se_all = 0.0, se_fin = 0.0;
    size_t n_fin = 0u;
    double linf = 0.0, zbleed = 0.0;
    float top_val[32];
    double top_err[32];
    for (int k = 0; k < 32; ++k) {
        top_val[k] = -1.0f;
        top_err[k] = 0.0;
    }

    for (size_t i = 0u; i < n; ++i) {
        double g = (double)gt[i];
        double r = (double)rec[i];
        double d = fabs(g - r);
        if (d > linf) linf = d;
        se_all += d * d;
        if (spatial_mask != NULL && m_sp > 0u) {
            if (spatial_mask[i % m_sp] > 0.5f) {
                se_fin += d * d;
                ++n_fin;
            } else {
                double ab = fabs(r);
                if (ab > zbleed) zbleed = ab;
            }
        } else {
            if (fov_mask == NULL || fov_mask[i] != 0u) {
                se_fin += d * d;
                ++n_fin;
            }
            if (gt[i] == 0.0f) {
                double ab = fabs(r);
                if (ab > zbleed) zbleed = ab;
            }
        }
        float ag = fabsf(gt[i]);
        if (ag > top_val[0]) {
            top_val[0] = ag;
            top_err[0] = d;
            int mi = 0;
            for (int k = 1; k < 32; ++k) {
                if (top_val[k] < top_val[mi]) mi = k;
            }
            if (mi != 0) {
                float tv = top_val[0];
                top_val[0] = top_val[mi];
                top_val[mi] = tv;
                double te = top_err[0];
                top_err[0] = top_err[mi];
                top_err[mi] = te;
            }
        }
    }
    double t32 = 0.0;
    for (int k = 0; k < 32; ++k) {
        if (top_err[k] > t32) t32 = top_err[k];
    }
    m->rmse = sqrt(se_all / (double)(n > 0u ? n : 1u));
    m->fin_rmse = sqrt(se_fin / (double)(n_fin > 0u ? n_fin : 1u));
    m->linf = linf;
    m->top32 = t32;
    m->zero_bleed = zbleed;
}

static void print_metric_row(FILE* f, const char* ds, const char* tier, const MetricRow* m) {
    fprintf(
        f,
        "%s\t%s\t%zu\t%zu\t%.4f\t%.4f\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.2f\t%.2f\t%.6f\t%.6f\n",
        ds, tier, m->raw_bytes, m->comp_bytes, m->ratio_x, m->bpp,
        m->rmse, m->fin_rmse, m->linf, m->top32, m->zero_bleed,
        m->enc_mbs, m->dec_mbs, m->extra_cos, m->bs_ceil_cos
    );
}

static int run_sci2d_cfg(
    const float* data,
    uint32_t R,
    uint32_t C,
    const ScarSci2DConfig* cfg,
    int n_warm,
    int n_rep,
    MetricRow* out,
    float* out_rec_opt
) {
    size_t n = (size_t)R * (size_t)C;
    size_t cap = scar_sci2d_max_encoded_bytes(R, C, cfg);
    uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
    float* rec = (float*)malloc(n * sizeof(float));
    if (!blob || !rec) {
        free(blob);
        free(rec);
        return -1;
    }

    size_t blen = 0u;
    for (int w = 0; w < n_warm; ++w) {
        blen = scar_sci2d_encode_to_buf(data, R, C, cfg, NULL, blob, cap);
        if (blen == 0u || scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL) != n) {
            free(blob);
            free(rec);
            return -1;
        }
    }
    double te[32], td[32];
    int reps = (n_rep > 32) ? 32 : ((n_rep < 1) ? 1 : n_rep);
    for (int r = 0; r < reps; ++r) {
        double t0 = now_s();
        blen = scar_sci2d_encode_to_buf(data, R, C, cfg, NULL, blob, cap);
        te[r] = now_s() - t0;
    }
    for (int r = 0; r < reps; ++r) {
        double t0 = now_s();
        (void)scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL);
        td[r] = now_s() - t0;
    }
    StatSummary se = summarize_d(te, reps);
    StatSummary sd = summarize_d(td, reps);

    memset(out, 0, sizeof(*out));
    out->raw_bytes = n * sizeof(float);
    out->comp_bytes = blen;
    out->ratio_x = (double)out->raw_bytes / (double)blen;
    out->bpp = 32.0 / out->ratio_x;
    out->enc_ms_med = se.median * 1e3;
    out->dec_ms_med = sd.median * 1e3;
    out->enc_mbs = ((double)out->raw_bytes / 1e6) / fmax(se.median, 1e-9);
    out->dec_mbs = ((double)out->raw_bytes / 1e6) / fmax(sd.median, 1e-9);
    compute_metrics_f32(data, rec, n, NULL, 0u, NULL, out);
    if (out_rec_opt) memcpy(out_rec_opt, rec, n * sizeof(float));
    free(blob);
    free(rec);
    return 0;
}

static int run_sci2d_tier(
    const float* data,
    uint32_t R,
    uint32_t C,
    uint32_t codec,
    uint32_t rank,
    uint32_t spikes,
    double abs_tol,
    MetricRow* out,
    float* out_rec_opt
) {
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, codec);
    cfg.max_scar_rank = rank;
    cfg.max_point_spikes = spikes;
    cfg.abs_tolerance = abs_tol;
    int reps = ((size_t)R * (size_t)C > 1000000u) ? 3 : 5;
    return run_sci2d_cfg(data, R, C, &cfg, 1, reps, out, out_rec_opt);
}

static int run_nd3d_tier(
    const float* data,
    const uint64_t shape[3],
    size_t n,
    uint32_t k_spec,
    uint32_t codec,
    uint32_t spikes,
    double abs_tol,
    const float* spatial_mask,
    size_t m_sp,
    const uint8_t* fov_mask,
    MetricRow* out,
    float* out_rec_opt
) {
    ScarNDConfig cfg;
    scar_nd_default_config(&cfg, k_spec, codec);
    cfg.max_3d_spikes = spikes;
    cfg.spatial_cfg.abs_tolerance = abs_tol;
    size_t cap = scar_nd_max_encoded_bytes(shape, 3u, &cfg);
    uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
    float* rec = (float*)malloc(n * sizeof(float));
    if (!blob || !rec) {
        free(blob);
        free(rec);
        return -1;
    }

    size_t blen = scar_nd_encode_to_buf(data, shape, 3u, &cfg, NULL, blob, cap);
    if (blen == 0u || scar_nd_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL) != n) {
        free(blob);
        free(rec);
        return -1;
    }
    int reps = (n > 1000000u) ? 3 : 5;
    double te[16], td[16];
    for (int r = 0; r < reps; ++r) {
        double t0 = now_s();
        blen = scar_nd_encode_to_buf(data, shape, 3u, &cfg, NULL, blob, cap);
        te[r] = now_s() - t0;
    }
    for (int r = 0; r < reps; ++r) {
        double t0 = now_s();
        (void)scar_nd_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL);
        td[r] = now_s() - t0;
    }
    StatSummary se = summarize_d(te, reps);
    StatSummary sd = summarize_d(td, reps);

    memset(out, 0, sizeof(*out));
    out->raw_bytes = n * sizeof(float);
    out->comp_bytes = blen;
    out->ratio_x = (double)out->raw_bytes / (double)blen;
    out->bpp = 32.0 / out->ratio_x;
    out->enc_ms_med = se.median * 1e3;
    out->dec_ms_med = sd.median * 1e3;
    out->enc_mbs = ((double)out->raw_bytes / 1e6) / fmax(se.median, 1e-9);
    out->dec_mbs = ((double)out->raw_bytes / 1e6) / fmax(sd.median, 1e-9);
    compute_metrics_f32(data, rec, n, spatial_mask, m_sp, fov_mask, out);
    if (out_rec_opt) memcpy(out_rec_opt, rec, n * sizeof(float));
    free(blob);
    free(rec);
    return 0;
}

static int run_ligo_event(
    const char* gz_path,
    double f_lo,
    double f_hi,
    double cal_start_s,
    double win_s,
    double win_e,
    uint32_t spikes,
    const char* tdir,
    const char* fdir_opt,
    const char* stem,
    MetricRow* out_vq4,
    MetricRow* out_e8,
    double* out_raw_vq4_cos_opt
) {
    double* det_f64 = NULL;
    size_t det_n = 0u;
    if (scar_io_load_ligo_gz_f64(gz_path, &det_f64, &det_n) != 0 || det_n < 131072u) {
        free(det_f64);
        return -1;
    }
    char pbuf[1024];
    snprintf(pbuf, sizeof(pbuf), "%s/%s_raw.f64", tdir, stem);
    write_bin(pbuf, det_f64, 131072u * sizeof(double));

    double freqs[2049], psd[2049];
    size_t cal_sample_off = (size_t)(cal_start_s * 4096.0);
    size_t cal_col_off = cal_sample_off / 256u;
    float* w_gt = (float*)malloc(det_n * sizeof(float));
    float* det_2d = (float*)malloc(256u * 512u * sizeof(float));
    float* det_cln = (float*)malloc(256u * 512u * sizeof(float));
    float* u_sig = (float*)malloc(256u * 16u * sizeof(float));
    float* cal_det = (float*)malloc(256u * 128u * sizeof(float));
    float* rec2d = (float*)malloc(256u * 512u * sizeof(float));
    double* rec1d = (double*)malloc(det_n * sizeof(double));
    float* w_rec = (float*)malloc(det_n * sizeof(float));
    if (!w_gt || !det_2d || !det_cln || !u_sig || !cal_det || !rec2d || !rec1d || !w_rec) {
        free(det_f64); free(w_gt); free(det_2d); free(det_cln);
        free(u_sig); free(cal_det); free(rec2d); free(rec1d); free(w_rec);
        return -1;
    }

    scar_dsp_welch_psd_f64(det_f64 + cal_sample_off, 8u * 4096u, 4096.0, 4096u, freqs, psd);
    scar_dsp_ligo_whiten_bandpass_f64(det_f64, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_gt);
    for (uint32_t t = 0u; t < 512u; ++t) {
        for (uint32_t d = 0u; d < 256u; ++d) {
            det_2d[(size_t)d * 512u + t] = (float)det_f64[(size_t)t * 256u + d];
        }
    }
    for (uint32_t d = 0u; d < 256u; ++d) {
        double tg = (double)d / 4096.0;
        for (uint32_t k = 0u; k < 8u; ++k) {
            double fhz = f_lo + ((f_hi - f_lo) * (double)k) / 7.0;
            u_sig[(size_t)d * 16u + (2u * k + 0u)] = (float)cos(2.0 * 3.14159265358979323846 * fhz * tg);
            u_sig[(size_t)d * 16u + (2u * k + 1u)] = (float)sin(2.0 * 3.14159265358979323846 * fhz * tg);
        }
        memcpy(cal_det + (size_t)d * 128u, det_2d + (size_t)d * 512u + cal_col_off, 128u * sizeof(float));
    }

    ScarObliqueProjector proj;
    memset(&proj, 0, sizeof(proj));
    scar_oblique_projector_fit_2e_f32(
        cal_det, 256u, 128u, u_sig, 16u, 32u,
        SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &proj
    );
    scar_oblique_projector_apply_2e_f32(&proj, det_2d, 512u, det_cln);
    scar_oblique_projector_free(&proj);

    snprintf(pbuf, sizeof(pbuf), "%s/%s_raw_2d.f32", tdir, stem);
    write_bin(pbuf, det_2d, 256u * 512u * sizeof(float));
    snprintf(pbuf, sizeof(pbuf), "%s/%s_clean_2d.f32", tdir, stem);
    write_bin(pbuf, det_cln, 256u * 512u * sizeof(float));
    snprintf(pbuf, sizeof(pbuf), "%s/%s_psd.f64", tdir, stem);
    write_bin(pbuf, psd, 2049u * sizeof(double));
    snprintf(pbuf, sizeof(pbuf), "%s/%s_wgt.f32", tdir, stem);
    write_bin(pbuf, w_gt, det_n * sizeof(float));

    size_t i0 = (size_t)(win_s * 4096.0);
    size_t i1 = (size_t)(win_e * 4096.0);

    /* Measure pre-compression Behrens-Scharf projector ceiling cosine */
    for (uint32_t t = 0u; t < 512u; ++t) {
        for (uint32_t d = 0u; d < 256u; ++d) {
            rec1d[(size_t)t * 256u + d] = (double)det_cln[(size_t)d * 512u + t];
        }
    }
    scar_dsp_ligo_whiten_bandpass_f64(rec1d, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_rec);
    double bs_ceil = scar_cosine_similarity_f32_f64(w_gt + i0, w_rec + i0, i1 - i0);

    /* Optional raw-strain (unconditioned) VQ4 cosine */
    if (out_raw_vq4_cos_opt != NULL) {
        MetricRow mraw;
        run_sci2d_tier(det_2d, 256u, 512u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, spikes, 0.0, &mraw, rec2d);
        for (uint32_t t = 0u; t < 512u; ++t) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                rec1d[(size_t)t * 256u + d] = (double)rec2d[(size_t)d * 512u + t];
            }
        }
        scar_dsp_ligo_whiten_bandpass_f64(rec1d, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_rec);
        *out_raw_vq4_cos_opt = scar_cosine_similarity_f32_f64(w_gt + i0, w_rec + i0, i1 - i0);
    }

    /* Post-BS VQ4 */
    run_sci2d_tier(det_cln, 256u, 512u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, spikes, 0.0, out_vq4, rec2d);
    for (uint32_t t = 0u; t < 512u; ++t) {
        for (uint32_t d = 0u; d < 256u; ++d) {
            rec1d[(size_t)t * 256u + d] = (double)rec2d[(size_t)d * 512u + t];
        }
    }
    scar_dsp_ligo_whiten_bandpass_f64(rec1d, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_rec);
    out_vq4->extra_cos = scar_cosine_similarity_f32_f64(w_gt + i0, w_rec + i0, i1 - i0);
    out_vq4->bs_ceil_cos = bs_ceil;
    if (fdir_opt != NULL) {
        snprintf(pbuf, sizeof(pbuf), "%s/%s_wrec_scar.f32", fdir_opt, stem);
        write_bin(pbuf, w_rec, det_n * sizeof(float));
    }

    /* Post-BS E8 */
    run_sci2d_tier(det_cln, 256u, 512u, SCAR_SCI2D_CODEC_GOSSET_E8, 16u, spikes, 0.0, out_e8, rec2d);
    for (uint32_t t = 0u; t < 512u; ++t) {
        for (uint32_t d = 0u; d < 256u; ++d) {
            rec1d[(size_t)t * 256u + d] = (double)rec2d[(size_t)d * 512u + t];
        }
    }
    scar_dsp_ligo_whiten_bandpass_f64(rec1d, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_rec);
    out_e8->extra_cos = scar_cosine_similarity_f32_f64(w_gt + i0, w_rec + i0, i1 - i0);
    out_e8->bs_ceil_cos = bs_ceil;

    free(det_f64); free(w_gt); free(det_2d); free(det_cln);
    free(u_sig); free(cal_det); free(rec2d); free(rec1d); free(w_rec);
    return 0;
}

/* ============================================================================
 * Block C: Raw-NaN 5/5 FITS Native Evaluation
 * ============================================================================ */

static void eval_raw_nan_2d(
    FILE* f,
    const char* ds,
    const float* raw_nan,
    uint32_t R,
    uint32_t C,
    uint32_t e8_rank
) {
    size_t n = (size_t)R * (size_t)C;
    size_t nan_tot = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (isnan(raw_nan[i])) ++nan_tot;
    }

    struct {
        const char* label;
        uint32_t codec;
        uint32_t rank;
        uint32_t spikes;
    } modes[2] = {
        {"e8_0sp", SCAR_SCI2D_CODEC_GOSSET_E8, e8_rank, 0u},
        {"vq4_512sp", SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u}
    };

    for (int m = 0; m < 2; ++m) {
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, modes[m].codec);
        cfg.max_scar_rank = modes[m].rank;
        cfg.max_point_spikes = modes[m].spikes;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
        float* rec = (float*)malloc(n * sizeof(float));
        if (!blob || !rec) {
            free(blob);
            free(rec);
            continue;
        }
        size_t blen = scar_sci2d_encode_to_buf(raw_nan, R, C, &cfg, NULL, blob, cap);
        size_t dec = (blen > 0u) ? scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL) : 0u;
        size_t nan_kept = 0u, fin_n = 0u, fin_bad = 0u;
        double se = 0.0;
        if (dec == n) {
            for (size_t i = 0u; i < n; ++i) {
                if (isnan(raw_nan[i])) {
                    if (isnan(rec[i])) ++nan_kept;
                } else {
                    if (!isfinite(rec[i])) ++fin_bad;
                    else {
                        double d = (double)raw_nan[i] - (double)rec[i];
                        se += d * d;
                        ++fin_n;
                    }
                }
            }
        }
        double fin_rmse = (fin_bad == 0u && fin_n > 0u) ? sqrt(se / (double)fin_n) : (double)NAN;
        double ratio = (blen > 0u) ? ((double)(n * sizeof(float)) / (double)blen) : 0.0;
        fprintf(
            f, "%s\t%s\t%zu\t%zu\t%.4f\t%zu\t%zu\t%.6g\n",
            ds, modes[m].label, n * sizeof(float), blen, ratio, nan_kept, nan_tot, fin_rmse
        );
        free(blob);
        free(rec);
    }
}

/* ============================================================================
 * Block D: Real C11 6-Step Component Ablation Ladder + Bilateral 2^E Ablation
 * ============================================================================ */

static void run_ablation_suite(FILE* fa, const char* ddir, const char* tdir) {
    const struct {
        const char* name;
        const char* file;
        uint32_t spikes;
    } archives[4] = {
        {"jwst_miri_2d",   "jwst_miri_f1000w_i2d.fits",      512u},
        {"erosita_dr1_2d", "erosita_dr1_ovii_tm8_ratesmap.fits", 512u},
        {"spitzer_2d",     "spitzer_irac.fits",              512u},
        {"rosat_2d",       "rosat_allsky_xray.fits",         256u},
    };

    for (int a = 0; a < 4; ++a) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/%s", ddir, archives[a].file);
        ScarPhysicsTensorF32 t = {0};
        if (scar_io_load_fits_f32(p, 1, &t) != 0) continue;
        uint32_t R = (uint32_t)t.shape[0], C = (uint32_t)t.shape[1];
        int reps = (t.numel > 1000000u) ? 3 : 5;

        const struct {
            const char* step;
            uint32_t rank;
            uint32_t spikes;
            int zmask;
            int adapt;
            int biorth;
            float mad;
        } ladder[6] = {
            {"1_base_fixed_d4_r0",         0u,  0u,                  0,  0, 0, 0.0f},
            {"2_plus_exact_zero_mask",     0u,  0u,                 -1,  0, 0, 0.0f},
            {"3_plus_scars_r16_mad6",     16u,  0u,                 -1,  0, 0, 6.0f},
            {"4_plus_biorthogonal_pass2", 16u,  0u,                 -1,  0, 1, 6.0f},
            {"5_plus_csr_spikes_default", 16u,  archives[a].spikes, -1,  0, 1, 6.0f},
            {"6_plus_opt_adaptive_d4",    16u,  archives[a].spikes, -1,  1, 1, 6.0f},
        };

        for (int s = 0; s < 6; ++s) {
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
            cfg.max_scar_rank = ladder[s].rank;
            cfg.max_point_spikes = ladder[s].spikes;
            cfg.preserve_exact_zeros = ladder[s].zmask;
            cfg.use_adaptive_d4_lut = ladder[s].adapt;
            cfg.biorthogonal = ladder[s].biorth;
            cfg.mad_shock_sigma = ladder[s].mad;
            MetricRow m;
            if (run_sci2d_cfg(t.data, R, C, &cfg, 2, reps, &m, NULL) == 0) {
                fprintf(
                    fa, "%s\t%s\t%.4f\t%.6g\t%.6g\t%.6g\t%.3f\t%.3f\n",
                    archives[a].name, ladder[s].step, m.ratio_x,
                    m.rmse, m.top32, m.zero_bleed, m.enc_ms_med, m.dec_ms_med
                );
            }
        }
        scar_physics_tensor_free(&t);
    }

    /* Controlled 18-decade matrix [32x77]: 1D global scale (no bilateral) vs SC2DSCAR v3 bilateral 2^E */
    {
        const uint32_t R = 32u, C = 77u;
        const size_t n = (size_t)R * C;
        float* mat = (float*)malloc(n * sizeof(float));
        float* rec = (float*)malloc(n * sizeof(float));
        if (mat && rec) {
            for (uint32_t c = 0u; c < C; ++c) {
                double ang = 2.0 * 3.14159265358979323846 * (double)c / (double)C;
                mat[c] = (float)(1e-12 * (1.0 + 0.5 * cos(ang)));
                for (uint32_t r = 1u; r < R; ++r) {
                    mat[(size_t)r * C + c] = (float)(1e6 * (1.0 + 0.3 * sin(ang + 0.2 * (double)r)));
                }
            }
            {
                char hp[1024];
                snprintf(hp, sizeof(hp), "%s/hetero_18dec_32x77.f32", tdir);
                write_bin(hp, mat, n * sizeof(float));
            }
            /* A) No bilateral equilibration (1D .scar v6 global-scale VQ4) */
            size_t cap1 = n * 4u + 8192u;
            uint8_t* b1 = (uint8_t*)scar_aligned_alloc64(cap1);
            if (b1) {
                size_t l1 = scar_v6_encode_f32_to_buf(mat, n, 0, 1.0f, b1, cap1);
                if (l1 > 0u && scar_v6_decode_f32_from_buf(b1, l1, rec, n) == n) {
                    double se0 = 0.0, gt0 = 0.0;
                    for (uint32_t c = 0u; c < C; ++c) {
                        double g = (double)mat[c], d = g - (double)rec[c];
                        se0 += d * d;
                        gt0 += g * g;
                    }
                    double rel0 = sqrt(se0 / fmax(gt0, 1e-40));
                    fprintf(
                        fa, "hetero_18dec_32x77\t0_no_bilateral_1d_vq4\t%.4f\t%.6g\t0\t0\t0\t0\n",
                        (double)(n * 4u) / (double)l1, rel0
                    );
                }
                free(b1);
            }
            /* B) With bilateral 2^E equilibration (SC2DSCAR v3 VQ4) */
            size_t cap3 = n * 4u + 65536u;
            uint8_t* b3 = (uint8_t*)scar_aligned_alloc64(cap3);
            if (b3) {
                size_t l3 = scar_v6_encode_2d_f32_to_buf(mat, R, C, 0, 8u, 1.0f, b3, cap3);
                if (l3 > 0u && scar_v6_decode_f32_from_buf(b3, l3, rec, n) == n) {
                    double se0 = 0.0, gt0 = 0.0;
                    for (uint32_t c = 0u; c < C; ++c) {
                        double g = (double)mat[c], d = g - (double)rec[c];
                        se0 += d * d;
                        gt0 += g * g;
                    }
                    double rel0 = sqrt(se0 / fmax(gt0, 1e-40));
                    fprintf(
                        fa, "hetero_18dec_32x77\t1_with_bilateral_2e_v3\t%.4f\t%.6g\t0\t0\t0\t0\n",
                        (double)(n * 4u) / (double)l3, rel0
                    );
                }
                free(b3);
            }
        }
        free(mat);
        free(rec);
    }
}

/* ============================================================================
 * Block E: Multi-Run Timing Stats (Warmups + Repeats -> Median & IQR)
 * ============================================================================ */

static void emit_timing(
    FILE* ft,
    const char* name,
    const char* unit,
    int n_warm,
    int n_rep,
    const StatSummary* s,
    const char* note
) {
    fprintf(
        ft, "%s\t%s\t%d\t%d\t%.6g\t%.6g\t%.6g\t%.6g\t%s\n",
        name, unit, n_warm, n_rep, s->median, s->iqr, s->vmin, s->vmax, note
    );
}

static void bench_libzfp_seek_multirun(FILE* ft, const float* spitzer, uint32_t rows, uint32_t cols) {
    const char* zfp_path = getenv("LIBZFP_PATH");
    if (!zfp_path || zfp_path[0] == '\0') {
        fprintf(stderr, "[INFO] LIBZFP_PATH not set; skipping pure-C libzfp dlopen seek\n");
        return;
    }
    void* dl = dlopen(zfp_path, RTLD_LAZY);
    if (!dl) {
        fprintf(stderr, "[WARN] dlopen(%s) failed: %s\n", zfp_path, dlerror());
        return;
    }
    typedef void* (*fn_stream_open)(void*, size_t);
    typedef void (*fn_stream_close)(void*);
    typedef void (*fn_stream_rseek)(void*, size_t);
    typedef void* (*fn_zfp_open)(void*);
    typedef void (*fn_zfp_close)(void*);
    typedef double (*fn_zfp_set_rate)(void*, double, int, unsigned int, int);
    typedef size_t (*fn_zfp_flush)(void*);
    typedef size_t (*fn_zfp_enc2)(void*, const float*);
    typedef size_t (*fn_zfp_dec2)(void*, float*);

    fn_stream_open p_stream_open = (fn_stream_open)dlsym(dl, "stream_open");
    fn_stream_close p_stream_close = (fn_stream_close)dlsym(dl, "stream_close");
    fn_stream_rseek p_stream_rseek = (fn_stream_rseek)dlsym(dl, "stream_rseek");
    fn_zfp_open p_zfp_open = (fn_zfp_open)dlsym(dl, "zfp_stream_open");
    fn_zfp_close p_zfp_close = (fn_zfp_close)dlsym(dl, "zfp_stream_close");
    fn_zfp_set_rate p_zfp_set_rate = (fn_zfp_set_rate)dlsym(dl, "zfp_stream_set_rate");
    fn_zfp_flush p_zfp_flush = (fn_zfp_flush)dlsym(dl, "zfp_stream_flush");
    fn_zfp_enc2 p_zfp_enc2 = (fn_zfp_enc2)dlsym(dl, "zfp_encode_block_float_2");
    fn_zfp_dec2 p_zfp_dec2 = (fn_zfp_dec2)dlsym(dl, "zfp_decode_block_float_2");
    if (!p_stream_open || !p_stream_close || !p_stream_rseek || !p_zfp_open ||
        !p_zfp_close || !p_zfp_set_rate || !p_zfp_flush || !p_zfp_enc2 || !p_zfp_dec2) {
        dlclose(dl);
        return;
    }

    uint32_t by = (rows + 3u) / 4u;
    uint32_t bx = (cols + 3u) / 4u;
    size_t n_blocks = (size_t)by * (size_t)bx;
    double rates[2] = {2.0, 3.0};
    const char* rtags[2] = {"rate2_16x", "rate3_10.7x"};

    for (int ri = 0; ri < 2; ++ri) {
        size_t buf_bytes = n_blocks * 64u + 4096u;
        uint8_t* buf = (uint8_t*)calloc(buf_bytes, 1u);
        void* bs = p_stream_open(buf, buf_bytes);
        void* zfp = p_zfp_open(bs);
        double actual_rate = p_zfp_set_rate(zfp, rates[ri], 3, 2u, 0);
        size_t bits_per_block = (size_t)llround(actual_rate * 16.0);
        float blk[16];
        for (uint32_t j = 0u; j < by; ++j) {
            for (uint32_t i = 0u; i < bx; ++i) {
                for (uint32_t dy = 0u; dy < 4u; ++dy) {
                    uint32_t ry = (j * 4u + dy < rows) ? (j * 4u + dy) : (rows - 1u);
                    for (uint32_t dx = 0u; dx < 4u; ++dx) {
                        uint32_t rx = (i * 4u + dx < cols) ? (i * 4u + dx) : (cols - 1u);
                        blk[dy * 4u + dx] = spitzer[(size_t)ry * cols + rx];
                    }
                }
                p_zfp_enc2(zfp, blk);
            }
        }
        p_zfp_flush(zfp);

        const size_t n_q = 20000u;
        size_t* q_idx = (size_t*)malloc(n_q * sizeof(size_t));
        uint64_t rng = 0x1122334455667788ULL + (uint64_t)ri;
        for (size_t q = 0u; q < n_q; ++q) q_idx[q] = (size_t)(xorshift64(&rng) % (n_blocks - 16u));

        volatile float sink = 0.0f;
        float out16[16];
        double v16[9], v64[9], vrow[9];
        for (int w = 0; w < 2; ++w) {
            for (size_t q = 0u; q < 1000u; ++q) {
                p_stream_rseek(bs, q_idx[q] * bits_per_block);
                p_zfp_dec2(zfp, out16);
                sink += out16[0];
            }
        }
        for (int r = 0; r < 9; ++r) {
            double t0 = now_s();
            for (size_t q = 0u; q < n_q; ++q) {
                p_stream_rseek(bs, q_idx[q] * bits_per_block);
                p_zfp_dec2(zfp, out16);
                sink += out16[0];
            }
            v16[r] = ((now_s() - t0) / (double)n_q) * 1e6;

            t0 = now_s();
            for (size_t q = 0u; q < n_q; ++q) {
                p_stream_rseek(bs, q_idx[q] * bits_per_block);
                for (int k = 0; k < 4; ++k) {
                    p_zfp_dec2(zfp, out16);
                    sink += out16[0];
                }
            }
            v64[r] = ((now_s() - t0) / (double)n_q) * 1e6;

            t0 = now_s();
            for (size_t q = 0u; q < n_q; ++q) {
                p_stream_rseek(bs, q_idx[q] * bits_per_block);
                for (int k = 0; k < 16; ++k) {
                    p_zfp_dec2(zfp, out16);
                    sink += out16[0];
                }
            }
            vrow[r] = ((now_s() - t0) / (double)n_q) * 1e6;
        }
        (void)sink;

        StatSummary s16 = summarize_d(v16, 9);
        StatSummary s64 = summarize_d(v64, 9);
        StatSummary srow = summarize_d(vrow, 9);
        char nm[128];
        snprintf(nm, sizeof(nm), "seek_libzfp_%s_4x4_16f", rtags[ri]);
        emit_timing(ft, nm, "us", 2, 9, &s16, "spitzer_1T_pureC");
        snprintf(nm, sizeof(nm), "seek_libzfp_%s_4x16_64f", rtags[ri]);
        emit_timing(ft, nm, "us", 2, 9, &s64, "spitzer_1T_pureC_equal64f");
        snprintf(nm, sizeof(nm), "seek_libzfp_%s_1x64_row", rtags[ri]);
        emit_timing(ft, nm, "us", 2, 9, &srow, "spitzer_1T_pureC_16x4x4");

        free(q_idx);
        p_zfp_close(zfp);
        p_stream_close(bs);
        free(buf);
    }
    dlclose(dl);
}

static void run_timing_suite(FILE* ft, const char* ddir, const char* out_dir) {
    char p[1024];

    /* 1. Random-access seek on Spitzer (E8 & VQ4) + pure-C libzfp + Metal gather (Spitzer & eROSITA) */
    {
        ScarPhysicsTensorF32 sp = {0};
        snprintf(p, sizeof(p), "%s/spitzer_irac.fits", ddir);
        if (scar_io_load_fits_f32(p, 1, &sp) == 0) {
            uint32_t R = (uint32_t)sp.shape[0], C = (uint32_t)sp.shape[1];
            bench_libzfp_seek_multirun(ft, sp.data, R, C);

            const uint32_t codecs[2] = {SCAR_SCI2D_CODEC_GOSSET_E8, SCAR_SCI2D_CODEC_D4_VQ4};
            const uint32_t ranks[2] = {8u, 16u};
            const uint32_t sps[2] = {256u, 512u};
            const char* tags[2] = {"e8", "vq4"};

            for (int m = 0; m < 2; ++m) {
                ScarSci2DConfig cfg;
                scar_sci2d_default_config(&cfg, codecs[m]);
                cfg.max_scar_rank = ranks[m];
                cfg.max_point_spikes = sps[m];
                char fpath[1024];
                snprintf(fpath, sizeof(fpath), "%s/tmp_spitzer_%s.scar", out_dir, tags[m]);
                if (scar_sci2d_write_file(fpath, sp.data, R, C, &cfg) == 0) {
                    ScarMmapView mm = {0};
                    ScarBlockViewV6 bv = {0};
                    if (scar_mmap_open(fpath, 0, &mm) == 0 && scar_block_view_v6_bind_mmap(&mm, 1, &bv) == 0) {
                        const size_t n_q = 20000u;
                        uint32_t* q_r = (uint32_t*)malloc(n_q * sizeof(uint32_t));
                        uint32_t* q_b = (uint32_t*)malloc(n_q * sizeof(uint32_t));
                        uint64_t rng = 0xCAFEBABE12345678ULL + (uint64_t)m;
                        for (size_t q = 0u; q < n_q; ++q) {
                            q_r[q] = (uint32_t)(xorshift64(&rng) % bv.rows);
                            q_b[q] = (uint32_t)(xorshift64(&rng) % bv.blocks_per_row);
                        }
                        float blk64[64];
                        volatile float sink = 0.0f;
                        scar_parallel_set_max_threads(1u);
                        for (int w = 0; w < 2; ++w) {
                            for (size_t q = 0u; q < 1000u; ++q) {
                                scar_v6_read_2d_block_o1(&bv, q_r[q], q_b[q], blk64);
                                sink += blk64[0];
                            }
                        }
                        double vals[9];
                        for (int r = 0; r < 9; ++r) {
                            double t0 = now_s();
                            for (size_t q = 0u; q < n_q; ++q) {
                                scar_v6_read_2d_block_o1(&bv, q_r[q], q_b[q], blk64);
                                sink += blk64[0];
                            }
                            vals[r] = ((now_s() - t0) / (double)n_q) * 1e6;
                        }
                        (void)sink;
                        StatSummary ss = summarize_d(vals, 9);
                        char nm[128];
                        snprintf(nm, sizeof(nm), "seek_scar_spitzer_%s_1x64_1T", tags[m]);
                        emit_timing(ft, nm, "us", 2, 9, &ss, "spitzer_mmap_1T");

                        /* Full-array CPU 8T decode on real Spitzer (matched 2 warmups + 9 repeats) */
                        {
                            float* crec = (float*)scar_aligned_alloc_page(sp.numel * sizeof(float));
                            if (crec) {
                                scar_parallel_set_max_threads(0u);
                                for (int w = 0; w < 2; ++w) (void)scar_sci2d_decode_from_buf(bv.base_ptr, bv.byte_len, NULL, crec, sp.numel, NULL, NULL);
                                double vc8[9];
                                for (int r = 0; r < 9; ++r) {
                                    double t0 = now_s();
                                    (void)scar_sci2d_decode_from_buf(bv.base_ptr, bv.byte_len, NULL, crec, sp.numel, NULL, NULL);
                                    vc8[r] = ((double)(sp.numel * 4u) / 1e9) / fmax(now_s() - t0, 1e-9);
                                }
                                StatSummary sc8 = summarize_d(vc8, 9);
                                snprintf(nm, sizeof(nm), "decode_cpu8T_spitzer_%s_full", tags[m]);
                                emit_timing(ft, nm, "GB/s", 2, 9, &sc8, "spitzer_cpu8T_decode");
                                free(crec);
                            }
                        }

#ifdef SCAR_HAS_METAL
                        if (scar_metal_is_available()) {
                            /* 4096-block Metal batch gather on Spitzer + isolated 1-block latency */
                            float* out_b = (float*)scar_aligned_alloc_page(4096u * 64u * sizeof(float));
                            float* out_1 = (float*)scar_aligned_alloc_page(64u * sizeof(float));
                            if (out_b && out_1) {
                                for (int w = 0; w < 2; ++w) {
                                    (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, 4096u, out_b);
                                    (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, 1u, out_1);
                                }
                                double vb[9], v1[9];
                                for (int r = 0; r < 9; ++r) {
                                    double t0 = now_s();
                                    (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, 4096u, out_b);
                                    vb[r] = ((now_s() - t0) / 4096.0) * 1e6;
                                    t0 = now_s();
                                    (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, 1u, out_1);
                                    v1[r] = (now_s() - t0) * 1e6;
                                }
                                StatSummary sb = summarize_d(vb, 9);
                                StatSummary s1 = summarize_d(v1, 9);
                                snprintf(nm, sizeof(nm), "gather_metal_spitzer_%s_4k_amort", tags[m]);
                                emit_timing(ft, nm, "us/blk", 2, 9, &sb, "spitzer_metal_4096blk");
                                snprintf(nm, sizeof(nm), "gather_metal_spitzer_%s_1blk_iso", tags[m]);
                                emit_timing(ft, nm, "us", 2, 9, &s1, "spitzer_metal_isolated");
                            }
                            free(out_b);
                            free(out_1);

                            /* Full-array Metal Zero-Copy decode on real Spitzer */
                            float* mrec = (float*)scar_aligned_alloc_page(sp.numel * sizeof(float));
                            if (mrec) {
                                for (int w = 0; w < 2; ++w) (void)scar_metal_sci2d_decode_zerocopy(&bv, mrec, sp.numel);
                                double vm[9];
                                for (int r = 0; r < 9; ++r) {
                                    double t0 = now_s();
                                    (void)scar_metal_sci2d_decode_zerocopy(&bv, mrec, sp.numel);
                                    vm[r] = ((double)(sp.numel * 4u) / 1e9) / fmax(now_s() - t0, 1e-9);
                                }
                                StatSummary sm = summarize_d(vm, 9);
                                snprintf(nm, sizeof(nm), "decode_metal_spitzer_%s_full", tags[m]);
                                emit_timing(ft, nm, "GB/s", 2, 9, &sm, "spitzer_metal_decode_zc");
                                free(mrec);
                            }
                        }
#endif
                        scar_parallel_set_max_threads(0u);
                        free(q_r);
                        free(q_b);
                        scar_mmap_close(&mm);
                    }
                    remove(fpath);
                }
            }
            scar_physics_tensor_free(&sp);
        }
    }

    /* 2. eROSITA DR1 Metal 4k gather + isolated 1-block + CPU 1T seek */
    {
        ScarPhysicsTensorF32 er = {0};
        snprintf(p, sizeof(p), "%s/erosita_dr1_ovii_tm8_ratesmap.fits", ddir);
        if (scar_io_load_fits_f32(p, 1, &er) == 0) {
            uint32_t R = (uint32_t)er.shape[0], C = (uint32_t)er.shape[1];
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_GOSSET_E8);
            cfg.max_scar_rank = 16u;
            cfg.max_point_spikes = 512u;
            char fpath[1024];
            snprintf(fpath, sizeof(fpath), "%s/tmp_erosita_e8.scar", out_dir);
            if (scar_sci2d_write_file(fpath, er.data, R, C, &cfg) == 0) {
                ScarMmapView mm = {0};
                ScarBlockViewV6 bv = {0};
                if (scar_mmap_open(fpath, 0, &mm) == 0 && scar_block_view_v6_bind_mmap(&mm, 1, &bv) == 0) {
                    const size_t n_q = 4096u;
                    uint32_t* q_r = (uint32_t*)malloc(n_q * sizeof(uint32_t));
                    uint32_t* q_b = (uint32_t*)malloc(n_q * sizeof(uint32_t));
                    uint64_t rng = 0xDEADBEEF87654321ULL;
                    for (size_t q = 0u; q < n_q; ++q) {
                        q_r[q] = (uint32_t)(xorshift64(&rng) % bv.rows);
                        q_b[q] = (uint32_t)(xorshift64(&rng) % bv.blocks_per_row);
                    }
                    float blk64[64];
                    volatile float sink = 0.0f;
                    scar_parallel_set_max_threads(1u);
                    for (int w = 0; w < 2; ++w) {
                        for (size_t q = 0u; q < n_q; ++q) {
                            scar_v6_read_2d_block_o1(&bv, q_r[q], q_b[q], blk64);
                            sink += blk64[0];
                        }
                    }
                    double vc[9];
                    for (int r = 0; r < 9; ++r) {
                        double t0 = now_s();
                        for (size_t q = 0u; q < n_q; ++q) {
                            scar_v6_read_2d_block_o1(&bv, q_r[q], q_b[q], blk64);
                            sink += blk64[0];
                        }
                        vc[r] = ((now_s() - t0) / (double)n_q) * 1e6;
                    }
                    (void)sink;
                    StatSummary sc = summarize_d(vc, 9);
                    emit_timing(ft, "seek_scar_erosita_e8_1x64_1T", "us", 2, 9, &sc, "erosita_mmap_1T");

                    /* Full-array CPU 8T decode on real eROSITA E8 (matched 2 warmups + 9 repeats) */
                    {
                        float* crec = (float*)scar_aligned_alloc_page(er.numel * sizeof(float));
                        if (crec) {
                            scar_parallel_set_max_threads(0u);
                            for (int w = 0; w < 2; ++w) (void)scar_sci2d_decode_from_buf(bv.base_ptr, bv.byte_len, NULL, crec, er.numel, NULL, NULL);
                            double vc8[9];
                            for (int r = 0; r < 9; ++r) {
                                double t0 = now_s();
                                (void)scar_sci2d_decode_from_buf(bv.base_ptr, bv.byte_len, NULL, crec, er.numel, NULL, NULL);
                                vc8[r] = ((double)(er.numel * 4u) / 1e9) / fmax(now_s() - t0, 1e-9);
                            }
                            StatSummary sc8 = summarize_d(vc8, 9);
                            emit_timing(ft, "decode_cpu8T_erosita_e8_full", "GB/s", 2, 9, &sc8, "erosita_cpu8T_decode");
                            free(crec);
                        }
                    }

#ifdef SCAR_HAS_METAL
                    if (scar_metal_is_available()) {
                        float* out_b = (float*)scar_aligned_alloc_page(n_q * 64u * sizeof(float));
                        float* out_1 = (float*)scar_aligned_alloc_page(64u * sizeof(float));
                        if (out_b && out_1) {
                            for (int w = 0; w < 2; ++w) {
                                (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, n_q, out_b);
                                (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, 1u, out_1);
                            }
                            double vb[9], v1[9];
                            for (int r = 0; r < 9; ++r) {
                                double t0 = now_s();
                                (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, n_q, out_b);
                                vb[r] = ((now_s() - t0) / (double)n_q) * 1e6;
                                t0 = now_s();
                                (void)scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_r, q_b, 1u, out_1);
                                v1[r] = (now_s() - t0) * 1e6;
                            }
                            StatSummary sb = summarize_d(vb, 9);
                            StatSummary s1 = summarize_d(v1, 9);
                            emit_timing(ft, "gather_metal_erosita_e8_4k_amort", "us/blk", 2, 9, &sb, "erosita_metal_4096blk");
                            emit_timing(ft, "gather_metal_erosita_e8_1blk_iso", "us", 2, 9, &s1, "erosita_metal_isolated");
                        }
                        free(out_b);
                        free(out_1);

                        float* mrec = (float*)scar_aligned_alloc_page(er.numel * sizeof(float));
                        if (mrec) {
                            for (int w = 0; w < 2; ++w) (void)scar_metal_sci2d_decode_zerocopy(&bv, mrec, er.numel);
                            double vm[9];
                            for (int r = 0; r < 9; ++r) {
                                double t0 = now_s();
                                (void)scar_metal_sci2d_decode_zerocopy(&bv, mrec, er.numel);
                                vm[r] = ((double)(er.numel * 4u) / 1e9) / fmax(now_s() - t0, 1e-9);
                            }
                            StatSummary sm = summarize_d(vm, 9);
                            emit_timing(ft, "decode_metal_erosita_e8_full", "GB/s", 2, 9, &sm, "erosita_metal_decode_zc");
                            free(mrec);
                        }
                    }
#endif
                    scar_parallel_set_max_threads(0u);
                    free(q_r);
                    free(q_b);
                    scar_mmap_close(&mm);
                }
                remove(fpath);
            }
            scar_physics_tensor_free(&er);
        }
    }

    /* 3. Single-voxel 3D spectral strips (NOAA v2.1 12-mo, JWST MRS 544-ch) */
    {
        ScarPhysicsTensorF32 sst = {0}, msk = {0};
        char pm[1024];
        snprintf(p, sizeof(p), "%s/noaa_oisst_v21_ltm_1991_2020.nc", ddir);
        snprintf(pm, sizeof(pm), "%s/noaa_oisst_v21_lsmask.nc", ddir);
        if (scar_io_load_netcdf3_var_f32(p, "sst", 1, &sst) == 0 &&
            scar_io_load_netcdf3_var_f32(pm, "lsmask", 1, &msk) == 0) {
            size_t m_sp = (size_t)sst.shape[1] * (size_t)sst.shape[2];
            for (size_t tt = 0u; tt < (size_t)sst.shape[0]; ++tt)
                for (size_t m = 0u; m < m_sp; ++m)
                    if (!(msk.data[m] > 0.5f)) sst.data[tt * m_sp + m] = 0.0f;
            ScarNDConfig ncfg;
            scar_nd_default_config(&ncfg, 6u, SCAR_SCI2D_CODEC_D4_VQ4);
            ncfg.max_3d_spikes = 1024u;
            size_t cap = scar_nd_max_encoded_bytes(sst.shape, 3u, &ncfg);
            uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
            size_t blen = scar_nd_encode_to_buf(sst.data, sst.shape, 3u, &ncfg, NULL, blob, cap);
            ScarNDMmapView nv = {0};
            if (blen > 0u && scar_nd_bind_view(blob, blen, 1, &nv) == 0) {
                float strip[12];
                volatile float sink = 0.0f;
                uint64_t rng = 0x12349876ULL;
                uint32_t qy[2000], qx[2000];
                for (int q = 0; q < 2000; ++q) {
                    qy[q] = (uint32_t)(xorshift64(&rng) % nv.d1);
                    qx[q] = (uint32_t)(xorshift64(&rng) % nv.d2_flat);
                }
                scar_parallel_set_max_threads(1u);
                for (int w = 0; w < 2; ++w)
                    for (int q = 0; q < 500; ++q) { scar_nd_decode_voxel_strip_o1(&nv, qy[q], qx[q], strip); sink += strip[0]; }
                double vs[9];
                for (int r = 0; r < 9; ++r) {
                    double t0 = now_s();
                    for (int q = 0; q < 2000; ++q) { scar_nd_decode_voxel_strip_o1(&nv, qy[q], qx[q], strip); sink += strip[0]; }
                    vs[r] = ((now_s() - t0) / 2000.0) * 1e6;
                }
                (void)sink;
                StatSummary ss = summarize_d(vs, 9);
                emit_timing(ft, "strip_3d_noaa_v21_12ch_1T", "us", 2, 9, &ss, "noaa_v21_k6_1T");
                scar_parallel_set_max_threads(0u);
            }
            free(blob);
            scar_physics_tensor_free(&sst);
            scar_physics_tensor_free(&msk);
        }
    }
    {
        ScarPhysicsTensorF32 j3 = {0};
        snprintf(p, sizeof(p), "%s/jwst_miri_mrs_ch4_s3d.fits", ddir);
        if (scar_io_load_fits_f32(p, 1, &j3) == 0) {
            ScarNDConfig ncfg;
            scar_nd_default_config(&ncfg, 12u, SCAR_SCI2D_CODEC_D4_VQ4);
            ncfg.max_3d_spikes = 2048u;
            size_t cap = scar_nd_max_encoded_bytes(j3.shape, 3u, &ncfg);
            uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
            size_t blen = scar_nd_encode_to_buf(j3.data, j3.shape, 3u, &ncfg, NULL, blob, cap);
            ScarNDMmapView nv = {0};
            if (blen > 0u && scar_nd_bind_view(blob, blen, 1, &nv) == 0) {
                float strip[544];
                volatile float sink = 0.0f;
                uint64_t rng = 0x55667788ULL;
                uint32_t qy[1000], qx[1000];
                for (int q = 0; q < 1000; ++q) {
                    qy[q] = (uint32_t)(xorshift64(&rng) % nv.d1);
                    qx[q] = (uint32_t)(xorshift64(&rng) % nv.d2_flat);
                }
                scar_parallel_set_max_threads(1u);
                for (int w = 0; w < 2; ++w)
                    for (int q = 0; q < 200; ++q) { scar_nd_decode_voxel_strip_o1(&nv, qy[q], qx[q], strip); sink += strip[0]; }
                double vs[9];
                for (int r = 0; r < 9; ++r) {
                    double t0 = now_s();
                    for (int q = 0; q < 1000; ++q) { scar_nd_decode_voxel_strip_o1(&nv, qy[q], qx[q], strip); sink += strip[0]; }
                    vs[r] = ((now_s() - t0) / 1000.0) * 1e6;
                }
                (void)sink;
                StatSummary ss = summarize_d(vs, 9);
                emit_timing(ft, "strip_3d_jwst_mrs_544ch_1T", "us", 2, 9, &ss, "jwst_mrs_k12_1T");
                scar_parallel_set_max_threads(0u);
            }
            free(blob);
            scar_physics_tensor_free(&j3);
        }
    }

    /* 4. Synthetic GPU/CPU Throughput Grids (Explicit 2 warmups + 7 repeats, BOTH k_spec=4 and k_spec=8!) */
    {
        /* 4a. 2D [1024x4096] Decode & r=0 Encode (E8 & D4) */
        const uint32_t R = 1024u, C = 4096u;
        const size_t n = (size_t)R * C;
        const double gb = (double)(n * sizeof(float)) / 1e9;
        const double mb = (double)(n * sizeof(float)) / 1e6;
        float* src = (float*)scar_aligned_alloc_page(n * sizeof(float));
        float* rec = (float*)scar_aligned_alloc_page(n * sizeof(float));
        if (src && rec) {
            for (uint32_t r = 0u; r < R; ++r)
                for (uint32_t c = 0u; c < C; ++c)
                    src[(size_t)r * C + c] = sinf(0.015f * (float)r + 0.007f * (float)c) +
                                             0.25f * cosf(0.03f * (float)r - 0.011f * (float)c);
            const uint32_t codecs[2] = {SCAR_SCI2D_CODEC_GOSSET_E8, SCAR_SCI2D_CODEC_D4_VQ4};
            const char* tags[2] = {"e8", "d4"};
            for (int m = 0; m < 2; ++m) {
                ScarSci2DConfig cfg;
                scar_sci2d_default_config(&cfg, codecs[m]);
                cfg.max_scar_rank = 0u;
                cfg.max_point_spikes = 0u;
                cfg.use_adaptive_d4_lut = 0;
                size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
                uint8_t* blob = (uint8_t*)scar_aligned_alloc_page(cap);
                if (!blob) continue;

                double v1t[7], v8t[7], vmt[7];
                /* Encode r=0 */
                scar_parallel_set_max_threads(1u);
                size_t blen = 0u;
                for (int w = 0; w < 2; ++w) blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap);
                for (int r = 0; r < 7; ++r) { double t0 = now_s(); blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap); v1t[r] = mb / fmax(now_s() - t0, 1e-9); }
                scar_parallel_set_max_threads(0u);
                for (int w = 0; w < 2; ++w) blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap);
                for (int r = 0; r < 7; ++r) { double t0 = now_s(); blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap); v8t[r] = mb / fmax(now_s() - t0, 1e-9); }
                StatSummary s1 = summarize_d(v1t, 7), s8 = summarize_d(v8t, 7);
                char nm[128];
                snprintf(nm, sizeof(nm), "enc_2d_r0_%s_cpu1T", tags[m]); emit_timing(ft, nm, "MB/s", 2, 7, &s1, "1024x4096_r0");
                snprintf(nm, sizeof(nm), "enc_2d_r0_%s_cpu8T", tags[m]); emit_timing(ft, nm, "MB/s", 2, 7, &s8, "1024x4096_r0");
#ifdef SCAR_HAS_METAL
                if (scar_metal_is_available()) {
                    for (int w = 0; w < 2; ++w) (void)scar_metal_sci2d_encode_zerocopy(src, R, C, &cfg, blob, cap);
                    for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_metal_sci2d_encode_zerocopy(src, R, C, &cfg, blob, cap); vmt[r] = mb / fmax(now_s() - t0, 1e-9); }
                    StatSummary sm = summarize_d(vmt, 7);
                    snprintf(nm, sizeof(nm), "enc_2d_r0_%s_metal", tags[m]); emit_timing(ft, nm, "MB/s", 2, 7, &sm, "1024x4096_r0_1cmdbuf");
                }
#endif
                /* Decode */
                blen = scar_sci2d_encode_to_buf(src, R, C, &cfg, NULL, blob, cap);
                ScarBlockViewV6 bv = {0};
                if (blen > 0u && scar_block_view_v6_bind(blob, blen, 1, &bv) == 0) {
                    scar_parallel_set_max_threads(1u);
                    for (int w = 0; w < 2; ++w) (void)scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL);
                    for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL); v1t[r] = gb / fmax(now_s() - t0, 1e-9); }
                    scar_parallel_set_max_threads(0u);
                    for (int w = 0; w < 2; ++w) (void)scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL);
                    for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n, NULL, NULL); v8t[r] = gb / fmax(now_s() - t0, 1e-9); }
                    s1 = summarize_d(v1t, 7); s8 = summarize_d(v8t, 7);
                    snprintf(nm, sizeof(nm), "dec_2d_%s_cpu1T", tags[m]); emit_timing(ft, nm, "GB/s", 2, 7, &s1, "1024x4096");
                    snprintf(nm, sizeof(nm), "dec_2d_%s_cpu8T", tags[m]); emit_timing(ft, nm, "GB/s", 2, 7, &s8, "1024x4096");
#ifdef SCAR_HAS_METAL
                    if (scar_metal_is_available()) {
                        for (int w = 0; w < 2; ++w) (void)scar_metal_sci2d_decode_zerocopy(&bv, rec, n);
                        for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_metal_sci2d_decode_zerocopy(&bv, rec, n); vmt[r] = gb / fmax(now_s() - t0, 1e-9); }
                        StatSummary sm = summarize_d(vmt, 7);
                        snprintf(nm, sizeof(nm), "dec_2d_%s_metal", tags[m]); emit_timing(ft, nm, "GB/s", 2, 7, &sm, "1024x4096_metal_zc");
                    }
#endif
                }
                free(blob);
            }
        }
        free(src);
        free(rec);

        /* 4b. Oblique Projector [64x65536] rank=8 */
        {
            const uint32_t D = 64u, NF = 65536u, RK = 8u;
            const size_t n = (size_t)D * NF;
            const double gb_p = (double)(n * sizeof(float)) / 1e9;
            float* in_p = (float*)scar_aligned_alloc_page(n * sizeof(float));
            float* out_p = (float*)scar_aligned_alloc_page(n * sizeof(float));
            float* uj = (float*)scar_aligned_alloc_page((size_t)D * RK * sizeof(float));
            float* ut = (float*)scar_aligned_alloc_page((size_t)D * RK * sizeof(float));
            if (in_p && out_p && uj && ut) {
                memset(uj, 0, (size_t)D * RK * sizeof(float));
                memset(ut, 0, (size_t)D * RK * sizeof(float));
                for (uint32_t k = 0u; k < RK; ++k) { uj[(size_t)k * RK + k] = 1.0f; ut[(size_t)k * RK + k] = 1.0f; }
                for (size_t i = 0u; i < n; ++i) in_p[i] = sinf(0.01f * (float)(i & 1023u));
                ScarObliqueProjector pr;
                memset(&pr, 0, sizeof(pr));
                pr.dim = D; pr.eff_rank = RK; pr.u_j = uj; pr.u_tilde_j = ut;
                double v1t[7], v8t[7], vmt[7];
                scar_parallel_set_max_threads(1u);
                for (int w = 0; w < 2; ++w) (void)scar_oblique_projector_apply_2e_f32(&pr, in_p, NF, out_p);
                for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_oblique_projector_apply_2e_f32(&pr, in_p, NF, out_p); v1t[r] = gb_p / fmax(now_s() - t0, 1e-9); }
                scar_parallel_set_max_threads(0u);
                for (int w = 0; w < 2; ++w) (void)scar_oblique_projector_apply_2e_f32(&pr, in_p, NF, out_p);
                for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_oblique_projector_apply_2e_f32(&pr, in_p, NF, out_p); v8t[r] = gb_p / fmax(now_s() - t0, 1e-9); }
                StatSummary s1 = summarize_d(v1t, 7), s8 = summarize_d(v8t, 7);
                emit_timing(ft, "proj_oblique_64x65536_cpu1T", "GB/s", 2, 7, &s1, "rank8_identical_I8");
                emit_timing(ft, "proj_oblique_64x65536_cpu8T", "GB/s", 2, 7, &s8, "rank8_identical_I8");
#ifdef SCAR_HAS_METAL
                if (scar_metal_is_available()) {
                    for (int w = 0; w < 2; ++w) (void)scar_metal_oblique_proj_apply_zerocopy(uj, ut, in_p, out_p, D, NF, RK);
                    for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_metal_oblique_proj_apply_zerocopy(uj, ut, in_p, out_p, D, NF, RK); vmt[r] = gb_p / fmax(now_s() - t0, 1e-9); }
                    StatSummary sm = summarize_d(vmt, 7);
                    emit_timing(ft, "proj_oblique_64x65536_metal", "GB/s", 2, 7, &sm, "rank8_identical_I8");
                }
#endif
            }
            free(in_p); free(out_p); free(uj); free(ut);
        }

        /* 4c. 3D [32x128x512] Decode, Tucker Project & Encode at BOTH k_spec=4 (matches CUDA L4!) and k_spec=8 */
        {
            const uint64_t sh3[3] = {32ULL, 128ULL, 512ULL};
            const uint32_t nd0 = 32u, nd1 = 128u, nd2 = 512u;
            const size_t m_sp = (size_t)nd1 * nd2;
            const size_t n3 = (size_t)nd0 * m_sp;
            const double gb3 = (double)(n3 * sizeof(float)) / 1e9;
            const double mb3 = (double)(n3 * sizeof(float)) / 1e6;
            const double gb3_f64 = (double)(n3 * sizeof(double)) / 1e9;
            float* cube = (float*)scar_aligned_alloc_page(n3 * sizeof(float));
            float* rec3 = (float*)scar_aligned_alloc_page(n3 * sizeof(float));
            double* f64_3 = (double*)scar_aligned_alloc_page(n3 * sizeof(double));
            double* rec64_3 = (double*)scar_aligned_alloc_page(n3 * sizeof(double));
            if (cube && rec3 && f64_3 && rec64_3) {
                for (uint32_t t = 0u; t < nd0; ++t) {
                    float ct = cosf(0.1963495f * (float)t), st = sinf(0.3926991f * (float)t);
                    for (uint32_t y = 0u; y < nd1; ++y)
                        for (uint32_t x = 0u; x < nd2; ++x) {
                            size_t idx = (size_t)t * m_sp + (size_t)y * nd2 + x;
                            float v = 2.0f + ct * sinf(0.05f * (float)y + 0.02f * (float)x) +
                                      0.35f * st * cosf(0.08f * (float)y - 0.03f * (float)x);
                            cube[idx] = v;
                            f64_3[idx] = 1e-19 * (double)v;
                        }
                }

                const uint32_t klist[2] = {4u, 8u};
                for (int ki = 0; ki < 2; ++ki) {
                    uint32_t nk = klist[ki];
                    const uint32_t codecs[2] = {SCAR_SCI2D_CODEC_D4_VQ4, SCAR_SCI2D_CODEC_GOSSET_E8};
                    const char* ctags[2] = {"d4", "e8"};
                    for (int ci = 0; ci < 2; ++ci) {
                        ScarNDConfig ncfg;
                        scar_nd_default_config(&ncfg, nk, codecs[ci]);
                        ncfg.spatial_cfg.max_scar_rank = 0u;
                        ncfg.max_3d_spikes = 0u;
                        size_t cap = scar_nd_max_encoded_bytes(sh3, 3u, &ncfg);
                        uint8_t* blob = (uint8_t*)scar_aligned_alloc_page(cap);
                        if (!blob) continue;

                        double v1t[7], v8t[7], vmt[7];
                        size_t blen = 0u;
                        /* 3D Encode (explicit 2 warmups!) */
                        scar_parallel_set_max_threads(1u);
                        for (int w = 0; w < 2; ++w) blen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, blob, cap);
                        for (int r = 0; r < 7; ++r) { double t0 = now_s(); blen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, blob, cap); v1t[r] = mb3 / fmax(now_s() - t0, 1e-9); }
                        scar_parallel_set_max_threads(0u);
                        for (int w = 0; w < 2; ++w) blen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, blob, cap);
                        for (int r = 0; r < 7; ++r) { double t0 = now_s(); blen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, blob, cap); v8t[r] = mb3 / fmax(now_s() - t0, 1e-9); }
                        StatSummary s1 = summarize_d(v1t, 7), s8 = summarize_d(v8t, 7);
                        char nm[128], nt[64];
                        snprintf(nt, sizeof(nt), "32x128x512_k%u", nk);
                        snprintf(nm, sizeof(nm), "enc_3d_k%u_%s_cpu1T", nk, ctags[ci]); emit_timing(ft, nm, "MB/s", 2, 7, &s1, nt);
                        snprintf(nm, sizeof(nm), "enc_3d_k%u_%s_cpu8T", nk, ctags[ci]); emit_timing(ft, nm, "MB/s", 2, 7, &s8, nt);
#ifdef SCAR_HAS_METAL
                        if (scar_metal_is_available()) {
                            for (int w = 0; w < 2; ++w) (void)scar_metal_nd_encode_zerocopy(cube, sh3, 3u, &ncfg, blob, cap);
                            for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_metal_nd_encode_zerocopy(cube, sh3, 3u, &ncfg, blob, cap); vmt[r] = mb3 / fmax(now_s() - t0, 1e-9); }
                            StatSummary sm = summarize_d(vmt, 7);
                            snprintf(nm, sizeof(nm), "enc_3d_k%u_%s_metal", nk, ctags[ci]); emit_timing(ft, nm, "MB/s", 2, 7, &sm, nt);
                        }
#endif
                        /* 3D Decode */
                        blen = scar_nd_encode_to_buf(cube, sh3, 3u, &ncfg, NULL, blob, cap);
                        ScarNDMmapView nv = {0};
                        if (blen > 0u && scar_nd_bind_view(blob, blen, 1, &nv) == 0) {
                            scar_parallel_set_max_threads(1u);
                            for (int w = 0; w < 2; ++w) (void)scar_nd_decode_from_buf(blob, blen, NULL, rec3, n3, NULL, NULL);
                            for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_nd_decode_from_buf(blob, blen, NULL, rec3, n3, NULL, NULL); v1t[r] = gb3 / fmax(now_s() - t0, 1e-9); }
                            scar_parallel_set_max_threads(0u);
                            for (int w = 0; w < 2; ++w) (void)scar_nd_decode_from_buf(blob, blen, NULL, rec3, n3, NULL, NULL);
                            for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_nd_decode_from_buf(blob, blen, NULL, rec3, n3, NULL, NULL); v8t[r] = gb3 / fmax(now_s() - t0, 1e-9); }
                            s1 = summarize_d(v1t, 7); s8 = summarize_d(v8t, 7);
                            snprintf(nm, sizeof(nm), "dec_3d_k%u_%s_cpu1T", nk, ctags[ci]); emit_timing(ft, nm, "GB/s", 2, 7, &s1, nt);
                            snprintf(nm, sizeof(nm), "dec_3d_k%u_%s_cpu8T", nk, ctags[ci]); emit_timing(ft, nm, "GB/s", 2, 7, &s8, nt);
#ifdef SCAR_HAS_METAL
                            if (scar_metal_is_available()) {
                                for (int w = 0; w < 2; ++w) (void)scar_metal_nd_decode_zerocopy(&nv, rec3, n3);
                                for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_metal_nd_decode_zerocopy(&nv, rec3, n3); vmt[r] = gb3 / fmax(now_s() - t0, 1e-9); }
                                StatSummary sm = summarize_d(vmt, 7);
                                snprintf(nm, sizeof(nm), "dec_3d_k%u_%s_metal", nk, ctags[ci]); emit_timing(ft, nm, "GB/s", 2, 7, &sm, nt);
                            }
#endif
                        }
                        free(blob);
                    }

                    /* 3D Mode-0 Spectral Project (Metal Zero-Copy at BOTH k=4 and k=8!) */
#ifdef SCAR_HAS_METAL
                    if (scar_metal_is_available()) {
                        float* uspec = (float*)scar_aligned_alloc_page((size_t)nd0 * nk * sizeof(float));
                        float* emap = (float*)scar_aligned_alloc_page((size_t)nk * m_sp * sizeof(float));
                        if (uspec && emap) {
                            for (uint32_t t = 0u; t < nd0; ++t)
                                for (uint32_t k = 0u; k < nk; ++k)
                                    uspec[(size_t)t * nk + k] = 0.25f * cosf(0.1963495f * (float)(t + 1u) * (float)(k + 1u));
                            double vmt[7];
                            for (int w = 0; w < 2; ++w) (void)scar_metal_nd_project_3d_zerocopy(cube, uspec, nd0, (uint32_t)m_sp, nk, emap);
                            for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_metal_nd_project_3d_zerocopy(cube, uspec, nd0, (uint32_t)m_sp, nk, emap); vmt[r] = gb3 / fmax(now_s() - t0, 1e-9); }
                            StatSummary sm = summarize_d(vmt, 7);
                            char nm[128], nt[64];
                            snprintf(nm, sizeof(nm), "proj_3d_k%u_metal", nk);
                            snprintf(nt, sizeof(nt), "32x128x512_k%u", nk);
                            emit_timing(ft, nm, "GB/s", 2, 7, &sm, nt);
                        }
                        free(uspec);
                        free(emap);
                    }
#endif
                }

                /* SZR6 v2 3D F64 E8 Decode */
                {
                    ScarStrideView sv_in, sv_out;
                    scar_stride_view_init_contiguous(&sv_in, f64_3, sh3, 3u, SCAR_ZARR_DTYPE_F64, 0);
                    scar_stride_view_init_contiguous(&sv_out, rec64_3, sh3, 3u, SCAR_ZARR_DTYPE_F64, 0);
                    ScarSci2DConfig zcfg;
                    scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_GOSSET_E8);
                    zcfg.max_scar_rank = 8u;
                    zcfg.max_point_spikes = 0u;
                    size_t zcap = scar_zarr3_nd_max_encoded_bytes(&sv_in, &zcfg);
                    uint8_t* zblob = (uint8_t*)scar_aligned_alloc_page(zcap);
                    if (zblob) {
                        size_t zlen = scar_zarr3_nd_encode_strided(&sv_in, &zcfg, 0, NULL, zblob, zcap);
                        if (zlen > 0u) {
                            double v1t[7], v8t[7], vmt[7];
                            scar_parallel_set_max_threads(1u);
                            for (int w = 0; w < 2; ++w) (void)scar_zarr3_nd_decode_strided(zblob, zlen, NULL, &sv_out);
                            for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_zarr3_nd_decode_strided(zblob, zlen, NULL, &sv_out); v1t[r] = gb3_f64 / fmax(now_s() - t0, 1e-9); }
                            scar_parallel_set_max_threads(0u);
                            for (int w = 0; w < 2; ++w) (void)scar_zarr3_nd_decode_strided(zblob, zlen, NULL, &sv_out);
                            for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_zarr3_nd_decode_strided(zblob, zlen, NULL, &sv_out); v8t[r] = gb3_f64 / fmax(now_s() - t0, 1e-9); }
                            StatSummary s1 = summarize_d(v1t, 7), s8 = summarize_d(v8t, 7);
                            emit_timing(ft, "dec_szr6_3d_f64_e8_cpu1T", "GB/s", 2, 7, &s1, "32x128x512_f64");
                            emit_timing(ft, "dec_szr6_3d_f64_e8_cpu8T", "GB/s", 2, 7, &s8, "32x128x512_f64");
#ifdef SCAR_HAS_METAL
                            if (scar_metal_is_available()) {
                                for (int w = 0; w < 2; ++w) (void)scar_metal_zarr3_nd_decode_contig_zerocopy(zblob, zlen, rec64_3, n3 * sizeof(double), SCAR_ZARR_DTYPE_F64, 0);
                                for (int r = 0; r < 7; ++r) { double t0 = now_s(); (void)scar_metal_zarr3_nd_decode_contig_zerocopy(zblob, zlen, rec64_3, n3 * sizeof(double), SCAR_ZARR_DTYPE_F64, 0); vmt[r] = gb3_f64 / fmax(now_s() - t0, 1e-9); }
                                StatSummary sm = summarize_d(vmt, 7);
                                emit_timing(ft, "dec_szr6_3d_f64_e8_metal", "GB/s", 2, 7, &sm, "32x128x512_f64");
                            }
#endif
                        }
                        free(zblob);
                    }
                }
            }
            free(cube); free(rec3); free(f64_3); free(rec64_3);
        }
    }

    /* 5. .uscar v2 RAM mmap 0x00 wipe + GF(2) CRC32 (5 warmups + 25 timed runs) */
    {
        double wipes[25];
        int ok_cnt = 0;
        for (int iter = 0; iter < 30; ++iter) {
            char upath[1024];
            snprintf(upath, sizeof(upath), "%s/tmp_uscar_wipe_%ld_%d.uscar", out_dir, (long)getpid(), iter);
            remove(upath);
            if (uscar_v2_create_file(upath, 16u, 16u, 4u, 16u, 4u) != 0) continue;
            ScarMmapView umv = {0};
            umv.fd = -1;
            if (scar_mmap_open(upath, 1, &umv) != 0) { remove(upath); continue; }
            ScarPhysicalSCacheConfig sc_cfg;
            scar_phys_scache_default_config(&sc_cfg, 16u, 3u);
            sc_cfg.warmup_steps = 6u;
            sc_cfg.grassmann_merge_cos = 0.99f;
            ScarPhysicalSCacheO1 sc = {0};
            if (scar_phys_scache_init(&sc, &sc_cfg) == 0) {
                float calm[16];
                for (int t = 0; t < 10; ++t) {
                    for (int c = 0; c < 16; ++c) calm[c] = 0.01f * sinf((float)(t + c));
                    scar_phys_scache_ingest_f32(&sc, calm, (int64_t)t, &umv);
                }
                for (int k = 0; k < 5; ++k) {
                    float pat[16] = {0};
                    pat[(k * 2) & 15] = 20.0f * (float)(k + 1);
                    pat[(k * 2 + 1) & 15] = -20.0f * (float)(k + 1);
                    scar_phys_scache_ingest_f32(&sc, pat, 100 + k, &umv);
                }
                UScarHeaderV2 uhdr;
                memcpy(&uhdr, umv.base_ptr, sizeof(uhdr));
                if (uhdr.num_cartridges > 0u) {
                    UScarCartridgeMeta meta0;
                    memcpy(&meta0, (const uint8_t*)umv.base_ptr + uhdr.meta_offset, sizeof(meta0));
                    double tw0 = now_s();
                    int rc = uscar_v2_wipe_gdpr_0x00(&umv, meta0.cartridge_hash);
                    double dt_us = (now_s() - tw0) * 1e6;
                    if (rc == 0 && uscar_v2_verify_full_bytes((const uint8_t*)umv.base_ptr, umv.byte_len) == 0) {
                        if (iter >= 5 && ok_cnt < 25) wipes[ok_cnt++] = dt_us;
                    }
                }
                scar_phys_scache_free(&sc);
            }
            scar_mmap_close(&umv);
            remove(upath);
        }
        if (ok_cnt > 0) {
            StatSummary sw = summarize_d(wipes, ok_cnt);
            emit_timing(ft, "uscar_v2_ram_mmap_0x00_wipe", "us", 5, ok_cnt, &sw, "d16_16slots_gf2_crc32");
        }
    }
}

/* ============================================================================
 * Block F: Transparent SCache O(1) Evaluation (FD + Surprise-Gated Prototype + SCache)
 * ============================================================================ */

typedef struct {
    uint32_t d, ell, ptr;
    double* buf;
} SimpleFD;

static int sfd_init(SimpleFD* fd, uint32_t d, uint32_t ell) {
    memset(fd, 0, sizeof(*fd));
    fd->d = d;
    fd->ell = (ell < d) ? ell : (d > 1u ? d - 1u : 1u);
    fd->buf = (double*)calloc((size_t)(2u * fd->ell) * d, sizeof(double));
    return fd->buf ? 0 : -1;
}

static void sfd_free(SimpleFD* fd) { free(fd->buf); memset(fd, 0, sizeof(*fd)); }

static void sfd_compress(SimpleFD* fd) {
    uint32_t d = fd->d;
    double* gram = (double*)calloc((size_t)d * d, sizeof(double));
    double* vmat = (double*)calloc((size_t)d * d, sizeof(double));
    double* eig = (double*)calloc(d, sizeof(double));
    for (uint32_t i = 0u; i < d; ++i)
        for (uint32_t j = i; j < d; ++j) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < fd->ptr; ++r) acc += fd->buf[(size_t)r * d + i] * fd->buf[(size_t)r * d + j];
            gram[(size_t)i * d + j] = gram[(size_t)j * d + i] = acc;
        }
    scar_jacobi_svd_tall_f64((int)d, (int)d, gram, vmat, eig, NULL);
    double delta = (fd->ell < d) ? fmax(eig[fd->ell], 0.0) : 0.0;
    uint32_t k = (fd->ell < d) ? fd->ell : d;
    memset(fd->buf, 0, (size_t)(2u * fd->ell) * d * sizeof(double));
    for (uint32_t i = 0u; i < k; ++i) {
        double s = sqrt(fmax(eig[i] - delta, 0.0));
        for (uint32_t j = 0u; j < d; ++j) fd->buf[(size_t)i * d + j] = s * vmat[(size_t)j * d + i];
    }
    fd->ptr = k;
    free(gram); free(vmat); free(eig);
}

static void sfd_ingest(SimpleFD* fd, const float* x) {
    for (uint32_t c = 0u; c < fd->d; ++c) fd->buf[(size_t)fd->ptr * fd->d + c] = (double)x[c];
    if (++fd->ptr == 2u * fd->ell) sfd_compress(fd);
}

static void sfd_recall(SimpleFD* fd, const float* cue, const uint8_t* mask, float* out) {
    uint32_t d = fd->d, rows = fd->ptr;
    memset(out, 0, d * sizeof(float));
    if (rows == 0u) return;
    double* g = (double*)calloc((size_t)rows * rows, sizeof(double));
    double* rhs = (double*)calloc(rows, sizeof(double));
    double* alpha = (double*)calloc(rows, sizeof(double));
    for (uint32_t i = 0u; i < rows; ++i) {
        double rb = 0.0;
        for (uint32_t c = 0u; c < d; ++c) if (mask[c]) rb += fd->buf[(size_t)i * d + c] * (double)cue[c];
        rhs[i] = rb;
        for (uint32_t j = i; j < rows; ++j) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < d; ++c) if (mask[c]) acc += fd->buf[(size_t)i * d + c] * fd->buf[(size_t)j * d + c];
            g[(size_t)i * rows + j] = g[(size_t)j * rows + i] = acc;
        }
        g[(size_t)i * rows + i] += 1e-2;
    }
    if (scar_spd_cholesky_factor_f64(g, rows, 1e-12, 1) == 0) {
        (void)scar_spd_cholesky_solve_from_L_f64(g, rhs, alpha, rows);
    }
    for (uint32_t c = 0u; c < d; ++c) {
        if (mask[c]) { out[c] = cue[c]; continue; }
        double acc = 0.0;
        for (uint32_t i = 0u; i < rows; ++i) acc += alpha[i] * fd->buf[(size_t)i * d + c];
        out[c] = (float)acc;
    }
    free(g); free(rhs); free(alpha);
}

/* Fair equal-slot surprise-gated nearest-prototype reservoir baseline (FIFO eviction on full) */
typedef struct {
    uint32_t d, cap, count, head;
    float* slots;
} ProtoReservoir;

static void proto_init(ProtoReservoir* pr, uint32_t d, uint32_t cap) {
    pr->d = d; pr->cap = cap; pr->count = 0u; pr->head = 0u;
    pr->slots = (float*)calloc((size_t)cap * d, sizeof(float));
}
static void proto_free(ProtoReservoir* pr) { free(pr->slots); memset(pr, 0, sizeof(*pr)); }
static void proto_insert(ProtoReservoir* pr, const float* x) {
    memcpy(pr->slots + (size_t)pr->head * pr->d, x, pr->d * sizeof(float));
    pr->head = (pr->head + 1u) % pr->cap;
    if (pr->count < pr->cap) pr->count++;
}
static void proto_recall_nn(const ProtoReservoir* pr, const float* cue, const uint8_t* mask, float* out) {
    memcpy(out, cue, pr->d * sizeof(float));
    if (pr->count == 0u) {
        for (uint32_t c = 0u; c < pr->d; ++c) if (!mask[c]) out[c] = 0.0f;
        return;
    }
    uint32_t best_i = 0u;
    double best_cos = -2.0;
    for (uint32_t i = 0u; i < pr->count; ++i) {
        const float* s = pr->slots + (size_t)i * pr->d;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t c = 0u; c < pr->d; ++c) {
            if (!mask[c]) continue;
            dot += (double)cue[c] * (double)s[c];
            na += (double)cue[c] * (double)cue[c];
            nb += (double)s[c] * (double)s[c];
        }
        double cs = (na > 1e-18 && nb > 1e-18) ? (dot / sqrt(na * nb)) : -1.0;
        if (cs > best_cos) { best_cos = cs; best_i = i; }
    }
    const float* bs = pr->slots + (size_t)best_i * pr->d;
    for (uint32_t c = 0u; c < pr->d; ++c) if (!mask[c]) out[c] = bs[c];
}

static void run_scache_suite(FILE* fs, const char* ddir) {
    char p[1024];

    /* 1. PhysioNet 64-Ch EEG S001R04 (BOTH high-surprise events AND unbiased uniform-stride frames) */
    {
        ScarPhysicsTensorF32 eeg = {0};
        snprintf(p, sizeof(p), "%s/physionet_s001r04_motor_task.edf", ddir);
        if (scar_io_load_edf_f32(p, 64u, &eeg) == 0 && eeg.shape[0] == 64u) {
            size_t T = (size_t)eeg.shape[1];
            float* z = (float*)malloc(T * 64u * sizeof(float));
            float* surp = (float*)calloc(T, sizeof(float));
            for (uint32_t c = 0u; c < 64u; ++c) {
                double mu = 0.0, s2 = 0.0;
                size_t cal_n = (T > 3200u) ? 3200u : T;
                for (size_t t = 0u; t < cal_n; ++t) mu += (double)eeg.data[(size_t)c * T + t];
                mu /= (double)cal_n;
                for (size_t t = 0u; t < cal_n; ++t) { double d = (double)eeg.data[(size_t)c * T + t] - mu; s2 += d * d; }
                double sd = fmax(1e-5, sqrt(s2 / (double)cal_n));
                for (size_t t = 0u; t < T; ++t) z[t * 64u + c] = (float)(((double)eeg.data[(size_t)c * T + t] - mu) / sd);
            }
            ScarPhysicalSCacheConfig cfg;
            scar_phys_scache_default_config(&cfg, 64u, 48u);
            cfg.surprise_threshold = 3.0f;
            ScarPhysicalSCacheO1 sc = {0};
            SimpleFD fd = {0};
            ProtoReservoir pr = {0};
            scar_phys_scache_init(&sc, &cfg);
            sfd_init(&fd, 64u, 48u);
            proto_init(&pr, 64u, 48u);
            size_t alloc0 = sc.total_allocated_bytes;
            size_t persist_b = scar_phys_scache_physical_bytes(&sc);
            size_t fd_bytes = (size_t)(2u * fd.ell) * fd.d * sizeof(double);
            size_t pr_bytes = (size_t)pr.cap * pr.d * sizeof(float);

            for (size_t t = 0u; t < T; ++t) {
                surp[t] = scar_phys_scache_ingest_f32(&sc, z + t * 64u, (int64_t)t, NULL);
                sfd_ingest(&fd, z + t * 64u);
                if (surp[t] > 3.0f) proto_insert(&pr, z + t * 64u);
            }
            size_t dbytes = sc.total_allocated_bytes - alloc0;
            uint8_t mask[64];
            for (int c = 0; c < 64; ++c) mask[c] = ((c & 1) == 0) ? 1u : 0u;

            /* (a) High-surprise events (surp > 3.0) */
            double sb = 0.0, sfd_c = 0.0, spr_c = 0.0;
            size_t n_hi = 0u;
            /* (b) Unbiased uniform stride (every 50th frame after warmup t>=3200, independent of SCache gate!) */
            double ub = 0.0, ufd_c = 0.0, upr_c = 0.0;
            size_t n_uni = 0u;

            for (size_t t = 32u; t < T; ++t) {
                int is_hi = (surp[t] > 3.0f);
                int is_uni = (t >= 3200u && ((t - 3200u) % 50u == 0u));
                if (!is_hi && !is_uni) continue;
                float rbi[64], rfd[64], rpr[64], gt[32], ob[32], of[32], op[32];
                scar_phys_scache_recall_partial_f32(&sc, z + t * 64u, mask, 1, rbi);
                sfd_recall(&fd, z + t * 64u, mask, rfd);
                proto_recall_nn(&pr, z + t * 64u, mask, rpr);
                for (int k = 0; k < 32; ++k) {
                    gt[k] = z[t * 64u + (size_t)(2 * k + 1)];
                    ob[k] = rbi[2 * k + 1];
                    of[k] = rfd[2 * k + 1];
                    op[k] = rpr[2 * k + 1];
                }
                double cb = scar_cosine_similarity_f32_f64(gt, ob, 32u);
                double cf = scar_cosine_similarity_f32_f64(gt, of, 32u);
                double cp = scar_cosine_similarity_f32_f64(gt, op, 32u);
                if (is_hi) { sb += cb; sfd_c += cf; spr_c += cp; ++n_hi; }
                if (is_uni) { ub += cb; ufd_c += cf; upr_c += cp; ++n_uni; }
            }
            fprintf(
                fs, "physionet_eeg_high_surp\t%zu\t%.4f\t%.4f\t%.4f\t%zu\t%zu\t%zu\t%zu\t%zu\n",
                n_hi, sb / fmax((double)n_hi, 1.0), sfd_c / fmax((double)n_hi, 1.0), spr_c / fmax((double)n_hi, 1.0),
                persist_b, sc.total_allocated_bytes, dbytes, fd_bytes, pr_bytes
            );
            fprintf(
                fs, "physionet_eeg_uniform_stride\t%zu\t%.4f\t%.4f\t%.4f\t%zu\t%zu\t%zu\t%zu\t%zu\n",
                n_uni, ub / fmax((double)n_uni, 1.0), ufd_c / fmax((double)n_uni, 1.0), upr_c / fmax((double)n_uni, 1.0),
                persist_b, sc.total_allocated_bytes, dbytes, fd_bytes, pr_bytes
            );
            proto_free(&pr); sfd_free(&fd); scar_phys_scache_free(&sc);
            free(z); free(surp); scar_physics_tensor_free(&eeg);
        }
    }

    /* 2. NASA Space Shuttle Class-5 (809 independent ground-truth faults) */
    {
        ScarShuttleDataset sh = {0};
        snprintf(p, sizeof(p), "%s/nasa_shuttle.zip", ddir);
        if (scar_io_load_shuttle_zip(p, &sh) == 0 && sh.num_rows > 0u) {
            float* z = (float*)malloc(sh.num_rows * 8u * sizeof(float));
            for (int c = 0; c < 8; ++c) {
                double mu = 0.0, s2 = 0.0;
                size_t cnt = 0u;
                for (size_t t = 0u; t < sh.num_rows && cnt < 1000u; ++t)
                    if (sh.labels[t] == 1) { mu += (double)sh.feat9[t * 9u + (size_t)(c + 1)]; ++cnt; }
                mu /= (double)(cnt ? cnt : 1u);
                size_t cnt2 = 0u;
                for (size_t t = 0u; t < sh.num_rows && cnt2 < cnt; ++t)
                    if (sh.labels[t] == 1) { double d = (double)sh.feat9[t * 9u + (size_t)(c + 1)] - mu; s2 += d * d; ++cnt2; }
                double sd = fmax(1e-5, sqrt(s2 / (double)(cnt2 ? cnt2 : 1u)));
                for (size_t t = 0u; t < sh.num_rows; ++t)
                    z[t * 8u + (size_t)c] = (float)(((double)sh.feat9[t * 9u + (size_t)(c + 1)] - mu) / sd);
            }
            ScarPhysicalSCacheConfig cfg;
            scar_phys_scache_default_config(&cfg, 8u, 48u);
            cfg.surprise_threshold = 3.5f;
            cfg.w_fast_blend = 0.0f;
            ScarPhysicalSCacheO1 sc = {0};
            SimpleFD fd = {0};
            ProtoReservoir pr = {0};
            scar_phys_scache_init(&sc, &cfg);
            sfd_init(&fd, 8u, 4u);
            proto_init(&pr, 8u, 48u);
            size_t alloc0 = sc.total_allocated_bytes;
            size_t persist_b = scar_phys_scache_physical_bytes(&sc);
            size_t fd_bytes = (size_t)(2u * fd.ell) * fd.d * sizeof(double);
            size_t pr_bytes = (size_t)pr.cap * pr.d * sizeof(float);

            for (size_t t = 0u; t < sh.num_rows; ++t) {
                float s = scar_phys_scache_ingest_f32(&sc, z + t * 8u, (int64_t)t, NULL);
                sfd_ingest(&fd, z + t * 8u);
                if (s > 3.5f) proto_insert(&pr, z + t * 8u);
            }
            size_t dbytes = sc.total_allocated_bytes - alloc0;
            uint8_t mask[8] = {1, 0, 1, 0, 1, 0, 1, 0};
            double sb = 0.0, sfd_c = 0.0, spr_c = 0.0;
            size_t nc5 = 0u;
            for (size_t t = 0u; t < sh.num_rows; ++t) {
                if (sh.labels[t] != 5) continue;
                float rbi[8], rfd[8], rpr[8], gt[4], ob[4], of[4], op[4];
                scar_phys_scache_recall_partial_f32(&sc, z + t * 8u, mask, 1, rbi);
                sfd_recall(&fd, z + t * 8u, mask, rfd);
                proto_recall_nn(&pr, z + t * 8u, mask, rpr);
                for (int k = 0; k < 4; ++k) {
                    gt[k] = z[t * 8u + (size_t)(2 * k + 1)];
                    ob[k] = rbi[2 * k + 1];
                    of[k] = rfd[2 * k + 1];
                    op[k] = rpr[2 * k + 1];
                }
                sb += scar_cosine_similarity_f32_f64(gt, ob, 4u);
                sfd_c += scar_cosine_similarity_f32_f64(gt, of, 4u);
                spr_c += scar_cosine_similarity_f32_f64(gt, op, 4u);
                ++nc5;
            }
            fprintf(
                fs, "nasa_shuttle_class5\t%zu\t%.4f\t%.4f\t%.4f\t%zu\t%zu\t%zu\t%zu\t%zu\n",
                nc5, sb / fmax((double)nc5, 1.0), sfd_c / fmax((double)nc5, 1.0), spr_c / fmax((double)nc5, 1.0),
                persist_b, sc.total_allocated_bytes, dbytes, fd_bytes, pr_bytes
            );
            proto_free(&pr); sfd_free(&fd); scar_phys_scache_free(&sc);
            free(z); scar_shuttle_dataset_free(&sh);
        }
    }

    /* 3. MIT-BIH 119 444 Cardiologist PVCs (Lead-V1 Dropout -> FD vs SCache Tsallis-1.5 vs Biorth) */
    {
        ScarWfdbRecord mit = {0};
        char p1[1024], p2[1024], p3[1024];
        snprintf(p1, sizeof(p1), "%s/mitbih_119.hea", ddir);
        snprintf(p2, sizeof(p2), "%s/mitbih_119.dat", ddir);
        snprintf(p3, sizeof(p3), "%s/mitbih_119.atr", ddir);
        if (scar_io_load_wfdb212(p1, p2, p3, &mit) == 0 && mit.num_beats > 0u) {
            double rms_m = 0.0, rms_v = 0.0;
            for (size_t i = 0u; i < mit.num_samples; ++i) {
                rms_m += (double)mit.mlii[i] * (double)mit.mlii[i];
                rms_v += (double)mit.v1[i] * (double)mit.v1[i];
            }
            double sm = sqrt(rms_m / (double)(mit.num_samples ? mit.num_samples : 1u));
            double sv = sqrt(rms_v / (double)(mit.num_samples ? mit.num_samples : 1u));
            if (sm < 1e-6) sm = 1.0;
            if (sv < 1e-6) sv = 1.0;

            ScarPhysicalSCacheConfig cfg;
            scar_phys_scache_default_config(&cfg, 64u, 24u);
            cfg.surprise_threshold = 2.0f;
            cfg.biorth_lambda = 0.1f;
            cfg.w_fast_blend = 0.0f;
            ScarPhysicalSCacheO1 sc = {0};
            SimpleFD fd = {0};
            ProtoReservoir pr = {0};
            scar_phys_scache_init(&sc, &cfg);
            sfd_init(&fd, 64u, 48u);
            proto_init(&pr, 64u, 24u);
            size_t alloc0 = sc.total_allocated_bytes;
            size_t persist_b = scar_phys_scache_physical_bytes(&sc);
            size_t fd_bytes = (size_t)(2u * fd.ell) * fd.d * sizeof(double);
            size_t pr_bytes = (size_t)pr.cap * pr.d * sizeof(float);

            float beat[64];
            for (size_t b = 0u; b < mit.num_beats; ++b) {
                int32_t ctr = mit.beats[b].sample_idx;
                if (ctr < 16 || (size_t)ctr + 16u > mit.num_samples) continue;
                size_t base_idx = (size_t)(ctr - 16);
                for (size_t k = 0u; k < 32u; ++k) {
                    beat[k] = (float)((double)mit.mlii[base_idx + k] / sm);
                    beat[32u + k] = (float)((double)mit.v1[base_idx + k] / sv);
                }
                float s = scar_phys_scache_ingest_f32(&sc, beat, (int64_t)ctr, NULL);
                sfd_ingest(&fd, beat);
                if (s > 2.0f) proto_insert(&pr, beat);
            }
            size_t dbytes = sc.total_allocated_bytes - alloc0;
            uint8_t mask[64];
            for (int k = 0; k < 64; ++k) mask[k] = (k < 32) ? 1u : 0u;
            double sts = 0.0, sbi = 0.0, sfd_c = 0.0, spr_c = 0.0;
            size_t npvc = 0u;
            for (size_t b = 0u; b < mit.num_beats; ++b) {
                if (mit.beats[b].beat_code != 5) continue; /* Cardiologist PVC */
                int32_t ctr = mit.beats[b].sample_idx;
                if (ctr < 16 || (size_t)ctr + 16u > mit.num_samples) continue;
                size_t base_idx = (size_t)(ctr - 16);
                for (size_t k = 0u; k < 32u; ++k) {
                    beat[k] = (float)((double)mit.mlii[base_idx + k] / sm);
                    beat[32u + k] = (float)((double)mit.v1[base_idx + k] / sv);
                }
                float rts[64], rbi[64], rfd[64], rpr[64];
                scar_phys_scache_recall_partial_f32(&sc, beat, mask, 0, rts);
                scar_phys_scache_recall_partial_f32(&sc, beat, mask, 1, rbi);
                sfd_recall(&fd, beat, mask, rfd);
                proto_recall_nn(&pr, beat, mask, rpr);
                sts += scar_cosine_similarity_f32_f64(beat + 32, rts + 32, 32u);
                sbi += scar_cosine_similarity_f32_f64(beat + 32, rbi + 32, 32u);
                sfd_c += scar_cosine_similarity_f32_f64(beat + 32, rfd + 32, 32u);
                spr_c += scar_cosine_similarity_f32_f64(beat + 32, rpr + 32, 32u);
                ++npvc;
            }
            fprintf(
                fs, "mitbih_119_pvc_tsallis15\t%zu\t%.4f\t%.4f\t%.4f\t%zu\t%zu\t%zu\t%zu\t%zu\n",
                npvc, sts / fmax((double)npvc, 1.0), sfd_c / fmax((double)npvc, 1.0), spr_c / fmax((double)npvc, 1.0),
                persist_b, sc.total_allocated_bytes, dbytes, fd_bytes, pr_bytes
            );
            fprintf(
                fs, "mitbih_119_pvc_biorth\t%zu\t%.4f\t%.4f\t%.4f\t%zu\t%zu\t%zu\t%zu\t%zu\n",
                npvc, sbi / fmax((double)npvc, 1.0), sfd_c / fmax((double)npvc, 1.0), spr_c / fmax((double)npvc, 1.0),
                persist_b, sc.total_allocated_bytes, dbytes, fd_bytes, pr_bytes
            );
            proto_free(&pr); sfd_free(&fd); scar_phys_scache_free(&sc);
            scar_wfdb_record_free(&mit);
        }
    }
}

/* ============================================================================
 * Main Entry + DSP Helper Modes (--ligo-cos, --stalta-noto, --whiten, --stalta)
 * ============================================================================ */

int main(int argc, char** argv) {
    if (argc == 7 && strcmp(argv[1], "--ligo-cos") == 0) {
        double psd[2049];
        const size_t det_n = 131072u;
        float* w_gt = (float*)malloc(det_n * sizeof(float));
        float* rec2d = (float*)malloc(det_n * sizeof(float));
        double* rec1d = (double*)malloc(det_n * sizeof(double));
        float* w_rec = (float*)malloc(det_n * sizeof(float));
        if (!w_gt || !rec2d || !rec1d || !w_rec ||
            read_bin(argv[2], psd, sizeof(psd)) != 0 ||
            read_bin(argv[3], w_gt, det_n * sizeof(float)) != 0 ||
            read_bin(argv[6], rec2d, det_n * sizeof(float)) != 0) {
            return 2;
        }
        for (uint32_t t = 0u; t < 512u; ++t)
            for (uint32_t d = 0u; d < 256u; ++d) rec1d[(size_t)t * 256u + d] = (double)rec2d[(size_t)d * 512u + t];
        scar_dsp_ligo_whiten_bandpass_f64(rec1d, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_rec);
        size_t i0 = (size_t)(strtod(argv[4], NULL) * 4096.0);
        size_t i1 = (size_t)(strtod(argv[5], NULL) * 4096.0);
        printf("%.6f\n", scar_cosine_similarity_f32_f64(w_gt + i0, w_rec + i0, i1 - i0));
        free(w_gt); free(rec2d); free(rec1d); free(w_rec);
        return 0;
    }

    if (argc == 4 && strcmp(argv[1], "--stalta-noto") == 0) {
        const size_t n_bhz = 71680u;
        float* gt = (float*)malloc(n_bhz * sizeof(float));
        float* rc = (float*)malloc(n_bhz * sizeof(float));
        float* r_gt = (float*)malloc(n_bhz * sizeof(float));
        float* r_rc = (float*)malloc(n_bhz * sizeof(float));
        if (read_bin(argv[2], gt, n_bhz * sizeof(float)) != 0 ||
            read_bin(argv[3], rc, n_bhz * sizeof(float)) != 0) return 2;
        scar_dsp_stalta_f32(gt, n_bhz, 80u, 800u, r_gt);
        scar_dsp_stalta_f32(rc, n_bhz, 80u, 800u, r_rc);
        size_t pk_gt = 0u, pk_rc = 0u;
        for (size_t i = 800u; i < n_bhz; ++i) {
            if (pk_gt == 0u && r_gt[i] > 6.0f) pk_gt = i;
            if (pk_rc == 0u && r_rc[i] > 6.0f) pk_rc = i;
        }
        int delta = (pk_gt > 0u && pk_rc > 0u) ? (int)((int64_t)pk_rc - (int64_t)pk_gt) : 999999;
        printf("%d\t%.6f\n", delta, scar_cosine_similarity_f32_f64(r_gt, r_rc, n_bhz));
        free(gt); free(rc); free(r_gt); free(r_rc);
        return 0;
    }

    if (argc == 5 && strcmp(argv[1], "--whiten") == 0) {
        double psd[2049];
        const size_t det_n = 131072u;
        float* rec2d = (float*)malloc(det_n * sizeof(float));
        double* rec1d = (double*)malloc(det_n * sizeof(double));
        float* w_rec = (float*)malloc(det_n * sizeof(float));
        if (read_bin(argv[2], psd, sizeof(psd)) != 0 ||
            read_bin(argv[3], rec2d, det_n * sizeof(float)) != 0) return 2;
        for (uint32_t t = 0u; t < 512u; ++t)
            for (uint32_t d = 0u; d < 256u; ++d) rec1d[(size_t)t * 256u + d] = (double)rec2d[(size_t)d * 512u + t];
        scar_dsp_ligo_whiten_bandpass_f64(rec1d, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_rec);
        write_bin(argv[4], w_rec, det_n * sizeof(float));
        free(rec2d); free(rec1d); free(w_rec);
        return 0;
    }

    if (argc == 4 && strcmp(argv[1], "--stalta") == 0) {
        const size_t n = 71680u;
        float* x = (float*)malloc(n * sizeof(float));
        float* r = (float*)malloc(n * sizeof(float));
        if (read_bin(argv[2], x, n * sizeof(float)) != 0) return 2;
        scar_dsp_stalta_f32(x, n, 80u, 800u, r);
        write_bin(argv[3], r, n * sizeof(float));
        free(x); free(r);
        return 0;
    }

    if (argc < 3) {
        fprintf(stderr, "Usage: %s <data_dir> <out_dir>\n", argv[0]);
        return 1;
    }
    const char* ddir = argv[1];
    const char* odir = argv[2];
    char tdir[1024], fdir[1024], p[1024], tp[1024];
    snprintf(tdir, sizeof(tdir), "%s/tensors", odir);
    snprintf(fdir, sizeof(fdir), "%s/fig_dumps", odir);
    mkdir_p(odir);
    mkdir_p(tdir);
    mkdir_p(fdir);

    /* Open output TSVs */
    snprintf(p, sizeof(p), "%s/native_v3_results.tsv", odir);
    FILE* fv3 = fopen(p, "w");
    snprintf(p, sizeof(p), "%s/native_v2_results.tsv", odir);
    FILE* fv2 = fopen(p, "w");
    snprintf(p, sizeof(p), "%s/raw_nan_native.tsv", odir);
    FILE* fnan = fopen(p, "w");
    snprintf(p, sizeof(p), "%s/ablation_c11.tsv", odir);
    FILE* fabl = fopen(p, "w");
    snprintf(p, sizeof(p), "%s/timing_stats.tsv", odir);
    FILE* ftim = fopen(p, "w");
    snprintf(p, sizeof(p), "%s/scache_results.tsv", odir);
    FILE* fsc = fopen(p, "w");
    if (!fv3 || !fv2 || !fnan || !fabl || !ftim || !fsc) return 1;

    const char* mhdr = "dataset\ttier\traw_bytes\tcomp_bytes\tratio_x\tbpp\trmse\tfin_rmse\tlinf\ttop32_peak\tzero_bleed\tenc_mbs\tdec_mbs\textra_cos\tbs_ceil_cos\n";
    fputs(mhdr, fv3);
    fputs(mhdr, fv2);
    fputs("dataset\tmode\traw_bytes\tcomp_bytes\tratio_x\tnan_kept\tnan_total\tfin_rmse\n", fnan);
    fputs("dataset\tstep\tratio_x\trmse\ttop32_peak\tzero_bleed\tenc_ms\tdec_ms\n", fabl);
    fputs("benchmark\tunit\twarmups\trepeats\tmedian\tiqr\tmin\tmax\tnote\n", ftim);
    fputs("task\tn_eval\tscache_cos\tfd_cos\tproto_cos\tscache_persist_b\tscache_total_b\tdelta_bytes\tfd_bytes\tproto_bytes\n", fsc);

    ScarPhysicsTensorF32 t = {0}, tn = {0}, msk = {0};
    MetricRow m, mvq, me8;

    /* ==================== BLOCK A: MODERN ERA v3 ==================== */
    printf("[1/6] Running Modern Era v3 (9 archives, 8 compression datasets)...\n");

    /* A1. JWST MIRI F1000W 2D */
    snprintf(p, sizeof(p), "%s/jwst_miri_f1000w_i2d.fits", ddir);
    if (scar_io_load_fits_f32(p, 0, &tn) == 0) {
        snprintf(tp, sizeof(tp), "%s/jwst_miri_2d_raw_nan.f32", tdir);
        write_bin(tp, tn.data, tn.numel * sizeof(float));
        eval_raw_nan_2d(fnan, "jwst_miri_2d_raw_nan", tn.data, (uint32_t)tn.shape[0], (uint32_t)tn.shape[1], 8u);
        scar_physics_tensor_free(&tn);
    }
    if (scar_io_load_fits_f32(p, 1, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/jwst_miri_2d.f32", tdir);
        write_bin(tp, t.data, t.numel * sizeof(float));
        float* rec_f = (float*)malloc(t.numel * sizeof(float));
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, rec_f);
        print_metric_row(fv3, "jwst_miri_2d", "vq4", &m);
        snprintf(tp, sizeof(tp), "%s/jwst_2d_scar_vq4.f32", fdir);
        write_bin(tp, rec_f, t.numel * sizeof(float));
        free(rec_f);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_GOSSET_E8, 16u, 512u, 0.0, &m, NULL);
        print_metric_row(fv3, "jwst_miri_2d", "e8", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 5.0, &m, NULL);
        print_metric_row(fv3, "jwst_miri_2d", "linf_5.0", &m);
        scar_physics_tensor_free(&t);
    }

    /* A2. JWST MIRI MRS 3D IFU (k=12 Table 1 + k=18 bench-all) */
    snprintf(p, sizeof(p), "%s/jwst_miri_mrs_ch4_s3d.fits", ddir);
    if (scar_io_load_fits_f32(p, 0, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/jwst_miri_3d_raw_nan.f32", tdir);
        write_bin(tp, t.data, t.numel * sizeof(float));
        size_t nan_tot = 0u;
        uint8_t* fov = (uint8_t*)calloc(t.numel, 1u);
        for (size_t i = 0u; i < t.numel; ++i) {
            if (scar_isfinite_f32(t.data[i])) fov[i] = 1u;
            else { t.data[i] = 0.0f; ++nan_tot; }
        }
        snprintf(tp, sizeof(tp), "%s/jwst_miri_3d.f32", tdir); write_bin(tp, t.data, t.numel * sizeof(float));
        snprintf(tp, sizeof(tp), "%s/jwst_miri_3d_fov.u8", tdir); write_bin(tp, fov, t.numel);
        run_nd3d_tier(t.data, t.shape, t.numel, 12u, SCAR_SCI2D_CODEC_D4_VQ4, 2048u, 0.0, NULL, 0u, fov, &m, NULL);
        print_metric_row(fv3, "jwst_miri_3d", "vq4", &m);
        run_nd3d_tier(t.data, t.shape, t.numel, 18u, SCAR_SCI2D_CODEC_D4_VQ4, 2048u, 0.0, NULL, 0u, fov, &m, NULL);
        print_metric_row(fv3, "jwst_miri_3d", "vq4_k18", &m);
        fprintf(fnan, "jwst_miri_3d_raw_nan\tnd3d_k18_ext_fov\t%zu\t%zu\t%.4f\t0\t%zu\t%.6g\n",
                m.raw_bytes, m.comp_bytes, m.ratio_x, nan_tot, m.fin_rmse);
        free(fov);
        scar_physics_tensor_free(&t);
    }

    /* A3. SRG/eROSITA DR1 2D */
    snprintf(p, sizeof(p), "%s/erosita_dr1_ovii_tm8_ratesmap.fits", ddir);
    if (scar_io_load_fits_f32(p, 0, &tn) == 0) {
        snprintf(tp, sizeof(tp), "%s/erosita_dr1_2d_raw_nan.f32", tdir);
        write_bin(tp, tn.data, tn.numel * sizeof(float));
        eval_raw_nan_2d(fnan, "erosita_dr1_2d_raw_nan", tn.data, (uint32_t)tn.shape[0], (uint32_t)tn.shape[1], 12u);
        scar_physics_tensor_free(&tn);
    }
    if (scar_io_load_fits_f32(p, 1, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/erosita_dr1_2d.f32", tdir);
        write_bin(tp, t.data, t.numel * sizeof(float));
        float* rec_f = (float*)malloc(t.numel * sizeof(float));
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, rec_f);
        print_metric_row(fv3, "erosita_dr1_2d", "vq4", &m);
        snprintf(tp, sizeof(tp), "%s/erosita_2d_scar_vq4.f32", fdir);
        write_bin(tp, rec_f, t.numel * sizeof(float));
        free(rec_f);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_GOSSET_E8, 16u, 512u, 0.0, &m, NULL);
        print_metric_row(fv3, "erosita_dr1_2d", "e8", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.05, &m, NULL);
        print_metric_row(fv3, "erosita_dr1_2d", "linf_0.05", &m);
        scar_physics_tensor_free(&t);
    }

    /* A4. NOAA OISST v2.1 3D */
    snprintf(p, sizeof(p), "%s/noaa_oisst_v21_ltm_1991_2020.nc", ddir);
    snprintf(tp, sizeof(tp), "%s/noaa_oisst_v21_lsmask.nc", ddir);
    if (scar_io_load_netcdf3_var_f32(p, "sst", 1, &t) == 0 &&
        scar_io_load_netcdf3_var_f32(tp, "lsmask", 1, &msk) == 0) {
        size_t m_sp = (size_t)t.shape[1] * (size_t)t.shape[2];
        for (size_t tt = 0u; tt < (size_t)t.shape[0]; ++tt)
            for (size_t mm = 0u; mm < m_sp; ++mm)
                if (!(msk.data[mm] > 0.5f)) t.data[tt * m_sp + mm] = 0.0f;
        snprintf(tp, sizeof(tp), "%s/noaa_v21_3d.f32", tdir); write_bin(tp, t.data, t.numel * sizeof(float));
        snprintf(tp, sizeof(tp), "%s/noaa_v21_lsmask.f32", tdir); write_bin(tp, msk.data, m_sp * sizeof(float));
        float* rec_f = (float*)malloc(t.numel * sizeof(float));
        run_nd3d_tier(t.data, t.shape, t.numel, 6u, SCAR_SCI2D_CODEC_D4_VQ4, 1024u, 0.0, msk.data, m_sp, NULL, &m, rec_f);
        print_metric_row(fv3, "noaa_v21_3d", "vq4", &m);
        snprintf(tp, sizeof(tp), "%s/noaa_v21_3d_scar.f32", fdir); write_bin(tp, rec_f, t.numel * sizeof(float));
        free(rec_f);
        run_nd3d_tier(t.data, t.shape, t.numel, 6u, SCAR_SCI2D_CODEC_D4_VQ4, 1024u, 0.50, msk.data, m_sp, NULL, &m, NULL);
        print_metric_row(fv3, "noaa_v21_3d", "linf_0.50", &m);
        scar_physics_tensor_free(&t);
        scar_physics_tensor_free(&msk);
    }

    /* A5. EarthScope Noto 2024 40Hz */
    snprintf(p, sizeof(p), "%s/earthscope_majo_noto_2024_bh3.geocsv", ddir);
    if (scar_io_load_geocsv_3axis_f32(p, 71680u, 2000u, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/noto_2024_2d.f32", tdir); write_bin(tp, t.data, 336u * 640u * sizeof(float));
        snprintf(tp, sizeof(tp), "%s/noto_2024_bhz.f32", tdir); write_bin(tp, t.data, 71680u * sizeof(float));
        run_sci2d_tier(t.data, 336u, 640u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, NULL);
        print_metric_row(fv3, "noto_2024_2d", "vq4", &m);
        run_sci2d_tier(t.data, 336u, 640u, SCAR_SCI2D_CODEC_GOSSET_E8, 16u, 512u, 0.0, &m, NULL);
        print_metric_row(fv3, "noto_2024_2d", "e8", &m);
        run_sci2d_tier(t.data, 336u, 640u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 100000.0, &m, NULL);
        print_metric_row(fv3, "noto_2024_2d", "linf_100k", &m);

        float* bhz_rec = (float*)malloc(71680u * sizeof(float));
        float* r_gt = (float*)malloc(71680u * sizeof(float));
        float* r_sc = (float*)malloc(71680u * sizeof(float));
        run_sci2d_tier(t.data, 112u, 640u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, bhz_rec);
        scar_dsp_stalta_f32(t.data, 71680u, 80u, 800u, r_gt);
        scar_dsp_stalta_f32(bhz_rec, 71680u, 80u, 800u, r_sc);
        size_t pg = 0u, pr = 0u;
        for (size_t i = 800u; i < 71680u; ++i) {
            if (pg == 0u && r_gt[i] > 6.0f) pg = i;
            if (pr == 0u && r_sc[i] > 6.0f) pr = i;
        }
        m.extra_cos = scar_cosine_similarity_f32_f64(r_gt, r_sc, 71680u);
        m.bs_ceil_cos = (double)((int64_t)pr - (int64_t)pg); /* trigger delta stored in col 15 */
        print_metric_row(fv3, "noto_2024_bhz", "vq4", &m);
        snprintf(tp, sizeof(tp), "%s/noto_stalta_gt.f32", fdir); write_bin(tp, r_gt, 71680u * sizeof(float));
        snprintf(tp, sizeof(tp), "%s/noto_stalta_scar.f32", fdir); write_bin(tp, r_sc, 71680u * sizeof(float));
        free(bhz_rec); free(r_gt); free(r_sc);
        scar_physics_tensor_free(&t);
    }

    /* A6. LIGO Modern v3 (1.0s shared window, 512 spikes -> identical across Table 1, Fig 3c, Fig 3d!) */
    snprintf(p, sizeof(p), "%s/ligo_gw230529_o4a_l1_4khz_32s.txt.gz", ddir);
    if (run_ligo_event(p, 160.0, 350.0, 20.0, 15.2, 16.2, 512u, tdir, fdir, "gw230529_l1", &mvq, &me8, NULL) == 0) {
        print_metric_row(fv3, "gw230529_l1", "vq4", &mvq);
        print_metric_row(fv3, "gw230529_l1", "e8", &me8);
    }
    snprintf(p, sizeof(p), "%s/ligo_gw200129_gwtc3_h1_4khz_32s.txt.gz", ddir);
    if (run_ligo_event(p, 110.0, 225.0, 0.0, 14.9, 15.9, 512u, tdir, NULL, "gw200129_h1", &mvq, &me8, NULL) == 0) {
        print_metric_row(fv3, "gw200129_h1", "vq4", &mvq);
        print_metric_row(fv3, "gw200129_h1", "e8", &me8);
    }
    snprintf(p, sizeof(p), "%s/ligo_gw200129_gwtc3_l1_4khz_32s.txt.gz", ddir);
    if (run_ligo_event(p, 110.0, 225.0, 0.0, 14.9, 15.9, 512u, tdir, fdir, "gw200129_l1", &mvq, &me8, NULL) == 0) {
        print_metric_row(fv3, "gw200129_l1", "vq4", &mvq);
        print_metric_row(fv3, "gw200129_l1", "e8", &me8);
    }

    /* A7. LIGO O4a GW230529 L1 Float64 via SZR6 v2 */
    {
        double* f64 = NULL;
        size_t fn = 0u;
        snprintf(p, sizeof(p), "%s/ligo_gw230529_o4a_l1_4khz_32s.txt.gz", ddir);
        if (scar_io_load_ligo_gz_f64(p, &f64, &fn) == 0 && fn >= 131072u) {
            uint64_t sh2[2] = {256ULL, 512ULL};
            double* rec64 = (double*)malloc(131072u * sizeof(double));
            ScarStrideView sv_in, sv_out;
            scar_stride_view_init_contiguous(&sv_in, f64, sh2, 2u, SCAR_ZARR_DTYPE_F64, 0);
            scar_stride_view_init_contiguous(&sv_out, rec64, sh2, 2u, SCAR_ZARR_DTYPE_F64, 0);
            ScarSci2DConfig zcfg;
            scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
            zcfg.max_scar_rank = 16u;
            zcfg.max_point_spikes = 256u;
            size_t zcap = scar_zarr3_nd_max_encoded_bytes(&sv_in, &zcfg);
            uint8_t* zblob = (uint8_t*)scar_aligned_alloc64(zcap);
            size_t zlen = scar_zarr3_nd_encode_strided(&sv_in, &zcfg, 0, NULL, zblob, zcap);
            if (zlen > 0u && scar_zarr3_nd_decode_strided(zblob, zlen, NULL, &sv_out) == 0) {
                double se = 0.0, gt2 = 0.0;
                for (size_t i = 0u; i < 131072u; ++i) {
                    double d = f64[i] - rec64[i];
                    se += d * d;
                    gt2 += f64[i] * f64[i];
                }
                memset(&m, 0, sizeof(m));
                m.raw_bytes = 131072u * sizeof(double);
                m.comp_bytes = zlen;
                m.ratio_x = (double)m.raw_bytes / (double)zlen;
                m.bpp = 64.0 / m.ratio_x;
                m.rmse = sqrt(se / 131072.0);
                m.fin_rmse = sqrt(se / fmax(gt2, 1e-300)); /* rel_rmse stored in fin_rmse */
                print_metric_row(fv3, "gw230529_l1_f64", "szr6_vq4", &m);
            }
            free(zblob); free(rec64); free(f64);
        }
    }

    /* ==================== BLOCK B: LEGACY v2 (SINGLE-COMMIT RE-RUN!) ==================== */
    printf("[2/6] Running Legacy v2 (16 archives, 8 compression datasets, post-db50019)...\n");

    /* B1. Spitzer */
    snprintf(p, sizeof(p), "%s/spitzer_irac.fits", ddir);
    if (scar_io_load_fits_f32(p, 0, &tn) == 0) {
        snprintf(tp, sizeof(tp), "%s/spitzer_raw_nan.f32", tdir); write_bin(tp, tn.data, tn.numel * sizeof(float));
        eval_raw_nan_2d(fnan, "spitzer_raw_nan", tn.data, (uint32_t)tn.shape[0], (uint32_t)tn.shape[1], 12u);
        scar_physics_tensor_free(&tn);
    }
    if (scar_io_load_fits_f32(p, 1, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/spitzer_2d.f32", tdir); write_bin(tp, t.data, t.numel * sizeof(float));
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, NULL);
        print_metric_row(fv2, "spitzer_2d", "vq4", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_GOSSET_E8, 8u, 256u, 0.0, &m, NULL);
        print_metric_row(fv2, "spitzer_2d", "e8", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 12.0, &m, NULL);
        print_metric_row(fv2, "spitzer_2d", "linf_12.0", &m);
        scar_physics_tensor_free(&t);
    }

    /* B2. Bolocam */
    snprintf(p, sizeof(p), "%s/gc_bolocam_gps.fits", ddir);
    if (scar_io_load_fits_f32(p, 0, &tn) == 0) {
        snprintf(tp, sizeof(tp), "%s/bolocam_raw_nan.f32", tdir); write_bin(tp, tn.data, tn.numel * sizeof(float));
        eval_raw_nan_2d(fnan, "bolocam_raw_nan", tn.data, (uint32_t)tn.shape[0], (uint32_t)tn.shape[1], 8u);
        scar_physics_tensor_free(&tn);
    }
    if (scar_io_load_fits_f32(p, 1, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/bolocam_2d.f32", tdir); write_bin(tp, t.data, t.numel * sizeof(float));
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, NULL);
        print_metric_row(fv2, "bolocam_2d", "vq4", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_GOSSET_E8, 8u, 256u, 0.0, &m, NULL);
        print_metric_row(fv2, "bolocam_2d", "e8", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.05, &m, NULL);
        print_metric_row(fv2, "bolocam_2d", "linf_0.05", &m);
        scar_physics_tensor_free(&t);
    }

    /* B3. ROSAT */
    snprintf(p, sizeof(p), "%s/rosat_allsky_xray.fits", ddir);
    if (scar_io_load_fits_f32(p, 1, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/rosat_2d.f32", tdir); write_bin(tp, t.data, t.numel * sizeof(float));
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 256u, 0.0, &m, NULL);
        print_metric_row(fv2, "rosat_2d", "vq4", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_GOSSET_E8, 12u, 256u, 0.0, &m, NULL);
        print_metric_row(fv2, "rosat_2d", "e8", &m);
        run_sci2d_tier(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], SCAR_SCI2D_CODEC_D4_VQ4, 16u, 256u, 25.0, &m, NULL);
        print_metric_row(fv2, "rosat_2d", "linf_25.0", &m);
        scar_physics_tensor_free(&t);
    }

    /* B4. FCRAO 3D CO */
    snprintf(p, sizeof(p), "%s/l1448_13co.fits", ddir);
    if (scar_io_load_fits_f32(p, 1, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/fcrao_3d.f32", tdir); write_bin(tp, t.data, t.numel * sizeof(float));
        run_nd3d_tier(t.data, t.shape, t.numel, 18u, SCAR_SCI2D_CODEC_D4_VQ4, 2048u, 0.0, NULL, 0u, NULL, &m, NULL);
        print_metric_row(fv2, "fcrao_3d", "vq4", &m);
        run_nd3d_tier(t.data, t.shape, t.numel, 18u, SCAR_SCI2D_CODEC_GOSSET_E8, 1024u, 0.0, NULL, 0u, NULL, &m, NULL);
        print_metric_row(fv2, "fcrao_3d", "e8", &m);
        run_nd3d_tier(t.data, t.shape, t.numel, 18u, SCAR_SCI2D_CODEC_D4_VQ4, 2048u, 0.50, NULL, 0u, NULL, &m, NULL);
        print_metric_row(fv2, "fcrao_3d", "linf_0.50", &m);
        scar_physics_tensor_free(&t);
    }

    /* B5. NOAA OISST v2 3D */
    snprintf(p, sizeof(p), "%s/noaa_oisst_v2_ltm.nc", ddir);
    snprintf(tp, sizeof(tp), "%s/noaa_oisst_v2_lsmask.nc", ddir);
    if (scar_io_load_netcdf3_var_f32(p, "sst", 1, &t) == 0 &&
        scar_io_load_netcdf3_var_f32(tp, "mask", 1, &msk) == 0) {
        size_t m_sp = (size_t)t.shape[1] * (size_t)t.shape[2];
        for (size_t tt = 0u; tt < (size_t)t.shape[0]; ++tt)
            for (size_t mm = 0u; mm < m_sp; ++mm)
                if (!(msk.data[mm] > 0.5f)) t.data[tt * m_sp + mm] = 0.0f;
        snprintf(tp, sizeof(tp), "%s/noaa_v2_3d.f32", tdir); write_bin(tp, t.data, t.numel * sizeof(float));
        snprintf(tp, sizeof(tp), "%s/noaa_v2_lsmask.f32", tdir); write_bin(tp, msk.data, m_sp * sizeof(float));
        run_nd3d_tier(t.data, t.shape, t.numel, 6u, SCAR_SCI2D_CODEC_D4_VQ4, 256u, 0.0, msk.data, m_sp, NULL, &m, NULL);
        print_metric_row(fv2, "noaa_v2_3d", "vq4", &m);
        run_nd3d_tier(t.data, t.shape, t.numel, 6u, SCAR_SCI2D_CODEC_GOSSET_E8, 256u, 0.0, msk.data, m_sp, NULL, &m, NULL);
        print_metric_row(fv2, "noaa_v2_3d", "e8", &m);
        run_nd3d_tier(t.data, t.shape, t.numel, 6u, SCAR_SCI2D_CODEC_D4_VQ4, 256u, 0.50, msk.data, m_sp, NULL, &m, NULL);
        print_metric_row(fv2, "noaa_v2_3d", "linf_0.50", &m);
        scar_physics_tensor_free(&t);
        scar_physics_tensor_free(&msk);
    }

    /* B6. IRIS Tohoku 2011 */
    snprintf(p, sizeof(p), "%s/iris_anmo_tohoku_2011_bh3.geocsv", ddir);
    if (scar_io_load_geocsv_3axis_f32(p, 71680u, 10000u, &t) == 0) {
        snprintf(tp, sizeof(tp), "%s/tohoku_2d.f32", tdir); write_bin(tp, t.data, 336u * 640u * sizeof(float));
        run_sci2d_tier(t.data, 336u, 640u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, NULL);
        print_metric_row(fv2, "tohoku_2d", "vq4", &m);
        run_sci2d_tier(t.data, 336u, 640u, SCAR_SCI2D_CODEC_GOSSET_E8, 12u, 256u, 0.0, &m, NULL);
        print_metric_row(fv2, "tohoku_2d", "e8", &m);
        run_sci2d_tier(t.data, 336u, 640u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 5000.0, &m, NULL);
        print_metric_row(fv2, "tohoku_2d", "linf_5000", &m);
        scar_physics_tensor_free(&t);
    }

    /* B7. MIT-BIH 119 Holter ECG */
    {
        ScarWfdbRecord mit = {0};
        char p1[1024], p2[1024], p3[1024];
        snprintf(p1, sizeof(p1), "%s/mitbih_119.hea", ddir);
        snprintf(p2, sizeof(p2), "%s/mitbih_119.dat", ddir);
        snprintf(p3, sizeof(p3), "%s/mitbih_119.atr", ddir);
        if (scar_io_load_wfdb212(p1, p2, p3, &mit) == 0) {
            const size_t n_ecg = 1015u * 640u;
            float* ecg = (float*)malloc(2u * n_ecg * sizeof(float));
            memcpy(ecg, mit.mlii, n_ecg * sizeof(float));
            memcpy(ecg + n_ecg, mit.v1, n_ecg * sizeof(float));
            snprintf(tp, sizeof(tp), "%s/mitbih_2d.f32", tdir); write_bin(tp, ecg, 2u * n_ecg * sizeof(float));
            run_sci2d_tier(ecg, 2030u, 640u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.0, &m, NULL);
            print_metric_row(fv2, "mitbih_2d", "vq4", &m);
            run_sci2d_tier(ecg, 2030u, 640u, SCAR_SCI2D_CODEC_GOSSET_E8, 12u, 256u, 0.0, &m, NULL);
            print_metric_row(fv2, "mitbih_2d", "e8", &m);
            run_sci2d_tier(ecg, 2030u, 640u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u, 0.050, &m, NULL);
            print_metric_row(fv2, "mitbih_2d", "linf_0.050", &m);
            free(ecg);
            scar_wfdb_record_free(&mit);
        }
    }

    /* B8. LIGO GW150914 H1 & L1 */
    {
        double raw_cos_h1 = 0.0, raw_cos_l1 = 0.0;
        snprintf(p, sizeof(p), "%s/ligo_gw150914_h1_4khz_32s.txt.gz", ddir);
        if (run_ligo_event(p, 110.0, 225.0, 0.0, 15.25, 15.46, 256u, tdir, NULL, "gw150914_h1", &mvq, &me8, &raw_cos_h1) == 0) {
            print_metric_row(fv2, "gw150914_h1", "vq4", &mvq);
            print_metric_row(fv2, "gw150914_h1", "e8", &me8);
            MetricRow mr = mvq; mr.extra_cos = raw_cos_h1;
            print_metric_row(fv2, "gw150914_h1", "raw_vq4", &mr);
            /* Classic v2 strict L_inf on cleaned GW150914 H1 */
            float* cln_h1 = (float*)malloc(256u * 512u * sizeof(float));
            snprintf(tp, sizeof(tp), "%s/gw150914_h1_clean_2d.f32", tdir);
            if (cln_h1 && read_bin(tp, cln_h1, 256u * 512u * sizeof(float)) == 0) {
                run_sci2d_tier(cln_h1, 256u, 512u, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 256u, 1e-20, &m, NULL);
                print_metric_row(fv2, "gw150914_h1", "linf_1e-20", &m);
            }
            free(cln_h1);
        }
        snprintf(p, sizeof(p), "%s/ligo_gw150914_l1_4khz_32s.txt.gz", ddir);
        if (run_ligo_event(p, 110.0, 225.0, 0.0, 15.25, 15.46, 256u, tdir, NULL, "gw150914_l1", &mvq, &me8, &raw_cos_l1) == 0) {
            print_metric_row(fv2, "gw150914_l1", "vq4", &mvq);
            print_metric_row(fv2, "gw150914_l1", "e8", &me8);
            MetricRow mr = mvq; mr.extra_cos = raw_cos_l1;
            print_metric_row(fv2, "gw150914_l1", "raw_vq4", &mr);
        }
    }

    /* ==================== BLOCK D: REAL C11 ABLATION ==================== */
    printf("[3/6] Running 6-step C11 component ablation on 4 real archives + 18-decade matrix...\n");
    run_ablation_suite(fabl, ddir, tdir);

    /* ==================== BLOCK E: MULTI-RUN TIMINGS ==================== */
    printf("[4/6] Running multi-run warmup+median+IQR timing & GPU benchmarks...\n");
    run_timing_suite(ftim, ddir, odir);

    /* ==================== BLOCK F: TRANSPARENT SCACHE ==================== */
    printf("[5/6] Running transparent O(1) SCache vs FD vs Surprise-Gated Prototype...\n");
    run_scache_suite(fsc, ddir);

    fclose(fv3); fclose(fv2); fclose(fnan); fclose(fabl); fclose(ftim); fclose(fsc);
    printf("[6/6] Complete! All native Paper 1 TSVs & dumps written to %s\n", odir);
    return 0;
}

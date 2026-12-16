#define _POSIX_C_SOURCE 200809L
/*
 * native/tools/scar_physics_bench.c
 *
 * Sovereign Native C11/SIMD/Metal Physics Lab CLI & SHA-256 Benchmark Runner
 * (Legacy/Outdated v2 Baseline 16 files + Modern Era v3 9 files, live-measured telemetry).
 *
 * Subcommands:
 *   verify-sha256 --data-dir <dir>
 *   bench-all     --data-dir <dir> [--out <audit.txt>] [--stel <audit.stel>]
 *   gather-bench  [--rows 256] [--cols 1024] [--e8 | --vq4] [--iters 20000]
 *   codec-bench   [--rows 1024] [--cols 4096] [--e8 | --vq4] [--iters 5]
 *   rfi-filter    [--n-ant 64] [--jammer-amp 1000]
 *
 * Comparison baselines (FrequentDirectionsSketch64, Nita-Gary Spectral Kurtosis)
 * are strictly isolated inside this benchmark tool and excluded from production
 * libraries (AGENTS.md §1, §2).
 */

#include "scar_cli_args.h"
#include "scar_physics_lab.h"
#include "scar_codec_internal.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* ============================================================================
 * 1. Timing, Strict CLI & Metric Helpers
 * ============================================================================ */

static double clean_f64(double v) {
    return scar_isfinite_f64(v) ? v : 0.0;
}

static int parse_f32_bounded_cli(const char* flag, const char* s, float min_v, float max_v, float* out_v) {
    return scar_cli_parse_f32_bounded("[FAIL]", flag, s, min_v, max_v, out_v);
}

static int fmt_path(char* dst, size_t dst_cap, const char* dir, const char* file) {
    if (dst == NULL || dst_cap == 0u || dir == NULL || file == NULL) return -1;
    int n = snprintf(dst, dst_cap, "%s/%s", dir, file);
    return (n > 0 && (size_t)n < dst_cap) ? 0 : -1;
}

static double calc_rmse_f32(const float* a, const float* b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!scar_isfinite_f32(a[i]) || !scar_isfinite_f32(b[i])) return (double)NAN;
        double d = (double)a[i] - (double)b[i];
        acc += d * d;
    }
    return sqrt(acc / (double)(n > 0u ? n : 1u));
}

static double calc_snr_db_f32(const float* truth, const float* est, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!scar_isfinite_f32(truth[i]) || !scar_isfinite_f32(est[i])) return (double)NAN;
        double t = (double)truth[i];
        double d = t - (double)est[i];
        num += t * t;
        den += d * d;
    }
    return 10.0 * log10(fmax(num, 1e-18) / fmax(den, 1e-24));
}

static double calc_max_abs_err_f32(const float* a, const float* b, size_t n) {
    double mx = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!scar_isfinite_f32(a[i]) || !scar_isfinite_f32(b[i])) return (double)NAN;
        double d = fabs((double)a[i] - (double)b[i]);
        if (!(d <= mx)) mx = d;
    }
    return mx;
}

typedef struct {
    float  abs_val;
    size_t idx;
} PeakItem;

static double calc_top32_peak_err_f32(const float* gt, const float* rec, size_t n) {
    PeakItem top[32];
    size_t k = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (!scar_isfinite_f32(gt[i]) || !scar_isfinite_f32(rec[i])) return (double)NAN;
        float av = fabsf(gt[i]);
        if (k < 32u) {
            top[k].abs_val = av;
            top[k].idx = i;
            ++k;
        } else {
            size_t min_j = 0u;
            for (size_t j = 1u; j < 32u; ++j) {
                if (top[j].abs_val < top[min_j].abs_val) min_j = j;
            }
            if (av > top[min_j].abs_val) {
                top[min_j].abs_val = av;
                top[min_j].idx = i;
            }
        }
    }
    double max_e = 0.0;
    for (size_t j = 0u; j < k; ++j) {
        double e = fabs((double)gt[top[j].idx] - (double)rec[top[j].idx]);
        if (!(e <= max_e)) max_e = e;
    }
    return max_e;
}

/* ============================================================================
 * 2. Isolated Comparison Baselines (NOT part of production libscar_codec!)
 * ============================================================================ */

/* Baseline A: FrequentDirectionsSketch64 (Ghashami et al. 2016) */
typedef struct {
    uint32_t d;
    uint32_t ell;
    uint32_t ptr;
    double*  buf; /* [2*ell, d] */
} BenchFrequentDirections;

static int fd_init(BenchFrequentDirections* fd, uint32_t d, uint32_t ell) {
    if (fd == NULL || d == 0u) return -1;
    memset(fd, 0, sizeof(*fd));
    fd->d = d;
    fd->ell = (ell < d) ? ell : (d > 1u ? (d - 1u) : 1u);
    if (fd->ell == 0u) fd->ell = 1u;
    fd->ptr = 0u;
    fd->buf = (double*)calloc((size_t)(2u * fd->ell) * (size_t)d, sizeof(double));
    return (fd->buf != NULL) ? 0 : -1;
}

static void fd_free(BenchFrequentDirections* fd) {
    if (fd == NULL) return;
    free(fd->buf);
    memset(fd, 0, sizeof(*fd));
}

static int fd_compress(BenchFrequentDirections* fd) {
    uint32_t rows = 2u * fd->ell;
    uint32_t d = fd->d;
    double* gram = (double*)calloc((size_t)d * (size_t)d, sizeof(double));
    double* v_mat = (double*)calloc((size_t)d * (size_t)d, sizeof(double));
    double* eig = (double*)calloc((size_t)d, sizeof(double));
    if (!gram || !v_mat || !eig) { free(gram); free(v_mat); free(eig); return -1; }

    for (uint32_t i = 0u; i < d; ++i) {
        for (uint32_t j = i; j < d; ++j) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < fd->ptr; ++r) {
                acc += fd->buf[(size_t)r * d + i] * fd->buf[(size_t)r * d + j];
            }
            gram[(size_t)i * d + j] = acc;
            gram[(size_t)j * d + i] = acc;
        }
    }
    scar_jacobi_svd_tall_f64((int)d, (int)d, gram, v_mat, eig, NULL);
    double delta = (fd->ell < d) ? fmax(eig[fd->ell], 0.0) : 0.0;
    uint32_t k = (fd->ell < d) ? fd->ell : d;
    memset(fd->buf, 0, (size_t)rows * (size_t)d * sizeof(double));
    for (uint32_t i = 0u; i < k; ++i) {
        double s_shr = sqrt(fmax(eig[i] - delta, 0.0));
        for (uint32_t j = 0u; j < d; ++j) {
            fd->buf[(size_t)i * d + j] = s_shr * v_mat[(size_t)j * d + i];
        }
    }
    fd->ptr = k;
    free(gram); free(v_mat); free(eig);
    return 0;
}

static int fd_ingest(BenchFrequentDirections* fd, const float* x) {
    if (fd == NULL || fd->buf == NULL || x == NULL || fd->ptr >= 2u * fd->ell) return -1;
    for (uint32_t c = 0u; c < fd->d; ++c) {
        fd->buf[(size_t)fd->ptr * fd->d + c] = (double)x[c];
    }
    fd->ptr++;
    if (fd->ptr == 2u * fd->ell) {
        return fd_compress(fd);
    }
    return 0;
}

static int fd_recall_partial(
    BenchFrequentDirections* fd,
    const float* cue,
    const uint8_t* obs_mask,
    float* out_rec
) {
    if (fd == NULL || fd->buf == NULL || cue == NULL || obs_mask == NULL || out_rec == NULL) return -1;
    if (fd->ptr > fd->ell && fd_compress(fd) != 0) {
        memset(out_rec, 0, (size_t)fd->d * sizeof(float));
        return -1;
    }
    uint32_t ell = fd->ell;
    uint32_t d = fd->d;
    double* g = (double*)calloc((size_t)ell * (size_t)ell, sizeof(double));
    double* rhs = (double*)calloc((size_t)ell, sizeof(double));
    if (!g || !rhs) {
        free(g);
        free(rhs);
        memset(out_rec, 0, (size_t)d * sizeof(float));
        return -1;
    }

    for (uint32_t i = 0u; i < ell; ++i) {
        double r_i = 0.0;
        for (uint32_t c = 0u; c < d; ++c) {
            if (obs_mask[c]) r_i += fd->buf[(size_t)i * d + c] * (double)cue[c];
        }
        rhs[i] = r_i;
        for (uint32_t j = 0u; j <= i; ++j) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < d; ++c) {
                if (obs_mask[c]) acc += fd->buf[(size_t)i * d + c] * fd->buf[(size_t)j * d + c];
            }
            g[(size_t)i * ell + j] = acc;
            g[(size_t)j * ell + i] = acc;
        }
        g[(size_t)i * ell + i] += 1e-2;
    }
    /* Canonical FP64 Cholesky solve via libscar_codec */
    if (scar_spd_cholesky_factor_f64(g, ell, 1e-12, 1) != 0 ||
        scar_spd_cholesky_solve_from_L_f64(g, rhs, rhs, ell) != 0) {
        free(g);
        free(rhs);
        memset(out_rec, 0, (size_t)d * sizeof(float));
        return -1;
    }
    for (uint32_t c = 0u; c < d; ++c) {
        if (obs_mask[c]) {
            out_rec[c] = cue[c];
        } else {
            double acc = 0.0;
            for (uint32_t i = 0u; i < ell; ++i) acc += rhs[i] * fd->buf[(size_t)i * d + c];
            out_rec[c] = (float)acc;
        }
    }
    free(g);
    free(rhs);
    return 0;
}

/* Baseline B: Nita-Gary Spectral Kurtosis RFI Zapper (64x64 STFT) */
static int nita_gary_sk_zapper(const float* beam_4096, float* out_4096) {
    if (beam_4096 == NULL || out_4096 == NULL) return -1;
    double spec_re[64][64], spec_im[64][64];
    double s1[64], s2[64];
    memset(s1, 0, sizeof(s1));
    memset(s2, 0, sizeof(s2));
    for (int f = 0; f < 64; ++f) {
        for (int j = 0; j < 64; ++j) {
            spec_re[f][j] = (double)beam_4096[f * 64 + j];
            spec_im[f][j] = 0.0;
        }
        if (scar_dsp_fft_radix2_f64(spec_re[f], spec_im[f], 64u, 0) != 0) return -1;
        for (int k = 0; k < 64; ++k) {
            double pwr = spec_re[f][k] * spec_re[f][k] + spec_im[f][k] * spec_im[f][k];
            s1[k] += pwr;
            s2[k] += pwr * pwr;
        }
    }
    int zap[64];
    for (int k = 0; k < 64; ++k) {
        double sk = (65.0 / 63.0) * (64.0 * (s2[k] / fmax(s1[k] * s1[k], 1e-30)) - 1.0);
        zap[k] = (sk < 0.5 || sk > 2.0) ? 1 : 0;
    }
    for (int f = 0; f < 64; ++f) {
        for (int k = 0; k < 64; ++k) {
            if (zap[k]) { spec_re[f][k] = 0.0; spec_im[f][k] = 0.0; }
        }
        if (scar_dsp_fft_radix2_f64(spec_re[f], spec_im[f], 64u, 1) != 0) return -1;
        for (int j = 0; j < 64; ++j) out_4096[f * 64 + j] = (float)spec_re[f][j];
    }
    return 0;
}

/* ============================================================================
 * 3. 2D Field Audit Helper (VQ4 + Gosset E8 + O(1) mmap Latency + Optional L_inf)
 * ============================================================================ */

typedef struct {
    size_t raw_bytes;
    size_t vq4_bytes;
    double vq4_comp_x;
    double vq4_rmse;
    double vq4_snr_db;
    double vq4_top32_peak;
    double vq4_mmap_o1_us;
    size_t e8_bytes;
    double e8_comp_x;
    double e8_rmse;
    double e8_snr_db;
    double e8_top32_peak;
    double e8_mmap_o1_us;
    double zero_pixel_max_bleed;
    int    has_linf;
    int    linf_raw_bypass;
    double linf_tol;
    double linf_max_err;
    size_t linf_bytes;
    double linf_comp_x;
} Field2DAuditRes;

static int audit_2d_field(
    const char* tag,
    const float* data,
    uint32_t rows,
    uint32_t cols,
    uint32_t vq4_rank,
    uint32_t vq4_spikes,
    uint32_t e8_rank,
    uint32_t e8_spikes,
    double abs_tol,
    Field2DAuditRes* out
) {
    if (tag == NULL || data == NULL || out == NULL || rows == 0u || cols == 0u) return -1;
    if ((size_t)rows > SIZE_MAX / (size_t)cols) return -1;
    size_t numel = (size_t)rows * (size_t)cols;
    if (numel > SIZE_MAX / sizeof(float)) return -1;

    memset(out, 0, sizeof(*out));
    out->raw_bytes = numel * sizeof(float);

    float* rec = (float*)malloc(numel * sizeof(float));
    if (!rec) return -1;

    char tmp_path[512];
    for (int m = 0; m < 2; ++m) {
        uint32_t mode = (m == 0) ? SCAR_SCI2D_CODEC_D4_VQ4 : SCAR_SCI2D_CODEC_GOSSET_E8;
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, mode);
        cfg.max_scar_rank = (m == 0) ? vq4_rank : e8_rank;
        cfg.max_point_spikes = (m == 0) ? vq4_spikes : e8_spikes;
        cfg.biorthogonal = 1;
        cfg.preserve_exact_zeros = -1;

        size_t cap = scar_sci2d_max_encoded_bytes(rows, cols, &cfg);
        if (cap == 0u) { free(rec); return -1; }
        uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
        if (!blob) { free(rec); return -1; }
        size_t blen = scar_sci2d_encode_to_buf(data, rows, cols, &cfg, NULL, blob, cap);
        if (blen == 0u) { free(blob); free(rec); return -1; }
        size_t dec = scar_sci2d_decode_from_buf(blob, blen, NULL, rec, numel, NULL, NULL);
        if (dec != numel) { free(blob); free(rec); return -1; }

        /* Measure true C11/SIMD O(1) mmap random block read latency (fail-closed) */
        if (scar_fmt_tmp_path(tmp_path, sizeof(tmp_path), "scar_phys_%s_%d_%lu.scar", tag, m, (unsigned long)getpid()) != 0 ||
            scar_sci2d_write_file(tmp_path, data, rows, cols, &cfg) != 0) {
            free(blob);
            free(rec);
            return -1;
        }
        ScarMmapView mv;
        if (scar_mmap_open(tmp_path, 0, &mv) != 0) {
            remove(tmp_path);
            free(blob);
            free(rec);
            return -1;
        }
        ScarBlockViewV6 bv;
        if (scar_block_view_v6_bind((const uint8_t*)mv.base_ptr, mv.byte_len, 1, &bv) != 0 ||
            bv.blocks_per_row == 0u) {
            scar_mmap_close(&mv);
            remove(tmp_path);
            free(blob);
            free(rec);
            return -1;
        }
        uint32_t r_mid = rows / 2u;
        uint32_t cb_mid = (bv.blocks_per_row > 1u) ? (bv.blocks_per_row / 2u) : 0u;
        float blk64[64];
        for (int w = 0; w < 64; ++w) {
            if (scar_v6_read_2d_block_o1(&bv, r_mid, cb_mid, blk64) != 0) {
                scar_mmap_close(&mv);
                remove(tmp_path);
                free(blob);
                free(rec);
                return -1;
            }
        }
        const int iters = 4000;
        double t0 = scar_monotonic_seconds();
        for (int it = 0; it < iters; ++it) {
            if (scar_v6_read_2d_block_o1(&bv, r_mid, cb_mid, blk64) != 0) {
                scar_mmap_close(&mv);
                remove(tmp_path);
                free(blob);
                free(rec);
                return -1;
            }
        }
        double o1_us = ((scar_monotonic_seconds() - t0) / (double)iters) * 1e6;
        scar_mmap_close(&mv);
        remove(tmp_path);

        double max_z_bleed = 0.0;
        for (size_t i = 0u; i < numel; ++i) {
            if (!scar_isfinite_f32(rec[i])) {
                free(blob);
                free(rec);
                return -1;
            }
            if (data[i] == 0.0f) {
                double e = fabs((double)rec[i]);
                if (!(e <= max_z_bleed)) max_z_bleed = e;
            }
        }
        if (!(max_z_bleed <= out->zero_pixel_max_bleed)) out->zero_pixel_max_bleed = max_z_bleed;

        if (m == 0) {
            out->vq4_bytes = blen;
            out->vq4_comp_x = (double)out->raw_bytes / (double)blen;
            out->vq4_rmse = calc_rmse_f32(data, rec, numel);
            out->vq4_snr_db = calc_snr_db_f32(data, rec, numel);
            out->vq4_top32_peak = calc_top32_peak_err_f32(data, rec, numel);
            out->vq4_mmap_o1_us = o1_us;
            if (!scar_isfinite_f64(out->vq4_rmse) || !scar_isfinite_f64(out->vq4_snr_db) ||
                !scar_isfinite_f64(out->vq4_top32_peak)) {
                free(blob);
                free(rec);
                return -1;
            }
        } else {
            out->e8_bytes = blen;
            out->e8_comp_x = (double)out->raw_bytes / (double)blen;
            out->e8_rmse = calc_rmse_f32(data, rec, numel);
            out->e8_snr_db = calc_snr_db_f32(data, rec, numel);
            out->e8_top32_peak = calc_top32_peak_err_f32(data, rec, numel);
            out->e8_mmap_o1_us = o1_us;
            if (!scar_isfinite_f64(out->e8_rmse) || !scar_isfinite_f64(out->e8_snr_db) ||
                !scar_isfinite_f64(out->e8_top32_peak)) {
                free(blob);
                free(rec);
                return -1;
            }
        }
        free(blob);
    }

    if (abs_tol > 0.0) {
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = vq4_rank;
        cfg.abs_tolerance = abs_tol;
        cfg.biorthogonal = 1;
        size_t cap = scar_sci2d_max_encoded_bytes(rows, cols, &cfg);
        if (cap == 0u) { free(rec); return -1; }
        uint8_t* blob = (uint8_t*)scar_aligned_alloc64(cap);
        if (!blob) { free(rec); return -1; }
        size_t blen = scar_sci2d_encode_to_buf(data, rows, cols, &cfg, NULL, blob, cap);
        ScarBlockViewV6 lbv;
        if (blen == 0u ||
            scar_block_view_v6_bind(blob, blen, 1, &lbv) != 0 ||
            scar_sci2d_decode_from_buf(blob, blen, NULL, rec, numel, NULL, NULL) != numel) {
            free(blob);
            free(rec);
            return -1;
        }
        out->has_linf = 1;
        out->linf_raw_bypass = ((lbv.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) ? 1 : 0;
        out->linf_tol = abs_tol;
        out->linf_max_err = calc_max_abs_err_f32(data, rec, numel);
        out->linf_bytes = blen;
        out->linf_comp_x = (double)out->raw_bytes / (double)blen;
        free(blob);
        if (!out->has_linf || !scar_isfinite_f64(out->linf_max_err) ||
            !(out->linf_max_err <= abs_tol * (1.0 + 1e-4) + 1e-6)) {
            free(rec);
            return -1;
        }
    }

    free(rec);
    return 0;
}

/* ============================================================================
 * 3b. Additional Sovereign Helpers for Full 8-Solution Physics Lab Coverage
 *     (Solutions 1..8: .scar v6 1D / SC2DSCAR v3, ADAPTIVE_D4 + POPCNT_NANMASK,
 *      Apple Metal Zero-Copy Gather/Proj without CPU parity requirement,
 *      SCARNDv1 O(k_spec) strip, SZR6 v2 14-dtype F64/C64/I64/strided,
 *      MIT-BIH 444 PVCs + .uscar v2 RRR + GDPR 0x00, LIGO L1 + Branch C Blind OSP,
 *      Tohoku STA/LTA + Burgers 2D Shock + 50k Black-Box Telemetry)
 * ============================================================================ */

/* Shared DRY helper: Load & validate a 2D FITS tensor (bounds + non-empty + 32-bit dims) */
static int bench_load_fits_2d_checked(
    const char* data_dir,
    const char* filename,
    int nan_to_zero,
    ScarPhysicsTensorF32* out_t
) {
    if (data_dir == NULL || filename == NULL || out_t == NULL) return -1;
    memset(out_t, 0, sizeof(*out_t));
    char pbuf[1024];
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, filename) != 0 ||
        scar_io_load_fits_f32(pbuf, nan_to_zero, out_t) != 0 ||
        out_t->ndim != 2u || out_t->numel == 0u ||
        out_t->shape[0] == 0u || out_t->shape[1] == 0u ||
        out_t->shape[0] > UINT32_MAX || out_t->shape[1] > UINT32_MAX ||
        out_t->numel > SIZE_MAX / sizeof(float)) {
        scar_physics_tensor_free(out_t);
        return -1;
    }
    return 0;
}

/* Shared DRY helper: Load 2D FITS + run full SC2DSCAR v2 audit (VQ4, E8, O(1) mmap, optional L_inf) */
static int bench_audit_2d_fits(
    const char* data_dir,
    const char* filename,
    const char* tag,
    uint32_t vq4_rank,
    uint32_t vq4_spikes,
    uint32_t e8_rank,
    uint32_t e8_spikes,
    double abs_tol,
    uint64_t out_shape[2],
    Field2DAuditRes* out_res
) {
    if (out_shape == NULL || out_res == NULL) return -1;
    ScarPhysicsTensorF32 t = {0};
    if (bench_load_fits_2d_checked(data_dir, filename, 1, &t) != 0) return -1;
    out_shape[0] = t.shape[0];
    out_shape[1] = t.shape[1];
    int rc = audit_2d_field(tag, t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1],
                            vq4_rank, vq4_spikes, e8_rank, e8_spikes, abs_tol, out_res);
    scar_physics_tensor_free(&t);
    return rc;
}

/* Shared DRY helper: Load 3-axis GeoCSV [336 x 640] + run SC2DSCAR v2 audit */
static int bench_audit_geocsv_3axis(
    const char* data_dir,
    const char* filename,
    const char* tag,
    uint32_t baseline_samples,
    double abs_tol,
    Field2DAuditRes* out_res
) {
    if (data_dir == NULL || filename == NULL || tag == NULL || out_res == NULL) return -1;
    char pbuf[1024];
    ScarPhysicsTensorF32 seis = {0};
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, filename) != 0 ||
        scar_io_load_geocsv_3axis_f32(pbuf, 71680u, baseline_samples, &seis) != 0 ||
        seis.numel < 336u * 640u) {
        scar_physics_tensor_free(&seis);
        return -1;
    }
    int rc = audit_2d_field(tag, seis.data, 336u, 640u, 16u, 512u, 12u, 256u, abs_tol, out_res);
    scar_physics_tensor_free(&seis);
    return rc;
}

typedef struct {
    double v6_1d_vq4_x;
    double v6_1d_e8_x;
    double v3_het_x;
    double v3_het_row0_rel_rmse;
    double v3_spitzer_x;
    double v3_spitzer_rmse;
} Sol1CoreRes;

static int bench_sol1_core_v6_v3(const char* data_dir, Sol1CoreRes* out) {
    memset(out, 0, sizeof(*out));
    char pbuf[1024];

    /* 1a. .scar v6 1D on IRIS Tohoku BHZ (65,536 samples) */
    {
        ScarPhysicsTensorF32 seis = {0};
        if (fmt_path(pbuf, sizeof(pbuf), data_dir, "iris_anmo_tohoku_2011_bh3.geocsv") != 0 ||
            scar_io_load_geocsv_3axis_f32(pbuf, 71680u, 10000u, &seis) != 0 ||
            seis.numel < 65536u) {
            scar_physics_tensor_free(&seis);
            return -1;
        }
        const size_t n1d = 65536u;
        size_t cap1d = scar_v6_max_encoded_bytes(n1d);
        uint8_t* b1d = (cap1d > 0u) ? (uint8_t*)scar_aligned_alloc64(cap1d) : NULL;
        float* rec1d = (float*)malloc(n1d * sizeof(float));
        if (!rec1d || !b1d) {
            free(b1d);
            free(rec1d);
            scar_physics_tensor_free(&seis);
            return -1;
        }
        size_t len_vq4 = scar_v6_encode_f32_to_buf(seis.data, n1d, 0, 1.0f, b1d, cap1d);
        if (len_vq4 == 0u || scar_v6_decode_f32_from_buf(b1d, len_vq4, rec1d, n1d) != n1d) {
            free(b1d); free(rec1d); scar_physics_tensor_free(&seis);
            return -1;
        }
        out->v6_1d_vq4_x = (double)(n1d * sizeof(float)) / (double)len_vq4;

        size_t len_e8 = scar_v6_encode_f32_to_buf(seis.data, n1d, 1, 1.0f, b1d, cap1d);
        if (len_e8 == 0u || scar_v6_decode_f32_from_buf(b1d, len_e8, rec1d, n1d) != n1d) {
            free(b1d); free(rec1d); scar_physics_tensor_free(&seis);
            return -1;
        }
        out->v6_1d_e8_x = (double)(n1d * sizeof(float)) / (double)len_e8;
        free(b1d);
        free(rec1d);
        scar_physics_tensor_free(&seis);
    }

    /* 1b. SC2DSCAR v3 Core Bilateral Ruiz FP64 + ScarScratchArena (0-malloc) on [32x77] 18-decade rows */
    {
        const uint32_t R = 32u, C = 77u;
        const size_t n = (size_t)R * (size_t)C;
        float* het = (float*)calloc(n, sizeof(float));
        float* rec = (float*)calloc(n, sizeof(float));
        size_t cap = scar_v6_max_encoded_2d_bytes(R, C, 8u);
        size_t scr = scar_v6_2d_scratch_bytes(R, C, 8u);
        uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
        ScarScratchArena arena;
        memset(&arena, 0, sizeof(arena));
        if (!het || !rec || !blob || scr == 0u ||
            scar_arena_init_heap(&arena, scr + 4096u) != 0) {
            free(het); free(rec); free(blob); scar_arena_destroy(&arena);
            return -1;
        }
        for (uint32_t c = 0u; c < C; ++c) {
            double ang = 2.0 * 3.14159265358979323846 * (double)c / (double)C;
            het[c] = (float)(1e-12 * (1.0 + 0.5 * cos(ang)));
            for (uint32_t r = 1u; r < R; ++r) {
                het[(size_t)r * C + c] = (float)(1e6 * (1.0 + 0.3 * sin(ang + 0.2 * (double)r)));
            }
        }
        size_t blen = scar_v6_encode_2d_f32_with_arena(het, R, C, 0, 8u, 1.0f, blob, cap, &arena);
        if (blen == 0u || scar_v6_decode_f32_with_arena(blob, blen, rec, n, &arena) != n) {
            free(het); free(rec); free(blob); scar_arena_destroy(&arena);
            return -1;
        }
        double se0 = 0.0, gt0 = 0.0;
        for (uint32_t c = 0u; c < C; ++c) {
            if (!scar_isfinite_f32(rec[c])) {
                free(het); free(rec); free(blob); scar_arena_destroy(&arena);
                return -1;
            }
            double d = (double)het[c] - (double)rec[c];
            se0 += d * d;
            gt0 += (double)het[c] * (double)het[c];
        }
        out->v3_het_x = (double)(n * sizeof(float)) / (double)blen;
        out->v3_het_row0_rel_rmse = sqrt(se0 / fmax(gt0, 1e-60));
        free(het);
        free(rec);
        free(blob);
        scar_arena_destroy(&arena);
        if (!scar_isfinite_f64(out->v3_het_x) || !scar_isfinite_f64(out->v3_het_row0_rel_rmse)) {
            return -1;
        }
    }

    /* 1c. SC2DSCAR v3 Core Bilateral Ruiz on real NASA Spitzer [513x1025] */
    {
        ScarPhysicsTensorF32 sp = {0};
        if (bench_load_fits_2d_checked(data_dir, "spitzer_irac.fits", 1, &sp) != 0) {
            return -1;
        }
        uint32_t R = (uint32_t)sp.shape[0], C = (uint32_t)sp.shape[1];
        size_t cap = scar_v6_max_encoded_2d_bytes(R, C, 16u);
        size_t scr = scar_v6_2d_scratch_bytes(R, C, 16u);
        uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
        float* rec = (float*)malloc(sp.numel * sizeof(float));
        ScarScratchArena arena;
        memset(&arena, 0, sizeof(arena));
        if (!rec || !blob || scr == 0u ||
            scar_arena_init_heap(&arena, scr + 4096u) != 0) {
            free(rec); free(blob); scar_arena_destroy(&arena); scar_physics_tensor_free(&sp);
            return -1;
        }
        size_t blen = scar_v6_encode_2d_f32_with_arena(sp.data, R, C, 0, 16u, 1.0f, blob, cap, &arena);
        if (blen == 0u || scar_v6_decode_f32_with_arena(blob, blen, rec, sp.numel, &arena) != sp.numel) {
            free(rec); free(blob); scar_arena_destroy(&arena); scar_physics_tensor_free(&sp);
            return -1;
        }
        out->v3_spitzer_x = (double)(sp.numel * sizeof(float)) / (double)blen;
        out->v3_spitzer_rmse = calc_rmse_f32(sp.data, rec, sp.numel);
        free(rec);
        free(blob);
        scar_arena_destroy(&arena);
        scar_physics_tensor_free(&sp);
        if (!scar_isfinite_f64(out->v3_spitzer_x) || !scar_isfinite_f64(out->v3_spitzer_rmse)) {
            return -1;
        }
    }
    return 0;
}

typedef struct {
    double spitzer_adap_d4_x;
    double spitzer_adap_d4_rmse;
    size_t bolocam_nan_total;
    size_t bolocam_nan_kept_vq4;
    double bolocam_nan_vq4_x;
    double bolocam_nan_vq4_fin_rmse;
    size_t bolocam_nan_kept_e8_0sp;
    double bolocam_nan_e8_0sp_x;
    size_t spitzer_nan_total;
    size_t spitzer_nan_kept_e8;
} Sol2ExtRes;

/* Shared DRY helper: Raw-NaN POPCNT_NANMASK FITS audit (Bolocam, Spitzer, JWST MIRI 2D, eROSITA DR1) */
static int bench_raw_nan_fits_audit(
    const char* data_dir,
    const char* filename,
    uint32_t codec_mode,
    uint32_t max_scar_rank,
    uint32_t max_point_spikes,
    size_t* out_nan_total,
    size_t* out_nan_kept,
    double* out_comp_x,
    double* out_fin_rmse
) {
    if (data_dir == NULL || filename == NULL || out_nan_total == NULL || out_nan_kept == NULL) return -1;
    *out_nan_total = 0u;
    *out_nan_kept  = 0u;
    if (out_comp_x)   *out_comp_x   = 0.0;
    if (out_fin_rmse) *out_fin_rmse = 0.0;

    ScarPhysicsTensorF32 t = {0};
    if (bench_load_fits_2d_checked(data_dir, filename, 0, &t) != 0) {
        return -1;
    }
    uint32_t R = (uint32_t)t.shape[0], C = (uint32_t)t.shape[1];
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, codec_mode);
    cfg.max_scar_rank = max_scar_rank;
    cfg.max_point_spikes = max_point_spikes;
    cfg.biorthogonal = 1;
    size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
    uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
    float* rec = (float*)malloc(t.numel * sizeof(float));
    if (!blob || !rec) {
        free(blob); free(rec); scar_physics_tensor_free(&t);
        return -1;
    }
    size_t blen = scar_sci2d_encode_to_buf(t.data, R, C, &cfg, NULL, blob, cap);
    if (blen == 0u || scar_sci2d_decode_from_buf(blob, blen, NULL, rec, t.numel, NULL, NULL) != t.numel) {
        free(blob); free(rec); scar_physics_tensor_free(&t);
        return -1;
    }
    size_t nan_tot = 0u, kept = 0u, fin_n = 0u;
    double se = 0.0;
    for (size_t i = 0u; i < t.numel; ++i) {
        if (scar_isnan_f32(t.data[i])) {
            nan_tot++;
            if (scar_isnan_f32(rec[i])) kept++;
        } else {
            if (!scar_isfinite_f32(rec[i])) {
                free(blob); free(rec); scar_physics_tensor_free(&t);
                return -1;
            }
            double d = (double)t.data[i] - (double)rec[i];
            se += d * d;
            fin_n++;
        }
    }
    *out_nan_total = nan_tot;
    *out_nan_kept  = kept;
    double cx = (double)(t.numel * sizeof(float)) / (double)blen;
    double fr = sqrt(se / (double)(fin_n > 0u ? fin_n : 1u));
    if (out_comp_x)   *out_comp_x   = cx;
    if (out_fin_rmse) *out_fin_rmse = fr;
    free(blob);
    free(rec);
    scar_physics_tensor_free(&t);
    return (nan_tot > 0u && kept == nan_tot && scar_isfinite_f64(cx) && scar_isfinite_f64(fr)) ? 0 : -1;
}

/* Shared DRY helper: 2-pass VQ4 + E8 0-spike POPCNT_NANMASK audit (Bolocam + JWST 2D) */
static int bench_raw_nan_fits_2pass(
    const char* data_dir,
    const char* filename,
    size_t* out_nan_total,
    size_t* out_vq4_kept,
    double* out_vq4_x,
    double* out_vq4_fin_rmse,
    size_t* out_e8_0sp_kept,
    double* out_e8_0sp_x
) {
    size_t nt2 = 0u;
    if (bench_raw_nan_fits_audit(data_dir, filename, SCAR_SCI2D_CODEC_D4_VQ4, 16u, 512u,
                                 out_nan_total, out_vq4_kept, out_vq4_x, out_vq4_fin_rmse) != 0 ||
        bench_raw_nan_fits_audit(data_dir, filename, SCAR_SCI2D_CODEC_GOSSET_E8, 8u, 0u,
                                 &nt2, out_e8_0sp_kept, out_e8_0sp_x, NULL) != 0 ||
        nt2 != *out_nan_total) {
        return -1;
    }
    return 0;
}

static int bench_sol2_adaptive_and_raw_nan(const char* data_dir, Sol2ExtRes* out) {
    memset(out, 0, sizeof(*out));

    /* 2a. ADAPTIVE_D4 (weighted K-Means codebook) on NASA Spitzer */
    {
        ScarPhysicsTensorF32 sp = {0};
        if (bench_load_fits_2d_checked(data_dir, "spitzer_irac.fits", 1, &sp) != 0) {
            return -1;
        }
        uint32_t R = (uint32_t)sp.shape[0], C = (uint32_t)sp.shape[1];
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = 16u;
        cfg.max_point_spikes = 512u;
        cfg.biorthogonal = 1;
        cfg.use_adaptive_d4_lut = 1;
        size_t cap = scar_sci2d_max_encoded_bytes(R, C, &cfg);
        uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
        float* rec = (float*)malloc(sp.numel * sizeof(float));
        if (!rec || !blob) {
            free(rec); free(blob); scar_physics_tensor_free(&sp);
            return -1;
        }
        size_t blen = scar_sci2d_encode_to_buf(sp.data, R, C, &cfg, NULL, blob, cap);
        if (blen == 0u || scar_sci2d_decode_from_buf(blob, blen, NULL, rec, sp.numel, NULL, NULL) != sp.numel) {
            free(rec); free(blob); scar_physics_tensor_free(&sp);
            return -1;
        }
        out->spitzer_adap_d4_x = (double)(sp.numel * sizeof(float)) / (double)blen;
        out->spitzer_adap_d4_rmse = calc_rmse_f32(sp.data, rec, sp.numel);
        free(rec);
        free(blob);
        scar_physics_tensor_free(&sp);
        if (!scar_isfinite_f64(out->spitzer_adap_d4_rmse)) return -1;
    }

    /* 2b. Raw-NaN POPCNT_NANMASK (nan_to_zero = 0) on CSO Bolocam (20,399 real NaNs) */
    if (bench_raw_nan_fits_2pass(data_dir, "gc_bolocam_gps.fits",
                                 &out->bolocam_nan_total, &out->bolocam_nan_kept_vq4,
                                 &out->bolocam_nan_vq4_x, &out->bolocam_nan_vq4_fin_rmse,
                                 &out->bolocam_nan_kept_e8_0sp, &out->bolocam_nan_e8_0sp_x) != 0) {
        return -1;
    }

    /* 2c. Raw-NaN POPCNT_NANMASK (nan_to_zero = 0) on NASA Spitzer (3 real NaNs) */
    if (bench_raw_nan_fits_audit(data_dir, "spitzer_irac.fits", SCAR_SCI2D_CODEC_GOSSET_E8, 8u, 0u,
                                 &out->spitzer_nan_total, &out->spitzer_nan_kept_e8, NULL, NULL) != 0) {
        return -1;
    }
    return 0;
}

typedef struct {
    int    metal_available;
    double metal_e8_us_per_blk;
    double metal_e8_mbs;
    double metal_vq4_us_per_blk;
    double metal_vq4_mbs;
} Sol3MetalRes;

/* Shared DRY helper: Apple Metal Zero-Copy Gather O(1) on any real 2D FITS field */
static int bench_metal_gather_fits(const char* data_dir, const char* filename, const char* tag, Sol3MetalRes* out) {
    if (data_dir == NULL || filename == NULL || tag == NULL || out == NULL) return -1;
    memset(out, 0, sizeof(*out));
#if defined(SCAR_HAS_METAL) && SCAR_HAS_METAL
    if (!scar_metal_is_available()) return 0;
    ScarPhysicsTensorF32 sp = {0};
    if (bench_load_fits_2d_checked(data_dir, filename, 1, &sp) != 0) {
        return -1;
    }
    uint32_t R = (uint32_t)sp.shape[0], C = (uint32_t)sp.shape[1];
    const size_t n_queries = 4096u;
    uint32_t* q_rows = (uint32_t*)malloc(n_queries * sizeof(uint32_t));
    uint32_t* q_cblks = (uint32_t*)malloc(n_queries * sizeof(uint32_t));
    float* q_out = (float*)malloc(n_queries * 64u * sizeof(float));
    if (!q_rows || !q_cblks || !q_out) {
        free(q_rows); free(q_cblks); free(q_out); scar_physics_tensor_free(&sp);
        return -1;
    }
    for (int m = 0; m < 2; ++m) {
        ScarSci2DConfig cfg;
        scar_sci2d_default_config(&cfg, (m == 0) ? SCAR_SCI2D_CODEC_GOSSET_E8 : SCAR_SCI2D_CODEC_D4_VQ4);
        cfg.max_scar_rank = (m == 0) ? 8u : 16u;
        cfg.max_point_spikes = (m == 0) ? 256u : 512u;
        char tmp_p[512];
        if (scar_fmt_tmp_path(tmp_p, sizeof(tmp_p), "scar_phys_mtl_%s_%d_%lu.scar", tag, m, (unsigned long)getpid()) != 0 ||
            scar_sci2d_write_file(tmp_p, sp.data, R, C, &cfg) != 0) {
            free(q_rows); free(q_cblks); free(q_out); scar_physics_tensor_free(&sp);
            return -1;
        }
        ScarMmapView mv;
        memset(&mv, 0, sizeof(mv));
        mv.fd = -1;
        ScarBlockViewV6 bv;
        if (scar_mmap_open(tmp_p, 0, &mv) != 0 ||
            scar_block_view_v6_bind_mmap(&mv, 1, &bv) != 0 || bv.blocks_per_row == 0u) {
            scar_mmap_close(&mv);
            remove(tmp_p);
            free(q_rows); free(q_cblks); free(q_out); scar_physics_tensor_free(&sp);
            return -1;
        }
        uint64_t rng = 0x5CA91234ABCD0001ULL;
        for (size_t i = 0u; i < n_queries; ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t v = rng * 2685821657736338717ULL;
            q_rows[i] = (uint32_t)(v % R);
            q_cblks[i] = (uint32_t)((v >> 16) % bv.blocks_per_row);
        }
        /* Native Apple Metal Zero-Copy dispatch (no cross-backend CPU/Metal parity required per AGENTS.md §3) */
        if (scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_rows, q_cblks, n_queries, q_out) != 0) {
            scar_mmap_close(&mv);
            remove(tmp_p);
            free(q_rows); free(q_cblks); free(q_out); scar_physics_tensor_free(&sp);
            return -1;
        }
        const int runs = 10;
        double t0 = scar_monotonic_seconds();
        for (int r = 0; r < runs; ++r) {
            if (scar_metal_sci2d_gather_blocks_zerocopy(&bv, q_rows, q_cblks, n_queries, q_out) != 0) {
                scar_mmap_close(&mv);
                remove(tmp_p);
                free(q_rows); free(q_cblks); free(q_out); scar_physics_tensor_free(&sp);
                return -1;
            }
        }
        double dt = (scar_monotonic_seconds() - t0) / (double)runs;
        double us_per_blk = (dt / (double)n_queries) * 1e6;
        double mbs = ((double)(n_queries * 64u * sizeof(float)) / 1e6) / fmax(dt, 1e-9);
        if (m == 0) {
            out->metal_e8_us_per_blk = us_per_blk;
            out->metal_e8_mbs = mbs;
        } else {
            out->metal_vq4_us_per_blk = us_per_blk;
            out->metal_vq4_mbs = mbs;
        }
        scar_mmap_close(&mv);
        remove(tmp_p);
    }
    out->metal_available = 1;
    free(q_rows);
    free(q_cblks);
    free(q_out);
    scar_physics_tensor_free(&sp);
#else
    (void)data_dir; (void)filename; (void)tag;
#endif
    return 0;
}

/* Shared DRY helper: SZR6 v2 native FP64 compression on any 32s 4kHz LIGO strain archive */
static int bench_szr6_f64_ligo_file(
    const char* data_dir,
    const char* filename,
    double* out_comp_x,
    double* out_rel_rmse
) {
    if (data_dir == NULL || filename == NULL || out_comp_x == NULL || out_rel_rmse == NULL) return -1;
    *out_comp_x = 0.0;
    *out_rel_rmse = 0.0;
    char pbuf[1024];
    double* f64_buf = NULL;
    size_t f64_n = 0u;
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, filename) != 0 ||
        scar_io_load_ligo_gz_f64(pbuf, &f64_buf, &f64_n) != 0 || f64_n < 131072u) {
        free(f64_buf);
        return -1;
    }
    const uint64_t sh[2] = {256ULL, 512ULL};
    const size_t n = 256u * 512u;
    double* rec_f64 = (double*)calloc(n, sizeof(double));
    ScarSci2DConfig zcfg;
    scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
    zcfg.max_scar_rank = 16u;
    zcfg.max_point_spikes = 256u;
    ScarStrideView vs, vd;
    scar_stride_view_init_contiguous(&vs, f64_buf, sh, 2u, SCAR_ZARR_DTYPE_F64, 0);
    scar_stride_view_init_contiguous(&vd, rec_f64, sh, 2u, SCAR_ZARR_DTYPE_F64, 0);
    size_t cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
    uint8_t* zb = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
    if (!rec_f64 || !zb) { free(rec_f64); free(zb); free(f64_buf); return -1; }
    size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 0, NULL, zb, cap);
    if (zl == 0u || scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) != 0) {
        free(rec_f64); free(zb); free(f64_buf);
        return -1;
    }
    double se = 0.0, gt = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!scar_isfinite_f64(f64_buf[i]) || !scar_isfinite_f64(rec_f64[i])) {
            free(rec_f64); free(zb); free(f64_buf);
            return -1;
        }
        double d = f64_buf[i] - rec_f64[i];
        se += d * d;
        gt += f64_buf[i] * f64_buf[i];
    }
    *out_comp_x = (double)(n * sizeof(double)) / (double)zl;
    *out_rel_rmse = sqrt(se / fmax(gt, 1e-100));
    free(rec_f64);
    free(zb);
    free(f64_buf);
    return (scar_isfinite_f64(*out_comp_x) && scar_isfinite_f64(*out_rel_rmse)) ? 0 : -1;
}

/* Shared DRY helper: SCARNDv1 3D encode + bind + decode + 16-warmup/500-iter O(k_spec) strip (64B-aligned) */
static int bench_nd_3d_encode_decode_strip(
    const float* data,
    const uint64_t shape[3],
    size_t numel,
    uint32_t k_spec,
    uint32_t max_3d_spikes,
    size_t strip_step_mult,
    float* out_rec,
    double* out_comp_x,
    double* out_strip_us
) {
    ScarNDConfig cfg;
    scar_nd_default_config(&cfg, k_spec, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.max_3d_spikes = max_3d_spikes;
    size_t cap = scar_nd_max_encoded_bytes(shape, 3u, &cfg);
    uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
    if (!blob) return -1;

    size_t blen = scar_nd_encode_to_buf(data, shape, 3u, &cfg, NULL, blob, cap);
    ScarNDMmapView mv;
    if (blen == 0u ||
        scar_nd_bind_view(blob, blen, 1, &mv) != 0 ||
        mv.d0 == 0u || mv.d1 == 0u || mv.d2_flat == 0u ||
        scar_nd_decode_from_buf(blob, blen, NULL, out_rec, numel, NULL, NULL) != numel) {
        free(blob);
        return -1;
    }
    float* strip = (float*)malloc((size_t)mv.d0 * sizeof(float));
    if (!strip) {
        free(blob);
        return -1;
    }
    for (int w = 0; w < 16; ++w) {
        if (scar_nd_decode_voxel_strip_o1(&mv, mv.d1 / 2u, mv.d2_flat / 2u, strip) != 0) {
            free(strip); free(blob);
            return -1;
        }
    }
    const int iters = 500;
    double t0 = scar_monotonic_seconds();
    for (int it = 0; it < iters; ++it) {
        if (scar_nd_decode_voxel_strip_o1(&mv, (uint32_t)((size_t)it % mv.d1),
                                          (uint32_t)(((size_t)it * strip_step_mult) % mv.d2_flat), strip) != 0) {
            free(strip); free(blob);
            return -1;
        }
    }
    *out_strip_us = ((scar_monotonic_seconds() - t0) / (double)iters) * 1e6;
    *out_comp_x = (double)(numel * sizeof(float)) / (double)blen;
    free(strip);
    free(blob);
    return (scar_isfinite_f64(*out_comp_x) && scar_isfinite_f64(*out_strip_us)) ? 0 : -1;
}

/* Shared DRY helper: SCARNDv1 3D Spectral-Tucker + O(k_spec) strip read on any 3D FITS cube (reports valid-FOV RMSE too) */
static int bench_nd_cube_fits(
    const char* data_dir,
    const char* filename,
    uint32_t k_spec,
    uint32_t max_3d_spikes,
    uint64_t out_shape[3],
    double* out_comp_x,
    double* out_rmse,
    double* out_fin_rmse_opt,
    double* out_top32_peak,
    double* out_strip_us
) {
    if (data_dir == NULL || filename == NULL || out_shape == NULL ||
        out_comp_x == NULL || out_rmse == NULL || out_top32_peak == NULL || out_strip_us == NULL) {
        return -1;
    }
    char pbuf[1024];
    ScarPhysicsTensorF32 cube_raw = {0};
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, filename) != 0 ||
        scar_io_load_fits_f32(pbuf, 0, &cube_raw) != 0 ||
        cube_raw.ndim != 3u || cube_raw.numel == 0u) {
        scar_physics_tensor_free(&cube_raw);
        return -1;
    }
    out_shape[0] = cube_raw.shape[0];
    out_shape[1] = cube_raw.shape[1];
    out_shape[2] = cube_raw.shape[2];

    float* clean_in = (float*)malloc(cube_raw.numel * sizeof(float));
    float* rec = (float*)malloc(cube_raw.numel * sizeof(float));
    if (!clean_in || !rec) {
        free(clean_in); free(rec); scar_physics_tensor_free(&cube_raw);
        return -1;
    }
    for (size_t i = 0u; i < cube_raw.numel; ++i) {
        clean_in[i] = scar_isfinite_f32(cube_raw.data[i]) ? cube_raw.data[i] : 0.0f;
    }

    int rc = bench_nd_3d_encode_decode_strip(clean_in, cube_raw.shape, cube_raw.numel,
                                             k_spec, max_3d_spikes, 7u, rec, out_comp_x, out_strip_us);
    if (rc == 0) {
        *out_rmse = calc_rmse_f32(clean_in, rec, cube_raw.numel);
        *out_top32_peak = calc_top32_peak_err_f32(clean_in, rec, cube_raw.numel);
        double fin_se = 0.0;
        size_t fin_n = 0u;
        for (size_t i = 0u; i < cube_raw.numel; ++i) {
            if (!scar_isfinite_f32(rec[i])) { rc = -1; break; }
            if (scar_isfinite_f32(cube_raw.data[i])) {
                double d = (double)cube_raw.data[i] - (double)rec[i];
                fin_se += d * d;
                ++fin_n;
            }
        }
        double fin_r = sqrt(fin_se / (double)(fin_n > 0u ? fin_n : 1u));
        if (out_fin_rmse_opt) *out_fin_rmse_opt = fin_r;
        if (rc == 0 && (!scar_isfinite_f64(*out_rmse) || !scar_isfinite_f64(*out_top32_peak) || !scar_isfinite_f64(fin_r))) {
            rc = -1;
        }
    }
    free(clean_in);
    free(rec);
    scar_physics_tensor_free(&cube_raw);
    return rc;
}

/* Shared DRY helper: SCARNDv1 3D NOAA OISST + Land-Sea Mask zero land-bleed + O(k_spec) strip */
static int bench_noaa_oisst_3d(
    const char* data_dir,
    const char* sst_file,
    const char* mask_file,
    const char* mask_var,
    uint32_t k_spec,
    uint32_t max_3d_spikes,
    uint64_t out_shape[3],
    double* out_comp_x,
    double* out_ocean_rmse,
    double* out_land_bleed,
    double* out_strip_us
) {
    if (data_dir == NULL || sst_file == NULL || mask_file == NULL || mask_var == NULL ||
        out_shape == NULL || out_comp_x == NULL || out_ocean_rmse == NULL ||
        out_land_bleed == NULL || out_strip_us == NULL) {
        return -1;
    }
    char pbuf[1024];
    ScarPhysicsTensorF32 sst = {0}, msk = {0};
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, sst_file) != 0 ||
        scar_io_load_netcdf3_var_f32(pbuf, "sst", 1, &sst) != 0 ||
        sst.ndim != 3u || sst.shape[0] == 0u || sst.shape[1] == 0u || sst.shape[2] == 0u) {
        scar_physics_tensor_free(&sst);
        return -1;
    }
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, mask_file) != 0 ||
        scar_io_load_netcdf3_var_f32(pbuf, mask_var, 1, &msk) != 0) {
        scar_physics_tensor_free(&sst);
        scar_physics_tensor_free(&msk);
        return -1;
    }
    /* Verify exact spatial mask alignment (supports 2D [lat, lon] or 3D [1, lat, lon] mask) */
    int msk_dims_ok = ((msk.ndim == 2u && msk.shape[0] == sst.shape[1] && msk.shape[1] == sst.shape[2]) ||
                       (msk.ndim == 3u && msk.shape[1] == sst.shape[1] && msk.shape[2] == sst.shape[2]));
    size_t m_sp = 0u, tot_expect = 0u;
    if (!msk_dims_ok ||
#if SIZE_MAX < UINT64_MAX
        sst.shape[0] > (uint64_t)SIZE_MAX || sst.shape[1] > (uint64_t)SIZE_MAX || sst.shape[2] > (uint64_t)SIZE_MAX ||
#endif
        scar_checked_mul_sz((size_t)sst.shape[1], (size_t)sst.shape[2], &m_sp) != 0 ||
        scar_checked_mul_sz((size_t)sst.shape[0], m_sp, &tot_expect) != 0 ||
        msk.numel < m_sp || sst.numel < tot_expect) {
        scar_physics_tensor_free(&sst);
        scar_physics_tensor_free(&msk);
        return -1;
    }
    out_shape[0] = sst.shape[0];
    out_shape[1] = sst.shape[1];
    out_shape[2] = sst.shape[2];

    for (size_t t = 0u; t < (size_t)sst.shape[0]; ++t) {
        for (size_t m = 0u; m < m_sp; ++m) {
            if (!(msk.data[m] > 0.5f)) sst.data[t * m_sp + m] = 0.0f;
        }
    }
    float* rec = (float*)malloc(sst.numel * sizeof(float));
    if (!rec) {
        scar_physics_tensor_free(&sst); scar_physics_tensor_free(&msk);
        return -1;
    }
    int rc = bench_nd_3d_encode_decode_strip(sst.data, sst.shape, sst.numel,
                                             k_spec, max_3d_spikes, 13u, rec, out_comp_x, out_strip_us);
    if (rc == 0) {
        double ocean_se = 0.0, land_bleed = 0.0;
        size_t ocean_n = 0u;
        for (size_t t = 0u; t < (size_t)sst.shape[0] && rc == 0; ++t) {
            for (size_t m = 0u; m < m_sp; ++m) {
                float rv = rec[t * m_sp + m];
                if (!scar_isfinite_f32(rv)) { rc = -1; break; }
                if (msk.data[m] > 0.5f) {
                    double d = (double)sst.data[t * m_sp + m] - (double)rv;
                    ocean_se += d * d;
                    ++ocean_n;
                } else {
                    double lb = fabs((double)rv);
                    if (!(lb <= land_bleed)) land_bleed = lb;
                }
            }
        }
        *out_ocean_rmse = sqrt(ocean_se / (double)(ocean_n > 0u ? ocean_n : 1u));
        *out_land_bleed = land_bleed;
        if (rc == 0 && (!scar_isfinite_f64(*out_ocean_rmse) || !scar_isfinite_f64(*out_land_bleed))) {
            rc = -1;
        }
    }
    free(rec);
    scar_physics_tensor_free(&sst);
    scar_physics_tensor_free(&msk);
    return rc;
}

/* Shared DRY helper: Seismic P-Wave STA/LTA preservation after SC2DSCAR v2 VQ4 compression (fs-matched windows) */
static int bench_seismic_stalta(
    const char* data_dir,
    const char* filename,
    uint32_t baseline_samples,
    uint32_t sta_len,
    uint32_t lta_len,
    int* out_trigger_delta,
    double* out_profile_cos
) {
    if (data_dir == NULL || filename == NULL || out_trigger_delta == NULL || out_profile_cos == NULL ||
        sta_len == 0u || lta_len < sta_len || lta_len >= 71680u) {
        return -1;
    }
    char pbuf[1024];
    ScarPhysicsTensorF32 seis = {0};
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, filename) != 0 ||
        scar_io_load_geocsv_3axis_f32(pbuf, 71680u, baseline_samples, &seis) != 0 ||
        seis.numel < 336u * 640u) {
        scar_physics_tensor_free(&seis);
        return -1;
    }
    const size_t n_bhz = 71680u;
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.max_scar_rank = 16u;
    cfg.max_point_spikes = 512u;
    size_t cap = scar_sci2d_max_encoded_bytes(112u, 640u, &cfg);
    uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
    float* rec = (float*)malloc(n_bhz * sizeof(float));
    float* r_gt = (float*)malloc(n_bhz * sizeof(float));
    float* r_rc = (float*)malloc(n_bhz * sizeof(float));
    if (!rec || !r_gt || !r_rc || !blob) {
        free(blob); free(rec); free(r_gt); free(r_rc); scar_physics_tensor_free(&seis);
        return -1;
    }
    size_t blen = scar_sci2d_encode_to_buf(seis.data, 112u, 640u, &cfg, NULL, blob, cap);
    if (blen == 0u ||
        scar_sci2d_decode_from_buf(blob, blen, NULL, rec, n_bhz, NULL, NULL) != n_bhz ||
        scar_dsp_stalta_f32(seis.data, n_bhz, sta_len, lta_len, r_gt) != 0 ||
        scar_dsp_stalta_f32(rec, n_bhz, sta_len, lta_len, r_rc) != 0) {
        free(blob); free(rec); free(r_gt); free(r_rc); scar_physics_tensor_free(&seis);
        return -1;
    }
    size_t pk_gt = 0u, pk_rc = 0u;
    for (size_t i = 0u; i < n_bhz; ++i) {
        if (!scar_isfinite_f32(r_gt[i]) || !scar_isfinite_f32(r_rc[i])) {
            free(blob); free(rec); free(r_gt); free(r_rc); scar_physics_tensor_free(&seis);
            return -1;
        }
        if (i >= (size_t)lta_len) {
            if (pk_gt == 0u && r_gt[i] > 6.0f) pk_gt = i;
            if (pk_rc == 0u && r_rc[i] > 6.0f) pk_rc = i;
        }
    }
    if (pk_gt == 0u || pk_rc == 0u) {
        free(blob); free(rec); free(r_gt); free(r_rc); scar_physics_tensor_free(&seis);
        return -1;
    }
    *out_trigger_delta = (int)((int64_t)pk_rc - (int64_t)pk_gt);
    *out_profile_cos = scar_cosine_similarity_f32_f64(r_gt, r_rc, n_bhz);
    free(blob); free(rec); free(r_gt); free(r_rc);
    scar_physics_tensor_free(&seis);
    return scar_isfinite_f64(*out_profile_cos) ? 0 : -1;
}

typedef struct {
    double f64_ligo_x;
    double f64_ligo_rel_rmse;
    double c64_fft_x;
    double c64_fft_rel_rmse;
    int    i64_be_lossless_ok;
    int    strided_inplace_ok;
} Sol5Szr6Res;

static int bench_sol5_szr6_multidtype(const char* data_dir, Sol5Szr6Res* out) {
    memset(out, 0, sizeof(*out));
    char pbuf[1024];

    /* 5a. SZR6 v2 F64 on real LIGO GW150914 H1 native double (~10^-19 strain, [256x512]) */
    if (bench_szr6_f64_ligo_file(data_dir, "ligo_gw150914_h1_4khz_32s.txt.gz",
                                 &out->f64_ligo_x, &out->f64_ligo_rel_rmse) != 0) {
        return -1;
    }

    double* h1_f64 = NULL;
    size_t h1_n = 0u;
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, "ligo_gw150914_h1_4khz_32s.txt.gz") != 0 ||
        scar_io_load_ligo_gz_f64(pbuf, &h1_f64, &h1_n) != 0 || h1_n < 131072u) {
        free(h1_f64);
        return -1;
    }

    /* 5b. SZR6 v2 C64 complex FFT spectrum [256x256] built from real LIGO H1 frames */
    {
        const uint64_t sh[2] = {256ULL, 256ULL};
        const size_t n = 256u * 256u;
        float* c64_src = (float*)malloc(2u * n * sizeof(float));
        float* c64_rec = (float*)calloc(2u * n, sizeof(float));
        if (!c64_src || !c64_rec) { free(c64_src); free(c64_rec); free(h1_f64); return -1; }
        double re[256], im[256];
        for (uint32_t r = 0u; r < 256u; ++r) {
            for (uint32_t k = 0u; k < 256u; ++k) {
                re[k] = h1_f64[(size_t)r * 256u + k] * 1e19;
                im[k] = 0.0;
            }
            if (scar_dsp_fft_radix2_f64(re, im, 256u, 0) != 0) {
                free(c64_src); free(c64_rec); free(h1_f64);
                return -1;
            }
            for (uint32_t k = 0u; k < 256u; ++k) {
                size_t idx = ((size_t)r * 256u + k) * 2u;
                c64_src[idx + 0u] = (float)re[k];
                c64_src[idx + 1u] = (float)im[k];
            }
        }
        ScarSci2DConfig zcfg;
        scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
        zcfg.max_scar_rank = 16u;
        zcfg.max_point_spikes = 256u;
        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, c64_src, sh, 2u, SCAR_ZARR_DTYPE_C64, 0);
        scar_stride_view_init_contiguous(&vd, c64_rec, sh, 2u, SCAR_ZARR_DTYPE_C64, 0);
        size_t cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        uint8_t* zb = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
        if (!zb) { free(c64_src); free(c64_rec); free(h1_f64); return -1; }
        size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 0, NULL, zb, cap);
        if (zl == 0u || scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) != 0) {
            free(c64_src); free(c64_rec); free(zb); free(h1_f64);
            return -1;
        }
        double se = 0.0, gt = 0.0;
        for (size_t i = 0u; i < 2u * n; ++i) {
            if (!scar_isfinite_f32(c64_rec[i])) {
                free(c64_src); free(c64_rec); free(zb); free(h1_f64);
                return -1;
            }
            double d = (double)c64_src[i] - (double)c64_rec[i];
            se += d * d;
            gt += (double)c64_src[i] * (double)c64_src[i];
        }
        out->c64_fft_x = (double)(n * 8u) / (double)zl;
        out->c64_fft_rel_rmse = sqrt(se / fmax(gt, 1e-30));
        free(c64_src);
        free(c64_rec);
        free(zb);
        if (!scar_isfinite_f64(out->c64_fft_x) || !scar_isfinite_f64(out->c64_fft_rel_rmse)) {
            free(h1_f64);
            return -1;
        }
    }

    /* 5c. SZR6 v2 I64 Big-Endian lossless + non-contiguous ScarStrideView in-place decode */
    {
        const uint64_t sh_i64[2] = {16ULL, 32ULL};
        int64_t s_i64[512], d_i64[512];
        for (int i = 0; i < 512; ++i) {
            s_i64[i] = (i == 0) ? INT64_MIN : ((i == 1) ? INT64_MAX : (int64_t)(i * 1000003LL - 50000LL));
        }
        ScarSci2DConfig zcfg;
        scar_sci2d_default_config(&zcfg, SCAR_SCI2D_CODEC_D4_VQ4);
        ScarStrideView vs, vd;
        scar_stride_view_init_contiguous(&vs, s_i64, sh_i64, 2u, SCAR_ZARR_DTYPE_I64, 1);
        scar_stride_view_init_contiguous(&vd, d_i64, sh_i64, 2u, SCAR_ZARR_DTYPE_I64, 1);
        size_t cap = scar_zarr3_nd_max_encoded_bytes(&vs, &zcfg);
        uint8_t* zb = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
        if (!zb) { free(h1_f64); return -1; }
        size_t zl = scar_zarr3_nd_encode_strided(&vs, &zcfg, 1, NULL, zb, cap);
        int ok_i64 = (zl > 0u && scar_zarr3_nd_decode_strided(zb, zl, NULL, &vd) == 0);
        for (int i = 0; ok_i64 && i < 512; ++i) {
            if (s_i64[i] != d_i64[i]) ok_i64 = 0;
        }
        out->i64_be_lossless_ok = ok_i64;
        free(zb);

        /* Non-contiguous in-place subarray decode: [16x32] inside [32x64] with sentinel -999.0f */
        float canvas[32 * 64];
        float src_sub[16 * 32];
        for (int i = 0; i < 32 * 64; ++i) canvas[i] = -999.0f;
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 32; ++c) {
                src_sub[r * 32 + c] = (float)(sin(0.2 * (double)r) + 0.5 * cos(0.3 * (double)c));
            }
        }
        ScarStrideView v_sub_s, v_sub_d;
        scar_stride_view_init_contiguous(&v_sub_s, src_sub, sh_i64, 2u, SCAR_ZARR_DTYPE_F32, 0);
        memset(&v_sub_d, 0, sizeof(v_sub_d));
        v_sub_d.data = canvas + (4 * 64 + 8);
        v_sub_d.ndim = 2u;
        v_sub_d.shape[0] = 16ULL;
        v_sub_d.shape[1] = 32ULL;
        v_sub_d.byte_strides[0] = (int64_t)(64u * sizeof(float));
        v_sub_d.byte_strides[1] = (int64_t)sizeof(float);
        v_sub_d.dtype = SCAR_ZARR_DTYPE_F32;
        cap = scar_zarr3_nd_max_encoded_bytes(&v_sub_s, &zcfg);
        zb = (cap > 0u) ? (uint8_t*)malloc(cap) : NULL;
        if (!zb) { free(h1_f64); return -1; }
        zl = scar_zarr3_nd_encode_strided(&v_sub_s, &zcfg, 1, NULL, zb, cap);
        int ok_str = (zl > 0u && scar_zarr3_nd_decode_strided(zb, zl, NULL, &v_sub_d) == 0);
        for (int r = 0; ok_str && r < 32; ++r) {
            for (int c = 0; c < 64; ++c) {
                int in_box = (r >= 4 && r < 20 && c >= 8 && c < 40);
                if (in_box) {
                    if (canvas[r * 64 + c] != src_sub[(r - 4) * 32 + (c - 8)]) ok_str = 0;
                } else {
                    if (canvas[r * 64 + c] != -999.0f) ok_str = 0;
                }
            }
        }
        out->strided_inplace_ok = ok_str;
        free(zb);
        if (!out->i64_be_lossless_ok || !out->strided_inplace_ok) {
            free(h1_f64);
            return -1;
        }
    }

    free(h1_f64);
    return 0;
}

typedef struct {
    size_t mit_pvc_count;
    size_t mit_delta_bytes;
    double mit_biorth_cos;
    double mit_tsallis_cos;
    double mit_fd_cos;
    double mit_query_us;
    uint64_t uscar_rrr_drains;
    size_t uscar_delta_bytes;
    double uscar_evicted_recall_cos;
    int    uscar_ooc_abstain_exact;
    double uscar_gdpr_wipe_us;
    int    uscar_gdpr_wiped_ok;
} Sol6ExtRes;

static int bench_sol6_mitbih_pvc_and_uscar_gdpr(const char* data_dir, Sol6ExtRes* out) {
    memset(out, 0, sizeof(*out));
    char p_hea[1024], p_dat[1024], p_atr[1024];

    /* 6c. MIT-BIH 119 444 Real Cardiologist PVCs Lead-V1 Dropout Recall */
    {
        ScarWfdbRecord mit = {0};
        if (fmt_path(p_hea, sizeof(p_hea), data_dir, "mitbih_119.hea") != 0 ||
            fmt_path(p_dat, sizeof(p_dat), data_dir, "mitbih_119.dat") != 0 ||
            fmt_path(p_atr, sizeof(p_atr), data_dir, "mitbih_119.atr") != 0 ||
            scar_io_load_wfdb212(p_hea, p_dat, p_atr, &mit) != 0) {
            return -1;
        }
        double rms_m = 0.0, rms_v = 0.0;
        for (size_t i = 0u; i < mit.num_samples; ++i) {
            rms_m += (double)mit.mlii[i] * (double)mit.mlii[i];
            rms_v += (double)mit.v1[i] * (double)mit.v1[i];
        }
        double sm = sqrt(rms_m / (double)(mit.num_samples > 0u ? mit.num_samples : 1u));
        double sv = sqrt(rms_v / (double)(mit.num_samples > 0u ? mit.num_samples : 1u));
        if (sm < 1e-6) sm = 1.0;
        if (sv < 1e-6) sv = 1.0;

        ScarPhysicalSCacheConfig sc_cfg;
        scar_phys_scache_default_config(&sc_cfg, 64u, 24u); /* 24 slots <= 32 observed MLII samples */
        sc_cfg.surprise_threshold = 2.0f;
        sc_cfg.biorth_lambda = 0.1f;
        sc_cfg.w_fast_blend = 0.0f;
        ScarPhysicalSCacheO1 sc = {0};
        BenchFrequentDirections fd = {0};
        if (scar_phys_scache_init(&sc, &sc_cfg) != 0 || fd_init(&fd, 64u, 48u) != 0) {
            fd_free(&fd); scar_phys_scache_free(&sc); scar_wfdb_record_free(&mit);
            return -1;
        }
        size_t alloc0 = sc.total_allocated_bytes;
        float beat64[64];
        for (size_t b = 0u; b < mit.num_beats; ++b) {
            int32_t idx = mit.beats[b].sample_idx;
            if (idx < 16 || (size_t)idx + 16u > mit.num_samples) continue;
            size_t base_idx = (size_t)(idx - 16);
            for (size_t k = 0u; k < 32u; ++k) {
                beat64[k]       = (float)((double)mit.mlii[base_idx + k] / sm);
                beat64[32u + k] = (float)((double)mit.v1[base_idx + k] / sv);
            }
            scar_phys_scache_ingest_f32(&sc, beat64, (int64_t)idx, NULL);
            if (fd_ingest(&fd, beat64) != 0) {
                fd_free(&fd); scar_phys_scache_free(&sc); scar_wfdb_record_free(&mit);
                return -1;
            }
        }
        uint8_t mlii_mask[64];
        for (int k = 0; k < 64; ++k) mlii_mask[k] = (k < 32) ? 1u : 0u;
        double sum_bi = 0.0, sum_ts = 0.0, sum_fd = 0.0;
        double t_q_acc = 0.0;
        size_t pvc_n = 0u;
        for (size_t b = 0u; b < mit.num_beats; ++b) {
            if (mit.beats[b].beat_code != 5) continue; /* Cardiologist PVC */
            int32_t idx = mit.beats[b].sample_idx;
            if (idx < 16 || (size_t)idx + 16u > mit.num_samples) continue;
            size_t base_idx = (size_t)(idx - 16);
            for (size_t k = 0u; k < 32u; ++k) {
                beat64[k]       = (float)((double)mit.mlii[base_idx + k] / sm);
                beat64[32u + k] = (float)((double)mit.v1[base_idx + k] / sv);
            }
            float rec_bi[64], rec_ts[64], rec_fd[64];
            double tq0 = scar_monotonic_seconds();
            int rc1 = scar_phys_scache_recall_partial_f32(&sc, beat64, mlii_mask, 1, rec_bi);
            t_q_acc += scar_monotonic_seconds() - tq0;
            int rc2 = scar_phys_scache_recall_partial_f32(&sc, beat64, mlii_mask, 0, rec_ts);
            int rc3 = fd_recall_partial(&fd, beat64, mlii_mask, rec_fd);
            if (rc1 != 0 || rc2 != 0 || rc3 != 0) {
                fd_free(&fd); scar_phys_scache_free(&sc); scar_wfdb_record_free(&mit);
                return -1;
            }
            sum_bi += scar_cosine_similarity_f32_f64(beat64 + 32, rec_bi + 32, 32u);
            sum_ts += scar_cosine_similarity_f32_f64(beat64 + 32, rec_ts + 32, 32u);
            sum_fd += scar_cosine_similarity_f32_f64(beat64 + 32, rec_fd + 32, 32u);
            pvc_n++;
        }
        out->mit_pvc_count = pvc_n;
        out->mit_delta_bytes = sc.total_allocated_bytes - alloc0;
        if (pvc_n > 0u) {
            out->mit_biorth_cos = sum_bi / (double)pvc_n;
            out->mit_tsallis_cos = sum_ts / (double)pvc_n;
            out->mit_fd_cos = sum_fd / (double)pvc_n;
            out->mit_query_us = (t_q_acc / (double)pvc_n) * 1e6;
        }
        fd_free(&fd);
        scar_phys_scache_free(&sc);
        scar_wfdb_record_free(&mit);
        if (out->mit_pvc_count == 0u || out->mit_delta_bytes != 0u) {
            return -1;
        }
    }

    /* 6d. .uscar v2 Online RRR Overflow Drain + Hybrid Recall + 0x00 Abstention + <1ms GDPR Wipe */
    {
        char upath[512];
        if (scar_fmt_tmp_path(upath, sizeof(upath), "scar_phys_bench_uscar_%lu.uscar", (unsigned long)getpid()) != 0 ||
            uscar_v2_create_file(upath, 16u, 16u, 4u, 16u, 4u) != 0) {
            return -1;
        }
        ScarMmapView umv;
        memset(&umv, 0, sizeof(umv));
        umv.fd = -1;
        if (scar_mmap_open(upath, 1, &umv) != 0) {
            remove(upath);
            return -1;
        }
        ScarPhysicalSCacheConfig sc_cfg;
        scar_phys_scache_default_config(&sc_cfg, 16u, 3u); /* 3-slot RAM triggers real RRR eviction to .uscar v2 */
        sc_cfg.warmup_steps = 6u;
        sc_cfg.grassmann_merge_cos = 0.99f;
        ScarPhysicalSCacheO1 sc = {0};
        if (scar_phys_scache_init(&sc, &sc_cfg) != 0) {
            scar_mmap_close(&umv);
            remove(upath);
            return -1;
        }
        size_t alloc0 = sc.total_allocated_bytes;
        float calm[16];
        for (int t = 0; t < 10; ++t) {
            for (int c = 0; c < 16; ++c) calm[c] = 0.01f * sinf((float)(t + c));
            scar_phys_scache_ingest_f32(&sc, calm, (int64_t)t, &umv);
        }
        float first_evicted[16];
        memset(first_evicted, 0, sizeof(first_evicted));
        first_evicted[0] = 10.0f; first_evicted[1] = -10.0f;
        first_evicted[2] = 10.0f; first_evicted[3] = -10.0f;
        scar_phys_scache_ingest_f32(&sc, first_evicted, 100, &umv);
        for (int k = 1; k < 5; ++k) {
            float pat[16];
            memset(pat, 0, sizeof(pat));
            float amp = (float)(20 * k);
            pat[4 + (k - 1) * 2 + 0] =  amp;
            pat[4 + (k - 1) * 2 + 1] = -amp;
            scar_phys_scache_ingest_f32(&sc, pat, 100 + k, &umv);
        }
        out->uscar_rrr_drains = sc.rrr_drains;

        /* Recall evicted anomaly from .uscar v2 with 50% masked channels */
        uint8_t mask_ev[16];
        memset(mask_ev, 0, sizeof(mask_ev));
        mask_ev[0] = 1u; mask_ev[2] = 1u;
        float cue_ev[16];
        memset(cue_ev, 0, sizeof(cue_ev));
        cue_ev[0] = 10.0f; cue_ev[2] = 10.0f;
        float rec_ev[16];
        if (scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ev, mask_ev, 1, &umv, rec_ev) != 0) {
            scar_phys_scache_free(&sc); scar_mmap_close(&umv); remove(upath);
            return -1;
        }
        float gt_hid[14], rec_hid[14];
        int hi = 0;
        for (int c = 0; c < 16; ++c) {
            if (!mask_ev[c]) { gt_hid[hi] = first_evicted[c]; rec_hid[hi] = rec_ev[c]; hi++; }
        }
        out->uscar_evicted_recall_cos = scar_cosine_similarity_f32_f64(gt_hid, rec_hid, 14u);

        /* Out-of-cone epistemic vacuum abstention (channels 12..15 orthogonal to all stored anomalies) */
        uint8_t mask_ooc[16];
        memset(mask_ooc, 0, sizeof(mask_ooc));
        mask_ooc[12] = 1u; mask_ooc[14] = 1u;
        float cue_ooc[16], rec_ooc[16];
        memset(cue_ooc, 0, sizeof(cue_ooc));
        cue_ooc[12] = 25.0f; cue_ooc[14] = -25.0f;
        if (scar_phys_scache_recall_partial_uscar_f32(&sc, cue_ooc, mask_ooc, 1, &umv, rec_ooc) != 0) {
            scar_phys_scache_free(&sc); scar_mmap_close(&umv); remove(upath);
            return -1;
        }
        int ooc_ok = 1;
        for (int c = 0; c < 16; ++c) {
            if (!mask_ooc[c] && rec_ooc[c] != 0.0f) ooc_ok = 0;
        }
        out->uscar_ooc_abstain_exact = ooc_ok;

        /* Surgical <1ms GDPR 0x00 wipe on minted cartridge 0 (Law-1 overflow-free bounds) */
        if (umv.byte_len < sizeof(UScarHeaderV2)) {
            scar_phys_scache_free(&sc); scar_mmap_close(&umv); remove(upath);
            return -1;
        }
        UScarHeaderV2 uhdr;
        memcpy(&uhdr, umv.base_ptr, sizeof(uhdr));
        if (uhdr.num_cartridges == 0u ||
            !scar_range_in_bounds_u64(uhdr.meta_offset, (uint64_t)sizeof(UScarCartridgeMeta), (uint64_t)umv.byte_len)) {
            scar_phys_scache_free(&sc); scar_mmap_close(&umv); remove(upath);
            return -1;
        }
        UScarCartridgeMeta meta0;
        memcpy(&meta0, (const uint8_t*)umv.base_ptr + uhdr.meta_offset, sizeof(meta0));
        double tw0 = scar_monotonic_seconds();
        int wrc = uscar_v2_wipe_gdpr_0x00(&umv, meta0.cartridge_hash);
        out->uscar_gdpr_wipe_us = (scar_monotonic_seconds() - tw0) * 1e6;
        out->uscar_gdpr_wiped_ok = (wrc == 0 && uscar_v2_verify_full_bytes((const uint8_t*)umv.base_ptr, umv.byte_len) == 0) ? 1 : 0;
        out->uscar_delta_bytes = sc.total_allocated_bytes - alloc0;
        scar_phys_scache_free(&sc);
        scar_mmap_close(&umv);
        remove(upath);
        if (out->uscar_rrr_drains == 0u || out->uscar_delta_bytes != 0u ||
            !out->uscar_ooc_abstain_exact || !out->uscar_gdpr_wiped_ok ||
            out->uscar_evicted_recall_cos < 0.90) {
            return -1;
        }
    }
    return 0;
}

typedef struct {
    double ligo_l1_merger_cos;
    double ligo_l1_comp_x;
    int    blind_selected_branch;
    double blind_jammer_amp_ratio;
    double nojam_thermal_gain;
    int    metal_proj_available;
    double metal_proj_ms;
    double metal_proj_mbs;
} Sol7ExtRes;

/* Shared LIGO detector (H1/L1) Behrens-Scharf + VQ4 merger validation (explicit event window, chirp band & cal segment) */
static int bench_ligo_detector(
    const char* data_dir,
    const char* filename,
    double win_start_s,
    double win_end_s,
    double f_sig_lo_hz,
    double f_sig_hi_hz,
    double cal_start_s,
    double* out_merger_cos,
    double* out_comp_x
) {
    if (data_dir == NULL || filename == NULL || out_merger_cos == NULL || out_comp_x == NULL ||
        !(win_start_s >= 0.0 && win_end_s > win_start_s && win_end_s <= 32.0) ||
        !(f_sig_lo_hz > 0.0 && f_sig_hi_hz > f_sig_lo_hz && f_sig_hi_hz <= 2048.0) ||
        !(cal_start_s >= 0.0 && cal_start_s <= 24.0)) {
        return -1;
    }
    *out_merger_cos = 0.0;
    *out_comp_x     = 0.0;
    char pbuf[1024];
    double* det_f64 = NULL;
    size_t det_n = 0u;
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, filename) != 0 ||
        scar_io_load_ligo_gz_f64(pbuf, &det_f64, &det_n) != 0 || det_n < 131072u) {
        free(det_f64);
        return -1;
    }
    size_t cal_sample_off = (size_t)(cal_start_s * 4096.0);
    size_t cal_col_off = cal_sample_off / 256u;
    if (cal_sample_off + 8u * 4096u > det_n || cal_col_off + 128u > 512u) {
        free(det_f64);
        return -1;
    }
    double freqs[2049], psd[2049];
    if (scar_dsp_welch_psd_f64(det_f64 + cal_sample_off, 8u * 4096u, 4096.0, 4096u, freqs, psd) != 0) {
        free(det_f64);
        return -1;
    }
    float* w_gt    = (float*)malloc(det_n * sizeof(float));
    float* det_2d  = (float*)malloc(256u * 512u * sizeof(float));
    float* det_cln = (float*)malloc(256u * 512u * sizeof(float));
    float* u_sig   = (float*)malloc(256u * 16u * sizeof(float));
    float* cal_det = (float*)malloc(256u * 128u * sizeof(float));
    float* rec2d   = (float*)malloc(256u * 512u * sizeof(float));
    double* rec1d  = (double*)calloc(det_n, sizeof(double));
    float* w_rec   = (float*)malloc(det_n * sizeof(float));
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.max_scar_rank = 16u;
    cfg.max_point_spikes = 256u;
    size_t cap = scar_sci2d_max_encoded_bytes(256u, 512u, &cfg);
    uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
    ScarObliqueProjector proj;
    memset(&proj, 0, sizeof(proj));
    int rc = -1;

    if (w_gt && det_2d && det_cln && u_sig && cal_det && rec2d && rec1d && w_rec && blob &&
        scar_dsp_ligo_whiten_bandpass_f64(det_f64, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_gt) == 0) {
        for (uint32_t t = 0u; t < 512u; ++t) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                det_2d[(size_t)d * 512u + t] = (float)det_f64[(size_t)t * 256u + d];
            }
        }
        for (uint32_t d = 0u; d < 256u; ++d) {
            double tg = (double)d / 4096.0;
            for (uint32_t k = 0u; k < 8u; ++k) {
                double fhz = f_sig_lo_hz + ((f_sig_hi_hz - f_sig_lo_hz) * (double)k) / 7.0;
                u_sig[(size_t)d * 16u + (2u * k + 0u)] = (float)cos(2.0 * 3.14159265358979323846 * fhz * tg);
                u_sig[(size_t)d * 16u + (2u * k + 1u)] = (float)sin(2.0 * 3.14159265358979323846 * fhz * tg);
            }
            memcpy(cal_det + (size_t)d * 128u, det_2d + (size_t)d * 512u + cal_col_off, 128u * sizeof(float));
        }
        if (scar_oblique_projector_fit_2e_f32(cal_det, 256u, 128u, u_sig, 16u, 32u,
                                              SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &proj) == 0 &&
            scar_oblique_projector_apply_2e_f32(&proj, det_2d, 512u, det_cln) == 0) {
            size_t blen = scar_sci2d_encode_to_buf(det_cln, 256u, 512u, &cfg, NULL, blob, cap);
            if (blen > 0u &&
                scar_sci2d_decode_from_buf(blob, blen, NULL, rec2d, 256u * 512u, NULL, NULL) == 256u * 512u) {
                for (uint32_t t = 0u; t < 512u; ++t) {
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        rec1d[(size_t)t * 256u + d] = (double)rec2d[(size_t)d * 512u + t];
                    }
                }
                size_t i0 = (size_t)(win_start_s * 4096.0);
                size_t i1 = (size_t)(win_end_s * 4096.0);
                if (i1 <= det_n && i1 > i0 &&
                    scar_dsp_ligo_whiten_bandpass_f64(rec1d, det_n, psd, 4096u, 4096.0, 35.0, 350.0, w_rec) == 0) {
                    int win_fin = 1;
                    for (size_t wi = i0; wi < i1; ++wi) {
                        if (!scar_isfinite_f32(w_gt[wi]) || !scar_isfinite_f32(w_rec[wi])) {
                            win_fin = 0;
                            break;
                        }
                    }
                    if (win_fin) {
                        double mcos = scar_cosine_similarity_f32_f64(w_gt + i0, w_rec + i0, i1 - i0);
                        double mcx  = (double)(256u * 512u * 4u) / (double)blen;
                        if (scar_isfinite_f64(mcos) && scar_isfinite_f64(mcx)) {
                            *out_merger_cos = mcos;
                            *out_comp_x     = mcx;
                            rc = 0;
                        }
                    }
                }
            }
        }
    }
    scar_oblique_projector_free(&proj);
    free(det_f64); free(w_gt); free(det_2d); free(det_cln); free(u_sig);
    free(cal_det); free(rec2d); free(rec1d); free(w_rec); free(blob);
    return rc;
}

/* Shared Oblique RFI array benchmark core (used by bench-all 9b and standalone rfi-filter) */
static int bench_rfi_core(
    uint32_t n_ant,
    float jammer_amp,
    int run_sk_baseline,
    double* out_sk_cos,
    double* out_amp_or_pct,
    double* out_amp_bi_pct,
    double* out_bi_cos
) {
    const uint32_t n_cal = 2048u;
    const uint32_t n_obs = 4096u;
    float* u_s    = (float*)malloc((size_t)n_ant * sizeof(float));
    float* pulsar = (float*)malloc((size_t)n_obs * sizeof(float));
    float* cal    = (float*)malloc((size_t)n_ant * (size_t)n_cal * sizeof(float));
    float* obs    = (float*)malloc((size_t)n_ant * (size_t)n_obs * sizeof(float));
    float* cln_or = (float*)malloc((size_t)n_ant * (size_t)n_obs * sizeof(float));
    float* cln_bi = (float*)malloc((size_t)n_ant * (size_t)n_obs * sizeof(float));
    ScarObliqueProjector p_or, p_bi;
    memset(&p_or, 0, sizeof(p_or));
    memset(&p_bi, 0, sizeof(p_bi));
    int rc = -1;

    if (u_s && pulsar && cal && obs && cln_or && cln_bi &&
        scar_synth_rfi_array_f32(n_ant, n_cal, n_obs, 0.85f, jammer_amp, u_s, pulsar, cal, obs) == 0 &&
        scar_oblique_projector_fit_2e_f32(cal, n_ant, n_cal, NULL, 0u, 1u,
                                          SCAR_PROJ_MODE_ORTHOGONAL_GOLDEN, 1e-6f, 0.25f, &p_or) == 0 &&
        scar_oblique_projector_fit_2e_f32(cal, n_ant, n_cal, u_s, 1u, 1u,
                                          SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE, 1e-6f, 0.25f, &p_bi) == 0 &&
        scar_oblique_projector_apply_2e_f32(&p_or, obs, n_obs, cln_or) == 0 &&
        scar_oblique_projector_apply_2e_f32(&p_bi, obs, n_obs, cln_bi) == 0) {
        float beam_raw[4096], est_sk[4096], est_bi[4096];
        double dot_p = 0.0, dot_or = 0.0, dot_bi = 0.0;
        for (uint32_t t = 0u; t < n_obs; ++t) {
            double br = 0.0, bo = 0.0, bb = 0.0;
            for (uint32_t d = 0u; d < n_ant; ++d) {
                if (run_sk_baseline) br += (double)u_s[d] * (double)obs[(size_t)d * n_obs + t];
                bo += (double)u_s[d] * (double)cln_or[(size_t)d * n_obs + t];
                bb += (double)u_s[d] * (double)cln_bi[(size_t)d * n_obs + t];
            }
            if (run_sk_baseline) beam_raw[t] = (float)br;
            est_bi[t] = (float)bb;
            dot_p  += (double)pulsar[t] * (double)pulsar[t];
            dot_or += (double)pulsar[t] * (double)(float)bo;
            dot_bi += (double)pulsar[t] * (double)(float)bb;
        }
        rc = 0;
        if (run_sk_baseline) {
            if (nita_gary_sk_zapper(beam_raw, est_sk) != 0) {
                rc = -1;
            } else if (out_sk_cos != NULL) {
                *out_sk_cos = scar_cosine_similarity_f32_f64(pulsar, est_sk, n_obs);
            }
        }
        if (rc == 0) {
            if (out_amp_or_pct != NULL) *out_amp_or_pct = 100.0 * dot_or / fmax(dot_p, 1e-18);
            if (out_amp_bi_pct != NULL) *out_amp_bi_pct = 100.0 * dot_bi / fmax(dot_p, 1e-18);
            if (out_bi_cos != NULL)     *out_bi_cos     = scar_cosine_similarity_f32_f64(pulsar, est_bi, n_obs);
        }
    }
    scar_oblique_projector_free(&p_or);
    scar_oblique_projector_free(&p_bi);
    free(u_s); free(pulsar); free(cal); free(obs); free(cln_or); free(cln_bi);
    return rc;
}

static int bench_sol7_ligo_l1_and_blind_osp(const char* data_dir, Sol7ExtRes* out) {
    memset(out, 0, sizeof(*out));

    /* 7a-L1. LIGO Livingston L1 (10^-19 strain) Behrens-Scharf + VQ4 dual-detector validation */
    if (bench_ligo_detector(data_dir, "ligo_gw150914_l1_4khz_32s.txt.gz",
                            15.25, 15.46, 110.0, 225.0, 0.0,
                            &out->ligo_l1_merger_cos, &out->ligo_l1_comp_x) != 0) {
        return -1;
    }

    /* 7c. Branch C (SCAR_PROJ_MODE_AUTO -> OBLIQUE_BLIND OSP in U_S^perp) under 100x signal coexistence + jammer-free */
    {
        const uint32_t D = 64u, T = 512u;
        float u_s[64], u_j[64], q1[64];
        double ns = 0.0, nq = 0.0, dot = 0.0, nj = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            u_s[d] = (float)cos(2.0 * 3.14159265358979323846 * ((double)d + 0.5) / (double)D);
            ns += (double)u_s[d] * (double)u_s[d];
        }
        for (uint32_t d = 0u; d < D; ++d) u_s[d] /= (float)sqrt(ns);
        for (uint32_t d = 0u; d < D; ++d) {
            q1[d] = (float)sin(2.0 * 3.14159265358979323846 * ((double)d + 0.5) / (double)D);
            dot += (double)u_s[d] * (double)q1[d];
        }
        for (uint32_t d = 0u; d < D; ++d) { q1[d] -= (float)dot * u_s[d]; nq += (double)q1[d] * (double)q1[d]; }
        for (uint32_t d = 0u; d < D; ++d) {
            q1[d] /= (float)sqrt(nq);
            u_j[d] = 0.85f * u_s[d] + sqrtf(1.0f - 0.85f * 0.85f) * q1[d];
            nj += (double)u_j[d] * (double)u_j[d];
        }
        for (uint32_t d = 0u; d < D; ++d) u_j[d] /= (float)sqrt(nj);

        float* cal_coex = (float*)malloc((size_t)D * T * sizeof(float));
        float* cal_nojam = (float*)malloc((size_t)D * T * sizeof(float));
        if (!cal_coex || !cal_nojam) { free(cal_coex); free(cal_nojam); return -1; }
        uint64_t st = 0xD1B54A32D192ED03ULL;
        for (uint32_t t = 0u; t < T; ++t) {
            double tt = (double)t / 64.0;
            float s_t = 100.0f * (float)sin(2.0 * 3.14159265358979323846 * 5.0 * tt);
            float j_t = 1.0f * (float)sin(2.0 * 3.14159265358979323846 * 5.35 * tt);
            for (uint32_t d = 0u; d < D; ++d) {
                cal_coex[(size_t)d * T + t] = u_s[d] * s_t + u_j[d] * j_t;
                st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                float n_th = 1e-3f * (((float)((st * 2685821657736338717ULL) & 0xFFFFu) / 32768.0f) - 1.0f);
                cal_nojam[(size_t)d * T + t] = u_s[d] * s_t + n_th;
            }
        }
        ScarObliqueProjector p_blind, p_nojam;
        memset(&p_blind, 0, sizeof(p_blind));
        memset(&p_nojam, 0, sizeof(p_nojam));
        if (scar_oblique_projector_fit_2e_f32(cal_coex, D, T, u_s, 1u, 1u, SCAR_PROJ_MODE_AUTO, 1e-6f, 0.25f, &p_blind) != 0 ||
            scar_oblique_projector_fit_2e_f32(cal_nojam, D, T, u_s, 1u, 1u, SCAR_PROJ_MODE_AUTO, 1e-6f, 0.25f, &p_nojam) != 0) {
            scar_oblique_projector_free(&p_blind);
            scar_oblique_projector_free(&p_nojam);
            free(cal_coex); free(cal_nojam);
            return -1;
        }
        float jam_in[64], jam_out[64];
        for (uint32_t d = 0u; d < D; ++d) jam_in[d] = 1000.0f * u_j[d];
        if (scar_oblique_projector_apply_2e_f32(&p_blind, jam_in, 1u, jam_out) != 0) {
            scar_oblique_projector_free(&p_blind);
            scar_oblique_projector_free(&p_nojam);
            free(cal_coex); free(cal_nojam);
            return -1;
        }
        double proj_in = 0.0, proj_out = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            proj_in += (double)u_s[d] * (double)jam_in[d];
            proj_out += (double)u_s[d] * (double)jam_out[d];
        }
        out->blind_selected_branch = p_blind.selected_branch;
        out->blind_jammer_amp_ratio = fabs(proj_out) / fmax(fabs(proj_in), 1e-12);
        out->nojam_thermal_gain = (double)p_nojam.max_thermal_gain;

#ifdef SCAR_HAS_METAL
        /* Optional Apple Metal Zero-Copy Oblique Projector benchmark on page-aligned [64 x 4096] (bytesNoCopy) */
        if (scar_metal_is_available() && p_blind.eff_rank > 0u) {
            const uint32_t n_frames = 4096u;
            const size_t n_bytes = (size_t)D * (size_t)n_frames * sizeof(float);
            float* m_in = (float*)scar_aligned_alloc_page(n_bytes);
            float* m_out = (float*)scar_aligned_alloc_page(n_bytes);
            if (!m_in || !m_out) {
                free(m_in); free(m_out);
                scar_oblique_projector_free(&p_blind);
                scar_oblique_projector_free(&p_nojam);
                free(cal_coex); free(cal_nojam);
                return -1;
            }
            for (size_t i = 0u; i < (size_t)D * n_frames; ++i) m_in[i] = cal_coex[i % ((size_t)D * T)];
            if (scar_metal_oblique_proj_apply_zerocopy(p_blind.u_j, p_blind.u_tilde_j, m_in, m_out, D, n_frames, p_blind.eff_rank) != 0) {
                free(m_in); free(m_out);
                scar_oblique_projector_free(&p_blind);
                scar_oblique_projector_free(&p_nojam);
                free(cal_coex); free(cal_nojam);
                return -1;
            }
            const int runs = 10;
            double tm0 = scar_monotonic_seconds();
            for (int r = 0; r < runs; ++r) {
                if (scar_metal_oblique_proj_apply_zerocopy(p_blind.u_j, p_blind.u_tilde_j, m_in, m_out, D, n_frames, p_blind.eff_rank) != 0) {
                    free(m_in); free(m_out);
                    scar_oblique_projector_free(&p_blind);
                    scar_oblique_projector_free(&p_nojam);
                    free(cal_coex); free(cal_nojam);
                    return -1;
                }
            }
            double dt = (scar_monotonic_seconds() - tm0) / (double)runs;
            out->metal_proj_available = 1;
            out->metal_proj_ms = dt * 1e3;
            out->metal_proj_mbs = ((double)n_bytes / 1e6) / fmax(dt, 1e-9);
            free(m_in);
            free(m_out);
        }
#endif
        scar_oblique_projector_free(&p_blind);
        scar_oblique_projector_free(&p_nojam);
        free(cal_coex);
        free(cal_nojam);
    }
    return 0;
}

typedef struct {
    int    tohoku_stalta_peak_delta;
    double tohoku_stalta_cos;
    double burgers_vq4_x;
    double burgers_vq4_rmse;
    double burgers_vq4_top32;
    double burgers_e8_x;
    double burgers_e8_rmse;
    size_t bb50k_delta_bytes;
    uint64_t bb50k_faults_total;
    uint64_t bb50k_scache_captured;
    double bb50k_scache_early_cos;
    int    bb50k_ring512_early_retained;
} Sol8LabRes;

static int bench_sol8_dsp_and_controlled_labs(const char* data_dir, Sol8LabRes* out) {
    memset(out, 0, sizeof(*out));

    /* 8a. Seismic P-Wave STA/LTA Trigger Preservation on IRIS Tohoku Mw 9.1 (20 Hz: 2s/20s = 40/400 samples) */
    if (bench_seismic_stalta(data_dir, "iris_anmo_tohoku_2011_bh3.geocsv", 10000u, 40u, 400u,
                             &out->tohoku_stalta_peak_delta, &out->tohoku_stalta_cos) != 0) {
        return -1;
    }

    /* 8b. 2D Burgers Supersonic Shockwave PDE [256x256] (Zero-Gaussian) */
    {
        const uint32_t N = 256u;
        const size_t numel = (size_t)N * (size_t)N;
        float* field = (float*)malloc(numel * sizeof(float));
        float* rec = (float*)malloc(numel * sizeof(float));
        if (!field || !rec || scar_synth_burgers_2d_f32(N, N, 20u, field) != 0) {
            free(field); free(rec);
            return -1;
        }
        for (int m = 0; m < 2; ++m) {
            ScarSci2DConfig cfg;
            scar_sci2d_default_config(&cfg, (m == 0) ? SCAR_SCI2D_CODEC_D4_VQ4 : SCAR_SCI2D_CODEC_GOSSET_E8);
            cfg.max_scar_rank = (m == 0) ? 16u : 8u;
            cfg.max_point_spikes = (m == 0) ? 256u : 128u;
            size_t cap = scar_sci2d_max_encoded_bytes(N, N, &cfg);
            uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc64(cap) : NULL;
            if (!blob) {
                free(field); free(rec);
                return -1;
            }
            size_t blen = scar_sci2d_encode_to_buf(field, N, N, &cfg, NULL, blob, cap);
            if (blen == 0u || scar_sci2d_decode_from_buf(blob, blen, NULL, rec, numel, NULL, NULL) != numel) {
                free(blob); free(field); free(rec);
                return -1;
            }
            if (m == 0) {
                out->burgers_vq4_x = (double)(numel * sizeof(float)) / (double)blen;
                out->burgers_vq4_rmse = calc_rmse_f32(field, rec, numel);
                out->burgers_vq4_top32 = calc_top32_peak_err_f32(field, rec, numel);
                if (!scar_isfinite_f64(out->burgers_vq4_x) ||
                    !scar_isfinite_f64(out->burgers_vq4_rmse) ||
                    !scar_isfinite_f64(out->burgers_vq4_top32)) {
                    free(blob); free(field); free(rec);
                    return -1;
                }
            } else {
                out->burgers_e8_x = (double)(numel * sizeof(float)) / (double)blen;
                out->burgers_e8_rmse = calc_rmse_f32(field, rec, numel);
                if (!scar_isfinite_f64(out->burgers_e8_x) || !scar_isfinite_f64(out->burgers_e8_rmse)) {
                    free(blob); free(field); free(rec);
                    return -1;
                }
            }
            free(blob);
        }
        free(field);
        free(rec);
    }

    /* 8c. 50,000-Frame Black-Box Telemetry Stream (16 ch): SCache O(1) vs O(T) Ring-512 */
    {
        const uint32_t C = 16u, T = 50000u;
        float* stream = (float*)malloc((size_t)T * (size_t)C * sizeof(float));
        uint8_t* is_flt = (uint8_t*)malloc(T);
        if (!stream || !is_flt || scar_synth_telemetry_50k_f32(C, T, stream, is_flt) != 0) {
            free(stream); free(is_flt);
            return -1;
        }
        ScarPhysicalSCacheConfig sc_cfg;
        scar_phys_scache_default_config(&sc_cfg, C, 16u);
        sc_cfg.surprise_threshold = 3.5f;
        ScarPhysicalSCacheO1 sc = {0};
        if (scar_phys_scache_init(&sc, &sc_cfg) != 0) {
            free(stream); free(is_flt);
            return -1;
        }
        size_t alloc0 = sc.total_allocated_bytes;
        int64_t first_flt_t = -1;
        uint64_t flt_cnt = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            if (is_flt[t]) {
                if (first_flt_t < 0) first_flt_t = (int64_t)t;
                flt_cnt++;
            }
            scar_phys_scache_ingest_f32(&sc, stream + (size_t)t * C, (int64_t)t, NULL);
        }
        out->bb50k_delta_bytes = sc.total_allocated_bytes - alloc0;
        out->bb50k_faults_total = flt_cnt;
        out->bb50k_scache_captured = sc.anomalies_captured;
        /* Fixed 512-frame circular ring only retains [T-512 .. T-1], losing all early faults */
        out->bb50k_ring512_early_retained = (first_flt_t >= (int64_t)(T - 512u)) ? 1 : 0;
        if (out->bb50k_delta_bytes != 0u || first_flt_t < 0) {
            scar_phys_scache_free(&sc);
            free(stream);
            free(is_flt);
            return -1;
        }
        uint8_t m16[16];
        for (int c = 0; c < 16; ++c) m16[c] = ((c & 1) == 0) ? 1u : 0u;
        float rec[16], gt_o[8], rc_o[8];
        const float* gt_f = stream + (size_t)first_flt_t * C;
        if (scar_phys_scache_recall_partial_f32(&sc, gt_f, m16, 1, rec) != 0) {
            scar_phys_scache_free(&sc);
            free(stream);
            free(is_flt);
            return -1;
        }
        for (int k = 0; k < 8; ++k) { gt_o[k] = gt_f[2 * k + 1]; rc_o[k] = rec[2 * k + 1]; }
        out->bb50k_scache_early_cos = scar_cosine_similarity_f32_f64(gt_o, rc_o, 8u);
        scar_phys_scache_free(&sc);
        free(stream);
        free(is_flt);
    }
    return 0;
}

/* ============================================================================
 * 3c. Modern Era v3 (Current-Generation Flagship Archives, 2021-2026 — 9 Files)
 *     Runs alongside Legacy/Outdated v2 Baseline (16 files kept intact).
 * ============================================================================ */

typedef struct {
    int                   present;
    ScarManifestAuditResult man_v3;
    /* 1. JWST MIRI F1000W 2D [295x294] (MEF SCI, DATE-OBS 2026-04-29) */
    uint64_t              jwst2d_shape[2];
    Field2DAuditRes       jwst2d;
    size_t                jwst2d_nan_total;
    size_t                jwst2d_nan_kept_vq4;
    double                jwst2d_nan_vq4_x;
    double                jwst2d_nan_vq4_fin_rmse;
    size_t                jwst2d_nan_kept_e8_0sp;
    double                jwst2d_nan_e8_0sp_x;
    /* 2. JWST MIRI MRS Ch4-SHORT 3D IFU Spectral Cube [544x35x33] (MEF SCI, commissioning 2022-04-13) */
    uint64_t              jwst3d_shape[3];
    double                jwst3d_comp_x;
    double                jwst3d_rmse;
    double                jwst3d_fin_rmse;
    double                jwst3d_top32_peak;
    double                jwst3d_strip_us;
    /* 3. SRG/eROSITA eRASS1 DR1 O VII 0.534-0.616 keV Western Half-Sky [2100x2100] */
    uint64_t              erosita_shape[2];
    Field2DAuditRes       erosita;
    size_t                erosita_nan_total;
    size_t                erosita_nan_kept_e8_0sp;
    double                erosita_nan_e8_0sp_x;
    double                erosita_nan_e8_0sp_fin_rmse;
    Sol3MetalRes          erosita_metal;
    /* 4. NOAA OISST v2.1 1991-2020 Monthly Climatology [12x360x720] + lsmask */
    uint64_t              noaa21_shape[3];
    double                noaa21_comp_x;
    double                noaa21_ocean_rmse;
    double                noaa21_land_bleed;
    double                noaa21_strip_us;
    /* 5. EarthScope NGF 2024 Mw 7.5 Noto Peninsula (IU.MAJO BHZ/BH1/BH2, 40 Hz) */
    Field2DAuditRes       noto;
    int                   noto_stalta_trigger_delta;
    double                noto_stalta_cos;
    /* 6. LIGO GWOSC O4a GW230529_181500 (L1) + GWTC-3 GW200129_065458 (H1+L1) */
    double                gw230529_l1_cos;
    double                gw230529_l1_comp_x;
    double                gw230529_szr6_f64_x;
    double                gw230529_szr6_f64_rel_rmse;
    double                gw200129_h1_cos;
    double                gw200129_h1_comp_x;
    double                gw200129_l1_cos;
    double                gw200129_l1_comp_x;
} ModernV3AuditRes;

static int bench_modern_v3_suite(const char* data_dir, ModernV3AuditRes* out) {
    memset(out, 0, sizeof(*out));
    char pbuf[1024];
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, "manifest_modern_v3_sha256.json") != 0) return -1;
    /* Law 10 fail-closed: treat v3 manifest as absent ONLY on genuine lstat ENOENT */
    if (scar_file_is_absent_enoent(pbuf)) {
        return 0;
    }
    if (scar_physics_verify_manifest_sha256(data_dir, pbuf, &out->man_v3) != 0) {
        fprintf(stderr, "[FAIL] Modern Era v3 SHA-256 manifest verification failed (%u/%u matched)\n",
                out->man_v3.files_verified, out->man_v3.files_expected);
        return -1;
    }
    out->present = 1;

    /* V3-1. NASA/ESA/CSA JWST MIRI F1000W 2D [295x294] (MEF SCI, 2026-04-29) */
    if (bench_audit_2d_fits(data_dir, "jwst_miri_f1000w_i2d.fits", "jwst2d",
                            16u, 512u, 8u, 256u, 5.0, out->jwst2d_shape, &out->jwst2d) != 0 ||
        bench_raw_nan_fits_2pass(data_dir, "jwst_miri_f1000w_i2d.fits",
                                 &out->jwst2d_nan_total, &out->jwst2d_nan_kept_vq4,
                                 &out->jwst2d_nan_vq4_x, &out->jwst2d_nan_vq4_fin_rmse,
                                 &out->jwst2d_nan_kept_e8_0sp, &out->jwst2d_nan_e8_0sp_x) != 0) {
        return -1;
    }

    /* V3-2. NASA/ESA/CSA JWST MIRI MRS Ch4-SHORT 3D IFU Spectral Cube [544x35x33] (MEF SCI) */
    if (bench_nd_cube_fits(data_dir, "jwst_miri_mrs_ch4_s3d.fits", 18u, 2048u,
                           out->jwst3d_shape, &out->jwst3d_comp_x, &out->jwst3d_rmse,
                           &out->jwst3d_fin_rmse, &out->jwst3d_top32_peak, &out->jwst3d_strip_us) != 0) {
        return -1;
    }

    /* V3-3. MPE SRG/eROSITA eRASS1 DR1 O VII 0.534-0.616 keV Western Half-Sky X-Ray [2100x2100] */
    if (bench_audit_2d_fits(data_dir, "erosita_dr1_ovii_tm8_ratesmap.fits", "erosita",
                            16u, 512u, 12u, 256u, 0.0, out->erosita_shape, &out->erosita) != 0 ||
        bench_raw_nan_fits_audit(data_dir, "erosita_dr1_ovii_tm8_ratesmap.fits", SCAR_SCI2D_CODEC_GOSSET_E8, 8u, 0u,
                                 &out->erosita_nan_total, &out->erosita_nan_kept_e8_0sp,
                                 &out->erosita_nan_e8_0sp_x, &out->erosita_nan_e8_0sp_fin_rmse) != 0 ||
        bench_metal_gather_fits(data_dir, "erosita_dr1_ovii_tm8_ratesmap.fits", "erosita", &out->erosita_metal) != 0) {
        return -1;
    }

    /* V3-4. NOAA/NCEI OISST v2.1 1991-2020 Monthly Climatology [12x360x720] + matched lsmask */
    if (bench_noaa_oisst_3d(data_dir, "noaa_oisst_v21_ltm_1991_2020.nc",
                            "noaa_oisst_v21_lsmask.nc", "lsmask",
                            6u, 512u,
                            out->noaa21_shape, &out->noaa21_comp_x,
                            &out->noaa21_ocean_rmse, &out->noaa21_land_bleed,
                            &out->noaa21_strip_us) != 0) {
        return -1;
    }

    /* V3-5. EarthScope NGF 2024-01-01 Mw 7.5 Noto Peninsula Seismogram (IU.MAJO, 40 Hz: 2s/20s = 80/800 samples) */
    if (bench_audit_geocsv_3axis(data_dir, "earthscope_majo_noto_2024_bh3.geocsv", "noto2024",
                                 2000u, 100000.0, &out->noto) != 0 ||
        bench_seismic_stalta(data_dir, "earthscope_majo_noto_2024_bh3.geocsv", 2000u, 80u, 800u,
                             &out->noto_stalta_trigger_delta, &out->noto_stalta_cos) != 0) {
        return -1;
    }

    /* V3-6. LIGO GWOSC O4a GW230529_181500 (NS-BH: 160-350 Hz chirp, post-merger [20..28s] cal) + GWTC-3 GW200129 (BBH) */
    if (bench_ligo_detector(data_dir, "ligo_gw230529_o4a_l1_4khz_32s.txt.gz",
                            15.45, 15.75, 160.0, 350.0, 20.0,
                            &out->gw230529_l1_cos, &out->gw230529_l1_comp_x) != 0 ||
        bench_szr6_f64_ligo_file(data_dir, "ligo_gw230529_o4a_l1_4khz_32s.txt.gz",
                                 &out->gw230529_szr6_f64_x, &out->gw230529_szr6_f64_rel_rmse) != 0 ||
        bench_ligo_detector(data_dir, "ligo_gw200129_gwtc3_h1_4khz_32s.txt.gz",
                            15.20, 15.45, 110.0, 225.0, 0.0,
                            &out->gw200129_h1_cos, &out->gw200129_h1_comp_x) != 0 ||
        bench_ligo_detector(data_dir, "ligo_gw200129_gwtc3_l1_4khz_32s.txt.gz",
                            15.20, 15.45, 110.0, 225.0, 0.0,
                            &out->gw200129_l1_cos, &out->gw200129_l1_comp_x) != 0) {
        return -1;
    }

    return 0;
}

/* ============================================================================
 * 4. Complete Legacy/Outdated v2 (16 Files) + Modern Era v3 (9 Files) Benchmark
 * ============================================================================ */

static int run_bench_all(const char* data_dir, const char* out_txt_path, const char* out_stel_path) {
    double t_start = scar_monotonic_seconds();
    char pbuf[1024];

    printf("================================================================================\n");
    printf("SOVEREIGN NATIVE C11/SIMD/METAL PHYSICS LAB BENCHMARK\n");
    printf("  Section A: LEGACY / OUTDATED BASELINE (v2 — 16 files, preserved for continuity)\n");
    printf("  Section B: MODERN ERA (v3 — Current-Generation Flagship Archives, 2021-2026, 9 files)\n");
    printf("================================================================================\n");

    /* [0/9] SHA-256 Verification of Legacy/Outdated v2 Baseline (16 Public Scientific Files) */
    if (fmt_path(pbuf, sizeof(pbuf), data_dir, "manifest_expanded_v2_sha256.json") != 0) {
        fprintf(stderr, "[FAIL] manifest path overflow\n");
        return 1;
    }
    ScarManifestAuditResult man;
    if (scar_physics_verify_manifest_sha256(data_dir, pbuf, &man) != 0) {
        fprintf(stderr, "[FAIL] SHA-256 manifest verification failed (%u/%u matched)\n",
                man.files_verified, man.files_expected);
        return 1;
    }
    printf("[0/9] Legacy/Outdated v2 Baseline: Verified %u/%u public files (%.2f MB, 100%% SHA-256 OK)\n",
           man.files_verified, man.files_expected, (double)man.total_verified_bytes / 1e6);

    /* [1/9] Solution 1: .scar v6 1D & SC2DSCAR v3 Core Bilateral Ruiz (0-malloc arena) */
    printf("\n[1/9] Solution 1 — .scar v6 1D & SC2DSCAR v3 Core Bilateral Ruiz (Legacy/Outdated v2)...\n");
    Sol1CoreRes s1_res;
    if (bench_sol1_core_v6_v3(data_dir, &s1_res) != 0) {
        fprintf(stderr, "[FAIL] Solution 1 (.scar v6 1D / SC2DSCAR v3)\n");
        return 1;
    }
    printf("  1a. .scar v6 1D (Tohoku BHZ 65k): VQ4 %.2fx | E8 %.2fx\n",
           s1_res.v6_1d_vq4_x, s1_res.v6_1d_e8_x);
    printf("  1b. SC2DSCAR v3 Bilateral Ruiz [32x77, 1e-12 vs 1e+6]: %.2fx (row0 1e-12 rel_rmse=%.5f)\n",
           s1_res.v3_het_x, s1_res.v3_het_row0_rel_rmse);
    printf("  1c. SC2DSCAR v3 Bilateral Ruiz (NASA Spitzer [513x1025]): %.2fx (RMSE=%.4f)\n",
           s1_res.v3_spitzer_x, s1_res.v3_spitzer_rmse);

    /* [2/9] Solution 2 & [3/9] Solution 3: SC2DSCAR v2 2D Fields + ADAPTIVE_D4 + POPCNT_NANMASK + Gather O(1) */
    printf("\n[2/9] Solution 2 — SC2DSCAR v2 2D Biorthogonal Fields (Legacy/Outdated v2)...\n");

    /* 1. NASA Spitzer IRAC */
    Field2DAuditRes r_spitzer;
    {
        uint64_t sh[2] = {0ULL, 0ULL};
        if (bench_audit_2d_fits(data_dir, "spitzer_irac.fits", "spitzer",
                                16u, 512u, 8u, 256u, 12.0, sh, &r_spitzer) != 0) {
            fprintf(stderr, "[FAIL] Spitzer audit\n");
            return 1;
        }
        printf("  1. NASA Spitzer [%llu x %llu]: VQ4 %.2fx (RMSE=%.4f, %.3f us O(1)) | E8 %.2fx (RMSE=%.4f, %.3f us O(1)) | L_inf max=%.4f <= 12.0 (%.2fx%s)\n",
               (unsigned long long)sh[0], (unsigned long long)sh[1],
               r_spitzer.vq4_comp_x, r_spitzer.vq4_rmse, r_spitzer.vq4_mmap_o1_us,
               r_spitzer.e8_comp_x, r_spitzer.e8_rmse, r_spitzer.e8_mmap_o1_us,
               r_spitzer.linf_max_err, r_spitzer.linf_comp_x,
               r_spitzer.linf_raw_bypass ? ", RAW_BYPASS" : "");
    }

    /* 2. CSO Bolocam Sgr A* */
    Field2DAuditRes r_bolocam;
    {
        uint64_t sh[2] = {0ULL, 0ULL};
        if (bench_audit_2d_fits(data_dir, "gc_bolocam_gps.fits", "bolocam",
                                16u, 512u, 8u, 256u, 0.0, sh, &r_bolocam) != 0) {
            fprintf(stderr, "[FAIL] Bolocam audit\n");
            return 1;
        }
        printf("  2. CSO Bolocam [%llu x %llu]: VQ4 %.2fx (RMSE=%.5f, peak=%.5f) | E8 %.2fx (RMSE=%.5f, zero_bleed=%.6f)\n",
               (unsigned long long)sh[0], (unsigned long long)sh[1],
               r_bolocam.vq4_comp_x, r_bolocam.vq4_rmse, r_bolocam.vq4_top32_peak,
               r_bolocam.e8_comp_x, r_bolocam.e8_rmse, r_bolocam.zero_pixel_max_bleed);
    }

    /* 3. ROSAT All-Sky X-Ray */
    Field2DAuditRes r_rosat;
    {
        uint64_t sh[2] = {0ULL, 0ULL};
        if (bench_audit_2d_fits(data_dir, "rosat_allsky_xray.fits", "rosat",
                                16u, 256u, 12u, 256u, 0.0, sh, &r_rosat) != 0) {
            fprintf(stderr, "[FAIL] ROSAT audit\n");
            return 1;
        }
        printf("  3. ROSAT X-Ray [%llu x %llu]: VQ4 %.2fx (RMSE=%.4f, peak=%.4f) | E8 %.2fx (RMSE=%.4f, peak=%.4f, zero_bleed=%.6f)\n",
               (unsigned long long)sh[0], (unsigned long long)sh[1],
               r_rosat.vq4_comp_x, r_rosat.vq4_rmse, r_rosat.vq4_top32_peak,
               r_rosat.e8_comp_x, r_rosat.e8_rmse, r_rosat.e8_top32_peak, r_rosat.zero_pixel_max_bleed);
    }

    /* 4. IRIS Tohoku 3-Axis Seismogram [336 x 640] (3 * 71680 = 215040) */
    Field2DAuditRes r_tohoku;
    if (bench_audit_geocsv_3axis(data_dir, "iris_anmo_tohoku_2011_bh3.geocsv", "tohoku",
                                 10000u, 5000.0, &r_tohoku) != 0) {
        fprintf(stderr, "[FAIL] Tohoku audit\n");
        return 1;
    }
    printf("  6. IRIS Tohoku Mw 9.1 [336 x 640]: VQ4 %.2fx (RMSE=%.1f) | E8 %.2fx (RMSE=%.1f) | L_inf max=%.2f <= 5000 (%.2fx%s)\n",
           r_tohoku.vq4_comp_x, r_tohoku.vq4_rmse, r_tohoku.e8_comp_x, r_tohoku.e8_rmse,
           r_tohoku.linf_max_err, r_tohoku.linf_comp_x,
           r_tohoku.linf_raw_bypass ? ", RAW_BYPASS" : "");

    /* 5. MIT-BIH 119 Holter ECG [2030 x 640] (rows 0..1014 pure MLII, rows 1015..2029 pure V1) */
    Field2DAuditRes r_ecg;
    {
        ScarWfdbRecord mit = {0};
        char p_hea[1024], p_dat[1024], p_atr[1024];
        if (fmt_path(p_hea, sizeof(p_hea), data_dir, "mitbih_119.hea") != 0 ||
            fmt_path(p_dat, sizeof(p_dat), data_dir, "mitbih_119.dat") != 0 ||
            fmt_path(p_atr, sizeof(p_atr), data_dir, "mitbih_119.atr") != 0 ||
            scar_io_load_wfdb212(p_hea, p_dat, p_atr, &mit) != 0) {
            fprintf(stderr, "[FAIL] MIT-BIH load\n");
            return 1;
        }
        const size_t n_ecg = 1015u * 640u;
        if (mit.num_samples < n_ecg) {
            fprintf(stderr, "[FAIL] MIT-BIH insufficient samples (%zu < %zu)\n", mit.num_samples, n_ecg);
            scar_wfdb_record_free(&mit);
            return 1;
        }
        float* ecg_2d = (float*)malloc(2u * n_ecg * sizeof(float));
        if (!ecg_2d) {
            fprintf(stderr, "[FAIL] MIT-BIH alloc\n");
            scar_wfdb_record_free(&mit);
            return 1;
        }
        memcpy(ecg_2d, mit.mlii, n_ecg * sizeof(float));
        memcpy(ecg_2d + n_ecg, mit.v1, n_ecg * sizeof(float));
        if (audit_2d_field("mitbih", ecg_2d, 2030u, 640u, 16u, 512u, 12u, 256u, 0.050, &r_ecg) != 0) {
            fprintf(stderr, "[FAIL] MIT-BIH audit\n");
            free(ecg_2d);
            scar_wfdb_record_free(&mit);
            return 1;
        }
        printf("  7. MIT-BIH 119 Holter [2030 x 640]: VQ4 %.2fx (SNR=%.2f dB) | E8 %.2fx | IEC +-50 uV max=%.5f mV (%.2fx%s)\n",
               r_ecg.vq4_comp_x, r_ecg.vq4_snr_db, r_ecg.e8_comp_x,
               r_ecg.linf_max_err, r_ecg.linf_comp_x,
               r_ecg.linf_raw_bypass ? ", RAW_BYPASS" : "");
        free(ecg_2d);
        scar_wfdb_record_free(&mit);
    }

    /* Solution 2b: ADAPTIVE_D4 + Raw-NaN POPCNT_NANMASK (0-spike & VQ4) */
    Sol2ExtRes s2_ext;
    if (bench_sol2_adaptive_and_raw_nan(data_dir, &s2_ext) != 0) {
        fprintf(stderr, "[FAIL] Solution 2b (ADAPTIVE_D4 / POPCNT_NANMASK)\n");
        return 1;
    }
    printf("  2b. ADAPTIVE_D4 (Spitzer): %.2fx (RMSE=%.4f) | POPCNT_NANMASK Raw FITS: Bolocam %zu/%zu NaNs (VQ4 %.2fx fin_rmse=%.5f | E8 0-sp %.2fx), Spitzer %zu/%zu NaNs\n",
           s2_ext.spitzer_adap_d4_x, s2_ext.spitzer_adap_d4_rmse,
           s2_ext.bolocam_nan_kept_vq4, s2_ext.bolocam_nan_total,
           s2_ext.bolocam_nan_vq4_x, s2_ext.bolocam_nan_vq4_fin_rmse,
           s2_ext.bolocam_nan_e8_0sp_x, s2_ext.spitzer_nan_kept_e8, s2_ext.spitzer_nan_total);

    /* [3/9] Solution 3: ScarBlockViewV6 Zero-Copy mmap Gather O(1) (CPU C11 + Optional Apple Metal Zero-Copy) */
    printf("\n[3/9] Solution 3 — ScarBlockViewV6 Zero-Copy mmap Gather O(1) (Legacy v2 Spitzer)...\n");
    Sol3MetalRes s3_mtl;
    if (bench_metal_gather_fits(data_dir, "spitzer_irac.fits", "spitzer", &s3_mtl) != 0) {
        fprintf(stderr, "[FAIL] Solution 3 (Metal Zero-Copy gather)\n");
        return 1;
    }
    if (s3_mtl.metal_available) {
        printf("  3a. Spitzer [Legacy/Outdated v2] O(1) mmap Gather: CPU C11 E8=%.3f us/blk, VQ4=%.3f us/blk | Apple Metal Zero-Copy (4096 blk batch): E8=%.3f us/blk (%.1f MB/s), VQ4=%.3f us/blk (%.1f MB/s)\n",
               r_spitzer.e8_mmap_o1_us, r_spitzer.vq4_mmap_o1_us,
               s3_mtl.metal_e8_us_per_blk, s3_mtl.metal_e8_mbs,
               s3_mtl.metal_vq4_us_per_blk, s3_mtl.metal_vq4_mbs);
    } else {
        printf("  3a. Spitzer [Legacy/Outdated v2] O(1) mmap Gather: CPU C11 E8=%.3f us/blk, VQ4=%.3f us/blk (Metal GPU unavailable on host)\n",
               r_spitzer.e8_mmap_o1_us, r_spitzer.vq4_mmap_o1_us);
    }

    /* [4/9] Solution 4: SCARNDv1 3D/N-D Spectral-Tucker & O(k_spec) Voxel Strip Read (Legacy v2) */
    printf("\n[4/9] Solution 4 — SCARNDv1 3D/N-D Spectral-Tucker & O(k_spec) Voxel Strip Read (Legacy/Outdated v2)...\n");
    double fc_rmse = 0.0, fc_peak = 0.0, fc_comp = 0.0, fc_strip_us = 0.0;
    {
        uint64_t fc_sh[3] = {0ULL, 0ULL, 0ULL};
        if (bench_nd_cube_fits(data_dir, "l1448_13co.fits", 18u, 2048u,
                               fc_sh, &fc_comp, &fc_rmse, NULL, &fc_peak, &fc_strip_us) != 0) {
            fprintf(stderr, "[FAIL] FCRAO SCARNDv1 audit\n");
            return 1;
        }
        printf("  4. FCRAO 3D Cube [Legacy/Outdated v2] [%llu x %llu x %llu]: SCARNDv1 %.2fx (RMSE=%.5f K, top32_peak=%.4f K, O(k_spec) strip=%.3f us)\n",
               (unsigned long long)fc_sh[0], (unsigned long long)fc_sh[1], (unsigned long long)fc_sh[2],
               fc_comp, fc_rmse, fc_peak, fc_strip_us);
    }

    /* 5. NOAA OISST v2 3D Ocean SST [12, 180, 360] + Landmask (Legacy/Outdated v2) */
    double noaa_ocean_rmse = 0.0, noaa_comp = 0.0, land_bleed = 0.0, noaa_strip_us = 0.0;
    {
        uint64_t noaa_sh[3] = {0ULL, 0ULL, 0ULL};
        if (bench_noaa_oisst_3d(data_dir, "noaa_oisst_v2_ltm.nc", "noaa_oisst_v2_lsmask.nc", "mask",
                                6u, 256u, noaa_sh, &noaa_comp, &noaa_ocean_rmse, &land_bleed, &noaa_strip_us) != 0) {
            fprintf(stderr, "[FAIL] NOAA OISST v2 SCARNDv1 audit\n");
            return 1;
        }
        printf("  5. NOAA OISST v2 3D [Legacy/Outdated v2] [%llu x %llu x %llu]: SCARNDv1 %.2fx (Ocean RMSE=%.4f C, Land/Antarctica bleed=%.6f C, strip=%.3f us)\n",
               (unsigned long long)noaa_sh[0], (unsigned long long)noaa_sh[1], (unsigned long long)noaa_sh[2],
               noaa_comp, noaa_ocean_rmse, land_bleed, noaa_strip_us);
    }

    /* [5/9] Solution 5: SZR6 v2 14-Dtype Strided Zarr v3 (F64 LIGO, C64 FFT, I64 BE, Strided In-Place) */
    printf("\n[5/9] Solution 5 — SZR6 v2 14-Dtype Strided Zarr v3 (Legacy/Outdated v2)...\n");
    Sol5Szr6Res s5_res;
    if (bench_sol5_szr6_multidtype(data_dir, &s5_res) != 0) {
        fprintf(stderr, "[FAIL] Solution 5 (SZR6 v2 multi-dtype)\n");
        return 1;
    }
    printf("  5a. SZR6 v2 F64 (LIGO H1 10^-19 double [256x512]): %.2fx (rel_rmse=%.5f) | C64 FFT [256x256]: %.2fx (rel_rmse=%.5f) | I64 BE=%s | Strided-InPlace=%s\n",
           s5_res.f64_ligo_x, s5_res.f64_ligo_rel_rmse,
           s5_res.c64_fft_x, s5_res.c64_fft_rel_rmse,
           s5_res.i64_be_lossless_ok ? "EXACT" : "FAIL",
           s5_res.strided_inplace_ok ? "EXACT" : "FAIL");

    /* [6/9] Solution 6: Streaming O(1) Physical SCache + .uscar v2 Online RRR + GDPR 0x00 Wipe */
    printf("\n[6/9] Solution 6 — O(1) Physical SCache (delta_bytes == 0), MIT-BIH 444 PVCs, .uscar v2 RRR & GDPR 0x00...\n");

    /* Verify resting baselines S001R01 (eyes-open) & S001R02 (eyes-closed) so 16/16 SHA-256 files are actively audited */
    size_t eeg_rest_frames = 0u;
    {
        const char* rest_files[2] = {"physionet_s001r01_eyes_open.edf", "physionet_s001r02_eyes_closed.edf"};
        for (int rf = 0; rf < 2; ++rf) {
            ScarPhysicsTensorF32 rt = {0};
            if (fmt_path(pbuf, sizeof(pbuf), data_dir, rest_files[rf]) != 0 ||
                scar_io_load_edf_f32(pbuf, 64u, &rt) != 0 || rt.ndim != 2u || rt.shape[0] != 64u) {
                fprintf(stderr, "[FAIL] EEG resting baseline load (%s)\n", rest_files[rf]);
                scar_physics_tensor_free(&rt);
                return 1;
            }
            eeg_rest_frames += (size_t)rt.shape[1];
            scar_physics_tensor_free(&rt);
        }
    }

    /* 8a. PhysioNet S001R04 64-Channel Cortical EEG */
    double eeg_bi_cos = 0.0, eeg_or_cos = 0.0, eeg_fd_cos = 0.0;
    size_t eeg_n_anom = 0u, eeg_delta_b = 0u;
    {
        ScarPhysicsTensorF32 eeg = {0};
        if (fmt_path(pbuf, sizeof(pbuf), data_dir, "physionet_s001r04_motor_task.edf") != 0 ||
            scar_io_load_edf_f32(pbuf, 64u, &eeg) != 0 ||
            eeg.ndim != 2u || eeg.shape[0] != 64u || eeg.shape[1] <= 32u) {
            fprintf(stderr, "[FAIL] EEG load\n");
            scar_physics_tensor_free(&eeg);
            return 1;
        }
        size_t t_eeg = (size_t)eeg.shape[1];
        float* z_eeg = (float*)malloc(t_eeg * 64u * sizeof(float));
        float* eeg_surp = (float*)calloc(t_eeg, sizeof(float));
        if (!z_eeg || !eeg_surp) {
            fprintf(stderr, "[FAIL] EEG alloc\n");
            free(z_eeg); free(eeg_surp); scar_physics_tensor_free(&eeg);
            return 1;
        }
        for (uint32_t c = 0u; c < 64u; ++c) {
            double mu = 0.0, s2 = 0.0;
            size_t cal_n = (t_eeg > 3200u) ? 3200u : t_eeg;
            for (size_t t = 0u; t < cal_n; ++t) mu += (double)eeg.data[(size_t)c * t_eeg + t];
            mu /= (double)cal_n;
            for (size_t t = 0u; t < cal_n; ++t) { double d = (double)eeg.data[(size_t)c * t_eeg + t] - mu; s2 += d * d; }
            double sd = fmax(1e-5, sqrt(s2 / (double)cal_n));
            for (size_t t = 0u; t < t_eeg; ++t) z_eeg[t * 64u + c] = (float)(((double)eeg.data[(size_t)c * t_eeg + t] - mu) / sd);
        }
        ScarPhysicalSCacheConfig sc_cfg;
        scar_phys_scache_default_config(&sc_cfg, 64u, 48u);
        sc_cfg.surprise_threshold = 3.0f;
        ScarPhysicalSCacheO1 sc_eeg = {0};
        BenchFrequentDirections fd_eeg = {0};
        if (scar_phys_scache_init(&sc_eeg, &sc_cfg) != 0 || fd_init(&fd_eeg, 64u, 48u) != 0) {
            fprintf(stderr, "[FAIL] EEG SCache/FD init\n");
            fd_free(&fd_eeg); scar_phys_scache_free(&sc_eeg);
            free(eeg_surp); free(z_eeg); scar_physics_tensor_free(&eeg);
            return 1;
        }
        size_t eeg_bytes_before = sc_eeg.total_allocated_bytes;
        for (size_t t = 0u; t < t_eeg; ++t) {
            eeg_surp[t] = scar_phys_scache_ingest_f32(&sc_eeg, z_eeg + t * 64u, (int64_t)t, NULL);
            if (fd_ingest(&fd_eeg, z_eeg + t * 64u) != 0) {
                fprintf(stderr, "[FAIL] EEG FD ingest OOM\n");
                fd_free(&fd_eeg); scar_phys_scache_free(&sc_eeg);
                free(eeg_surp); free(z_eeg); scar_physics_tensor_free(&eeg);
                return 1;
            }
        }
        uint8_t even_mask64[64];
        for (int c = 0; c < 64; ++c) even_mask64[c] = ((c & 1) == 0) ? 1u : 0u;
        double eeg_bi_sum = 0.0, eeg_orth_sum = 0.0, eeg_fd_sum = 0.0;
        for (size_t t = 32u; t < t_eeg; ++t) {
            if (eeg_surp[t] > 3.0f) {
                float rec_bi[64], rec_or[64], rec_fd[64], gt_odd[32], bi_odd[32], or_odd[32], fd_odd[32];
                if (scar_phys_scache_recall_partial_f32(&sc_eeg, z_eeg + t * 64u, even_mask64, 1, rec_bi) != 0 ||
                    scar_phys_scache_recall_partial_f32(&sc_eeg, z_eeg + t * 64u, even_mask64, 0, rec_or) != 0 ||
                    fd_recall_partial(&fd_eeg, z_eeg + t * 64u, even_mask64, rec_fd) != 0) {
                    fprintf(stderr, "[FAIL] EEG recall\n");
                    fd_free(&fd_eeg); scar_phys_scache_free(&sc_eeg);
                    free(eeg_surp); free(z_eeg); scar_physics_tensor_free(&eeg);
                    return 1;
                }
                for (int k = 0; k < 32; ++k) {
                    gt_odd[k] = z_eeg[t * 64u + (size_t)(2 * k + 1)];
                    bi_odd[k] = rec_bi[2 * k + 1];
                    or_odd[k] = rec_or[2 * k + 1];
                    fd_odd[k] = rec_fd[2 * k + 1];
                }
                eeg_bi_sum += scar_cosine_similarity_f32_f64(gt_odd, bi_odd, 32u);
                eeg_orth_sum += scar_cosine_similarity_f32_f64(gt_odd, or_odd, 32u);
                eeg_fd_sum += scar_cosine_similarity_f32_f64(gt_odd, fd_odd, 32u);
                ++eeg_n_anom;
            }
        }
        eeg_bi_cos = (eeg_n_anom > 0u) ? (eeg_bi_sum / (double)eeg_n_anom) : 0.0;
        eeg_or_cos = (eeg_n_anom > 0u) ? (eeg_orth_sum / (double)eeg_n_anom) : 0.0;
        eeg_fd_cos = (eeg_n_anom > 0u) ? (eeg_fd_sum / (double)eeg_n_anom) : 0.0;
        eeg_delta_b = sc_eeg.total_allocated_bytes - eeg_bytes_before;
        printf("  8a. PhysioNet 64-Ch EEG (N=%zu anomalies, delta_bytes=%zu): FD=%.4f | Orth=%.4f | BIORTH=%.4f\n",
               eeg_n_anom, eeg_delta_b, eeg_fd_cos, eeg_or_cos, eeg_bi_cos);
        free(eeg_surp); free(z_eeg); fd_free(&fd_eeg); scar_phys_scache_free(&sc_eeg); scar_physics_tensor_free(&eeg);
        if (eeg_delta_b != 0u) {
            fprintf(stderr, "[FAIL] EEG SCache violated O(1) delta_bytes == 0 (%zu)\n", eeg_delta_b);
            return 1;
        }
    }

    /* 8b. NASA Space Shuttle 8 Radiator Sensors (A2..A9) */
    double sh_c5_bi = 0.0, sh_c5_fd = 0.0;
    size_t sh_c5_n = 0u, sh_delta_b = 0u;
    {
        ScarShuttleDataset sh = {0};
        if (fmt_path(pbuf, sizeof(pbuf), data_dir, "nasa_shuttle.zip") != 0 ||
            scar_io_load_shuttle_zip(pbuf, &sh) != 0 || sh.num_rows == 0u) {
            fprintf(stderr, "[FAIL] Shuttle load\n");
            return 1;
        }
        float* z_sh8 = (float*)malloc(sh.num_rows * 8u * sizeof(float));
        if (!z_sh8) {
            fprintf(stderr, "[FAIL] Shuttle alloc\n");
            scar_shuttle_dataset_free(&sh);
            return 1;
        }
        /* Calibrate baseline (mu, sd) on nominal Class-1 rows so extreme fault rows do not skew scale */
        for (int c = 0; c < 8; ++c) {
            double mu = 0.0, s2 = 0.0;
            size_t cal_cnt = 0u;
            for (size_t t = 0u; t < sh.num_rows && cal_cnt < 1000u; ++t) {
                if (sh.labels[t] == 1) {
                    mu += (double)sh.feat9[t * 9u + (size_t)(c + 1)];
                    ++cal_cnt;
                }
            }
            int use_class1 = (cal_cnt > 0u);
            if (!use_class1) {
                for (size_t t = 0u; t < sh.num_rows && cal_cnt < 1000u; ++t) {
                    mu += (double)sh.feat9[t * 9u + (size_t)(c + 1)];
                    ++cal_cnt;
                }
            }
            mu /= (double)(cal_cnt > 0u ? cal_cnt : 1u);
            size_t cnt2 = 0u;
            for (size_t t = 0u; t < sh.num_rows && cnt2 < cal_cnt; ++t) {
                if (!use_class1 || sh.labels[t] == 1) {
                    double d = (double)sh.feat9[t * 9u + (size_t)(c + 1)] - mu;
                    s2 += d * d;
                    ++cnt2;
                }
            }
            double sd = fmax(1e-5, sqrt(s2 / (double)(cnt2 > 0u ? cnt2 : 1u)));
            for (size_t t = 0u; t < sh.num_rows; ++t) {
                z_sh8[t * 8u + (size_t)c] = (float)(((double)sh.feat9[t * 9u + (size_t)(c + 1)] - mu) / sd);
            }
        }
        ScarPhysicalSCacheConfig sh_cfg;
        scar_phys_scache_default_config(&sh_cfg, 8u, 48u);
        sh_cfg.surprise_threshold = 3.5f;
        sh_cfg.w_fast_blend = 0.0f; /* Pure anomalous biorthogonal recall without nominal smear */
        ScarPhysicalSCacheO1 sc_sh = {0};
        BenchFrequentDirections fd_sh = {0};
        if (scar_phys_scache_init(&sc_sh, &sh_cfg) != 0 || fd_init(&fd_sh, 8u, 4u) != 0) {
            fprintf(stderr, "[FAIL] Shuttle SCache/FD init\n");
            fd_free(&fd_sh); scar_phys_scache_free(&sc_sh);
            free(z_sh8); scar_shuttle_dataset_free(&sh);
            return 1;
        }
        size_t sh_bytes_before = sc_sh.total_allocated_bytes;
        for (size_t t = 0u; t < sh.num_rows; ++t) {
            scar_phys_scache_ingest_f32(&sc_sh, z_sh8 + t * 8u, (int64_t)t, NULL);
            if (fd_ingest(&fd_sh, z_sh8 + t * 8u) != 0) {
                fprintf(stderr, "[FAIL] Shuttle FD ingest OOM\n");
                fd_free(&fd_sh); scar_phys_scache_free(&sc_sh);
                free(z_sh8); scar_shuttle_dataset_free(&sh);
                return 1;
            }
        }
        sh_delta_b = sc_sh.total_allocated_bytes - sh_bytes_before;
        uint8_t m8_e[8] = {1, 0, 1, 0, 1, 0, 1, 0};
        for (size_t t = 0u; t < sh.num_rows; ++t) {
            if (sh.labels[t] == 5) {
                float rb[8], rf[8], gt_o[4], bi_o[4], fd_o[4];
                if (scar_phys_scache_recall_partial_f32(&sc_sh, z_sh8 + t * 8u, m8_e, 1, rb) != 0 ||
                    fd_recall_partial(&fd_sh, z_sh8 + t * 8u, m8_e, rf) != 0) {
                    fprintf(stderr, "[FAIL] Shuttle recall\n");
                    fd_free(&fd_sh); scar_phys_scache_free(&sc_sh);
                    free(z_sh8); scar_shuttle_dataset_free(&sh);
                    return 1;
                }
                for (int k = 0; k < 4; ++k) {
                    gt_o[k] = z_sh8[t * 8u + (size_t)(2 * k + 1)];
                    bi_o[k] = rb[2 * k + 1];
                    fd_o[k] = rf[2 * k + 1];
                }
                sh_c5_bi += scar_cosine_similarity_f32_f64(gt_o, bi_o, 4u);
                sh_c5_fd += scar_cosine_similarity_f32_f64(gt_o, fd_o, 4u);
                ++sh_c5_n;
            }
        }
        if (sh_c5_n > 0u) { sh_c5_bi /= (double)sh_c5_n; sh_c5_fd /= (double)sh_c5_n; }
        printf("  8b. NASA Shuttle True 8-Sensor Class-5 (N=%zu, delta_bytes=%zu): FD(ell=4)=%.4f | BIORTH SCache=%.4f\n",
               sh_c5_n, sh_delta_b, sh_c5_fd, sh_c5_bi);
        fd_free(&fd_sh); scar_phys_scache_free(&sc_sh); free(z_sh8); scar_shuttle_dataset_free(&sh);
        if (sh_delta_b != 0u) {
            fprintf(stderr, "[FAIL] Shuttle SCache violated O(1) delta_bytes == 0 (%zu)\n", sh_delta_b);
            return 1;
        }
    }

    /* 6c & 6d: MIT-BIH 444 PVCs Lead-V1 Dropout + .uscar v2 Online RRR + GDPR 0x00 Wipe */
    Sol6ExtRes s6_ext;
    if (bench_sol6_mitbih_pvc_and_uscar_gdpr(data_dir, &s6_ext) != 0) {
        fprintf(stderr, "[FAIL] Solution 6c/6d (MIT-BIH PVCs / .uscar v2 RRR / GDPR)\n");
        return 1;
    }
    printf("  6c. MIT-BIH 119 Real PVCs Lead-V1 Dropout (N=%zu, delta_bytes=%zu): FD=%.4f | Tsallis-1.5=%.4f | BIORTH=%.4f (%.2f us/query)\n",
           s6_ext.mit_pvc_count, s6_ext.mit_delta_bytes,
           s6_ext.mit_fd_cos, s6_ext.mit_tsallis_cos, s6_ext.mit_biorth_cos, s6_ext.mit_query_us);
    printf("  6d. .uscar v2 Online RRR Drain (drains=%llu, delta_bytes=%zu): evicted_recall_cos=%.4f | 0x00_ooc=%s | GDPR_0x00_wipe=%.1f us (%s)\n",
           (unsigned long long)s6_ext.uscar_rrr_drains, s6_ext.uscar_delta_bytes,
           s6_ext.uscar_evicted_recall_cos,
           s6_ext.uscar_ooc_abstain_exact ? "EXACT" : "FAIL",
           s6_ext.uscar_gdpr_wipe_us,
           s6_ext.uscar_gdpr_wiped_ok ? "CRC_OK" : "FAIL");

    /* [7/9] Solution 7: Bifurcated Subspace Projector (Branches A, B, C/AUTO) & Dual LIGO H1+L1 */
    printf("\n[7/9] Solution 7 — Bifurcated Subspace Projector (Legacy/Outdated v2 LIGO GW150914 + Oblique RFI)...\n");

    double ligo_merger_cos = 0.0, ligo_comp_x = 0.0;
    if (bench_ligo_detector(data_dir, "ligo_gw150914_h1_4khz_32s.txt.gz",
                            15.25, 15.46, 110.0, 225.0, 0.0,
                            &ligo_merger_cos, &ligo_comp_x) != 0) {
        fprintf(stderr, "[FAIL] LIGO H1 detector benchmark\n");
        return 1;
    }
    printf("  9a. LIGO GW150914 H1 (10^-19 strain): Behrens-Scharf + VQ4 merger_cos=%.5f (comp=%.2fx)\n",
           ligo_merger_cos, ligo_comp_x);

    /* 9b. Oblique -60 dB (1,000x) Radio Array Jammer (31.8 deg) */
    double sk_cos = 0.0, bi_cos = 0.0, amp_or_pct = 0.0, amp_bi_pct = 0.0;
    if (bench_rfi_core(64u, 1000.0f, 1, &sk_cos, &amp_or_pct, &amp_bi_pct, &bi_cos) != 0) {
        fprintf(stderr, "[FAIL] RFI oblique benchmark\n");
        return 1;
    }
    printf("  9b. Oblique -60 dB RFI (31.8 deg): Nita-Gary SK cos=%.4f | Orth P_perp amp=%.1f%% | Behrens P_biorth amp=%.1f%% (cos=%.5f)\n",
           sk_cos, amp_or_pct, amp_bi_pct, bi_cos);

    /* 7a-L1 & 7c: LIGO Livingston L1 Dual-Detector + Branch C Blind OSP / AUTO + Optional Metal Proj */
    Sol7ExtRes s7_ext;
    if (bench_sol7_ligo_l1_and_blind_osp(data_dir, &s7_ext) != 0) {
        fprintf(stderr, "[FAIL] Solution 7 (LIGO L1 / Branch C Blind OSP)\n");
        return 1;
    }
    printf("  7a-L1. LIGO GW150914 L1 (10^-19 strain): Behrens-Scharf + VQ4 merger_cos=%.5f (comp=%.2fx)\n",
           s7_ext.ligo_l1_merger_cos, s7_ext.ligo_l1_comp_x);
    printf("  7c. Branch C Blind Coexistence OSP (100x signal in calib): branch=%d | jammer_amp_ratio=%.4fx (<=1.0x) | nojam_thermal_gain=%.2fx%s",
           s7_ext.blind_selected_branch, s7_ext.blind_jammer_amp_ratio, s7_ext.nojam_thermal_gain,
           s7_ext.metal_proj_available ? "" : "\n");
    if (s7_ext.metal_proj_available) {
        printf(" | Metal Zero-Copy [64x4096]: %.3f ms (%.1f MB/s)\n", s7_ext.metal_proj_ms, s7_ext.metal_proj_mbs);
    }

    /* [8/9] Solution 8: Zero-Dep Physics Lab DSP & Controlled Labs (STA/LTA, Burgers 2D, 50k Black-Box) */
    printf("\n[8/9] Solution 8 — Zero-Dep Physics Lab DSP & Controlled Labs (Legacy/Outdated v2 Tohoku + Labs)...\n");
    Sol8LabRes s8_res;
    if (bench_sol8_dsp_and_controlled_labs(data_dir, &s8_res) != 0) {
        fprintf(stderr, "[FAIL] Solution 8 (DSP / Burgers 2D / 50k Telemetry)\n");
        return 1;
    }
    printf("  8a. IRIS Tohoku P-Wave STA/LTA after VQ4: peak_delta=%d samples | profile_cos=%.5f\n",
           s8_res.tohoku_stalta_peak_delta, s8_res.tohoku_stalta_cos);
    printf("  8b. 2D Burgers Supersonic Shock PDE [256x256]: VQ4 %.2fx (RMSE=%.5f, top32=%.5f) | E8 %.2fx (RMSE=%.5f)\n",
           s8_res.burgers_vq4_x, s8_res.burgers_vq4_rmse, s8_res.burgers_vq4_top32,
           s8_res.burgers_e8_x, s8_res.burgers_e8_rmse);
    printf("  8c. 50,000-Frame Black-Box Telemetry (delta_bytes=%zu): SCache captured=%llu/%llu (early_fault_cos=%.4f) vs Ring-512 early_retained=%d\n",
           s8_res.bb50k_delta_bytes,
           (unsigned long long)s8_res.bb50k_scache_captured,
           (unsigned long long)s8_res.bb50k_faults_total,
           s8_res.bb50k_scache_early_cos,
           s8_res.bb50k_ring512_early_retained);

    /* [9/9] Section B: MODERN ERA (v3 — 2021-2026 Public Archives, 9 Files) */
    ModernV3AuditRes v3;
    if (bench_modern_v3_suite(data_dir, &v3) != 0) {
        fprintf(stderr, "[FAIL] Section B: Modern Era v3 (2021-2026) benchmark failed\n");
        return 1;
    }
    if (v3.present) {
        printf("\n================================================================================\n");
        printf("[9/9] MODERN ERA v3 (Current-Generation Flagship Archives, 2021-2026 — Verified %u/%u files, %.2f MB, 100%% SHA-256 OK)\n",
               v3.man_v3.files_verified, v3.man_v3.files_expected, (double)v3.man_v3.total_verified_bytes / 1e6);
        printf("================================================================================\n");
        printf("  V3-1. NASA JWST MIRI F1000W 2D (MEF SCI, DATE-OBS 2026-04-29) [%llu x %llu]:\n"
               "        VQ4 %.2fx (RMSE=%.4f MJy/sr, %.3f us O(1)) | E8 %.2fx (RMSE=%.4f, %.3f us O(1)) | L_inf max=%.4f <= 5.0 (%.2fx%s)\n"
               "        POPCNT_NANMASK Raw MEF: %zu/%zu NaNs (VQ4 %.2fx fin_rmse=%.4f | E8 0-sp %.2fx)\n",
               (unsigned long long)v3.jwst2d_shape[0], (unsigned long long)v3.jwst2d_shape[1],
               v3.jwst2d.vq4_comp_x, v3.jwst2d.vq4_rmse, v3.jwst2d.vq4_mmap_o1_us,
               v3.jwst2d.e8_comp_x, v3.jwst2d.e8_rmse, v3.jwst2d.e8_mmap_o1_us,
               v3.jwst2d.linf_max_err, v3.jwst2d.linf_comp_x,
               v3.jwst2d.linf_raw_bypass ? ", RAW_BYPASS" : "",
               v3.jwst2d_nan_kept_vq4, v3.jwst2d_nan_total,
               v3.jwst2d_nan_vq4_x, v3.jwst2d_nan_vq4_fin_rmse, v3.jwst2d_nan_e8_0sp_x);
        printf("  V3-2. NASA JWST MIRI MRS 3D IFU Cube (MEF SCI, commissioning 2022-04-13) [%llu x %llu x %llu]:\n"
               "        SCARNDv1 %.2fx (all_rmse=%.4f, valid_FOV_rmse=%.4f MJy/sr, top32_peak=%.4f, O(k_spec) 544-ch strip=%.3f us)\n",
               (unsigned long long)v3.jwst3d_shape[0], (unsigned long long)v3.jwst3d_shape[1],
               (unsigned long long)v3.jwst3d_shape[2],
               v3.jwst3d_comp_x, v3.jwst3d_rmse, v3.jwst3d_fin_rmse, v3.jwst3d_top32_peak, v3.jwst3d_strip_us);
        printf("  V3-3. MPE SRG/eROSITA eRASS1 DR1 O VII Western Half-Sky (2024) [%llu x %llu] (38.3x ROSAT grid, 24.4x valid sky px):\n"
               "        VQ4 %.2fx (RMSE=%.5f cts/s/deg^2, peak=%.4f) | E8 %.2fx (RMSE=%.5f cts/s/deg^2, zero_bleed=%.6f)\n"
               "        POPCNT_NANMASK Raw FITS: %zu/%zu NaNs (E8 0-sp %.2fx, valid_sky_rmse=%.5f cts/s/deg^2)%s",
               (unsigned long long)v3.erosita_shape[0], (unsigned long long)v3.erosita_shape[1],
               v3.erosita.vq4_comp_x, v3.erosita.vq4_rmse, v3.erosita.vq4_top32_peak,
               v3.erosita.e8_comp_x, v3.erosita.e8_rmse, v3.erosita.zero_pixel_max_bleed,
               v3.erosita_nan_kept_e8_0sp, v3.erosita_nan_total,
               v3.erosita_nan_e8_0sp_x, v3.erosita_nan_e8_0sp_fin_rmse,
               v3.erosita_metal.metal_available ? "" : "\n");
        if (v3.erosita_metal.metal_available) {
            printf(" | Metal-ZC Gather: E8=%.3f us/blk (%.1f MB/s), VQ4=%.3f us/blk (%.1f MB/s)\n",
                   v3.erosita_metal.metal_e8_us_per_blk, v3.erosita_metal.metal_e8_mbs,
                   v3.erosita_metal.metal_vq4_us_per_blk, v3.erosita_metal.metal_vq4_mbs);
        }
        printf("  V3-4. NOAA OISST v2.1 1991-2020 3D [%llu x %llu x %llu] (0.5-deg stride-2, 4x v2 grid points):\n"
               "        SCARNDv1 %.2fx (Ocean RMSE=%.4f C, Land/Antarctica bleed=%.6f C, O(k_spec) strip=%.3f us)\n",
               (unsigned long long)v3.noaa21_shape[0], (unsigned long long)v3.noaa21_shape[1],
               (unsigned long long)v3.noaa21_shape[2],
               v3.noaa21_comp_x, v3.noaa21_ocean_rmse, v3.noaa21_land_bleed, v3.noaa21_strip_us);
        printf("  V3-5. EarthScope NGF 2024 Mw 7.5 Noto (IU.MAJO [336 x 640], 40 Hz):\n"
               "        VQ4 %.2fx (RMSE=%.1f) | E8 %.2fx (RMSE=%.1f) | L_inf max=%.2f <= 100000 (%.2fx%s)\n"
               "        P-Wave STA/LTA (2s/20s = 80/800) after VQ4: trigger_delta=%d samples | profile_cos=%.5f\n",
               v3.noto.vq4_comp_x, v3.noto.vq4_rmse, v3.noto.e8_comp_x, v3.noto.e8_rmse,
               v3.noto.linf_max_err, v3.noto.linf_comp_x,
               v3.noto.linf_raw_bypass ? ", RAW_BYPASS" : "",
               v3.noto_stalta_trigger_delta, v3.noto_stalta_cos);
        printf("  V3-6. LIGO GWOSC O4a & GWTC-3 (Behrens-Scharf + VQ4 + SZR6 F64):\n"
               "        O4a GW230529_181500 L1 (NS-BH, 160-350 Hz, [20..28s] cal): merger_cos=%.5f (comp=%.2fx) | SZR6 F64 %.2fx (rel_rmse=%.5f)\n"
               "        GWTC-3 GW200129_065458 H1 (BBH): merger_cos=%.5f (comp=%.2fx) | L1: merger_cos=%.5f (comp=%.2fx)\n",
               v3.gw230529_l1_cos, v3.gw230529_l1_comp_x,
               v3.gw230529_szr6_f64_x, v3.gw230529_szr6_f64_rel_rmse,
               v3.gw200129_h1_cos, v3.gw200129_h1_comp_x,
               v3.gw200129_l1_cos, v3.gw200129_l1_comp_x);
    }

    double elapsed = scar_monotonic_seconds() - t_start;
    if (out_txt_path != NULL) {
        if (scar_path_in_dir_may_alias(out_txt_path, data_dir) ||
            (out_stel_path != NULL && scar_paths_may_alias(out_txt_path, out_stel_path))) {
            fprintf(stderr, "[FAIL] Refusing aliased output audit text path: %s\n", out_txt_path);
            return 1;
        }
        ScarAtomicFile af_txt;
        if (scar_atomic_file_open(&af_txt, out_txt_path, "w") != 0) {
            fprintf(stderr, "[FAIL] Cannot create atomic temp audit text path for: %s\n", out_txt_path);
            return 1;
        }
        FILE* ft = af_txt.fp;
        int wn = fprintf(
            ft,
            "suite=scar_physics_native_c11_audit\n"
            "elapsed_s=%.3f\n"
            "provenance.files_verified=%u\n"
            "provenance.files_expected=%u\n"
            "provenance.total_verified_bytes=%llu\n"
            "provenance.all_matched=%d\n"
            "spitzer.vq4_x=%.2f\n"
            "spitzer.vq4_rmse=%.5f\n"
            "spitzer.vq4_o1_us=%.3f\n"
            "spitzer.e8_x=%.2f\n"
            "spitzer.e8_rmse=%.5f\n"
            "spitzer.e8_o1_us=%.3f\n"
            "spitzer.linf_max=%.5f\n"
            "spitzer.linf_x=%.2f\n"
            "spitzer.linf_raw_bypass=%d\n"
            "bolocam.vq4_x=%.2f\n"
            "bolocam.vq4_rmse=%.5f\n"
            "bolocam.e8_x=%.2f\n"
            "bolocam.e8_rmse=%.5f\n"
            "bolocam.zero_bleed=%.6f\n"
            "rosat.vq4_x=%.2f\n"
            "rosat.vq4_rmse=%.5f\n"
            "rosat.e8_x=%.2f\n"
            "rosat.e8_rmse=%.5f\n"
            "rosat.e8_peak=%.4f\n"
            "rosat.zero_bleed=%.6f\n"
            "fcrao_3d.comp_x=%.2f\n"
            "fcrao_3d.rmse_k=%.5f\n"
            "fcrao_3d.top32_peak_k=%.4f\n"
            "noaa_oisst_3d.comp_x=%.2f\n"
            "noaa_oisst_3d.ocean_rmse_c=%.4f\n"
            "noaa_oisst_3d.land_bleed_c=%.6f\n"
            "iris_tohoku.vq4_x=%.2f\n"
            "iris_tohoku.vq4_rmse=%.2f\n"
            "iris_tohoku.e8_x=%.2f\n"
            "iris_tohoku.e8_rmse=%.2f\n"
            "iris_tohoku.linf_max=%.2f\n"
            "iris_tohoku.linf_x=%.2f\n"
            "iris_tohoku.linf_raw_bypass=%d\n"
            "mitbih_119.vq4_x=%.2f\n"
            "mitbih_119.vq4_snr_db=%.2f\n"
            "mitbih_119.e8_x=%.2f\n"
            "mitbih_119.linf_max_mv=%.5f\n"
            "mitbih_119.linf_x=%.2f\n"
            "mitbih_119.linf_raw_bypass=%d\n"
            "scache.physionet_eeg.anomalies=%zu\n"
            "scache.physionet_eeg.delta_bytes=%zu\n"
            "scache.physionet_eeg.fd_cos=%.5f\n"
            "scache.physionet_eeg.orth_cos=%.5f\n"
            "scache.physionet_eeg.biorth_cos=%.5f\n"
            "scache.nasa_shuttle_c5.faults=%zu\n"
            "scache.nasa_shuttle_c5.delta_bytes=%zu\n"
            "scache.nasa_shuttle_c5.fd_cos=%.5f\n"
            "scache.nasa_shuttle_c5.biorth_cos=%.5f\n"
            "subspace.ligo_gw150914_merger_cos=%.5f\n"
            "subspace.ligo_gw150914_comp_x=%.2f\n"
            "subspace.rfi_oblique_60db.sk_cos=%.5f\n"
            "subspace.rfi_oblique_60db.orth_amp_pct=%.1f\n"
            "subspace.rfi_oblique_60db.biorth_amp_pct=%.1f\n"
            "subspace.rfi_oblique_60db.biorth_cos=%.5f\n"
            "sol1.v6_1d_tohoku.vq4_x=%.2f\n"
            "sol1.v6_1d_tohoku.e8_x=%.2f\n"
            "sol1.v3_het_32x77.comp_x=%.2f\n"
            "sol1.v3_het_32x77.row0_rel_rmse=%.6f\n"
            "sol1.v3_spitzer.comp_x=%.2f\n"
            "sol1.v3_spitzer.rmse=%.5f\n"
            "sol2.spitzer_adaptive_d4.comp_x=%.2f\n"
            "sol2.spitzer_adaptive_d4.rmse=%.5f\n"
            "sol2.raw_nan.bolocam_total=%zu\n"
            "sol2.raw_nan.bolocam_vq4_kept=%zu\n"
            "sol2.raw_nan.bolocam_vq4_x=%.2f\n"
            "sol2.raw_nan.bolocam_vq4_fin_rmse=%.5f\n"
            "sol2.raw_nan.bolocam_e8_0sp_kept=%zu\n"
            "sol2.raw_nan.bolocam_e8_0sp_x=%.2f\n"
            "sol2.raw_nan.spitzer_total=%zu\n"
            "sol2.raw_nan.spitzer_e8_kept=%zu\n"
            "sol3.metal_gather.available=%d\n"
            "sol3.metal_gather.e8_us_per_blk=%.3f\n"
            "sol3.metal_gather.e8_mbs=%.1f\n"
            "sol3.metal_gather.vq4_us_per_blk=%.3f\n"
            "sol3.metal_gather.vq4_mbs=%.1f\n"
            "sol4.fcrao_3d.strip_o1_us=%.3f\n"
            "sol4.noaa_3d.strip_o1_us=%.3f\n"
            "sol5.szr6_f64_ligo.comp_x=%.2f\n"
            "sol5.szr6_f64_ligo.rel_rmse=%.5f\n"
            "sol5.szr6_c64_fft.comp_x=%.2f\n"
            "sol5.szr6_c64_fft.rel_rmse=%.5f\n"
            "sol5.szr6_i64_be.lossless_ok=%d\n"
            "sol5.szr6_strided.inplace_ok=%d\n"
            "sol6.eeg_rest_baseline_frames=%zu\n"
            "sol6.mitbih_pvc.count=%zu\n"
            "sol6.mitbih_pvc.delta_bytes=%zu\n"
            "sol6.mitbih_pvc.biorth_cos=%.5f\n"
            "sol6.mitbih_pvc.tsallis_cos=%.5f\n"
            "sol6.mitbih_pvc.fd_cos=%.5f\n"
            "sol6.mitbih_pvc.query_us=%.3f\n"
            "sol6.uscar_rrr.drains=%llu\n"
            "sol6.uscar_rrr.delta_bytes=%zu\n"
            "sol6.uscar_rrr.evicted_recall_cos=%.5f\n"
            "sol6.uscar_rrr.ooc_abstain_exact=%d\n"
            "sol6.uscar_rrr.gdpr_wipe_us=%.2f\n"
            "sol6.uscar_rrr.gdpr_wiped_ok=%d\n"
            "sol7.ligo_l1.merger_cos=%.5f\n"
            "sol7.ligo_l1.comp_x=%.2f\n"
            "sol7.blind_osp.selected_branch=%d\n"
            "sol7.blind_osp.jammer_amp_ratio=%.5f\n"
            "sol7.blind_osp.nojam_thermal_gain=%.3f\n"
            "sol7.metal_proj.available=%d\n"
            "sol7.metal_proj.ms=%.3f\n"
            "sol7.metal_proj.mbs=%.1f\n"
            "sol8.tohoku_stalta.peak_delta=%d\n"
            "sol8.tohoku_stalta.profile_cos=%.5f\n"
            "sol8.burgers_2d.vq4_x=%.2f\n"
            "sol8.burgers_2d.vq4_rmse=%.5f\n"
            "sol8.burgers_2d.vq4_top32=%.5f\n"
            "sol8.burgers_2d.e8_x=%.2f\n"
            "sol8.burgers_2d.e8_rmse=%.5f\n"
            "sol8.blackbox_50k.delta_bytes=%zu\n"
            "sol8.blackbox_50k.faults_total=%llu\n"
            "sol8.blackbox_50k.scache_captured=%llu\n"
            "sol8.blackbox_50k.scache_early_cos=%.5f\n"
            "sol8.blackbox_50k.ring512_early_retained=%d\n",
            clean_f64(elapsed), man.files_verified, man.files_expected, (unsigned long long)man.total_verified_bytes,
            man.all_matched ? 1 : 0,
            clean_f64(r_spitzer.vq4_comp_x), clean_f64(r_spitzer.vq4_rmse), clean_f64(r_spitzer.vq4_mmap_o1_us),
            clean_f64(r_spitzer.e8_comp_x), clean_f64(r_spitzer.e8_rmse), clean_f64(r_spitzer.e8_mmap_o1_us),
            clean_f64(r_spitzer.linf_max_err), clean_f64(r_spitzer.linf_comp_x),
            r_spitzer.linf_raw_bypass ? 1 : 0,
            clean_f64(r_bolocam.vq4_comp_x), clean_f64(r_bolocam.vq4_rmse),
            clean_f64(r_bolocam.e8_comp_x), clean_f64(r_bolocam.e8_rmse), clean_f64(r_bolocam.zero_pixel_max_bleed),
            clean_f64(r_rosat.vq4_comp_x), clean_f64(r_rosat.vq4_rmse),
            clean_f64(r_rosat.e8_comp_x), clean_f64(r_rosat.e8_rmse),
            clean_f64(r_rosat.e8_top32_peak), clean_f64(r_rosat.zero_pixel_max_bleed),
            clean_f64(fc_comp), clean_f64(fc_rmse), clean_f64(fc_peak),
            clean_f64(noaa_comp), clean_f64(noaa_ocean_rmse), clean_f64(land_bleed),
            clean_f64(r_tohoku.vq4_comp_x), clean_f64(r_tohoku.vq4_rmse),
            clean_f64(r_tohoku.e8_comp_x), clean_f64(r_tohoku.e8_rmse),
            clean_f64(r_tohoku.linf_max_err), clean_f64(r_tohoku.linf_comp_x),
            r_tohoku.linf_raw_bypass ? 1 : 0,
            clean_f64(r_ecg.vq4_comp_x), clean_f64(r_ecg.vq4_snr_db), clean_f64(r_ecg.e8_comp_x),
            clean_f64(r_ecg.linf_max_err), clean_f64(r_ecg.linf_comp_x),
            r_ecg.linf_raw_bypass ? 1 : 0,
            eeg_n_anom, eeg_delta_b, clean_f64(eeg_fd_cos), clean_f64(eeg_or_cos), clean_f64(eeg_bi_cos),
            sh_c5_n, sh_delta_b, clean_f64(sh_c5_fd), clean_f64(sh_c5_bi),
            clean_f64(ligo_merger_cos), clean_f64(ligo_comp_x),
            clean_f64(sk_cos), clean_f64(amp_or_pct), clean_f64(amp_bi_pct), clean_f64(bi_cos),
            clean_f64(s1_res.v6_1d_vq4_x), clean_f64(s1_res.v6_1d_e8_x),
            clean_f64(s1_res.v3_het_x), clean_f64(s1_res.v3_het_row0_rel_rmse),
            clean_f64(s1_res.v3_spitzer_x), clean_f64(s1_res.v3_spitzer_rmse),
            clean_f64(s2_ext.spitzer_adap_d4_x), clean_f64(s2_ext.spitzer_adap_d4_rmse),
            s2_ext.bolocam_nan_total, s2_ext.bolocam_nan_kept_vq4,
            clean_f64(s2_ext.bolocam_nan_vq4_x), clean_f64(s2_ext.bolocam_nan_vq4_fin_rmse),
            s2_ext.bolocam_nan_kept_e8_0sp, clean_f64(s2_ext.bolocam_nan_e8_0sp_x),
            s2_ext.spitzer_nan_total, s2_ext.spitzer_nan_kept_e8,
            s3_mtl.metal_available,
            clean_f64(s3_mtl.metal_e8_us_per_blk), clean_f64(s3_mtl.metal_e8_mbs),
            clean_f64(s3_mtl.metal_vq4_us_per_blk), clean_f64(s3_mtl.metal_vq4_mbs),
            clean_f64(fc_strip_us), clean_f64(noaa_strip_us),
            clean_f64(s5_res.f64_ligo_x), clean_f64(s5_res.f64_ligo_rel_rmse),
            clean_f64(s5_res.c64_fft_x), clean_f64(s5_res.c64_fft_rel_rmse),
            s5_res.i64_be_lossless_ok, s5_res.strided_inplace_ok,
            eeg_rest_frames,
            s6_ext.mit_pvc_count, s6_ext.mit_delta_bytes,
            clean_f64(s6_ext.mit_biorth_cos), clean_f64(s6_ext.mit_tsallis_cos),
            clean_f64(s6_ext.mit_fd_cos), clean_f64(s6_ext.mit_query_us),
            (unsigned long long)s6_ext.uscar_rrr_drains, s6_ext.uscar_delta_bytes,
            clean_f64(s6_ext.uscar_evicted_recall_cos), s6_ext.uscar_ooc_abstain_exact,
            clean_f64(s6_ext.uscar_gdpr_wipe_us), s6_ext.uscar_gdpr_wiped_ok,
            clean_f64(s7_ext.ligo_l1_merger_cos), clean_f64(s7_ext.ligo_l1_comp_x),
            s7_ext.blind_selected_branch, clean_f64(s7_ext.blind_jammer_amp_ratio),
            clean_f64(s7_ext.nojam_thermal_gain),
            s7_ext.metal_proj_available, clean_f64(s7_ext.metal_proj_ms), clean_f64(s7_ext.metal_proj_mbs),
            s8_res.tohoku_stalta_peak_delta, clean_f64(s8_res.tohoku_stalta_cos),
            clean_f64(s8_res.burgers_vq4_x), clean_f64(s8_res.burgers_vq4_rmse), clean_f64(s8_res.burgers_vq4_top32),
            clean_f64(s8_res.burgers_e8_x), clean_f64(s8_res.burgers_e8_rmse),
            s8_res.bb50k_delta_bytes, (unsigned long long)s8_res.bb50k_faults_total,
            (unsigned long long)s8_res.bb50k_scache_captured,
            clean_f64(s8_res.bb50k_scache_early_cos), s8_res.bb50k_ring512_early_retained);
        int wn2 = 0;
        if (wn >= 0 && v3.present) {
            wn2 = fprintf(
                ft,
                "v3.provenance.files_verified=%u\n"
                "v3.provenance.files_expected=%u\n"
                "v3.provenance.total_verified_bytes=%llu\n"
                "v3.provenance.all_matched=%d\n"
                "v3.jwst2d.vq4_x=%.2f\n"
                "v3.jwst2d.vq4_rmse=%.5f\n"
                "v3.jwst2d.e8_x=%.2f\n"
                "v3.jwst2d.e8_rmse=%.5f\n"
                "v3.jwst2d.linf_max=%.5f\n"
                "v3.jwst2d.linf_x=%.2f\n"
                "v3.jwst2d.linf_raw_bypass=%d\n"
                "v3.jwst2d.nan_total=%zu\n"
                "v3.jwst2d.nan_vq4_kept=%zu\n"
                "v3.jwst2d.nan_e8_0sp_kept=%zu\n"
                "v3.jwst3d.comp_x=%.2f\n"
                "v3.jwst3d.rmse=%.5f\n"
                "v3.jwst3d.fin_rmse=%.5f\n"
                "v3.jwst3d.top32_peak=%.4f\n"
                "v3.jwst3d.strip_o1_us=%.3f\n"
                "v3.erosita.vq4_x=%.2f\n"
                "v3.erosita.vq4_rmse=%.5f\n"
                "v3.erosita.e8_x=%.2f\n"
                "v3.erosita.e8_rmse=%.5f\n"
                "v3.erosita.zero_bleed=%.6f\n"
                "v3.erosita.nan_total=%zu\n"
                "v3.erosita.nan_e8_0sp_kept=%zu\n"
                "v3.erosita.nan_e8_0sp_x=%.2f\n"
                "v3.erosita.nan_e8_0sp_fin_rmse=%.5f\n"
                "v3.erosita.metal_available=%d\n"
                "v3.erosita.metal_e8_us_per_blk=%.3f\n"
                "v3.erosita.metal_e8_mbs=%.1f\n"
                "v3.noaa_oisst_v21.comp_x=%.2f\n"
                "v3.noaa_oisst_v21.ocean_rmse_c=%.4f\n"
                "v3.noaa_oisst_v21.land_bleed_c=%.6f\n"
                "v3.noaa_oisst_v21.strip_o1_us=%.3f\n"
                "v3.earthscope_noto.vq4_x=%.2f\n"
                "v3.earthscope_noto.vq4_rmse=%.2f\n"
                "v3.earthscope_noto.e8_x=%.2f\n"
                "v3.earthscope_noto.e8_rmse=%.2f\n"
                "v3.earthscope_noto.linf_max=%.2f\n"
                "v3.earthscope_noto.linf_x=%.2f\n"
                "v3.earthscope_noto.linf_raw_bypass=%d\n"
                "v3.earthscope_noto.stalta_trigger_delta=%d\n"
                "v3.earthscope_noto.stalta_profile_cos=%.5f\n"
                "v3.ligo_gw230529_o4a_l1.merger_cos=%.5f\n"
                "v3.ligo_gw230529_o4a_l1.comp_x=%.2f\n"
                "v3.ligo_gw230529_o4a_l1.szr6_f64_x=%.2f\n"
                "v3.ligo_gw230529_o4a_l1.szr6_f64_rel_rmse=%.5f\n"
                "v3.ligo_gw200129_h1.merger_cos=%.5f\n"
                "v3.ligo_gw200129_h1.comp_x=%.2f\n"
                "v3.ligo_gw200129_l1.merger_cos=%.5f\n"
                "v3.ligo_gw200129_l1.comp_x=%.2f\n",
                v3.man_v3.files_verified, v3.man_v3.files_expected,
                (unsigned long long)v3.man_v3.total_verified_bytes, v3.man_v3.all_matched ? 1 : 0,
                clean_f64(v3.jwst2d.vq4_comp_x), clean_f64(v3.jwst2d.vq4_rmse),
                clean_f64(v3.jwst2d.e8_comp_x), clean_f64(v3.jwst2d.e8_rmse),
                clean_f64(v3.jwst2d.linf_max_err), clean_f64(v3.jwst2d.linf_comp_x),
                v3.jwst2d.linf_raw_bypass ? 1 : 0,
                v3.jwst2d_nan_total, v3.jwst2d_nan_kept_vq4, v3.jwst2d_nan_kept_e8_0sp,
                clean_f64(v3.jwst3d_comp_x), clean_f64(v3.jwst3d_rmse), clean_f64(v3.jwst3d_fin_rmse),
                clean_f64(v3.jwst3d_top32_peak), clean_f64(v3.jwst3d_strip_us),
                clean_f64(v3.erosita.vq4_comp_x), clean_f64(v3.erosita.vq4_rmse),
                clean_f64(v3.erosita.e8_comp_x), clean_f64(v3.erosita.e8_rmse),
                clean_f64(v3.erosita.zero_pixel_max_bleed),
                v3.erosita_nan_total, v3.erosita_nan_kept_e8_0sp,
                clean_f64(v3.erosita_nan_e8_0sp_x), clean_f64(v3.erosita_nan_e8_0sp_fin_rmse),
                v3.erosita_metal.metal_available,
                clean_f64(v3.erosita_metal.metal_e8_us_per_blk), clean_f64(v3.erosita_metal.metal_e8_mbs),
                clean_f64(v3.noaa21_comp_x), clean_f64(v3.noaa21_ocean_rmse),
                clean_f64(v3.noaa21_land_bleed), clean_f64(v3.noaa21_strip_us),
                clean_f64(v3.noto.vq4_comp_x), clean_f64(v3.noto.vq4_rmse),
                clean_f64(v3.noto.e8_comp_x), clean_f64(v3.noto.e8_rmse),
                clean_f64(v3.noto.linf_max_err), clean_f64(v3.noto.linf_comp_x),
                v3.noto.linf_raw_bypass ? 1 : 0,
                v3.noto_stalta_trigger_delta, clean_f64(v3.noto_stalta_cos),
                clean_f64(v3.gw230529_l1_cos), clean_f64(v3.gw230529_l1_comp_x),
                clean_f64(v3.gw230529_szr6_f64_x), clean_f64(v3.gw230529_szr6_f64_rel_rmse),
                clean_f64(v3.gw200129_h1_cos), clean_f64(v3.gw200129_h1_comp_x),
                clean_f64(v3.gw200129_l1_cos), clean_f64(v3.gw200129_l1_comp_x));
        }
        if (wn < 0 || wn2 < 0 || scar_atomic_file_commit(&af_txt) != 0) {
            scar_atomic_file_abort(&af_txt);
            fprintf(stderr, "[FAIL] Failed atomically writing output audit text: %s\n", out_txt_path);
            return 1;
        }
        printf("\n[DONE] Saved deterministic native Physics Lab audit (Legacy v2 + Modern v3) -> %s (%.2fs)\n", out_txt_path, elapsed);
    } else {
        printf("\n[DONE] Native Physics Lab audit (Legacy v2 + Modern v3) completed in %.2fs\n", elapsed);
    }
    if (out_stel_path != NULL) {
        if (scar_path_in_dir_may_alias(out_stel_path, data_dir) ||
            (out_txt_path != NULL && scar_paths_may_alias(out_stel_path, out_txt_path))) {
            fprintf(stderr, "[FAIL] Refusing aliased output SCARTEL1 path: %s\n", out_stel_path);
            return 1;
        }
        if (scar_stel_create_file(out_stel_path, 4u, 8u, 4u) != 0) {
            fprintf(stderr, "[FAIL] Failed creating SCARTEL1 file: %s\n", out_stel_path);
            return 1;
        }
        ScarMmapView stel_mv;
        memset(&stel_mv, 0, sizeof(stel_mv));
        stel_mv.fd = -1;
        if (scar_mmap_open(out_stel_path, 1, &stel_mv) != 0) {
            fprintf(stderr, "[FAIL] Failed opening SCARTEL1 file for write: %s\n", out_stel_path);
            return 1;
        }
        float scalars16[16];
        float layer_vals[8];
        float mos_vals[4];
        scalars16[0]  = (float)clean_f64(elapsed);
        scalars16[1]  = (float)man.files_verified;
        scalars16[2]  = (float)clean_f64(r_spitzer.vq4_comp_x);
        scalars16[3]  = (float)clean_f64(r_spitzer.e8_comp_x);
        scalars16[4]  = (float)clean_f64(r_bolocam.vq4_comp_x);
        scalars16[5]  = (float)clean_f64(r_rosat.e8_comp_x);
        scalars16[6]  = (float)clean_f64(fc_comp);
        scalars16[7]  = (float)clean_f64(noaa_comp);
        scalars16[8]  = (float)clean_f64(r_tohoku.vq4_comp_x);
        scalars16[9]  = (float)clean_f64(r_ecg.vq4_snr_db);
        scalars16[10] = (float)clean_f64(eeg_bi_cos);
        scalars16[11] = (float)clean_f64(sh_c5_bi);
        scalars16[12] = (float)clean_f64(ligo_merger_cos);
        scalars16[13] = (float)clean_f64(ligo_comp_x);
        scalars16[14] = (float)clean_f64(amp_bi_pct);
        scalars16[15] = (float)clean_f64(bi_cos);
        layer_vals[0] = (float)clean_f64(r_spitzer.vq4_rmse);
        layer_vals[1] = (float)clean_f64(r_spitzer.e8_rmse);
        layer_vals[2] = (float)clean_f64(r_bolocam.zero_pixel_max_bleed);
        layer_vals[3] = (float)clean_f64(r_rosat.zero_pixel_max_bleed);
        layer_vals[4] = (float)clean_f64(fc_rmse);
        layer_vals[5] = (float)clean_f64(noaa_ocean_rmse);
        layer_vals[6] = (float)clean_f64(land_bleed);
        layer_vals[7] = (float)clean_f64(r_ecg.linf_max_err);
        mos_vals[0]   = (float)clean_f64(r_spitzer.vq4_mmap_o1_us);
        mos_vals[1]   = (float)clean_f64(r_spitzer.e8_mmap_o1_us);
        mos_vals[2]   = (float)eeg_delta_b;
        mos_vals[3]   = (float)sh_delta_b;
        int st_rc = scar_stel_append_frame(&stel_mv, 1ULL, scalars16, layer_vals, mos_vals);
        int ver_rc = (st_rc == 0)
            ? scar_stel_verify_bytes((const uint8_t*)stel_mv.base_ptr, stel_mv.byte_len)
            : -1;
        scar_mmap_close(&stel_mv);
        if (st_rc != 0 || ver_rc != 0) {
            fprintf(stderr, "[FAIL] Failed writing/verifying SCARTEL1 telemetry: %s\n", out_stel_path);
            return 1;
        }
        printf("      Saved verified SCARTEL1 binary telemetry -> %s\n", out_stel_path);
    }
    return 0;
}

static int run_rfi_filter(uint32_t n_ant, float jammer_amp) {
    double amp_or = 0.0, amp_bi = 0.0, cos_bi = 0.0;
    if (bench_rfi_core(n_ant, jammer_amp, 0, NULL, &amp_or, &amp_bi, &cos_bi) != 0) {
        fprintf(stderr, "[FAIL] rfi-filter synth/projector\n");
        return 1;
    }
    printf("RFI Oblique Filter [n_ant=%u, jammer=%.1fx]: Orth P_perp amp=%.1f%% | Behrens P_biorth amp=%.1f%% (cos=%.5f)\n",
           n_ant, (double)jammer_amp, amp_or, amp_bi, cos_bi);
    return 0;
}

typedef struct {
    const float*        in_blocks;
    uint32_t            codec_mode;
    const ScarD4LutSoA* d4_soa;
    const float*        signs64;
    uint8_t*            out_codes;
    float*              out_scales;
    size_t              code_stride;
} BenchQuantChunkCtx;

#define SCAR_BENCH_MAX_ELEMS 67108864u

static void bench_quant_blocks_worker(size_t b, size_t total_blocks, void* raw_ctx) {
    (void)total_blocks;
    const BenchQuantChunkCtx* c = (const BenchQuantChunkCtx*)raw_ctx;
    int use_e8 = (c->codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1 : 0;
    scar_quantize_block64_custom_soa_f32(
        c->in_blocks + b * 64u,
        use_e8,
        1,
        1,
        1,
        c->d4_soa,
        c->signs64,
        c->out_codes + b * c->code_stride,
        &c->out_scales[b],
        NULL
    );
}

static int run_codec_bench(uint32_t rows, uint32_t cols, uint32_t codec_mode, uint32_t iters) {
    if ((size_t)rows > SCAR_BENCH_MAX_ELEMS / (size_t)cols) {
        fprintf(stderr, "[FAIL] rows * cols exceeds 64M elements cap\n");
        return 1;
    }
    const size_t numel = (size_t)rows * (size_t)cols;
    const size_t raw_bytes = numel * sizeof(float);

    float* field = (float*)scar_aligned_alloc_page(raw_bytes);
    float* rec   = (float*)scar_aligned_alloc_page(raw_bytes);
    if (!field || !rec) {
        free(field); free(rec);
        fprintf(stderr, "[FAIL] codec-bench OOM\n");
        return 1;
    }
    /* Deterministic Zero-Gaussian harmonic + low-rank scientific field */
    for (uint32_t r = 0u; r < rows; ++r) {
        float sr = sinf(0.031f * (float)r);
        float cr = cosf(0.017f * (float)r);
        float s2 = ((r & 31u) < 16u) ? 1.5f : -1.5f;
        float* row_p = field + (size_t)r * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            float sc = sinf(0.023f * (float)c + 0.011f * (float)r);
            float cc = cosf(0.041f * (float)c);
            row_p[c] = s2 * cc + 0.75f * sr * sc + 0.35f * cr * sinf(0.13f * (float)c);
        }
    }

    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, codec_mode);
    cfg.max_scar_rank = 8u;
    cfg.max_point_spikes = 256u;
    cfg.biorthogonal = 1;
    cfg.preserve_exact_zeros = 0;

    size_t cap = scar_sci2d_max_encoded_bytes(rows, cols, &cfg);
    uint8_t* blob = (cap > 0u) ? (uint8_t*)scar_aligned_alloc_page(cap) : NULL;
    if (cap == 0u || !blob) {
        free(field); free(rec); free(blob);
        fprintf(stderr, "[FAIL] codec-bench blob alloc\n");
        return 1;
    }

    uint32_t saved_override = scar_parallel_set_max_threads(1u);
    int rc = 1;
    size_t blen = 0u;
    double enc_1t_s = 0.0, enc_mt_s = 0.0, enc_mtl_s = 0.0;
    double enc0_1t_s = 0.0, enc0_mt_s = 0.0, enc0_mtl_s = 0.0;
    size_t blen0 = 0u;
    double dec_1t_s = 0.0, dec_mt_s = 0.0;
    double dec_mtl_s = 0.0;
    int mtl_dec_ok = 0, mtl_enc_ok = 0, mtl_enc0_ok = 0;

    /* 1. SC2DSCAR v2 Full-Matrix Encode & Decode: CPU 1T vs CPU MT vs Apple Metal Zero-Copy */
    blen = scar_sci2d_encode_to_buf(field, rows, cols, &cfg, NULL, blob, cap); /* warmup */
    if (blen == 0u || scar_sci2d_decode_from_buf(blob, blen, NULL, rec, numel, NULL, NULL) != numel) {
        goto cleanup;
    }
    {
        double t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            blen = scar_sci2d_encode_to_buf(field, rows, cols, &cfg, NULL, blob, cap);
            if (blen == 0u) goto cleanup;
        }
        enc_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;

        t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            if (scar_sci2d_decode_from_buf(blob, blen, NULL, rec, numel, NULL, NULL) != numel) goto cleanup;
        }
        dec_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;
    }

    scar_parallel_set_max_threads(0u);
    if (scar_sci2d_encode_to_buf(field, rows, cols, &cfg, NULL, blob, cap) != blen ||
        scar_sci2d_decode_from_buf(blob, blen, NULL, rec, numel, NULL, NULL) != numel) {
        goto cleanup;
    }
    {
        double t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            if (scar_sci2d_encode_to_buf(field, rows, cols, &cfg, NULL, blob, cap) != blen) goto cleanup;
        }
        enc_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;

        t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            if (scar_sci2d_decode_from_buf(blob, blen, NULL, rec, numel, NULL, NULL) != numel) goto cleanup;
        }
        dec_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;
    }

#ifdef SCAR_HAS_METAL
    if (scar_metal_is_available()) {
        size_t mlen = scar_metal_sci2d_encode_zerocopy(field, rows, cols, &cfg, blob, cap);
        if (mlen > 0u) {
            double t0 = scar_monotonic_seconds();
            for (uint32_t it = 0u; it < iters; ++it) {
                if (scar_metal_sci2d_encode_zerocopy(field, rows, cols, &cfg, blob, cap) == 0u) goto cleanup;
            }
            enc_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
            mtl_enc_ok = 1;
        }
        /* Re-encode CPU blob for decode benchmark */
        blen = scar_sci2d_encode_to_buf(field, rows, cols, &cfg, NULL, blob, cap);
        if (blen == 0u) goto cleanup;
        ScarBlockViewV6 bv;
        if (blen > 0u && scar_block_view_v6_bind(blob, blen, 1, &bv) == 0 &&
            scar_metal_sci2d_decode_zerocopy(&bv, rec, numel) == 0) {
            double t0 = scar_monotonic_seconds();
            for (uint32_t it = 0u; it < iters; ++it) {
                if (scar_metal_sci2d_decode_zerocopy(&bv, rec, numel) != 0) goto cleanup;
            }
            dec_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
            mtl_dec_ok = 1;
        }
    }
#endif

    /* 1b. P5 Fast-GPU SC2DSCAR v2 Encode (max_scar_rank=0, max_point_spikes=0): CPU-1T vs CPU-MT vs Metal-ZC */
    {
        ScarSci2DConfig cfg0 = cfg;
        cfg0.max_scar_rank    = 0u;
        cfg0.max_point_spikes = 0u;
        scar_parallel_set_max_threads(1u);
        blen0 = scar_sci2d_encode_to_buf(field, rows, cols, &cfg0, NULL, blob, cap);
        if (blen0 == 0u) goto cleanup;
        double t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            if (scar_sci2d_encode_to_buf(field, rows, cols, &cfg0, NULL, blob, cap) == 0u) goto cleanup;
        }
        enc0_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;

        scar_parallel_set_max_threads(0u);
        (void)scar_sci2d_encode_to_buf(field, rows, cols, &cfg0, NULL, blob, cap);
        t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            if (scar_sci2d_encode_to_buf(field, rows, cols, &cfg0, NULL, blob, cap) == 0u) goto cleanup;
        }
        enc0_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;
#ifdef SCAR_HAS_METAL
        if (scar_metal_is_available() &&
            scar_metal_sci2d_encode_zerocopy(field, rows, cols, &cfg0, blob, cap) > 0u) {
            t0 = scar_monotonic_seconds();
            for (uint32_t it = 0u; it < iters; ++it) {
                if (scar_metal_sci2d_encode_zerocopy(field, rows, cols, &cfg0, blob, cap) == 0u) goto cleanup;
            }
            enc0_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
            mtl_enc0_ok = 1;
        }
#endif
    }

    /* 2. Batch Block-64 Quantize: CPU 1T vs CPU MT vs Apple Metal Zero-Copy */
    {
        const size_t n_blocks = numel / 64u;
        const size_t q_bytes  = n_blocks * 64u * sizeof(float);
        const size_t c_stride = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 8u : 16u;
        uint8_t* codes_buf = (n_blocks > 0u) ? (uint8_t*)scar_aligned_alloc_page(n_blocks * c_stride) : NULL;
        float* scales_buf  = (n_blocks > 0u) ? (float*)scar_aligned_alloc_page(n_blocks * sizeof(float)) : NULL;
        if (n_blocks == 0u || !codes_buf || !scales_buf) {
            free(codes_buf); free(scales_buf);
            goto cleanup;
        }
        BenchQuantChunkCtx qctx;
        qctx.in_blocks   = field;
        qctx.codec_mode  = codec_mode;
        qctx.d4_soa      = scar_sci_get_default_d4_soa();
        qctx.signs64     = scar_sci_get_default_signs64();
        qctx.out_codes   = codes_buf;
        qctx.out_scales  = scales_buf;
        qctx.code_stride = c_stride;

        scar_parallel_set_max_threads(1u);
        for (size_t b = 0u; b < n_blocks; ++b) bench_quant_blocks_worker(b, n_blocks, &qctx);
        double t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            for (size_t b = 0u; b < n_blocks; ++b) bench_quant_blocks_worker(b, n_blocks, &qctx);
        }
        double q_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;

        scar_parallel_set_max_threads(0u);
        scar_parallel_chunks_run(n_blocks, 64u, bench_quant_blocks_worker, &qctx);
        t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            scar_parallel_chunks_run(n_blocks, 64u, bench_quant_blocks_worker, &qctx);
        }
        double q_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;

        double q_mtl_s = 0.0;
        int mtl_q_ok = 0;
#ifdef SCAR_HAS_METAL
        if (scar_metal_is_available() &&
            scar_metal_sci2d_quantize_blocks_zerocopy(
                field, n_blocks, codec_mode, 1, 1, 0, NULL, qctx.signs64,
                qctx.out_codes, qctx.out_scales, NULL) == 0) {
            t0 = scar_monotonic_seconds();
            for (uint32_t it = 0u; it < iters; ++it) {
                if (scar_metal_sci2d_quantize_blocks_zerocopy(
                        field, n_blocks, codec_mode, 1, 1, 0, NULL, qctx.signs64,
                        qctx.out_codes, qctx.out_scales, NULL) != 0) {
                    free(codes_buf); free(scales_buf);
                    goto cleanup;
                }
            }
            q_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
            mtl_q_ok = 1;
        }
#endif
        free(codes_buf);
        free(scales_buf);

        /* 3. Oblique Projector Apply [64 x 65536] (16 MiB, R=8): CPU 1T vs CPU MT vs Metal Tiled-32 */
        const uint32_t Dp = 64u, Tp = 65536u, Rp = 8u;
        const size_t p_bytes = (size_t)Dp * (size_t)Tp * sizeof(float);
        float* pin  = (float*)scar_aligned_alloc_page(p_bytes);
        float* pout = (float*)scar_aligned_alloc_page(p_bytes);
        if (!pin || !pout) {
            free(pin); free(pout);
            goto cleanup;
        }
        for (size_t i = 0u; i < (size_t)Dp * Tp; ++i) {
            pin[i] = sinf(0.017f * (float)(i & 1023u)) + 0.5f * cosf(0.031f * (float)(i >> 6));
        }
        ScarObliqueProjector proj;
        memset(&proj, 0, sizeof(proj));
        proj.dim = Dp;
        proj.eff_rank = Rp;
        proj.u_j = (float*)calloc((size_t)Dp * Rp, sizeof(float));
        proj.u_tilde_j = (float*)calloc((size_t)Dp * Rp, sizeof(float));
        if (!proj.u_j || !proj.u_tilde_j) {
            scar_oblique_projector_free(&proj);
            free(pin); free(pout);
            goto cleanup;
        }
        for (uint32_t k = 0u; k < Rp; ++k) {
            double n2 = 0.0;
            for (uint32_t d = 0u; d < Dp; ++d) {
                float v = cosf(0.25f * (float)(k + 1u) * (float)d + 0.13f * (float)k);
                proj.u_j[(size_t)d * Rp + k] = v;
                proj.u_tilde_j[(size_t)d * Rp + k] = 0.9f * v + 0.1f * sinf(0.19f * (float)d);
                n2 += (double)v * (double)v;
            }
            float inv = (float)scar_safe_inv_sqrt_f64(n2, 1e-12, 1);
            for (uint32_t d = 0u; d < Dp; ++d) {
                proj.u_j[(size_t)d * Rp + k] *= inv;
                proj.u_tilde_j[(size_t)d * Rp + k] *= inv;
            }
        }

        scar_parallel_set_max_threads(1u);
        if (scar_oblique_projector_apply_2e_f32(&proj, pin, Tp, pout) != 0) {
            scar_oblique_projector_free(&proj); free(pin); free(pout); goto cleanup;
        }
        t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            if (scar_oblique_projector_apply_2e_f32(&proj, pin, Tp, pout) != 0) {
                scar_oblique_projector_free(&proj); free(pin); free(pout); goto cleanup;
            }
        }
        double p_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;

        scar_parallel_set_max_threads(0u);
        if (scar_oblique_projector_apply_2e_f32(&proj, pin, Tp, pout) != 0) {
            scar_oblique_projector_free(&proj); free(pin); free(pout); goto cleanup;
        }
        t0 = scar_monotonic_seconds();
        for (uint32_t it = 0u; it < iters; ++it) {
            if (scar_oblique_projector_apply_2e_f32(&proj, pin, Tp, pout) != 0) {
                scar_oblique_projector_free(&proj); free(pin); free(pout); goto cleanup;
            }
        }
        double p_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;

        double p_mtl_s = 0.0;
        int mtl_p_ok = 0;
#ifdef SCAR_HAS_METAL
        if (scar_metal_is_available() &&
            scar_metal_oblique_proj_apply_zerocopy(proj.u_j, proj.u_tilde_j, pin, pout, Dp, Tp, Rp) == 0) {
            t0 = scar_monotonic_seconds();
            for (uint32_t it = 0u; it < iters; ++it) {
                if (scar_metal_oblique_proj_apply_zerocopy(proj.u_j, proj.u_tilde_j, pin, pout, Dp, Tp, Rp) != 0) {
                    scar_oblique_projector_free(&proj); free(pin); free(pout); goto cleanup;
                }
            }
            p_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
            mtl_p_ok = 1;
        }
#endif
        scar_oblique_projector_free(&proj);
        free(pin);
        free(pout);

        double raw_mb = (double)raw_bytes / 1e6;
        double q_mb   = (double)q_bytes / 1e6;
        double p_mb   = (double)p_bytes / 1e6;
        const char* cname = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? "Gosset E8" : "D4 VQ4";

        printf("=== M5.6/P5 Codec & Physics Throughput Benchmark [%ux%u = %.2f MB, %s, threads=%u, iters=%u] ===\n",
               rows, cols, raw_mb, cname, scar_parallel_get_max_threads(), iters);
        printf("  1a. SC2DSCAR v2 Encode r=8 (%.2fx):  CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
               (double)raw_bytes / (double)blen,
               raw_mb / fmax(enc_1t_s, 1e-9),
               raw_mb / fmax(enc_mt_s, 1e-9),
               enc_1t_s / fmax(enc_mt_s, 1e-9));
        if (mtl_enc_ok) {
            printf(" | Metal-ZC=%.1f MB/s (%.2fx vs 1T)\n",
                   raw_mb / fmax(enc_mtl_s, 1e-9),
                   enc_1t_s / fmax(enc_mtl_s, 1e-9));
        } else {
            printf("\n");
        }
        printf("  1b. SC2DSCAR v2 Encode r=0 (%.2fx):  CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
               (double)raw_bytes / (double)blen0,
               raw_mb / fmax(enc0_1t_s, 1e-9),
               raw_mb / fmax(enc0_mt_s, 1e-9),
               enc0_1t_s / fmax(enc0_mt_s, 1e-9));
        if (mtl_enc0_ok) {
            printf(" | Metal-ZC=%.1f MB/s (%.2fx vs 1T)\n",
                   raw_mb / fmax(enc0_mtl_s, 1e-9),
                   enc0_1t_s / fmax(enc0_mtl_s, 1e-9));
        } else {
            printf("\n");
        }
        printf("  2. SC2DSCAR v2 Decode:               CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
               raw_mb / fmax(dec_1t_s, 1e-9),
               raw_mb / fmax(dec_mt_s, 1e-9),
               dec_1t_s / fmax(dec_mt_s, 1e-9));
        if (mtl_dec_ok) {
            printf(" | Metal-ZC=%.1f MB/s (%.2fx vs 1T)\n",
                   raw_mb / fmax(dec_mtl_s, 1e-9),
                   dec_1t_s / fmax(dec_mtl_s, 1e-9));
        } else {
            printf("\n");
        }
        printf("  3. Block-64 Batch Quant (%zu blks):  CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
               n_blocks,
               q_mb / fmax(q_1t_s, 1e-9),
               q_mb / fmax(q_mt_s, 1e-9),
               q_1t_s / fmax(q_mt_s, 1e-9));
        if (mtl_q_ok) {
            printf(" | Metal-ZC=%.1f MB/s (%.2fx vs 1T)\n",
                   q_mb / fmax(q_mtl_s, 1e-9),
                   q_1t_s / fmax(q_mtl_s, 1e-9));
        } else {
            printf("\n");
        }
        printf("  4. Oblique Proj [%ux%u, R=%u]:    CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
               Dp, Tp, Rp,
               p_mb / fmax(p_1t_s, 1e-9),
               p_mb / fmax(p_mt_s, 1e-9),
               p_1t_s / fmax(p_mt_s, 1e-9));
        if (mtl_p_ok) {
            printf(" | Metal-Tiled32=%.1f MB/s (%.2fx vs 1T)\n",
                   p_mb / fmax(p_mtl_s, 1e-9),
                   p_1t_s / fmax(p_mtl_s, 1e-9));
        } else {
            printf("\n");
        }

        /* 5-7. P4 3D Scientific Codec (SCARNDv1 3D Decode/Project + SZR6 v2 3D F64 Decode) */
        {
            const uint64_t sh3[3] = {32ULL, 128ULL, 512ULL}; /* 2,097,152 voxels = 8.39 MB F32 / 16.78 MB F64 */
            const uint32_t nd0 = 32u, nd1 = 128u, nd2 = 512u, nk = 8u;
            const size_t nm_sp = (size_t)nd1 * (size_t)nd2;
            const size_t n3    = (size_t)nd0 * nm_sp;
            const size_t b3_f32 = n3 * sizeof(float);
            const size_t b3_f64 = n3 * sizeof(double);
            float*  cube3  = (float*)scar_aligned_alloc_page(b3_f32);
            float*  rec3   = (float*)scar_aligned_alloc_page(b3_f32);
            float*  uspec3 = (float*)scar_aligned_alloc_page((size_t)nd0 * nk * sizeof(float));
            float*  emap3  = (float*)scar_aligned_alloc_page((size_t)nk * nm_sp * sizeof(float));
            double* f64_3  = (double*)scar_aligned_alloc_page(b3_f64);
            double* rec_f64_3 = (double*)scar_aligned_alloc_page(b3_f64);
            if (cube3 && rec3 && uspec3 && emap3 && f64_3 && rec_f64_3) {
                for (uint32_t t = 0u; t < nd0; ++t) {
                    float c_t = cosf(0.1963495f * (float)t);
                    float s_t = sinf(0.3926991f * (float)t);
                    for (uint32_t k = 0u; k < nk; ++k) {
                        uspec3[(size_t)t * nk + k] = 0.25f * cosf(0.1963495f * (float)(t + 1u) * (float)(k + 1u));
                    }
                    for (uint32_t y = 0u; y < nd1; ++y) {
                        for (uint32_t x = 0u; x < nd2; ++x) {
                            size_t idx = (size_t)t * nm_sp + (size_t)y * nd2 + x;
                            float v = 2.0f + c_t * sinf(0.05f * (float)y + 0.02f * (float)x) +
                                      0.35f * s_t * cosf(0.08f * (float)y - 0.03f * (float)x);
                            cube3[idx] = v;
                            f64_3[idx] = 1e-19 * (double)v; /* LIGO-scale F64 3D volume */
                        }
                    }
                }

                ScarNDConfig ncfg;
                scar_nd_default_config(&ncfg, nk, codec_mode);
                ncfg.spatial_cfg.max_scar_rank = 0u;
                ncfg.max_3d_spikes = 0u;
                size_t ncap = scar_nd_max_encoded_bytes(sh3, 3u, &ncfg);
                uint8_t* nblob = (ncap > 0u) ? (uint8_t*)scar_aligned_alloc_page(ncap) : NULL;
                size_t nlen = (nblob != NULL) ? scar_nd_encode_to_buf(cube3, sh3, 3u, &ncfg, NULL, nblob, ncap) : 0u;
                ScarNDMmapView nv;
                if (nlen > 0u && scar_nd_bind_view(nblob, nlen, 1, &nv) == 0) {
                    scar_parallel_set_max_threads(1u);
                    t0 = scar_monotonic_seconds();
                    for (uint32_t it = 0u; it < iters; ++it) {
                        (void)scar_nd_encode_to_buf(cube3, sh3, 3u, &ncfg, NULL, nblob, ncap);
                    }
                    double nd_enc_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;

                    scar_parallel_set_max_threads(0u);
                    t0 = scar_monotonic_seconds();
                    for (uint32_t it = 0u; it < iters; ++it) {
                        (void)scar_nd_encode_to_buf(cube3, sh3, 3u, &ncfg, NULL, nblob, ncap);
                    }
                    double nd_enc_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;

                    double nd_enc_mtl_s = 0.0;
                    int nd_enc_mtl_ok = 0;
#ifdef SCAR_HAS_METAL
                    if (scar_metal_is_available() &&
                        scar_metal_nd_encode_zerocopy(cube3, sh3, 3u, &ncfg, nblob, ncap) > 0u) {
                        t0 = scar_monotonic_seconds();
                        for (uint32_t it = 0u; it < iters; ++it) {
                            (void)scar_metal_nd_encode_zerocopy(cube3, sh3, 3u, &ncfg, nblob, ncap);
                        }
                        nd_enc_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
                        nd_enc_mtl_ok = 1;
                    }
#endif
                    nlen = scar_nd_encode_to_buf(cube3, sh3, 3u, &ncfg, NULL, nblob, ncap);
                    if (nlen == 0u || scar_nd_bind_view(nblob, nlen, 1, &nv) != 0) {
                        free(nblob); free(rec3); free(cube3);
                        goto cleanup;
                    }
                    double b3_mb_e = (double)b3_f32 / 1e6;
                    printf("  5a. SCARNDv1 3D Encode (%.2fx):     CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
                           (double)b3_f32 / (double)nlen,
                           b3_mb_e / fmax(nd_enc_1t_s, 1e-9),
                           b3_mb_e / fmax(nd_enc_mt_s, 1e-9),
                           nd_enc_1t_s / fmax(nd_enc_mt_s, 1e-9));
                    if (nd_enc_mtl_ok) {
                        printf(" | Metal-ZC=%.1f MB/s (%.2fx vs 1T)\n",
                               b3_mb_e / fmax(nd_enc_mtl_s, 1e-9), nd_enc_1t_s / fmax(nd_enc_mtl_s, 1e-9));
                    } else {
                        printf("\n");
                    }
                    scar_parallel_set_max_threads(1u);
                    (void)scar_nd_decode_from_buf(nblob, nlen, NULL, rec3, n3, NULL, NULL);
                    t0 = scar_monotonic_seconds();
                    for (uint32_t it = 0u; it < iters; ++it) {
                        (void)scar_nd_decode_from_buf(nblob, nlen, NULL, rec3, n3, NULL, NULL);
                    }
                    double nd_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;

                    scar_parallel_set_max_threads(0u);
                    (void)scar_nd_decode_from_buf(nblob, nlen, NULL, rec3, n3, NULL, NULL);
                    t0 = scar_monotonic_seconds();
                    for (uint32_t it = 0u; it < iters; ++it) {
                        (void)scar_nd_decode_from_buf(nblob, nlen, NULL, rec3, n3, NULL, NULL);
                    }
                    double nd_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;

                    double nd_mtl_s = 0.0, prj_mtl_s = 0.0;
                    int nd_mtl_ok = 0, prj_mtl_ok = 0;
#ifdef SCAR_HAS_METAL
                    if (scar_metal_is_available() && scar_metal_nd_decode_zerocopy(&nv, rec3, n3) == 0) {
                        t0 = scar_monotonic_seconds();
                        for (uint32_t it = 0u; it < iters; ++it) {
                            (void)scar_metal_nd_decode_zerocopy(&nv, rec3, n3);
                        }
                        nd_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
                        nd_mtl_ok = 1;
                    }
                    if (scar_metal_is_available() &&
                        scar_metal_nd_project_3d_zerocopy(cube3, uspec3, nd0, (uint32_t)nm_sp, nk, emap3) == 0) {
                        t0 = scar_monotonic_seconds();
                        for (uint32_t it = 0u; it < iters; ++it) {
                            (void)scar_metal_nd_project_3d_zerocopy(cube3, uspec3, nd0, (uint32_t)nm_sp, nk, emap3);
                        }
                        prj_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
                        prj_mtl_ok = 1;
                    }
#endif
                    double b3_mb = (double)b3_f32 / 1e6;
                    printf("  5. SCARNDv1 3D Decode (comp=%.2fx):  CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
                           (double)b3_f32 / (double)nlen,
                           b3_mb / fmax(nd_1t_s, 1e-9),
                           b3_mb / fmax(nd_mt_s, 1e-9),
                           nd_1t_s / fmax(nd_mt_s, 1e-9));
                    if (nd_mtl_ok) {
                        printf(" | Metal-ZC=%.1f MB/s (%.2fx vs 1T)\n",
                               b3_mb / fmax(nd_mtl_s, 1e-9), nd_1t_s / fmax(nd_mtl_s, 1e-9));
                    } else {
                        printf("\n");
                    }
                    if (prj_mtl_ok) {
                        printf("  6. SCARNDv1 3D Tucker Project:       Metal-ZC=%.1f MB/s\n",
                               b3_mb / fmax(prj_mtl_s, 1e-9));
                    }
                }
                free(nblob);

                /* SZR6 v2 3D F64 Decode (16.78 MB LIGO-scale F64) */
                ScarStrideView vs64, vd64;
                scar_stride_view_init_contiguous(&vs64, f64_3, sh3, 3u, SCAR_ZARR_DTYPE_F64, 0);
                scar_stride_view_init_contiguous(&vd64, rec_f64_3, sh3, 3u, SCAR_ZARR_DTYPE_F64, 0);
                size_t zcap64 = scar_zarr3_nd_max_encoded_bytes(&vs64, &cfg);
                uint8_t* zblob64 = (zcap64 > 0u) ? (uint8_t*)scar_aligned_alloc_page(zcap64) : NULL;
                size_t zlen64 = (zblob64 != NULL)
                    ? scar_zarr3_nd_encode_strided(&vs64, &cfg, 0, NULL, zblob64, zcap64)
                    : 0u;
                if (zlen64 > 0u) {
                    scar_parallel_set_max_threads(1u);
                    (void)scar_zarr3_nd_decode_strided(zblob64, zlen64, NULL, &vd64);
                    t0 = scar_monotonic_seconds();
                    for (uint32_t it = 0u; it < iters; ++it) {
                        (void)scar_zarr3_nd_decode_strided(zblob64, zlen64, NULL, &vd64);
                    }
                    double z_1t_s = (scar_monotonic_seconds() - t0) / (double)iters;

                    scar_parallel_set_max_threads(0u);
                    (void)scar_zarr3_nd_decode_strided(zblob64, zlen64, NULL, &vd64);
                    t0 = scar_monotonic_seconds();
                    for (uint32_t it = 0u; it < iters; ++it) {
                        (void)scar_zarr3_nd_decode_strided(zblob64, zlen64, NULL, &vd64);
                    }
                    double z_mt_s = (scar_monotonic_seconds() - t0) / (double)iters;

                    double z_mtl_s = 0.0;
                    int z_mtl_ok = 0;
#ifdef SCAR_HAS_METAL
                    if (scar_metal_is_available() &&
                        scar_metal_zarr3_nd_decode_contig_zerocopy(
                            zblob64, zlen64, rec_f64_3, b3_f64, SCAR_ZARR_DTYPE_F64, 0) == 0) {
                        t0 = scar_monotonic_seconds();
                        for (uint32_t it = 0u; it < iters; ++it) {
                            (void)scar_metal_zarr3_nd_decode_contig_zerocopy(
                                zblob64, zlen64, rec_f64_3, b3_f64, SCAR_ZARR_DTYPE_F64, 0);
                        }
                        z_mtl_s = (scar_monotonic_seconds() - t0) / (double)iters;
                        z_mtl_ok = 1;
                    }
#endif
                    double b64_mb = (double)b3_f64 / 1e6;
                    printf("  7. SZR6 v2 3D F64 Decode (comp=%.2fx): CPU-1T=%.1f MB/s | CPU-MT=%.1f MB/s (%.2fx)",
                           (double)b3_f64 / (double)zlen64,
                           b64_mb / fmax(z_1t_s, 1e-9),
                           b64_mb / fmax(z_mt_s, 1e-9),
                           z_1t_s / fmax(z_mt_s, 1e-9));
                    if (z_mtl_ok) {
                        printf(" | Metal-ZC=%.1f MB/s (%.2fx vs 1T)\n",
                               b64_mb / fmax(z_mtl_s, 1e-9), z_1t_s / fmax(z_mtl_s, 1e-9));
                    } else {
                        printf("\n");
                    }
                }
                free(zblob64);
            }
            free(cube3); free(rec3); free(uspec3); free(emap3); free(f64_3); free(rec_f64_3);
        }
        rc = 0;
    }

cleanup:
    scar_parallel_set_max_threads(saved_override);
    free(field);
    free(rec);
    free(blob);
    return rc;
}

static void print_usage(void) {
    fprintf(stderr,
            "Usage: scar-physics-bench <verify-sha256 | bench-all | gather-bench | codec-bench | rfi-filter> [options]\n"
            "  verify-sha256 --data-dir <dir>\n"
            "  bench-all     --data-dir <dir> [--out <audit.txt>] [--stel <audit.stel>]\n"
            "  gather-bench  [--rows 256] [--cols 1024] [--e8 | --vq4] [--iters 20000]\n"
            "  codec-bench   [--rows 1024] [--cols 4096] [--e8 | --vq4] [--iters 5]\n"
            "  rfi-filter    [--n-ant 64] [--jammer-amp 1000]\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const char* cmd = argv[1];
    const char* data_dir = "../data/public_physical_benchmarks";
    const char* out_path = NULL;
    const char* stel_path = NULL;
    uint32_t rows = 256u, cols = 1024u, iters = 20000u, n_ant = 64u;
    float jammer_amp = 1000.0f;
    uint32_t codec_mode = SCAR_SCI2D_CODEC_GOSSET_E8;

    int is_verify = (strcmp(cmd, "verify-sha256") == 0);
    int is_bench  = (strcmp(cmd, "bench-all") == 0);
    int is_gather = (strcmp(cmd, "gather-bench") == 0);
    int is_codec  = (strcmp(cmd, "codec-bench") == 0);
    int is_rfi    = (strcmp(cmd, "rfi-filter") == 0);
    if (!is_verify && !is_bench && !is_gather && !is_codec && !is_rfi) {
        fprintf(stderr, "Unknown subcommand: %s\n", cmd);
        print_usage();
        return 1;
    }
    if (is_codec) {
        rows = 1024u;
        cols = 4096u;
        iters = 5u;
    }

    /* Law 10 Fail-Closed CLI Option Parsing */
    for (int i = 2; i < argc; ++i) {
        const char* opt = argv[i];
        if ((is_verify || is_bench) && strcmp(opt, "--data-dir") == 0) {
            if (scar_cli_parse_path_arg("[FAIL]", "--data-dir", argc, argv, &i, &data_dir) != 0) return 1;
        } else if (is_bench && strcmp(opt, "--out") == 0) {
            if (scar_cli_parse_path_arg("[FAIL]", "--out", argc, argv, &i, &out_path) != 0) return 1;
        } else if (is_bench && strcmp(opt, "--stel") == 0) {
            if (scar_cli_parse_path_arg("[FAIL]", "--stel", argc, argv, &i, &stel_path) != 0) return 1;
        } else if ((is_gather || is_codec) && strcmp(opt, "--rows") == 0) {
            if (i + 1 >= argc || scar_cli_parse_u32_bounded("[FAIL]", "--rows", argv[++i], 8u, 16384u, &rows) != 0) {
                return 1;
            }
        } else if ((is_gather || is_codec) && strcmp(opt, "--cols") == 0) {
            if (i + 1 >= argc || scar_cli_parse_u32_bounded("[FAIL]", "--cols", argv[++i], 8u, 16384u, &cols) != 0) {
                return 1;
            }
        } else if ((is_gather || is_codec) && strcmp(opt, "--iters") == 0) {
            if (i + 1 >= argc || scar_cli_parse_u32_bounded("[FAIL]", "--iters", argv[++i], 1u, 10000000u, &iters) != 0) {
                return 1;
            }
        } else if ((is_gather || is_codec) && strcmp(opt, "--e8") == 0) {
            codec_mode = SCAR_SCI2D_CODEC_GOSSET_E8;
        } else if ((is_gather || is_codec) && strcmp(opt, "--vq4") == 0) {
            codec_mode = SCAR_SCI2D_CODEC_D4_VQ4;
        } else if (is_rfi && strcmp(opt, "--n-ant") == 0) {
            if (i + 1 >= argc || scar_cli_parse_u32_bounded("[FAIL]", "--n-ant", argv[++i], 4u, 1024u, &n_ant) != 0) {
                return 1;
            }
        } else if (is_rfi && strcmp(opt, "--jammer-amp") == 0) {
            if (i + 1 >= argc || parse_f32_bounded_cli("--jammer-amp", argv[++i], 1e-3f, 1e7f, &jammer_amp) != 0) {
                fprintf(stderr, "Invalid --jammer-amp (expected finite float in [1e-3..1e7])\n");
                return 1;
            }
        } else {
            fprintf(stderr, "Unknown or invalid option for '%s': %s\n", cmd, opt);
            print_usage();
            return 1;
        }
    }

    if (is_verify) {
        char mpath[1024];
        if (fmt_path(mpath, sizeof(mpath), data_dir, "manifest_expanded_v2_sha256.json") != 0) {
            fprintf(stderr, "[FAIL] manifest path overflow\n");
            return 1;
        }
        ScarManifestAuditResult res;
        int rc = scar_physics_verify_manifest_sha256(data_dir, mpath, &res);
        printf("SHA-256 Manifest [Legacy/Outdated v2]: %u/%u verified (%llu bytes) -> %s\n",
               res.files_verified, res.files_expected, (unsigned long long)res.total_verified_bytes,
               (rc == 0) ? "PASS" : "FAIL");
        if (rc != 0) return 1;

        char mpath_v3[1024];
        if (fmt_path(mpath_v3, sizeof(mpath_v3), data_dir, "manifest_modern_v3_sha256.json") != 0) {
            fprintf(stderr, "[FAIL] Modern v3 manifest path overflow\n");
            return 1;
        }
        if (!scar_file_is_absent_enoent(mpath_v3)) {
            ScarManifestAuditResult res_v3;
            int rc_v3 = scar_physics_verify_manifest_sha256(data_dir, mpath_v3, &res_v3);
            printf("SHA-256 Manifest [Modern Era v3 2021-2026]: %u/%u verified (%llu bytes) -> %s\n",
                   res_v3.files_verified, res_v3.files_expected, (unsigned long long)res_v3.total_verified_bytes,
                   (rc_v3 == 0) ? "PASS" : "FAIL");
            if (rc_v3 != 0) return 1;
        }
        return 0;
    }

    if (is_bench) {
        return run_bench_all(data_dir, out_path, stel_path);
    }

    if (is_rfi) {
        return run_rfi_filter(n_ant, jammer_amp);
    }

    if (is_codec) {
        return run_codec_bench(rows, cols, codec_mode, iters);
    }

    /* gather-bench */
    if ((size_t)rows > SCAR_BENCH_MAX_ELEMS / (size_t)cols) {
        fprintf(stderr, "[FAIL] rows * cols exceeds 64M elements cap\n");
        return 1;
    }
    size_t n = (size_t)rows * (size_t)cols;
    float* field = (float*)malloc(n * sizeof(float));
    if (!field || scar_synth_burgers_2d_f32(cols, rows, 20u, field) != 0) {
        fprintf(stderr, "[FAIL] gather-bench field synth/alloc\n");
        free(field);
        return 1;
    }
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, codec_mode);
    char tmp_p[512];
    if (scar_fmt_tmp_path(tmp_p, sizeof(tmp_p), "scar_gather_bench_%lu.scar", (unsigned long)getpid()) != 0 ||
        scar_sci2d_write_file(tmp_p, field, rows, cols, &cfg) != 0) {
        fprintf(stderr, "[FAIL] gather-bench write\n");
        free(field);
        return 1;
    }
    ScarMmapView mv;
    if (scar_mmap_open(tmp_p, 0, &mv) != 0 || mv.byte_len == 0u) {
        fprintf(stderr, "[FAIL] gather-bench mmap\n");
        remove(tmp_p);
        free(field);
        return 1;
    }
    ScarBlockViewV6 bv;
    if (scar_block_view_v6_bind((const uint8_t*)mv.base_ptr, mv.byte_len, 1, &bv) != 0 ||
        bv.blocks_per_row == 0u) {
        fprintf(stderr, "[FAIL] gather-bench bind\n");
        scar_mmap_close(&mv);
        remove(tmp_p);
        free(field);
        return 1;
    }
    float blk[64];
    for (int w = 0; w < 200; ++w) {
        if (scar_v6_read_2d_block_o1(&bv, rows / 2u, bv.blocks_per_row / 2u, blk) != 0) {
            fprintf(stderr, "[FAIL] gather-bench warmup read\n");
            scar_mmap_close(&mv);
            remove(tmp_p);
            free(field);
            return 1;
        }
    }
    double t0 = scar_monotonic_seconds();
    for (uint32_t it = 0u; it < iters; ++it) {
        if (scar_v6_read_2d_block_o1(&bv, it % rows, (it >> 3) % bv.blocks_per_row, blk) != 0) {
            fprintf(stderr, "[FAIL] gather-bench read\n");
            scar_mmap_close(&mv);
            remove(tmp_p);
            free(field);
            return 1;
        }
    }
    double us = ((scar_monotonic_seconds() - t0) / (double)iters) * 1e6;
    printf("Gather O(1) [%ux%u, %s, iters=%u]: %.2fx compression, %.3f us/block\n",
           rows, cols, (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? "Gosset E8" : "D4 VQ4",
           iters, (double)(n * 4u) / (double)mv.byte_len, us);
    scar_mmap_close(&mv);
    remove(tmp_p);
    free(field);
    return 0;
}

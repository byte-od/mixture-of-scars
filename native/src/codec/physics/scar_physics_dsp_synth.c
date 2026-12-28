/*
 * native/src/physics/scar_physics_dsp_synth.c
 *
 * Pure C11 Zero-Dependency Scientific DSP & 100% Zero-Gaussian PhysicalScarLab:
 *   1. In-place Radix-2 Cooley-Tukey FFT / IFFT (FP64, drift-free periodic twiddle refresh)
 *   2. Welch Power Spectral Density (Hann window, 50% overlap, finite-guarded)
 *   3. Exact 4th-Order Butterworth Bandpass Bilinear SOS Filter (pre-warped center + Jury stability check)
 *   4. LIGO GW150914 Spectral Whitening + Bandpass Pipeline (fail-closed parameter validation)
 *   5. Seismic STA/LTA Ratio Detector (NaN-safe, drift-free window refresh, scale-equivariant DBL_MIN)
 *   6. Zero-Gaussian PhysicalScarLab Synthetic Generators (AGENTS.md §5)
 */

#include "scar_physics_lab.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Radix-2 Cooley-Tukey FFT / IFFT (FP64, Drift-Free Twiddle Refresh: L2)
 * ============================================================================ */

int scar_dsp_fft_radix2_f64(double* re, double* im, size_t n_pow2, int inverse) {
    if (re == NULL || im == NULL || n_pow2 == 0u || (n_pow2 & (n_pow2 - 1u)) != 0u) {
        return -1;
    }
    /* Bit-reversal permutation */
    for (size_t i = 1u, j = 0u; i < n_pow2; ++i) {
        size_t bit = n_pow2 >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2u; len <= n_pow2; len <<= 1) {
        double ang = sign * (2.0 * SCAR_PI_F64 / (double)len);
        double wlen_re = cos(ang);
        double wlen_im = sin(ang);
        size_t half = len >> 1;
        for (size_t i = 0u; i < n_pow2; i += len) {
            double w_re = 1.0, w_im = 0.0;
            for (size_t j = 0u; j < half; ++j) {
                /* Refresh exact trig twiddle every 64 butterflies to prevent O(N*eps) drift */
                if ((j & 63u) == 0u && j > 0u) {
                    w_re = cos(ang * (double)j);
                    w_im = sin(ang * (double)j);
                }
                double u_re = re[i + j];
                double u_im = im[i + j];
                double v_re = re[i + j + half] * w_re - im[i + j + half] * w_im;
                double v_im = re[i + j + half] * w_im + im[i + j + half] * w_re;
                re[i + j] = u_re + v_re;
                im[i + j] = u_im + v_im;
                re[i + j + half] = u_re - v_re;
                im[i + j + half] = u_im - v_im;
                double nw_re = w_re * wlen_re - w_im * wlen_im;
                double nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
                w_im = nw_im;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / (double)n_pow2;
        for (size_t i = 0u; i < n_pow2; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
    return 0;
}

/* ============================================================================
 * 2. Welch PSD (Hann Window, 50% Overlap, One-Sided Density) — H11
 * ============================================================================ */

int scar_dsp_welch_psd_f64(
    const double* x,
    size_t n,
    double fs_hz,
    size_t nperseg,
    double* out_freqs,
    double* out_psd
) {
    if (x == NULL || out_freqs == NULL || out_psd == NULL || !scar_isfinite_f64(fs_hz) || fs_hz <= 0.0) return -1;
    if (nperseg < 4u || (nperseg & (nperseg - 1u)) != 0u || n < nperseg || nperseg > SIZE_MAX / sizeof(double)) {
        return -1;
    }

    size_t n_bins = (nperseg >> 1) + 1u;
    double* win = (double*)malloc(nperseg * sizeof(double));
    double* re  = (double*)malloc(nperseg * sizeof(double));
    double* im  = (double*)malloc(nperseg * sizeof(double));
    if (!win || !re || !im) {
        free(win); free(re); free(im);
        return -1;
    }

    double win_pow = 0.0;
    for (size_t i = 0u; i < nperseg; ++i) {
        double w = 0.5 * (1.0 - cos(2.0 * SCAR_PI_F64 * (double)i / (double)nperseg));
        win[i] = w;
        win_pow += w * w;
    }
    memset(out_psd, 0, n_bins * sizeof(double));

    size_t hop = nperseg >> 1;
    size_t n_segs = 0u;
    size_t max_start = n - nperseg;
    for (size_t start = 0u; ; start += hop) {
        double mean = 0.0;
        for (size_t i = 0u; i < nperseg; ++i) {
            double v = scar_isfinite_f64(x[start + i]) ? x[start + i] : 0.0;
            mean += v;
        }
        mean /= (double)nperseg;
        for (size_t i = 0u; i < nperseg; ++i) {
            double v = scar_isfinite_f64(x[start + i]) ? x[start + i] : 0.0;
            re[i] = (v - mean) * win[i];
            im[i] = 0.0;
        }
        scar_dsp_fft_radix2_f64(re, im, nperseg, 0);
        for (size_t k = 0u; k < n_bins; ++k) {
            double p = re[k] * re[k] + im[k] * im[k];
            out_psd[k] += p;
        }
        ++n_segs;
        if (max_start - start < hop) break;
    }
    double scale = 1.0 / (fs_hz * win_pow * (double)(n_segs > 0u ? n_segs : 1u));
    for (size_t k = 0u; k < n_bins; ++k) {
        out_freqs[k] = ((double)k * fs_hz) / (double)nperseg;
        double mult = (k > 0u && k + 1u < n_bins) ? 2.0 : 1.0;
        out_psd[k] *= mult * scale;
    }

    free(win); free(re); free(im);
    return 0;
}

/* ============================================================================
 * 3. Exact 4th-Order Butterworth Bandpass SOS (Bilinear Transform) — H10/S3-BUG-14
 * ============================================================================ */

typedef struct { double re, im; } CpxD;

static inline CpxD cpx_add(CpxD a, CpxD b) { return (CpxD){a.re + b.re, a.im + b.im}; }
static inline CpxD cpx_sub(CpxD a, CpxD b) { return (CpxD){a.re - b.re, a.im - b.im}; }
static inline CpxD cpx_mul(CpxD a, CpxD b) { return (CpxD){a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re}; }
static inline int cpx_div_safe(CpxD a, CpxD b, CpxD* out) {
    double d = b.re * b.re + b.im * b.im;
    if (!(d > 0.0) || !scar_isfinite_f64(d)) return -1;
    out->re = (a.re * b.re + a.im * b.im) / d;
    out->im = (a.im * b.re - a.re * b.im) / d;
    return (scar_isfinite_f64(out->re) && scar_isfinite_f64(out->im)) ? 0 : -1;
}
static inline CpxD cpx_sqrt(CpxD z) {
    double r = hypot(z.re, z.im);
    double re = sqrt(fmax(0.0, 0.5 * (r + z.re)));
    double im = sqrt(fmax(0.0, 0.5 * (r - z.re)));
    if (z.im < 0.0) im = -im;
    return (CpxD){re, im};
}

int scar_dsp_butter4_bandpass_sos(double f_lo_hz, double f_hi_hz, double fs_hz, double out_sos[4][6]) {
    if (out_sos == NULL || !scar_isfinite_f64(fs_hz) || !scar_isfinite_f64(f_lo_hz) || !scar_isfinite_f64(f_hi_hz) ||
        fs_hz <= 0.0 || f_lo_hz <= 0.0 || f_hi_hz <= f_lo_hz || f_hi_hz >= 0.5 * fs_hz) {
        return -1;
    }
    double two_fs = 2.0 * fs_hz;
    double w1 = two_fs * tan(SCAR_PI_F64 * f_lo_hz / fs_hz);
    double w2 = two_fs * tan(SCAR_PI_F64 * f_hi_hz / fs_hz);
    double bw = w2 - w1;
    double w0_sq = w1 * w2;
    if (!scar_isfinite_f64(bw) || !(bw > 0.0) || !scar_isfinite_f64(w0_sq) || !(w0_sq > 0.0)) return -1;

    CpxD z_poles[4];
    int pi = 0;
    for (int k = 0; k < 2; ++k) {
        double theta = SCAR_PI_F64 * (2.0 * (double)k + 5.0) / 8.0;
        CpxD pk = {cos(theta), sin(theta)};
        CpxD half_bw_p = {0.5 * bw * pk.re, 0.5 * bw * pk.im};
        CpxD disc = cpx_sub(cpx_mul(half_bw_p, half_bw_p), (CpxD){w0_sq, 0.0});
        CpxD root = cpx_sqrt(disc);
        CpxD s1 = cpx_add(half_bw_p, root);
        CpxD s2 = cpx_sub(half_bw_p, root);
        if (cpx_div_safe((CpxD){two_fs + s1.re, s1.im}, (CpxD){two_fs - s1.re, -s1.im}, &z_poles[pi++]) != 0 ||
            cpx_div_safe((CpxD){two_fs + s2.re, s2.im}, (CpxD){two_fs - s2.re, -s2.im}, &z_poles[pi++]) != 0) {
            return -1;
        }
    }

    /* H10/S3-BUG-14 fix: exact bilinear-prewarped passband center frequency! */
    double w_mid = 2.0 * atan(sqrt(w0_sq) / two_fs);
    CpxD ejw_inv = {cos(-w_mid), sin(-w_mid)};
    CpxD ejw_inv2 = cpx_mul(ejw_inv, ejw_inv);

    for (int m = 0; m < 4; ++m) {
        double a1 = -2.0 * z_poles[m].re;
        double a2 = z_poles[m].re * z_poles[m].re + z_poles[m].im * z_poles[m].im;
        /* Jury stability criterion for strictly stable causal biquad: |z_p| < 1 */
        if (!scar_isfinite_f64(a1) || !scar_isfinite_f64(a2) || !(a2 < 1.0) || !(fabs(a1) < 1.0 + a2)) {
            return -1;
        }
        double b0 = 1.0, b1 = 0.0, b2 = -1.0;
        CpxD num = {b0 + b1 * ejw_inv.re + b2 * ejw_inv2.re, b1 * ejw_inv.im + b2 * ejw_inv2.im};
        CpxD den = {1.0 + a1 * ejw_inv.re + a2 * ejw_inv2.re, a1 * ejw_inv.im + a2 * ejw_inv2.im};
        CpxD h;
        if (cpx_div_safe(num, den, &h) != 0) return -1;
        double mag = hypot(h.re, h.im);
        if (!(mag > 1e-18) || !scar_isfinite_f64(mag)) return -1;
        double inv_g = 1.0 / mag;
        out_sos[m][0] = b0 * inv_g;
        out_sos[m][1] = b1 * inv_g;
        out_sos[m][2] = b2 * inv_g;
        out_sos[m][3] = 1.0;
        out_sos[m][4] = a1;
        out_sos[m][5] = a2;
        for (int j = 0; j < 6; ++j) {
            if (!scar_isfinite_f64(out_sos[m][j])) return -1;
        }
    }
    return 0;
}

void scar_dsp_sosfilt_f64(const double sos[][6], size_t n_sections, const double* x, double* y, size_t n) {
    if (sos == NULL || x == NULL || y == NULL || n == 0u) return;
    if (y != x) memcpy(y, x, n * sizeof(double));
    for (size_t s = 0u; s < n_sections; ++s) {
        double b0 = sos[s][0], b1 = sos[s][1], b2 = sos[s][2];
        double a1 = sos[s][4], a2 = sos[s][5];
        double z1 = 0.0, z2 = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double xi = scar_isfinite_f64(y[i]) ? y[i] : 0.0;
            double yi = b0 * xi + z1;
            z1 = b1 * xi - a1 * yi + z2;
            z2 = b2 * xi - a2 * yi;
            y[i] = yi;
        }
    }
}

int scar_dsp_ligo_whiten_bandpass_f64(
    const double* strain,
    size_t n_samples,
    const double* psd_ref,
    size_t nperseg,
    double fs_hz,
    double f_lo_hz,
    double f_hi_hz,
    float* out_whitened
) {
    /* C6/S3-BUG-04 fix: strict fail-closed entry validation & pre-compute bandpass SOS */
    if (strain == NULL || psd_ref == NULL || out_whitened == NULL || n_samples == 0u) return -1;
    if (nperseg < 4u || (nperseg & (nperseg - 1u)) != 0u || !scar_isfinite_f64(fs_hz) || fs_hz <= 0.0) return -1;
    if (n_samples > (SIZE_MAX >> 1) / sizeof(double)) return -1;

    double sos[4][6];
    if (scar_dsp_butter4_bandpass_sos(f_lo_hz, f_hi_hz, fs_hz, sos) != 0) {
        return -1;
    }

    size_t n_fft = 1u;
    while (n_fft < n_samples) {
        if (n_fft > (SIZE_MAX >> 1) / sizeof(double)) return -1;
        n_fft <<= 1;
    }

    double* re = (double*)calloc(n_fft, sizeof(double));
    double* im = (double*)calloc(n_fft, sizeof(double));
    if (!re || !im) { free(re); free(im); return -1; }

    for (size_t i = 0u; i < n_samples; ++i) {
        re[i] = scar_isfinite_f64(strain[i]) ? strain[i] : 0.0;
    }
    scar_dsp_fft_radix2_f64(re, im, n_fft, 0);

    size_t psd_bins = (nperseg >> 1) + 1u; /* >= 3 since nperseg >= 4 */
    double df_psd = fs_hz / (double)nperseg;
    double df_fft = fs_hz / (double)n_fft;

    for (size_t k = 0u; k <= (n_fft >> 1); ++k) {
        double f = (double)k * df_fft;
        double pos = f / df_psd;
        size_t i0 = 0u;
        if (!scar_isfinite_f64(pos) || pos <= 0.0) {
            i0 = 0u;
            pos = 0.0;
        } else if (pos >= (double)(psd_bins - 1u)) {
            i0 = psd_bins - 2u;
            pos = (double)(psd_bins - 1u);
        } else {
            i0 = (size_t)pos;
            if (i0 + 1u >= psd_bins) i0 = psd_bins - 2u;
        }
        double frac = pos - (double)i0;
        if (frac < 0.0) frac = 0.0;
        if (frac > 1.0) frac = 1.0;
        double p0 = scar_isfinite_f64(psd_ref[i0]) ? psd_ref[i0] : 0.0;
        double p1 = scar_isfinite_f64(psd_ref[i0 + 1u]) ? psd_ref[i0 + 1u] : 0.0;
        double asd0 = sqrt(fmax(p0, 1e-50));
        double asd1 = sqrt(fmax(p1, 1e-50));
        double asd = asd0 + frac * (asd1 - asd0);
        double inv_asd = 1.0 / fmax(asd, 1e-25);
        re[k] *= inv_asd;
        im[k] *= inv_asd;
        if (k > 0u && k < (n_fft >> 1)) {
            re[n_fft - k] *= inv_asd;
            im[n_fft - k] *= inv_asd;
        }
    }
    scar_dsp_fft_radix2_f64(re, im, n_fft, 1);
    scar_dsp_sosfilt_f64(sos, 4u, re, re, n_samples);

    for (size_t i = 0u; i < n_samples; ++i) {
        out_whitened[i] = scar_clamp_f64_to_f32(re[i]);
    }

    free(re); free(im);
    return 0;
}

/* H12/S3-BUG-14/R1 fix: NaN-safe, cancellation-free immediate+periodic refresh, DBL_MIN scale-equivariant STA/LTA */
static double stalta_energy_f64(float v) {
    if (!scar_isfinite_f32(v)) return 0.0;
    double d = (double)v;
    double e = d * d;
    return scar_isfinite_f64(e) ? e : (double)FLT_MAX;
}

int scar_dsp_stalta_f32(const float* x, size_t n, uint32_t sta_len, uint32_t lta_len, float* out_ratio) {
    if (x == NULL || out_ratio == NULL || n == 0u || sta_len == 0u || lta_len <= sta_len) return -1;
    double sta_sum = 0.0, lta_sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double e = stalta_energy_f64(x[i]);
        sta_sum += e;
        lta_sum += e;
        double prev_sta = sta_sum;
        double prev_lta = lta_sum;
        double old_s_e = 0.0, old_l_e = 0.0;
        if (i >= (size_t)sta_len) {
            old_s_e = stalta_energy_f64(x[i - sta_len]);
            sta_sum -= old_s_e;
        }
        if (i >= (size_t)lta_len) {
            old_l_e = stalta_energy_f64(x[i - lta_len]);
            lta_sum -= old_l_e;
        }
        int periodic = (i + 1u >= (size_t)lta_len && ((i + 1u) % (size_t)lta_len == 0u));
        if (i + 1u >= (size_t)sta_len &&
            (periodic || sta_sum < 0.0 || !scar_isfinite_f64(sta_sum) ||
             (old_s_e > 0.0 && old_s_e >= 0.25 * prev_sta))) {
            sta_sum = 0.0;
            for (size_t k = 0u; k < (size_t)sta_len; ++k) {
                sta_sum += stalta_energy_f64(x[i - k]);
            }
        }
        if (i + 1u >= (size_t)lta_len &&
            (periodic || lta_sum < 0.0 || !scar_isfinite_f64(lta_sum) || lta_sum < sta_sum ||
             (old_l_e > 0.0 && old_l_e >= 0.25 * prev_lta))) {
            lta_sum = 0.0;
            for (size_t k = 0u; k < (size_t)lta_len; ++k) {
                lta_sum += stalta_energy_f64(x[i - k]);
            }
        }
        if (i + 1u >= (size_t)lta_len) {
            double sta = fmax(sta_sum, 0.0) / (double)sta_len;
            double lta = fmax(lta_sum, 0.0) / (double)lta_len;
            double ratio = (sta == 0.0 && lta == 0.0) ? 1.0 : (sta / fmax(lta, DBL_MIN));
            out_ratio[i] = scar_clamp_f64_to_f32(ratio);
        } else {
            out_ratio[i] = 1.0f;
        }
    }
    return 0;
}

/* ============================================================================
 * 4. 100% Zero-Gaussian PhysicalScarLab Synthetic Generators (AGENTS.md §5)
 * ============================================================================ */

static float det_golden_wave(size_t idx, uint32_t seed) {
    const double phi = SCAR_GOLDEN_PHI_F64;
    double f1 = fmod((double)(seed * 7u + 3u) * phi, 1.0);
    double f2 = fmod((double)(seed * 13u + 5u) * phi * phi, 1.0);
    double ix = (double)idx;
    return (float)(0.55 * cos(2.0 * SCAR_PI_F64 * f1 * (ix + 0.5))
                   + 0.45 * sin(2.0 * SCAR_PI_F64 * f2 * (ix * 1.7 + 1.0)));
}

int scar_synth_rfi_array_f32(
    uint32_t n_ant,
    uint32_t n_cal,
    uint32_t n_obs,
    float beam_jammer_cos,
    float jammer_amp,
    float* out_u_signal,
    float* out_pulsar,
    float* out_cal_mat,
    float* out_obs_mat
) {
    if (n_ant < 4u || n_cal == 0u || n_obs == 0u ||
        !scar_isfinite_f32(beam_jammer_cos) || fabsf(beam_jammer_cos) > 1.0f ||
        !scar_isfinite_f32(jammer_amp) ||
        !out_u_signal || !out_pulsar || !out_cal_mat || !out_obs_mat) {
        return -1;
    }
    double* q0 = (double*)calloc(n_ant, sizeof(double));
    double* q1 = (double*)calloc(n_ant, sizeof(double));
    double* uj = (double*)calloc(n_ant, sizeof(double));
    if (!q0 || !q1 || !uj) { free(q0); free(q1); free(uj); return -1; }

    double n0 = 0.0;
    for (uint32_t r = 0u; r < n_ant; ++r) {
        q0[r] = cos(2.0 * SCAR_PI_F64 * ((double)r + 0.5) * 1.0 / (double)n_ant);
        q1[r] = cos(2.0 * SCAR_PI_F64 * ((double)r + 0.5) * 2.0 / (double)n_ant + SCAR_GOLDEN_PHI_INV_F64);
        n0 += q0[r] * q0[r];
    }
    double inv0 = 1.0 / sqrt(n0);
    for (uint32_t r = 0u; r < n_ant; ++r) q0[r] *= inv0;
    for (int p = 0; p < 2; ++p) {
        double dot = 0.0;
        for (uint32_t r = 0u; r < n_ant; ++r) dot += q0[r] * q1[r];
        for (uint32_t r = 0u; r < n_ant; ++r) q1[r] -= dot * q0[r];
    }
    double n1 = 0.0;
    for (uint32_t r = 0u; r < n_ant; ++r) n1 += q1[r] * q1[r];
    double inv1 = 1.0 / sqrt(n1);
    for (uint32_t r = 0u; r < n_ant; ++r) q1[r] *= inv1;

    double ov = (double)beam_jammer_cos;
    double orth = sqrt(fmax(0.0, 1.0 - ov * ov));
    for (uint32_t r = 0u; r < n_ant; ++r) {
        out_u_signal[r] = (float)q0[r];
        uj[r] = ov * q0[r] + orth * q1[r];
    }

    for (uint32_t t = 0u; t < n_obs; ++t) {
        double u = (n_obs > 1u) ? ((double)t / (double)(n_obs - 1u)) : 0.0;
        double hann = 0.5 * (1.0 - cos(2.0 * SCAR_PI_F64 * u));
        out_pulsar[t] = (float)(sin(2.0 * SCAR_PI_F64 * 42.0 * u) * hann);
    }

    for (uint32_t r = 0u; r < n_ant; ++r) {
        for (uint32_t t = 0u; t < n_cal; ++t) {
            float jw = det_golden_wave(t, 71u);
            float th = det_golden_wave((size_t)r * (size_t)n_cal + t, 72u);
            out_cal_mat[(size_t)r * (size_t)n_cal + t] = jammer_amp * (float)uj[r] * jw + 0.008f * th;
        }
        for (uint32_t t = 0u; t < n_obs; ++t) {
            float jw = det_golden_wave(t, 73u);
            float th = det_golden_wave((size_t)r * (size_t)n_obs + t, 74u);
            out_obs_mat[(size_t)r * (size_t)n_obs + t] =
                out_u_signal[r] * out_pulsar[t] + jammer_amp * (float)uj[r] * jw + 0.008f * th;
        }
    }

    free(q0); free(q1); free(uj);
    return 0;
}

int scar_synth_burgers_2d_f32(uint32_t nx, uint32_t ny, uint32_t steps, float* out_field) {
    if (nx < 8u || ny < 8u || out_field == NULL) return -1;
    if ((size_t)nx > SIZE_MAX / (size_t)ny) return -1;
    size_t n = (size_t)nx * (size_t)ny;
    if (n > SIZE_MAX / sizeof(float)) return -1;

    float* cur = out_field;
    float* nxt = (float*)malloc(n * sizeof(float));
    if (!nxt) return -1;

    /* Deterministic harmonic multi-vortex initial condition (0 Gaussians!) */
    for (uint32_t y = 0u; y < ny; ++y) {
        double fy = 2.0 * SCAR_PI_F64 * (double)y / (double)ny;
        for (uint32_t x = 0u; x < nx; ++x) {
            double fx = 2.0 * SCAR_PI_F64 * (double)x / (double)nx;
            cur[(size_t)y * (size_t)nx + x] =
                (float)(sin(fx) * cos(fy) + 0.45 * sin(2.0 * fx - fy) + 0.25 * cos(fx + 3.0 * fy));
        }
    }

    /* Conservative 2D Rusanov-Burgers shock evolution */
    const float dt = 0.08f;
    const float nu = 0.002f;
    for (uint32_t s = 0u; s < steps; ++s) {
        for (uint32_t y = 0u; y < ny; ++y) {
            uint32_t ym = (y == 0u) ? (ny - 1u) : (y - 1u);
            uint32_t yp = (y + 1u == ny) ? 0u : (y + 1u);
            for (uint32_t x = 0u; x < nx; ++x) {
                uint32_t xm = (x == 0u) ? (nx - 1u) : (x - 1u);
                uint32_t xp = (x + 1u == nx) ? 0u : (x + 1u);
                float u  = cur[(size_t)y * nx + x];
                float ul = cur[(size_t)y * nx + xm];
                float ur = cur[(size_t)y * nx + xp];
                float ud = cur[(size_t)ym * nx + x];
                float uu = cur[(size_t)yp * nx + x];
                float a_x = fmaxf(fabsf(u), fmaxf(fabsf(ul), fabsf(ur)));
                float a_y = fmaxf(fabsf(u), fmaxf(fabsf(ud), fabsf(uu)));
                float fx_r = 0.25f * (u * u + ur * ur) - 0.5f * a_x * (ur - u);
                float fx_l = 0.25f * (ul * ul + u * u) - 0.5f * a_x * (u - ul);
                float fy_u = 0.25f * (u * u + uu * uu) - 0.5f * a_y * (uu - u);
                float fy_d = 0.25f * (ud * ud + u * u) - 0.5f * a_y * (u - ud);
                float lap = (ul + ur + ud + uu - 4.0f * u);
                nxt[(size_t)y * nx + x] = u - dt * ((fx_r - fx_l) + (fy_u - fy_d)) + nu * lap;
            }
        }
        memcpy(cur, nxt, n * sizeof(float));
    }
    free(nxt);
    return 0;
}

int scar_synth_telemetry_50k_f32(uint32_t channels, uint32_t num_steps, float* out_frames, uint8_t* out_is_fault) {
    if (channels < 4u || num_steps == 0u || out_frames == NULL || out_is_fault == NULL) return -1;
    memset(out_is_fault, 0, num_steps);
    for (uint32_t t = 0u; t < num_steps; ++t) {
        float* row = out_frames + (size_t)t * (size_t)channels;
        for (uint32_t c = 0u; c < channels; ++c) {
            row[c] = 0.08f * det_golden_wave((size_t)t * 7u + c * 19u, 11u + (c & 7u));
        }
        if (t == 1200u || t == 14500u || t == 29800u || t == 47500u) {
            uint32_t mode = (t / 14000u) & 3u;
            out_is_fault[t] = (uint8_t)(mode + 1u);
            for (uint32_t c = 0u; c < channels; ++c) {
                row[c] += 6.5f * cosf(2.0f * (float)SCAR_PI_F64 * ((float)c + 0.5f) * (float)(mode + 1u) / (float)channels);
            }
        }
    }
    return 0;
}

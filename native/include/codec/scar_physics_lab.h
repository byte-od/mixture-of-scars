/*
 * native/include/scar_physics_lab.h
 *
 * Sovereign Zero-Dependency C11 Physics Lab I/O, SHA-256 Provenance,
 * RFC 1951/1952 DEFLATE/.gz/.zip Inflater, Scientific Format Parsers
 * (FITS, NetCDF-3 XDR, EDF+C, WFDB-212, GeoCSV), DSP & Zero-Gaussian Generators.
 */

#ifndef SCAR_PHYSICS_LAB_H
#define SCAR_PHYSICS_LAB_H

#include "scar_scientific_codec.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. FIPS 180-4 SHA-256 & 16-File Public Manifest Verifier
 * ============================================================================ */

void scar_sha256_compute(const uint8_t* data, size_t byte_len, uint8_t out_digest[32]);
void scar_sha256_to_hex(const uint8_t digest[32], char out_hex[65]);
int  scar_sha256_file_hex(const char* path, char out_hex[65], uint64_t* out_bytes_opt);

typedef struct {
    uint32_t files_verified;
    uint32_t files_expected;
    uint64_t total_verified_bytes;
    int      all_matched;
} ScarManifestAuditResult;

int scar_physics_verify_manifest_sha256(
    const char* data_dir,
    const char* manifest_json_path,
    ScarManifestAuditResult* out_res
);

/* ============================================================================
 * 2. Pure C11 RFC 1951 DEFLATE / RFC 1952 GZIP / PKZIP Inflater
 *    (Reuses scar_crc32_compute from libscar_codec)
 * ============================================================================ */

int scar_deflate_inflate_raw(
    const uint8_t* src,
    size_t src_len,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
);

int scar_gzip_decompress_buf(
    const uint8_t* gz_buf,
    size_t gz_len,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
);

int scar_gzip_decompress_file(
    const char* path,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
);

int scar_zip_extract_member_file(
    const char* zip_path,
    const char* member_name_substr,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
);

/* ============================================================================
 * 3. Zero-Dependency Scientific File Loaders (All 16 Public Archive Files)
 * ============================================================================ */

typedef struct {
    float*   data;
    uint32_t ndim;
    uint64_t shape[4];
    size_t   numel;
    int      origin_lower; /* 1 when row 0 is bottom/south (FITS WCS, NetCDF CF ascending lat/Y), 0 for top-down */
} ScarPhysicsTensorF32;

void scar_physics_tensor_free(ScarPhysicsTensorF32* t);

/* FITS (Primary HDU + MEF IMAGE/SCI extensions, BITPIX -32/-64/8/16/32, BSCALE/BZERO/BLANK, 1D-4D) */
int scar_io_load_fits_f32(const char* path, int nan_to_zero, ScarPhysicsTensorF32* out_tensor);

/* NetCDF-3 Classic (CDF\x01 / CDF\x02 XDR, fixed & unlimited record vars) */
int scar_io_load_netcdf3_var_f32(
    const char* path,
    const char* var_name,
    int nan_to_zero,
    ScarPhysicsTensorF32* out_tensor
);

/* NPY binary array format (v1.0/v2.0/v3.0, C-order numeric dtypes: b1/i1/u1/i2/u2/i4/u4/i8/u8/f2/f4/f8, LE/BE, 1D-4D) */
int scar_io_load_npy_f32(const char* path, int nan_to_zero, ScarPhysicsTensorF32* out_tensor);

typedef enum {
    SCAR_SCI_FMT_UNKNOWN          = 0,
    SCAR_SCI_FMT_FITS             = 1,
    SCAR_SCI_FMT_NETCDF3          = 2,
    SCAR_SCI_FMT_NPY              = 3,
    SCAR_SCI_FMT_UNSUPPORTED_HDF5 = 4
} ScarSciFileFormat;

ScarSciFileFormat scar_io_detect_scientific_format_bytes(const uint8_t* buf, size_t len);
const char*       scar_io_scientific_format_name(ScarSciFileFormat fmt);

/* Auto-detecting scientific array loader (FITS, NetCDF-3 with optional auto-var, NPY).
 * Fails closed on recognized-but-malformed scientific files (never silently falls back to raw bin). */
int scar_io_load_scientific_array_f32(
    const char* path,
    const char* var_name_opt,
    int nan_to_zero,
    ScarPhysicsTensorF32* out_tensor,
    ScarSciFileFormat* out_fmt_opt,
    char* out_detail_opt,
    size_t out_detail_cap
);

typedef struct {
    size_t   numel;
    size_t   finite_count;
    size_t   orig_nan_count;
    size_t   orig_inf_count;
    size_t   nan_preserved;
    size_t   spurious_nan_count;
    size_t   orig_zero_count;
    size_t   exact_zero_preserved;
    size_t   bitwise_mismatches;
    double   finite_min;
    double   finite_max;
    double   finite_rmse;
    double   rel_rmse;
    double   max_abs_err;
    double   snr_db;
    double   max_zero_bleed;
} ScarSciErrorMetrics;

int scar_sci_eval_metrics_f32(
    const float* orig,
    const float* rec,
    size_t numel,
    ScarSciErrorMetrics* out_m
);

/* PhysioNet EDF / EDF+C (returns [n_channels, total_samples]) */
int scar_io_load_edf_f32(const char* path, uint32_t max_channels, ScarPhysicsTensorF32* out_tensor);

/* MIT-BIH WFDB Format 212 (.hea + .dat + .atr beat/PVC annotations) */
typedef struct {
    int32_t sample_idx;
    int32_t beat_code; /* 1 = Normal, 5 = PVC */
} ScarWfdbBeat;

typedef struct {
    float*        mlii;
    float*        v1;
    size_t        num_samples;
    ScarWfdbBeat* beats;
    size_t        num_beats;
} ScarWfdbRecord;

void scar_wfdb_record_free(ScarWfdbRecord* rec);
int  scar_io_load_wfdb212(const char* hea_path, const char* dat_path, const char* atr_path, ScarWfdbRecord* out_rec);

/* IRIS Tohoku 3-axis GeoCSV -> [3, max_per_axis] ordered (BHZ, BH1, BH2) */
int scar_io_load_geocsv_3axis_f32(
    const char* path,
    uint32_t max_per_axis,
    uint32_t baseline_samples,
    ScarPhysicsTensorF32* out_tensor
);

/* LIGO GW150914 .txt.gz ASCII strain -> double[N] */
int scar_io_load_ligo_gz_f64(const char* gz_path, double** out_samples, size_t* out_count);

/* NASA Space Shuttle .zip ("shuttle.tst") -> feat9[N, 9] + labels[N] */
typedef struct {
    float*   feat9;       /* [num_rows, 9] */
    int32_t* labels;      /* [num_rows] */
    size_t   num_rows;
} ScarShuttleDataset;

void scar_shuttle_dataset_free(ScarShuttleDataset* ds);
int  scar_io_load_shuttle_zip(const char* zip_path, ScarShuttleDataset* out_ds);

/* Maximum width/height accepted by zero-dep C11 PNG writer (fits < 256 MiB RGBA8) */
#define SCAR_PNG_MAX_DIM 8192u

/* Zero-dependency C11 PNG writer for raw 8-bit RGB (channels=3) or RGBA (channels=4) buffers:
 * - RFC 2083 PNG + RFC 1950/1951 uncompressed zlib stored blocks + Adler-32 + scar_crc32_compute
 * - width, height in [1, SCAR_PNG_MAX_DIM]; row_stride_bytes == 0 means tightly packed (width * channels)
 * - Rejects symlink/non-regular existing target fail-closed before allocating, and writes atomically
 *   via scar_write_buffer_atomic (O_EXCL + fsync + rename).
 * Returns 0 on success, -1 on invalid arguments, overflow, or I/O failure. */
int  scar_io_write_png_u8(
    const char* out_png_path,
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    size_t row_stride_bytes
);

/* Zero-dependency C11 PNG writer for 2D scientific comparison triptych:
 *   [ Original (asinh) | Reconstructed (asinh) | Abs Error |orig - recon| (asinh) ]
 * - Uses RFC 2083 PNG + RFC 1950/1951 uncompressed zlib stored blocks + scar_crc32_compute
 * - Law-7 sNaN-safe raw IEEE-754 bit inspection (NaN -> cyan, spurious NaN/Inf -> red, 0 error -> black)
 * - Downsamples deterministically keeping aspect ratio so each panel <= max_panel_dim (default 512 if 0, cap 2048)
 * - When flip_y != 0, renders row 0 at the bottom of the PNG (scientific origin='lower': FITS, CF ascending lat)
 * - Writes atomically via scar_write_buffer_atomic (O_EXCL + fsync + rename).
 * Returns 0 on success, -1 on invalid arguments, overflow, or I/O failure. */
int  scar_io_write_comparison_png_ex_f32(
    const char* out_png_path,
    const float* orig,
    const float* recon,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_panel_dim,
    int flip_y
);

int  scar_io_write_comparison_png_f32(
    const char* out_png_path,
    const float* orig,
    const float* recon,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_panel_dim
);

/* ============================================================================
 * 4. Pure C11 DSP (FFT, Welch PSD, Butterworth-4 SOS, STA/LTA) &
 *    100% Zero-Gaussian PhysicalScarLab Synthetic Generators (AGENTS.md §5)
 * ============================================================================ */

int  scar_dsp_fft_radix2_f64(double* re, double* im, size_t n_pow2, int inverse);
int  scar_dsp_welch_psd_f64(const double* x, size_t n, double fs_hz, size_t nperseg, double* out_freqs, double* out_psd);
int  scar_dsp_butter4_bandpass_sos(double f_lo_hz, double f_hi_hz, double fs_hz, double out_sos[4][6]);
void scar_dsp_sosfilt_f64(const double sos[][6], size_t n_sections, const double* x, double* y, size_t n);
int  scar_dsp_ligo_whiten_bandpass_f64(
    const double* strain,
    size_t n_samples,
    const double* psd_ref,
    size_t nperseg,
    double fs_hz,
    double f_lo_hz,
    double f_hi_hz,
    float* out_whitened
);
int  scar_dsp_stalta_f32(const float* x, size_t n, uint32_t sta_len, uint32_t lta_len, float* out_ratio);

/* Zero-Gaussian deterministic generators */
int scar_synth_rfi_array_f32(
    uint32_t n_ant,
    uint32_t n_cal,
    uint32_t n_obs,
    float beam_jammer_cos,
    float jammer_amp,
    float* out_u_signal,  /* [n_ant] */
    float* out_pulsar,    /* [n_obs] */
    float* out_cal_mat,   /* [n_ant, n_cal] */
    float* out_obs_mat    /* [n_ant, n_obs] */
);

int scar_synth_burgers_2d_f32(uint32_t nx, uint32_t ny, uint32_t steps, float* out_field);
int scar_synth_telemetry_50k_f32(uint32_t channels, uint32_t num_steps, float* out_frames, uint8_t* out_is_fault);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_PHYSICS_LAB_H */

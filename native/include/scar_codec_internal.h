/*
 * native/include/scar_codec_internal.h
 *
 * Single-Source Internal C ABI Prototypes for libscar_codec
 * Shared across C99/C11, Apple Metal host (.mm), NVIDIA CUDA host (.cu), and CLIs.
 * Eliminates loose per-file `extern` declarations across native/.
 */

#ifndef SCAR_CODEC_INTERNAL_H
#define SCAR_CODEC_INTERNAL_H

#include "scar_model_layout.h"
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. SIMD LUTs, Dot/AXPY, Fast Conway-Sloane E8 & Tall Jacobi-SVD
 * ============================================================================ */

void scar_ensure_global_luts(void);
const float (*scar_get_canonical_e8_lut(void))[8];
const float (*scar_get_d4_lut256(void))[4];
float scar_simd_dot_f32(const float* a, const float* b, int n);
void scar_simd_axpy_f32(float alpha, const float* x, float* y, int n);
uint8_t scar_conway_sloane_encode_vec8_fast(const float x_raw[8]);
uint8_t scar_encode_d4_vec4(const float x[4]);
uint8_t scar_encode_d4_vec4_with_lut(
    const float x[4],
    const float d4_lut[256][4],
    const float d4_half_n2[256]
);
void scar_quantize_block64_f32(
    const float x_in[64],
    int use_e8,
    int init_by_rms,
    uint8_t* out_codes,
    float* out_scale,
    float out_rec[64]
);
/* Parameterized single-source Block-64 quantizer (CHG-02 DRY: shared by core .scar v6 & SC2DSCAR v2):
 *   d4_lut_opt == NULL -> canonical g_scar_d4_lut256; signs64_opt == NULL -> canonical FWHT signs.
 *   d4_half_n2_opt == NULL when d4_lut_opt != NULL -> computed on the fly in FP64.
 *   biorthogonal != 0 -> coupled dual-LS scale refinement.
 *   post_scale_rec != 0 -> CHG-05 post-butterfly scaling (FWHT-64 + signs64 then multiply by sc_opt,
 *                          matching SC2DSCAR v2 / Metal / CUDA 0-ULP without subnormal erasure). */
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
);
void scar_unpack_ternary_row_f32(
    const uint8_t* packed,
    uint32_t cols,
    float* out_f32
);
void scar_simd_add_scaled_ternary_row_f32(
    float alpha,
    const uint8_t* packed_row,
    uint32_t cols,
    float* acc_f32
);
/* Unified per-row 2^E-equilibrated FP64 SPD Cholesky dual pole solver:
 *   Solves (Q Q^T + lambda I) Y = Q where P_i = 2^{e_i} Q_i (||Q_i||_2 in [1, 2)),
 *   then writes duals_out[i] = 2^{-e_i} Y_i (and optional chol_out [m, chol_stride], self_gains_out [m]).
 *   Exact 0-ULP identical to unscaled solver when ||P_i||_2 == 1, while immune to 1e-20 vs 1e+20 mixed exponents! */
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
    double* scratch_f64 /* NULL when m <= 64, else >= (m*m + 2*m) doubles */
);
void scar_jacobi_svd_tall_f64(
    int rows,
    int cols,
    const double* w_in,
    double* u_out,
    double* s_out,
    double* v_out
);

/* Symmetric FP64 Jacobi eigensolver on n x n row-major symmetric matrix a_in_out (clobbered):
 *   Outputs descending eigenvalues evals_out[n] and column-major-by-eigenvector evecs_out[n*n]
 *   (element [row * n + eig_idx] is component `row` of eigenvector `eig_idx`). */
void scar_sym_jacobi_eig_f64(
    uint32_t n,
    double* a_in_out,
    double* evals_out,
    double* evecs_out
);

/* Shared perceptual rolling byte-wave accumulation & world-prompt encoding (CPU engine / Lean / CLI) */
void scar_add_rolled64_f32(float* dst, const float* src, uint32_t D, int shift, float scale);
void scar_encode_world_prompt_f32(
    const float* byte_world_poles,
    uint32_t vocab_size,
    uint32_t d_world,
    const uint8_t* bytes,
    size_t len,
    float* out_world_unit
);

/* Cross-delegation hooks between SZR6 v1 (scar_zarr3_codec.c) and SZR6 v2 (scar_scientific_nd_zarr.c) */
size_t scar_zarr3_decode_f32_v1_internal(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
);
size_t scar_zarr3_nd_decode_f32_contiguous_internal(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    float* dst,
    size_t dst_numel_cap
);

/* ============================================================================
 * 2. Robust EINTR-Safe I/O & Container Verification / Codec Internals
 * ============================================================================ */

int scar_write_all_fd(int fd, const void* buf, size_t len);
int scar_open_regular_fd(const char* path, int writable, uint64_t* out_size);
FILE* scar_fopen_regular_ro(const char* path);
int scar_paths_may_alias(const char* a, const char* b);
int scar_open_unique_tmp_fd(const char* dst_path, char* out_tmp_path, size_t tmp_cap);
int scar_write_buffer_atomic(const char* dst_path, const void* data, size_t byte_len);
int scar_copy_file_atomic(const char* src_path, const char* dst_path);

size_t scar_v6_max_encoded_bytes(size_t numel);
size_t scar_v6_encode_f32_to_buf(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
);
size_t scar_v6_decode_f32_from_buf(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
);
int scar_v6_write_file(
    const char* path,
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err
);
int scar_v6_read_file_alloc(const char* path, float** out_data, size_t* out_numel);

/* Granular .sfield.scar v9 layout/CRC verifier:
 *   0  = OK
 *  -5  = NULL base or byte_len < 128
 *  -6  = magic/version mismatch
 *  -7  = hdr_crc32 or payload_crc32 mismatch (when verify_crc != 0)
 *  -8  = desc_offset alignment or descriptor table bounds invalid
 *  -9  = descriptor layer_id == 0, duplicate layer_id (O(N) bitset), tensor bounds/alignment,
 *        non-disjoint spans, or tensor_crc32 mismatch (when verify_crc != 0) */
int scar_sfield_v9_verify_layout_bytes_ex(const uint8_t* base, size_t byte_len, int verify_crc);
int scar_sfield_v9_verify_layout_bytes(const uint8_t* base, size_t byte_len, int verify_crc);
int scar_stel_verify_bytes(const uint8_t* base, size_t byte_len);

int scar_build_crystal_model_v9_to_alloc(
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len,
    uint8_t** out_img,
    size_t* out_total_bytes
);

/* ============================================================================
 * 3. USCARv2 Host Helpers (Single Source shared with CUDA/Metal)
 * ============================================================================ */

void uscar_v2_refresh_bucket_duals(
    uint8_t* base,
    const UScarHeaderV2* hdr,
    UScarBucketDirEntry* bkt
);

int uscar_v2_build_bucket_centroids_e8(
    uint32_t num_buckets,
    uint32_t d_world,
    uint8_t* out_ce8
);

/* ============================================================================
 * 4. Reference CPU Engine Image Binding & Helpers (used by scar_lean_cpu.c)
 * ============================================================================ */

int scar_cpu_engine_bind_v9_image(
    const uint8_t* base,
    size_t flen,
    int verify_crc,
    const ScarEngineConfig* cfg_override,
    const char* uscar_path,
    ScarCpuEngine** out_eng
);
void scar_cpu_engine_sync_e8_scales(ScarCpuEngine* eng);
const ScarMmapView* scar_cpu_engine_get_uscar_mmap(const ScarCpuEngine* eng);
const float* scar_cpu_engine_get_signs_in(const ScarCpuEngine* eng);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_CODEC_INTERNAL_H */

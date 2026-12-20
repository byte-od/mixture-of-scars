/*
 * native/src/cuda/scache_uscar_rrr.cu
 *
 * Phase 2 & 3 Sovereign CUDA O(1) Associative Memory Bus (SCache), Unified Chunkwise WY (chunk=64),
 * Connected Tri-Compass + GoldenSlice Adjoint, USCARv2 O(1) Gosset E8 Store, Device-Triggered Online
 * Ridge Reduced-Rank Regression (RRR) Cartridge Minting, Orthogonal W_fast Cholesky-QR2 Deflation,
 * and Biorthogonal Conflict-Free Geodesic Tangent Merge:
 *   - Unified cuda_wy_fwd_scan & cuda_wy_bwd_scan with wy_chunk_size = 64 (unclamped!), channel
 *     retention gamma_i = max(0.5, 1.0 - 0.02 * beta), and 2-level sqrt(N_chunks) reverse adjoint
 *     with ZERO duplicate recomputations!
 *   - Cached dual_k_b BiorthogonalDualWheel (Cholesky updated ONLY on shock write, 0 per-read Gram!)
 *   - 2^E Behrens-Scharf oblique projector + SlidingRing + Tri-Compass + GoldenSlice with connected
 *     analytical adjoint back to h_world (fixing R3 / Stage 5.6!)
 *   - USCARv2 O(1) GPU query + Device-Triggered Online RRR Minting + Cholesky-QR2 W_fast deflation
 *     preserving ScarBusStateO1.total_allocated_bytes strictly invariant (delta_bytes == 0)!
 */

#include "scar_cuda_common.cuh"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Device Linear Algebra Primitives (SPD Cholesky, One-Sided Jacobi SVD, Cholesky-QR2)
 *    100% Self-Contained on GPU — ZERO cuSOLVER / cuBLAS / Host Fallback!
 * ============================================================================ */

/* Thread-0 in-place FP64 SPD Cholesky lower-triangular factorization L L^T = A (clamped finite diagonal floor) */
SCAR_DEV void scar_dev_spd_cholesky_factor_f64(
    double* a_mat,
    uint32_t n,
    double diag_sq_min,
    double diag_min
) {
    if (a_mat == nullptr || n == 0u) return;
    const double dsq_floor = (scar_isfinite_f64(diag_sq_min) && diag_sq_min > 0.0)
        ? diag_sq_min
        : SCAR_UNIT_NORM_SQ_EPS_F64;
    const double d_floor = (scar_isfinite_f64(diag_min) && diag_min > 0.0)
        ? diag_min
        : sqrt(dsq_floor);
    #pragma unroll 1
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = 0u; j <= i; ++j) {
            double raw = a_mat[(size_t)i * (size_t)n + (size_t)j];
            double sum = scar_isfinite_f64(raw) ? raw : 0.0;
            for (uint32_t p = 0u; p < j; ++p) {
                sum -= a_mat[(size_t)i * (size_t)n + (size_t)p] * a_mat[(size_t)j * (size_t)n + (size_t)p];
            }
            if (i == j) {
                double diag = (scar_isfinite_f64(sum) && sum > dsq_floor) ? sqrt(sum) : d_floor;
                a_mat[(size_t)i * (size_t)n + (size_t)j] = (scar_isfinite_f64(diag) && diag > 0.0) ? diag : d_floor;
            } else {
                double val = sum / a_mat[(size_t)j * (size_t)n + (size_t)j];
                a_mat[(size_t)i * (size_t)n + (size_t)j] = scar_isfinite_f64(val) ? val : 0.0;
            }
        }
    }
}

/* Thread-0 in-place FP64 SPD Cholesky with adaptive diagonal floor max(dmax * 1e-12, diag_floor) */
SCAR_DEV void scar_dev_spd_cholesky_factor_auto_f64(
    double* a_mat,
    uint32_t n,
    double diag_floor
) {
    if (a_mat == nullptr || n == 0u) return;
    double dmax = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double raw_d = a_mat[(size_t)i * (size_t)n + (size_t)i];
        double di = scar_isfinite_f64(raw_d) ? fabs(raw_d) : 0.0;
        if (di > dmax) dmax = di;
    }
    double diag_sq_min = fmax(dmax * 1e-12, diag_floor);
    if (!scar_isfinite_f64(diag_sq_min) || !(diag_sq_min > 0.0)) diag_sq_min = diag_floor;
    scar_dev_spd_cholesky_factor_f64(a_mat, n, diag_sq_min, sqrt(diag_sq_min));
}

/* Thread-0 in-place FP64 SPD Cholesky solver: A [n, n] * X [n, nrhs] = B [n, nrhs] (n <= 64) */
SCAR_DEV void scar_dev_spd_cholesky_solve_f64(
    int n,
    int nrhs,
    double* a_spd,  /* [n * n] overwritten with lower Cholesky factor L */
    double* b_io    /* [n * nrhs] overwritten with solution X */
) {
    if (a_spd == nullptr || b_io == nullptr || n <= 0 || nrhs <= 0) return;
    scar_dev_spd_cholesky_factor_auto_f64(a_spd, (uint32_t)n, SCAR_UNIT_NORM_SQ_EPS_F64);
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        double diag = a_spd[(size_t)i * (size_t)n + (size_t)i];
        for (int c = 0; c < nrhs; ++c) {
            double raw_b = b_io[(size_t)i * (size_t)nrhs + (size_t)c];
            double sum = scar_isfinite_f64(raw_b) ? raw_b : 0.0;
            for (int p = 0; p < i; ++p) {
                sum -= a_spd[(size_t)i * (size_t)n + (size_t)p] * b_io[(size_t)p * (size_t)nrhs + (size_t)c];
            }
            double out = sum / diag;
            b_io[(size_t)i * (size_t)nrhs + (size_t)c] = scar_isfinite_f64(out) ? out : 0.0;
        }
    }
    #pragma unroll 1
    for (int i = n - 1; i >= 0; --i) {
        double diag = a_spd[(size_t)i * (size_t)n + (size_t)i];
        for (int c = 0; c < nrhs; ++c) {
            double sum = b_io[(size_t)i * (size_t)nrhs + (size_t)c];
            for (int p = i + 1; p < n; ++p) {
                sum -= a_spd[(size_t)p * (size_t)n + (size_t)i] * b_io[(size_t)p * (size_t)nrhs + (size_t)c];
            }
            double out = sum / diag;
            b_io[(size_t)i * (size_t)nrhs + (size_t)c] = scar_isfinite_f64(out) ? out : 0.0;
        }
    }
}

/* Cooperative Block One-Sided Jacobi SVD for tall/wide matrix W [rows, cols] where cols <= 16:
 * Orthogonalizes columns of U_work [rows, cols] in-place via 10 Jacobi sweeps -> U * diag(S) * V^T!
 * Pure-.shared reductions (zero generic SMEM pointer hazards under ptxas -O3). */
SCAR_DEV void scar_dev_jacobi_svd_cols16(
    float* s_u_work,    /* [rows, cols] in SMEM/global, overwritten with orthonormal U[:, k] */
    float* s_sing,      /* [cols] singular values sorted descending */
    float* s_v_mat,     /* [cols, cols] right singular vectors V[:, k] */
    int rows,
    int cols,
    int tid             /* 0..127 */
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    for (int idx = tid; idx < cols * cols; idx += 128) {
        int r = idx / cols;
        int c = idx % cols;
        s_v_mat[idx] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    /* Sterbenz-Dekker 2^E dynamic-range invariance: rescale s_u_work into [0.5, 2.0) when extreme! */
    float loc_max = 0.0f;
    int total_elems = rows * cols;
    for (int idx = tid; idx < total_elems; idx += 128) {
        float v = scar_dev_sanitize(s_u_work[idx]);
        s_u_work[idx] = v;
        float av = fabsf(v);
        if (av > loc_max) loc_max = av;
    }
    float amax = scar_dev_coop128_reduce_amax_f32(loc_max, warp, lane);

    __shared__ float s_pow2[4]; /* s1, s2, inv_s1, inv_s2 */
    __shared__ int   s_need_2e;
    if (tid == 0) {
        if (amax > 0.0f) {
            float s1 = 1.0f, s2 = 1.0f, inv_s1 = 1.0f, inv_s2 = 1.0f;
            int e_exp = 0, is_z = 0;
            scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_z);
            s_pow2[0] = s1; s_pow2[1] = s2; s_pow2[2] = inv_s1; s_pow2[3] = inv_s2;
            s_need_2e = is_z ? 0 : 1;
        } else {
            s_pow2[0] = 1.0f; s_pow2[1] = 1.0f; s_pow2[2] = 1.0f; s_pow2[3] = 1.0f;
            s_need_2e = 0;
        }
    }
    __syncthreads();
    if (s_need_2e) {
        float s1 = s_pow2[0], s2 = s_pow2[1];
        for (int idx = tid; idx < total_elems; idx += 128) {
            s_u_work[idx] = (s_u_work[idx] * s1) * s2;
        }
        __syncthreads();
    }

    #pragma unroll 1
    for (int sweep = 0; sweep < 10; ++sweep) {
        #pragma unroll 1
        for (int p = 0; p < cols - 1; ++p) {
            #pragma unroll 1
            for (int q = p + 1; q < cols; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int r = tid; r < rows; r += 128) {
                    double up = (double)scar_dev_sanitize(s_u_work[r * cols + p]);
                    double uq = (double)scar_dev_sanitize(s_u_work[r * cols + q]);
                    app += up * up;
                    aqq += uq * uq;
                    apq += up * uq;
                }
                double g_app = scar_dev_coop128_reduce_sum_f64(app, warp, lane);
                double g_aqq = scar_dev_coop128_reduce_sum_f64(aqq, warp, lane);
                double g_apq = scar_dev_coop128_reduce_sum_f64(apq, warp, lane);

                if (!(fabs(g_apq) > 1e-11 * sqrt(fmax(g_app * g_aqq, 1e-60)))) {
                    continue;
                }

                __shared__ double s_cs[2];
                if (tid == 0) {
                    double zeta = (g_aqq - g_app) / (2.0 * g_apq);
                    double t = ((zeta >= 0.0) ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                    double c = 1.0 / sqrt(1.0 + t * t);
                    double s = c * t;
                    s_cs[0] = c;
                    s_cs[1] = s;
                }
                __syncthreads();

                double cd = s_cs[0];
                double sd = s_cs[1];
                for (int r = tid; r < rows; r += 128) {
                    double up = (double)scar_dev_sanitize(s_u_work[r * cols + p]);
                    double uq = (double)scar_dev_sanitize(s_u_work[r * cols + q]);
                    s_u_work[r * cols + p] = scar_dev_clamp_f64_to_f32(cd * up - sd * uq);
                    s_u_work[r * cols + q] = scar_dev_clamp_f64_to_f32(sd * up + cd * uq);
                }
                if (tid < cols) {
                    double vp = (double)scar_dev_sanitize(s_v_mat[tid * cols + p]);
                    double vq = (double)scar_dev_sanitize(s_v_mat[tid * cols + q]);
                    s_v_mat[tid * cols + p] = scar_dev_clamp_f64_to_f32(cd * vp - sd * vq);
                    s_v_mat[tid * cols + q] = scar_dev_clamp_f64_to_f32(sd * vp + cd * vq);
                }
                __syncthreads();
            }
        }
    }

    /* Extract column norms -> singular values (restoring 2^E scale!), normalize U[:, k], and sort descending */
    double inv_2e = (double)s_pow2[2] * (double)s_pow2[3];
    #pragma unroll 1
    for (int k = 0; k < cols; ++k) {
        double sq = 0.0;
        for (int r = tid; r < rows; r += 128) {
            double v = (double)scar_dev_sanitize(s_u_work[r * cols + k]);
            sq += v * v;
        }
        double nrm = sqrt(fmax(scar_dev_coop128_reduce_sum_f64(sq, warp, lane), 0.0));
        if (tid == 0) s_sing[k] = scar_dev_clamp_f64_to_f32(nrm * inv_2e);
        __syncthreads();
        double inv_s = (nrm > 1e-15) ? (1.0 / nrm) : 0.0;
        for (int r = tid; r < rows; r += 128) {
            s_u_work[r * cols + k] = (inv_s > 0.0)
                ? scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(s_u_work[r * cols + k]) * inv_s)
                : ((r == k) ? 1.0f : 0.0f);
        }
        __syncthreads();
    }

    /* Simple selection sort of singular triplets (cols <= 16) */
    #pragma unroll 1
    for (int i = 0; i < cols - 1; ++i) {
        __shared__ int s_best_k;
        if (tid == 0) {
            int bk = i;
            for (int j = i + 1; j < cols; ++j) {
                if (s_sing[j] > s_sing[bk]) bk = j;
            }
            s_best_k = bk;
            if (bk != i) {
                float tmp = s_sing[i]; s_sing[i] = s_sing[bk]; s_sing[bk] = tmp;
            }
        }
        __syncthreads();
        int bk = s_best_k;
        if (bk != i) {
            for (int r = tid; r < rows; r += 128) {
                float tu = s_u_work[r * cols + i];
                s_u_work[r * cols + i] = s_u_work[r * cols + bk];
                s_u_work[r * cols + bk] = tu;
            }
            if (tid < cols) {
                float tv = s_v_mat[tid * cols + i];
                s_v_mat[tid * cols + i] = s_v_mat[tid * cols + bk];
                s_v_mat[tid * cols + bk] = tv;
            }
        }
        __syncthreads();
    }
}

/* Cooperative 2-Pass Cholesky-QR2 Orthonormalization of V_cols [d_key, k_cols] (k_cols <= 16):
 * Guarantees ||V^T V - I||_F < 1e-6 for exact orthogonal W_fast <- W_fast (I - V V^T) deflation!
 * Pure-.shared reductions (zero generic SMEM pointer hazards under ptxas -O3). */
SCAR_DEV void scar_dev_cholesky_qr2_tall(
    float* s_v,         /* [d_key, k_cols] in SMEM or global, orthonormalized in-place */
    int d_key,
    int k_cols,
    int tid             /* 0..127 */
) {
    if (s_v == nullptr || d_key <= 0 || k_cols <= 0 || k_cols > 16) return;
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double s_gram[16 * 16];
    __shared__ double s_rinv[16 * 16];

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        /* 2^E per-column pre-equilibration: prevents FLT_MAX^2 Gram blowup and subnormal underflow while preserving span(V) */
        #pragma unroll 1
        for (int j = 0; j < k_cols; ++j) {
            float loc_amax = 0.0f;
            for (int d = tid; d < d_key; d += 128) {
                float av = fabsf(scar_dev_sanitize(s_v[(size_t)d * (size_t)k_cols + (size_t)j]));
                if (av > loc_amax) loc_amax = av;
            }
            float col_amax = scar_dev_coop128_reduce_amax_f32(loc_amax, warp, lane);
            if (col_amax > 0.0f) {
                float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
                int e_amax = 0, is_z = 0;
                scar_pow2_scales_from_amax_2e(col_amax, &s1, &s2, &inv1, &inv2, &e_amax, &is_z);
                if (!is_z) {
                    for (int d = tid; d < d_key; d += 128) {
                        float v_san = scar_dev_sanitize(s_v[(size_t)d * (size_t)k_cols + (size_t)j]);
                        s_v[(size_t)d * (size_t)k_cols + (size_t)j] = (v_san * s1) * s2;
                    }
                }
            }
            __syncthreads();
        }

        double eps_reg = (pass == 0) ? 1e-5 : 1e-9;
        #pragma unroll 1
        for (int i = 0; i < k_cols; ++i) {
            #pragma unroll 1
            for (int j = 0; j <= i; ++j) {
                double dot = 0.0;
                for (int d = tid; d < d_key; d += 128) {
                    dot += (double)scar_dev_sanitize(s_v[(size_t)d * (size_t)k_cols + (size_t)i]) *
                           (double)scar_dev_sanitize(s_v[(size_t)d * (size_t)k_cols + (size_t)j]);
                }
                double g = scar_dev_coop128_reduce_sum_f64(dot, warp, lane);
                if (tid == 0) {
                    if (i == j) g += eps_reg;
                    s_gram[i * k_cols + j] = g;
                    s_gram[j * k_cols + i] = g;
                }
                __syncthreads();
            }
        }

        /* Cholesky factor L of V^T V + eps I -> R = L^T -> compute R^{-1} = (L^T)^{-1} */
        if (tid == 0) {
            scar_dev_spd_cholesky_factor_auto_f64(s_gram, (uint32_t)k_cols, 1e-14);
            /* Solve R * R_inv = L^T * R_inv = I_{k_cols} via backward substitution */
            for (int col = 0; col < k_cols; ++col) {
                for (int i = k_cols - 1; i >= 0; --i) {
                    double sum = (i == col) ? 1.0 : 0.0;
                    for (int p = i + 1; p < k_cols; ++p) {
                        sum -= s_gram[p * k_cols + i] * s_rinv[p * k_cols + col];
                    }
                    double val = sum / s_gram[i * k_cols + i];
                    s_rinv[i * k_cols + col] = scar_isfinite_f64(val) ? val : 0.0;
                }
            }
        }
        __syncthreads();

        /* Multiply V_new[d, :] = V_old[d, :] * R_inv */
        for (int d = tid; d < d_key; d += 128) {
            double row_old[16];
            for (int j = 0; j < k_cols; ++j) row_old[j] = (double)scar_dev_sanitize(s_v[(size_t)d * (size_t)k_cols + (size_t)j]);
            for (int col = 0; col < k_cols; ++col) {
                double acc = 0.0;
                for (int j = 0; j <= col; ++j) {
                    acc += row_old[j] * s_rinv[j * k_cols + col];
                }
                s_v[(size_t)d * (size_t)k_cols + (size_t)col] = scar_dev_clamp_f64_to_f32(acc);
            }
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 2. Unified Chunkwise WY Scan (wy_chunk_size = 64 Unclamped!) + Channel Retention gamma_i
 *    & 2-Level sqrt(N_chunks) Reverse Chunkwise WY Adjoint (Zero Duplicate Recomputations!)
 * ============================================================================ */

#define SCAR_WY_FWD_S_TILE_SHIFT 4u
#define SCAR_WY_FWD_S_TILE_ROWS  (1u << SCAR_WY_FWD_S_TILE_SHIFT) /* 16 rows/CTA floor for fwd gridDim.z */
#define SCAR_WY_FWD_S_TILE_MID   32u                              /* 32 rows/CTA intermediate adaptive fwd tile */
#define SCAR_WY_FWD_S_TILE_MAX   64u                              /* 64 rows/CTA wide adaptive fwd tile (4x less L^-1) */
#define SCAR_WY_FWD_TARGET_CTAS  216ULL                           /* Target >= 2 CTAs/SM on A100 for adaptive fwd tile */
#define SCAR_WY_BWD_S_TILE_SHIFT 6u
#define SCAR_WY_BWD_S_TILE_ROWS  (1u << SCAR_WY_BWD_S_TILE_SHIFT) /* 64 rows/CTA for bwd gridDim.z */

/* Cooperative in-place inversion of unit lower-triangular L [C x C] -> N = L^{-1} inside packed s_Lkq[64][66].
 * Lower triangle (col <= row) stores L -> L^{-1}; upper triangle (col = c + 1 >= row + 1) stores s_kq untouched! */
SCAR_DEV void scar_dev_wy_invert_unit_lower64_inplace(
    float s_Lkq[64][66],
    int C,
    int tid
) {
    #pragma unroll 1
    for (int row = 0; row < C; ++row) {
        float n_rc = 0.0f;
        if (tid < row) {
            double acc = 0.0;
            for (int p = tid; p < row; ++p) {
                acc -= (double)s_Lkq[row][p] * (double)s_Lkq[p][tid];
            }
            n_rc = scar_dev_clamp_f64_to_f32(acc);
        } else if (tid == row) {
            n_rc = 1.0f;
        }
        __syncthreads();
        if (tid <= row) {
            s_Lkq[row][tid] = n_rc;
        }
        __syncthreads();
    }
}

/* Cooperative 128T coalesced 16-col slice loader into bank-conflict-free s_tile[64][17] (0 HBM re-reads across rows!) */
SCAR_DEV void scar_dev_wy_load_tile16(
    const float* d_mat,
    float s_tile[64][17],
    int32_t pc,
    int C,
    uint32_t d0,
    uint32_t d_k_head,
    int tid,
    uint32_t k_stride = 0u,
    uint32_t k_col_off = 0u
) {
    uint32_t eff_stride = (k_stride > 0u) ? k_stride : d_k_head;
    int col = tid & 15;       /* 0..15 */
    int c_start = tid >> 4;   /* 0..7  */
    uint32_t gd = d0 + (uint32_t)col;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int c = c_start + u * 8;
        s_tile[c][col] = (c < C && gd < d_k_head)
            ? scar_dev_sanitize(d_mat[(size_t)(pc + c) * (size_t)eff_stride + (size_t)(k_col_off + gd)])
            : 0.0f;
    }
    __syncthreads();
}

/* Single-source cooperative 16-row column-sum reduction from s_m16[16][64] into pure-.shared s_dst */
template <bool Negate>
SCAR_DEV void scar_dev_wy_reduce_m16_cols(
    const float s_m16[16][64],
    double* s_dst,
    int dst_off,
    int C,
    uint32_t s_cnt,
    int tid
) {
    __syncthreads();
    if (tid < C) {
        double col_sum = 0.0;
        for (uint32_t r = 0u; r < s_cnt; ++r) col_sum += (double)s_m16[r][tid];
        if constexpr (Negate) {
            s_dst[tid + dst_off] -= col_sum;
        } else {
            s_dst[tid + dst_off] += col_sum;
        }
    }
    __syncthreads();
}

/* Single-source 16x64x16 Dekker-WMMA operand loaders & (r_lo, col16) -> (s_loc, c_sub) layout handoff
 * (global-memory only: zero __shared__ aliasing for strict LLVM IR Law-6 purity!). */
SCAR_DEV void scar_dev_wy_wmma_load_va_row2(
    const float* mat,
    uint32_t row,
    bool row_valid,
    uint32_t col0,
    uint32_t col_lim,
    size_t stride,
    int c_sub,
    float va[2]
) {
    uint32_t ga0 = col0 + (uint32_t)(2 * c_sub);
    const float* rp = row_valid ? (mat + (size_t)row * stride) : nullptr;
    va[0] = (row_valid && ga0      < col_lim) ? rp[ga0]      : 0.0f;
    va[1] = (row_valid && ga0 + 1u < col_lim) ? rp[ga0 + 1u] : 0.0f;
}

SCAR_DEV void scar_dev_wy_wmma_load_va_col2(
    const float* mat,
    uint32_t row_base,
    uint32_t row_cnt,
    uint32_t col,
    bool col_valid,
    size_t stride,
    int c_sub,
    float va[2]
) {
    uint32_t r0 = (uint32_t)(2 * c_sub);
    va[0] = (col_valid && r0      < row_cnt) ? mat[(size_t)(row_base + r0)      * stride + (size_t)col] : 0.0f;
    va[1] = (col_valid && r0 + 1u < row_cnt) ? mat[(size_t)(row_base + r0 + 1u) * stride + (size_t)col] : 0.0f;
}

SCAR_DEV void scar_dev_wy_wmma_load_vb_row8(
    const float* mat,
    int b_row,
    int row_lim,
    uint32_t col0,
    uint32_t col_lim,
    size_t stride,
    int b_half,
    float vb[8]
) {
    uint32_t gb0 = col0 + (uint32_t)(b_half * 8);
    bool br_valid = (b_row < row_lim);
    const float* rp = br_valid ? (mat + (size_t)b_row * stride) : nullptr;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t gd = gb0 + (uint32_t)j;
        vb[j] = (br_valid && gd < col_lim) ? rp[gd] : 0.0f;
    }
}

SCAR_DEV void scar_dev_wy_wmma_load_vb_col8(
    const float* mat,
    int row_base,
    int row_lim,
    uint32_t col,
    bool col_valid,
    size_t stride,
    int b_half,
    float vb[8]
) {
    int cb0 = row_base + b_half * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int cj = cb0 + j;
        vb[j] = (col_valid && cj < row_lim) ? mat[(size_t)cj * stride + (size_t)col] : 0.0f;
    }
}

SCAR_DEV void scar_dev_wy_handoff_tri_to_acc8(
    const double tri_in[8],
    float s_m16[16][64],
    double acc8_out[8],
    int r_lo,
    int col16,
    int s_loc,
    int c_sub
) {
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int c = r_lo + u * 8;
        s_m16[col16][c] = scar_dev_clamp_f64_to_f32(tri_in[u]);
    }
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        acc8_out[u] = (double)s_m16[s_loc][c_sub + u * 8];
    }
    __syncthreads();
}

/* Single-source Cooperative 128-thread SRAM WY chunk setup: populates s_bet, s_cprod, s_dec_end,
 * lower-triangular L (col <= row) -> L^{-1} and optionally upper-triangular kq (col = c + 1) inside packed s_Lkq[64][66].
 * Uses 16x64x16 2-Slice FP16 Dekker-WMMA Tensor Cores for d_key > 64 -> 0 B .local stack & exact 2^E extreme safety! */
template <bool NeedKQ, bool IsMh = false>
SCAR_DEV void scar_dev_wy_build_and_invert_L_tile(
    const float* d_q,
    const float* d_k,
    const float* d_beta,
    int32_t pc,
    int C,
    uint32_t G,
    uint32_t g,
    uint32_t d_key,
    int enable_gamma_decay,
    float s_Lkq[64][66],
    float s_bet[64],
    double s_cprod[65],
    double s_dec_end[64],
    ScarDekkerWmma16x64K16& s_wm,
    float s_c_tmp[16][64],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    const uint32_t d_k_head  = IsMh ? SCAR_MH_HEAD_DIM : d_key;
    const uint32_t k_col_off = IsMh ? (g * SCAR_MH_HEAD_DIM) : 0u;

    if (tid == 0) {
        s_cprod[0] = 1.0;
        for (int c = 0; c < C; ++c) {
            float bv = scar_dev_sanitize(d_beta[(size_t)(pc + c) * (size_t)G + (size_t)g]);
            s_bet[c] = bv;
            float gm = enable_gamma_decay ? scar_core_wy_gamma_ex_f32(bv, g, G, IsMh ? 1 : 0) : 1.0f;
            s_cprod[c + 1] = s_cprod[c] * (double)gm;
        }
    }
    __syncthreads();
    if (tid < C) {
        s_dec_end[tid] = s_cprod[C] / s_cprod[tid + 1];
        s_Lkq[tid][tid] = 1.0f;
    }

    if (d_k_head < 16u || C < 16) {
        int total_pairs = C * C;
        for (int idx = warp; idx < total_pairs; idx += 4) {
            int i = idx / C;
            int j = idx - i * C;
            if (j < i) {
                const float* ki = d_k + (size_t)(pc + i) * (size_t)d_key + (size_t)k_col_off;
                const float* kj = d_k + (size_t)(pc + j) * (size_t)d_key + (size_t)k_col_off;
                double dot_kk = 0.0;
                for (uint32_t d = (uint32_t)lane; d < d_k_head; d += 32u) {
                    dot_kk += (double)scar_dev_sanitize(ki[d]) * (double)scar_dev_sanitize(kj[d]);
                }
                dot_kk = scar_warp_reduce_sum_f64(dot_kk);
                if (lane == 0) {
                    s_Lkq[i][j] = scar_dev_clamp_f64_to_f32((double)s_bet[i] * (s_cprod[i + 1] / s_cprod[j + 1]) * dot_kk);
                }
            }
            if constexpr (NeedKQ) {
                if (i <= j) {
                    const float* ki = d_k + (size_t)(pc + i) * (size_t)d_key + (size_t)k_col_off;
                    const float* qj = d_q + (size_t)(pc + j) * (size_t)d_key + (size_t)k_col_off;
                    double dot_kq = 0.0;
                    for (uint32_t d = (uint32_t)lane; d < d_k_head; d += 32u) {
                        dot_kq += (double)scar_dev_sanitize(ki[d]) * (double)scar_dev_sanitize(qj[d]);
                    }
                    dot_kq = scar_warp_reduce_sum_f64(dot_kq);
                    if (lane == 0) {
                        s_Lkq[i][j + 1] = scar_dev_clamp_f64_to_f32((s_cprod[j + 1] / s_cprod[i + 1]) * dot_kq);
                    }
                }
            }
        }
        __syncthreads();
    } else {
        /* M5.13 16x64x16 2-Slice FP16 Dekker-WMMA K@K^T & K@Q^T (reuses packed K strip for both!) */
        const int s_loc  = tid >> 3;  /* 0..15 */
        const int c_sub  = tid & 7;   /* 0..7  */
        const int b_row  = tid >> 1;  /* 0..63 */
        const int b_half = tid & 1;   /* 0..1  */
        const float* k_chunk = d_k + (size_t)pc * (size_t)d_key + (size_t)k_col_off;
        const float* q_chunk = NeedKQ ? (d_q + (size_t)pc * (size_t)d_key + (size_t)k_col_off) : nullptr;

        #pragma unroll 1
        for (int i0 = 0; i0 < C; i0 += 16) {
            int i_cnt = (i0 + 16 <= C) ? 16 : (C - i0);
            int gi = i0 + s_loc;
            bool i_valid = (s_loc < i_cnt);

            ScarDekkerWmmaAcc16x64 acc_kk, acc_kq;
            scar_dev_dekker_wmma_acc16x64_init(acc_kk);
            if constexpr (NeedKQ) scar_dev_dekker_wmma_acc16x64_init(acc_kq);

            #pragma unroll 1
            for (uint32_t d0 = 0u; d0 < d_k_head; d0 += 16u) {
                float va[2], vb_k[8], vb_q[8];
                scar_dev_wy_wmma_load_va_row2(k_chunk, (uint32_t)gi, i_valid, d0, d_k_head, (size_t)d_key, c_sub, va);
                scar_dev_wy_wmma_load_vb_row8(k_chunk, b_row, C, d0, d_k_head, (size_t)d_key, b_half, vb_k);
                if constexpr (NeedKQ) {
                    scar_dev_wy_wmma_load_vb_row8(q_chunk, b_row, C, d0, d_k_head, (size_t)d_key, b_half, vb_q);
                }
                scar_dev_dekker_wmma_step_16x64_k16_persist<NeedKQ>(
                    s_wm, acc_kk, &acc_kq, va, vb_k, vb_q, s_c_tmp, tid
                );
            }
            scar_dev_dekker_wmma_acc16x64_finalize(acc_kk, s_c_tmp, tid);
            if constexpr (NeedKQ) scar_dev_dekker_wmma_acc16x64_finalize(acc_kq, s_c_tmp, tid);

            if (i_valid) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int j = c_sub + u * 8;
                    if (j < gi) {
                        s_Lkq[gi][j] = scar_dev_clamp_f64_to_f32((double)s_bet[gi] * (s_cprod[gi + 1] / s_cprod[j + 1]) * acc_kk.acc8[u]);
                    }
                    if constexpr (NeedKQ) {
                        if (j >= gi && j < C) {
                            s_Lkq[gi][j + 1] = scar_dev_clamp_f64_to_f32((s_cprod[j + 1] / s_cprod[gi + 1]) * acc_kq.acc8[u]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    scar_dev_wy_invert_unit_lower64_inplace(s_Lkq, C, tid);
}

/* Single-source warp-parallel WY triangular apply u = L^{-1} * rhs (optional s_u_chunk/g_u_ext cache) */
SCAR_DEV void scar_dev_wy_solve_u_warp(
    const float s_Lkq[64][66],
    const float s_rhs_warp[4][64],
    float s_u_warp[4][64],
    float (*s_u_chunk)[65],
    float* g_u_ext,
    uint32_t s,
    uint32_t d_sub,
    int C,
    int warp,
    int lane
) {
    for (int c = lane; c < C; c += 32) {
        double u_acc = 0.0;
        for (int j = 0; j <= c; ++j) {
            u_acc += (double)s_Lkq[c][j] * (double)s_rhs_warp[warp][j];
        }
        s_u_warp[warp][c] = scar_dev_clamp_f64_to_f32(u_acc);
    }
    __syncwarp(SCAR_FULL_WARP_MASK);
    /* Keep .shared (s_u_chunk) and .global (g_u_ext) writes in disjoint loops so LLVM SimplifyCFG
     * cannot sink them into a single mixed-address-space phi/store (Law-6). */
    if (s_u_chunk != nullptr && s < 64u) {
        for (int c = lane; c < C; c += 32) {
            s_u_chunk[c][s] = s_u_warp[warp][c];
        }
        __syncwarp(SCAR_FULL_WARP_MASK);
    }
    if (g_u_ext != nullptr && s >= 64u) {
        for (int c = lane; c < C; c += 32) {
            g_u_ext[(size_t)c * (size_t)d_sub + (size_t)s] = s_u_warp[warp][c];
        }
        __syncwarp(SCAR_FULL_WARP_MASK);
    }
}

/* Single-source warp-parallel causal WY readout: y_c = g_inc * <w_0, q_c> + sum_{j<=c} kq[j][c] * u_j */
SCAR_DEV void scar_dev_wy_readout_row_warp(
    const float s_Lkq[64][66],
    const double (*s_wq_warp)[64],
    const float s_u_warp[4][64],
    float* d_wy_out,
    int32_t pc,
    int C,
    uint32_t db,
    uint32_t ch,
    int warp,
    int lane
) {
    for (int c = lane; c < C; c += 32) {
        double y_s = s_wq_warp[warp][c];
        for (int j = 0; j <= c; ++j) {
            y_s += (double)s_Lkq[j][c + 1] * (double)s_u_warp[warp][j];
        }
        d_wy_out[(size_t)(pc + c) * (size_t)db + (size_t)ch] = scar_dev_clamp_f64_to_f32(y_s);
    }
}

/* Single-source WY retention gamma & derivative helper (shared by reg64, chunkwise bwd, and general bwd paths) */
SCAR_DEV float scar_dev_wy_gamma_and_deriv_f32(
    float bet_c,
    uint32_t g,
    uint32_t G,
    int enable_gamma_decay,
    float* out_gam_c,
    float* out_inv_gam,
    int is_mh = 0
) {
    float slope_g = scar_core_wy_decay_slope_ex_f32(g, G, is_mh);
    float raw_gm_c = 1.0f - slope_g * bet_c;
    float gam_c = enable_gamma_decay ? scar_core_wy_gamma_ex_f32(bet_c, g, G, is_mh) : 1.0f;
    *out_gam_c   = gam_c;
    *out_inv_gam = 1.0f / gam_c;
    return (enable_gamma_decay && raw_gm_c > SCAR_WY_GAMMA_MIN_F32 && raw_gm_c <= SCAR_WY_GAMMA_MAX_F32)
        ? -slope_g : 0.0f;
}

/* Single-source register-resident WY chunk row forward/advance for d_k_head <= 64 (eliminates 64x global w_row reads).
 * Caller passes preloaded (w0, w1) for columns (lane, lane+32) and receives updated W^{(C)} in (out_w0, out_w1). */
SCAR_DEV void scar_dev_wy_row_chunk_reg64(
    float w0_in,
    float w1_in,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    float* d_wy_out,
    const float s_Lkq[64][66],
    const float s_bet[64],
    const double s_cprod[65],
    const double s_dec_end[64],
    float s_rhs_warp[4][64],
    float s_u_warp[4][64],
    double (*s_wq_warp)[64],
    float (*s_u_chunk)[65],
    float* g_u_ext,
    int32_t pc,
    int C,
    uint32_t db,
    uint32_t s,
    uint32_t ch,
    uint32_t d_sub,
    uint32_t d_k_head,
    int warp,
    int lane,
    float* out_w0,
    float* out_w1,
    uint32_t k_stride = 0u,
    uint32_t k_col_off = 0u
) {
    uint32_t eff_stride = (k_stride > 0u) ? k_stride : d_k_head;
    uint32_t d0 = (uint32_t)lane;
    uint32_t d1 = (uint32_t)lane + 32u;
    double wd0 = (d0 < d_k_head) ? (double)w0_in : 0.0;
    double wd1 = (d1 < d_k_head) ? (double)w1_in : 0.0;

    for (int c = 0; c < C; ++c) {
        const float* kc = d_k + (size_t)(pc + c) * (size_t)eff_stride + (size_t)k_col_off;
        double k0 = (d0 < d_k_head) ? (double)scar_dev_sanitize(kc[d0]) : 0.0;
        double k1 = (d1 < d_k_head) ? (double)scar_dev_sanitize(kc[d1]) : 0.0;
        double w0_k_d = scar_warp_reduce_sum_f64(wd0 * k0 + wd1 * k1);

        double w0_q_d = 0.0;
        if (d_q != nullptr && s_wq_warp != nullptr) {
            const float* qc = d_q + (size_t)(pc + c) * (size_t)eff_stride + (size_t)k_col_off;
            double q0 = (d0 < d_k_head) ? (double)scar_dev_sanitize(qc[d0]) : 0.0;
            double q1 = (d1 < d_k_head) ? (double)scar_dev_sanitize(qc[d1]) : 0.0;
            w0_q_d = scar_warp_reduce_sum_f64(wd0 * q0 + wd1 * q1);
        }
        if (lane == 0) {
            double vc_s = (double)scar_dev_sanitize(d_v[(size_t)(pc + c) * (size_t)db + (size_t)ch]);
            double g_inc = s_cprod[c + 1];
            s_rhs_warp[warp][c] = scar_dev_clamp_f64_to_f32((double)s_bet[c] * (vc_s - g_inc * w0_k_d));
            if (d_q != nullptr && s_wq_warp != nullptr) {
                s_wq_warp[warp][c] = g_inc * w0_q_d;
            }
        }
    }
    __syncwarp(SCAR_FULL_WARP_MASK);

    scar_dev_wy_solve_u_warp(s_Lkq, s_rhs_warp, s_u_warp, s_u_chunk, g_u_ext, s, d_sub, C, warp, lane);

    if (d_wy_out != nullptr && s_wq_warp != nullptr) {
        scar_dev_wy_readout_row_warp(s_Lkq, s_wq_warp, s_u_warp, d_wy_out, pc, C, db, ch, warp, lane);
    }

    double tot_dec = s_cprod[C];
    double acc0 = wd0 * tot_dec;
    double acc1 = wd1 * tot_dec;
    for (int j = 0; j < C; ++j) {
        double coeff = s_dec_end[j] * (double)s_u_warp[warp][j];
        const float* kj = d_k + (size_t)(pc + j) * (size_t)eff_stride + (size_t)k_col_off;
        if (d0 < d_k_head) acc0 += coeff * (double)scar_dev_sanitize(kj[d0]);
        if (d1 < d_k_head) acc1 += coeff * (double)scar_dev_sanitize(kj[d1]);
    }
    *out_w0 = (d0 < d_k_head) ? scar_dev_clamp_f64_to_f32(acc0) : 0.0f;
    *out_w1 = (d1 < d_k_head) ? scar_dev_clamp_f64_to_f32(acc1) : 0.0f;
    __syncwarp(SCAR_FULL_WARP_MASK);
}

/* Single-source 4-warp cooperative d_k_head <= 64u reg64 chunk-row loop over [s_beg, s_end) */
SCAR_DEV void scar_dev_wy_process_chunk_rows_reg64(
    float* w_mat,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    float* d_wy_out,
    const float s_Lkq[64][66],
    const float s_bet[64],
    const double s_cprod[65],
    const double s_dec_end[64],
    float s_rhs_warp[4][64],
    float s_u_warp[4][64],
    double (*s_wq_warp)[64],
    float (*s_u_chunk)[65],
    float* g_u_ext,
    uint32_t s_beg,
    uint32_t s_end,
    int32_t pc,
    int C,
    uint32_t db,
    uint32_t G,
    uint32_t g,
    uint32_t d_sub,
    uint32_t d_key,
    int warp,
    int lane,
    int is_mh = 0
) {
    const uint32_t d_k_head  = scar_core_wy_head_key_dim(d_key, is_mh);
    const uint32_t k_col_off = scar_core_wy_head_key_off(g, is_mh);
    const uint32_t d0 = (uint32_t)lane;
    const uint32_t d1 = (uint32_t)lane + 32u;
    for (uint32_t s = s_beg + (uint32_t)warp; s < s_end; s += 4u) {
        float* w_row = w_mat + (size_t)s * (size_t)d_k_head;
        uint32_t ch = scar_wy_bus_channel_ex(db, G, d_sub, g, s, is_mh);
        float w0 = (d0 < d_k_head) ? scar_dev_sanitize(w_row[d0]) : 0.0f;
        float w1 = (d1 < d_k_head) ? scar_dev_sanitize(w_row[d1]) : 0.0f;
        scar_dev_wy_row_chunk_reg64(
            w0, w1, d_q, d_k, d_v, d_wy_out,
            s_Lkq, s_bet, s_cprod, s_dec_end,
            s_rhs_warp, s_u_warp, s_wq_warp, s_u_chunk, g_u_ext,
            pc, C, db, s, ch, d_sub, d_k_head, warp, lane, &w0, &w1, d_key, k_col_off
        );
        if (d0 < d_k_head) w_row[d0] = w0;
        if (d1 < d_k_head) w_row[d1] = w1;
    }
    __syncthreads();
}

/* Single-source 128T 16x64x16 Dekker-WMMA WY chunk processor for d_k_head >= 16 && C >= 16 (and all d_k_head > 64)!
 * Executes W@K^T, optional W@Q^T, AND W <- tot_dec*W + U_scaled@K on Tensor Cores (2-Slice FP16 Dekker
 * with dynamic 2^E anchoring + exact per-row 2^E FP64 fallback). Shared by fwd, checkpoint advance, and bwd! */
template <bool NeedReadout, bool IsMh = false>
SCAR_DEV void scar_dev_wy_process_chunk_rows_tiled16(
    float* w_mat,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    float* d_wy_out,
    const float s_Lkq[64][66],
    const float s_bet[64],
    const double s_cprod[65],
    const double s_dec_end[64],
    ScarDekkerWmma16x64K16& s_wm,
    float s_u16[16][64],
    float s_c_tmp[16][64],
    uint32_t s_beg,
    uint32_t s_end,
    int32_t pc,
    int C,
    uint32_t G,
    uint32_t g,
    uint32_t d_sub,
    uint32_t d_key,
    int tid
) {
    const uint32_t db        = G * d_sub;
    const uint32_t d_k_head  = IsMh ? SCAR_MH_HEAD_DIM : d_key;
    const uint32_t k_col_off = IsMh ? (g * SCAR_MH_HEAD_DIM) : 0u;
    const int s_loc  = tid >> 3;       /* 0..15 (16 rows covered across CTA!) */
    const int c_sub  = tid & 7;        /* 0..7  (8 threads per row -> 8 tokens/thread = 64 tokens!) */
    const int b_row  = tid >> 1;       /* 0..63 */
    const int b_half = tid & 1;        /* 0..1  */
    const double tot_dec = s_cprod[C];
    const float* k_chunk = d_k + (size_t)pc * (size_t)d_key + (size_t)k_col_off;
    const float* q_chunk = NeedReadout ? (d_q + (size_t)pc * (size_t)d_key + (size_t)k_col_off) : nullptr;

    #pragma unroll 1
    for (uint32_t s0 = s_beg; s0 < s_end; s0 += 16u) {
        uint32_t s_cnt = (s0 + 16u <= s_end) ? 16u : (s_end - s0);
        uint32_t gs = s0 + (uint32_t)s_loc;
        bool s_valid = ((uint32_t)s_loc < s_cnt);

        /* Pass 1: W[s0..s0+15] @ K^T (and optional @ Q^T) via 16x64x16 Dekker-WMMA */
        ScarDekkerWmmaAcc16x64 acc_k, acc_q;
        scar_dev_dekker_wmma_acc16x64_init(acc_k);
        if constexpr (NeedReadout) scar_dev_dekker_wmma_acc16x64_init(acc_q);

        #pragma unroll 1
        for (uint32_t d0 = 0u; d0 < d_k_head; d0 += 16u) {
            float va[2], vb_k[8], vb_q[8];
            scar_dev_wy_wmma_load_va_row2(w_mat, gs, s_valid, d0, d_k_head, (size_t)d_k_head, c_sub, va);
            scar_dev_wy_wmma_load_vb_row8(k_chunk, b_row, C, d0, d_k_head, (size_t)d_key, b_half, vb_k);
            if constexpr (NeedReadout) {
                scar_dev_wy_wmma_load_vb_row8(q_chunk, b_row, C, d0, d_k_head, (size_t)d_key, b_half, vb_q);
            }
            scar_dev_dekker_wmma_step_16x64_k16_persist<NeedReadout>(
                s_wm, acc_k, &acc_q, va, vb_k, vb_q, s_c_tmp, tid
            );
        }
        scar_dev_dekker_wmma_acc16x64_finalize(acc_k, s_c_tmp, tid);
        if constexpr (NeedReadout) scar_dev_dekker_wmma_acc16x64_finalize(acc_q, s_c_tmp, tid);

        /* Step 2: RHS -> U = L^{-1} @ RHS -> optional Y = W_q + U @ kq -> U_scaled = dec_end * U */
        uint32_t ch_s = s_valid ? scar_wy_bus_channel_ex(db, G, d_sub, g, gs, IsMh ? 1 : 0) : 0u;
        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int c = c_sub + u * 8;
                if (c < C) {
                    double vc_s = (double)scar_dev_sanitize(d_v[(size_t)(pc + c) * (size_t)db + (size_t)ch_s]);
                    s_u16[s_loc][c] = scar_dev_clamp_f64_to_f32((double)s_bet[c] * (vc_s - s_cprod[c + 1] * acc_k.acc8[u]));
                }
            }
        }
        __syncthreads();

        float u_reg[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = c_sub + u * 8;
            float u_f = 0.0f;
            if (s_valid && c < C) {
                double u_acc = 0.0;
                for (int j = 0; j <= c; ++j) {
                    u_acc += (double)s_Lkq[c][j] * (double)s_u16[s_loc][j];
                }
                u_f = scar_dev_clamp_f64_to_f32(u_acc);
            }
            u_reg[u] = u_f;
        }
        __syncthreads();
        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int c = c_sub + u * 8;
                if (c < C) s_u16[s_loc][c] = u_reg[u];
            }
        }
        __syncthreads();

        if constexpr (NeedReadout) {
            if (s_valid) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int c = c_sub + u * 8;
                    if (c < C) {
                        double y_s = s_cprod[c + 1] * acc_q.acc8[u];
                        for (int j = 0; j <= c; ++j) {
                            y_s += (double)s_Lkq[j][c + 1] * (double)s_u16[s_loc][j];
                        }
                        d_wy_out[(size_t)(pc + c) * (size_t)db + (size_t)ch_s] = scar_dev_clamp_f64_to_f32(y_s);
                    }
                }
            }
            __syncthreads();
        }

        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int c = c_sub + u * 8;
                if (c < C) s_u16[s_loc][c] = scar_dev_clamp_f64_to_f32(s_dec_end[c] * (double)u_reg[u]);
            }
        }
        __syncthreads();

        /* Pass 2: Commit W <- tot_dec * W + U_scaled @ K in 64-col Dekker-WMMA strips (4x fewer d0 iterations!) */
        #pragma unroll 1
        for (uint32_t d0 = 0u; d0 < d_k_head; d0 += 64u) {
            ScarDekkerWmmaAcc16x64 acc_u;
            scar_dev_dekker_wmma_acc16x64_init(acc_u);
            uint32_t gd_b = d0 + (uint32_t)b_row;
            bool gd_b_valid = (gd_b < d_k_head);

            #pragma unroll 1
            for (int c0 = 0; c0 < C; c0 += 16) {
                float va[2];
                int ca0 = c0 + 2 * c_sub;
                va[0] = (s_valid && ca0     < C) ? s_u16[s_loc][ca0]     : 0.0f;
                va[1] = (s_valid && ca0 + 1 < C) ? s_u16[s_loc][ca0 + 1] : 0.0f;

                float vb[8];
                scar_dev_wy_wmma_load_vb_col8(k_chunk, c0, C, gd_b, gd_b_valid, (size_t)d_key, b_half, vb);
                scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                    s_wm, acc_u, nullptr, va, vb, nullptr, s_c_tmp, tid
                );
            }
            scar_dev_dekker_wmma_acc16x64_finalize(acc_u, s_c_tmp, tid);

            if (s_valid) {
                float* w_row = w_mat + (size_t)gs * (size_t)d_k_head;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint32_t gd = d0 + (uint32_t)(c_sub + u * 8);
                    if (gd < d_k_head) {
                        double wd = (double)scar_dev_sanitize(w_row[gd]) * tot_dec + acc_u.acc8[u];
                        w_row[gd] = scar_dev_clamp_f64_to_f32(wd);
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* Single-source adaptive s_tile_rows selector for WY forward (minimizes redundant L^{-1}/KQ recomputation
 * while saturating >= SCAR_WY_FWD_TARGET_CTAS across A100/H100 SMs; falls back to SCAR_WY_FWD_S_TILE_ROWS for small B*G). */
static inline uint32_t scar_wy_fwd_choose_s_tile_rows(uint32_t B, uint32_t G, uint32_t d_sub, uint32_t d_k_head) {
    if (d_k_head < 16u || d_sub <= SCAR_WY_FWD_S_TILE_ROWS) return d_sub;
    const uint64_t bg = (uint64_t)B * (uint64_t)G;
    if (bg >= SCAR_WY_FWD_TARGET_CTAS && d_sub <= SCAR_WY_FWD_S_TILE_MAX) return d_sub;
    const uint32_t cands[3] = { SCAR_WY_FWD_S_TILE_MAX, SCAR_WY_FWD_S_TILE_MID, SCAR_WY_FWD_S_TILE_ROWS };
    for (int i = 0; i < 3; ++i) {
        uint32_t t = cands[i];
        if (t < d_sub) {
            uint64_t tiles = ((uint64_t)d_sub + (uint64_t)t - 1ULL) / (uint64_t)t;
            if (tiles <= (uint64_t)UINT16_MAX && bg * tiles >= SCAR_WY_FWD_TARGET_CTAS) return t;
        }
    }
    return SCAR_WY_FWD_S_TILE_ROWS;
}

template <bool IsMh>
__global__ void scar_wy_fwd_scan_kernel(
    const float* __restrict__ d_q,              /* [total_P, d_key] */
    const float* __restrict__ d_k,              /* [total_P, d_key] */
    const float* __restrict__ d_v,              /* [total_P, d_bus] */
    const float* __restrict__ d_beta,           /* [total_P, G] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] or NULL */
    float* __restrict__ d_w_fast_inout,         /* [B, G, d_sub, d_k_head] */
    float* __restrict__ d_wy_out,               /* [total_P, d_bus] */
    uint32_t B,
    uint32_t L_dense,
    uint32_t G,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t wy_chunk_size,
    int enable_gamma_decay,
    uint32_t s_tile_rows = SCAR_WY_FWD_S_TILE_ROWS,
    uint32_t max_P_opt = 0u,
    float* __restrict__ d_wy_ckpt_out = nullptr,
    uint32_t ckpt_slots_per_bg = 0u
) {
    uint32_t b = blockIdx.x;
    uint32_t g = blockIdx.y;
    if (b >= B || g >= G) return;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    int32_t p0 = d_pulse_offsets ? d_pulse_offsets[b]      : (int32_t)(b * L_dense);
    int32_t p1 = d_pulse_offsets ? d_pulse_offsets[b + 1u] : (int32_t)((b + 1u) * L_dense);
    if (max_P_opt > 0u && p1 > (int32_t)max_P_opt) p1 = (int32_t)max_P_opt;
    if (p0 < 0 || p1 <= p0) return;

    const uint32_t d_k_head = IsMh ? SCAR_MH_HEAD_DIM : d_key;
    size_t mat_sz = (size_t)d_sub * (size_t)d_k_head;
    float* w_g = d_w_fast_inout + ((size_t)b * (size_t)G + (size_t)g) * mat_sz;
    uint32_t db = G * d_sub;

    /* Strictly O(1) Cooperative SRAM (33.5 KiB < 48 KiB SMEM -> 4+ CTAs/SM on A100!) */
    __shared__ double s_cprod[65];
    __shared__ double s_dec_end[64];
    __shared__ float  s_Lkq[64][66]; /* Packed L^{-1} (col <= row) + kq (col = c + 1) */
    __shared__ float  s_bet[64];
    __shared__ union {
        struct {
            double wq_warp[4][64];
            float  rhs_warp[4][64];
            float  u_warp[4][64];
        } reg;
        struct {
            ScarDekkerWmma16x64K16 wm;
            float u16[16][64];
            float c_tmp[16][64];
        } t16;
    } s_work;

    /* Row range owned by this CTA (parallelized across blockIdx.z when d_k_head >= 16 & d_sub > s_tile_rows!) */
    uint32_t eff_s_tile = (s_tile_rows > 0u) ? s_tile_rows : SCAR_WY_FWD_S_TILE_ROWS;
    uint32_t s_beg = (gridDim.z > 1u) ? (blockIdx.z * eff_s_tile) : 0u;
    uint32_t s_end = (gridDim.z > 1u) ? ((s_beg + eff_s_tile < d_sub) ? (s_beg + eff_s_tile) : d_sub) : d_sub;
    if (s_beg >= d_sub) return;

    const bool save_ckpt = (d_wy_ckpt_out != nullptr && ckpt_slots_per_bg >= SCAR_WY_CKPT_SLOTS_MIN);
    int step_chunk = save_ckpt
        ? (int)scar_wy_effective_bwd_chunk_size(wy_chunk_size, d_k_head)
        : (int)scar_wy_clamp_chunk_size(wy_chunk_size);
    float* g_ckpts = nullptr;
    int seg_len = 1, n_macro = 0;
    const size_t sub_off = (size_t)s_beg * (size_t)d_k_head;
    const size_t sub_end = (size_t)s_end * (size_t)d_k_head;
    if (save_ckpt) {
        int32_t L_b = p1 - p0;
        int n_chunks = (int)((L_b + step_chunk - 1) / step_chunk);
        int avail_ckpt = (int)(ckpt_slots_per_bg - SCAR_WY_CKPT_RSV_SLOTS);
        scar_wy_ckpt_plan(n_chunks, avail_ckpt, &seg_len, &n_macro, nullptr);
        float* bg_base = d_wy_ckpt_out + ((size_t)b * (size_t)G + (size_t)g) * (size_t)ckpt_slots_per_bg * mat_sz;
        g_ckpts = bg_base + (size_t)SCAR_WY_CKPT_RSV_SLOTS * mat_sz;
    }

    int c_idx = 0;
    #pragma unroll 1
    for (int32_t pc = p0; pc < p1; pc += step_chunk, ++c_idx) {
        if (save_ckpt && (c_idx % seg_len) == 0) {
            int m_slot = c_idx / seg_len;
            if (m_slot < n_macro) {
                float* dst_m = g_ckpts + (size_t)m_slot * mat_sz;
                for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
                    dst_m[idx] = scar_dev_sanitize(w_g[idx]);
                }
                __syncthreads();
            }
        }

        int C = (int)(p1 - pc);
        if (C > step_chunk) C = step_chunk;

        scar_dev_wy_build_and_invert_L_tile<true, IsMh>(
            d_q, d_k, d_beta, pc, C, G, g, d_key, enable_gamma_decay,
            s_Lkq, s_bet, s_cprod, s_dec_end, s_work.t16.wm, s_work.t16.c_tmp, tid
        );

        if (scar_wy_use_tiled16(d_k_head, C)) {
            scar_dev_wy_process_chunk_rows_tiled16<true, IsMh>(
                w_g, d_q, d_k, d_v, d_wy_out,
                s_Lkq, s_bet, s_cprod, s_dec_end,
                s_work.t16.wm, s_work.t16.u16, s_work.t16.c_tmp,
                s_beg, s_end, pc, C, G, g, d_sub, d_key, tid
            );
        } else {
            scar_dev_wy_process_chunk_rows_reg64(
                w_g, d_q, d_k, d_v, d_wy_out,
                s_Lkq, s_bet, s_cprod, s_dec_end,
                s_work.reg.rhs_warp, s_work.reg.u_warp, s_work.reg.wq_warp, nullptr, nullptr,
                s_beg, s_end, pc, C, db, G, g, d_sub, d_key, warp, lane, IsMh ? 1 : 0
            );
        }
    }
}

int cuda_wy_fwd_scan(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_beta,
    const int32_t* d_pulse_offsets,
    float* d_w_fast_inout,
    float* d_wy_out,
    uint32_t B,
    uint32_t L_dense,
    uint32_t G,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t wy_chunk_size,
    int enable_gamma_decay,
    cudaStream_t stream,
    uint32_t max_P_opt,
    int is_mh,
    float* d_wy_ckpt_out,
    uint32_t ckpt_slots_per_bg
) {
    if (B == 0u || G == 0u || d_sub == 0u || d_key == 0u) return 0;
    if (B > (uint32_t)INT32_MAX || G > 65535u) return -2;
    if (is_mh != 0 && (uint64_t)G * (uint64_t)SCAR_MH_HEAD_DIM > (uint64_t)d_key) return -2;

    uint32_t d_k_head = scar_core_wy_head_key_dim(d_key, is_mh);
    float* eff_ckpt_out = nullptr;
    uint32_t eff_ckpt_slots = 0u;
    if (d_wy_ckpt_out != nullptr && ckpt_slots_per_bg >= SCAR_WY_CKPT_SLOTS_MIN) {
        size_t bg_slots = (size_t)B * (size_t)G;
        if (bg_slots > (SIZE_MAX / sizeof(float)) / (size_t)ckpt_slots_per_bg ||
            (bg_slots * (size_t)ckpt_slots_per_bg) > (SIZE_MAX / sizeof(float)) / (size_t)d_sub / (size_t)d_k_head) {
            return -2;
        }
        eff_ckpt_out = d_wy_ckpt_out;
        eff_ckpt_slots = ckpt_slots_per_bg;
    }

    uint32_t s_tile_rows = scar_wy_fwd_choose_s_tile_rows(B, G, d_sub, d_k_head);
    uint32_t gz = 1u;
    if (d_k_head >= 16u && s_tile_rows > 0u && d_sub > s_tile_rows) {
        uint32_t s_tiles = (d_sub - 1u) / s_tile_rows + 1u;
        if (s_tiles <= 65535u) gz = s_tiles;
    }
    dim3 grid(B, G, gz);
    if (is_mh != 0) {
        scar_wy_fwd_scan_kernel<true><<<grid, 128, 0, stream>>>(
            d_q, d_k, d_v, d_beta, d_pulse_offsets,
            d_w_fast_inout, d_wy_out,
            B, L_dense, G, d_sub, d_key, wy_chunk_size, enable_gamma_decay, s_tile_rows, max_P_opt,
            eff_ckpt_out, eff_ckpt_slots
        );
    } else {
        scar_wy_fwd_scan_kernel<false><<<grid, 128, 0, stream>>>(
            d_q, d_k, d_v, d_beta, d_pulse_offsets,
            d_w_fast_inout, d_wy_out,
            B, L_dense, G, d_sub, d_key, wy_chunk_size, enable_gamma_decay, s_tile_rows, max_P_opt,
            eff_ckpt_out, eff_ckpt_slots
        );
    }
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/*
 * Helper device function: advance W_state [d_sub, d_k_head] forward over one chunk [pc .. pc + C)
 * using the exact 64-chunk Cooperative SRAM WY formula (used during 2-level sqrt(N_chunks) checkpoint replay!).
 */
template <bool IsMh = false>
SCAR_DEV void scar_dev_wy_advance_chunk_state(
    const float* d_k,
    const float* d_v,
    const float* d_beta,
    float* w_state,         /* [d_sub, d_k_head] updated in-place over [s_beg, s_end) */
    int32_t pc,
    int C,
    uint32_t G,
    uint32_t g,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t s_beg,
    uint32_t s_end,
    int enable_gamma_decay,
    float s_Lkq[64][66],
    float s_bet[64],
    double s_cprod[65],
    double s_dec_end[64],
    ScarDekkerWmma16x64K16& s_wm,
    float s_u16[16][64],
    float s_c_tmp[16][64],
    float s_rhs_warp[4][64],
    float s_u_warp[4][64],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    uint32_t db = G * d_sub;
    const uint32_t d_k_head = IsMh ? SCAR_MH_HEAD_DIM : d_key;

    scar_dev_wy_build_and_invert_L_tile<false, IsMh>(
        nullptr, d_k, d_beta, pc, C, G, g, d_key, enable_gamma_decay,
        s_Lkq, s_bet, s_cprod, s_dec_end, s_wm, s_c_tmp, tid
    );

    if (scar_wy_use_tiled16(d_k_head, C)) {
        scar_dev_wy_process_chunk_rows_tiled16<false, IsMh>(
            w_state, nullptr, d_k, d_v, nullptr,
            s_Lkq, s_bet, s_cprod, s_dec_end,
            s_wm, s_u16, s_c_tmp,
            s_beg, s_end, pc, C, G, g, d_sub, d_key, tid
        );
    } else {
        scar_dev_wy_process_chunk_rows_reg64(
            w_state, nullptr, d_k, d_v, nullptr,
            s_Lkq, s_bet, s_cprod, s_dec_end,
            s_rhs_warp, s_u_warp, nullptr, nullptr, nullptr,
            s_beg, s_end, pc, C, db, G, g, d_sub, d_key, warp, lane, IsMh ? 1 : 0
        );
    }
}

/* M5.13 Exact 2-Pass Chunkwise Reverse WY Adjoint over disjoint row slice [s_beg, s_end) for d_k_head >= C_max */
template <bool IsMh = false>
SCAR_DEV void scar_dev_wy_chunk_bwd_exact_tiled16(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_grad_wy_out,
    const float* g_w_c0,            /* [d_sub, d_k_head] W^{(0)} (accessed only on [s_beg, s_end)) */
    float* g_dw,                    /* [d_sub, d_k_head] dW^{(C)} -> dW^{(0)} (accessed only on [s_beg, s_end)) */
    float* g_U,                     /* [s_end - s_beg, C] inside g_u_ext + s_beg*d_k_head */
    float* g_A,                     /* [s_end - s_beg, C] inside g_w_cur + s_beg*d_k_head (A -> dA in-place!) */
    float* d_dq_out,
    float* d_dk_out,
    float* d_dv_out,
    float* d_dbeta_out,
    const float s_Lkq[64][66],      /* L^{-1} lower-tri (col <= row), M upper-tri (col = c + 1) */
    const float s_bet[64],
    const double s_cprod[65],
    const double s_dec_end[64],
    float s_dmat[64][66],           /* dL lower-tri (j < i), dM upper-tri (col = c + 1) */
    float s_tile[64][17],           /* unioned with s_wm (used only in Phase 3A dM/dL) */
    double s_inv_cprod[65],         /* unioned with s_wm alongside s_tile (+0 B SMEM!) */
    ScarDekkerWmma16x64K16& s_wm,   /* unioned with s_tile + s_inv_cprod */
    float s_m16[16][64],
    double s_dlog_gam[65],
    double s_dbet_dir[64],
    int32_t pc,
    int C,
    uint32_t G,
    uint32_t g,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t s_beg,
    uint32_t s_end,
    int enable_gamma_decay,
    double wy_atomic_cap_g,
    int atomic_dbeta,
    int tid
) {
    const uint32_t db = G * d_sub;
    const uint32_t d_k_head  = IsMh ? SCAR_MH_HEAD_DIM : d_key;
    const uint32_t k_col_off = IsMh ? (g * SCAR_MH_HEAD_DIM) : 0u;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int s_loc  = tid >> 3;    /* 0..15 */
    const int c_sub  = tid & 7;     /* 0..7  */
    const int b_row  = tid >> 1;    /* 0..63 */
    const int b_half = tid & 1;     /* 0..1  */
    const int r_lo   = tid >> 4;    /* 0..7  */
    const int col16  = tid & 15;    /* 0..15 */
    const float* k_chunk = d_k + (size_t)pc * (size_t)d_key + (size_t)k_col_off;
    const float* q_chunk = d_q + (size_t)pc * (size_t)d_key + (size_t)k_col_off;

    if (tid <= C) s_dlog_gam[tid] = 0.0;
    if (tid < C)  s_dbet_dir[tid] = 0.0;
    for (int idx = tid; idx < C * 66; idx += 128) {
        int r = idx / 66;
        int c = idx - r * 66;
        s_dmat[r][c] = 0.0f;
    }
    __syncthreads();

    /* Phase 1: Forward A = W_0 @ K^T, stream <dY_c, B_c> -> s_dlog_gam[c+1], solve U = L^{-1} R in 16-row strips */
    #pragma unroll 1
    for (uint32_t s0 = s_beg; s0 < s_end; s0 += 16u) {
        uint32_t s_cnt = (s0 + 16u <= s_end) ? 16u : (s_end - s0);
        uint32_t gs = s0 + (uint32_t)s_loc;
        uint32_t ls = gs - s_beg;
        bool s_valid = ((uint32_t)s_loc < s_cnt);

        ScarDekkerWmmaAcc16x64 acc_k, acc_q;
        scar_dev_dekker_wmma_acc16x64_init(acc_k);
        scar_dev_dekker_wmma_acc16x64_init(acc_q);

        #pragma unroll 1
        for (uint32_t d0 = 0u; d0 < d_k_head; d0 += 16u) {
            float va[2], vb_k[8], vb_q[8];
            scar_dev_wy_wmma_load_va_row2(g_w_c0, gs, s_valid, d0, d_k_head, (size_t)d_k_head, c_sub, va);
            scar_dev_wy_wmma_load_vb_row8(k_chunk, b_row, C, d0, d_k_head, (size_t)d_key, b_half, vb_k);
            scar_dev_wy_wmma_load_vb_row8(q_chunk, b_row, C, d0, d_k_head, (size_t)d_key, b_half, vb_q);
            scar_dev_dekker_wmma_step_16x64_k16_persist<true>(
                s_wm, acc_k, &acc_q, va, vb_k, vb_q, s_m16, tid
            );
        }
        scar_dev_dekker_wmma_acc16x64_finalize(acc_k, s_m16, tid);
        scar_dev_dekker_wmma_acc16x64_finalize(acc_q, s_m16, tid);

        /* Accumulate s_dlog_gam[c+1] += cprod[c+1] * sum_s dY[s,c] * B[s,c] via s_m16 (0 atomics!) */
        uint32_t ch_s = s_valid ? scar_wy_bus_channel_ex(db, G, d_sub, g, gs, IsMh ? 1 : 0) : 0u;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = c_sub + u * 8;
            if (c < C) {
                double dy_b = 0.0;
                if (s_valid) {
                    double dy_sc = (double)scar_dev_sanitize(d_grad_wy_out[(size_t)(pc + c) * (size_t)db + (size_t)ch_s]);
                    dy_b = s_cprod[c + 1] * dy_sc * acc_q.acc8[u];
                }
                s_m16[s_loc][c] = scar_dev_clamp_f64_to_f32(dy_b);
            }
        }
        scar_dev_wy_reduce_m16_cols<false>(s_m16, s_dlog_gam, 1, C, s_cnt, tid);

        /* Store A -> g_A and RHS -> s_m16, then solve U = L^{-1} @ RHS -> g_U */
        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int c = c_sub + u * 8;
                if (c < C) {
                    g_A[(size_t)ls * (size_t)C + (size_t)c] = scar_dev_clamp_f64_to_f32(acc_k.acc8[u]);
                    double vc_s = (double)scar_dev_sanitize(d_v[(size_t)(pc + c) * (size_t)db + (size_t)ch_s]);
                    s_m16[s_loc][c] = scar_dev_clamp_f64_to_f32((double)s_bet[c] * (vc_s - s_cprod[c + 1] * acc_k.acc8[u]));
                }
            }
        }
        __syncthreads();
        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int c = c_sub + u * 8;
                if (c < C) {
                    double u_acc = 0.0;
                    for (int j = 0; j <= c; ++j) u_acc += (double)s_Lkq[c][j] * (double)s_m16[s_loc][j];
                    g_U[(size_t)ls * (size_t)C + (size_t)c] = scar_dev_clamp_f64_to_f32(u_acc);
                }
            }
        }
        __syncthreads();
    }

    /* Phase 2: Row-wise Backward in 16-row strips (dU_tilde = dW_C @ K^T via Dekker-WMMA, <dW_C, W_0>, dU, dM, dR, dL, dV, dA!) */
    double frob_dw_w0_thr = 0.0;
    const int n_hi = (C * (C + 1)) >> 1;
    const int n_lo = (C * (C - 1)) >> 1;
    #pragma unroll 1
    for (uint32_t s0 = s_beg; s0 < s_end; s0 += 16u) {
        uint32_t s_cnt = (s0 + 16u <= s_end) ? 16u : (s_end - s0);
        uint32_t gs = s0 + (uint32_t)s_loc;
        uint32_t ls = gs - s_beg;
        uint32_t ls0 = s0 - s_beg;
        bool s_valid = ((uint32_t)s_loc < s_cnt);

        ScarDekkerWmmaAcc16x64 acc_dut;
        scar_dev_dekker_wmma_acc16x64_init(acc_dut);

        #pragma unroll 1
        for (uint32_t d0 = 0u; d0 < d_k_head; d0 += 16u) {
            float va[2];
            uint32_t ga0 = d0 + (uint32_t)(2 * c_sub);
            va[0] = 0.0f;
            va[1] = 0.0f;
            if (s_valid) {
                size_t row_off = (size_t)gs * (size_t)d_k_head;
                if (ga0 < d_k_head) {
                    float dw0 = scar_dev_sanitize(g_dw[row_off + (size_t)ga0]);
                    va[0] = dw0;
                    frob_dw_w0_thr += (double)dw0 * (double)scar_dev_sanitize(g_w_c0[row_off + (size_t)ga0]);
                }
                if (ga0 + 1u < d_k_head) {
                    float dw1 = scar_dev_sanitize(g_dw[row_off + (size_t)(ga0 + 1u)]);
                    va[1] = dw1;
                    frob_dw_w0_thr += (double)dw1 * (double)scar_dev_sanitize(g_w_c0[row_off + (size_t)(ga0 + 1u)]);
                }
            }
            float vb_k[8];
            scar_dev_wy_wmma_load_vb_row8(k_chunk, b_row, C, d0, d_k_head, (size_t)d_key, b_half, vb_k);
            scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                s_wm, acc_dut, nullptr, va, vb_k, nullptr, s_m16, tid
            );
        }
        scar_dev_dekker_wmma_acc16x64_finalize(acc_dut, s_m16, tid);

        /* Cache dY[s0..s0+15][0..C-1] in s_m16 -> accumulate dM[j][c] += sum_r dY[r,c] * U[r,j] & compute dU! */
        uint32_t ch_s = s_valid ? scar_wy_bus_channel_ex(db, G, d_sub, g, gs, IsMh ? 1 : 0) : 0u;
        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int c = c_sub + u * 8;
                if (c < C) {
                    s_m16[s_loc][c] = scar_dev_sanitize(d_grad_wy_out[(size_t)(pc + c) * (size_t)db + (size_t)ch_s]);
                }
            }
        }
        __syncthreads();

        /* Accumulate dM[j][c] (stored at s_dmat[j][c + 1]) across all 128 threads (0 atomics!) */
        for (int idx = tid; idx < n_hi; idx += 128) {
            int j = 0, c = 0;
            scar_dev_decode_tri_pair<false>(idx, &c, &j);
            double dm_add = 0.0;
            for (uint32_t r = 0u; r < s_cnt; ++r) {
                dm_add += (double)s_m16[r][c] * (double)g_U[(size_t)(ls0 + r) * (size_t)C + (size_t)j];
            }
            s_dmat[j][c + 1] = scar_dev_clamp_f64_to_f32((double)s_dmat[j][c + 1] + dm_add);
        }

        /* Compute dU[s_loc, j] in registers while s_m16 holds dY, and p_j = dec_end[j]*dut[j]*U[s,j] */
        float du_reg[8], pj_reg[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int j = c_sub + u * 8;
            float du_f = 0.0f, pj_f = 0.0f;
            if (s_valid && j < C) {
                double acc = s_dec_end[j] * acc_dut.acc8[u];
                pj_f = scar_dev_clamp_f64_to_f32(acc * (double)g_U[(size_t)ls * (size_t)C + (size_t)j]);
                for (int c = j; c < C; ++c) {
                    acc += (double)s_Lkq[j][c + 1] * (double)s_m16[s_loc][c];
                }
                du_f = scar_dev_clamp_f64_to_f32(acc);
            }
            du_reg[u] = du_f;
            pj_reg[u] = pj_f;
        }
        __syncthreads();

        /* Reduce p_j (strictly j < C - 1 since G_C / G_C == 1 cancels identically!) into s_dlog_gam[j+1] and s_dlog_gam[C] in pure FP64! */
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int j = c_sub + u * 8;
            if (j < C - 1) s_m16[s_loc][j] = s_valid ? pj_reg[u] : 0.0f;
        }
        __syncthreads();
        double col_p = 0.0;
        if (tid < C - 1) {
            for (uint32_t r = 0u; r < s_cnt; ++r) col_p += (double)s_m16[r][tid];
            s_dlog_gam[tid + 1] -= col_p;
        }
        double tot_p = scar_dev_coop128_reduce_sum_f64(col_p, warp, lane);
        if (tid == 0) s_dlog_gam[C] += tot_p;
        __syncthreads();

        /* Store dU -> s_m16, solve dR = L^{-T} dU -> dV, dbet_dir, dlog_gam, dA (in-place over g_A), and dL! */
        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int j = c_sub + u * 8;
                if (j < C) s_m16[s_loc][j] = du_reg[u];
            }
        }
        __syncthreads();

        float dr_reg[8], db_add_reg[8], dlg_sub_reg[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int j = c_sub + u * 8;
            float dr_f = 0.0f, dba = 0.0f, dlgs = 0.0f;
            if (s_valid && j < C) {
                double acc = 0.0;
                for (int c = j; c < C; ++c) {
                    acc += (double)s_Lkq[c][j] * (double)s_m16[s_loc][c];
                }
                dr_f = scar_dev_clamp_f64_to_f32(acc);
                double a_sj = (double)g_A[(size_t)ls * (size_t)C + (size_t)j];
                double v_sj = (double)scar_dev_sanitize(d_v[(size_t)(pc + j) * (size_t)db + (size_t)ch_s]);
                double bet_j = (double)s_bet[j];
                double g_j1  = s_cprod[j + 1];
                d_dv_out[(size_t)(pc + j) * (size_t)db + (size_t)ch_s] = scar_dev_clamp_f64_to_f32(bet_j * (double)dr_f);
                dba  = scar_dev_clamp_f64_to_f32((double)dr_f * (v_sj - g_j1 * a_sj));
                dlgs = scar_dev_clamp_f64_to_f32(bet_j * g_j1 * (double)dr_f * a_sj);
                /* Overwrite g_A[ls, j] in-place with dA[ls, j] = -bet[j] * cprod[j+1] * dR[ls, j]! */
                g_A[(size_t)ls * (size_t)C + (size_t)j] = scar_dev_clamp_f64_to_f32(-bet_j * g_j1 * (double)dr_f);
            }
            dr_reg[u] = dr_f;
            db_add_reg[u] = dba;
            dlg_sub_reg[u] = dlgs;
        }
        __syncthreads();

        /* Reduce db_add_reg -> s_dbet_dir & dlg_sub_reg -> s_dlog_gam via s_m16 */
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int j = c_sub + u * 8;
            if (j < C) s_m16[s_loc][j] = s_valid ? db_add_reg[u] : 0.0f;
        }
        scar_dev_wy_reduce_m16_cols<false>(s_m16, s_dbet_dir, 0, C, s_cnt, tid);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int j = c_sub + u * 8;
            if (j < C) s_m16[s_loc][j] = s_valid ? dlg_sub_reg[u] : 0.0f;
        }
        scar_dev_wy_reduce_m16_cols<true>(s_m16, s_dlog_gam, 1, C, s_cnt, tid);

        /* Store dR -> s_m16 and accumulate dL[i][j] -= sum_r dR[r,i] * U[r,j] (strict lower tri s_dmat[i][j]) */
        if (s_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int j = c_sub + u * 8;
                if (j < C) s_m16[s_loc][j] = dr_reg[u];
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_lo; idx += 128) {
            int i = 0, j = 0;
            scar_dev_decode_tri_pair<true>(idx, &i, &j);
            double dl_sub = 0.0;
            for (uint32_t r = 0u; r < s_cnt; ++r) {
                dl_sub += (double)s_m16[r][i] * (double)g_U[(size_t)(ls0 + r) * (size_t)C + (size_t)j];
            }
            s_dmat[i][j] = scar_dev_clamp_f64_to_f32((double)s_dmat[i][j] - dl_sub);
        }
        __syncthreads();
    }

    double frob_tot = scar_dev_coop128_reduce_sum_f64(frob_dw_w0_thr, warp, lane);
    if (tid == 0) {
        s_dlog_gam[C] += s_cprod[C] * frob_tot;
        /* Add intra-chunk dM[j][c] * M[j][c] (for j < c) into s_dlog_gam */
        for (int j = 0; j < C; ++j) {
            for (int c = j + 1; c < C; ++c) {
                double mg = (double)s_dmat[j][c + 1] * (double)s_Lkq[j][c + 1];
                s_dlog_gam[c + 1] += mg;
                s_dlog_gam[j + 1] -= mg;
            }
        }
    }
    __syncthreads();

    /* Phase 3A: d0+=16 Sweep for dK, dQ, and exact dL -> dbet_dir/dlog_gam! */
    #pragma unroll 1
    for (uint32_t d0 = 0u; d0 < d_k_head; d0 += 16u) {
        uint32_t gd_16 = d0 + (uint32_t)col16;
        bool d_valid16 = (gd_16 < d_k_head);

        /* 3A-1: Refresh s_inv_cprod[0..C] (+0 B SMEM inside s_u.cb.sc.p3, synced by load_tile16!) & compute intra-chunk dM/dL */
        if (tid <= C) {
            s_inv_cprod[tid] = (scar_isfinite_f64(s_cprod[tid]) && s_cprod[tid] > 0.0) ? (1.0 / s_cprod[tid]) : 0.0;
        }
        double dk_tri[8], dq_tri[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) { dk_tri[u] = 0.0; dq_tri[u] = 0.0; }

        scar_dev_wy_load_tile16(d_k, s_tile, pc, C, d0, d_k_head, tid, d_key, k_col_off);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = r_lo + u * 8;
            double v_db = 0.0, v_lg = 0.0;
            if (d_valid16 && c < C) {
                double kc_d = (double)s_tile[c][col16];
                double g_c1 = s_cprod[c + 1];
                double inv_g_c1 = s_inv_cprod[c + 1];
                double bet_c = (double)s_bet[c];
                double dq_m = 0.0;
                for (int j = 0; j <= c; ++j) {
                    dq_m += (double)s_dmat[j][c + 1] * (g_c1 * s_inv_cprod[j + 1]) * (double)s_tile[j][col16];
                }
                dq_tri[u] = dq_m;
                double v_lo = 0.0;
                for (int j = 0; j < c; ++j) {
                    v_lo += (double)s_dmat[c][j] * (g_c1 * s_inv_cprod[j + 1]) * (double)s_tile[j][col16];
                }
                double v_hi = 0.0;
                for (int i = c + 1; i < C; ++i) {
                    v_hi += (double)s_dmat[i][c] * (double)s_bet[i] * (s_cprod[i + 1] * inv_g_c1) * (double)s_tile[i][col16];
                }
                dk_tri[u] = bet_c * v_lo + v_hi;
                v_db = kc_d * v_lo;
                v_lg = kc_d * (bet_c * v_lo - v_hi);
            }
            /* Half-warp uniform shuffle across col16=0..15 immediately accumulates s_dbet_dir & s_dlog_gam! */
            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) {
                v_db += __shfl_xor_sync(SCAR_FULL_WARP_MASK, v_db, mask);
                v_lg += __shfl_xor_sync(SCAR_FULL_WARP_MASK, v_lg, mask);
            }
            if (col16 == 0 && c < C) {
                s_dbet_dir[c]     += v_db;
                s_dlog_gam[c + 1] += v_lg;
            }
        }
        __syncthreads();

        scar_dev_wy_load_tile16(d_q, s_tile, pc, C, d0, d_k_head, tid, d_key, k_col_off);
        if (d_valid16) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int j = r_lo + u * 8;
                if (j < C) {
                    double dk_m = 0.0;
                    double inv_g_j1 = s_inv_cprod[j + 1];
                    for (int c = j; c < C; ++c) {
                        dk_m += (double)s_dmat[j][c + 1] * (s_cprod[c + 1] * inv_g_j1) * (double)s_tile[c][col16];
                    }
                    dk_tri[u] += dk_m;
                }
            }
        }
        __syncthreads();

        /* Hand off (r_lo, col16) -> (s_loc=col, c_sub) WMMA layout via s_m16 (dk_tri/dq_tri die immediately!) */
        ScarDekkerWmmaAcc16x64 acc_dk, acc_dq;
        scar_dev_dekker_wmma_acc16x64_init(acc_dk);
        scar_dev_dekker_wmma_acc16x64_init(acc_dq);
        scar_dev_wy_handoff_tri_to_acc8(dk_tri, s_m16, acc_dk.acc8, r_lo, col16, s_loc, c_sub);
        scar_dev_wy_handoff_tri_to_acc8(dq_tri, s_m16, acc_dq.acc8, r_lo, col16, s_loc, c_sub);

        /* 3A-2: Dekker-WMMA dK += U_tilde^T @ dW_C (anchored cleanly to dW_C!) */
        uint32_t gd_sl = d0 + (uint32_t)s_loc;
        bool gd_sl_valid = (gd_sl < d_k_head);
        #pragma unroll 1
        for (uint32_t s0 = s_beg; s0 < s_end; s0 += 16u) {
            uint32_t s_cnt = (s0 + 16u <= s_end) ? 16u : (s_end - s0);
            uint32_t ls0 = s0 - s_beg;
            float va_dw[2];
            scar_dev_wy_wmma_load_va_col2(g_dw, s0, s_cnt, gd_sl, gd_sl_valid, (size_t)d_k_head, c_sub, va_dw);

            float vb_ut[8];
            bool br_valid = (b_row < C);
            double dec_b = br_valid ? s_dec_end[b_row] : 0.0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t r = (uint32_t)(b_half * 8 + j);
                vb_ut[j] = (br_valid && r < s_cnt)
                    ? scar_dev_clamp_f64_to_f32(dec_b * (double)g_U[(size_t)(ls0 + r) * (size_t)C + (size_t)b_row])
                    : 0.0f;
            }
            scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                s_wm, acc_dk, nullptr, va_dw, vb_ut, nullptr, s_m16, tid
            );
        }
        scar_dev_dekker_wmma_acc16x64_finalize(acc_dk, s_m16, tid);
        scar_dev_dekker_wmma_acc16x64_reset_phase(acc_dk);

        /* 3A-3: Dual-B Dekker-WMMA dK += dA^T @ W_0 & dQ += dB^T @ W_0 (reuses packed W_0^T!) */
        #pragma unroll 1
        for (uint32_t s0 = s_beg; s0 < s_end; s0 += 16u) {
            uint32_t s_cnt = (s0 + 16u <= s_end) ? 16u : (s_end - s0);
            uint32_t ls0 = s0 - s_beg;
            float va_w0[2];
            scar_dev_wy_wmma_load_va_col2(g_w_c0, s0, s_cnt, gd_sl, gd_sl_valid, (size_t)d_k_head, c_sub, va_w0);

            float vb_da[8], vb_db[8];
            bool br_valid = (b_row < C);
            double cprod_b = br_valid ? s_cprod[b_row + 1] : 0.0;
            const float* dy_r = br_valid ? (d_grad_wy_out + (size_t)(pc + b_row) * (size_t)db) : nullptr;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t r = (uint32_t)(b_half * 8 + j);
                if (br_valid && r < s_cnt) {
                    vb_da[j] = g_A[(size_t)(ls0 + r) * (size_t)C + (size_t)b_row];
                    uint32_t ch_r = scar_wy_bus_channel_ex(db, G, d_sub, g, s0 + r, IsMh ? 1 : 0);
                    vb_db[j] = scar_dev_clamp_f64_to_f32(cprod_b * (double)scar_dev_sanitize(dy_r[ch_r]));
                } else {
                    vb_da[j] = 0.0f;
                    vb_db[j] = 0.0f;
                }
            }
            scar_dev_dekker_wmma_step_16x64_k16_persist<true>(
                s_wm, acc_dk, &acc_dq, va_w0, vb_da, vb_db, s_m16, tid
            );
        }
        scar_dev_dekker_wmma_acc16x64_finalize(acc_dk, s_m16, tid);
        scar_dev_dekker_wmma_acc16x64_finalize(acc_dq, s_m16, tid);

        /* Direct non-atomic write when IsMh && !atomic_dbeta (disjoint 64-col head slices!), else clamped atomicAdd */
        if (gd_sl_valid) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int c = c_sub + u * 8;
                if (c < C) {
                    double dq_fin = (acc_dq.acc8[u] == acc_dq.acc8[u]) ? acc_dq.acc8[u] : 0.0;
                    double dk_fin = (acc_dk.acc8[u] == acc_dk.acc8[u]) ? acc_dk.acc8[u] : 0.0;
                    double dq_cl = fmin(fmax(dq_fin, -wy_atomic_cap_g), wy_atomic_cap_g);
                    double dk_cl = fmin(fmax(dk_fin, -wy_atomic_cap_g), wy_atomic_cap_g);
                    size_t dst_off = (size_t)(pc + c) * (size_t)d_key + (size_t)(k_col_off + gd_sl);
                    if (IsMh && !atomic_dbeta) {
                        d_dq_out[dst_off] = scar_dev_sanitize((float)dq_cl);
                        d_dk_out[dst_off] = scar_dev_sanitize((float)dk_cl);
                    } else {
                        atomicAdd(&d_dq_out[dst_off], scar_dev_sanitize((float)dq_cl));
                        atomicAdd(&d_dk_out[dst_off], scar_dev_sanitize((float)dk_cl));
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Phase 3B: Single-Pass g_dw <- Gamma_C * dW_C + dA @ K + dB @ Q in 64-col Dekker-WMMA strips */
    const double gam_c_tot = s_cprod[C];
    #pragma unroll 1
    for (uint32_t s0 = s_beg; s0 < s_end; s0 += 16u) {
        uint32_t s_cnt = (s0 + 16u <= s_end) ? 16u : (s_end - s0);
        uint32_t gs = s0 + (uint32_t)s_loc;
        uint32_t ls = gs - s_beg;
        bool s_valid = ((uint32_t)s_loc < s_cnt);
        uint32_t ch_s = s_valid ? scar_wy_bus_channel_ex(db, G, d_sub, g, gs, IsMh ? 1 : 0) : 0u;

        #pragma unroll 1
        for (uint32_t d0 = 0u; d0 < d_k_head; d0 += 64u) {
            ScarDekkerWmmaAcc16x64 acc_dw;
            scar_dev_dekker_wmma_acc16x64_init(acc_dw);
            uint32_t gd_b = d0 + (uint32_t)b_row;
            bool gd_b_valid = (gd_b < d_k_head);

            /* 3B-1: acc_dw += dA[16, C] @ K[C, 64] */
            #pragma unroll 1
            for (int c0 = 0; c0 < C; c0 += 16) {
                float va[2], vb[8];
                scar_dev_wy_wmma_load_va_row2(g_A, ls, s_valid, (uint32_t)c0, (uint32_t)C, (size_t)C, c_sub, va);
                scar_dev_wy_wmma_load_vb_col8(k_chunk, c0, C, gd_b, gd_b_valid, (size_t)d_key, b_half, vb);
                scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                    s_wm, acc_dw, nullptr, va, vb, nullptr, s_m16, tid
                );
            }
            scar_dev_dekker_wmma_acc16x64_finalize(acc_dw, s_m16, tid);
            scar_dev_dekker_wmma_acc16x64_reset_phase(acc_dw);

            /* 3B-2: acc_dw += dB[16, C] @ Q[C, 64] */
            #pragma unroll 1
            for (int c0 = 0; c0 < C; c0 += 16) {
                float va[2], vb[8];
                int ca0 = c0 + 2 * c_sub;
                va[0] = (s_valid && ca0     < C)
                    ? scar_dev_clamp_f64_to_f32(s_cprod[ca0 + 1] * (double)scar_dev_sanitize(d_grad_wy_out[(size_t)(pc + ca0)     * (size_t)db + (size_t)ch_s]))
                    : 0.0f;
                va[1] = (s_valid && ca0 + 1 < C)
                    ? scar_dev_clamp_f64_to_f32(s_cprod[ca0 + 2] * (double)scar_dev_sanitize(d_grad_wy_out[(size_t)(pc + ca0 + 1) * (size_t)db + (size_t)ch_s]))
                    : 0.0f;
                scar_dev_wy_wmma_load_vb_col8(q_chunk, c0, C, gd_b, gd_b_valid, (size_t)d_key, b_half, vb);
                scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                    s_wm, acc_dw, nullptr, va, vb, nullptr, s_m16, tid
                );
            }
            scar_dev_dekker_wmma_acc16x64_finalize(acc_dw, s_m16, tid);

            if (s_valid) {
                float* dw_row = g_dw + (size_t)gs * (size_t)d_k_head;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint32_t gd = d0 + (uint32_t)(c_sub + u * 8);
                    if (gd < d_k_head) {
                        double dw_v = gam_c_tot * (double)scar_dev_sanitize(dw_row[gd]) + acc_dw.acc8[u];
                        dw_row[gd] = scar_dev_clamp_f64_to_f32(dw_v);
                    }
                }
            }
            __syncthreads();
        }
    }

    /* Phase 4: Exact 64-step suffix sum of s_dlog_gam[1..C] -> d_dbeta_out[pc..pc+C-1, g] */
    if (tid == 0) {
        double suf = 0.0;
        for (int u = C - 1; u >= 0; --u) {
            suf += s_dlog_gam[u + 1];
            float gam_u = 1.0f, inv_gam_u = 1.0f;
            float dgam_dbet_u = scar_dev_wy_gamma_and_deriv_f32(s_bet[u], g, G, enable_gamma_decay, &gam_u, &inv_gam_u, IsMh ? 1 : 0);
            double dg_u = suf * (double)inv_gam_u;
            double db_tot = s_dbet_dir[u] + (double)dgam_dbet_u * dg_u;
            if (atomic_dbeta) {
                scar_dev_atomic_add_sat_f64_to_f32(&d_dbeta_out[(size_t)(pc + u) * (size_t)G + (size_t)g], db_tot);
            } else {
                d_dbeta_out[(size_t)(pc + u) * (size_t)G + (size_t)g] = scar_dev_clamp_f64_to_f32(db_tot);
            }
        }
    }
    __syncthreads();
}

/*
 * Strictly O(1) 2-Level sqrt(N_chunks) Reverse Chunkwise WY Adjoint Kernel:
 *   WyBwdMode = 0: Reg64 fast register-resident path (d_sub <= 64 && d_key <= 64)
 *   WyBwdMode = 1: ChunkTiled16 production path (d_key >= C_max && slots_per_bg >= 8, gridDim.z s-parallel, 0 B stack!)
 *   WyBwdMode = 2: Rare fallback (d_sub > 64 && (d_key < C_max || slots_per_bg < 8))
 */
template <int WyBwdMode, bool IsMh = false>
__global__ void __launch_bounds__(128, 2) scar_wy_bwd_scan_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_k,
    const float* __restrict__ d_v,
    const float* __restrict__ d_beta,
    const float* __restrict__ d_w_init,         /* [B, G, d_sub, d_k_head] */
    const float* __restrict__ d_grad_wy_out,    /* [total_P, d_bus] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] or NULL */
    float* __restrict__ d_dq_out,               /* [total_P, d_key] zeroed before launch */
    float* __restrict__ d_dk_out,               /* [total_P, d_key] zeroed before launch */
    float* __restrict__ d_dv_out,               /* [total_P, d_bus] */
    float* __restrict__ d_dbeta_out,            /* [total_P, G] (zeroed before launch if gridDim.z > 1) */
    float* d_ckpt_arena,                        /* [B * G, slots_per_bg, d_sub * d_k_head] */
    uint32_t slots_per_bg,                      /* >= 8 (macro + local + w_work + dw_work [+ u_ext]) */
    uint32_t B,
    uint32_t L_dense,
    uint32_t G,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t wy_chunk_size,
    int enable_gamma_decay,
    uint32_t max_P_opt = 0u,
    int ckpts_prepopulated = 0
) {
    uint32_t b = blockIdx.x;
    uint32_t g = blockIdx.y;
    if (b >= B || g >= G) return;

    const uint32_t s_beg = (WyBwdMode == 1 && gridDim.z > 1u) ? (blockIdx.z * SCAR_WY_BWD_S_TILE_ROWS) : 0u;
    const uint32_t s_end = (WyBwdMode == 1 && gridDim.z > 1u)
        ? ((s_beg + SCAR_WY_BWD_S_TILE_ROWS < d_sub) ? (s_beg + SCAR_WY_BWD_S_TILE_ROWS) : d_sub)
        : d_sub;
    if (s_beg >= d_sub) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    int32_t p0 = d_pulse_offsets ? d_pulse_offsets[b]      : (int32_t)(b * L_dense);
    int32_t p1 = d_pulse_offsets ? d_pulse_offsets[b + 1u] : (int32_t)((b + 1u) * L_dense);
    if (max_P_opt > 0u && p1 > (int32_t)max_P_opt) p1 = (int32_t)max_P_opt;
    if (p0 < 0 || p1 <= p0) return;
    int32_t L_b = p1 - p0;

    uint32_t db = G * d_sub;
    const uint32_t d_k_head = IsMh ? SCAR_MH_HEAD_DIM : d_key;
    size_t mat_sz  = (size_t)d_sub * (size_t)d_k_head;
    size_t sub_off = (size_t)s_beg * (size_t)d_k_head;
    size_t sub_end = (size_t)s_end * (size_t)d_k_head;
    int C_max = (int)scar_wy_clamp_chunk_size(wy_chunk_size);
    int n_chunks = (int)((L_b + C_max - 1) / C_max);

    const bool use_u_ext = (WyBwdMode == 1) || ((WyBwdMode == 2) && (d_sub > 64u) && (d_k_head >= (uint32_t)C_max) && (slots_per_bg >= SCAR_WY_CKPT_SLOTS_MIN));
    float* bg_base = d_ckpt_arena + ((size_t)b * (size_t)G + (size_t)g) * (size_t)slots_per_bg * mat_sz;
    float* g_dw    = bg_base;
    float* g_w_cur = bg_base + mat_sz;
    float* g_w_c0  = bg_base + 2ULL * mat_sz;
    float* g_u_ext = use_u_ext ? (bg_base + 3ULL * mat_sz) : nullptr;
    uint32_t rsv_slots = use_u_ext ? SCAR_WY_CKPT_RSV_SLOTS : 3u;
    float* g_ckpts = bg_base + (size_t)rsv_slots * mat_sz;
    int avail_ckpt = (slots_per_bg > rsv_slots) ? (int)(slots_per_bg - rsv_slots) : 1;

    /* Single-source O(1) 2-level checkpoint partition (matches scar_wy_fwd_scan_kernel 1:1!) */
    int seg_len = 1, n_macro = 0, k_local = 0;
    scar_wy_ckpt_plan(n_chunks, avail_ckpt, &seg_len, &n_macro, &k_local);

    const bool skip_lvl1_replay = (ckpts_prepopulated != 0) && (WyBwdMode == 1) && (slots_per_bg >= SCAR_WY_CKPT_SLOTS_MIN);
    if (skip_lvl1_replay) {
        for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
            g_dw[idx] = 0.0f;
        }
    } else {
        const float* w_init_bg = d_w_init + (((size_t)b * (size_t)G + (size_t)g) * mat_sz);
        for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
            g_dw[idx] = 0.0f;
            g_w_cur[idx] = scar_dev_sanitize(w_init_bg[idx]);
        }
    }
    __syncthreads();

    /* Strictly O(1) Cooperative SRAM (47.22 KiB < 48 KiB SMEM limit; +0 B for inv_cprod!) */
    __shared__ double s_cprod[65];
    __shared__ double s_dec_end[64];
    __shared__ float  s_Lkq[64][66];    /* Packed L^{-1} (col <= row) + M=kq (col = c + 1) */
    __shared__ float  s_bet[64];
    __shared__ union {
        struct {
            float  u_chunk[64][65];
            float  rhs_warp[4][64];
            float  u_warp[4][64];
            float  dy64[64];
            double dbeta4[4];
            union {
                struct {
                    float v1[512];
                    float v2[512];
                } f;
                struct {
                    double dq[4][64];
                    double dk[4][64];
                } d;
            } buf;
        } reg;
        struct {
            union {
                float dmat[64][66];     /* dL (j < i) + dM (col = c + 1) during chunk bwd */
                float c_tmp[16][64];    /* 16x64 WMMA flush scratch during Level-1/2 forward advance */
            } dm;
            union {
                struct {
                    float  tile[64][17];  /* 4,352 B: 16-col coalesced K / Q strip during Phase 3A dM/dL */
                    double inv_cprod[65]; /*   520 B: precomputed 1/s_cprod (4,872 B <= 7,968 B of wm!) */
                } p3;
                ScarDekkerWmma16x64K16 wm;
            } sc;
            float  m16[16][64];         /* 16x64 U / dU / dR / WMMA flush scratch */
            double dlog_gam[65];
            double dbet_dir[64];
        } cb;
    } s_u;
    static_assert(sizeof(s_u.cb.sc.p3) <= sizeof(s_u.cb.sc.wm), "WY Phase 3A p3 must fit inside wm with +0 B SMEM");

    /* Fast register-resident dW[d_sub, d_key] compiled ONLY in WyBwdMode == 0 (Reg64) */
    constexpr int kRegN = (WyBwdMode == 0) ? 16 : 1;
    float r_w0[kRegN], r_w1[kRegN];
    float r_dw0[kRegN], r_dw1[kRegN];
    if constexpr (WyBwdMode == 0) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            r_w0[r] = 0.0f;
            r_w1[r] = 0.0f;
            r_dw0[r] = 0.0f;
            r_dw1[r] = 0.0f;
        }
    }

    /* Level 1: Save macro-checkpoints at chunk indices m * seg_len (skipped when pre-populated by fwd!) */
    if (!skip_lvl1_replay) {
        #pragma unroll 1
        for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
            if ((c_idx % seg_len) == 0) {
                int m_slot = c_idx / seg_len;
                if (m_slot < n_macro) {
                    float* dst_m = g_ckpts + (size_t)m_slot * mat_sz;
                    for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
                        dst_m[idx] = g_w_cur[idx];
                    }
                    __syncthreads();
                }
            }
            if (c_idx + 1 < n_chunks) {
                int32_t pc = p0 + c_idx * C_max;
                int C = ((pc + C_max) <= p1) ? C_max : (int)(p1 - pc);
                scar_dev_wy_advance_chunk_state<IsMh>(
                    d_k, d_v, d_beta, g_w_cur, pc, C, G, g, d_sub, d_key, s_beg, s_end,
                    enable_gamma_decay, s_Lkq, s_bet, s_cprod, s_dec_end,
                    s_u.cb.sc.wm, s_u.cb.m16, s_u.cb.dm.c_tmp,
                    s_u.reg.rhs_warp, s_u.reg.u_warp, tid
                );
            }
        }
    }

    /* Level 2: Reverse sweep over macro-segments m = n_macro - 1 .. 0 (with strided k_local sub-checkpoints!) */
    #pragma unroll 1
    for (int m_seg = n_macro - 1; m_seg >= 0; --m_seg) {
        int c_start = m_seg * seg_len;
        int c_end = c_start + seg_len;
        if (c_end > n_chunks) c_end = n_chunks;
        int seg_cnt = c_end - c_start;

        /* Cache every sub_stride-th chunk W_c0 inside this segment (sub_stride==1 when k_local >= seg_cnt -> 0 replay!) */
        bool cached_local = (seg_cnt > 1) && (k_local >= 1);
        int sub_stride = cached_local ? ((seg_cnt - 1) / k_local + 1) : seg_cnt;
        if (cached_local) {
            int last_cached_off = ((seg_cnt - 1) / sub_stride) * sub_stride;
            const float* src_m = g_ckpts + (size_t)m_seg * mat_sz;
            for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
                g_w_cur[idx] = src_m[idx];
            }
            __syncthreads();
            #pragma unroll 1
            for (int off = 0; off <= last_cached_off; ++off) {
                if ((off % sub_stride) == 0) {
                    int sub_slot = off / sub_stride;
                    float* dst_loc = g_ckpts + (size_t)(n_macro + sub_slot) * mat_sz;
                    for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
                        dst_loc[idx] = g_w_cur[idx];
                    }
                    __syncthreads();
                }
                if (off < last_cached_off) {
                    int32_t pc = p0 + (c_start + off) * C_max;
                    int C = ((pc + C_max) <= p1) ? C_max : (int)(p1 - pc);
                    scar_dev_wy_advance_chunk_state<IsMh>(
                        d_k, d_v, d_beta, g_w_cur, pc, C, G, g, d_sub, d_key, s_beg, s_end,
                        enable_gamma_decay, s_Lkq, s_bet, s_cprod, s_dec_end,
                        s_u.cb.sc.wm, s_u.cb.m16, s_u.cb.dm.c_tmp,
                        s_u.reg.rhs_warp, s_u.reg.u_warp, tid
                    );
                }
            }
        }

        /* Reverse chunks inside segment: c_idx = c_end - 1 .. c_start */
        #pragma unroll 1
        for (int c_idx = c_end - 1; c_idx >= c_start; --c_idx) {
            const float* w_c0_ptr = g_w_c0;
            if (seg_cnt == 1) {
                w_c0_ptr = g_ckpts + (size_t)m_seg * mat_sz;
            } else if (cached_local) {
                int rel = c_idx - c_start;
                int sub_slot = rel / sub_stride;
                int sub_base = c_start + sub_slot * sub_stride;
                const float* src_sub = g_ckpts + (size_t)(n_macro + sub_slot) * mat_sz;
                if (c_idx == sub_base) {
                    w_c0_ptr = src_sub;
                } else {
                    for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
                        g_w_c0[idx] = src_sub[idx];
                    }
                    __syncthreads();
                    #pragma unroll 1
                    for (int r_c = sub_base; r_c < c_idx; ++r_c) {
                        int32_t pc_r = p0 + r_c * C_max;
                        int C_r = ((pc_r + C_max) <= p1) ? C_max : (int)(p1 - pc_r);
                        scar_dev_wy_advance_chunk_state<IsMh>(
                            d_k, d_v, d_beta, g_w_c0, pc_r, C_r, G, g, d_sub, d_key, s_beg, s_end,
                            enable_gamma_decay, s_Lkq, s_bet, s_cprod, s_dec_end,
                            s_u.cb.sc.wm, s_u.cb.m16, s_u.cb.dm.c_tmp,
                            s_u.reg.rhs_warp, s_u.reg.u_warp, tid
                        );
                    }
                }
            } else {
                const float* src_m = g_ckpts + (size_t)m_seg * mat_sz;
                for (size_t idx = sub_off + (size_t)tid; idx < sub_end; idx += 128ULL) {
                    g_w_c0[idx] = src_m[idx];
                }
                __syncthreads();
                #pragma unroll 1
                for (int r_c = c_start; r_c < c_idx; ++r_c) {
                    int32_t pc_r = p0 + r_c * C_max;
                    int C_r = ((pc_r + C_max) <= p1) ? C_max : (int)(p1 - pc_r);
                    scar_dev_wy_advance_chunk_state<IsMh>(
                        d_k, d_v, d_beta, g_w_c0, pc_r, C_r, G, g, d_sub, d_key, s_beg, s_end,
                        enable_gamma_decay, s_Lkq, s_bet, s_cprod, s_dec_end,
                        s_u.cb.sc.wm, s_u.cb.m16, s_u.cb.dm.c_tmp,
                        s_u.reg.rhs_warp, s_u.reg.u_warp, tid
                    );
                }
            }

            /* Precompute chunk s_Lkq, s_bet, s_cprod, s_dec_end for chunk c_idx [pc .. pc + C) */
            int32_t pc = p0 + c_idx * C_max;
            int C = ((pc + C_max) <= p1) ? C_max : (int)(p1 - pc);

            const double gz_d = (double)((gridDim.z > 0u) ? gridDim.z : 1u);
            const double wy_atomic_cap_g = scar_dev_atomic_grad_cap_f64(
                IsMh ? gz_d : ((double)((G > 0u) ? G : 1u) * gz_d), SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64
            );

            if constexpr (WyBwdMode == 1) {
                const int atomic_dbeta = (gridDim.z > 1u) ? 1 : 0;
                scar_dev_wy_build_and_invert_L_tile<true, IsMh>(
                    d_q, d_k, d_beta, pc, C, G, g, d_key, enable_gamma_decay,
                    s_Lkq, s_bet, s_cprod, s_dec_end, s_u.cb.sc.wm, s_u.cb.m16, tid
                );
                scar_dev_wy_chunk_bwd_exact_tiled16<IsMh>(
                    d_q, d_k, d_v, d_grad_wy_out,
                    w_c0_ptr, g_dw, g_u_ext + sub_off, g_w_cur + sub_off,
                    d_dq_out, d_dk_out, d_dv_out, d_dbeta_out,
                    s_Lkq, s_bet, s_cprod, s_dec_end,
                    s_u.cb.dm.dmat, s_u.cb.sc.p3.tile, s_u.cb.sc.p3.inv_cprod, s_u.cb.sc.wm, s_u.cb.m16,
                    s_u.cb.dlog_gam, s_u.cb.dbet_dir,
                    pc, C, G, g, d_sub, d_key, s_beg, s_end,
                    enable_gamma_decay, wy_atomic_cap_g, atomic_dbeta, tid
                );
            } else {
                scar_dev_wy_build_and_invert_L_tile<false>(
                    nullptr, d_k, d_beta, pc, C, G, g, d_key, enable_gamma_decay,
                    s_Lkq, s_bet, s_cprod, s_dec_end, s_u.cb.sc.wm, s_u.cb.m16, tid
                );
                if constexpr (WyBwdMode == 0) {
                /* Fast Register-Resident Chunk Advance W^{(0)} -> W^{(C)} directly into r_w0/r_w1 (0 global W write!) */
                const uint32_t d0 = (uint32_t)lane;
                const uint32_t d1 = (uint32_t)lane + 32u;
                for (int r = 0; r < 16; ++r) {
                    uint32_t s = (uint32_t)(warp * 16 + r);
                    if (s >= d_sub) break;
                    const float* w0_row = w_c0_ptr + (size_t)s * (size_t)d_key;
                    uint32_t ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                    float w0 = (d0 < d_key) ? scar_dev_sanitize(w0_row[d0]) : 0.0f;
                    float w1 = (d1 < d_key) ? scar_dev_sanitize(w0_row[d1]) : 0.0f;
                    scar_dev_wy_row_chunk_reg64(
                        w0, w1, nullptr, d_k, d_v, nullptr,
                        s_Lkq, s_bet, s_cprod, s_dec_end,
                        s_u.reg.rhs_warp, s_u.reg.u_warp, nullptr, s_u.reg.u_chunk, nullptr,
                        pc, C, db, s, ch, d_sub, d_key, warp, lane, &r_w0[r], &r_w1[r]
                    );
                }
                __syncthreads();

                /* Fused Register-Resident Reverse Adjoint c = C - 1 .. 0 (ONLY 2 __syncthreads()/token, 0 global W/dW!) */
                #pragma unroll 1
                for (int c = C - 1; c >= 0; --c) {
                    int32_t p_abs = pc + c;
                    const float* qc      = d_q + (size_t)p_abs * (size_t)d_key;
                    const float* kc      = d_k + (size_t)p_abs * (size_t)d_key;
                    const float* vc_base = d_v + (size_t)p_abs * (size_t)db;
                    const float* dy_base = d_grad_wy_out + (size_t)p_abs * (size_t)db;
                    float* dv_base       = d_dv_out + (size_t)p_abs * (size_t)db;

                    if ((uint32_t)tid < d_sub) {
                        uint32_t ch_t = scar_wy_bus_channel(db, G, d_sub, g, (uint32_t)tid);
                        s_u.reg.dy64[tid] = scar_dev_sanitize(dy_base[ch_t]);
                    }
                    __syncthreads();

                    float bet_c = s_bet[c];
                    float gam_c = 1.0f, inv_gam = 1.0f;
                    float dgam_dbet = scar_dev_wy_gamma_and_deriv_f32(bet_c, g, G, enable_gamma_decay, &gam_c, &inv_gam);

                    double q0 = (d0 < d_key) ? (double)scar_dev_sanitize(qc[d0]) : 0.0;
                    double q1 = (d1 < d_key) ? (double)scar_dev_sanitize(qc[d1]) : 0.0;
                    double k0 = (d0 < d_key) ? (double)scar_dev_sanitize(kc[d0]) : 0.0;
                    double k1 = (d1 < d_key) ? (double)scar_dev_sanitize(kc[d1]) : 0.0;

                    double dq0 = 0.0, dq1 = 0.0;
                    double dk0 = 0.0, dk1 = 0.0;
                    double dbeta_part = 0.0, dgam_part = 0.0;

                    #pragma unroll 1
                    for (int r = 0; r < 16; ++r) {
                        uint32_t s = (uint32_t)(warp * 16 + r);
                        if (s >= d_sub) break;
                        double dys = (double)s_u.reg.dy64[s];
                        double wp0 = (double)r_w0[r];
                        double wp1 = (double)r_w1[r];

                        dq0 += wp0 * dys;
                        dq1 += wp1 * dys;
                        double dwp0 = (d0 < d_key) ? (double)scar_dev_clamp_f64_to_f32((double)r_dw0[r] + dys * q0) : 0.0;
                        double dwp1 = (d1 < d_key) ? (double)scar_dev_clamp_f64_to_f32((double)r_dw1[r] + dys * q1) : 0.0;

                        double uc_s = (double)s_u.reg.u_chunk[c][s];
                        float wc0_f = (d0 < d_key) ? scar_dev_clamp_f64_to_f32((wp0 - uc_s * k0) * (double)inv_gam) : 0.0f;
                        float wc1_f = (d1 < d_key) ? scar_dev_clamp_f64_to_f32((wp1 - uc_s * k1) * (double)inv_gam) : 0.0f;
                        r_w0[r] = wc0_f;
                        r_w1[r] = wc1_f;
                        double wc0 = (double)wc0_f;
                        double wc1 = (double)wc1_f;

                        double p_d   = scar_warp_reduce_sum_f64(wc0 * k0 + wc1 * k1);
                        double du_d  = scar_warp_reduce_sum_f64(dwp0 * k0 + dwp1 * k1);
                        double dg1_d = scar_warp_reduce_sum_f64(dwp0 * wc0 + dwp1 * wc1);

                        float du_s = scar_dev_clamp_f64_to_f32(du_d);
                        float dp_s = scar_dev_clamp_f64_to_f32(-(double)bet_c * (double)gam_c * (double)du_s);
                        if (lane == 0) {
                            uint32_t ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                            double vcs = (double)scar_dev_sanitize(vc_base[ch]);
                            dv_base[ch] = scar_dev_clamp_f64_to_f32((double)bet_c * (double)du_s);
                            dbeta_part += (double)du_s * (vcs - (double)gam_c * p_d);
                            dgam_part  += dg1_d - (double)bet_c * (double)du_s * p_d;
                        }

                        dk0 += dwp0 * uc_s + wc0 * (double)dp_s;
                        dk1 += dwp1 * uc_s + wc1 * (double)dp_s;
                        r_dw0[r] = (d0 < d_key) ? scar_dev_clamp_f64_to_f32((double)gam_c * dwp0 + (double)dp_s * k0) : 0.0f;
                        r_dw1[r] = (d1 < d_key) ? scar_dev_clamp_f64_to_f32((double)gam_c * dwp1 + (double)dp_s * k1) : 0.0f;
                    }

                    if (d0 < d_key) {
                        s_u.reg.buf.d.dq[warp][d0] = dq0;
                        s_u.reg.buf.d.dk[warp][d0] = dk0;
                    }
                    if (d1 < d_key) {
                        s_u.reg.buf.d.dq[warp][d1] = dq1;
                        s_u.reg.buf.d.dk[warp][d1] = dk1;
                    }
                    if (lane == 0) {
                        s_u.reg.dbeta4[warp] = dbeta_part + (double)dgam_dbet * dgam_part;
                    }
                    __syncthreads();

                    if ((uint32_t)tid < d_key) {
                        double dq_tot = s_u.reg.buf.d.dq[0][tid] + s_u.reg.buf.d.dq[1][tid] + s_u.reg.buf.d.dq[2][tid] + s_u.reg.buf.d.dq[3][tid];
                        double dk_tot = s_u.reg.buf.d.dk[0][tid] + s_u.reg.buf.d.dk[1][tid] + s_u.reg.buf.d.dk[2][tid] + s_u.reg.buf.d.dk[3][tid];
                        double dq_cl = fmin(fmax(dq_tot, -wy_atomic_cap_g), wy_atomic_cap_g);
                        double dk_cl = fmin(fmax(dk_tot, -wy_atomic_cap_g), wy_atomic_cap_g);
                        atomicAdd(&d_dq_out[(size_t)p_abs * (size_t)d_key + (size_t)tid], scar_dev_sanitize((float)dq_cl));
                        atomicAdd(&d_dk_out[(size_t)p_abs * (size_t)d_key + (size_t)tid], scar_dev_sanitize((float)dk_cl));
                    }
                    if (tid == 0) {
                        double db_tot = s_u.reg.dbeta4[0] + s_u.reg.dbeta4[1] + s_u.reg.dbeta4[2] + s_u.reg.dbeta4[3];
                        d_dbeta_out[(size_t)p_abs * (size_t)G + (size_t)g] = scar_dev_clamp_f64_to_f32(db_tot);
                    }
                }
                __syncthreads();
            } else {
                /* Rare fallback only when d_sub > 64 && (d_key < C_max || slots_per_bg < 8) */
                for (size_t idx = (size_t)tid; idx < mat_sz; idx += 128ULL) {
                    g_w_cur[idx] = w_c0_ptr[idx];
                }
                __syncthreads();

                scar_dev_wy_process_chunk_rows_reg64(
                    g_w_cur, nullptr, d_k, d_v, nullptr,
                    s_Lkq, s_bet, s_cprod, s_dec_end,
                    s_u.reg.rhs_warp, s_u.reg.u_warp, nullptr, s_u.reg.u_chunk, g_u_ext,
                    0u, d_sub, pc, C, db, G, g, d_sub, d_key, warp, lane
                );

                /* Step c = C - 1 .. 0 backwards: g_w_cur holds W^{(c+1)}, g_dw holds dW^{(c+1)}! */
                #pragma unroll 1
                for (int c = C - 1; c >= 0; --c) {
                    int32_t p_abs = pc + c;
                    const float* qc      = d_q + (size_t)p_abs * (size_t)d_key;
                    const float* kc      = d_k + (size_t)p_abs * (size_t)d_key;
                    const float* vc_base = d_v + (size_t)p_abs * (size_t)db;
                    const float* dy_base = d_grad_wy_out + (size_t)p_abs * (size_t)db;
                    float* dv_base       = d_dv_out + (size_t)p_abs * (size_t)db;

                    float bet_c = s_bet[c];
                    float gam_c = 1.0f, inv_gam = 1.0f;
                    float dgam_dbet = scar_dev_wy_gamma_and_deriv_f32(bet_c, g, G, enable_gamma_decay, &gam_c, &inv_gam);
                    uint32_t n_s0_tiles     = (d_sub > 0u) ? ((d_sub + 511u) / 512u) : 1u;
                    double wy_atomic_cap_dk = wy_atomic_cap_g / (double)n_s0_tiles;

                    if (d_sub <= 512u) {
                        for (uint32_t s = (uint32_t)tid; s < d_sub; s += 128u) {
                            uint32_t ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                            s_u.reg.buf.f.v1[s] = scar_dev_sanitize(dy_base[ch]);
                        }
                        __syncthreads();
                    }
                    for (uint32_t d = (uint32_t)tid; d < d_key; d += 128u) {
                        float qd = scar_dev_sanitize(qc[d]);
                        double dq_acc_d = 0.0;
                        if (d_sub <= 512u) {
                            for (uint32_t s = 0u; s < d_sub; ++s) {
                                float dys = s_u.reg.buf.f.v1[s];
                                dq_acc_d += (double)scar_dev_sanitize(g_w_cur[(size_t)s * (size_t)d_key + (size_t)d]) * (double)dys;
                                g_dw[(size_t)s * (size_t)d_key + (size_t)d] = scar_dev_clamp_f64_to_f32(
                                    (double)scar_dev_sanitize(g_dw[(size_t)s * (size_t)d_key + (size_t)d]) + (double)dys * (double)qd
                                );
                            }
                        } else {
                            for (uint32_t s = 0u; s < d_sub; ++s) {
                                uint32_t ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                                float dys = scar_dev_sanitize(dy_base[ch]);
                                dq_acc_d += (double)scar_dev_sanitize(g_w_cur[(size_t)s * (size_t)d_key + (size_t)d]) * (double)dys;
                                g_dw[(size_t)s * (size_t)d_key + (size_t)d] = scar_dev_clamp_f64_to_f32(
                                    (double)scar_dev_sanitize(g_dw[(size_t)s * (size_t)d_key + (size_t)d]) + (double)dys * (double)qd
                                );
                            }
                        }
                        double dq_cl = fmin(fmax(dq_acc_d, -wy_atomic_cap_g), wy_atomic_cap_g);
                        atomicAdd(&d_dq_out[(size_t)p_abs * (size_t)d_key + (size_t)d], scar_dev_sanitize((float)dq_cl));
                    }
                    __syncthreads();

                    double dbeta_part = 0.0;
                    double dgam_part  = 0.0;
                    double udp_part   = 0.0;

                    auto recompute_uc_row = [&](uint32_t s_row, uint32_t ch_row) -> float {
                        const float* w0_row = w_c0_ptr + (size_t)s_row * (size_t)d_key;
                        for (int cc = 0; cc <= c; ++cc) {
                            const float* k_cc = d_k + (size_t)(pc + cc) * (size_t)d_key;
                            double w0k_d = 0.0;
                            for (uint32_t d = (uint32_t)lane; d < d_key; d += 32u) {
                                w0k_d += (double)scar_dev_sanitize(w0_row[d]) * (double)scar_dev_sanitize(k_cc[d]);
                            }
                            w0k_d = scar_warp_reduce_sum_f64(w0k_d);
                            if (lane == 0) {
                                double v_cc = (double)scar_dev_sanitize(d_v[(size_t)(pc + cc) * (size_t)db + (size_t)ch_row]);
                                s_u.reg.rhs_warp[warp][cc] = scar_dev_clamp_f64_to_f32(
                                    (double)s_bet[cc] * (v_cc - s_cprod[cc + 1] * w0k_d)
                                );
                            }
                        }
                        __syncwarp(SCAR_FULL_WARP_MASK);
                        float u_loc = 0.0f;
                        if (lane == 0) {
                            double u_acc = 0.0;
                            for (int j = 0; j <= c; ++j) {
                                u_acc += (double)s_Lkq[c][j] * (double)s_u.reg.rhs_warp[warp][j];
                            }
                            u_loc = scar_dev_clamp_f64_to_f32(u_acc);
                        }
                        return __shfl_sync(SCAR_FULL_WARP_MASK, u_loc, 0);
                    };

                    for (uint32_t s = (uint32_t)warp; s < d_sub; s += 4u) {
                        float* w_row  = g_w_cur + (size_t)s * (size_t)d_key;
                        float* dw_row = g_dw + (size_t)s * (size_t)d_key;
                        uint32_t ch   = scar_wy_bus_channel(db, G, d_sub, g, s);

                        float uc_s = 0.0f;
                        if (s < 64u) {
                            uc_s = s_u.reg.u_chunk[c][s];
                        } else if (g_u_ext != nullptr) {
                            uc_s = g_u_ext[(size_t)c * (size_t)d_sub + (size_t)s];
                        } else {
                            uc_s = recompute_uc_row(s, ch);
                        }

                        double p_s_d  = 0.0;
                        double du_s_d = 0.0;
                        double dg1_s  = 0.0;
                        for (uint32_t d = (uint32_t)lane; d < d_key; d += 32u) {
                            double kd = (double)scar_dev_sanitize(kc[d]);
                            float wc_d = scar_dev_clamp_f64_to_f32(((double)scar_dev_sanitize(w_row[d]) - (double)uc_s * kd) * (double)inv_gam);
                            w_row[d] = wc_d;
                            double dwp_d = (double)scar_dev_sanitize(dw_row[d]);
                            p_s_d  += (double)wc_d * kd;
                            du_s_d += dwp_d * kd;
                            dg1_s  += dwp_d * (double)wc_d;
                        }
                        p_s_d  = scar_warp_reduce_sum_f64(p_s_d);
                        du_s_d = scar_warp_reduce_sum_f64(du_s_d);
                        dg1_s  = scar_warp_reduce_sum_f64(dg1_s);

                        float du_s = scar_dev_clamp_f64_to_f32(du_s_d);
                        float dp_s = scar_dev_clamp_f64_to_f32(-(double)bet_c * (double)gam_c * (double)du_s);
                        if (lane == 0) {
                            double vcs = (double)scar_dev_sanitize(vc_base[ch]);
                            dv_base[ch] = scar_dev_clamp_f64_to_f32((double)bet_c * (double)du_s);
                            dbeta_part += (double)du_s * (vcs - (double)gam_c * p_s_d);
                            dgam_part  += dg1_s - (double)bet_c * (double)du_s * p_s_d;
                            udp_part   += (double)uc_s * (double)dp_s;
                            if (s < 512u) {
                                s_u.reg.buf.f.v1[s] = uc_s;
                                s_u.reg.buf.f.v2[s] = dp_s;
                            }
                        }

                        for (uint32_t d = (uint32_t)lane; d < d_key; d += 32u) {
                            double kd = (double)scar_dev_sanitize(kc[d]);
                            dw_row[d] = scar_dev_clamp_f64_to_f32((double)gam_c * (double)scar_dev_sanitize(dw_row[d]) + (double)dp_s * kd);
                        }
                        __syncwarp(SCAR_FULL_WARP_MASK);
                    }
                    __syncthreads();

                    double db_tot = scar_dev_coop128_reduce_sum_f64((lane == 0) ? (dbeta_part + (double)dgam_dbet * dgam_part) : 0.0, warp, lane);
                    if (tid == 0) {
                        d_dbeta_out[(size_t)p_abs * (size_t)G + (size_t)g] = scar_dev_clamp_f64_to_f32(db_tot);
                    }
                    float f_udp = scar_dev_clamp_f64_to_f32(scar_dev_coop128_reduce_sum_f64((lane == 0) ? udp_part : 0.0, warp, lane));

                    #pragma unroll 1
                    for (uint32_t s0 = 0u; s0 < d_sub; s0 += 512u) {
                        uint32_t s_lim = (s0 + 512u <= d_sub) ? 512u : (d_sub - s0);
                        if (s0 >= 512u) {
                            if (g_u_ext != nullptr) {
                                for (uint32_t k = (uint32_t)tid; k < s_lim; k += 128u) {
                                    uint32_t s = s0 + k;
                                    uint32_t ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                                    s_u.reg.buf.f.v1[k] = g_u_ext[(size_t)c * (size_t)d_sub + (size_t)s];
                                    s_u.reg.buf.f.v2[k] = scar_dev_clamp_f64_to_f32(-(double)gam_c * (double)scar_dev_sanitize(dv_base[ch]));
                                }
                            } else {
                                for (uint32_t k = (uint32_t)warp; k < s_lim; k += 4u) {
                                    uint32_t s = s0 + k;
                                    uint32_t ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                                    float uc_k = recompute_uc_row(s, ch);
                                    if (lane == 0) {
                                        s_u.reg.buf.f.v1[k] = uc_k;
                                        s_u.reg.buf.f.v2[k] = scar_dev_clamp_f64_to_f32(-(double)gam_c * (double)scar_dev_sanitize(dv_base[ch]));
                                    }
                                    __syncwarp(SCAR_FULL_WARP_MASK);
                                }
                            }
                            __syncthreads();
                        }

                        for (uint32_t d = (uint32_t)tid; d < d_key; d += 128u) {
                            double dw_prev_u = 0.0;
                            double wc_dp     = 0.0;
                            for (uint32_t k = 0u; k < s_lim; ++k) {
                                uint32_t s = s0 + k;
                                dw_prev_u += (double)scar_dev_sanitize(g_dw[(size_t)s * (size_t)d_key + (size_t)d]) * (double)s_u.reg.buf.f.v1[k];
                                wc_dp     += (double)scar_dev_sanitize(g_w_cur[(size_t)s * (size_t)d_key + (size_t)d]) * (double)s_u.reg.buf.f.v2[k];
                            }
                            double kd = (s0 == 0u) ? (double)scar_dev_sanitize(kc[d]) : 0.0;
                            double dwp_u = (dw_prev_u - (double)f_udp * kd) * (double)inv_gam;
                            double dk_cl = fmin(fmax(dwp_u + wc_dp, -wy_atomic_cap_dk), wy_atomic_cap_dk);
                            atomicAdd(&d_dk_out[(size_t)p_abs * (size_t)d_key + (size_t)d], scar_dev_sanitize((float)dk_cl));
                        }
                        __syncthreads();
                    }
                }
                }
            }
        }
    }
}

__global__ void scar_wy_zero_ragged_qkv_grad_kernel(
    const int32_t* __restrict__ d_pulse_offsets,
    uint32_t B,
    uint32_t d_key,
    uint32_t G,
    float* __restrict__ d_dq_out,
    float* __restrict__ d_dk_out,
    float* __restrict__ d_dbeta_out,
    uint32_t max_P_opt = 0u
) {
    if (d_pulse_offsets == nullptr) return;
    int32_t total_p = d_pulse_offsets[B];
    if (max_P_opt > 0u && total_p > (int32_t)max_P_opt) total_p = (int32_t)max_P_opt;
    if (total_p <= 0) return;
    size_t n = (size_t)total_p * (size_t)d_key;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    size_t tid_g = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    for (size_t i = tid_g; i < n; i += stride) {
        d_dq_out[i] = 0.0f;
        d_dk_out[i] = 0.0f;
    }
    if (d_dbeta_out != nullptr) {
        size_t nb = (size_t)total_p * (size_t)G;
        for (size_t i = tid_g; i < nb; i += stride) {
            d_dbeta_out[i] = 0.0f;
        }
    }
}

int cuda_wy_bwd_scan(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_beta,
    const float* d_w_init,
    const float* d_grad_wy_out,
    const int32_t* d_pulse_offsets,
    float* d_dq_out,
    float* d_dk_out,
    float* d_dv_out,
    float* d_dbeta_out,
    float* d_ckpt_arena,
    uint32_t max_ckpt_slots,
    uint32_t B,
    uint32_t L_dense,
    uint32_t G,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t wy_chunk_size,
    int enable_gamma_decay,
    cudaStream_t stream,
    uint32_t max_P_opt,
    int is_mh,
    int ckpts_prepopulated
) {
    if (B == 0u || G == 0u || d_sub == 0u || d_key == 0u) return 0;
    if (d_pulse_offsets == nullptr && L_dense == 0u) return 0;
    if (B > (uint32_t)INT32_MAX || G > 65535u) return -2;
    if (is_mh != 0 && (uint64_t)G * (uint64_t)SCAR_MH_HEAD_DIM > (uint64_t)d_key) return -2;

    uint32_t d_k_head = scar_core_wy_head_key_dim(d_key, is_mh);
    uint32_t slots_per_bg = (max_ckpt_slots >= SCAR_WY_CKPT_SLOTS_MIN) ? max_ckpt_slots : scar_wy_default_ckpt_slots(d_k_head, is_mh);
    size_t bg_slots = (size_t)B * (size_t)G;
    if (bg_slots > (SIZE_MAX / sizeof(float)) / (size_t)slots_per_bg ||
        (bg_slots * (size_t)slots_per_bg) > (SIZE_MAX / sizeof(float)) / (size_t)d_sub / (size_t)d_k_head) {
        return -2;
    }
    size_t need_bytes = bg_slots * (size_t)slots_per_bg * (size_t)d_sub * (size_t)d_k_head * sizeof(float);

    /* Route all configs via WyBwdMode == 1 (exact chunkwise algebraic adjoint from W^(0), zero gamma^{-C} state unwind!) */
    uint32_t C_eff_u = scar_wy_effective_bwd_chunk_size(wy_chunk_size, d_k_head);
    int wy_mode = (d_k_head >= C_eff_u && slots_per_bg >= SCAR_WY_CKPT_SLOTS_MIN) ? 1 : 2;
    uint32_t gz = 1u;
    if (wy_mode == 1 && d_sub > SCAR_WY_BWD_S_TILE_ROWS) {
        uint32_t s_tiles = ((d_sub - 1u) >> SCAR_WY_BWD_S_TILE_SHIFT) + 1u;
        if (s_tiles <= 65535u) gz = s_tiles;
    }

    if (d_pulse_offsets == nullptr) {
        if ((size_t)B > (SIZE_MAX / sizeof(float)) / (size_t)L_dense / (size_t)d_key) return -2;
        if (gz > 1u && (size_t)B > (SIZE_MAX / sizeof(float)) / (size_t)L_dense / (size_t)G) return -2;
        size_t zero_bytes = (size_t)B * (size_t)L_dense * (size_t)d_key * sizeof(float);
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_dq_out, 0, zero_bytes, stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_dk_out, 0, zero_bytes, stream));
        if (gz > 1u) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_dbeta_out, 0, (size_t)B * (size_t)L_dense * (size_t)G * sizeof(float), stream));
        }
    } else {
        scar_wy_zero_ragged_qkv_grad_kernel<<<256u, 256u, 0, stream>>>(
            d_pulse_offsets, B, d_key, G, d_dq_out, d_dk_out, (gz > 1u) ? d_dbeta_out : nullptr, max_P_opt
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }

    float* tmp_ckpt = nullptr;
    float* arena_use = d_ckpt_arena;
    int eff_prepop = (ckpts_prepopulated != 0 && wy_mode == 1 && d_ckpt_arena != nullptr && max_ckpt_slots >= SCAR_WY_CKPT_SLOTS_MIN) ? 1 : 0;
    if (arena_use == nullptr || max_ckpt_slots < SCAR_WY_CKPT_SLOTS_MIN) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_ckpt, need_bytes, stream));
        arena_use = tmp_ckpt;
        eff_prepop = 0;
    }

    dim3 grid(B, G, gz);
    if (is_mh != 0) {
        scar_wy_bwd_scan_kernel<1, true><<<grid, 128, 0, stream>>>(
            d_q, d_k, d_v, d_beta, d_w_init, d_grad_wy_out, d_pulse_offsets,
            d_dq_out, d_dk_out, d_dv_out, d_dbeta_out,
            arena_use, slots_per_bg,
            B, L_dense, G, d_sub, d_key, C_eff_u, enable_gamma_decay, max_P_opt, eff_prepop
        );
    } else if (wy_mode == 1) {
        scar_wy_bwd_scan_kernel<1, false><<<grid, 128, 0, stream>>>(
            d_q, d_k, d_v, d_beta, d_w_init, d_grad_wy_out, d_pulse_offsets,
            d_dq_out, d_dk_out, d_dv_out, d_dbeta_out,
            arena_use, slots_per_bg,
            B, L_dense, G, d_sub, d_key, C_eff_u, enable_gamma_decay, max_P_opt, eff_prepop
        );
    } else {
        scar_wy_bwd_scan_kernel<2, false><<<grid, 128, 0, stream>>>(
            d_q, d_k, d_v, d_beta, d_w_init, d_grad_wy_out, d_pulse_offsets,
            d_dq_out, d_dk_out, d_dv_out, d_dbeta_out,
            arena_use, slots_per_bg,
            B, L_dense, G, d_sub, d_key, C_eff_u, enable_gamma_decay, max_P_opt, 0
        );
    }
    cudaError_t err = cudaGetLastError();
    if (tmp_ckpt) {
        cudaError_t ferr = scar_cuda_free_async(tmp_ckpt, stream);
        if (err == cudaSuccess) err = ferr;
    }
    if (err != cudaSuccess) return -((int)err);
    return 0;
}

/* ============================================================================
 * 3. USCARv2 Device Mirror, Zero-Sync O(1) Query, Online RRR Minting & Mmap Sync
 * ============================================================================ */

int scar_cuda_uscar_mirror_init(
    ScarCudaUscarMirror* m,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t num_buckets,
    uint32_t max_leaf_cap,
    uint16_t max_rank,
    const ScarMmapView* init_mmap
) {
    if (m == nullptr) return -1;
    memset(m, 0, sizeof(*m));

    int has_init_mmap = 0;
    UScarHeaderV2 hdr;
    memset(&hdr, 0, sizeof(hdr));
    const uint8_t* base = nullptr;
    if (init_mmap != nullptr) {
        if (init_mmap->base_ptr == nullptr ||
            uscar_v2_verify_full_bytes((const uint8_t*)init_mmap->base_ptr, init_mmap->byte_len) != 0) {
            return -4;
        }
        base = (const uint8_t*)init_mmap->base_ptr;
        memcpy(&hdr, base, sizeof(hdr));
        d_world = hdr.d_world;
        d_bus = hdr.d_bus;
        num_buckets = hdr.num_buckets;
        max_leaf_cap = hdr.max_leaf_cap;
        max_rank = hdr.max_rank;
        m->top_m_buckets = hdr.top_m_buckets;
        m->biorth_lambda = hdr.biorth_lambda;
        has_init_mmap = 1;
    }

    if (d_world < 8u || (d_world & 7u) != 0u || d_bus == 0u ||
        num_buckets == 0u || max_leaf_cap == 0u || max_leaf_cap > 64u || max_rank == 0u) {
        return has_init_mmap ? -4 : -1;
    }
    uint64_t max_carts64 = (uint64_t)num_buckets * (uint64_t)max_leaf_cap;
    if (max_carts64 == 0ULL || max_carts64 > (uint64_t)UINT32_MAX) {
        return has_init_mmap ? -4 : -1;
    }

    m->d_world = d_world;
    m->d_bus = d_bus;
    m->num_buckets = num_buckets;
    m->max_leaf_cap = max_leaf_cap;
    m->max_rank = max_rank;
    if (m->top_m_buckets == 0u) m->top_m_buckets = (uint16_t)((num_buckets >= SCAR_USCAR_TOP_M_MAX) ? SCAR_USCAR_TOP_M_MAX : 1u);
    if (!scar_isfinite_f32(m->biorth_lambda) || m->biorth_lambda <= 0.0f) m->biorth_lambda = SCAR_BIORTH_LAMBDA_DEFAULT_F32;

    size_t max_carts = (size_t)max_carts64;
    size_t ng8 = (size_t)(d_world >> 3);

    /* Check products before computing slab offsets to prevent size_t wrap */
    if ((uint64_t)d_world > (uint64_t)(SIZE_MAX / sizeof(float)) ||
        (uint64_t)max_rank > (uint64_t)(SIZE_MAX / sizeof(float)) / (uint64_t)d_world ||
        (uint64_t)d_bus > (uint64_t)(SIZE_MAX / sizeof(float)) / (uint64_t)max_rank) {
        return has_init_mmap ? -4 : -1;
    }
    size_t per_cart_p = (size_t)d_world * sizeof(float);
    size_t per_cart_a = (size_t)max_rank * (size_t)d_world * sizeof(float);
    size_t per_cart_b = (size_t)d_bus * (size_t)max_rank * sizeof(float);
    if (max_carts > (SIZE_MAX - 4096ULL) / per_cart_p ||
        max_carts > (SIZE_MAX - 4096ULL) / per_cart_a ||
        max_carts > (SIZE_MAX - 4096ULL) / per_cart_b) {
        return has_init_mmap ? -4 : -1;
    }

    if (max_carts > (SIZE_MAX - 4096ULL) / sizeof(uint64_t)) {
        return has_init_mmap ? -4 : -1;
    }
    ScarCudaArenaBuilder ab;
    size_t o_cnts  = ab.push_bytes(ab.mul_sz((size_t)num_buckets, sizeof(uint32_t)));
    size_t o_ce8   = ab.push_bytes(ab.mul_sz((size_t)num_buckets, ng8));
    size_t o_poles = ab.push_bytes(ab.mul_sz(max_carts, per_cart_p));
    size_t o_duals = ab.push_bytes(ab.mul_sz(max_carts, per_cart_p));
    size_t o_gains = ab.push_bytes(ab.mul_sz(max_carts, sizeof(float)));
    size_t o_kaps  = ab.push_bytes(ab.mul_sz(max_carts, sizeof(float)));
    size_t o_flags = ab.push_bytes(ab.mul_sz(max_carts, sizeof(uint32_t)));
    size_t o_reff  = ab.push_bytes(ab.mul_sz(max_carts, sizeof(uint16_t)));
    size_t o_chash = ab.push_bytes(ab.mul_sz(max_carts, sizeof(uint64_t)));
    size_t o_dhash = ab.push_bytes(ab.mul_sz(max_carts, sizeof(uint64_t)));
    size_t o_ca    = ab.push_bytes(ab.mul_sz(max_carts, per_cart_a));
    size_t o_cb    = ab.push_bytes(ab.mul_sz(max_carts, per_cart_b));
    size_t o_mint  = ab.push_bytes(sizeof(uint32_t));
    if (ab.ovf) {
        return has_init_mmap ? -4 : -1;
    }
    size_t off = ab.off;

    uint8_t* d_slab = nullptr;
    SCAR_CUDA_CHECK(cudaMalloc((void**)&d_slab, off));
    cudaError_t ce = cudaMemset(d_slab, 0, off);
    if (ce != cudaSuccess) {
        cudaFree(d_slab);
        return -((int)ce);
    }

    m->d_bucket_counts       = (uint32_t*)(void*)(d_slab + o_cnts);
    m->d_bucket_centroids_e8 = (uint8_t*)(d_slab + o_ce8);
    m->d_bucket_poles        = (float*)(void*)(d_slab + o_poles);
    m->d_bucket_dual_poles   = (float*)(void*)(d_slab + o_duals);
    m->d_bucket_self_gain    = (float*)(void*)(d_slab + o_gains);
    m->d_bucket_kappa        = (float*)(void*)(d_slab + o_kaps);
    m->d_bucket_flags        = (uint32_t*)(void*)(d_slab + o_flags);
    m->d_bucket_r_eff        = (uint16_t*)(void*)(d_slab + o_reff);
    m->d_bucket_cart_hash    = (uint64_t*)(void*)(d_slab + o_chash);
    m->d_bucket_doc_hash     = (uint64_t*)(void*)(d_slab + o_dhash);
    m->d_cart_a              = (float*)(void*)(d_slab + o_ca);
    m->d_cart_b              = (float*)(void*)(d_slab + o_cb);
    m->d_total_minted        = (uint32_t*)(void*)(d_slab + o_mint);
    m->vram_bytes            = off;

    /* Populate deterministic Gosset E8 bucket centroids (or copy full state from init_mmap!) */
    uint8_t* h_ce8 = (uint8_t*)calloc((size_t)num_buckets, ng8);
    if (h_ce8 == nullptr) {
        scar_cuda_uscar_mirror_free(m);
        return -1;
    }

    if (has_init_mmap) {
        uint32_t* h_cnts  = (uint32_t*)calloc(num_buckets, sizeof(uint32_t));
        float*    h_poles = (float*)calloc(max_carts * d_world, sizeof(float));
        float*    h_duals = (float*)calloc(max_carts * d_world, sizeof(float));
        float*    h_gains = (float*)calloc(max_carts, sizeof(float));
        float*    h_kaps  = (float*)calloc(max_carts, sizeof(float));
        uint32_t* h_flags = (uint32_t*)calloc(max_carts, sizeof(uint32_t));
        uint16_t* h_reff  = (uint16_t*)calloc(max_carts, sizeof(uint16_t));
        uint64_t* h_chash = (uint64_t*)calloc(max_carts, sizeof(uint64_t));
        uint64_t* h_dhash = (uint64_t*)calloc(max_carts, sizeof(uint64_t));
        float*    h_ca    = (float*)calloc(max_carts * max_rank * d_world, sizeof(float));
        float*    h_cb    = (float*)calloc(max_carts * d_bus * max_rank, sizeof(float));

        auto free_init_host = [&]() {
            free(h_cnts); free(h_poles); free(h_duals); free(h_gains);
            free(h_kaps); free(h_flags); free(h_reff);
            free(h_chash); free(h_dhash);
            free(h_ca); free(h_cb);
            free(h_ce8);
        };

        if (!h_cnts || !h_poles || !h_duals || !h_gains || !h_kaps || !h_flags || !h_reff || !h_chash || !h_dhash || !h_ca || !h_cb) {
            free_init_host();
            scar_cuda_uscar_mirror_free(m);
            return -1;
        }

        for (uint32_t b = 0; b < num_buckets; ++b) {
            UScarBucketDirEntry dbkt;
            memcpy(&dbkt, base + (size_t)hdr.dir_offset + (size_t)b * sizeof(UScarBucketDirEntry), sizeof(dbkt));
            uint32_t lc = dbkt.leaf_count;
            h_cnts[b] = lc;
            memcpy(h_ce8 + (size_t)b * ng8, base + dbkt.centroid_e8_off, ng8);
            const uint8_t* poles_blk = base + (size_t)dbkt.poles_block_off;
            const uint8_t* duals_blk = base + (size_t)dbkt.dual_poles_off;
            const uint8_t* sg_raw    = base + (size_t)dbkt.self_gain_off;
            const uint8_t* smids_raw = sg_raw + (size_t)max_leaf_cap * sizeof(float);

            for (uint32_t s = 0; s < lc; ++s) {
                uint32_t mid = scar_ld_u32(smids_raw + (size_t)s * sizeof(uint32_t));
                if (mid < hdr.num_cartridges) {
                    UScarCartridgeMeta mc;
                    memcpy(&mc, base + (size_t)hdr.meta_offset + (size_t)mid * sizeof(UScarCartridgeMeta), sizeof(mc));
                    size_t slot_g = (size_t)b * max_leaf_cap + s;
                    uint16_t re = mc.r_eff;
                    int slot_active = ((mc.flags & USCAR_FLAG_WIPED_0X00) == 0u && re > 0u) ? 1 : 0;
                    h_kaps[slot_g]  = slot_active ? mc.horizon_kappa : 0.0f;
                    h_flags[slot_g] = mc.flags;
                    h_reff[slot_g]  = slot_active ? re : 0u;
                    h_chash[slot_g] = mc.cartridge_hash;
                    if (slot_active) {
                        memcpy(h_poles + slot_g * d_world, poles_blk + (size_t)s * (size_t)d_world * sizeof(float), (size_t)d_world * sizeof(float));
                        memcpy(h_duals + slot_g * d_world, duals_blk + (size_t)s * (size_t)d_world * sizeof(float), (size_t)d_world * sizeof(float));
                        h_gains[slot_g] = scar_ld_f32(sg_raw + (size_t)s * sizeof(float));
                        h_dhash[slot_g] = mc.doc_hash;
                        memcpy(h_ca + slot_g * max_rank * d_world, base + mc.a_off, (size_t)re * d_world * sizeof(float));
                        const uint8_t* b_src_raw = base + (size_t)mc.b_off;
                        for (uint32_t c = 0; c < d_bus; ++c) {
                            memcpy(h_cb + (slot_g * d_bus + c) * max_rank,
                                   b_src_raw + ((size_t)c * (size_t)mc.r_eff) * sizeof(float),
                                   (size_t)re * sizeof(float));
                        }
                    }
                }
            }
        }
        uint32_t init_mint = hdr.num_cartridges;
        cudaError_t cpy_err = cudaSuccess;
        if ((cpy_err = cudaMemcpy(m->d_bucket_counts,       h_cnts,     num_buckets * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_centroids_e8, h_ce8,      num_buckets * ng8, cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_poles,        h_poles,    max_carts * d_world * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_dual_poles,   h_duals,    max_carts * d_world * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_self_gain,    h_gains,    max_carts * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_kappa,        h_kaps,     max_carts * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_flags,        h_flags,    max_carts * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_r_eff,        h_reff,     max_carts * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_cart_hash,    h_chash,    max_carts * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_bucket_doc_hash,     h_dhash,    max_carts * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_cart_a,              h_ca,       max_carts * max_rank * d_world * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_cart_b,              h_cb,       max_carts * d_bus * max_rank * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (cpy_err = cudaMemcpy(m->d_total_minted,        &init_mint, sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess) {
            free_init_host();
            scar_cuda_uscar_mirror_free(m);
            return -((int)cpy_err);
        }
        free_init_host();
    } else {
        /* Build deterministic Gosset E8 bucket centroids via single-source uscar_v2_build_bucket_centroids_e8! */
        if (uscar_v2_build_bucket_centroids_e8(num_buckets, d_world, h_ce8) != 0) {
            free(h_ce8);
            scar_cuda_uscar_mirror_free(m);
            return -1;
        }
        cudaError_t cpy_err = cudaMemcpy(m->d_bucket_centroids_e8, h_ce8, num_buckets * ng8, cudaMemcpyHostToDevice);
        free(h_ce8);
        if (cpy_err != cudaSuccess) {
            scar_cuda_uscar_mirror_free(m);
            return -((int)cpy_err);
        }
    }

    cudaError_t se = cudaStreamSynchronize(0);
    if (se != cudaSuccess) {
        scar_cuda_uscar_mirror_free(m);
        return -((int)se);
    }

    return 0;
}

void scar_cuda_uscar_mirror_free(ScarCudaUscarMirror* m) {
    if (m == nullptr) return;
    if (m->d_bucket_counts != nullptr) {
        cudaFree(m->d_bucket_counts);
    }
    memset(m, 0, sizeof(*m));
}

int scar_cuda_uscar_sync_to_mmap(
    const ScarCudaUscarMirror* m,
    ScarMmapView* dst_mmap,
    cudaStream_t stream
) {
    if (m == nullptr || dst_mmap == nullptr || dst_mmap->base_ptr == nullptr || !dst_mmap->writable ||
        ((uintptr_t)dst_mmap->base_ptr & 7u) != 0u ||
        dst_mmap->byte_len < sizeof(UScarHeaderV2)) {
        return -1;
    }
    if (m->d_world < 8u || (m->d_world & 7u) != 0u || m->d_bus == 0u ||
        m->num_buckets == 0u || m->max_leaf_cap == 0u || m->max_leaf_cap > 64u || m->max_rank == 0u ||
        !scar_isfinite_f32(m->biorth_lambda)) {
        return -1;
    }

    uint8_t* base = (uint8_t*)dst_mmap->base_ptr;
    size_t byte_len = dst_mmap->byte_len;
    if (uscar_v2_verify_full_bytes(base, byte_len) != 0) {
        return -1;
    }
    UScarHeaderV2 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if ((uint32_t)hdr.d_world != m->d_world || (uint32_t)hdr.d_bus != m->d_bus ||
        hdr.num_buckets != m->num_buckets || hdr.max_leaf_cap != m->max_leaf_cap ||
        hdr.max_rank < m->max_rank) {
        return -1;
    }

    uint32_t dw = m->d_world;
    uint32_t db = m->d_bus;
    uint32_t nb = m->num_buckets;
    uint32_t cap = m->max_leaf_cap;
    uint16_t mr = m->max_rank;
    uint64_t max_carts64 = (uint64_t)nb * (uint64_t)cap;
    size_t max_carts = (size_t)max_carts64;
    size_t ng8 = (size_t)(dw >> 3);

    UScarBucketDirEntry* dir = (UScarBucketDirEntry*)(void*)(base + hdr.dir_offset);
    UScarCartridgeMeta* metas = (UScarCartridgeMeta*)(void*)(base + hdr.meta_offset);

    size_t poles_len = (size_t)cap * (size_t)dw * sizeof(float);
    size_t chol_len  = (size_t)cap * (size_t)cap * sizeof(float);
    size_t gain_len  = SCAR_ALIGN64((size_t)cap * (sizeof(float) + sizeof(uint32_t)));
    size_t pole_len  = SCAR_ALIGN64((size_t)dw * sizeof(float));
    size_t a_len     = SCAR_ALIGN64((size_t)hdr.max_rank * (size_t)dw * sizeof(float));
    size_t b_len     = SCAR_ALIGN64((size_t)db * (size_t)hdr.max_rank * sizeof(float));

    SCAR_CUDA_CHECK(cudaStreamSynchronize(stream));

    uint32_t* h_cnts  = (uint32_t*)malloc(nb * sizeof(uint32_t));
    uint8_t*  h_ce8   = (uint8_t*)malloc((size_t)nb * ng8);
    float*    h_poles = (float*)malloc(max_carts * dw * sizeof(float));
    float*    h_kaps  = (float*)malloc(max_carts * sizeof(float));
    uint32_t* h_flags = (uint32_t*)malloc(max_carts * sizeof(uint32_t));
    uint16_t* h_reff  = (uint16_t*)malloc(max_carts * sizeof(uint16_t));
    uint64_t* h_chash = (uint64_t*)calloc(max_carts, sizeof(uint64_t));
    uint64_t* h_dhash = (uint64_t*)calloc(max_carts, sizeof(uint64_t));
    float*    h_ca    = (float*)malloc(max_carts * mr * dw * sizeof(float));
    float*    h_cb    = (float*)malloc(max_carts * db * mr * sizeof(float));

    auto free_sync_host = [&]() {
        free(h_cnts); free(h_ce8); free(h_poles);
        free(h_kaps); free(h_flags); free(h_reff);
        free(h_chash); free(h_dhash);
        free(h_ca); free(h_cb);
    };

    if (!h_cnts || !h_ce8 || !h_poles || !h_kaps || !h_flags || !h_reff || !h_chash || !h_dhash || !h_ca || !h_cb) {
        free_sync_host();
        return -1;
    }

    /* Bucket duals/gains are NOT copied from VRAM: they are recomputed below from the active poles actually written */
    cudaError_t cpy_err = cudaSuccess;
    if ((cpy_err = cudaMemcpy(h_cnts,  m->d_bucket_counts,       nb * sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess ||
        (cpy_err = cudaMemcpy(h_ce8,   m->d_bucket_centroids_e8, (size_t)nb * ng8, cudaMemcpyDeviceToHost)) != cudaSuccess ||
        (cpy_err = cudaMemcpy(h_poles, m->d_bucket_poles,        max_carts * dw * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess ||
        (cpy_err = cudaMemcpy(h_kaps,  m->d_bucket_kappa,        max_carts * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess ||
        (cpy_err = cudaMemcpy(h_flags, m->d_bucket_flags,        max_carts * sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess ||
        (cpy_err = cudaMemcpy(h_reff,  m->d_bucket_r_eff,        max_carts * sizeof(uint16_t), cudaMemcpyDeviceToHost)) != cudaSuccess ||
        (m->d_bucket_cart_hash && (cpy_err = cudaMemcpy(h_chash, m->d_bucket_cart_hash, max_carts * sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess) ||
        (m->d_bucket_doc_hash  && (cpy_err = cudaMemcpy(h_dhash, m->d_bucket_doc_hash,  max_carts * sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess) ||
        (cpy_err = cudaMemcpy(h_ca,    m->d_cart_a,              max_carts * mr * dw * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess ||
        (cpy_err = cudaMemcpy(h_cb,    m->d_cart_b,              max_carts * db * mr * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) {
        free_sync_host();
        return -((int)cpy_err);
    }

    /* GDPR tombstones: a cartridge_hash that is wiped (USCAR_FLAG_WIPED_0X00) in the destination file AND has no
     * active entry there (e.g. an external uscar_v2_wipe_gdpr_0x00 while this mirror was resident) must NEVER be
     * resurrected from stale VRAM copies. A hash with an active destination entry (legitimate wipe -> re-mint) is
     * NOT a tombstone. Collect both sets BEFORE any metadata is overwritten. */
    size_t n_dst = (size_t)hdr.num_cartridges; /* validated <= max_carts above */
    size_t n_tomb = 0u, n_live = 0u;
    uint64_t* tomb = (uint64_t*)malloc((n_dst > 0u ? n_dst : 1u) * sizeof(uint64_t));
    uint64_t* live = (uint64_t*)malloc((n_dst > 0u ? n_dst : 1u) * sizeof(uint64_t));
    uint8_t*  bkt_touched = (uint8_t*)calloc((size_t)nb, sizeof(uint8_t));
    if (tomb == nullptr || live == nullptr || bkt_touched == nullptr) {
        free(tomb); free(live); free(bkt_touched);
        free_sync_host();
        return -1;
    }
    for (size_t cid = 0u; cid < n_dst; ++cid) {
        uint64_t hc = metas[cid].cartridge_hash;
        if (hc == 0ULL) continue;
        if ((metas[cid].flags & USCAR_FLAG_WIPED_0X00) != 0u) tomb[n_tomb++] = hc;
        else live[n_live++] = hc;
    }
    auto cmp_u64 = [](const void* a, const void* b) -> int {
        uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
        return (x < y) ? -1 : ((x > y) ? 1 : 0);
    };
    qsort(tomb, n_tomb, sizeof(uint64_t), cmp_u64);
    qsort(live, n_live, sizeof(uint64_t), cmp_u64);
    auto sorted_has = [](const uint64_t* arr, size_t n, uint64_t h) -> bool {
        size_t lo = 0u, hi = n;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (arr[mid] < h) lo = mid + 1u; else hi = mid;
        }
        return lo < n && arr[lo] == h;
    };
    auto is_tombstoned = [&](uint64_t h) -> bool {
        return h != 0ULL && sorted_has(tomb, n_tomb, h) && !sorted_has(live, n_live, h);
    };
    int any_tomb = 0;

    uint32_t meta_cursor = 0u;
    for (uint32_t b = 0; b < nb; ++b) {
        uint32_t lc = (h_cnts[b] <= cap) ? h_cnts[b] : cap;
        dir[b].leaf_count = lc;
        uint32_t act = 0u;

        memcpy(base + dir[b].centroid_e8_off, h_ce8 + (size_t)b * ng8, ng8);
        float* b_poles_dst = (float*)(void*)(base + dir[b].poles_block_off);
        float* b_duals_dst = (float*)(void*)(base + dir[b].dual_poles_off);
        float* b_chol_dst  = (float*)(void*)(base + dir[b].cholesky_l_off);
        float* sg_dst      = (float*)(void*)(base + dir[b].self_gain_off);
        uint32_t* sm_dst   = (uint32_t*)(void*)(sg_dst + cap);

        memset(b_poles_dst, 0, poles_len);
        memset(b_duals_dst, 0, poles_len);
        memset(b_chol_dst,  0, chol_len);
        memset(sg_dst,      0, gain_len);

        for (uint32_t s = 0; s < lc && meta_cursor < (uint32_t)max_carts; ++s) {
            size_t slot_g = (size_t)b * cap + s;
            uint32_t mid = meta_cursor++;
            sm_dst[s] = mid;
            UScarCartridgeMeta* mc = &metas[mid];
            uint16_t re = (h_reff[slot_g] <= mr) ? h_reff[slot_g] : mr;
            uint32_t flg = h_flags[slot_g] | USCAR_FLAG_E8_POLE;
            int was_wiped_flag = ((flg & USCAR_FLAG_WIPED_0X00) != 0u) ? 1 : 0;
            int wiped = (was_wiped_flag || re == 0u) ? 1 : 0;

            uint64_t chash = h_chash[slot_g];
            int tomb_hit = (!wiped && is_tombstoned(chash)) ? 1 : 0;
            if (tomb_hit) {
                wiped = 1;
                any_tomb = 1;
                bkt_touched[b] = 1u;
                /* Propagate the tombstone into the host mirror image (keeping cartridge_hash as tombstone!) */
                h_flags[slot_g] |= USCAR_FLAG_WIPED_0X00;
                h_reff[slot_g]  = 0u;
                h_kaps[slot_g]  = 0.0f;
                h_dhash[slot_g] = 0ULL;
            }
            if (!wiped && chash == 0ULL) {
                chash = scar_splitmix64(0x5553434152ULL ^ (uint64_t)slot_g);
                if (chash == 0ULL) chash = 1ULL;
            }
            uint64_t dhash = (!wiped && h_dhash[slot_g] != 0ULL) ? h_dhash[slot_g] : (!wiped ? scar_splitmix64(chash) : 0ULL);

            /* Preserve the tombstone hash on wiped slots across repeated syncs (matching C99 uscar_v2_wipe_gdpr_0x00) */
            mc->cartridge_hash = wiped ? ((was_wiped_flag || tomb_hit) ? chash : 0ULL) : chash;
            mc->doc_hash       = wiped ? 0ULL : dhash;
            mc->bucket_id      = b;
            mc->local_slot     = (uint16_t)s;
            mc->r_eff          = wiped ? 0u : re;
            mc->flags          = wiped ? (flg | USCAR_FLAG_WIPED_0X00) : flg;
            mc->horizon_kappa  = wiped ? 0.0f : scar_sanitize_f32(h_kaps[slot_g]);

            float* p_dst = (float*)(void*)(base + mc->pole_off);
            float* a_dst = (float*)(void*)(base + mc->a_off);
            float* b_dst = (float*)(void*)(base + mc->b_off);
            memset(p_dst, 0, pole_len);
            memset(a_dst, 0, a_len);
            memset(b_dst, 0, b_len);

            if (!wiped) {
                ++act;
                for (uint32_t w = 0u; w < dw; ++w) {
                    float pv = scar_sanitize_f32(h_poles[slot_g * dw + w]);
                    p_dst[w] = pv;
                    b_poles_dst[(size_t)s * dw + w] = pv;
                }
                for (size_t idx = 0u; idx < (size_t)re * (size_t)dw; ++idx) {
                    a_dst[idx] = scar_sanitize_f32(h_ca[slot_g * mr * dw + idx]);
                }
                for (uint32_t c = 0; c < db; ++c) {
                    for (uint16_t rk = 0u; rk < re; ++rk) {
                        b_dst[(size_t)c * re + rk] = scar_sanitize_f32(h_cb[(slot_g * db + c) * mr + rk]);
                    }
                }
                mc->slot_crc32 = uscar_v2_compute_slot_crc(base, mc, dw, db);
            } else {
                mc->slot_crc32 = 0u;
            }
        }

        /* Reconstruct exact Cholesky factor L_b, cached dual poles P_tilde_b = (L L^T)^{-1} P_b and self_gain_b
         * via single-source uscar_v2_refresh_bucket_duals (update hdr.num_cartridges first so all minted mids are in-range). */
        hdr.num_cartridges = meta_cursor;
        uscar_v2_refresh_bucket_duals(base, &hdr, &dir[b]);
        dir[b].active_count = act;
    }

    /* Zero all trailing metadata slots & payload slabs [meta_cursor .. max_carts - 1] (preserving pre-assigned offsets!) */
    for (size_t mid = (size_t)meta_cursor; mid < max_carts; ++mid) {
        UScarCartridgeMeta* mc = &metas[mid];
        uint64_t p_off = mc->pole_off;
        uint64_t a_off = mc->a_off;
        uint64_t b_off = mc->b_off;
        memset(base + p_off, 0, pole_len);
        memset(base + a_off, 0, a_len);
        memset(base + b_off, 0, b_len);
        memset(mc, 0, sizeof(*mc));
        mc->pole_off = p_off;
        mc->a_off    = a_off;
        mc->b_off    = b_off;
    }

    hdr.num_cartridges = meta_cursor;
    scar_seal_header64_crc32(base, dst_mmap->byte_len, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    /* File is now fully consistent. Propagate any GDPR tombstone into VRAM (sync boundary, not a hot path):
     * zero A/B of tombstoned slots and re-upload the recomputed bucket poles/duals/gains + per-slot metadata. */
    cudaError_t up_err = cudaSuccess;
    if (any_tomb) {
        for (uint32_t b = 0u; b < nb && up_err == cudaSuccess; ++b) {
            if (!bkt_touched[b]) continue;
            size_t boff = (size_t)b * cap;
            const float* bp_src = (const float*)(const void*)(base + dir[b].poles_block_off);
            const float* bd_src = (const float*)(const void*)(base + dir[b].dual_poles_off);
            const float* bg_src = (const float*)(const void*)(base + dir[b].self_gain_off);
            if ((up_err = cudaMemcpyAsync(m->d_bucket_poles + boff * dw, bp_src, (size_t)cap * dw * sizeof(float), cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
                (up_err = cudaMemcpyAsync(m->d_bucket_dual_poles + boff * dw, bd_src, (size_t)cap * dw * sizeof(float), cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
                (up_err = cudaMemcpyAsync(m->d_bucket_self_gain + boff, bg_src, (size_t)cap * sizeof(float), cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
                break;
            }
            for (uint32_t s = 0u; s < cap && up_err == cudaSuccess; ++s) {
                size_t slot_g = boff + s;
                if ((h_flags[slot_g] & USCAR_FLAG_WIPED_0X00) == 0u) continue;
                if ((up_err = cudaMemsetAsync(m->d_cart_a + slot_g * mr * dw, 0, (size_t)mr * dw * sizeof(float), stream)) != cudaSuccess ||
                    (up_err = cudaMemsetAsync(m->d_cart_b + slot_g * db * mr, 0, (size_t)db * mr * sizeof(float), stream)) != cudaSuccess) {
                    break;
                }
            }
        }
        if (up_err == cudaSuccess) {
            if ((up_err = cudaMemcpyAsync(m->d_bucket_flags, h_flags, max_carts * sizeof(uint32_t), cudaMemcpyHostToDevice, stream)) == cudaSuccess &&
                (up_err = cudaMemcpyAsync(m->d_bucket_r_eff, h_reff, max_carts * sizeof(uint16_t), cudaMemcpyHostToDevice, stream)) == cudaSuccess &&
                (up_err = cudaMemcpyAsync(m->d_bucket_kappa, h_kaps, max_carts * sizeof(float), cudaMemcpyHostToDevice, stream)) == cudaSuccess) {
                if (m->d_bucket_cart_hash) up_err = cudaMemcpyAsync(m->d_bucket_cart_hash, h_chash, max_carts * sizeof(uint64_t), cudaMemcpyHostToDevice, stream);
                if (up_err == cudaSuccess && m->d_bucket_doc_hash) up_err = cudaMemcpyAsync(m->d_bucket_doc_hash, h_dhash, max_carts * sizeof(uint64_t), cudaMemcpyHostToDevice, stream);
            }
        }
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (up_err == cudaSuccess) up_err = sync_err;
    }

    free(tomb);
    free(live);
    free(bkt_touched);
    free_sync_host();
    return (up_err == cudaSuccess) ? 0 : -((int)up_err);
}

/* Level-2 USCARv2 O(1) Leaf Evaluation Kernel (uses CACHED dual poles, 0 Gram/Cholesky per query!) */
__global__ void scar_uscar_eval_top_buckets_kernel(
    const float* __restrict__ d_h_world,            /* [N_p_max, d_world] */
    const uint32_t* __restrict__ d_N_p_ptr,         /* [1] or NULL */
    const int32_t* __restrict__ d_top_buckets,      /* [N_p_max, 2] */
    const uint32_t* __restrict__ d_bucket_counts,   /* [num_buckets] */
    const float* __restrict__ d_bucket_poles,       /* [num_buckets, cap, d_world] */
    const float* __restrict__ d_bucket_duals,       /* [num_buckets, cap, d_world] */
    const float* __restrict__ d_bucket_gains,       /* [num_buckets, cap] */
    const float* __restrict__ d_bucket_kappa,       /* [num_buckets, cap] */
    const uint32_t* __restrict__ d_bucket_flags,    /* [num_buckets, cap] */
    const uint16_t* __restrict__ d_bucket_reff,     /* [num_buckets, cap] */
    const float* __restrict__ d_cart_a,             /* [max_carts, max_rank, d_world] */
    const float* __restrict__ d_cart_b,             /* [max_carts, d_bus, max_rank] */
    const uint32_t* __restrict__ d_total_minted,    /* [1] */
    float* __restrict__ d_out_bus_delta,            /* [N_p_max, d_bus] */
    int N_p_max,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t cap,
    uint16_t max_rank,
    uint32_t top_m,
    const uint32_t* __restrict__ d_gate_nonzero = nullptr,
    uint32_t* __restrict__ d_uscar_hits = nullptr
) {
    int n = (int)blockIdx.x;
    int n_act = scar_dev_clamp_active_rows(N_p_max, d_N_p_ptr);
    if (n >= n_act) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    float* out_row = d_out_bus_delta + (size_t)n * (size_t)d_bus;
    for (uint32_t c = (uint32_t)tid; c < d_bus; c += 128u) {
        out_row[c] = 0.0f;
    }
    if ((d_gate_nonzero != nullptr && d_gate_nonzero[0] == 0u) ||
        (d_total_minted != nullptr && d_total_minted[0] == 0u)) {
        return;
    }
    __syncthreads();

    __shared__ float s_zp[128]; /* supports max_rank <= 128 */
    __shared__ float s_gate;

    const float* hw = d_h_world + (size_t)n * (size_t)d_world;
    double n2 = 0.0;
    for (uint32_t c = (uint32_t)tid; c < d_world; c += 128u) {
        float v = scar_dev_sanitize(hw[c]);
        n2 += (double)v * (double)v;
    }
    double tot_n2 = scar_dev_coop128_reduce_sum_f64(n2, warp, lane);
    double inv_hw = scar_unit_inv_norm_f64(tot_n2);
    if (inv_hw == 0.0) return;

    uint32_t m_lim = (top_m > SCAR_USCAR_TOP_M_MAX) ? SCAR_USCAR_TOP_M_MAX : top_m;
    int pulse_matched = 0;
    #pragma unroll 1
    for (uint32_t mi = 0u; mi < m_lim; ++mi) {
        int b_id = d_top_buckets[n * 2 + (int)mi];
        if (b_id < 0) continue;
        uint32_t lc = d_bucket_counts[b_id];
        if (lc > cap) lc = cap;

        #pragma unroll 1
        for (uint32_t s = 0u; s < lc; ++s) {
            size_t slot_g = (size_t)b_id * (size_t)cap + (size_t)s;
            float sg = scar_dev_sanitize(d_bucket_gains[slot_g]);
            uint32_t flg = d_bucket_flags[slot_g];
            uint16_t re = d_bucket_reff[slot_g];
            if (sg <= 0.0f || (flg & USCAR_FLAG_WIPED_0X00) != 0u || re == 0u) continue;
            if (re > max_rank) re = max_rank;

            const float* p_row = d_bucket_poles + slot_g * (size_t)d_world;
            double rc_d = 0.0, pn2 = 0.0;
            for (uint32_t w = (uint32_t)tid; w < d_world; w += 128u) {
                double hu = (double)scar_dev_sanitize(hw[w]) * inv_hw;
                double pv = (double)scar_dev_sanitize(p_row[w]);
                rc_d += hu * pv;
                pn2  += pv * pv;
            }
            double rc_tot  = scar_dev_coop128_reduce_sum_f64(rc_d, warp, lane);
            double pn2_tot = scar_dev_coop128_reduce_sum_f64(pn2, warp, lane);
            float raw_cos  = scar_dev_safe_cos_from_dots_f64(rc_tot, pn2_tot);
            float cap_res  = scar_c1_cap_resonance(raw_cos, scar_dev_sanitize(d_bucket_kappa[slot_g]));
            /* CTA-uniform NaN-safe cone gate: skip d_bucket_duals HBM read & reduction on out-of-cone slots! */
            if (!(cap_res > 0.0f)) continue;

            const float* d_row = d_bucket_duals + slot_g * (size_t)d_world;
            double dc_d = 0.0;
            for (uint32_t w = (uint32_t)tid; w < d_world; w += 128u) {
                double hu = (double)scar_dev_sanitize(hw[w]) * inv_hw;
                dc_d += hu * (double)scar_dev_sanitize(d_row[w]);
            }
            double dc_tot = scar_dev_coop128_reduce_sum_f64(dc_d, warp, lane);
            if (tid == 0) {
                double dual_coord = dc_tot / (double)sg;
                float cl_dual = scar_core_biorth_clamp_dual_f32(scar_dev_clamp_f64_to_f32(dual_coord));
                s_gate = cap_res * cl_dual;
            }
            __syncthreads();

            float gate = s_gate;
            if (!(gate > 0.0f)) continue;
            pulse_matched = 1;

            const float* a_mat = d_cart_a + slot_g * (size_t)max_rank * (size_t)d_world;
            const float* b_mat = d_cart_b + slot_g * (size_t)d_bus * (size_t)max_rank;

            #pragma unroll 1
            for (uint32_t r0 = 0u; r0 < (uint32_t)re; r0 += 128u) {
                uint16_t r_cnt = ((uint32_t)re - r0 > 128u) ? 128u : (uint16_t)((uint32_t)re - r0);
                #pragma unroll 1
                for (uint16_t rk = 0u; rk < r_cnt; ++rk) {
                    uint32_t r = r0 + (uint32_t)rk;
                    double pr = 0.0;
                    const float* ar = a_mat + (size_t)r * (size_t)d_world;
                    for (uint32_t w = (uint32_t)tid; w < d_world; w += 128u) {
                        pr += (double)scar_dev_sanitize(ar[w]) * ((double)scar_dev_sanitize(hw[w]) * inv_hw);
                    }
                    double pr_tot = scar_dev_coop128_reduce_sum_f64(pr, warp, lane);
                    if (tid == 0) s_zp[rk] = scar_dev_clamp_f64_to_f32((double)gate * pr_tot);
                    __syncthreads();
                }

                for (uint32_t c = (uint32_t)tid; c < d_bus; c += 128u) {
                    const float* bc = b_mat + (size_t)c * (size_t)max_rank + (size_t)r0;
                    double inj = (double)scar_dev_sanitize(out_row[c]);
                    for (uint16_t rk = 0u; rk < r_cnt; ++rk) {
                        inj += (double)scar_dev_sanitize(bc[rk]) * (double)s_zp[rk];
                    }
                    out_row[c] = scar_dev_clamp_f64_to_f32(inj);
                }
                __syncthreads();
            }
        }
    }
    if (tid == 0 && pulse_matched != 0 && d_uscar_hits != nullptr) {
        atomicAdd(d_uscar_hits, 1u);
    }
}

int cuda_uscar_query_o1(
    const ScarCudaUscarMirror* m,
    const float* d_h_world,
    const uint32_t* d_N_p_ptr,
    int N_p_max,
    float* d_out_bus_delta,
    cudaStream_t stream,
    int32_t* d_top_bkts_scratch,
    const uint32_t* d_gate_nonzero,
    uint32_t* d_uscar_hits
) {
    if (N_p_max <= 0) return 0;
    if (m == nullptr || m->num_buckets == 0u) {
        return 0;
    }

    int32_t* tmp_bkts = nullptr;
    int32_t* top_bkts = d_top_bkts_scratch;
    if (top_bkts == nullptr) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_bkts, (size_t)N_p_max * 2ULL * sizeof(int32_t), stream));
        top_bkts = tmp_bkts;
    }

    int rc = cuda_uscar_route_e8_top_buckets(
        d_h_world, d_N_p_ptr, m->d_bucket_centroids_e8, m->d_bucket_counts,
        m->max_leaf_cap, 0, top_bkts,
        N_p_max, m->d_world, m->num_buckets, m->top_m_buckets, stream, 0u,
        m->d_total_minted, d_gate_nonzero
    );
    if (rc != 0) {
        if (tmp_bkts) scar_cuda_free_async(tmp_bkts, stream);
        return rc;
    }

    scar_uscar_eval_top_buckets_kernel<<<N_p_max, 128, 0, stream>>>(
        d_h_world, d_N_p_ptr, top_bkts,
        m->d_bucket_counts, m->d_bucket_poles, m->d_bucket_dual_poles,
        m->d_bucket_self_gain, m->d_bucket_kappa, m->d_bucket_flags, m->d_bucket_r_eff,
        m->d_cart_a, m->d_cart_b, m->d_total_minted,
        d_out_bus_delta, N_p_max, m->d_world, m->d_bus,
        m->max_leaf_cap, m->max_rank, m->top_m_buckets,
        d_gate_nonzero, d_uscar_hits
    );
    cudaError_t err = cudaGetLastError();
    if (tmp_bkts) {
        cudaError_t ferr = scar_cuda_free_async(tmp_bkts, stream);
        if (err == cudaSuccess) err = ferr;
    }
    if (err != cudaSuccess) return -((int)err);
    return 0;
}

/* ============================================================================
 * 4. Full Associative SCache O(1) Bus + Connected Tri-Compass + Online RRR Drain
 * ============================================================================ */

__global__ void scar_bus_concat_hf_hw_kernel(
    const float* __restrict__ d_hf,
    const float* __restrict__ d_hw,
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_x_qkv_out,
    uint32_t max_P,
    uint32_t df,
    uint32_t dw
) {
    uint32_t p = blockIdx.x;
    if (p >= max_P) return;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    uint32_t in_qkv = df + dw;
    float* dst = d_x_qkv_out + (size_t)p * (size_t)in_qkv;
    if (p >= n_p) {
        for (uint32_t c = threadIdx.x; c < in_qkv; c += 128u) dst[c] = 0.0f;
        return;
    }
    const float* sf = d_hf + (size_t)p * (size_t)df;
    const float* sw = d_hw + (size_t)p * (size_t)dw;
    for (uint32_t c = threadIdx.x; c < in_qkv; c += 128u) {
        dst[c] = (c < df) ? sf[c] : sw[c - df];
    }
}

/* M5.14b Per-head 64-dim unit_2e normalization for Stage-0 Multi-Head WY (1 warp per head, 0 SMEM, 0 barriers) */
__global__ void scar_mh_head_unit_norm_qk_kernel(
    const float* __restrict__ d_q_in,       /* [max_P, dk] */
    const float* __restrict__ d_k_in,       /* [max_P, dk] */
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_q_mh_out,         /* [max_P, dk] */
    float* __restrict__ d_k_mh_out,         /* [max_P, dk] */
    uint32_t max_P,
    uint32_t G,
    uint32_t dk
) {
    uint32_t p = blockIdx.x;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    if (p >= n_p || p >= max_P || (uint64_t)G * (uint64_t)SCAR_MH_HEAD_DIM != (uint64_t)dk) return;
    int tid  = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* qp = d_q_in + (size_t)p * dk;
    const float* kp = d_k_in + (size_t)p * dk;
    float* q_dst = d_q_mh_out + (size_t)p * dk;
    float* k_dst = d_k_mh_out + (size_t)p * dk;

    for (uint32_t h = (uint32_t)warp; h < G; h += 4u) {
        uint32_t off = h * SCAR_MH_HEAD_DIM;
        uint32_t i0 = off + (uint32_t)lane;
        uint32_t i1 = i0 + 32u;
        float q0 = qp[i0], q1 = qp[i1];
        scar_dev_warp_unit64_f32(q0, q1);
        q_dst[i0] = q0;
        q_dst[i1] = q1;

        float k0 = kp[i0], k1 = kp[i1];
        scar_dev_warp_unit64_f32(k0, k1);
        k_dst[i0] = k0;
        k_dst[i1] = k1;
    }
}

/* M5.14b Exact per-head unit_2e pullback (in-place on d_dq, d_dk) strictly between cuda_wy_bwd_scan and Ring/Biorth bwd! */
__global__ void scar_mh_head_unit_norm_qk_bwd_inplace_kernel(
    const float* __restrict__ d_q_in,       /* [max_P, dk] pre-head-norm global q */
    const float* __restrict__ d_k_in,       /* [max_P, dk] pre-head-norm global k */
    const float* __restrict__ d_q_mh,       /* [max_P, dk] post-head-norm q_mh */
    const float* __restrict__ d_k_mh,       /* [max_P, dk] post-head-norm k_mh */
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_dq_inout,         /* [max_P, dk] */
    float* __restrict__ d_dk_inout,         /* [max_P, dk] */
    uint32_t max_P,
    uint32_t G,
    uint32_t dk
) {
    uint32_t p = blockIdx.x;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    if (p >= n_p || p >= max_P || (uint64_t)G * (uint64_t)SCAR_MH_HEAD_DIM != (uint64_t)dk) return;
    int tid  = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* qp   = d_q_in + (size_t)p * dk;
    const float* kp   = d_k_in + (size_t)p * dk;
    const float* qmhp = d_q_mh + (size_t)p * dk;
    const float* kmhp = d_k_mh + (size_t)p * dk;
    float* dqp = d_dq_inout + (size_t)p * dk;
    float* dkp = d_dk_inout + (size_t)p * dk;

    for (uint32_t h = (uint32_t)warp; h < G; h += 4u) {
        uint32_t off = h * SCAR_MH_HEAD_DIM;
        uint32_t i0 = off + (uint32_t)lane;
        uint32_t i1 = i0 + 32u;

        float gq0 = dqp[i0], gq1 = dqp[i1];
        scar_dev_warp_unit64_bwd_f32(qp[i0], qp[i1], qmhp[i0], qmhp[i1], gq0, gq1);
        dqp[i0] = gq0;
        dqp[i1] = gq1;

        float gk0 = dkp[i0], gk1 = dkp[i1];
        scar_dev_warp_unit64_bwd_f32(kp[i0], kp[i1], kmhp[i0], kmhp[i1], gk0, gk1);
        dkp[i0] = gk0;
        dkp[i1] = gk1;
    }
}

/* M5.14b Interleaved Pure-MH-WY inner stage QKV preparation (per-head unit_2e Q/K, global sat V, beta) */
__global__ void scar_scache_mh_inner_prep_qkv_fwd_kernel(
    const float* __restrict__ d_y_qkv,          /* [max_P, out_qkv] */
    const float* __restrict__ d_pulse_surprise, /* [max_P] */
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_q_out,                /* [max_P, dk] */
    float* __restrict__ d_k_out,                /* [max_P, dk] */
    float* __restrict__ d_v_out,                /* [max_P, db] */
    float* __restrict__ d_beta_out,             /* [max_P, G] */
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G
) {
    uint32_t p = blockIdx.x;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    if (p >= n_p || p >= max_P || (uint64_t)G * (uint64_t)SCAR_MH_HEAD_DIM != (uint64_t)dk ||
        2ULL * (uint64_t)dk + (uint64_t)db + (uint64_t)G > (uint64_t)out_qkv) return;

    int tid  = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* yrow = d_y_qkv + (size_t)p * out_qkv;
    float* qp = d_q_out + (size_t)p * dk;
    float* kp = d_k_out + (size_t)p * dk;
    float* vp = d_v_out + (size_t)p * db;
    float* bp = d_beta_out + (size_t)p * G;

    for (uint32_t h = (uint32_t)warp; h < G; h += 4u) {
        uint32_t off = h * SCAR_MH_HEAD_DIM;
        uint32_t i0 = off + (uint32_t)lane;
        uint32_t i1 = i0 + 32u;
        float q0 = yrow[i0], q1 = yrow[i1];
        scar_dev_warp_unit64_f32(q0, q1);
        qp[i0] = q0;
        qp[i1] = q1;

        float k0 = yrow[dk + i0], k1 = yrow[dk + i1];
        scar_dev_warp_unit64_f32(k0, k1);
        kp[i0] = k0;
        kp[i1] = k1;
    }

    const float* v_raw = yrow + 2u * dk;
    double vn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        float vv = scar_dev_sanitize(v_raw[d]);
        vn2 += (double)vv * (double)vv;
    }
    double vsat = scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(vn2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        vp[d] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(v_raw[d]) * vsat);
    }

    float surp = scar_dev_sanitize(d_pulse_surprise[p]);
    const float* b_raw = yrow + 2u * dk + db;
    for (uint32_t g = (uint32_t)tid; g < G; g += 128u) {
        bp[g] = scar_core_wy_beta_f32(surp, b_raw[g]);
    }
}

/* M5.14b Interleaved Pure-MH-WY inner stage residual injection: pbus += 0.5 * sat(wy_out) */
__global__ void scar_scache_mh_inner_bus_inject_fwd_kernel(
    const float* __restrict__ d_wy_out,     /* [max_P, db] */
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_pbus_inout,       /* [max_P, db] */
    uint32_t max_P,
    uint32_t db
) {
    uint32_t p = blockIdx.x;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    if (p >= n_p || p >= max_P || db == 0u) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* wy_p = d_wy_out + (size_t)p * db;
    float* bus_p      = d_pbus_inout + (size_t)p * db;
    double n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        double v = (double)scar_dev_sanitize(wy_p[d]);
        n2 += v * v;
    }
    double sat = scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(n2, warp, lane));
    double sc  = (double)SCAR_MH_STAGE_RES_SCALE_F32 * sat;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        double bv = (double)scar_dev_sanitize(bus_p[d]) + sc * (double)scar_dev_sanitize(wy_p[d]);
        bus_p[d] = scar_dev_clamp_f64_to_f32(bv);
    }
}

/* M5.14b Reversible O(1) inner stage un-injection (pbus -= 0.5 * sat(wy_out)) + exact sat pullback -> d_g_wy_out */
__global__ void scar_scache_mh_inner_bus_uninject_and_sat_bwd_kernel(
    const float* __restrict__ d_wy_out,     /* [max_P, db] */
    const float* __restrict__ d_g_pbus,     /* [max_P, db] */
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_pbus_inout,       /* [max_P, db] */
    float* __restrict__ d_g_wy_out,         /* [max_P, db] */
    uint32_t max_P,
    uint32_t db
) {
    uint32_t p = blockIdx.x;
    if (p >= max_P || db == 0u) return;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    float* gwy_p = d_g_wy_out + (size_t)p * db;
    if (p >= n_p) {
        for (uint32_t d = (uint32_t)tid; d < db; d += 128u) gwy_p[d] = 0.0f;
        return;
    }

    const float* wy_p = d_wy_out + (size_t)p * db;
    const float* gp_p = d_g_pbus + (size_t)p * db;
    float* bus_p      = d_pbus_inout ? (d_pbus_inout + (size_t)p * db) : nullptr;

    double n2 = 0.0;
    double dot_gx = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        double wv = (double)scar_dev_sanitize(wy_p[d]);
        double gv = (double)scar_dev_sanitize(gp_p[d]);
        n2     += wv * wv;
        dot_gx += gv * wv;
    }
    double sat = scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(n2, warp, lane));
    double dg_tot = scar_dev_coop128_reduce_sum_f64(dot_gx, warp, lane);
    double res_sc = (double)SCAR_MH_STAGE_RES_SCALE_F32;
    double dot_gy_u = res_sc * sat * dg_tot; /* <(0.5 * g_pbus), (sat * wy)> */

    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        double wv = (double)scar_dev_sanitize(wy_p[d]);
        double u_d = wv * sat;
        if (bus_p != nullptr) {
            bus_p[d] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(bus_p[d]) - res_sc * u_d);
        }
        float gy_d = scar_dev_clamp_f64_to_f32(res_sc * (double)scar_dev_sanitize(gp_p[d]));
        gwy_p[d] = scar_dev_unit_proj_grad_f32(gy_d, scar_dev_clamp_f64_to_f32(u_d), dot_gy_u, sat);
    }
}

/* M5.14b Exact analytical pullback of inner-stage QKV prep (per-head unit_2e Q/K, sat V, beta) -> d_dy_qkv_out */
__global__ void scar_scache_mh_inner_prep_qkv_bwd_kernel(
    const float* __restrict__ d_y_qkv,          /* [max_P, out_qkv] */
    const float* __restrict__ d_pulse_surprise, /* [max_P] */
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_k,              /* [max_P, dk] */
    const float* __restrict__ d_v,              /* [max_P, db] */
    const float* __restrict__ d_dq,             /* [max_P, dk] */
    const float* __restrict__ d_dk,             /* [max_P, dk] */
    const float* __restrict__ d_dv,             /* [max_P, db] */
    const float* __restrict__ d_dbeta,          /* [max_P, G] */
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_dy_qkv_out,           /* [max_P, out_qkv] */
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G
) {
    uint32_t p = blockIdx.x;
    if (p >= max_P || (uint64_t)G * (uint64_t)SCAR_MH_HEAD_DIM != (uint64_t)dk ||
        2ULL * (uint64_t)dk + (uint64_t)db + (uint64_t)G > (uint64_t)out_qkv) return;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    int tid  = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    float* dy_row = d_dy_qkv_out + (size_t)p * out_qkv;
    if (p >= n_p) {
        for (uint32_t c = (uint32_t)tid; c < out_qkv; c += 128u) dy_row[c] = 0.0f;
        return;
    }

    const float* yrow = d_y_qkv + (size_t)p * out_qkv;
    const float* qp   = d_q + (size_t)p * dk;
    const float* kp   = d_k + (size_t)p * dk;
    const float* vp   = d_v + (size_t)p * db;
    const float* dqp  = d_dq + (size_t)p * dk;
    const float* dkp  = d_dk + (size_t)p * dk;
    const float* dvp  = d_dv + (size_t)p * db;

    for (uint32_t h = (uint32_t)warp; h < G; h += 4u) {
        uint32_t off = h * SCAR_MH_HEAD_DIM;
        uint32_t i0 = off + (uint32_t)lane;
        uint32_t i1 = i0 + 32u;

        float gq0 = dqp[i0], gq1 = dqp[i1];
        scar_dev_warp_unit64_bwd_f32(yrow[i0], yrow[i1], qp[i0], qp[i1], gq0, gq1);
        dy_row[i0] = gq0;
        dy_row[i1] = gq1;

        float gk0 = dkp[i0], gk1 = dkp[i1];
        scar_dev_warp_unit64_bwd_f32(yrow[dk + i0], yrow[dk + i1], kp[i0], kp[i1], gk0, gk1);
        dy_row[dk + i0] = gk0;
        dy_row[dk + i1] = gk1;
    }

    const float* v_raw = yrow + 2u * dk;
    double vn2 = 0.0, dot_dv = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        float vv = scar_dev_sanitize(v_raw[d]);
        vn2    += (double)vv * (double)vv;
        dot_dv += (double)scar_dev_sanitize(dvp[d]) * (double)scar_dev_sanitize(vp[d]);
    }
    double d_vsat = scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(vn2, warp, lane));
    double d_dv_s = scar_dev_coop128_reduce_sum_f64(dot_dv, warp, lane);
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        dy_row[2u * dk + d] = scar_dev_unit_proj_grad_f32(dvp[d], vp[d], d_dv_s, d_vsat);
    }

    double surp_d = (double)scar_core_clamp_unit_f32(d_pulse_surprise[p]);
    const float* b_raw = yrow + 2u * dk + db;
    const float* dbp   = d_dbeta + (size_t)p * G;
    for (uint32_t g = (uint32_t)tid; g < G; g += 128u) {
        double br_d = (double)scar_dev_sanitize(b_raw[g]);
        double d1   = 1.0 + br_d * br_d;
        double dsig = 0.5 / (d1 * sqrt(d1));
        double gb   = (double)scar_dev_sanitize(dbp[g]) * surp_d * (double)SCAR_WY_BETA_SPAN_F32 * dsig;
        dy_row[2u * dk + db + g] = scar_dev_clamp_f64_to_f32(gb);
    }
    for (uint32_t c = 2u * dk + db + G + (uint32_t)tid; c < out_qkv; c += 128u) {
        dy_row[c] = 0.0f;
    }
}

/* Optional Planar SO(2) Relativistic Proper-Time Phase Rotation (+1.0f fwd, -1.0f exact O(1) inverse/pullback) */
__global__ void scar_proper_time_so2_rotate_pulses_kernel(
    float* __restrict__ d_pulse_hf,
    float* __restrict__ d_grad_pulse_hf,
    const float* __restrict__ d_prop_t_pulse,
    const uint32_t* __restrict__ d_T_pulsos,
    uint32_t max_P,
    uint32_t df,
    float sign_dir
) {
    uint32_t p = blockIdx.x;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    if (p >= n_p || p >= max_P || df < SCAR_PROPER_TIME_BLOCK_DIM || !d_prop_t_pulse) return;

    float prop_t = scar_core_clamp_proper_time_f32(d_prop_t_pulse[p]) * sign_dir;
    if (d_pulse_hf) {
        scar_dev_proper_time_so2_rotate_block64_f32(
            d_pulse_hf + (size_t)p * (size_t)df, df, prop_t, threadIdx.x, 128u);
    }
    if (d_grad_pulse_hf) {
        scar_dev_proper_time_so2_rotate_block64_f32(
            d_grad_pulse_hf + (size_t)p * (size_t)df, df, prop_t, threadIdx.x, 128u);
    }
}

int cuda_proper_time_so2_rotate_pulses(
    float* d_pulse_hf,
    float* d_grad_pulse_hf,
    const float* d_prop_t_pulse,
    const uint32_t* d_T_pulsos,
    uint32_t max_P,
    uint32_t d_form,
    float sign_dir,
    cudaStream_t stream
) {
    if (max_P == 0u || d_form < SCAR_PROPER_TIME_BLOCK_DIM || !d_prop_t_pulse || (!d_pulse_hf && !d_grad_pulse_hf)) return 0;
    scar_proper_time_so2_rotate_pulses_kernel<<<max_P, 128u, 0, stream>>>(
        d_pulse_hf, d_grad_pulse_hf, d_prop_t_pulse, d_T_pulsos, max_P, d_form, sign_dir
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* M5.13 Massively Parallel Pulse Prep (Stage 3A: Q, K_clean, V, beta across all max_P CTAs!) */
__global__ void scar_bus_prep_qkv_parallel_kernel(
    const float* __restrict__ d_y_qkv,          /* [max_P, out_qkv] */
    const float* __restrict__ d_pulse_surprise, /* [max_P] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_behrens_scharf, /* [16, dk] or NULL */
    float* __restrict__ d_q_out,                /* [max_P, dk] */
    float* d_k_clean_save,                      /* [max_P, dk] */
    float* __restrict__ d_v_out,                /* [max_P, db] */
    float* __restrict__ d_beta_out,             /* [max_P, G] */
    uint32_t B,
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G
) {
    uint32_t p = blockIdx.x;
    uint32_t b = scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p);
    if (p >= max_P || b >= B || d_q_out == nullptr || d_k_clean_save == nullptr) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* u_tilde = d_behrens_scharf;
    const float* u_jam   = d_behrens_scharf ? (d_behrens_scharf + (size_t)SCAR_BEHRENS_RANK * (size_t)dk) : nullptr;
    const float* yrow    = d_y_qkv + (size_t)p * (size_t)out_qkv;
    float* qp            = d_q_out + (size_t)p * (size_t)dk;
    float* kc_save       = d_k_clean_save + (size_t)p * (size_t)dk;
    float* vp            = d_v_out + (size_t)p * (size_t)db;
    float* bp            = d_beta_out + (size_t)p * (size_t)G;

    /* 1. qp = behrens_scharf_clean(unit_2e(yrow[0..dk])) */
    double qn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        float v = scar_dev_sanitize(yrow[d]);
        qp[d] = v;
        qn2 += (double)v * (double)v;
    }
    double inv_q = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(qn2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) qp[d] = (float)((double)qp[d] * inv_q);
    __syncthreads();
    if (d_behrens_scharf != nullptr) {
        scar_dev_behrens_scharf_clean128_inplace(qp, u_tilde, u_jam, dk, tid, warp, lane);
    }

    /* 2. k_clean = behrens_scharf_clean(unit_2e(yrow[dk..2*dk])) */
    double kn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        float v = scar_dev_sanitize(yrow[dk + d]);
        kc_save[d] = v;
        kn2 += (double)v * (double)v;
    }
    double inv_k = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(kn2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) kc_save[d] = (float)((double)kc_save[d] * inv_k);
    __syncthreads();
    if (d_behrens_scharf != nullptr) {
        scar_dev_behrens_scharf_clean128_inplace(kc_save, u_tilde, u_jam, dk, tid, warp, lane);
    }

    /* 3. Zero-preserving saturation on V + surprise-gated beta */
    const float* v_raw = yrow + 2u * dk;
    double vn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        float vv = scar_dev_sanitize(v_raw[d]);
        vn2 += (double)vv * (double)vv;
    }
    float v_sat = (float)scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(vn2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        vp[d] = scar_dev_sanitize(v_raw[d]) * v_sat;
    }
    float surp = scar_dev_sanitize(d_pulse_surprise[p]);
    const float* b_raw = yrow + 2u * dk + db;
    for (uint32_t g = (uint32_t)tid; g < G; g += 128u) {
        bp[g] = scar_core_wy_beta_f32(surp, b_raw[g]);
    }
}

/* M5.13 Massively Parallel 1-Hop Key Binding (Stage 3B: runs across all max_P CTAs before causal state update!) */
__global__ void scar_bus_prep_1hop_bind_kernel(
    const float* __restrict__ d_k_clean_save,   /* [max_P, dk] */
    const float* __restrict__ d_k_prev,         /* [B, dk] pre-update */
    const uint8_t* __restrict__ d_has_prev_key, /* [B] pre-update */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* __restrict__ d_k_out,                /* [max_P, dk] */
    uint32_t B,
    uint32_t max_P,
    uint32_t dk
) {
    uint32_t p = blockIdx.x;
    uint32_t b = scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p);
    if (p >= max_P || b >= B || d_k_out == nullptr || d_k_clean_save == nullptr) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    int32_t p0 = d_pulse_offsets[b];
    const float* kc = d_k_clean_save + (size_t)p * (size_t)dk;
    float* kp       = d_k_out + (size_t)p * (size_t)dk;
    bool use_prev_pulse = ((int32_t)p > p0 && p > 0u);
    int has_prev_step = use_prev_pulse
        ? 1
        : ((d_has_prev_key != nullptr && d_k_prev != nullptr) ? (int)d_has_prev_key[b] : 0);

    if (has_prev_step) {
        const float* kprev_src = use_prev_pulse
            ? (d_k_clean_save + (size_t)(p - 1u) * (size_t)dk)
            : (d_k_prev + (size_t)b * (size_t)dk);
        double bind_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            uint32_t rcol = scar_core_rolled64_src_col(d, SCAR_KEY_1HOP_ROLL_SHIFT);
            float kv = SCAR_KEY_1HOP_CUR_W_F32 * kc[d] + SCAR_KEY_1HOP_PREV_W_F32 * scar_dev_sanitize(kprev_src[rcol]);
            kp[d] = kv;
            bind_n2 += (double)kv * (double)kv;
        }
        double inv_b = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(bind_n2, warp, lane));
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) kp[d] = (float)((double)kp[d] * inv_b);
    } else if (kp != kc) {
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) kp[d] = kc[d];
    }
}

/* M5.13 Minimal Causal State Kernel (Stage 3C, <<<B, 256>>>: proper_time prefix sum + h_origin recurrence + state commit;
 * zero Behrens-Scharf, zero GoldenSlice, zero Q/K/V math!). When d_orig_hist_save == NULL, writes per-pulse h_origin
 * directly into d_tri_in_out[p, dw..2*dw) (zero extra VRAM!) for parallel Stage 3D! */
__global__ void scar_bus_prep_causal_state_kernel(
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const float* __restrict__ d_pulse_surprise, /* [max_P] */
    const uint8_t* __restrict__ d_pulse_ctrl,   /* [max_P] or NULL */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_k_clean_save,   /* [max_P, dk] */
    float* __restrict__ d_k_prev,               /* [B, dk] */
    uint8_t* __restrict__ d_has_prev_key,       /* [B] */
    float* __restrict__ d_proper_time,          /* [B] */
    float* d_h_origin,                          /* [B, dw] or NULL */
    float* d_h_prev,                            /* [B, dw] or NULL */
    float* __restrict__ d_tri_in_out,           /* [max_P, 3 * dw] or NULL */
    float* d_orig_hist_save,                    /* [max_P, dw] or NULL */
    uint8_t* __restrict__ d_orig_mode_save,     /* [max_P] or NULL */
    float* __restrict__ d_prop_t_pulse_out,     /* [max_P] or NULL */
    float* __restrict__ d_hprev_snap_out,       /* [B, dw] saves pre-update d_h_prev for Stage 3D */
    int has_tc,
    int update_state,
    uint32_t B,
    uint32_t max_P,
    uint32_t dk,
    uint32_t dw
) {
    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    int tid  = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    /* 1. Proper-time causal prefix sum (scalar on tid==0) */
    if (tid == 0) {
        float pt_init = d_proper_time ? scar_core_clamp_proper_time_f32(d_proper_time[b]) : 0.0f;
        float pt_add  = 0.0f;
        for (int32_t p = p0; p < p1; ++p) {
            pt_add += d_pulse_surprise ? scar_dev_sanitize(d_pulse_surprise[p]) : 0.0f;
            if (d_prop_t_pulse_out != nullptr) {
                d_prop_t_pulse_out[p] = scar_core_clamp_proper_time_f32(pt_init + pt_add);
            }
        }
        if (update_state) {
            if (d_has_prev_key != nullptr) d_has_prev_key[b] = 1u;
            if (d_proper_time != nullptr) {
                d_proper_time[b] = scar_core_clamp_proper_time_f32(pt_init + pt_add);
            }
        }
    }

    /* 2. Save pre-update d_h_prev[b] for parallel Stage 3D before committing state */
    if (has_tc && d_hprev_snap_out != nullptr && d_h_prev != nullptr) {
        for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
            d_hprev_snap_out[(size_t)b * (size_t)dw + (size_t)d] = scar_dev_sanitize(d_h_prev[(size_t)b * (size_t)dw + (size_t)d]);
        }
    }

    /* 3. Optional causal h_origin recurrence (ONLY vector loop in Stage 3C!) */
    if (has_tc && (d_orig_hist_save != nullptr || d_tri_in_out != nullptr)) {
        double orig_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
            float ov = d_h_origin ? scar_dev_sanitize(d_h_origin[(size_t)b * (size_t)dw + (size_t)d]) : 0.0f;
            orig_n2 += (double)ov * (double)ov;
        }
        double orig_tot = scar_dev_coop256_reduce_sum_f64(orig_n2, warp, lane);
        int in_prompt = (orig_tot < SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F64) ? 1 : 0;

        auto horig_ptr = [&](int32_t p_idx) -> float* {
            return d_orig_hist_save
                ? (d_orig_hist_save + (size_t)p_idx * (size_t)dw)
                : (d_tri_in_out + (size_t)p_idx * (size_t)(3u * dw) + (size_t)dw);
        };

        #pragma unroll 1
        for (int32_t p = p0; p < p1; ++p) {
            const float* hwp = d_pulse_hw + (size_t)p * (size_t)dw;
            const float* prev_horig = (p == p0)
                ? (d_h_origin ? (d_h_origin + (size_t)b * (size_t)dw) : nullptr)
                : horig_ptr(p - 1);
            float* cur_horig = horig_ptr(p);
            uint8_t ctrl = d_pulse_ctrl ? d_pulse_ctrl[p] : 0u;
            uint8_t omode = 0u;
            if (ctrl == SCAR_CTRL_PROMPT_START_U8) {
                omode = 1u;
                for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) cur_horig[d] = scar_dev_sanitize(hwp[d]);
                in_prompt = 1;
            } else if (in_prompt) {
                omode = 2u;
                double on2 = 0.0;
                for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
                    float pr = prev_horig ? scar_dev_sanitize(prev_horig[d]) : 0.0f;
                    double ov = (double)pr + (double)scar_dev_sanitize(hwp[d]);
                    on2 += ov * ov;
                }
                double inv_o = scar_unit_inv_norm_f64(scar_dev_coop256_reduce_sum_f64(on2, warp, lane));
                for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
                    float pr = prev_horig ? scar_dev_sanitize(prev_horig[d]) : 0.0f;
                    double ov = (double)pr + (double)scar_dev_sanitize(hwp[d]);
                    cur_horig[d] = scar_dev_clamp_f64_to_f32(ov * inv_o);
                }
                if (ctrl == SCAR_CTRL_PROMPT_END_U8) in_prompt = 0;
            } else {
                for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
                    cur_horig[d] = prev_horig ? scar_dev_sanitize(prev_horig[d]) : 0.0f;
                }
            }
            if (tid == 0 && d_orig_mode_save != nullptr) d_orig_mode_save[p] = omode;
            __syncthreads();
        }

        if (update_state && d_h_origin != nullptr) {
            const float* last_ho = horig_ptr(p1 - 1);
            for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
                d_h_origin[(size_t)b * (size_t)dw + (size_t)d] = last_ho[d];
            }
        }
    }

    /* 4. Commit k_prev & h_prev state */
    if (update_state) {
        if (d_k_prev != nullptr && d_k_clean_save != nullptr) {
            const float* last_kc = d_k_clean_save + (size_t)(p1 - 1) * (size_t)dk;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                d_k_prev[(size_t)b * (size_t)dk + (size_t)d] = last_kc[d];
            }
        }
        if (d_h_prev != nullptr) {
            const float* last_hw = d_pulse_hw + (size_t)(p1 - 1) * (size_t)dw;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
                d_h_prev[(size_t)b * (size_t)dw + (size_t)d] = scar_dev_sanitize(last_hw[d]);
            }
        }
    }
}

/* M5.13 Massively Parallel GoldenSlice + Tri-Compass Builder (Stage 3D: across all max_P CTAs!) */
__global__ void scar_bus_tricompass_parallel_kernel(
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_golden_u_lang,  /* [8, dw] */
    const float* __restrict__ d_orig_hist_save, /* [max_P, dw] or NULL (reads d_tri_in_out[p, dw..2*dw) in-place!) */
    const float* __restrict__ d_hprev_snap,     /* [B, dw] pre-update d_h_prev or NULL */
    float* __restrict__ d_hprev_hist_save,      /* [max_P, dw] or NULL */
    float* d_tri_in_out,                        /* [max_P, 3 * dw] (non-restrict: aliases cur_horig when orig_hist==NULL) */
    uint32_t B,
    uint32_t max_P,
    uint32_t dw
) {
    uint32_t p = blockIdx.x;
    uint32_t b = scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p);
    if (p >= max_P || b >= B || d_tri_in_out == nullptr || d_golden_u_lang == nullptr) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    int32_t p0 = d_pulse_offsets[b];
    const float* hwp = d_pulse_hw + (size_t)p * (size_t)dw;
    float* t_row     = d_tri_in_out + (size_t)p * (size_t)(3u * dw);
    const float* cur_horig = d_orig_hist_save ? (d_orig_hist_save + (size_t)p * (size_t)dw) : (t_row + dw);
    bool use_prev_pulse = ((int32_t)p > p0 && p > 0u);
    const float* cur_hprev = use_prev_pulse
        ? (d_pulse_hw + (size_t)(p - 1u) * (size_t)dw)
        : (d_hprev_snap ? (d_hprev_snap + (size_t)b * (size_t)dw) : hwp);

    if (d_hprev_hist_save != nullptr) {
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            d_hprev_hist_save[(size_t)p * (size_t)dw + (size_t)d] = scar_dev_sanitize(cur_hprev[d]);
        }
        __syncthreads();
    }
    scar_dev_tricompass_build128_f32(
        hwp, d_golden_u_lang, cur_horig, cur_hprev, nullptr, t_row, dw, tid, warp, lane
    );
}

/* Causal SlidingRing + Cached BiorthogonalDualWheel Read/Write + Saturation Fusion
 * (Matches scar_engine_cpu.c:1192-1320 1-to-1!) */
/* Single-source per-slot 2^E Sterbenz-Dekker Biorthogonal DualWheel Cholesky & TRSM
 * (matches CPU scar_biorth_refresh_duals_2e_f32 & Metal msl_biorth_chol_trsm_generic):
 *   Equilibrates each active row P_i = 2^{e_i} Q_i (||Q_i||_2 in [1, 2), e_i == 0 on unit rows),
 *   factors dimensionless G = Q Q^T + lam I = L L^T in FP64, and solves D (L L^T) D X = RHS
 *   by unscaling X_i = 2^{-e_i} Y_i — immune to mixed 1e-20f vs 1e+20f keys! */
SCAR_DEV void scar_dev_biorth_global_scratch_ptrs(
    double* d_bio_chol_scratch,
    uint32_t b,
    uint32_t slots_per_bkt,
    int tid,
    double*& out_chol,
    double*& out_y,
    int32_t*& out_row_exp
) {
    if (d_bio_chol_scratch == nullptr) {
        out_chol = nullptr; out_y = nullptr; out_row_exp = nullptr;
        return;
    }
    size_t spb = (size_t)slots_per_bkt;
    double* base = d_bio_chol_scratch + (size_t)b * (spb * spb + 129ULL * spb);
    out_chol    = base;
    out_y       = (tid < 128) ? (base + spb * spb + (size_t)tid * spb) : nullptr;
    out_row_exp = reinterpret_cast<int32_t*>(base + spb * spb + 128ULL * spb);
}

/* M5.13 Warp-parallel per-row 2^E exponent (32 coalesced lanes per row -> 32x faster than scalar!) */
SCAR_DEV int32_t scar_dev_biorth_row_exp_2e_warp_f32(const float* row, uint32_t dim, int lane) {
    float amax = 0.0f;
    for (uint32_t d = (uint32_t)lane; d < dim; d += 32u) {
        float av = fabsf(scar_core_sanitize_f32(row[d]));
        if (av > amax) amax = av;
    }
    amax = scar_warp_reduce_max(amax);
    if (amax <= 0.0f) return SCAR_BIORTH_INACTIVE_EXP;
    float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
    int e_amax = 0, is_z = 0;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_amax, &is_z);
    if (is_z) return SCAR_BIORTH_INACTIVE_EXP;
    double n2_sc = 0.0;
    for (uint32_t d = (uint32_t)lane; d < dim; d += 32u) {
        double vd = (double)((scar_core_sanitize_f32(row[d]) * s1) * s2);
        n2_sc += vd * vd;
    }
    n2_sc = scar_warp_reduce_sum_f64(n2_sc);
    if (!(n2_sc > 0.0) || !scar_dev_isfinite_f64(n2_sc) || n2_sc > 1.0e300) {
        return SCAR_BIORTH_INACTIVE_EXP;
    }
    double nrm_sc = sqrt(n2_sc);
    int e_ns_unbiased = scar_dev_f64_exponent(nrm_sc);
    int e_norm = e_amax + e_ns_unbiased;
    if (e_norm >= -SCAR_BIORTH_UNIT_EXP_BAND && e_norm <= SCAR_BIORTH_UNIT_EXP_BAND) {
        e_norm = 0;
    }
    if (e_norm < -SCAR_BIORTH_EXP_CLAMP) e_norm = -SCAR_BIORTH_EXP_CLAMP;
    if (e_norm >  SCAR_BIORTH_EXP_CLAMP) e_norm =  SCAR_BIORTH_EXP_CLAMP;
    return (int32_t)e_norm;
}

/* M5.13 256-thread (8-warp) warp-parallel Gram build + 2^E Cholesky factor (32x faster coalesced loads!) */
SCAR_DEV void scar_dev_biorth_factor_gram_2e_block256(
    const float* b_keys,
    const uint8_t* b_val,
    uint32_t s_base,
    uint32_t m_bkt,
    uint32_t dk,
    double lam,
    double* chol_ptr,
    int32_t* row_exp_ptr,
    int tid,
    int warp,
    int lane
) {
    for (uint32_t s = (uint32_t)warp; s < m_bkt; s += 8u) {
        if (!b_val[s_base + s]) {
            if (lane == 0) row_exp_ptr[s] = SCAR_BIORTH_INACTIVE_EXP;
            continue;
        }
        const float* kr = b_keys + (size_t)(s_base + s) * dk;
        int32_t er = scar_dev_biorth_row_exp_2e_warp_f32(kr, dk, lane);
        if (lane == 0) row_exp_ptr[s] = er;
    }
    __syncthreads();

    uint64_t num_pairs = ((uint64_t)m_bkt * ((uint64_t)m_bkt + 1ULL)) >> 1;
    for (uint64_t pair = (uint64_t)warp; pair < num_pairs; pair += 8ULL) {
        uint32_t i = 0u, j = 0u;
        scar_dev_decode_tri_pair<false>(pair, &i, &j);
        int32_t ei = row_exp_ptr[i];
        int32_t ej = row_exp_ptr[j];
        double g_ij = 0.0;
        if (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR && ej > SCAR_BIORTH_ACTIVE_EXP_FLOOR) {
            const float* ki = b_keys + (size_t)(s_base + i) * dk;
            const float* kj = b_keys + (size_t)(s_base + j) * dk;
            double si = scar_pow2_exact_f64(-ei);
            double sj = scar_pow2_exact_f64(-ej);
            for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                double qi = (double)scar_core_sanitize_f32(ki[d]) * si;
                double qj = (double)scar_core_sanitize_f32(kj[d]) * sj;
                g_ij += qi * qj;
            }
            g_ij = scar_warp_reduce_sum_f64(g_ij);
            if (i == j) g_ij += lam;
        } else if (i == j) {
            g_ij = 1.0;
        }
        if (lane == 0) chol_ptr[(size_t)i * (size_t)m_bkt + (size_t)j] = g_ij;
    }
    __syncthreads();

    if (tid == 0) {
        scar_dev_spd_cholesky_factor_f64(
            chol_ptr, m_bkt, SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64, SCAR_BIORTH_CHOL_DIAG_MIN_F64);
    }
    __syncthreads();
}

/* M5.13 / Wave 7A-1b Dynamic-width 256T TRSM with precomputed inv_Lii & 2^-ei in pure-.shared (0 ddiv.rn, 0 B stack!) */
template <bool UseSmem>
SCAR_DEV void scar_dev_biorth_solve_2e_block256(
    const float* rhs_mat,
    float* dst_mat,
    uint32_t s_base,
    uint32_t m_bkt,
    uint32_t dk,
    const double* chol_ptr,
    const int32_t* row_exp_ptr,
    double* y_scratch_base, /* UseSmem: CTA SMEM [1024] (stride col_threads); !UseSmem: per-thread global [m_bkt] for tid<128 */
    int tid
) {
    const bool valid_args = (rhs_mat != nullptr && dst_mat != nullptr && chol_ptr != nullptr &&
                             row_exp_ptr != nullptr && m_bkt > 0u && (!UseSmem || m_bkt <= SCAR_BIORTH_BUCKET_SMEM_MAX));
    if constexpr (UseSmem) {
        __shared__ double s_inv_diag[SCAR_BIORTH_BUCKET_SMEM_MAX];
        __shared__ double s_pow2_neg[SCAR_BIORTH_BUCKET_SMEM_MAX];
        if (valid_args && (uint32_t)tid < m_bkt) {
            double d_ii = chol_ptr[(size_t)tid * (size_t)m_bkt + (size_t)tid];
            double inv_d = (scar_isfinite_f64(d_ii) && d_ii > 0.0) ? (1.0 / d_ii) : 0.0;
            s_inv_diag[tid] = scar_isfinite_f64(inv_d) ? inv_d : 0.0;
            int32_t ei = row_exp_ptr[tid];
            s_pow2_neg[tid] = (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR) ? scar_pow2_exact_f64(-ei) : 0.0;
        }
        __syncthreads();
        if (valid_args && y_scratch_base != nullptr) {
            uint32_t col_threads = (SCAR_BIORTH_BUCKET_SMEM_MAX * 16u) / m_bkt;
            if (col_threads > 256u) col_threads = 256u;
            if (col_threads < 1u) col_threads = 1u;
            size_t y_stride = (size_t)col_threads;
            if ((uint32_t)tid < col_threads) {
                double* y_col = y_scratch_base + (uint32_t)tid;
                for (uint32_t d = (uint32_t)tid; d < dk; d += col_threads) {
                    for (uint32_t i = 0u; i < m_bkt; ++i) {
                        double p2n = s_pow2_neg[i];
                        double sv = (p2n > 0.0)
                            ? ((double)scar_core_sanitize_f32(rhs_mat[(size_t)(s_base + i) * dk + d]) * p2n)
                            : 0.0;
                        for (uint32_t q = 0u; q < i; ++q) {
                            sv -= chol_ptr[(size_t)i * (size_t)m_bkt + (size_t)q] * y_col[(size_t)q * y_stride];
                        }
                        double yv = sv * s_inv_diag[i];
                        y_col[(size_t)i * y_stride] = scar_isfinite_f64(yv) ? yv : 0.0;
                    }
                    for (int i = (int)m_bkt - 1; i >= 0; --i) {
                        uint32_t ui = (uint32_t)i;
                        double sv = y_col[(size_t)ui * y_stride];
                        for (uint32_t q = ui + 1u; q < m_bkt; ++q) {
                            sv -= chol_ptr[(size_t)q * (size_t)m_bkt + (size_t)ui] * y_col[(size_t)q * y_stride];
                        }
                        double yv = sv * s_inv_diag[ui];
                        double y_fin = scar_isfinite_f64(yv) ? yv : 0.0;
                        y_col[(size_t)ui * y_stride] = y_fin;
                        double p2n = s_pow2_neg[ui];
                        dst_mat[(size_t)(s_base + ui) * dk + d] = (p2n > 0.0)
                            ? scar_clamp_f64_to_f32(y_fin * p2n)
                            : 0.0f;
                    }
                }
            }
        }
    } else {
        if (valid_args && (uint32_t)tid < 128u && y_scratch_base != nullptr) {
            double* y_col = y_scratch_base;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                for (uint32_t i = 0u; i < m_bkt; ++i) {
                    int32_t ei = row_exp_ptr[i];
                    double sv = (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR)
                        ? ((double)scar_core_sanitize_f32(rhs_mat[(size_t)(s_base + i) * dk + d]) * scar_pow2_exact_f64(-ei))
                        : 0.0;
                    for (uint32_t q = 0u; q < i; ++q) {
                        sv -= chol_ptr[(size_t)i * (size_t)m_bkt + (size_t)q] * y_col[(size_t)q];
                    }
                    double yv = sv / chol_ptr[(size_t)i * (size_t)m_bkt + (size_t)i];
                    y_col[(size_t)i] = scar_isfinite_f64(yv) ? yv : 0.0;
                }
                for (int i = (int)m_bkt - 1; i >= 0; --i) {
                    uint32_t ui = (uint32_t)i;
                    double sv = y_col[(size_t)ui];
                    for (uint32_t q = ui + 1u; q < m_bkt; ++q) {
                        sv -= chol_ptr[(size_t)q * (size_t)m_bkt + (size_t)ui] * y_col[(size_t)q];
                    }
                    double yv = sv / chol_ptr[(size_t)ui * (size_t)m_bkt + (size_t)ui];
                    y_col[(size_t)ui] = scar_isfinite_f64(yv) ? yv : 0.0;
                    int32_t ei = row_exp_ptr[ui];
                    dst_mat[(size_t)(s_base + ui) * dk + d] = (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR)
                        ? scar_clamp_f64_to_f32(y_col[(size_t)ui] * scar_pow2_exact_f64(-ei))
                        : 0.0f;
                }
            }
        }
    }
    __syncthreads();
}

template <bool UseSmem>
SCAR_DEV void scar_biorth_refresh_duals_2e_block256(
    const float* b_keys,
    float* b_duals,
    const uint8_t* b_val,
    uint32_t s_base,
    uint32_t m_bkt,
    uint32_t dk,
    double lam,
    double* chol_ptr,
    int32_t* row_exp_ptr,
    double* y_scratch_base,
    int tid,
    int warp,
    int lane
) {
    scar_dev_biorth_factor_gram_2e_block256(b_keys, b_val, s_base, m_bkt, dk, lam, chol_ptr, row_exp_ptr, tid, warp, lane);
    scar_dev_biorth_solve_2e_block256<UseSmem>(b_keys, b_duals, s_base, m_bkt, dk, chol_ptr, row_exp_ptr, y_scratch_base, tid);
}

/* Single-source 256T Biorthogonal bucket salience decay, eviction selection, undo logging & slot commit (Law-6 pure!) */
SCAR_DEV int scar_dev_biorth_commit_slot_block256(
    const float* kp,
    const float* vp,
    const float* hwp,
    float surp,
    int32_t p,
    uint32_t s_base,
    uint32_t m_bkt,
    uint32_t dk,
    uint32_t db,
    uint32_t dw,
    float* b_keys,
    float* b_vals,
    float* b_wanc,
    float* b_sal,
    uint8_t* b_val,
    int32_t* d_b_wslot,
    float* d_b_ev_key,
    float* d_b_ev_val,
    uint8_t* d_b_ev_valid,
    int tid
) {
    __shared__ int s_commit_slot;
    if (tid == 0) {
        uint32_t s_end  = s_base + m_bkt;
        uint32_t best_s = s_base;
        float min_sal   = FLT_MAX;
        int found_empty = 0;
        for (uint32_t s = s_base; s < s_end; ++s) {
            if (!b_val[s]) {
                if (!found_empty) {
                    best_s = s;
                    min_sal = -1.0f;
                    found_empty = 1;
                }
                continue;
            }
            float sal_s = scar_core_biorth_decay_salience_f32(b_sal[s]);
            b_sal[s] = sal_s;
            if (!found_empty && sal_s < min_sal) {
                min_sal = sal_s;
                best_s = s;
            }
        }
        s_commit_slot = (min_sal < surp) ? (int)best_s : -1;
    }
    __syncthreads();

    int chosen = s_commit_slot;
    if (chosen >= 0) {
        uint32_t best_s = (uint32_t)chosen;
        if (d_b_wslot != nullptr) {
            if (tid == 0) {
                d_b_wslot[p] = (int32_t)best_s;
                if (d_b_ev_valid != nullptr) d_b_ev_valid[p] = b_val[best_s];
            }
            if (d_b_ev_key != nullptr) {
                for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                    d_b_ev_key[(size_t)p * dk + d] = scar_dev_sanitize(b_keys[(size_t)best_s * dk + d]);
                }
            }
            if (d_b_ev_val != nullptr) {
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                    d_b_ev_val[(size_t)p * db + d] = scar_dev_sanitize(b_vals[(size_t)best_s * db + d]);
                }
            }
            __syncthreads();
        }
        for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) b_keys[(size_t)best_s * dk + d] = kp[d];
        for (uint32_t d = (uint32_t)tid; d < db; d += 256u) b_vals[(size_t)best_s * db + d] = vp[d];
        if (hwp != nullptr) {
            for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) b_wanc[(size_t)best_s * dw + d] = hwp[d];
        }
        if (tid == 0) {
            b_sal[best_s] = surp;
            b_val[best_s] = 1u;
        }
        __syncthreads();
    }
    return chosen;
}

__global__ void scar_bus_ring_biorth_fuse_kernel(
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_k,              /* [max_P, dk] */
    const float* __restrict__ d_v,              /* [max_P, db] */
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const float* __restrict__ d_pulse_surprise, /* [max_P] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_wy_out,         /* [max_P, db] */
    const float* __restrict__ d_tri_out,        /* [max_P, db] */
    const float* __restrict__ d_uscar_delta,    /* [max_P, db] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    float* d_ring_keys,                         /* [B, rl, dk] */
    float* d_ring_vals,                         /* [B, rl, db] */
    uint8_t* d_ring_valid,                      /* [B, rl] */
    uint32_t* __restrict__ d_ring_head,         /* [B] */
    float* d_biorth_keys,                       /* [B, bslots, dk] */
    float* d_biorth_duals,                      /* [B, bslots, dk] */
    float* d_biorth_vals,                       /* [B, bslots, db] */
    float* __restrict__ d_biorth_wanc,          /* [B, bslots, dw] */
    float* __restrict__ d_biorth_sal,           /* [B, bslots] */
    uint8_t* d_biorth_valid,                    /* [B, bslots] */
    float* __restrict__ d_bus_ctx_out,          /* [max_P, db] */
    float* __restrict__ d_sat_inv_save,         /* [max_P] or NULL (saved 1/sqrt(1+||rv||^2) for bwd) */
    float* __restrict__ d_ring_out_save,        /* [max_P, db] or NULL (saved for tier_w1 bwd) */
    float* __restrict__ d_bio_out_save,         /* [max_P, db] or NULL (saved for tier_w2 bwd) */
    float s1_g0_theta,
    float s2_surprise_theta,
    int update_state,
    uint32_t B,
    uint32_t max_P,
    uint32_t rl,
    uint32_t bslots,
    uint32_t bbuckets,
    uint32_t dk,
    uint32_t db,
    uint32_t dw,
    double* d_bio_chol_scratch = nullptr, /* [B, slots_per_bkt^2 + 129*slots_per_bkt] when slots_per_bkt > 64 */
    int32_t* __restrict__ d_r_wslot = nullptr,
    float* __restrict__ d_r_ev_key = nullptr,
    float* __restrict__ d_r_ev_val = nullptr,
    uint8_t* __restrict__ d_r_ev_valid = nullptr,
    int32_t* __restrict__ d_b_wslot = nullptr,
    float* __restrict__ d_b_ev_key = nullptr,
    float* __restrict__ d_b_ev_val = nullptr,
    uint8_t* __restrict__ d_b_ev_valid = nullptr,
    int is_mh = 0,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr
) {
    const float eff_s1_theta = scar_dev_ctrl_s1_theta(d_step_ctrl, s1_g0_theta);
    const float eff_s2_theta = scar_dev_ctrl_s2_theta(d_step_ctrl, s2_surprise_theta);
    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    float tier_w0 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_WY])     : scar_core_default_head_scalar_f32(SCAR_HS_TIER_WY, 0);
    float tier_w1 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_RING])   : scar_core_default_head_scalar_f32(SCAR_HS_TIER_RING, 0);
    float tier_w2 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_BIORTH]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_BIORTH, 0);

    float* r_keys = (rl > 0u && d_ring_keys) ? (d_ring_keys + (size_t)b * rl * dk) : nullptr;
    float* r_vals = (rl > 0u && d_ring_vals) ? (d_ring_vals + (size_t)b * rl * db) : nullptr;
    uint8_t* r_val = (rl > 0u && d_ring_valid) ? (d_ring_valid + (size_t)b * rl) : nullptr;

    float* b_keys  = (bslots > 0u && d_biorth_keys)  ? (d_biorth_keys  + (size_t)b * bslots * dk) : nullptr;
    float* b_duals = (bslots > 0u && d_biorth_duals) ? (d_biorth_duals + (size_t)b * bslots * dk) : nullptr;
    float* b_vals  = (bslots > 0u && d_biorth_vals)  ? (d_biorth_vals  + (size_t)b * bslots * db) : nullptr;
    float* b_wanc  = (bslots > 0u && d_biorth_wanc)  ? (d_biorth_wanc  + (size_t)b * bslots * dw) : nullptr;
    float* b_sal   = (bslots > 0u && d_biorth_sal)   ? (d_biorth_sal   + (size_t)b * bslots)      : nullptr;
    uint8_t* b_val = (bslots > 0u && d_biorth_valid) ? (d_biorth_valid + (size_t)b * bslots)      : nullptr;

    uint32_t n_bkts = (bbuckets > 0u && bslots >= bbuckets) ? bbuckets : 1u;
    uint32_t slots_per_bkt = (bslots > 0u) ? (bslots / n_bkts) : 0u;

    union RingBioSmem {
        double chol[SCAR_BIORTH_BUCKET_SMEM_MAX * SCAR_BIORTH_BUCKET_SMEM_MAX]; /* 32 KiB SMEM: supports slots_per_bkt <= SCAR_BIORTH_BUCKET_SMEM_MAX */
        struct {
            float rw[4096];
            float bw[4096];
        } w;
    };
    __shared__ RingBioSmem s_mem;
    __shared__ double s_bio_y[SCAR_BIORTH_BUCKET_SMEM_MAX * 16]; /* 8 KiB SMEM: dynamic-width 0-local-stack TRSM buffer (total SMEM ~41.4 KiB <= 48 KiB) */
    __shared__ int32_t s_row_exp[SCAR_BIORTH_BUCKET_SMEM_MAX]; /* 256 B SMEM: per-slot 2^E exponents */
    __shared__ uint32_t s_rhead;

    if (tid == 0) s_rhead = (rl > 0u && d_ring_head) ? d_ring_head[b] : 0u;
    __syncthreads();

    uint32_t r_lim = (r_val != nullptr) ? rl : 0u;
    uint32_t b_lim = (b_val != nullptr) ? bslots : 0u;

    #pragma unroll 1
    for (int32_t p = p0; p < p1; ++p) {
        const float* qp = d_q + (size_t)p * dk;
        const float* kp = d_k + (size_t)p * dk;
        const float* vp = d_v + (size_t)p * db;
        float surp = scar_dev_sanitize(d_pulse_surprise[p]);
        float* bus_dst = d_bus_ctx_out ? (d_bus_ctx_out + (size_t)p * db) : nullptr;

        if (tid == 0) {
            if (d_r_wslot) d_r_wslot[p] = -1;
            if (d_b_wslot) d_b_wslot[p] = -1;
        }

        /* 1. SlidingRing spherical cap weights (warp-per-slot 8 warps, 1 barrier total!) */
        double wsum = (r_lim <= 4096u)
            ? scar_dev_scache_ring_weights_warp_f32<256, true>(qp, r_keys, r_val, r_lim, dk, s_mem.w.rw, tid, warp, lane)
            : scar_dev_scache_ring_weights_warp_f32<256, false>(qp, r_keys, r_val, r_lim, dk, nullptr, tid, warp, lane);

        /* 2. Cached BiorthogonalDualWheel weights (warp-per-slot 8 warps, 1 barrier total!) */
        float h_gate = (b_lim <= 4096u)
            ? scar_dev_scache_biorth_weights_warp_f32<256, true, false>(qp, b_keys, b_duals, b_val, b_lim, dk, s_mem.w.bw, tid, warp, lane)
            : scar_dev_scache_biorth_weights_warp_f32<256, false, false>(qp, b_keys, nullptr, b_val, b_lim, dk, nullptr, tid, warp, lane);

        /* 3. Fuse WY + Ring + Biorth + Tri-Compass + USCARv2 with zero-preserving saturation!
         *    When d_bus_ctx_out == nullptr (Stage-8 skip-USCAR mode), populate only d_ring_out_save/d_bio_out_save
         *    and preserve the restored d_pbus + persisted d_sat_inv_save untouched. */
        float inv_ws = (wsum > (double)SCAR_RING_WSUM_EPS_F32) ? (float)(1.0 / wsum) : 0.0f;
        const float* wy_p  = d_wy_out ? (d_wy_out + (size_t)p * db) : nullptr;
        const float* tri_p = d_tri_out ? (d_tri_out + (size_t)p * db) : nullptr;
        const float* usc_p = d_uscar_delta ? (d_uscar_delta + (size_t)p * db) : nullptr;

        if (r_lim > 4096u || b_lim > 4096u) {
            /* Large-capacity tiled path: accumulate ring_d in bus_dst (or directly in d_ring_out_save when bus_dst==nullptr) */
            float* ring_acc = bus_dst ? bus_dst : (d_ring_out_save ? (d_ring_out_save + (size_t)p * db) : nullptr);
            if (ring_acc) {
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) ring_acc[d] = 0.0f;
                __syncthreads();
                if (inv_ws > 0.0f && r_vals != nullptr) {
                    #pragma unroll 1
                    for (size_t r0 = 0ULL; r0 < (size_t)r_lim; r0 += 4096ULL) {
                        uint32_t r_cnt = ((size_t)r_lim - r0 > 4096ULL) ? 4096u : (uint32_t)((size_t)r_lim - r0);
                        (void)scar_dev_scache_ring_weights_warp_f32<256, true>(
                            qp, r_keys + r0 * (size_t)dk, r_val + r0, r_cnt, dk, s_mem.w.rw, tid, warp, lane);
                        for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                            float acc = 0.0f;
                            for (uint32_t k = 0u; k < r_cnt; ++k) {
                                if (s_mem.w.rw[k] > 0.0f) acc = scar_dev_sanitize(acc + scar_dev_sanitize(s_mem.w.rw[k] * scar_dev_sanitize(r_vals[(r0 + (size_t)k) * db + d])));
                            }
                            ring_acc[d] = scar_dev_sanitize(ring_acc[d] + scar_dev_sanitize(acc * inv_ws));
                        }
                        __syncthreads();
                    }
                }
            }
            if (bus_dst && d_ring_out_save) {
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) d_ring_out_save[(size_t)p * db + d] = scar_dev_sanitize(bus_dst[d]);
            }
            if (bus_dst) {
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                    float t0_v = (tier_w0 != 0.0f && wy_p) ? scar_dev_sanitize(tier_w0 * scar_dev_sanitize(wy_p[d])) : 0.0f;
                    float t1_v = (tier_w1 != 0.0f) ? scar_dev_sanitize(tier_w1 * scar_dev_sanitize(bus_dst[d])) : 0.0f;
                    float usc_v = usc_p ? scar_dev_sanitize(usc_p[d]) : 0.0f;
                    bus_dst[d] = scar_dev_sanitize(t0_v + t1_v + (tri_p ? (SCAR_TRICOMPASS_BUS_MIX_F32 * scar_dev_sanitize(tri_p[d])) : 0.0f) + usc_v);
                    if (d_bio_out_save) d_bio_out_save[(size_t)p * db + d] = 0.0f;
                }
                __syncthreads();
            } else if (d_bio_out_save) {
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) d_bio_out_save[(size_t)p * db + d] = 0.0f;
                __syncthreads();
            }
            if (h_gate > 0.0f && b_vals != nullptr && b_duals != nullptr && (bus_dst != nullptr || d_bio_out_save != nullptr)) {
                #pragma unroll 1
                for (size_t s0 = 0ULL; s0 < (size_t)b_lim; s0 += 4096ULL) {
                    uint32_t b_cnt = ((size_t)b_lim - s0 > 4096ULL) ? 4096u : (uint32_t)((size_t)b_lim - s0);
                    for (uint32_t k = (uint32_t)tid; k < b_cnt; k += 256u) s_mem.w.bw[k] = 0.0f;
                    __syncthreads();
                    #pragma unroll 1
                    for (uint32_t k = (uint32_t)warp; k < b_cnt; k += 8u) {
                        size_t s = s0 + (size_t)k;
                        if (!b_val[s]) continue;
                        double d_dual = 0.0;
                        for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) d_dual += (double)scar_dev_sanitize(qp[d]) * (double)scar_dev_sanitize(b_duals[s * dk + d]);
                        double dc_t = scar_warp_reduce_sum_f64(d_dual);
                        if (lane == 0) s_mem.w.bw[k] = scar_core_biorth_clamp_dual_f32(scar_dev_clamp_f64_to_f32(dc_t));
                    }
                    __syncthreads();
                    for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                        float acc = 0.0f;
                        for (uint32_t k = 0u; k < b_cnt; ++k) {
                            float a_s = s_mem.w.bw[k] * h_gate;
                            if (a_s > 0.0f) acc = scar_dev_sanitize(acc + scar_dev_sanitize(a_s * scar_dev_sanitize(b_vals[(s0 + (size_t)k) * db + d])));
                        }
                        if (d_bio_out_save) d_bio_out_save[(size_t)p * db + d] = scar_dev_sanitize(d_bio_out_save[(size_t)p * db + d] + acc);
                        if (bus_dst && tier_w2 != 0.0f) bus_dst[d] = scar_dev_sanitize(bus_dst[d] + scar_dev_sanitize(tier_w2 * acc));
                    }
                    __syncthreads();
                }
            }
            if (bus_dst) {
                double raw_n2 = 0.0;
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                    float rv = scar_dev_sanitize(bus_dst[d]);
                    bus_dst[d] = rv;
                    raw_n2 += (double)rv * (double)rv;
                }
                float sat_sc = (float)scar_sat_scale_from_n2_f64(scar_dev_coop256_reduce_sum_f64(raw_n2, warp, lane));
                if (tid == 0 && d_sat_inv_save) d_sat_inv_save[p] = sat_sc;
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) bus_dst[d] *= sat_sc;
                __syncthreads();
            }
        } else {
            double raw_n2 = 0.0;
            for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                float ring_d = 0.0f;
                if (inv_ws > 0.0f && r_vals != nullptr && (bus_dst != nullptr || d_ring_out_save != nullptr)) {
                    for (uint32_t r = 0u; r < r_lim; ++r) {
                        if (s_mem.w.rw[r] > 0.0f) ring_d = scar_dev_sanitize(ring_d + scar_dev_sanitize(s_mem.w.rw[r] * scar_dev_sanitize(r_vals[(size_t)r * db + d])));
                    }
                    ring_d = scar_dev_sanitize(ring_d * inv_ws);
                }
                float bio_d = 0.0f;
                if (h_gate > 0.0f && b_vals != nullptr && b_duals != nullptr && (bus_dst != nullptr || d_bio_out_save != nullptr)) {
                    for (uint32_t s = 0u; s < b_lim; ++s) {
                        float a_s = s_mem.w.bw[s] * h_gate;
                        if (a_s > 0.0f) bio_d = scar_dev_sanitize(bio_d + scar_dev_sanitize(a_s * scar_dev_sanitize(b_vals[(size_t)s * db + d])));
                    }
                }
                if (d_ring_out_save) d_ring_out_save[(size_t)p * db + d] = scar_dev_sanitize(ring_d);
                if (d_bio_out_save)  d_bio_out_save[(size_t)p * db + d]  = scar_dev_sanitize(bio_d);

                if (bus_dst) {
                    float tri_d = tri_p ? (SCAR_TRICOMPASS_BUS_MIX_F32 * scar_dev_sanitize(tri_p[d])) : 0.0f;
                    float t0_v = (tier_w0 != 0.0f && wy_p) ? scar_dev_sanitize(tier_w0 * scar_dev_sanitize(wy_p[d])) : 0.0f;
                    float t1_v = (tier_w1 != 0.0f) ? scar_dev_sanitize(tier_w1 * ring_d) : 0.0f;
                    float t2_v = (tier_w2 != 0.0f) ? scar_dev_sanitize(tier_w2 * bio_d)  : 0.0f;
                    float usc_v = usc_p ? scar_dev_sanitize(usc_p[d]) : 0.0f;
                    float rv = scar_dev_sanitize(t0_v + t1_v + t2_v + tri_d + usc_v);
                    bus_dst[d] = rv;
                    raw_n2 += (double)rv * (double)rv;
                }
            }
            if (bus_dst) {
                float sat_sc = (float)scar_sat_scale_from_n2_f64(scar_dev_coop256_reduce_sum_f64(raw_n2, warp, lane));
                if (tid == 0 && d_sat_inv_save) d_sat_inv_save[p] = sat_sc;
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                    bus_dst[d] *= sat_sc;
                }
            }
            __syncthreads();
        }

        /* 4. Causal updates to Ring & Biorthogonal Shock Bank (with optional eviction undo logging for bwd!) */
        if (update_state) {
            if (r_lim > 0u && r_keys && r_vals && r_val &&
                scar_core_ring_should_write_f32(surp, eff_s1_theta, is_mh) != 0) {
                uint32_t hd = s_rhead % rl;
                __syncthreads();
                if (d_r_wslot) {
                    if (tid == 0) {
                        d_r_wslot[p] = (int32_t)hd;
                        if (d_r_ev_valid) d_r_ev_valid[p] = r_val[hd];
                    }
                    if (d_r_ev_key) {
                        for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) d_r_ev_key[(size_t)p * dk + d] = scar_dev_sanitize(r_keys[(size_t)hd * dk + d]);
                    }
                    if (d_r_ev_val) {
                        for (uint32_t d = (uint32_t)tid; d < db; d += 256u) d_r_ev_val[(size_t)p * db + d] = scar_dev_sanitize(r_vals[(size_t)hd * db + d]);
                    }
                    __syncthreads();
                }
                for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) r_keys[(size_t)hd * dk + d] = kp[d];
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) r_vals[(size_t)hd * db + d] = vp[d];
                if (tid == 0) {
                    r_val[hd] = 1u;
                    s_rhead = (hd + 1u) % rl;
                }
                __syncthreads();
            }

            if (b_lim > 0u && slots_per_bkt > 0u && b_keys && b_duals && b_vals && b_wanc && b_sal && b_val && surp >= eff_s2_theta) {
                uint32_t bkt    = scar_dev_biorth_hash_bucket(kp, dk, n_bkts);
                uint32_t s_base = bkt * slots_per_bkt;
                uint32_t m_bkt  = (s_base + slots_per_bkt <= b_lim) ? slots_per_bkt : (b_lim - s_base);
                const float* hwp = d_pulse_hw ? (d_pulse_hw + (size_t)p * dw) : nullptr;
                int chosen = scar_dev_biorth_commit_slot_block256(
                    kp, vp, hwp, surp, p, s_base, m_bkt, dk, db, dw,
                    b_keys, b_vals, b_wanc, b_sal, b_val,
                    d_b_wslot, d_b_ev_key, d_b_ev_val, d_b_ev_valid, tid
                );
                if (chosen >= 0) {
                    /* Refresh bucket bkt's cached dual keys via warp-parallel 2^E equilibrated Cholesky */
                    if (m_bkt <= SCAR_BIORTH_BUCKET_SMEM_MAX) {
                        scar_biorth_refresh_duals_2e_block256<true>(
                            b_keys, b_duals, b_val, s_base, m_bkt, dk, SCAR_BIORTH_LAMBDA_DEFAULT_F64,
                            s_mem.chol, s_row_exp, s_bio_y, tid, warp, lane
                        );
                    } else {
                        double* g_chol = nullptr;
                        double* g_y = nullptr;
                        int32_t* g_row_exp = nullptr;
                        scar_dev_biorth_global_scratch_ptrs(
                            d_bio_chol_scratch, b, slots_per_bkt, tid, g_chol, g_y, g_row_exp
                        );
                        if (g_chol != nullptr && g_row_exp != nullptr) {
                            scar_biorth_refresh_duals_2e_block256<false>(
                                b_keys, b_duals, b_val, s_base, m_bkt, dk, SCAR_BIORTH_LAMBDA_DEFAULT_F64,
                                g_chol, g_row_exp, g_y, tid, warp, lane
                            );
                        }
                    }
                }
            }
        }
    }

    if (update_state && rl > 0u && d_ring_head && tid == 0) {
        d_ring_head[b] = s_rhead;
    }
}

/* ============================================================================
 * 4B. Wave 7A-1b Split-RB Fast Path:
 *     - 768-CTA Banded Dekker-WMMA SlidingRing (fwd + commit + bwd_dq + bwd_dkv)
 *     - 192-CTA 2-Stage Parallel BiorthogonalDualWheel (bucket_fwd + fuse_parallel)
 *     0 B .local stack, 0 generic __shared__ pointers (Law 6), 100% Zero-Sync!
 * ============================================================================ */

SCAR_DEV const float* scar_dev_ring_virtual_row(
    uint32_t v,
    uint32_t rl,
    uint32_t h0,
    int32_t p0,
    const float* init_r_mat,
    const uint8_t* init_r_val,
    const float* d_batch_mat,
    uint32_t stride,
    bool* out_valid
) {
    if (v < rl) {
        uint32_t phys = (uint32_t)(((uint64_t)h0 + (uint64_t)v) % (uint64_t)rl);
        bool ok = (init_r_mat != nullptr && init_r_val != nullptr && init_r_val[phys] != 0u);
        if (out_valid) *out_valid = ok;
        return ok ? (init_r_mat + (size_t)phys * (size_t)stride) : nullptr;
    }
    int32_t pk = p0 + (int32_t)(v - rl);
    bool ok = (d_batch_mat != nullptr);
    if (out_valid) *out_valid = ok;
    return ok ? (d_batch_mat + (size_t)pk * (size_t)stride) : nullptr;
}

/* 8-lane intra-warp squared-norm helper for a 16-key virtual strip (0 extra barriers, Law-6 pure!) */
SCAR_DEV double scar_dev_ring_virtual_key_norm2_warp8(const float* kr_strip, bool kv_ok, uint32_t dk, int c_sub) {
    double kn2 = 0.0;
    if (kv_ok && kr_strip != nullptr) {
        for (uint32_t d = (uint32_t)c_sub; d < dk; d += 8u) {
            double v_d = (double)scar_dev_sanitize(kr_strip[d]);
            kn2 += v_d * v_d;
        }
    }
    kn2 += __shfl_xor_sync(SCAR_FULL_WARP_MASK, kn2, 4);
    kn2 += __shfl_xor_sync(SCAR_FULL_WARP_MASK, kn2, 2);
    kn2 += __shfl_xor_sync(SCAR_FULL_WARP_MASK, kn2, 1);
    return kv_ok ? kn2 : 0.0;
}

__global__ void scar_ring_banded_fwd_kernel(
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_k,              /* [max_P, dk] */
    const float* __restrict__ d_v,              /* [max_P, db] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_init_r_keys,    /* [B, rl, dk] */
    const float* __restrict__ d_init_r_vals,    /* [B, rl, db] */
    const uint8_t* __restrict__ d_init_r_valid, /* [B, rl] */
    const uint32_t* __restrict__ d_init_r_head, /* [B] */
    float* __restrict__ d_ring_out,             /* [max_P, db] */
    double* __restrict__ d_ring_inv_ws,         /* [max_P] (64B-aligned) */
    uint32_t B,
    uint32_t max_P,
    uint32_t rl,
    uint32_t dk,
    uint32_t db
) {
    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr || d_q == nullptr || d_k == nullptr || d_v == nullptr ||
        d_ring_out == nullptr || rl == 0u || dk == 0u || db == 0u) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    uint32_t L_b = (uint32_t)(p1 - p0);
    uint32_t h0  = (d_init_r_head != nullptr) ? (d_init_r_head[b] % rl) : 0u;
    const float*   init_rk   = d_init_r_keys  ? (d_init_r_keys  + (size_t)b * rl * dk) : nullptr;
    const float*   init_rv   = d_init_r_vals  ? (d_init_r_vals  + (size_t)b * rl * db) : nullptr;
    const uint8_t* init_rval = d_init_r_valid ? (d_init_r_valid + (size_t)b * rl)      : nullptr;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    int s_loc = tid >> 3;       /* 0..15 */
    int c_sub = tid & 7;        /* 0..7  */
    int b_r   = tid >> 1;       /* 0..63 */
    int b_h   = tid & 1;        /* 0..1  */

    __shared__ ScarDekkerWmma16x64K16 s_wm;
    __shared__ float    s_c_tmp[16][64];
    __shared__ float    s_w[16][65];
    __shared__ float    s_v16[16][17];
    __shared__ double   s_wsum[SCAR_RING_BANDED_TILE_Q];
    __shared__ double   s_kn2[16];
    __shared__ uint8_t  s_vvalid[16];
    __shared__ uint32_t s_has_nz;

    #pragma unroll 1
    for (uint32_t tile = blockIdx.y; tile * SCAR_RING_BANDED_TILE_Q < L_b; tile += gridDim.y) {
        uint32_t t0    = tile * SCAR_RING_BANDED_TILE_Q;
        uint32_t q_cnt = (L_b - t0 > SCAR_RING_BANDED_TILE_Q) ? SCAR_RING_BANDED_TILE_Q : (L_b - t0);
        if ((uint32_t)tid < SCAR_RING_BANDED_TILE_Q) s_wsum[tid] = 0.0;
        for (uint32_t q = 0u; q < q_cnt; ++q) {
            float* dst_row = d_ring_out + (size_t)(p0 + (int32_t)(t0 + q)) * db;
            for (uint32_t d = (uint32_t)tid; d < db; d += 128u) dst_row[d] = 0.0f;
        }
        __syncthreads();

        uint32_t v_end = t0 + q_cnt - 1u + rl;
        #pragma unroll 1
        for (uint32_t v0 = t0; v0 < v_end; v0 += 16u) {
            uint32_t v_cnt = (v_end - v0 > 16u) ? 16u : (v_end - v0);

            /* Precompute ||K_v||^2 for this 16-key virtual strip (8 lanes per key in same warp) */
            bool kv_ok = false;
            const float* kr_strip = ((uint32_t)s_loc < v_cnt)
                ? scar_dev_ring_virtual_row(v0 + (uint32_t)s_loc, rl, h0, p0, init_rk, init_rval, d_k, dk, &kv_ok)
                : nullptr;
            double kn2 = scar_dev_ring_virtual_key_norm2_warp8(kr_strip, kv_ok, dk, c_sub);
            if (c_sub == 0) {
                s_kn2[s_loc]    = kn2;
                s_vvalid[s_loc] = kv_ok ? 1u : 0u;
            }
            if (tid == 0) s_has_nz = 0u;
            __syncthreads();

            /* Pass 1: Scores S[16, 64] = K_strip[16, dk] @ Q_tile[64, dk]^T via Dekker-WMMA */
            ScarDekkerWmmaAcc16x64 acc_s;
            scar_dev_dekker_wmma_acc16x64_init(acc_s);
            const float* d_q_tile = d_q + (size_t)(p0 + (int32_t)t0) * dk;
            #pragma unroll 1
            for (uint32_t d0 = 0u; d0 < dk; d0 += 16u) {
                float va[2], vb[8];
                scar_dev_wy_wmma_load_va_row2(kr_strip, 0u, kv_ok, d0, dk, (size_t)dk, c_sub, va);
                scar_dev_wy_wmma_load_vb_row8(d_q_tile, b_r, (int)q_cnt, d0, dk, (size_t)dk, b_h, vb);
                scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                    s_wm, acc_s, nullptr, va, vb, nullptr, s_c_tmp, tid
                );
            }
            scar_dev_dekker_wmma_acc16x64_finalize(acc_s, s_c_tmp, tid);

            /* Evaluate spherical-cap weights w_r on causal ring window t <= v < t + rl */
            uint32_t v_cur = v0 + (uint32_t)s_loc;
            double kn2_k = s_kn2[s_loc];
            uint32_t loc_nz = 0u;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t q_loc = (uint32_t)(c_sub + u * 8);
                uint32_t t_cur = t0 + q_loc;
                float w_r = 0.0f;
                if (kv_ok && q_loc < q_cnt && v_cur >= t_cur && v_cur < t_cur + rl) {
                    float cs = scar_dev_safe_cos_from_dots_f64(acc_s.acc8[u], kn2_k);
                    w_r = scar_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                }
                s_w[s_loc][q_loc] = w_r;
                if (w_r > 0.0f) loc_nz = 1u;
            }
            if (__any_sync(SCAR_FULL_WARP_MASK, loc_nz != 0u) && (tid & 31) == 0) {
                atomicOr(&s_has_nz, 1u);
            }
            __syncthreads();

            /* Pass 2: Out[64, db] += W^T[64, 16] @ V_strip[16, db] (skipped if entire strip outside cap!) */
            if (s_has_nz != 0u) {
                if ((uint32_t)tid < q_cnt) {
                    double ws_add = 0.0;
                    for (uint32_t k = 0u; k < v_cnt; ++k) ws_add += (double)s_w[k][tid];
                    s_wsum[tid] += ws_add;
                }
                int v_col = tid & 15;
                int v_r0  = tid >> 4;
                #pragma unroll 1
                for (uint32_t db0 = 0u; db0 < db; db0 += 16u) {
                    uint32_t gd_load = db0 + (uint32_t)v_col;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t k = (uint32_t)(v_r0 + u * 8);
                        float val_f = 0.0f;
                        if (k < v_cnt && s_vvalid[k] != 0u && gd_load < db) {
                            bool vv_ok = false;
                            const float* vr = scar_dev_ring_virtual_row(
                                v0 + k, rl, h0, p0, init_rv, init_rval, d_v, db, &vv_ok
                            );
                            if (vv_ok) val_f = scar_dev_sanitize(vr[gd_load]);
                        }
                        s_v16[k][v_col] = val_f;
                    }
                    __syncthreads();

                    float va[2] = { s_v16[2 * c_sub][s_loc], s_v16[2 * c_sub + 1][s_loc] };
                    float vb[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) vb[j] = s_w[b_h * 8 + j][b_r];

                    ScarDekkerWmmaAcc16x64 acc_v;
                    scar_dev_dekker_wmma_acc16x64_init(acc_v);
                    scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                        s_wm, acc_v, nullptr, va, vb, nullptr, s_c_tmp, tid
                    );
                    scar_dev_dekker_wmma_acc16x64_finalize(acc_v, s_c_tmp, tid);

                    uint32_t gd = db0 + (uint32_t)s_loc;
                    if (gd < db) {
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            uint32_t q_loc = (uint32_t)(c_sub + u * 8);
                            if (q_loc < q_cnt) {
                                float* dst = &d_ring_out[(size_t)(p0 + (int32_t)(t0 + q_loc)) * db + gd];
                                *dst = scar_dev_clamp_f64_to_f32((double)*dst + acc_v.acc8[u]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            __syncthreads();
        }

        /* Normalize accumulated ring outputs by inv_ws and persist FP64 inv_ws for bwd */
        for (uint32_t q_loc = 0u; q_loc < q_cnt; ++q_loc) {
            double ws = scar_isfinite_f64(s_wsum[q_loc]) ? s_wsum[q_loc] : 0.0;
            double inv_ws_d = (ws > (double)SCAR_RING_WSUM_EPS_F32) ? (1.0 / ws) : 0.0;
            float  inv_ws_f = (inv_ws_d > 0.0) ? (float)inv_ws_d : 0.0f;
            int32_t p = p0 + (int32_t)(t0 + q_loc);
            if (tid == 0 && d_ring_inv_ws != nullptr) d_ring_inv_ws[p] = inv_ws_d;
            float* dst_row = d_ring_out + (size_t)p * db;
            for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
                dst_row[d] = (inv_ws_f > 0.0f) ? scar_dev_sanitize(dst_row[d] * inv_ws_f) : 0.0f;
            }
        }
        __syncthreads();
    }
}

__global__ void scar_ring_commit_final_state_kernel(
    const float* __restrict__ d_k,              /* [max_P, dk] */
    const float* __restrict__ d_v,              /* [max_P, db] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* __restrict__ d_ring_keys,            /* [B, rl, dk] */
    float* __restrict__ d_ring_vals,            /* [B, rl, db] */
    uint8_t* __restrict__ d_ring_valid,         /* [B, rl] */
    uint32_t* __restrict__ d_ring_head,         /* [B] */
    uint32_t B,
    uint32_t max_P,
    uint32_t rl,
    uint32_t dk,
    uint32_t db
) {
    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr || d_k == nullptr || d_v == nullptr ||
        d_ring_keys == nullptr || d_ring_vals == nullptr || d_ring_valid == nullptr || rl == 0u) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    __shared__ uint32_t s_h0;
    if (threadIdx.x == 0u) s_h0 = (d_ring_head != nullptr) ? (d_ring_head[b] % rl) : 0u;
    __syncthreads();

    uint32_t L_b     = (uint32_t)(p1 - p0);
    uint32_t h0      = s_h0;
    uint32_t start_t = (L_b > rl) ? (L_b - rl) : 0u;
    uint32_t n_write = L_b - start_t;

    float*   r_keys = d_ring_keys  + (size_t)b * rl * dk;
    float*   r_vals = d_ring_vals  + (size_t)b * rl * db;
    uint8_t* r_val  = d_ring_valid + (size_t)b * rl;

    for (uint32_t i = 0u; i < n_write; ++i) {
        uint32_t t    = start_t + i;
        uint32_t slot = (uint32_t)(((uint64_t)h0 + (uint64_t)t) % (uint64_t)rl);
        int32_t  p    = p0 + (int32_t)t;
        const float* kp = d_k + (size_t)p * dk;
        const float* vp = d_v + (size_t)p * db;
        for (uint32_t d = threadIdx.x; d < dk; d += 256u) r_keys[(size_t)slot * dk + d] = kp[d];
        for (uint32_t d = threadIdx.x; d < db; d += 256u) r_vals[(size_t)slot * db + d] = vp[d];
        if (threadIdx.x == 0u) r_val[slot] = 1u;
    }
    __syncthreads();
    if (threadIdx.x == 0u && d_ring_head != nullptr) {
        d_ring_head[b] = (uint32_t)(((uint64_t)h0 + (uint64_t)L_b) % (uint64_t)rl);
    }
}

/* Wave 7A-1b Stage F1: 192-CTA (B x n_bkts) Bucket-Parallel BiorthogonalDualWheel Forward & Causal Update!
 * Accumulates un-gated d_bio_raw[p, db] & global max-cos atomicMax pack (0 div by h_gate in bwd!). */
__global__ void scar_biorth_bucket_fwd_kernel(
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_k,              /* [max_P, dk] */
    const float* __restrict__ d_v,              /* [max_P, db] */
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const float* __restrict__ d_pulse_surprise, /* [max_P] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* d_biorth_keys,                       /* [B, bslots, dk] */
    float* d_biorth_duals,                      /* [B, bslots, dk] */
    float* d_biorth_vals,                       /* [B, bslots, db] */
    float* __restrict__ d_biorth_wanc,          /* [B, bslots, dw] */
    float* __restrict__ d_biorth_sal,           /* [B, bslots] */
    uint8_t* d_biorth_valid,                    /* [B, bslots] */
    float* __restrict__ d_bio_raw,              /* [max_P, db] zeroed before launch */
    uint64_t* __restrict__ d_bio_max_pack,      /* [max_P] zeroed before launch (64B-aligned) */
    int32_t* __restrict__ d_b_wslot,            /* [max_P] 0xFF-initialized before launch, or NULL */
    float* __restrict__ d_b_ev_key,             /* [max_P, dk] or NULL */
    float* __restrict__ d_b_ev_val,             /* [max_P, db] or NULL */
    uint8_t* __restrict__ d_b_ev_valid,         /* [max_P] or NULL */
    float s2_surprise_theta,
    int update_state,
    uint32_t B,
    uint32_t max_P,
    uint32_t bslots,
    uint32_t n_bkts,
    uint32_t dk,
    uint32_t db,
    uint32_t dw,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr
) {
    const float eff_s2_theta = scar_dev_ctrl_s2_theta(d_step_ctrl, s2_surprise_theta);
    uint32_t b   = blockIdx.x;
    uint32_t bkt = blockIdx.y;
    if (b >= B || bkt >= n_bkts || n_bkts == 0u || bslots == 0u || d_pulse_offsets == nullptr ||
        d_q == nullptr || d_k == nullptr || d_v == nullptr || d_pulse_surprise == nullptr ||
        d_biorth_keys == nullptr || d_biorth_duals == nullptr || d_biorth_vals == nullptr ||
        d_biorth_valid == nullptr || d_bio_max_pack == nullptr) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    uint32_t slots_per_bkt = bslots / n_bkts;
    if (slots_per_bkt == 0u || slots_per_bkt > SCAR_BIORTH_BUCKET_SMEM_MAX) return;
    uint32_t s_base = bkt * slots_per_bkt;
    uint32_t m_bkt  = (s_base + slots_per_bkt <= bslots) ? slots_per_bkt : (bslots - s_base);
    if (m_bkt == 0u) return;

    int tid  = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    float*   b_keys  = d_biorth_keys  + (size_t)b * bslots * dk;
    float*   b_duals = d_biorth_duals + (size_t)b * bslots * dk;
    float*   b_vals  = d_biorth_vals  + (size_t)b * bslots * db;
    float*   b_wanc  = d_biorth_wanc  ? (d_biorth_wanc + (size_t)b * bslots * dw) : nullptr;
    float*   b_sal   = d_biorth_sal   ? (d_biorth_sal  + (size_t)b * bslots)      : nullptr;
    uint8_t* b_val   = d_biorth_valid + (size_t)b * bslots;

    __shared__ double   s_chol[SCAR_BIORTH_BUCKET_SMEM_MAX * SCAR_BIORTH_BUCKET_SMEM_MAX]; /* 32 KiB */
    __shared__ double   s_bio_y[SCAR_BIORTH_BUCKET_SMEM_MAX * 16];                         /*  8 KiB */
    __shared__ int32_t  s_row_exp[SCAR_BIORTH_BUCKET_SMEM_MAX];                            /* 256 B  */
    __shared__ float    s_bw[SCAR_BIORTH_BUCKET_SMEM_MAX];                                 /* 256 B  */
    __shared__ float    s_w8_mb[8];
    __shared__ int      s_w8_ss[8];
    __shared__ uint32_t s_any_bw;

    double bio_cap = scar_dev_atomic_grad_cap_f64((double)n_bkts, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);

    #pragma unroll 1
    for (int32_t p = p0; p < p1; ++p) {
        const float* qp = d_q + (size_t)p * dk;
        const float* kp = d_k + (size_t)p * dk;
        const float* vp = d_v + (size_t)p * db;
        float surp = scar_dev_sanitize(d_pulse_surprise[p]);

        if (tid == 0) s_any_bw = 0u;
        if ((uint32_t)tid < m_bkt) s_bw[tid] = 0.0f;
        __syncthreads();

        float mb_w = SCAR_SCACHE_COS_INIT_F32;
        int   ss_w = -1;
        uint32_t warp_nz = 0u;
        #pragma unroll 1
        for (uint32_t k = (uint32_t)warp; k < m_bkt; k += 8u) {
            uint32_t s = s_base + k;
            if (!b_val[s]) continue;
            const float* bk  = b_keys  + (size_t)s * dk;
            const float* bdk = b_duals + (size_t)s * dk;
            double d_raw = 0.0, kn2 = 0.0, d_dual = 0.0;
            for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                double qv = (double)scar_dev_sanitize(qp[d]);
                double kv = (double)scar_dev_sanitize(bk[d]);
                d_raw  += qv * kv;
                kn2    += kv * kv;
                d_dual += qv * (double)scar_dev_sanitize(bdk[d]);
            }
            double dr_t = scar_warp_reduce_sum_f64(d_raw);
            double n2_t = scar_warp_reduce_sum_f64(kn2);
            double dc_t = scar_warp_reduce_sum_f64(d_dual);
            if (lane == 0) {
                float raw_cs = scar_dev_safe_cos_from_dots_f64(dr_t, n2_t);
                if (scar_dev_biorth_cos_better(raw_cs, (int)s, mb_w, ss_w)) {
                    mb_w = raw_cs;
                    ss_w = (int)s;
                }
                float bw_s = scar_core_biorth_clamp_dual_f32(scar_dev_clamp_f64_to_f32(dc_t));
                s_bw[k] = bw_s;
                if (bw_s > 0.0f) warp_nz = 1u;
            }
        }
        if (lane == 0) {
            s_w8_mb[warp] = mb_w;
            s_w8_ss[warp] = ss_w;
            if (warp_nz != 0u) atomicOr(&s_any_bw, 1u);
        }
        __syncthreads();

        if (tid == 0) {
            float mb_bkt = SCAR_SCACHE_COS_INIT_F32;
            int   ss_bkt = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (scar_dev_biorth_cos_better(s_w8_mb[w], s_w8_ss[w], mb_bkt, ss_bkt)) {
                    mb_bkt = s_w8_mb[w];
                    ss_bkt = s_w8_ss[w];
                }
            }
            if (ss_bkt >= 0) {
                uint64_t pack = scar_dev_biorth_pack_max_u64(mb_bkt, ss_bkt);
                scar_dev_atomic_max_u64(&d_bio_max_pack[p], pack);
            }
        }

        if (s_any_bw != 0u && d_bio_raw != nullptr) {
            for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < m_bkt; ++k) {
                    float w = s_bw[k];
                    if (w > 0.0f) {
                        acc += (double)w * (double)scar_dev_sanitize(b_vals[(size_t)(s_base + k) * db + d]);
                    }
                }
                if (acc != 0.0) {
                    double cl = fmin(fmax(acc, -bio_cap), bio_cap);
                    atomicAdd(&d_bio_raw[(size_t)p * db + d], scar_dev_clamp_f64_to_f32(cl));
                }
            }
        }
        __syncthreads();

        /* Causal write: ONLY the hashed owner bucket executes decay + eviction + Cholesky dual refresh! */
        if (update_state != 0 && b_wanc != nullptr && b_sal != nullptr && surp >= eff_s2_theta &&
            bkt == scar_dev_biorth_hash_bucket(kp, dk, n_bkts)) {
            const float* hwp = d_pulse_hw ? (d_pulse_hw + (size_t)p * dw) : nullptr;
            int chosen = scar_dev_biorth_commit_slot_block256(
                kp, vp, hwp, surp, p, s_base, m_bkt, dk, db, dw,
                b_keys, b_vals, b_wanc, b_sal, b_val,
                d_b_wslot, d_b_ev_key, d_b_ev_val, d_b_ev_valid, tid
            );
            if (chosen >= 0) {
                scar_biorth_refresh_duals_2e_block256<true>(
                    b_keys, b_duals, b_val, s_base, m_bkt, dk, SCAR_BIORTH_LAMBDA_DEFAULT_F64,
                    s_chol, s_row_exp, s_bio_y, tid, warp, lane
                );
            }
        }
    }
}

/* Wave 7A-1b Stage F2: Massively Parallel (max_P CTAs) Bus Fusion + Zero-Preserving Saturation!
 * Applies global h_gate unpacked from d_bio_max_pack on-the-fly over un-gated d_bio_raw. */
__global__ void scar_bus_fuse_parallel_kernel(
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_wy_out,         /* [max_P, db] */
    const float* __restrict__ d_ring_out,       /* [max_P, db] or NULL */
    const float* __restrict__ d_bio_raw,        /* [max_P, db] or NULL */
    const uint64_t* __restrict__ d_bio_max_pack,/* [max_P] or NULL */
    const float* __restrict__ d_tri_out,        /* [max_P, db] or NULL */
    const float* __restrict__ d_uscar_delta,    /* [max_P, db] or NULL */
    const float* __restrict__ d_head_scalars,   /* [16] */
    float* __restrict__ d_bus_ctx_out,          /* [max_P, db] */
    float* __restrict__ d_sat_inv_save,         /* [max_P] or NULL */
    uint32_t B,
    uint32_t max_P,
    uint32_t db
) {
    uint32_t p = blockIdx.x;
    if (p >= max_P || d_bus_ctx_out == nullptr) return;
    if (scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p) >= B) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    float tier_w0 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_WY])     : scar_core_default_head_scalar_f32(SCAR_HS_TIER_WY, 0);
    float tier_w1 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_RING])   : scar_core_default_head_scalar_f32(SCAR_HS_TIER_RING, 0);
    float tier_w2 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_BIORTH]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_BIORTH, 0);
    float h_gate  = (d_bio_max_pack != nullptr) ? scar_dev_biorth_unpack_max_u64(d_bio_max_pack[p], nullptr, nullptr) : 0.0f;

    const float* wy_p   = d_wy_out      ? (d_wy_out      + (size_t)p * db) : nullptr;
    const float* ring_p = d_ring_out    ? (d_ring_out    + (size_t)p * db) : nullptr;
    const float* bio_p  = d_bio_raw     ? (d_bio_raw     + (size_t)p * db) : nullptr;
    const float* tri_p  = d_tri_out     ? (d_tri_out     + (size_t)p * db) : nullptr;
    const float* usc_p  = d_uscar_delta ? (d_uscar_delta + (size_t)p * db) : nullptr;
    float* bus_dst      = d_bus_ctx_out + (size_t)p * db;

    double raw_n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        float t0_v  = (tier_w0 != 0.0f && wy_p != nullptr)   ? scar_dev_sanitize(tier_w0 * scar_dev_sanitize(wy_p[d])) : 0.0f;
        float t1_v  = (tier_w1 != 0.0f && ring_p != nullptr) ? scar_dev_sanitize(tier_w1 * scar_dev_sanitize(ring_p[d])) : 0.0f;
        float bio_d = (h_gate > 0.0f && bio_p != nullptr)    ? scar_dev_sanitize(h_gate * scar_dev_sanitize(bio_p[d])) : 0.0f;
        float t2_v  = (tier_w2 != 0.0f)                      ? scar_dev_sanitize(tier_w2 * bio_d) : 0.0f;
        float tri_d = (tri_p != nullptr)                     ? (SCAR_TRICOMPASS_BUS_MIX_F32 * scar_dev_sanitize(tri_p[d])) : 0.0f;
        float usc_v = (usc_p != nullptr)                     ? scar_dev_sanitize(usc_p[d]) : 0.0f;
        float rv    = scar_dev_sanitize(t0_v + t1_v + t2_v + tri_d + usc_v);
        bus_dst[d]  = rv;
        raw_n2 += (double)rv * (double)rv;
    }
    float sat_sc = (float)scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(raw_n2, warp, lane));
    if (tid == 0 && d_sat_inv_save != nullptr) d_sat_inv_save[p] = sat_sc;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        bus_dst[d] *= sat_sc;
    }
}

/* ============================================================================
 * 5. Device-Triggered Online RRR Cartridge Minting + Cholesky-QR2 W_fast Deflation!
 *    Strictly O(1) Memory: 0 cudaMalloc, 0 D2H syncs, delta_bytes == 0!
 * ============================================================================ */

__global__ void scar_online_rrr_check_load_and_prep_obs_kernel(
    const float* __restrict__ d_w_fast,         /* [B, G, d_sub, dk] */
    const float* __restrict__ d_biorth_wanc,    /* [B, bslots, dw] */
    const float* __restrict__ d_biorth_keys,    /* [B, bslots, dk] */
    const float* __restrict__ d_biorth_vals,    /* [B, bslots, db] */
    const uint8_t* __restrict__ d_biorth_valid, /* [B, bslots] */
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] fallback anchors if bslots sparse */
    const float* __restrict__ d_k_all,          /* [max_P, dk] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* __restrict__ d_obs_q_world,          /* [B, 32, dw] */
    float* __restrict__ d_obs_k_key,            /* [B, 32, dk] */
    float* __restrict__ d_obs_y_bus,            /* [B, 32, db] */
    int32_t* __restrict__ d_obs_count,          /* [B] (> 0 only when rho_E > theta_E!) */
    uint32_t* __restrict__ d_any_triggered,     /* [1] */
    float rrr_rho_thresh,
    uint32_t B,
    uint32_t G,
    uint32_t d_sub,
    uint32_t dk,
    uint32_t db,
    uint32_t dw,
    uint32_t bslots,
    int is_mh = 0
) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ int s_trig;
    __shared__ int s_nobs;
    __shared__ int s_slots[32];

    uint32_t w_kdim = scar_core_wy_head_key_dim(dk, is_mh);
    size_t wf_elems = (size_t)G * (size_t)d_sub * (size_t)w_kdim;
    const float* wf_b = d_w_fast + (size_t)b * wf_elems;
    double fro2 = 0.0;
    for (size_t i = (size_t)tid; i < wf_elems; i += 128ULL) {
        float v = scar_dev_sanitize(wf_b[i]);
        fro2 += (double)v * (double)v;
    }
    double fro2_tot = scar_dev_coop128_reduce_sum_f64(fro2, warp, lane);
    if (tid == 0) {
        double denom = (double)scar_core_rrr_energy_denom_ex_f32(G, d_sub, w_kdim, is_mh);
        double rho_e = fro2_tot / denom;
        s_trig = (rrr_rho_thresh > 0.0f && rho_e > (double)rrr_rho_thresh) ? 1 : 0;
        if (!s_trig) {
            d_obs_count[b] = 0;
        }
    }
    __syncthreads();
    if (!s_trig) {
        float* z_q = d_obs_q_world + (size_t)b * 32ULL * dw;
        size_t z_len = 32ULL * (size_t)dw;
        for (size_t idx = (size_t)tid; idx < z_len; idx += 128u) z_q[idx] = 0.0f;
        return;
    }

    /* Collect up to 32 valid biorthogonal shock anchors (supplemented by recent pulses if < 8 or bslots == 0) */
    if (tid == 0) {
        const uint8_t* bval = (bslots > 0u && d_biorth_valid) ? (d_biorth_valid + (size_t)b * bslots) : nullptr;
        int cnt = 0;
        if (bval) {
            for (uint32_t s = 0u; s < bslots && cnt < 32; ++s) {
                if (bval[s]) s_slots[cnt++] = (int)s;
            }
        }
        int32_t p0 = d_pulse_offsets[b];
        int32_t p1 = d_pulse_offsets[b + 1u];
        for (int32_t p = p1 - 1; p >= p0 && cnt < 16; --p) {
            s_slots[cnt++] = -1 - (int)p; /* negative encodes pulse index p */
        }
        s_nobs = cnt;
        d_obs_count[b] = cnt;
        if (cnt > 0) atomicAdd(d_any_triggered, 1u);
    }
    __syncthreads();

    int n_obs = s_nobs;
    for (int i = n_obs; i < 32; ++i) {
        float* z_qi = d_obs_q_world + ((size_t)b * 32ULL + (size_t)i) * dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) z_qi[d] = 0.0f;
    }
    __syncthreads();
    #pragma unroll 1
    for (int i = 0; i < n_obs; ++i) {
        int code = s_slots[i];
        float* dst_q = d_obs_q_world + ((size_t)b * 32ULL + (size_t)i) * dw;
        float* dst_k = d_obs_k_key   + ((size_t)b * 32ULL + (size_t)i) * dk;
        float* dst_y = d_obs_y_bus   + ((size_t)b * 32ULL + (size_t)i) * db;

        if (code >= 0) {
            uint32_t s = (uint32_t)code;
            const float* sw = d_biorth_wanc + ((size_t)b * bslots + s) * dw;
            const float* sk = d_biorth_keys + ((size_t)b * bslots + s) * dk;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dst_q[d] = scar_dev_sanitize(sw[d]);
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) dst_k[d] = scar_dev_sanitize(sk[d]);
        } else {
            int32_t p = -1 - code;
            const float* sw = d_pulse_hw + (size_t)p * dw;
            const float* sk = d_k_all + (size_t)p * dk;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dst_q[d] = scar_dev_sanitize(sw[d]);
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) dst_k[d] = scar_dev_sanitize(sk[d]);
        }
        __syncthreads();
        {
            double qn2 = 0.0, kn2 = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) qn2 += (double)dst_q[d] * (double)dst_q[d];
            double q_tot = scar_dev_coop128_reduce_sum_f64(qn2, warp, lane);
            double inv_q = scar_cap_inv_norm_f64(q_tot, (double)SCAR_STATE_UNIT_N2_MAX_F32);
            if (inv_q < 1.0) {
                for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dst_q[d] = (float)((double)dst_q[d] * inv_q);
            }
            if (is_mh != 0) {
                for (uint32_t h = (uint32_t)warp; h < G; h += 4u) {
                    uint32_t off = h * SCAR_MH_HEAD_DIM;
                    uint32_t i0 = off + (uint32_t)lane;
                    uint32_t i1 = i0 + 32u;
                    float k0 = dst_k[i0], k1 = dst_k[i1];
                    scar_dev_warp_unit64_f32(k0, k1);
                    dst_k[i0] = k0;
                    dst_k[i1] = k1;
                }
            } else {
                for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) kn2 += (double)dst_k[d] * (double)dst_k[d];
                double k_tot = scar_dev_coop128_reduce_sum_f64(kn2, warp, lane);
                double inv_k = scar_cap_inv_norm_f64(k_tot, (double)SCAR_STATE_UNIT_N2_MAX_F32);
                if (inv_k < 1.0) {
                    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) dst_k[d] = (float)((double)dst_k[d] * inv_k);
                }
            }
        }
        __syncthreads();

        /* Target Y_bus = W_fast[b] @ k_obs + 0.35 * biorth_val (block-diagonal 64x64 in MH mode; tiled SMEM in legacy) */
        if (is_mh != 0) {
            for (uint32_t gs = (uint32_t)tid; gs < db; gs += 128u) {
                uint32_t g_idx = (d_sub > 0u) ? (gs / d_sub) : 0u;
                uint32_t s_idx = gs - g_idx * d_sub;
                uint32_t k_off = scar_core_wy_head_key_off(g_idx, 1);
                const float* w_row = wf_b + (size_t)gs * (size_t)w_kdim;
                double wk = 0.0;
                for (uint32_t j = 0u; j < w_kdim; ++j) {
                    wk += (double)scar_dev_sanitize(w_row[j]) * (double)dst_k[k_off + j];
                }
                uint32_t ch = scar_wy_bus_channel_ex(db, G, d_sub, g_idx, s_idx, 1);
                if (code >= 0) {
                    wk = 0.65 * wk + 0.35 * (double)scar_dev_sanitize(d_biorth_vals[((size_t)b * bslots + (uint32_t)code) * db + ch]);
                }
                dst_y[ch] = scar_dev_clamp_f64_to_f32(wk);
            }
            __syncthreads();
        } else {
            __shared__ float s_k_tile[256];
            uint32_t gs_lim = (db > 0u) ? (((db - 1u) & ~127u) + 128u) : 0u;
            #pragma unroll 1
            for (uint32_t gs0 = 0u; gs0 < gs_lim; gs0 += 128u) {
                uint32_t gs = gs0 + (uint32_t)tid;
                double wk = 0.0;
                #pragma unroll 1
                for (uint32_t d0 = 0u; d0 < dk; d0 += 256u) {
                    uint32_t d_cnt = (d0 + 256u <= dk) ? 256u : (dk - d0);
                    for (uint32_t j = (uint32_t)tid; j < d_cnt; j += 128u) {
                        s_k_tile[j] = dst_k[d0 + j];
                    }
                    __syncthreads();
                    if (gs < db) {
                        const float* w_row = wf_b + (size_t)gs * dk + (size_t)d0;
                        for (uint32_t j = 0u; j < d_cnt; ++j) {
                            wk += (double)scar_dev_sanitize(w_row[j]) * (double)s_k_tile[j];
                        }
                    }
                    __syncthreads();
                }
                if (gs < db) {
                    uint32_t g_idx = (d_sub > 0u) ? (gs / d_sub) : 0u;
                    uint32_t s_idx = gs - g_idx * d_sub;
                    uint32_t ch = scar_wy_bus_channel_ex(db, G, d_sub, g_idx, s_idx, 0);
                    if (code >= 0) {
                        wk = 0.65 * wk + 0.35 * (double)scar_dev_sanitize(d_biorth_vals[((size_t)b * bslots + (uint32_t)code) * db + ch]);
                    }
                    dst_y[ch] = scar_dev_clamp_f64_to_f32(wk);
                }
            }
        }
    }
}

/* Address-space-preserving 128T Cholesky-QR2 orthogonal deflation W_fast <- 0.55 * W_fast (I - V_k V_k^T) */
SCAR_DEV void scar_dev_rrr_qr_deflate_work128(
    float* vk_work,
    const float* k_b,
    float* wf_b,
    uint32_t dk,
    uint32_t db,
    int k_def,
    int tid,
    uint32_t k_stride = 0u,
    uint32_t k_col_off = 0u
) {
    if (vk_work == nullptr || k_b == nullptr || wf_b == nullptr || dk == 0u || k_def <= 0 || k_def > 8) {
        return;
    }
    const uint32_t ks = (k_stride > 0u) ? k_stride : dk;
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        for (int j = 0; j < k_def; ++j) {
            vk_work[(size_t)d * (size_t)k_def + (size_t)j] = scar_dev_sanitize(k_b[(size_t)j * (size_t)ks + (size_t)k_col_off + (size_t)d]);
        }
    }
    __syncthreads();
    scar_dev_cholesky_qr2_tall(vk_work, (int)dk, k_def, tid);

    for (uint32_t c = (uint32_t)tid; c < db; c += 128u) {
        float* w_row = wf_b + (size_t)c * (size_t)dk;
        double proj[8];
        for (int j = 0; j < k_def; ++j) {
            double dp = 0.0;
            for (uint32_t d = 0u; d < dk; ++d) {
                dp += (double)scar_dev_sanitize(w_row[d]) * (double)scar_dev_sanitize(vk_work[(size_t)d * (size_t)k_def + (size_t)j]);
            }
            proj[j] = dp;
        }
        for (uint32_t d = 0u; d < dk; ++d) {
            double wd = (double)scar_dev_sanitize(w_row[d]);
            for (int j = 0; j < k_def; ++j) {
                wd -= proj[j] * (double)scar_dev_sanitize(vk_work[(size_t)d * (size_t)k_def + (size_t)j]);
            }
            w_row[d] = scar_dev_clamp_f64_to_f32(0.55 * wd);
        }
    }
    __syncthreads();
}

/* Wave 7A-1a Parallel Race-Free Online RRR (4-Stage Split: A Slot-Assign -> B Ridge+SVD Mint -> C QR2 Deflate -> D Bucket Dual Refresh) */

/* Step A (<<<1, 32>>>): Deterministic disjoint (bucket, slot) allocation + unique dirty-bucket refresh owner assignment! */
__global__ void scar_online_rrr_assign_slots_kernel(
    uint32_t* __restrict__ d_rrr_drain_count,     /* [B] incremented on trigger */
    const int32_t* __restrict__ d_obs_count,      /* [B] */
    const int32_t* __restrict__ d_route_bkts,     /* [B, 2] */
    ScarCudaUscarMirror uscar,
    int32_t* __restrict__ d_assign_bkt,           /* [B] output: bucket id or -1 */
    int32_t* __restrict__ d_assign_slot,          /* [B] output: leaf slot or -1 */
    uint32_t* __restrict__ d_bkt_refresh_owner,   /* [B] output: 1 iff last surviving writer for d_assign_bkt[b] */
    uint32_t B,
    const uint32_t* __restrict__ d_any_triggered = nullptr
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (d_any_triggered != nullptr && d_any_triggered[0] == 0u) return;

    for (uint32_t b = 0u; b < B; ++b) {
        d_assign_bkt[b] = -1;
        d_assign_slot[b] = -1;
        d_bkt_refresh_owner[b] = 0u;
    }
    if (uscar.num_buckets == 0u || uscar.max_leaf_cap == 0u) return;
    uint32_t cap_eff = (uscar.max_leaf_cap <= 64u) ? uscar.max_leaf_cap : 64u;

    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        if (d_obs_count[b] <= 0) continue;
        int tb = d_route_bkts[(size_t)b * 2ULL + 0ULL];
        if (tb < 0 || (uint32_t)tb >= uscar.num_buckets) {
            tb = (int)((d_rrr_drain_count[b] + b) % uscar.num_buckets);
        }

        uint64_t used_mask = 0ULL;
        for (uint32_t prev = 0u; prev < b; ++prev) {
            if (d_assign_bkt[prev] == tb && d_assign_slot[prev] >= 0) {
                used_mask |= (1ULL << (uint32_t)d_assign_slot[prev]);
            }
        }

        uint32_t lc = uscar.d_bucket_counts[tb];
        uint32_t slot = 0u;
        if (lc < cap_eff) {
            slot = lc;
            uscar.d_bucket_counts[tb] = lc + 1u;
        } else {
            uint32_t start = d_rrr_drain_count[b] % cap_eff;
            bool found = false;
            /* 1. Prefer an unclaimed wiped (0x00) slot */
            for (uint32_t s = 0u; s < cap_eff; ++s) {
                if (((used_mask >> s) & 1ULL) == 0ULL &&
                    (uscar.d_bucket_flags[(size_t)tb * (size_t)uscar.max_leaf_cap + (size_t)s] & USCAR_FLAG_WIPED_0X00) != 0u) {
                    slot = s;
                    found = true;
                    break;
                }
            }
            /* 2. Else probe around cap_eff from round-robin start for an unclaimed slot */
            if (!found) {
                for (uint32_t k = 0u; k < cap_eff; ++k) {
                    uint32_t cand = (start + k) % cap_eff;
                    if (((used_mask >> cand) & 1ULL) == 0ULL) {
                        slot = cand;
                        found = true;
                        break;
                    }
                }
            }
            /* 3. Pigeonhole (> cap_eff batches routed to same full bucket): supersede earlier claimant (0 race!) */
            if (!found) {
                slot = start;
                for (uint32_t prev = 0u; prev < b; ++prev) {
                    if (d_assign_bkt[prev] == tb && d_assign_slot[prev] == (int32_t)slot) {
                        d_assign_bkt[prev] = -1;
                        d_assign_slot[prev] = -1;
                    }
                }
            }
        }
        d_rrr_drain_count[b] += 1u;
        d_assign_bkt[b] = tb;
        d_assign_slot[b] = (int32_t)slot;
    }

    /* Commit deterministic cartridge hashes & mark unique last-writer owner per touched bucket */
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int tb = d_assign_bkt[b];
        int32_t sl = d_assign_slot[b];
        if (tb < 0 || sl < 0) continue;
        uint64_t mint_seq = (uint64_t)(uscar.d_total_minted[0] + 1u);
        uscar.d_total_minted[0] = (uint32_t)mint_seq;
        size_t sg_new = (size_t)tb * (size_t)uscar.max_leaf_cap + (size_t)sl;
        uint64_t chash = scar_splitmix64(0x5553434152525252ULL ^ ((uint64_t)sg_new << 32) ^ mint_seq);
        if (chash == 0ULL) chash = 1ULL;
        if (uscar.d_bucket_cart_hash) uscar.d_bucket_cart_hash[sg_new] = chash;
        if (uscar.d_bucket_doc_hash)  uscar.d_bucket_doc_hash[sg_new]  = scar_splitmix64(chash);

        uint32_t is_last = 1u;
        for (uint32_t nxt = b + 1u; nxt < B; ++nxt) {
            if (d_assign_bkt[nxt] == tb && d_assign_slot[nxt] >= 0) {
                is_last = 0u;
                break;
            }
        }
        d_bkt_refresh_owner[b] = is_last;
    }
}

/* Step B (<<<B, 128>>>): Parallel Dual Woodbury Ridge + One-Sided Jacobi SVD -> Disjoint USCARv2 Cartridge Mint! */
__global__ void scar_online_rrr_mint_batch_kernel(
    const float* __restrict__ d_obs_q_world,    /* [B, 32, dw] */
    const float* __restrict__ d_obs_y_bus,      /* [B, 32, db] */
    const float* __restrict__ d_obs_uscar_pred, /* [B, 32, db] */
    const int32_t* __restrict__ d_obs_count,    /* [B] */
    const int32_t* __restrict__ d_assign_bkt,   /* [B] */
    const int32_t* __restrict__ d_assign_slot,  /* [B] */
    ScarCudaUscarMirror uscar,
    float* __restrict__ d_svd_work_u,           /* [B, db, 16] */
    uint32_t B,
    uint32_t db,
    uint32_t dw,
    const uint32_t* __restrict__ d_any_triggered = nullptr
) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    if (d_any_triggered != nullptr && d_any_triggered[0] == 0u) return;

    int tb = d_assign_bkt[b];
    int32_t sl = d_assign_slot[b];
    int n_obs = d_obs_count[b];
    if (tb < 0 || sl < 0 || n_obs <= 0) return;
    if (n_obs > 16) n_obs = 16;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ double s_gdual[16 * 16];
    __shared__ double s_alpha[16 * 16];
    __shared__ double s_wq[16];
    __shared__ float  s_sing[16];
    __shared__ float  s_vmat[16 * 16];

    const float* q_b = d_obs_q_world    + (size_t)b * 32ULL * dw;
    const float* y_b = d_obs_y_bus      + (size_t)b * 32ULL * db;
    const float* u_b = d_obs_uscar_pred + (size_t)b * 32ULL * db;

    size_t slot_g = (size_t)tb * (size_t)uscar.max_leaf_cap + (size_t)sl;
    float* dst_pole = uscar.d_bucket_poles + slot_g * dw;
    float* dst_a    = uscar.d_cart_a + slot_g * (size_t)uscar.max_rank * dw;
    float* dst_b    = uscar.d_cart_b + slot_g * (size_t)db * (size_t)uscar.max_rank;

    /* 1. Compute unit domain pole directly in dst_pole = unit_2e(sum_i unit_2e(q_b[i])) */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dst_pole[d] = 0.0f;
    __syncthreads();
    #pragma unroll 1
    for (int i = 0; i < n_obs; ++i) {
        const float* qi = q_b + (size_t)i * dw;
        double q2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) { float v = scar_dev_sanitize(qi[d]); q2 += (double)v * (double)v; }
        double inv_qi = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(q2, warp, lane));
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dst_pole[d] += (float)((double)scar_dev_sanitize(qi[d]) * inv_qi);
        __syncthreads();
    }
    double p2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) p2 += (double)dst_pole[d] * (double)dst_pole[d];
    double inv_p = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(p2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        dst_pole[d] = (inv_p > 0.0) ? (float)((double)dst_pole[d] * inv_p) : ((d == 0u) ? 1.0f : 0.0f);
    }
    __syncthreads();

    /* 2. Dual Woodbury Ridge Regression */
    #pragma unroll 1
    for (int i = 0; i < n_obs; ++i) {
        #pragma unroll 1
        for (int j = 0; j <= i; ++j) {
            double d_ij = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                d_ij += (double)scar_dev_sanitize(q_b[(size_t)i * dw + d]) *
                        (double)scar_dev_sanitize(q_b[(size_t)j * dw + d]);
            }
            double g = scar_dev_coop128_reduce_sum_f64(d_ij, warp, lane);
            if (tid == 0) {
                if (i == j) g += 1e-2;
                s_gdual[i * n_obs + j] = g;
                s_gdual[j * n_obs + i] = g;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        for (int i = 0; i < n_obs; ++i) {
            for (int j = 0; j < n_obs; ++j) s_alpha[i * n_obs + j] = (i == j) ? 1.0 : 0.0;
        }
        scar_dev_spd_cholesky_factor_auto_f64(s_gdual, (uint32_t)n_obs, SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64);
        for (int i = 0; i < n_obs; ++i) {
            double diag = s_gdual[i * n_obs + i];
            for (int col = 0; col <= i; ++col) {
                double sum = (i == col) ? 1.0 : 0.0;
                for (int p = col; p < i; ++p) sum -= s_gdual[i * n_obs + p] * s_alpha[p * n_obs + col];
                double val = sum / diag;
                s_alpha[i * n_obs + col] = scar_isfinite_f64(val) ? val : 0.0;
            }
        }
    }
    __syncthreads();

    float* m_bus = d_svd_work_u + (size_t)b * (size_t)db * 16ULL;
    for (uint32_t c = (uint32_t)tid; c < db; c += 128u) {
        for (int i = 0; i < n_obs; ++i) {
            double sum = 0.0;
            for (int j = 0; j <= i; ++j) {
                double y_res = (double)scar_dev_sanitize(y_b[(size_t)j * db + c]) -
                               (double)scar_dev_sanitize(u_b[(size_t)j * db + c]);
                sum += y_res * s_alpha[i * n_obs + j];
            }
            m_bus[(size_t)c * n_obs + i] = scar_dev_clamp_f64_to_f32(sum);
        }
    }
    __syncthreads();

    scar_dev_jacobi_svd_cols16(m_bus, s_sing, s_vmat, (int)db, n_obs, tid);

    uint16_t r_use = uscar.max_rank;
    if (r_use > (uint16_t)n_obs) r_use = (uint16_t)n_obs;
    if (r_use > (uint16_t)dw)    r_use = (uint16_t)dw;
    if (r_use > (uint16_t)db)    r_use = (uint16_t)db;

    /* 3. Write cartridge A_cart, B_cart, and metadata */
    #pragma unroll 1
    for (uint16_t k = 0u; k < r_use; ++k) {
        if (tid < n_obs) {
            int j = tid;
            double acc = 0.0;
            for (int i = j; i < n_obs; ++i) {
                acc += (double)scar_dev_sanitize(s_vmat[i * n_obs + k]) * s_alpha[i * n_obs + j];
            }
            s_wq[j] = acc;
        }
        __syncthreads();
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double ad = 0.0;
            for (int j = 0; j < n_obs; ++j) {
                ad += s_wq[j] * (double)scar_dev_sanitize(q_b[(size_t)j * dw + d]);
            }
            dst_a[(size_t)k * dw + d] = scar_dev_clamp_f64_to_f32(ad);
        }
        __syncthreads();
    }
    for (uint32_t c = (uint32_t)tid; c < db; c += 128u) {
        for (uint16_t k = 0u; k < uscar.max_rank; ++k) {
            dst_b[(size_t)c * uscar.max_rank + k] = (k < r_use)
                ? scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(m_bus[(size_t)c * n_obs + k]) * (double)scar_dev_sanitize(s_sing[k]))
                : 0.0f;
        }
    }
    if (tid == 0) {
        uscar.d_bucket_kappa[slot_g] = SCAR_USCAR_DEFAULT_KAPPA_F32;
        uscar.d_bucket_flags[slot_g] = USCAR_FLAG_E8_POLE;
        uscar.d_bucket_r_eff[slot_g] = r_use;
    }
}

/* Step C (<<<dim3(B, IsMh ? G : 1), 128>>>): Parallel Orthogonal Deflation W_fast[b,g] <- W_fast[b,g] (I - V_k V_k^T)! */
template <bool IsMh>
__global__ void scar_online_rrr_deflate_wfast_kernel(
    float* __restrict__ d_w_fast,               /* [B, G, d_sub, w_kdim] deflated in-place! */
    float* d_obs_k_key,                         /* [B, 32, dk] (rows 16..31 used only when !IsMh && dk*k_def > 8192) */
    const int32_t* __restrict__ d_obs_count,    /* [B] */
    uint32_t B,
    uint32_t G,
    uint32_t d_sub,
    uint32_t dk,
    uint32_t db,
    const uint32_t* __restrict__ d_any_triggered = nullptr
) {
    uint32_t b = blockIdx.x;
    uint32_t g = IsMh ? blockIdx.y : 0u;
    if (b >= B || (IsMh && g >= G)) return;
    if (d_any_triggered != nullptr && d_any_triggered[0] == 0u) return;

    int n_obs = d_obs_count[b];
    if (n_obs <= 0) return;
    if (n_obs > 16) n_obs = 16;

    int k_def = (n_obs <= 8) ? n_obs : 8;
    const uint32_t w_kdim = IsMh ? SCAR_MH_HEAD_DIM : dk;
    if ((uint32_t)k_def > w_kdim) k_def = (int)w_kdim;
    if (k_def <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    __shared__ float s_vk_qr[8192]; /* 32 KiB pure .shared */
    float* k_b  = d_obs_k_key + (size_t)b * 32ULL * dk;
    float* wf_b = d_w_fast + (size_t)b * (size_t)db * (size_t)w_kdim;

    if constexpr (IsMh) {
        uint32_t k_off = scar_core_wy_head_key_off(g, 1);
        float* wf_g = wf_b + (size_t)g * (size_t)d_sub * (size_t)w_kdim;
        scar_dev_rrr_qr_deflate_work128(s_vk_qr, k_b, wf_g, w_kdim, d_sub, k_def, tid, dk, k_off);
    } else if ((size_t)dk * (size_t)k_def <= 8192ULL) {
        scar_dev_rrr_qr_deflate_work128(s_vk_qr, k_b, wf_b, dk, db, k_def, tid);
    } else {
        scar_dev_rrr_qr_deflate_work128(k_b + 16ULL * (size_t)dk, k_b, wf_b, dk, db, k_def, tid);
    }
}

/* Step D (<<<B, 128>>>): Unique-Owner Dirty-Bucket 2^E Dual Pole & Self-Gain Refresh (0 B .local stack via s_ycol[64][33]!) */
__global__ void scar_online_rrr_refresh_bucket_duals_kernel(
    const int32_t* __restrict__ d_assign_bkt,         /* [B] */
    const uint32_t* __restrict__ d_bkt_refresh_owner, /* [B] 1 iff sole owner for d_assign_bkt[b] */
    ScarCudaUscarMirror uscar,
    uint32_t B,
    uint32_t dw,
    const uint32_t* __restrict__ d_any_triggered = nullptr
) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    if (d_any_triggered != nullptr && d_any_triggered[0] == 0u) return;
    if (d_bkt_refresh_owner[b] == 0u) return;

    int tb = d_assign_bkt[b];
    if (tb < 0 || (uint32_t)tb >= uscar.num_buckets) return;
    uint32_t cap_eff = (uscar.max_leaf_cap <= 64u) ? uscar.max_leaf_cap : 64u;
    uint32_t lc = uscar.d_bucket_counts[tb];
    if (lc > cap_eff) lc = cap_eff;
    if (lc == 0u) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    /* Pure .shared SRAM: 16,640 + 16,896 + 256 = 33,792 B (33.0 KiB <= 48 KiB) -> 0 B .local stack! */
    __shared__ double  s_gdual[2080];
    __shared__ double  s_ycol[64][33];
    __shared__ int32_t s_uscar_exp[64];

    const float* bkt_poles = uscar.d_bucket_poles + (size_t)tb * (size_t)uscar.max_leaf_cap * dw;
    float*       bkt_duals = uscar.d_bucket_dual_poles + (size_t)tb * (size_t)uscar.max_leaf_cap * dw;
    float*       bkt_gains = uscar.d_bucket_self_gain + (size_t)tb * (size_t)uscar.max_leaf_cap;
    const uint32_t* bkt_flgs = uscar.d_bucket_flags + (size_t)tb * (size_t)uscar.max_leaf_cap;
    double lam_u = (scar_isfinite_f32(uscar.biorth_lambda) && uscar.biorth_lambda > SCAR_BIORTH_LAMBDA_MIN_F32)
        ? (double)uscar.biorth_lambda : SCAR_BIORTH_LAMBDA_DEFAULT_F64;

    for (uint32_t i = (uint32_t)warp; i < lc; i += 4u) {
        int ai = ((bkt_flgs[i] & USCAR_FLAG_WIPED_0X00) == 0u);
        int32_t er = ai ? scar_dev_biorth_row_exp_2e_warp_f32(bkt_poles + (size_t)i * dw, dw, lane) : SCAR_BIORTH_INACTIVE_EXP;
        if (lane == 0) s_uscar_exp[i] = er;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t i = 0u; i < lc; ++i) {
        int32_t ei = s_uscar_exp[i];
        int ai = (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR);
        double si = ai ? scar_pow2_exact_f64(-ei) : 0.0;
        uint32_t row_tri = (i * (i + 1u)) >> 1;
        #pragma unroll 1
        for (uint32_t j = 0u; j <= i; ++j) {
            int32_t ej = s_uscar_exp[j];
            int aj = (ej > SCAR_BIORTH_ACTIVE_EXP_FLOOR);
            uint32_t col_tri = (j * (j + 1u)) >> 1;
            double g_ij = 0.0;
            if (ai && aj) {
                double sj = scar_pow2_exact_f64(-ej);
                for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                    double qi = (double)scar_core_sanitize_f32(bkt_poles[(size_t)i * dw + d]) * si;
                    double qj = (double)scar_core_sanitize_f32(bkt_poles[(size_t)j * dw + d]) * sj;
                    g_ij += qi * qj;
                }
                g_ij = scar_dev_coop128_reduce_sum_f64(g_ij, warp, lane);
                if (i == j) g_ij += lam_u;
            } else if (i == j) {
                g_ij = 1.0;
            }
            if (tid == 0) {
                double sum = scar_isfinite_f64(g_ij) ? g_ij : 0.0;
                for (uint32_t p = 0u; p < j; ++p) sum -= s_gdual[row_tri + p] * s_gdual[col_tri + p];
                if (i == j) {
                    double diag = (scar_isfinite_f64(sum) && sum > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64)
                        ? sqrt(sum) : SCAR_BIORTH_CHOL_DIAG_MIN_F64;
                    s_gdual[row_tri + j] = (scar_isfinite_f64(diag) && diag > 0.0) ? diag : SCAR_BIORTH_CHOL_DIAG_MIN_F64;
                } else {
                    double val = sum / s_gdual[col_tri + j];
                    s_gdual[row_tri + j] = scar_isfinite_f64(val) ? val : 0.0;
                }
            }
            __syncthreads();
        }
    }

    /* Zero-stack FP64 triangular solve over 32 columns at a time inside s_ycol[64][33] (0 barriers inside if (tid < 32)!) */
    if (tid < 32) {
        const int col = tid;
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dw; d += 32u) {
            for (uint32_t i = 0u; i < lc; ++i) {
                uint32_t row_tri = (i * (i + 1u)) >> 1;
                int32_t ei = s_uscar_exp[i];
                double sv = (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR)
                    ? ((double)scar_core_sanitize_f32(bkt_poles[(size_t)i * dw + d]) * scar_pow2_exact_f64(-ei))
                    : 0.0;
                for (uint32_t p = 0u; p < i; ++p) sv -= s_gdual[row_tri + p] * s_ycol[p][col];
                s_ycol[i][col] = sv / s_gdual[row_tri + i];
            }
            for (int i = (int)lc - 1; i >= 0; --i) {
                uint32_t ui = (uint32_t)i;
                uint32_t diag_tri = ((ui * (ui + 1u)) >> 1) + ui;
                int32_t ei = s_uscar_exp[ui];
                double sv = s_ycol[ui][col];
                for (uint32_t p = ui + 1u; p < lc; ++p) sv -= s_gdual[((p * (p + 1u)) >> 1) + ui] * s_ycol[p][col];
                double yv = sv / s_gdual[diag_tri];
                s_ycol[ui][col] = yv;
                bkt_duals[(size_t)ui * dw + d] = (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR)
                    ? scar_clamp_f64_to_f32(yv * scar_pow2_exact_f64(-ei))
                    : 0.0f;
            }
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t i = 0u; i < lc; ++i) {
        int32_t ei = s_uscar_exp[i];
        int ai = (ei > SCAR_BIORTH_ACTIVE_EXP_FLOOR);
        double sg = 0.0;
        if (ai) {
            double si = scar_pow2_exact_f64(-ei);
            double inv_si = scar_pow2_exact_f64(ei);
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                double qi = (double)scar_core_sanitize_f32(bkt_poles[(size_t)i * dw + d]) * si;
                double yi = (double)scar_core_sanitize_f32(bkt_duals[(size_t)i * dw + d]) * inv_si;
                sg += qi * yi;
            }
            sg = scar_dev_coop128_reduce_sum_f64(sg, warp, lane);
        }
        if (tid == 0) bkt_gains[i] = ai ? fmaxf(scar_clamp_f64_to_f32(sg), SCAR_BIORTH_SELF_GAIN_MIN_F32) : 0.0f;
        __syncthreads();
    }
}

/* ============================================================================
 * 6. Connected Analytical Backward Kernels for SCache Fusion, Tri-Compass, & QKV Prep
 * ============================================================================ */

__global__ void scar_bus_fusion_bwd_kernel(
    const float* __restrict__ d_grad_bus_ctx,   /* [max_P, db] */
    const float* __restrict__ d_bus_ctx,        /* [max_P, db] */
    const float* __restrict__ d_sat_inv,        /* [max_P] */
    const float* __restrict__ d_wy_out,         /* [max_P, db] */
    const float* __restrict__ d_ring_out,       /* [max_P, db] or NULL */
    const float* __restrict__ d_bio_out,        /* [max_P, db] or NULL */
    const float* __restrict__ d_head_scalars,   /* [16] */
    const uint32_t* __restrict__ d_T_pulsos,    /* [1] */
    float* __restrict__ d_grad_wy_out,          /* [max_P, db] */
    float* __restrict__ d_grad_tri_out,         /* [max_P, db] */
    float* __restrict__ d_grad_hscalars_accum,  /* [16] or NULL */
    uint32_t max_P,
    uint32_t db,
    float* __restrict__ d_drv_out = nullptr,    /* [max_P, db] post-saturation grad for Ring & DualWheel bwd */
    const uint64_t* __restrict__ d_bio_max_pack = nullptr /* [max_P] non-null when d_bio_out is un-gated d_bio_raw */
) {
    uint32_t p = blockIdx.x;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    if (p >= max_P) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    if (p >= n_p) {
        for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
            d_grad_wy_out[(size_t)p * db + d] = 0.0f;
            if (d_grad_tri_out) d_grad_tri_out[(size_t)p * db + d] = 0.0f;
            if (d_drv_out)      d_drv_out[(size_t)p * db + d] = 0.0f;
        }
        return;
    }

    float tier_w0 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_WY]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_WY, 0);
    float bio_hgate = (d_bio_max_pack != nullptr) ? scar_dev_biorth_unpack_max_u64(d_bio_max_pack[p], nullptr, nullptr) : 1.0f;
    const float* gb = d_grad_bus_ctx + (size_t)p * db;
    const float* bs = d_bus_ctx + (size_t)p * db;
    float sat_sc = d_sat_inv ? d_sat_inv[p] : 1.0f;

    double dot_gb = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        dot_gb += (double)scar_dev_sanitize(gb[d]) * (double)bs[d];
    }
    double d_dot = scar_dev_coop128_reduce_sum_f64(dot_gb, warp, lane);
    double d_sat_sc = (double)scar_dev_sanitize(sat_sc);

    double g_w0 = 0.0, g_w1 = 0.0, g_w2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        double drv_d = ((double)scar_dev_sanitize(gb[d]) - d_dot * (double)scar_dev_sanitize(bs[d])) * d_sat_sc;
        float drv = scar_dev_clamp_f64_to_f32(drv_d);
        d_grad_wy_out[(size_t)p * db + d] = scar_dev_sanitize(tier_w0 * drv);
        if (d_grad_tri_out) d_grad_tri_out[(size_t)p * db + d] = scar_dev_sanitize(SCAR_TRICOMPASS_BUS_MIX_F32 * drv);
        if (d_drv_out)      d_drv_out[(size_t)p * db + d] = drv;
        if (d_grad_hscalars_accum) {
            g_w0 += (double)drv * (double)scar_dev_sanitize(d_wy_out[(size_t)p * db + d]);
            if (d_ring_out) g_w1 += (double)drv * (double)scar_dev_sanitize(d_ring_out[(size_t)p * db + d]);
            if (d_bio_out && bio_hgate > 0.0f) {
                g_w2 += (double)drv * ((double)bio_hgate * (double)scar_dev_sanitize(d_bio_out[(size_t)p * db + d]));
            }
        }
    }

    if (d_grad_hscalars_accum) {
        double w0_tot = scar_dev_coop128_reduce_sum_f64(g_w0, warp, lane);
        double w1_tot = scar_dev_coop128_reduce_sum_f64(g_w1, warp, lane);
        double w2_tot = scar_dev_coop128_reduce_sum_f64(g_w2, warp, lane);
        if (tid == 0) {
            atomicAdd(&d_grad_hscalars_accum[SCAR_HS_TIER_WY],     scar_dev_sanitize((float)w0_tot));
            atomicAdd(&d_grad_hscalars_accum[SCAR_HS_TIER_RING],   scar_dev_sanitize((float)w1_tot));
            atomicAdd(&d_grad_hscalars_accum[SCAR_HS_TIER_BIORTH], scar_dev_sanitize((float)w2_tot));
        }
    }
}

/* Address-space-preserving 256T BiorthogonalDualWheel bucket pullback, eviction undo & dual refresh */
template <bool UseSmem>
SCAR_DEV void scar_dev_biorth_bwd_bucket_step256(
    float* b_keys,
    float* b_duals,
    float* b_vals,
    uint8_t* b_val,
    float* gb_keys,
    float* gb_duals,
    float* gb_vals,
    float* d_dk_inout,
    float* d_dv_inout,
    const float* d_b_ev_key,
    const float* d_b_ev_val,
    const uint8_t* d_b_ev_valid,
    int32_t p,
    uint32_t best_s,
    uint32_t s_base,
    uint32_t m_bkt,
    uint32_t dk,
    uint32_t db,
    double* chol_ptr,
    int32_t* row_exp_ptr,
    double* y_scratch_base,
    int tid,
    int warp,
    int lane
) {
    if (b_keys == nullptr || b_duals == nullptr || b_vals == nullptr || b_val == nullptr ||
        gb_keys == nullptr || gb_duals == nullptr || gb_vals == nullptr ||
        d_dk_inout == nullptr || d_dv_inout == nullptr || m_bkt == 0u || dk == 0u) {
        return;
    }
    const bool has_scratch = (chol_ptr != nullptr && row_exp_ptr != nullptr &&
                              (UseSmem ? (y_scratch_base != nullptr && m_bkt <= SCAR_BIORTH_BUCKET_SMEM_MAX) : true));

    /* Check if gb_duals in this bucket has any non-zero gradient to propagate through A_post = K K^T + 1e-3 D^2 */
    double gd_sq = 0.0;
    for (uint32_t i = 0u; i < m_bkt; ++i) {
        if (!b_val[s_base + i]) continue;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
            float gv = scar_dev_sanitize(gb_duals[(size_t)(s_base + i) * dk + d]);
            gd_sq += (double)gv * (double)gv;
        }
    }
    double gd_tot = scar_dev_coop256_reduce_sum_f64(gd_sq, warp, lane);

    if (gd_tot > 0.0 && has_scratch) {
        /* 1a & 1b. Factor per-slot 2^E equilibrated A_post and solve A_post M = G_D in-place inside gb_duals */
        scar_dev_biorth_factor_gram_2e_block256(
            b_keys, b_val, s_base, m_bkt, dk, SCAR_BIORTH_LAMBDA_DEFAULT_F64, chol_ptr, row_exp_ptr, tid, warp, lane
        );
        scar_dev_biorth_solve_2e_block256<UseSmem>(
            gb_duals, gb_duals, s_base, m_bkt, dk, chol_ptr, row_exp_ptr, y_scratch_base, tid
        );

        /* 1c. Warp-parallel Sym = B_post M^T + M B_post^T stored in chol_ptr (32 coalesced lanes/pair!) */
        uint64_t num_pairs = ((uint64_t)m_bkt * ((uint64_t)m_bkt + 1ULL)) >> 1;
        for (uint64_t pair = (uint64_t)warp; pair < num_pairs; pair += 8ULL) {
            uint32_t i = 0u, j = 0u;
            scar_dev_decode_tri_pair<false>(pair, &i, &j);
            double s_ij = 0.0;
            if (b_val[s_base + i] && b_val[s_base + j]) {
                const float* bi_p = b_duals  + (size_t)(s_base + i) * dk;
                const float* bj_p = b_duals  + (size_t)(s_base + j) * dk;
                const float* mi_p = gb_duals + (size_t)(s_base + i) * dk;
                const float* mj_p = gb_duals + (size_t)(s_base + j) * dk;
                for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                    s_ij += (double)scar_dev_sanitize(bi_p[d]) * (double)scar_dev_sanitize(mj_p[d]) +
                            (double)scar_dev_sanitize(mi_p[d]) * (double)scar_dev_sanitize(bj_p[d]);
                }
                s_ij = scar_warp_reduce_sum_f64(s_ij);
            }
            if (lane == 0) {
                chol_ptr[(size_t)i * (size_t)m_bkt + (size_t)j] = s_ij;
                if (i != j) chol_ptr[(size_t)j * (size_t)m_bkt + (size_t)i] = s_ij;
            }
        }
        __syncthreads();

        /* 1d. G_K = M - Sym * K_post -> d_dk[p] for best_s, gb_keys for earlier slots */
        for (uint32_t i = 0u; i < m_bkt; ++i) {
            if (!b_val[s_base + i]) continue;
            uint32_t sg = s_base + i;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                double gk = (double)scar_dev_sanitize(gb_duals[(size_t)sg * dk + d]);
                for (uint32_t j = 0u; j < m_bkt; ++j) {
                    if (b_val[s_base + j]) {
                        gk -= chol_ptr[(size_t)i * (size_t)m_bkt + (size_t)j] * (double)scar_dev_sanitize(b_keys[(size_t)(s_base + j) * dk + d]);
                    }
                }
                if (sg == best_s) {
                    d_dk_inout[(size_t)p * dk + d] = scar_dev_clamp_f64_to_f32(
                        (double)scar_dev_sanitize(d_dk_inout[(size_t)p * dk + d]) + gk
                    );
                } else {
                    gb_keys[(size_t)sg * dk + d] = scar_dev_clamp_f64_to_f32(
                        (double)scar_dev_sanitize(gb_keys[(size_t)sg * dk + d]) + gk
                    );
                }
            }
        }
        __syncthreads();
    }

    /* Zero dual grads (overwritten by step p write) & best_s direct grads, then restore evicted slot */
    for (uint32_t i = 0u; i < m_bkt; ++i) {
        for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
            gb_duals[(size_t)(s_base + i) * dk + d] = 0.0f;
        }
    }
    for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
        d_dk_inout[(size_t)p * dk + d] = scar_dev_clamp_f64_to_f32(
            (double)scar_dev_sanitize(d_dk_inout[(size_t)p * dk + d]) +
            (double)scar_dev_sanitize(gb_keys[(size_t)best_s * dk + d])
        );
        gb_keys[(size_t)best_s * dk + d] = 0.0f;
        b_keys[(size_t)best_s * dk + d]  = d_b_ev_key ? scar_dev_sanitize(d_b_ev_key[(size_t)p * dk + d]) : 0.0f;
    }
    for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
        d_dv_inout[(size_t)p * db + d] = scar_dev_clamp_f64_to_f32(
            (double)scar_dev_sanitize(d_dv_inout[(size_t)p * db + d]) +
            (double)scar_dev_sanitize(gb_vals[(size_t)best_s * db + d])
        );
        gb_vals[(size_t)best_s * db + d] = 0.0f;
        b_vals[(size_t)best_s * db + d]  = d_b_ev_val ? scar_dev_sanitize(d_b_ev_val[(size_t)p * db + d]) : 0.0f;
    }
    if (tid == 0) b_val[best_s] = d_b_ev_valid ? d_b_ev_valid[p] : 0u;
    __syncthreads();

    /* Refresh b_duals to pre-write B_pre via warp-parallel per-slot 2^E equilibrated Cholesky */
    if (has_scratch) {
        scar_biorth_refresh_duals_2e_block256<UseSmem>(
            b_keys, b_duals, b_val, s_base, m_bkt, dk, SCAR_BIORTH_LAMBDA_DEFAULT_F64,
            chol_ptr, row_exp_ptr, y_scratch_base, tid, warp, lane
        );
    }
}

#define SCAR_SCACHE_RB_BWD_TILE          512u  /* Tiled SMEM strip size for unified warp-parallel Ring/Biorth bwd */
#define SCAR_BIORTH_DUAL_NORM_SQ_CAP_F64 1.0e6 /* Dual-pole squared-norm cap matching 1e3 norm bound */

/* M5.13 256-thread (8-warp) Unified Tiled Warp-Parallel Exact Causal Analytical Pullback for SlidingRing &
 * BiorthogonalDualWheel (3 barriers/tier on <= 512 slots, identical tiled 8-warp path on > 512 slots!). */
__global__ void scar_bus_ring_biorth_bwd_kernel(
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_drv,            /* [max_P, db] */
    const float* __restrict__ d_ring_out,       /* [max_P, db] or NULL */
    const float* __restrict__ d_bio_out,        /* [max_P, db] or NULL */
    const float* __restrict__ d_head_scalars,   /* [16] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* d_ring_keys,                         /* [B, rl, dk] replay copy (or const when !update_state) */
    float* d_ring_vals,                         /* [B, rl, db] */
    uint8_t* d_ring_valid,                      /* [B, rl] */
    float* d_biorth_keys,                       /* [B, bslots, dk] */
    float* d_biorth_duals,                      /* [B, bslots, dk] */
    float* d_biorth_vals,                       /* [B, bslots, db] */
    uint8_t* d_biorth_valid,                    /* [B, bslots] */
    const int32_t* __restrict__ d_r_wslot,      /* [max_P] or NULL */
    const float* __restrict__ d_r_ev_key,       /* [max_P, dk] or NULL */
    const float* __restrict__ d_r_ev_val,       /* [max_P, db] or NULL */
    const uint8_t* __restrict__ d_r_ev_valid,   /* [max_P] or NULL */
    const int32_t* __restrict__ d_b_wslot,      /* [max_P] or NULL */
    const float* __restrict__ d_b_ev_key,       /* [max_P, dk] or NULL */
    const float* __restrict__ d_b_ev_val,       /* [max_P, db] or NULL */
    const uint8_t* __restrict__ d_b_ev_valid,   /* [max_P] or NULL */
    float* __restrict__ d_grad_r_keys,          /* [B, rl, dk] */
    float* __restrict__ d_grad_r_vals,          /* [B, rl, db] */
    float* __restrict__ d_grad_b_keys,          /* [B, bslots, dk] */
    float* d_grad_b_duals,                      /* [B, bslots, dk] */
    float* __restrict__ d_grad_b_vals,          /* [B, bslots, db] */
    float* __restrict__ d_dq_inout,             /* [max_P, dk] accumulated (+=) */
    float* __restrict__ d_dk_inout,             /* [max_P, dk] accumulated (+=) */
    float* __restrict__ d_dv_inout,             /* [max_P, db] accumulated (+=) */
    double* d_bio_chol_scratch,                 /* [B, slots_per_bkt^2 + 129*slots_per_bkt] when slots_per_bkt > 64 */
    uint32_t B,
    uint32_t max_P,
    uint32_t rl,
    uint32_t bslots,
    uint32_t bbuckets,
    uint32_t dk,
    uint32_t db
) {
    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    float tier_w1 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_RING])   : scar_core_default_head_scalar_f32(SCAR_HS_TIER_RING, 0);
    float tier_w2 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_BIORTH]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_BIORTH, 0);

    float* r_keys   = (rl > 0u && d_ring_keys)    ? (d_ring_keys   + (size_t)b * rl * dk) : nullptr;
    float* r_vals   = (rl > 0u && d_ring_vals)    ? (d_ring_vals   + (size_t)b * rl * db) : nullptr;
    uint8_t* r_val  = (rl > 0u && d_ring_valid)   ? (d_ring_valid  + (size_t)b * rl)      : nullptr;
    float* gr_keys  = (rl > 0u && d_grad_r_keys)  ? (d_grad_r_keys + (size_t)b * rl * dk) : nullptr;
    float* gr_vals  = (rl > 0u && d_grad_r_vals)  ? (d_grad_r_vals + (size_t)b * rl * db) : nullptr;

    float* b_keys   = (bslots > 0u && d_biorth_keys)   ? (d_biorth_keys  + (size_t)b * bslots * dk) : nullptr;
    float* b_duals  = (bslots > 0u && d_biorth_duals)  ? (d_biorth_duals + (size_t)b * bslots * dk) : nullptr;
    float* b_vals   = (bslots > 0u && d_biorth_vals)   ? (d_biorth_vals  + (size_t)b * bslots * db) : nullptr;
    uint8_t* b_val  = (bslots > 0u && d_biorth_valid)  ? (d_biorth_valid + (size_t)b * bslots)      : nullptr;
    float* gb_keys  = (bslots > 0u && d_grad_b_keys)   ? (d_grad_b_keys  + (size_t)b * bslots * dk) : nullptr;
    float* gb_duals = (bslots > 0u && d_grad_b_duals)  ? (d_grad_b_duals + (size_t)b * bslots * dk) : nullptr;
    float* gb_vals  = (bslots > 0u && d_grad_b_vals)   ? (d_grad_b_vals  + (size_t)b * bslots * db) : nullptr;

    uint32_t n_bkts = (bbuckets > 0u && bslots >= bbuckets) ? bbuckets : 1u;
    uint32_t slots_per_bkt = (bslots > 0u) ? (bslots / n_bkts) : 0u;
    uint32_t r_lim = (r_val != nullptr && r_keys != nullptr && r_vals != nullptr) ? rl : 0u;
    uint32_t b_lim = (b_val != nullptr && b_keys != nullptr && b_duals != nullptr && b_vals != nullptr) ? bslots : 0u;

    union RingBioBwdSmem {
        double chol[SCAR_BIORTH_BUCKET_SMEM_MAX * SCAR_BIORTH_BUCKET_SMEM_MAX]; /* 32 KiB SMEM: supports slots_per_bkt <= SCAR_BIORTH_BUCKET_SMEM_MAX */
        struct {
            double  a0[SCAR_SCACHE_RB_BWD_TILE];     /* Ring: inv_kn | Biorth: dc_eff */
            double  a1[SCAR_SCACHE_RB_BWD_TILE];     /* Ring: dp_t   | Biorth: inv_dn */
            double  a2[SCAR_SCACHE_RB_BWD_TILE];     /* Ring: d_cs   | Biorth: g_dc   */
            float   w[SCAR_SCACHE_RB_BWD_TILE];      /* Ring: w_r    | Biorth: bw_s   */
            float   dw[SCAR_SCACHE_RB_BWD_TILE];     /* Ring: dw_r   | Biorth: unused */
            uint8_t flag[SCAR_SCACHE_RB_BWD_TILE];   /* Biorth: (dn2_t > SCAR_BIORTH_DUAL_NORM_SQ_CAP_F64) */
        } rb;                                        /* 16.5 KiB <= 32 KiB (0 extra SMEM!) */
    };
    __shared__ RingBioBwdSmem s_mem;
    __shared__ double s_bio_y[SCAR_BIORTH_BUCKET_SMEM_MAX * 16]; /* 8 KiB SMEM: dynamic-width 0-local-stack TRSM buffer */
    __shared__ int32_t s_row_exp[SCAR_BIORTH_BUCKET_SMEM_MAX];
    __shared__ double s_w8_d0[8];
    __shared__ double s_w8_d1[8];
    __shared__ float  s_w8_mb[8];
    __shared__ int    s_w8_ss[8];

    #pragma unroll 1
    for (int32_t p = p1 - 1; p >= p0; --p) {
        /* 1. Reverse-undo causal writes performed at step p BEFORE pulling back step p's read! */
        if (r_lim > 0u && d_r_wslot != nullptr) {
            int32_t ws_r = d_r_wslot[p];
            if (ws_r >= 0 && (uint32_t)ws_r < r_lim) {
                uint32_t hr = (uint32_t)ws_r;
                for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                    d_dk_inout[(size_t)p * dk + d] = scar_dev_clamp_f64_to_f32(
                        (double)scar_dev_sanitize(d_dk_inout[(size_t)p * dk + d]) +
                        (double)scar_dev_sanitize(gr_keys[(size_t)hr * dk + d])
                    );
                    gr_keys[(size_t)hr * dk + d] = 0.0f;
                    r_keys[(size_t)hr * dk + d]  = d_r_ev_key ? scar_dev_sanitize(d_r_ev_key[(size_t)p * dk + d]) : 0.0f;
                }
                for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                    d_dv_inout[(size_t)p * db + d] = scar_dev_clamp_f64_to_f32(
                        (double)scar_dev_sanitize(d_dv_inout[(size_t)p * db + d]) +
                        (double)scar_dev_sanitize(gr_vals[(size_t)hr * db + d])
                    );
                    gr_vals[(size_t)hr * db + d] = 0.0f;
                    r_vals[(size_t)hr * db + d]  = d_r_ev_val ? scar_dev_sanitize(d_r_ev_val[(size_t)p * db + d]) : 0.0f;
                }
                if (tid == 0) r_val[hr] = d_r_ev_valid ? d_r_ev_valid[p] : 0u;
                __syncthreads();
            }
        }

        if (b_lim > 0u && slots_per_bkt > 0u && d_b_wslot != nullptr) {
            int32_t ws_b = d_b_wslot[p];
            if (ws_b >= 0 && (uint32_t)ws_b < b_lim) {
                uint32_t best_s = (uint32_t)ws_b;
                uint32_t bkt    = best_s / slots_per_bkt;
                uint32_t s_base = bkt * slots_per_bkt;
                uint32_t m_bkt  = (s_base + slots_per_bkt <= b_lim) ? slots_per_bkt : (b_lim - s_base);

                if (m_bkt <= SCAR_BIORTH_BUCKET_SMEM_MAX) {
                    scar_dev_biorth_bwd_bucket_step256<true>(
                        b_keys, b_duals, b_vals, b_val, gb_keys, gb_duals, gb_vals,
                        d_dk_inout, d_dv_inout, d_b_ev_key, d_b_ev_val, d_b_ev_valid,
                        p, best_s, s_base, m_bkt, dk, db,
                        s_mem.chol, s_row_exp, s_bio_y, tid, warp, lane
                    );
                } else {
                    double* g_chol = nullptr;
                    double* g_y = nullptr;
                    int32_t* g_row_exp = nullptr;
                    scar_dev_biorth_global_scratch_ptrs(
                        d_bio_chol_scratch, b, slots_per_bkt, tid, g_chol, g_y, g_row_exp
                    );
                    scar_dev_biorth_bwd_bucket_step256<false>(
                        b_keys, b_duals, b_vals, b_val, gb_keys, gb_duals, gb_vals,
                        d_dk_inout, d_dv_inout, d_b_ev_key, d_b_ev_val, d_b_ev_valid,
                        p, best_s, s_base, m_bkt, dk, db,
                        g_chol, g_row_exp, g_y, tid, warp, lane
                    );
                }
            }
        }

        const float* qp  = d_q   + (size_t)p * dk;
        const float* drv = d_drv + (size_t)p * db;

        /* 2. Unified Tiled 8-Warp SlidingRing Read Pullback (single code path for <= 512 and > 512 slots!) */
        if (r_lim > 0u && d_ring_out != nullptr && tier_w1 != 0.0f) {
            const float* rd_p = d_ring_out + (size_t)p * db;
            double gr_rd = 0.0;
            for (uint32_t d = (uint32_t)tid; d < db; d += 256u) {
                gr_rd += ((double)tier_w1 * (double)scar_dev_sanitize(drv[d])) * (double)scar_dev_sanitize(rd_p[d]);
            }
            double d_gr_rd = scar_dev_coop256_reduce_sum_f64(gr_rd, warp, lane);

            const bool r_multi = (r_lim > SCAR_SCACHE_RB_BWD_TILE);
            double ws = r_multi
                ? scar_dev_scache_ring_weights_warp_f32<256, false>(qp, r_keys, r_val, r_lim, dk, nullptr, tid, warp, lane)
                : 0.0;
            #pragma unroll 1
            for (uint32_t r0 = 0u; r0 < r_lim; r0 += SCAR_SCACHE_RB_BWD_TILE) {
                if (r_multi && !(ws > (double)SCAR_RING_WSUM_EPS_F32)) break;
                uint32_t r_cnt = (r_lim - r0 > SCAR_SCACHE_RB_BWD_TILE) ? SCAR_SCACHE_RB_BWD_TILE : (r_lim - r0);
                double ws_warp = 0.0;
                #pragma unroll 1
                for (uint32_t k = (uint32_t)warp; k < r_cnt; k += 8u) {
                    uint32_t r = r0 + k;
                    if (!r_val[r]) {
                        if (lane == 0) { s_mem.rb.w[k] = 0.0f; s_mem.rb.dw[k] = 0.0f; s_mem.rb.a2[k] = 0.0; }
                        continue;
                    }
                    const float* rk = r_keys + (size_t)r * dk;
                    double dp = 0.0, kn2 = 0.0;
                    for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                        double kv = (double)scar_dev_sanitize(rk[d]);
                        dp  += (double)scar_dev_sanitize(qp[d]) * kv;
                        kn2 += kv * kv;
                    }
                    double dp_t = scar_warp_reduce_sum_f64(dp);
                    double n2_t = scar_warp_reduce_sum_f64(kn2);
                    if (lane == 0) {
                        double inv_kn = scar_unit_inv_norm_f64(n2_t);
                        float cs   = scar_dev_safe_cos_from_dots_f64(dp_t, n2_t);
                        float w_r  = scar_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                        float dw_r = scar_c1_cap_resonance_deriv(cs, SCAR_RING_KAPPA_F32);
                        s_mem.rb.w[k]  = w_r;
                        s_mem.rb.dw[k] = dw_r;
                        s_mem.rb.a0[k] = inv_kn;
                        s_mem.rb.a1[k] = dp_t;
                        s_mem.rb.a2[k] = 0.0;
                        ws_warp += (double)w_r;
                    }
                }
                if (!r_multi) {
                    if (lane == 0) s_w8_d0[warp] = ws_warp;
                    __syncthreads();
                    double ws_tot = 0.0;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) ws_tot += s_w8_d0[w];
                    ws = scar_isfinite_f64(ws_tot) ? ws_tot : 0.0;
                } else {
                    __syncthreads();
                }

                if (ws > (double)SCAR_RING_WSUM_EPS_F32) {
                    double inv_ws = 1.0 / ws;
                    #pragma unroll 1
                    for (uint32_t k = (uint32_t)warp; k < r_cnt; k += 8u) {
                        float w_r  = s_mem.rb.w[k];
                        float dw_r = s_mem.rb.dw[k];
                        if (w_r <= 0.0f && dw_r <= 0.0f) continue;
                        uint32_t r = r0 + k;
                        double dot_gv = 0.0;
                        float* rv_r  = r_vals  + (size_t)r * db;
                        float* grv_r = gr_vals + (size_t)r * db;
                        double w_sc  = (double)w_r * inv_ws;
                        for (uint32_t d = (uint32_t)lane; d < db; d += 32u) {
                            double g_r = (double)tier_w1 * (double)scar_dev_sanitize(drv[d]);
                            dot_gv += g_r * (double)scar_dev_sanitize(rv_r[d]);
                            if (w_r > 0.0f) {
                                grv_r[d] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(grv_r[d]) + w_sc * g_r);
                            }
                        }
                        double d_gv = scar_warp_reduce_sum_f64(dot_gv);
                        if (lane == 0 && dw_r > 0.0f) {
                            s_mem.rb.a2[k] = ((d_gv - d_gr_rd) * inv_ws) * (double)dw_r;
                        }
                    }
                    __syncthreads();
                    for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                        double q_u = (double)scar_dev_sanitize(qp[d]);
                        double dq_acc = (double)scar_dev_sanitize(d_dq_inout[(size_t)p * dk + d]);
                        bool dq_dirty = false;
                        for (uint32_t k = 0u; k < r_cnt; ++k) {
                            double d_cs = s_mem.rb.a2[k];
                            if (d_cs == 0.0) continue;
                            uint32_t r = r0 + k;
                            double inv_kn = s_mem.rb.a0[k];
                            double dp_t   = s_mem.rb.a1[k];
                            double kr_u   = (double)scar_dev_sanitize(r_keys[(size_t)r * dk + d]) * inv_kn;
                            double gk_d   = (inv_kn > 0.0) ? ((q_u - (dp_t * inv_kn) * kr_u) * inv_kn) : 0.0;
                            dq_acc += d_cs * kr_u;
                            dq_dirty = true;
                            gr_keys[(size_t)r * dk + d] = scar_dev_clamp_f64_to_f32(
                                (double)scar_dev_sanitize(gr_keys[(size_t)r * dk + d]) + d_cs * gk_d
                            );
                        }
                        if (dq_dirty) d_dq_inout[(size_t)p * dk + d] = scar_dev_clamp_f64_to_f32(dq_acc);
                    }
                }
                __syncthreads();
            }
        }

        /* 3. Unified Tiled 8-Warp BiorthogonalDualWheel Read Pullback (single code path for <= 512 and > 512!) */
        if (b_lim > 0u && d_bio_out != nullptr && tier_w2 != 0.0f) {
            const bool b_multi = (b_lim > SCAR_SCACHE_RB_BWD_TILE);
            float  max_bcos = SCAR_SCACHE_COS_INIT_F32;
            int    s_star   = -1;
            double star_n2  = 1.0, star_dp = 0.0;
            float  h_gate   = 0.0f;

            if (b_multi) {
                float  mb_w = SCAR_SCACHE_COS_INIT_F32;
                int    ss_w = -1;
                double sn2_w = 1.0, sdp_w = 0.0;
                #pragma unroll 1
                for (uint32_t s = (uint32_t)warp; s < b_lim; s += 8u) {
                    if (!b_val[s]) continue;
                    const float* bk = b_keys + (size_t)s * dk;
                    double d_raw = 0.0, kn2 = 0.0;
                    for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                        double kv = (double)scar_dev_sanitize(bk[d]);
                        d_raw += (double)scar_dev_sanitize(qp[d]) * kv;
                        kn2   += kv * kv;
                    }
                    double dr_t = scar_warp_reduce_sum_f64(d_raw);
                    double n2_t = scar_warp_reduce_sum_f64(kn2);
                    if (lane == 0) {
                        float raw_cs = scar_dev_safe_cos_from_dots_f64(dr_t, n2_t);
                        if (scar_dev_biorth_cos_better(raw_cs, (int)s, mb_w, ss_w)) {
                            mb_w = raw_cs; ss_w = (int)s; sn2_w = n2_t; sdp_w = dr_t;
                        }
                    }
                }
                if (lane == 0) {
                    s_w8_mb[warp] = mb_w; s_w8_ss[warp] = ss_w; s_w8_d0[warp] = sn2_w; s_w8_d1[warp] = sdp_w;
                }
                __syncthreads();
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (scar_dev_biorth_cos_better(s_w8_mb[w], s_w8_ss[w], max_bcos, s_star)) {
                        max_bcos = s_w8_mb[w]; s_star = s_w8_ss[w]; star_n2 = s_w8_d0[w]; star_dp = s_w8_d1[w];
                    }
                }
                h_gate = scar_core_biorth_hgate_f32(max_bcos);
                __syncthreads();
            }

            double g_hgate_tot = 0.0;
            #pragma unroll 1
            for (uint32_t s0 = 0u; s0 < b_lim; s0 += SCAR_SCACHE_RB_BWD_TILE) {
                if (b_multi && !(h_gate > 0.0f)) break;
                uint32_t b_cnt = (b_lim - s0 > SCAR_SCACHE_RB_BWD_TILE) ? SCAR_SCACHE_RB_BWD_TILE : (b_lim - s0);
                float  mb_w = SCAR_SCACHE_COS_INIT_F32;
                int    ss_w = -1;
                double sn2_w = 1.0, sdp_w = 0.0;

                #pragma unroll 1
                for (uint32_t k = (uint32_t)warp; k < b_cnt; k += 8u) {
                    uint32_t s = s0 + k;
                    if (!b_val[s]) {
                        if (lane == 0) { s_mem.rb.w[k] = 0.0f; s_mem.rb.a2[k] = 0.0; }
                        continue;
                    }
                    const float* bdk = b_duals + (size_t)s * dk;
                    double d_raw = 0.0, kn2 = 0.0, d_dual = 0.0, dn2 = 0.0;
                    if (!b_multi) {
                        const float* bk = b_keys + (size_t)s * dk;
                        for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                            double qv  = (double)scar_dev_sanitize(qp[d]);
                            double kv  = (double)scar_dev_sanitize(bk[d]);
                            double dvd = (double)scar_dev_sanitize(bdk[d]);
                            d_raw  += qv * kv;
                            kn2    += kv * kv;
                            d_dual += qv * dvd;
                            dn2    += dvd * dvd;
                        }
                    } else {
                        for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                            double qv  = (double)scar_dev_sanitize(qp[d]);
                            double dvd = (double)scar_dev_sanitize(bdk[d]);
                            d_dual += qv * dvd;
                            dn2    += dvd * dvd;
                        }
                    }
                    double dr_t  = (!b_multi) ? scar_warp_reduce_sum_f64(d_raw) : 0.0;
                    double n2_t  = (!b_multi) ? scar_warp_reduce_sum_f64(kn2)   : 0.0;
                    double dc_t  = scar_warp_reduce_sum_f64(d_dual);
                    double dn2_t = scar_warp_reduce_sum_f64(dn2);
                    if (lane == 0) {
                        if (!b_multi) {
                            float raw_cs = scar_dev_safe_cos_from_dots_f64(dr_t, n2_t);
                            if (scar_dev_biorth_cos_better(raw_cs, (int)s, mb_w, ss_w)) {
                                mb_w = raw_cs; ss_w = (int)s; sn2_w = n2_t; sdp_w = dr_t;
                            }
                        }
                        double inv_dn = scar_cap_inv_norm_f64(dn2_t, SCAR_BIORTH_DUAL_NORM_SQ_CAP_F64);
                        double dc_eff = dc_t * inv_dn;
                        float bw_s    = scar_core_biorth_clamp_dual_f32(scar_dev_clamp_f64_to_f32(dc_eff));
                        s_mem.rb.w[k]    = bw_s;
                        s_mem.rb.a0[k]   = dc_eff;
                        s_mem.rb.a1[k]   = inv_dn;
                        s_mem.rb.a2[k]   = 0.0;
                        s_mem.rb.flag[k] = (dn2_t > SCAR_BIORTH_DUAL_NORM_SQ_CAP_F64) ? 1u : 0u;
                    }
                }
                if (!b_multi) {
                    if (lane == 0) {
                        s_w8_mb[warp] = mb_w; s_w8_ss[warp] = ss_w; s_w8_d0[warp] = sn2_w; s_w8_d1[warp] = sdp_w;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (scar_dev_biorth_cos_better(s_w8_mb[w], s_w8_ss[w], max_bcos, s_star)) {
                            max_bcos = s_w8_mb[w]; s_star = s_w8_ss[w]; star_n2 = s_w8_d0[w]; star_dp = s_w8_d1[w];
                        }
                    }
                    h_gate = scar_core_biorth_hgate_f32(max_bcos);
                    __syncthreads();
                } else {
                    __syncthreads();
                }

                if (h_gate > 0.0f) {
                    double g_hg_warp = 0.0;
                    #pragma unroll 1
                    for (uint32_t k = (uint32_t)warp; k < b_cnt; k += 8u) {
                        float bw_s = s_mem.rb.w[k];
                        if (bw_s <= 0.0f) continue;
                        uint32_t s = s0 + k;
                        double dot_gbv = 0.0;
                        float* bv_s  = b_vals  + (size_t)s * db;
                        float* gbv_s = gb_vals + (size_t)s * db;
                        double sc_bv = (double)bw_s * (double)h_gate;
                        for (uint32_t d = (uint32_t)lane; d < db; d += 32u) {
                            double g_b = (double)tier_w2 * (double)scar_dev_sanitize(drv[d]);
                            dot_gbv += g_b * (double)scar_dev_sanitize(bv_s[d]);
                            gbv_s[d] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(gbv_s[d]) + sc_bv * g_b);
                        }
                        double d_gbv = scar_warp_reduce_sum_f64(dot_gbv);
                        if (lane == 0) {
                            g_hg_warp += (double)bw_s * d_gbv;
                            double dc_eff = s_mem.rb.a0[k];
                            if (dc_eff > 0.0 && dc_eff < (double)SCAR_BIORTH_DUAL_CLAMP_MAX_F32) {
                                s_mem.rb.a2[k] = (double)h_gate * d_gbv;
                            }
                        }
                    }
                    if (lane == 0) s_w8_d0[warp] = g_hg_warp;
                    __syncthreads();
                    double g_hgate_tile = 0.0;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) g_hgate_tile += s_w8_d0[w];
                    if (scar_isfinite_f64(g_hgate_tile)) g_hgate_tot += g_hgate_tile;
                    if (!scar_isfinite_f64(g_hgate_tot)) g_hgate_tot = 0.0;

                    const bool is_last_tile = (s0 + b_cnt >= b_lim);
                    double d_max_bcos = (is_last_tile && h_gate < 1.0f && s_star >= 0)
                        ? (g_hgate_tot * (double)SCAR_BIORTH_HGATE_GAIN_F32 *
                           (double)scar_c1_cap_resonance_deriv(max_bcos, SCAR_BIORTH_KAPPA_F32))
                        : 0.0;
                    bool has_star_upd = (is_last_tile && h_gate < 1.0f && s_star >= 0 && fabs(d_max_bcos) > 0.0);
                    double inv_sn = has_star_upd ? scar_unit_inv_norm_f64(star_n2) : 0.0;

                    for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                        double q_u = (double)scar_dev_sanitize(qp[d]);
                        double dq_acc = (double)scar_dev_sanitize(d_dq_inout[(size_t)p * dk + d]);
                        bool dq_dirty = false;
                        for (uint32_t k = 0u; k < b_cnt; ++k) {
                            double g_dc = s_mem.rb.a2[k];
                            if (g_dc == 0.0) continue;
                            uint32_t s = s0 + k;
                            double inv_dn = s_mem.rb.a1[k];
                            double dc_eff = s_mem.rb.a0[k];
                            double bd_u   = (double)scar_dev_sanitize(b_duals[(size_t)s * dk + d]) * inv_dn;
                            double gd_d   = s_mem.rb.flag[k] ? ((q_u - dc_eff * bd_u) * inv_dn) : q_u;
                            dq_acc += g_dc * bd_u;
                            dq_dirty = true;
                            gb_duals[(size_t)s * dk + d] = scar_dev_clamp_f64_to_f32(
                                (double)scar_dev_sanitize(gb_duals[(size_t)s * dk + d]) + g_dc * gd_d
                            );
                        }
                        if (has_star_upd) {
                            uint32_t us = (uint32_t)s_star;
                            double bk_u = (double)scar_dev_sanitize(b_keys[(size_t)us * dk + d]) * inv_sn;
                            double gk_d = (inv_sn > 0.0) ? ((q_u - (star_dp * inv_sn) * bk_u) * inv_sn) : 0.0;
                            dq_acc += d_max_bcos * bk_u;
                            dq_dirty = true;
                            gb_keys[(size_t)us * dk + d] = scar_dev_clamp_f64_to_f32(
                                (double)scar_dev_sanitize(gb_keys[(size_t)us * dk + d]) + d_max_bcos * gk_d
                            );
                        }
                        if (dq_dirty) d_dq_inout[(size_t)p * dk + d] = scar_dev_clamp_f64_to_f32(dq_acc);
                    }
                    __syncthreads();
                }
            }
        }
    }
}

/* ============================================================================
 * 6B. Wave 7A-1b Split-RB Backward Kernels:
 *     - scar_ring_banded_bwd_dq_kernel  (768-CTA Dekker-WMMA, lock-free d_dq +=)
 *     - scar_ring_banded_bwd_dkv_kernel (768-CTA Dekker-WMMA, lock-free d_dk/d_dv +=)
 *     - scar_biorth_bwd_prep_ghgate_kernel (max_P CTAs, exact FP64 d_max_bcos, 0 div by h_gate!)
 *     - scar_biorth_bucket_bwd_kernel   (192-CTA bucket-parallel pullback + Cholesky undo)
 * ============================================================================ */

__global__ void scar_ring_banded_bwd_dq_kernel(
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_k,              /* [max_P, dk] */
    const float* __restrict__ d_v,              /* [max_P, db] */
    const float* __restrict__ d_drv,            /* [max_P, db] */
    const float* __restrict__ d_ring_out,       /* [max_P, db] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_init_r_keys,    /* [B, rl, dk] */
    const float* __restrict__ d_init_r_vals,    /* [B, rl, db] */
    const uint8_t* __restrict__ d_init_r_valid, /* [B, rl] */
    const uint32_t* __restrict__ d_init_r_head, /* [B] */
    const double* __restrict__ d_ring_inv_ws,   /* [max_P] */
    double* __restrict__ d_ring_gr_rd,          /* [max_P] */
    float* __restrict__ d_dq_inout,             /* [max_P, dk] accumulated (+=) */
    uint32_t B,
    uint32_t max_P,
    uint32_t rl,
    uint32_t dk,
    uint32_t db
) {
    float tier_w1 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_RING]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_RING, 0);
    if (tier_w1 == 0.0f) return;

    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr || d_q == nullptr || d_k == nullptr || d_v == nullptr ||
        d_drv == nullptr || d_ring_out == nullptr || d_ring_inv_ws == nullptr ||
        d_ring_gr_rd == nullptr || d_dq_inout == nullptr || rl == 0u || dk == 0u || db == 0u) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    uint32_t L_b = (uint32_t)(p1 - p0);
    uint32_t h0  = (d_init_r_head != nullptr) ? (d_init_r_head[b] % rl) : 0u;
    const float*   init_rk   = d_init_r_keys  ? (d_init_r_keys  + (size_t)b * rl * dk) : nullptr;
    const float*   init_rv   = d_init_r_vals  ? (d_init_r_vals  + (size_t)b * rl * db) : nullptr;
    const uint8_t* init_rval = d_init_r_valid ? (d_init_r_valid + (size_t)b * rl)      : nullptr;

    int tid   = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int s_loc = tid >> 3;
    int c_sub = tid & 7;
    int b_r   = tid >> 1;
    int b_h   = tid & 1;

    __shared__ ScarDekkerWmma16x64K16 s_wm;
    __shared__ float    s_c_tmp[16][64];
    __shared__ float    s_dw[16][65];
    __shared__ float    s_dcs[16][65];
    __shared__ float    s_k16[16][17];
    __shared__ double   s_inv_ws[SCAR_RING_BANDED_TILE_Q];
    __shared__ double   s_gr_rd[SCAR_RING_BANDED_TILE_Q];
    __shared__ double   s_kn2[16];
    __shared__ double   s_inv_kn[16];
    __shared__ uint8_t  s_vvalid[16];
    __shared__ uint32_t s_w2_act[2];
    __shared__ uint32_t s_has_nz;

    #pragma unroll 1
    for (uint32_t tile = blockIdx.y; tile * SCAR_RING_BANDED_TILE_Q < L_b; tile += gridDim.y) {
        uint32_t t0    = tile * SCAR_RING_BANDED_TILE_Q;
        uint32_t q_cnt = (L_b - t0 > SCAR_RING_BANDED_TILE_Q) ? SCAR_RING_BANDED_TILE_Q : (L_b - t0);

        if ((uint32_t)tid < SCAR_RING_BANDED_TILE_Q) {
            double iw_fin = 0.0;
            if ((uint32_t)tid < q_cnt) {
                double iw = d_ring_inv_ws[p0 + (int32_t)(t0 + (uint32_t)tid)];
                iw_fin = (scar_isfinite_f64(iw) && iw > 0.0) ? iw : 0.0;
            }
            s_inv_ws[tid] = iw_fin;
            s_gr_rd[tid]  = 0.0;
            uint32_t w_act = (uint32_t)__any_sync(SCAR_FULL_WARP_MASK, iw_fin > 0.0);
            if (lane == 0) s_w2_act[warp] = w_act;
        }
        __syncthreads();

        /* Warp-parallel FP64 gr_rd = <tier_w1 * drv[p], d_ring_out[p]> for every query in tile */
        for (uint32_t q_loc = (uint32_t)warp; q_loc < q_cnt; q_loc += 4u) {
            int32_t p = p0 + (int32_t)(t0 + q_loc);
            const float* drvp = d_drv + (size_t)p * db;
            const float* rdp  = d_ring_out + (size_t)p * db;
            double acc = 0.0;
            for (uint32_t d = (uint32_t)lane; d < db; d += 32u) {
                acc += ((double)tier_w1 * (double)scar_dev_sanitize(drvp[d])) * (double)scar_dev_sanitize(rdp[d]);
            }
            double tot = scar_warp_reduce_sum_f64(acc);
            if (lane == 0) {
                double fin = scar_isfinite_f64(tot) ? tot : 0.0;
                s_gr_rd[q_loc] = fin;
                d_ring_gr_rd[p] = fin;
            }
        }
        __syncthreads();
        const bool tile_active = ((s_w2_act[0] | s_w2_act[1]) != 0u);

        if (tile_active) {
            uint32_t v_end = t0 + q_cnt - 1u + rl;
            const float* d_q_tile   = d_q   + (size_t)(p0 + (int32_t)t0) * dk;
            const float* d_drv_tile = d_drv + (size_t)(p0 + (int32_t)t0) * db;

            #pragma unroll 1
            for (uint32_t v0 = t0; v0 < v_end; v0 += 16u) {
                uint32_t v_cnt = (v_end - v0 > 16u) ? 16u : (v_end - v0);

                bool kv_ok = false;
                const float* kr_strip = ((uint32_t)s_loc < v_cnt)
                    ? scar_dev_ring_virtual_row(v0 + (uint32_t)s_loc, rl, h0, p0, init_rk, init_rval, d_k, dk, &kv_ok)
                    : nullptr;
                double kn2 = scar_dev_ring_virtual_key_norm2_warp8(kr_strip, kv_ok, dk, c_sub);
                if (c_sub == 0) {
                    s_kn2[s_loc]    = kn2;
                    s_inv_kn[s_loc] = kv_ok ? scar_unit_inv_norm_f64(kn2) : 0.0;
                    s_vvalid[s_loc] = kv_ok ? 1u : 0u;
                }
                if (tid == 0) s_has_nz = 0u;
                __syncthreads();

                /* WMMA 1: K_strip[16, dk] @ Q_tile[64, dk]^T -> dw_r */
                ScarDekkerWmmaAcc16x64 acc_s;
                scar_dev_dekker_wmma_acc16x64_init(acc_s);
                #pragma unroll 1
                for (uint32_t d0 = 0u; d0 < dk; d0 += 16u) {
                    float va[2], vb[8];
                    scar_dev_wy_wmma_load_va_row2(kr_strip, 0u, kv_ok, d0, dk, (size_t)dk, c_sub, va);
                    scar_dev_wy_wmma_load_vb_row8(d_q_tile, b_r, (int)q_cnt, d0, dk, (size_t)dk, b_h, vb);
                    scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                        s_wm, acc_s, nullptr, va, vb, nullptr, s_c_tmp, tid
                    );
                }
                scar_dev_dekker_wmma_acc16x64_finalize(acc_s, s_c_tmp, tid);

                uint32_t v_cur = v0 + (uint32_t)s_loc;
                double kn2_k = s_kn2[s_loc];
                uint32_t loc_nz = 0u;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint32_t q_loc = (uint32_t)(c_sub + u * 8);
                    uint32_t t_cur = t0 + q_loc;
                    float dw_r = 0.0f;
                    if (kv_ok && q_loc < q_cnt && s_inv_ws[q_loc] > 0.0 && v_cur >= t_cur && v_cur < t_cur + rl) {
                        float cs = scar_dev_safe_cos_from_dots_f64(acc_s.acc8[u], kn2_k);
                        dw_r = scar_c1_cap_resonance_deriv(cs, SCAR_RING_KAPPA_F32);
                    }
                    s_dw[s_loc][q_loc] = dw_r;
                    if (dw_r > 0.0f) loc_nz = 1u;
                }
                if (__any_sync(SCAR_FULL_WARP_MASK, loc_nz != 0u) && (tid & 31) == 0) {
                    atomicOr(&s_has_nz, 1u);
                }
                __syncthreads();

                if (s_has_nz != 0u) {
                    /* WMMA 2: V_strip[16, db] @ drv_tile[64, db]^T -> d_gv -> d_cs */
                    bool vv_ok = false;
                    const float* vr_strip = ((uint32_t)s_loc < v_cnt)
                        ? scar_dev_ring_virtual_row(v0 + (uint32_t)s_loc, rl, h0, p0, init_rv, init_rval, d_v, db, &vv_ok)
                        : nullptr;
                    ScarDekkerWmmaAcc16x64 acc_gv;
                    scar_dev_dekker_wmma_acc16x64_init(acc_gv);
                    #pragma unroll 1
                    for (uint32_t db0 = 0u; db0 < db; db0 += 16u) {
                        float va[2], vb[8];
                        scar_dev_wy_wmma_load_va_row2(vr_strip, 0u, vv_ok, db0, db, (size_t)db, c_sub, va);
                        scar_dev_wy_wmma_load_vb_row8(d_drv_tile, b_r, (int)q_cnt, db0, db, (size_t)db, b_h, vb);
                        scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                            s_wm, acc_gv, nullptr, va, vb, nullptr, s_c_tmp, tid
                        );
                    }
                    scar_dev_dekker_wmma_acc16x64_finalize(acc_gv, s_c_tmp, tid);

                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        uint32_t q_loc = (uint32_t)(c_sub + u * 8);
                        float dw_r = s_dw[s_loc][q_loc];
                        double d_cs = 0.0;
                        if (dw_r > 0.0f && q_loc < q_cnt && s_inv_ws[q_loc] > 0.0) {
                            double d_gv = (double)tier_w1 * acc_gv.acc8[u];
                            d_cs = ((d_gv - s_gr_rd[q_loc]) * s_inv_ws[q_loc]) * (double)dw_r;
                        }
                        s_dcs[s_loc][q_loc] = scar_dev_clamp_f64_to_f32(d_cs);
                    }
                    __syncthreads();

                    /* WMMA 3: dQ_tile[64, dk] += d_cs^T[64, 16] @ Kr_u[16, dk] (unit-scaled Kr_u avoids inv_kn underflow!) */
                    int k_col = tid & 15;
                    int k_r0  = tid >> 4;
                    #pragma unroll 1
                    for (uint32_t d0 = 0u; d0 < dk; d0 += 16u) {
                        uint32_t gd_load = d0 + (uint32_t)k_col;
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            uint32_t k = (uint32_t)(k_r0 + u * 8);
                            float ku_f = 0.0f;
                            if (k < v_cnt && s_vvalid[k] != 0u && s_inv_kn[k] > 0.0 && gd_load < dk) {
                                bool kk_ok = false;
                                const float* kr = scar_dev_ring_virtual_row(
                                    v0 + k, rl, h0, p0, init_rk, init_rval, d_k, dk, &kk_ok
                                );
                                if (kk_ok) ku_f = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(kr[gd_load]) * s_inv_kn[k]);
                            }
                            s_k16[k][k_col] = ku_f;
                        }
                        __syncthreads();

                        float va[2] = { s_k16[2 * c_sub][s_loc], s_k16[2 * c_sub + 1][s_loc] };
                        float vb[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) vb[j] = s_dcs[b_h * 8 + j][b_r];

                        ScarDekkerWmmaAcc16x64 acc_dq;
                        scar_dev_dekker_wmma_acc16x64_init(acc_dq);
                        scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                            s_wm, acc_dq, nullptr, va, vb, nullptr, s_c_tmp, tid
                        );
                        scar_dev_dekker_wmma_acc16x64_finalize(acc_dq, s_c_tmp, tid);

                        uint32_t gd = d0 + (uint32_t)s_loc;
                        if (gd < dk) {
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                uint32_t q_loc = (uint32_t)(c_sub + u * 8);
                                double dq_v = acc_dq.acc8[u];
                                if (q_loc < q_cnt && scar_isfinite_f64(dq_v) && dq_v != 0.0) {
                                    float* dst = &d_dq_inout[(size_t)(p0 + (int32_t)(t0 + q_loc)) * dk + gd];
                                    *dst = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(*dst) + dq_v);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

__global__ void scar_ring_banded_bwd_dkv_kernel(
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_k,              /* [max_P, dk] */
    const float* __restrict__ d_v,              /* [max_P, db] */
    const float* __restrict__ d_drv,            /* [max_P, db] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const double* __restrict__ d_ring_inv_ws,   /* [max_P] */
    const double* __restrict__ d_ring_gr_rd,    /* [max_P] */
    float* __restrict__ d_dk_inout,             /* [max_P, dk] accumulated (+=) */
    float* __restrict__ d_dv_inout,             /* [max_P, db] accumulated (+=) */
    uint32_t B,
    uint32_t max_P,
    uint32_t rl,
    uint32_t dk,
    uint32_t db
) {
    float tier_w1 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_RING]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_RING, 0);
    if (tier_w1 == 0.0f) return;

    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr || d_q == nullptr || d_k == nullptr || d_v == nullptr ||
        d_drv == nullptr || d_ring_inv_ws == nullptr || d_ring_gr_rd == nullptr ||
        d_dk_inout == nullptr || d_dv_inout == nullptr || rl == 0u || dk == 0u || db == 0u) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    uint32_t L_b = (uint32_t)(p1 - p0);
    if (L_b <= 1u) return;

    int tid   = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int s_loc = tid >> 3;
    int c_sub = tid & 7;
    int b_r   = tid >> 1;
    int b_h   = tid & 1;

    __shared__ ScarDekkerWmma16x64K16 s_wm;
    __shared__ float    s_c_tmp[16][64];
    __shared__ float    s_wsc[16][65];       /* reused as s_dcs after WMMA 2! */
    __shared__ float    s_dw[16][65];
    __shared__ float    s_dp_scaled[16][65];
    __shared__ float    s_m16[16][17];
    __shared__ double   s_kn2[SCAR_RING_BANDED_TILE_Q];
    __shared__ double   s_inv_kn[SCAR_RING_BANDED_TILE_Q];
    __shared__ double   s_alpha_blk[SCAR_RING_BANDED_TILE_Q];
    __shared__ double   s_t_inv_ws[16];
    __shared__ double   s_t_gr_rd[16];
    __shared__ uint32_t s_flags[2]; /* [0] = has_w, [1] = has_dw */

    #pragma unroll 1
    for (uint32_t tile = blockIdx.y; tile * SCAR_RING_BANDED_TILE_Q < L_b; tile += gridDim.y) {
        uint32_t j0    = tile * SCAR_RING_BANDED_TILE_Q;
        uint32_t j_cnt = (L_b - j0 > SCAR_RING_BANDED_TILE_Q) ? SCAR_RING_BANDED_TILE_Q : (L_b - j0);
        uint32_t t_start = j0 + 1u;
        if (t_start >= L_b) break;
        uint32_t t_end = j0 + j_cnt + rl;
        if (t_end > L_b) t_end = L_b;

        /* Precompute ||K_j||^2 and inv_kn for this key/value tile (4 warps x 32 coalesced lanes) */
        for (uint32_t j_loc = (uint32_t)warp; j_loc < j_cnt; j_loc += 4u) {
            const float* kj = d_k + (size_t)(p0 + (int32_t)(j0 + j_loc)) * dk;
            double kn2 = 0.0;
            for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                double kv = (double)scar_dev_sanitize(kj[d]);
                kn2 += kv * kv;
            }
            double n2_t = scar_warp_reduce_sum_f64(kn2);
            if (lane == 0) {
                s_kn2[j_loc]    = n2_t;
                s_inv_kn[j_loc] = scar_unit_inv_norm_f64(n2_t);
            }
        }
        __syncthreads();

        const float* d_k_tile = d_k + (size_t)(p0 + (int32_t)j0) * dk;
        const float* d_v_tile = d_v + (size_t)(p0 + (int32_t)j0) * db;

        #pragma unroll 1
        for (uint32_t t_strip = t_start; t_strip < t_end; t_strip += 16u) {
            uint32_t t_cnt = (t_end - t_strip > 16u) ? 16u : (t_end - t_strip);
            if ((uint32_t)tid < 16u) {
                if ((uint32_t)tid < t_cnt) {
                    int32_t pt = p0 + (int32_t)(t_strip + (uint32_t)tid);
                    double iw = d_ring_inv_ws[pt];
                    double gr = d_ring_gr_rd[pt];
                    s_t_inv_ws[tid] = (scar_isfinite_f64(iw) && iw > 0.0) ? iw : 0.0;
                    s_t_gr_rd[tid]  = scar_isfinite_f64(gr) ? gr : 0.0;
                } else {
                    s_t_inv_ws[tid] = 0.0;
                    s_t_gr_rd[tid]  = 0.0;
                }
            }
            if (tid < 2) s_flags[tid] = 0u;
            __syncthreads();

            /* WMMA 1: Q_strip[16, dk] @ K_tile[64, dk]^T -> wsc, dw, dp*inv_kn */
            const float* d_q_strip = d_q + (size_t)(p0 + (int32_t)t_strip) * dk;
            ScarDekkerWmmaAcc16x64 acc_dp;
            scar_dev_dekker_wmma_acc16x64_init(acc_dp);
            #pragma unroll 1
            for (uint32_t d0 = 0u; d0 < dk; d0 += 16u) {
                float va[2], vb[8];
                scar_dev_wy_wmma_load_va_row2(d_q_strip, (uint32_t)s_loc, (uint32_t)s_loc < t_cnt, d0, dk, (size_t)dk, c_sub, va);
                scar_dev_wy_wmma_load_vb_row8(d_k_tile, b_r, (int)j_cnt, d0, dk, (size_t)dk, b_h, vb);
                scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                    s_wm, acc_dp, nullptr, va, vb, nullptr, s_c_tmp, tid
                );
            }
            scar_dev_dekker_wmma_acc16x64_finalize(acc_dp, s_c_tmp, tid);

            uint32_t t_cur = t_strip + (uint32_t)s_loc;
            double inv_ws_t = s_t_inv_ws[s_loc];
            uint32_t loc_w = 0u, loc_dw = 0u;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t j_loc = (uint32_t)(c_sub + u * 8);
                uint32_t j_cur = j0 + j_loc;
                float wsc_f = 0.0f, dw_f = 0.0f, dps_f = 0.0f;
                if ((uint32_t)s_loc < t_cnt && j_loc < j_cnt && inv_ws_t > 0.0 &&
                    j_cur < t_cur && t_cur <= j_cur + rl) {
                    float cs  = scar_dev_safe_cos_from_dots_f64(acc_dp.acc8[u], s_kn2[j_loc]);
                    float w_r = scar_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                    dw_f      = scar_c1_cap_resonance_deriv(cs, SCAR_RING_KAPPA_F32);
                    if (w_r > 0.0f) {
                        wsc_f = scar_dev_clamp_f64_to_f32((double)w_r * inv_ws_t * (double)tier_w1);
                        loc_w = 1u;
                    }
                    if (dw_f > 0.0f) {
                        dps_f = scar_dev_clamp_f64_to_f32(acc_dp.acc8[u] * s_inv_kn[j_loc]);
                        loc_dw = 1u;
                    }
                }
                s_wsc[s_loc][j_loc]       = wsc_f;
                s_dw[s_loc][j_loc]        = dw_f;
                s_dp_scaled[s_loc][j_loc] = dps_f;
            }
            if (__any_sync(SCAR_FULL_WARP_MASK, loc_w  != 0u) && (tid & 31) == 0) atomicOr(&s_flags[0], 1u);
            if (__any_sync(SCAR_FULL_WARP_MASK, loc_dw != 0u) && (tid & 31) == 0) atomicOr(&s_flags[1], 1u);
            __syncthreads();

            int m_col = tid & 15;
            int m_r0  = tid >> 4;

            /* WMMA 2: dV_tile[64, db] += s_wsc^T[64, 16] @ drv_strip[16, db] (lock-free!) */
            if (s_flags[0] != 0u) {
                #pragma unroll 1
                for (uint32_t db0 = 0u; db0 < db; db0 += 16u) {
                    uint32_t gd_load = db0 + (uint32_t)m_col;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t r = (uint32_t)(m_r0 + u * 8);
                        s_m16[r][m_col] = (r < t_cnt && gd_load < db)
                            ? scar_dev_sanitize(d_drv[(size_t)(p0 + (int32_t)(t_strip + r)) * db + gd_load])
                            : 0.0f;
                    }
                    __syncthreads();

                    float va[2] = { s_m16[2 * c_sub][s_loc], s_m16[2 * c_sub + 1][s_loc] };
                    float vb[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) vb[j] = s_wsc[b_h * 8 + j][b_r];

                    ScarDekkerWmmaAcc16x64 acc_dv;
                    scar_dev_dekker_wmma_acc16x64_init(acc_dv);
                    scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                        s_wm, acc_dv, nullptr, va, vb, nullptr, s_c_tmp, tid
                    );
                    scar_dev_dekker_wmma_acc16x64_finalize(acc_dv, s_c_tmp, tid);

                    uint32_t gd = db0 + (uint32_t)s_loc;
                    if (gd < db) {
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            uint32_t j_loc = (uint32_t)(c_sub + u * 8);
                            double dv_v = acc_dv.acc8[u];
                            if (j_loc < j_cnt && scar_isfinite_f64(dv_v) && dv_v != 0.0) {
                                float* dst = &d_dv_inout[(size_t)(p0 + (int32_t)(j0 + j_loc)) * db + gd];
                                *dst = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(*dst) + dv_v);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            /* WMMA 3 + WMMA 4: G_v = drv_strip @ V_tile^T -> d_cs, alpha_blk -> lock-free dK_tile += */
            if (s_flags[1] != 0u) {
                const float* d_drv_strip = d_drv + (size_t)(p0 + (int32_t)t_strip) * db;
                ScarDekkerWmmaAcc16x64 acc_gv;
                scar_dev_dekker_wmma_acc16x64_init(acc_gv);
                #pragma unroll 1
                for (uint32_t db0 = 0u; db0 < db; db0 += 16u) {
                    float va[2], vb[8];
                    scar_dev_wy_wmma_load_va_row2(d_drv_strip, (uint32_t)s_loc, (uint32_t)s_loc < t_cnt, db0, db, (size_t)db, c_sub, va);
                    scar_dev_wy_wmma_load_vb_row8(d_v_tile, b_r, (int)j_cnt, db0, db, (size_t)db, b_h, vb);
                    scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                        s_wm, acc_gv, nullptr, va, vb, nullptr, s_c_tmp, tid
                    );
                }
                scar_dev_dekker_wmma_acc16x64_finalize(acc_gv, s_c_tmp, tid);

                /* Overwrite s_wsc with s_dcs now that WMMA 2 is finished */
                double gr_rd_t = s_t_gr_rd[s_loc];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint32_t j_loc = (uint32_t)(c_sub + u * 8);
                    float dw_f = s_dw[s_loc][j_loc];
                    double d_cs = 0.0;
                    if (dw_f > 0.0f && (uint32_t)s_loc < t_cnt && j_loc < j_cnt && inv_ws_t > 0.0) {
                        double d_gv = (double)tier_w1 * acc_gv.acc8[u];
                        d_cs = ((d_gv - gr_rd_t) * inv_ws_t) * (double)dw_f;
                    }
                    s_wsc[s_loc][j_loc] = scar_dev_clamp_f64_to_f32(d_cs);
                }
                __syncthreads();

                if ((uint32_t)tid < SCAR_RING_BANDED_TILE_Q) {
                    double alpha = 0.0;
                    if ((uint32_t)tid < j_cnt) {
                        for (uint32_t r = 0u; r < t_cnt; ++r) {
                            alpha += (double)s_wsc[r][tid] * (double)s_dp_scaled[r][tid];
                        }
                    }
                    s_alpha_blk[tid] = scar_isfinite_f64(alpha) ? alpha : 0.0;
                }
                __syncthreads();

                /* WMMA 4: dK_tile += ((d_cs^T @ Q_strip) - alpha_blk * kr_u) * inv_kn (0 inv_kn^2 underflow!) */
                #pragma unroll 1
                for (uint32_t d0 = 0u; d0 < dk; d0 += 16u) {
                    uint32_t gd_load = d0 + (uint32_t)m_col;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t r = (uint32_t)(m_r0 + u * 8);
                        s_m16[r][m_col] = (r < t_cnt && gd_load < dk)
                            ? scar_dev_sanitize(d_q[(size_t)(p0 + (int32_t)(t_strip + r)) * dk + gd_load])
                            : 0.0f;
                    }
                    __syncthreads();

                    float va[2] = { s_m16[2 * c_sub][s_loc], s_m16[2 * c_sub + 1][s_loc] };
                    float vb[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) vb[j] = s_wsc[b_h * 8 + j][b_r];

                    ScarDekkerWmmaAcc16x64 acc_q;
                    scar_dev_dekker_wmma_acc16x64_init(acc_q);
                    scar_dev_dekker_wmma_step_16x64_k16_persist<false>(
                        s_wm, acc_q, nullptr, va, vb, nullptr, s_c_tmp, tid
                    );
                    scar_dev_dekker_wmma_acc16x64_finalize(acc_q, s_c_tmp, tid);

                    uint32_t gd = d0 + (uint32_t)s_loc;
                    if (gd < dk) {
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            uint32_t j_loc = (uint32_t)(c_sub + u * 8);
                            if (j_loc < j_cnt) {
                                double inv_kn = s_inv_kn[j_loc];
                                if (inv_kn > 0.0) {
                                    int32_t pj = p0 + (int32_t)(j0 + j_loc);
                                    double kr_u = (double)scar_dev_sanitize(d_k[(size_t)pj * dk + gd]) * inv_kn;
                                    double blk_dk = (acc_q.acc8[u] - s_alpha_blk[j_loc] * kr_u) * inv_kn;
                                    if (scar_isfinite_f64(blk_dk) && blk_dk != 0.0) {
                                        float* dst = &d_dk_inout[(size_t)pj * dk + gd];
                                        *dst = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(*dst) + blk_dk);
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            __syncthreads();
        }
    }
}

/* Wave 7A-1b Stage B1: Compute exact FP64 d_max_bcos[p] directly from un-gated d_bio_raw (ZERO division by h_gate!). */
__global__ void scar_biorth_bwd_prep_ghgate_kernel(
    const float* __restrict__ d_drv,            /* [max_P, db] */
    const float* __restrict__ d_bio_raw,        /* [max_P, db] */
    const uint64_t* __restrict__ d_bio_max_pack,/* [max_P] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    double* __restrict__ d_bio_dmax_bcos,       /* [max_P] (64B-aligned) */
    uint32_t B,
    uint32_t max_P,
    uint32_t db
) {
    uint32_t p = blockIdx.x;
    if (p >= max_P || d_bio_dmax_bcos == nullptr) return;
    int tid = (int)threadIdx.x;
    if (scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p) >= B ||
        d_drv == nullptr || d_bio_raw == nullptr || d_bio_max_pack == nullptr) {
        if (tid == 0) d_bio_dmax_bcos[p] = 0.0;
        return;
    }

    float tier_w2 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_BIORTH]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_BIORTH, 0);
    float max_bcos = SCAR_SCACHE_COS_INIT_F32;
    int   s_star   = -1;
    float h_gate   = scar_dev_biorth_unpack_max_u64(d_bio_max_pack[p], &max_bcos, &s_star);
    if (tier_w2 == 0.0f || s_star < 0 || !(h_gate > 0.0f) || !(h_gate < 1.0f)) {
        if (tid == 0) d_bio_dmax_bcos[p] = 0.0;
        return;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    const float* drvp = d_drv     + (size_t)p * db;
    const float* rawp = d_bio_raw + (size_t)p * db;
    double g_hg = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        g_hg += ((double)tier_w2 * (double)scar_dev_sanitize(drvp[d])) * (double)scar_dev_sanitize(rawp[d]);
    }
    double g_hgate_tot = scar_dev_coop128_reduce_sum_f64(g_hg, warp, lane);
    if (tid == 0) {
        double dm = scar_isfinite_f64(g_hgate_tot)
            ? (g_hgate_tot * (double)SCAR_BIORTH_HGATE_GAIN_F32 *
               (double)scar_c1_cap_resonance_deriv(max_bcos, SCAR_BIORTH_KAPPA_F32))
            : 0.0;
        d_bio_dmax_bcos[p] = scar_isfinite_f64(dm) ? dm : 0.0;
    }
}

/* Wave 7A-1b Stage B2: 192-CTA (B x n_bkts) Bucket-Parallel BiorthogonalDualWheel Exact Analytical Backward! */
__global__ void scar_biorth_bucket_bwd_kernel(
    const float* __restrict__ d_q,              /* [max_P, dk] */
    const float* __restrict__ d_drv,            /* [max_P, db] */
    const uint64_t* __restrict__ d_bio_max_pack,/* [max_P] */
    const double* __restrict__ d_bio_dmax_bcos, /* [max_P] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* d_biorth_keys,                       /* [B, bslots, dk] replay copy */
    float* d_biorth_duals,                      /* [B, bslots, dk] replay copy */
    float* d_biorth_vals,                       /* [B, bslots, db] replay copy */
    uint8_t* d_biorth_valid,                    /* [B, bslots] replay copy */
    const int32_t* __restrict__ d_b_wslot,      /* [max_P] or NULL */
    const float* __restrict__ d_b_ev_key,       /* [max_P, dk] or NULL */
    const float* __restrict__ d_b_ev_val,       /* [max_P, db] or NULL */
    const uint8_t* __restrict__ d_b_ev_valid,   /* [max_P] or NULL */
    float* __restrict__ d_grad_b_keys,          /* [B, bslots, dk] */
    float* d_grad_b_duals,                      /* [B, bslots, dk] */
    float* __restrict__ d_grad_b_vals,          /* [B, bslots, db] */
    float* __restrict__ d_dq_inout,             /* [max_P, dk] accumulated atomically (+=) */
    float* __restrict__ d_dk_inout,             /* [max_P, dk] non-atomic (+=) for owner bucket */
    float* __restrict__ d_dv_inout,             /* [max_P, db] non-atomic (+=) for owner bucket */
    uint32_t B,
    uint32_t max_P,
    uint32_t bslots,
    uint32_t n_bkts,
    uint32_t dk,
    uint32_t db
) {
    uint32_t b   = blockIdx.x;
    uint32_t bkt = blockIdx.y;
    if (b >= B || bkt >= n_bkts || n_bkts == 0u || bslots == 0u || d_pulse_offsets == nullptr ||
        d_q == nullptr || d_drv == nullptr || d_bio_max_pack == nullptr ||
        d_biorth_keys == nullptr || d_biorth_duals == nullptr || d_biorth_vals == nullptr ||
        d_biorth_valid == nullptr || d_grad_b_keys == nullptr || d_grad_b_duals == nullptr ||
        d_grad_b_vals == nullptr || d_dq_inout == nullptr || d_dk_inout == nullptr || d_dv_inout == nullptr) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    uint32_t slots_per_bkt = bslots / n_bkts;
    if (slots_per_bkt == 0u || slots_per_bkt > SCAR_BIORTH_BUCKET_SMEM_MAX) return;
    uint32_t s_base = bkt * slots_per_bkt;
    uint32_t m_bkt  = (s_base + slots_per_bkt <= bslots) ? slots_per_bkt : (bslots - s_base);
    if (m_bkt == 0u) return;

    int tid  = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    float tier_w2 = d_head_scalars ? scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_BIORTH]) : scar_core_default_head_scalar_f32(SCAR_HS_TIER_BIORTH, 0);

    float*   b_keys   = d_biorth_keys  + (size_t)b * bslots * dk;
    float*   b_duals  = d_biorth_duals + (size_t)b * bslots * dk;
    float*   b_vals   = d_biorth_vals  + (size_t)b * bslots * db;
    uint8_t* b_val    = d_biorth_valid + (size_t)b * bslots;
    float*   gb_keys  = d_grad_b_keys  + (size_t)b * bslots * dk;
    float*   gb_duals = d_grad_b_duals + (size_t)b * bslots * dk;
    float*   gb_vals  = d_grad_b_vals  + (size_t)b * bslots * db;

    union BioBktBwdSmem {
        double chol[SCAR_BIORTH_BUCKET_SMEM_MAX * SCAR_BIORTH_BUCKET_SMEM_MAX]; /* 32 KiB */
        struct {
            double  dc_eff[SCAR_BIORTH_BUCKET_SMEM_MAX];
            double  inv_dn[SCAR_BIORTH_BUCKET_SMEM_MAX];
            double  g_dc[SCAR_BIORTH_BUCKET_SMEM_MAX];
            float   bw[SCAR_BIORTH_BUCKET_SMEM_MAX];
            uint8_t cap_flag[SCAR_BIORTH_BUCKET_SMEM_MAX];
        } rb;
    };
    __shared__ BioBktBwdSmem s_mem;
    __shared__ double  s_bio_y[SCAR_BIORTH_BUCKET_SMEM_MAX * 16]; /* 8 KiB */
    __shared__ int32_t s_row_exp[SCAR_BIORTH_BUCKET_SMEM_MAX];    /* 256 B */

    #pragma unroll 1
    for (int32_t p = p1 - 1; p >= p0; --p) {
        /* 1. Reverse-undo causal write if this bucket owned the write at step p */
        if (d_b_wslot != nullptr) {
            int32_t ws_b = d_b_wslot[p];
            if (ws_b >= (int32_t)s_base && ws_b < (int32_t)(s_base + m_bkt)) {
                scar_dev_biorth_bwd_bucket_step256<true>(
                    b_keys, b_duals, b_vals, b_val, gb_keys, gb_duals, gb_vals,
                    d_dk_inout, d_dv_inout, d_b_ev_key, d_b_ev_val, d_b_ev_valid,
                    p, (uint32_t)ws_b, s_base, m_bkt, dk, db,
                    s_mem.chol, s_row_exp, s_bio_y, tid, warp, lane
                );
            }
        }

        /* 2. Read pullback over this bucket's private slots [s_base, s_base + m_bkt) */
        if (tier_w2 != 0.0f) {
            float max_bcos = SCAR_SCACHE_COS_INIT_F32;
            int   s_star   = -1;
            float h_gate   = scar_dev_biorth_unpack_max_u64(d_bio_max_pack[p], &max_bcos, &s_star);
            (void)max_bcos;

            if (h_gate > 0.0f) {
                const float* qp  = d_q   + (size_t)p * dk;
                const float* drv = d_drv + (size_t)p * db;

                if ((uint32_t)tid < m_bkt) {
                    s_mem.rb.bw[tid]       = 0.0f;
                    s_mem.rb.dc_eff[tid]   = 0.0;
                    s_mem.rb.inv_dn[tid]   = 1.0;
                    s_mem.rb.g_dc[tid]     = 0.0;
                    s_mem.rb.cap_flag[tid] = 0u;
                }
                __syncthreads();

                #pragma unroll 1
                for (uint32_t k = (uint32_t)warp; k < m_bkt; k += 8u) {
                    uint32_t s = s_base + k;
                    if (!b_val[s]) continue;
                    const float* bdk = b_duals + (size_t)s * dk;
                    double d_dual = 0.0, dn2 = 0.0;
                    for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                        double qv  = (double)scar_dev_sanitize(qp[d]);
                        double dvd = (double)scar_dev_sanitize(bdk[d]);
                        d_dual += qv * dvd;
                        dn2    += dvd * dvd;
                    }
                    double dc_t  = scar_warp_reduce_sum_f64(d_dual);
                    double dn2_t = scar_warp_reduce_sum_f64(dn2);
                    if (lane == 0) {
                        double inv_dn = scar_cap_inv_norm_f64(dn2_t, SCAR_BIORTH_DUAL_NORM_SQ_CAP_F64);
                        double dc_eff = dc_t * inv_dn;
                        s_mem.rb.bw[k]       = scar_core_biorth_clamp_dual_f32(scar_dev_clamp_f64_to_f32(dc_eff));
                        s_mem.rb.dc_eff[k]   = dc_eff;
                        s_mem.rb.inv_dn[k]   = inv_dn;
                        s_mem.rb.cap_flag[k] = (dn2_t > SCAR_BIORTH_DUAL_NORM_SQ_CAP_F64) ? 1u : 0u;
                    }
                }
                __syncthreads();

                #pragma unroll 1
                for (uint32_t k = (uint32_t)warp; k < m_bkt; k += 8u) {
                    float bw_s = s_mem.rb.bw[k];
                    if (bw_s <= 0.0f) continue;
                    uint32_t s = s_base + k;
                    double dot_gbv = 0.0;
                    const float* bv_s = b_vals  + (size_t)s * db;
                    float* gbv_s      = gb_vals + (size_t)s * db;
                    double sc_bv      = (double)bw_s * (double)h_gate;
                    for (uint32_t d = (uint32_t)lane; d < db; d += 32u) {
                        double g_b = (double)tier_w2 * (double)scar_dev_sanitize(drv[d]);
                        dot_gbv += g_b * (double)scar_dev_sanitize(bv_s[d]);
                        gbv_s[d] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(gbv_s[d]) + sc_bv * g_b);
                    }
                    double d_gbv = scar_warp_reduce_sum_f64(dot_gbv);
                    if (lane == 0) {
                        double dc_eff = s_mem.rb.dc_eff[k];
                        if (dc_eff > 0.0 && dc_eff < (double)SCAR_BIORTH_DUAL_CLAMP_MAX_F32) {
                            s_mem.rb.g_dc[k] = (double)h_gate * d_gbv;
                        }
                    }
                }
                __syncthreads();

                bool owns_star = (s_star >= (int)s_base && s_star < (int)(s_base + m_bkt) && h_gate < 1.0f);
                double d_max_bcos = (owns_star && d_bio_dmax_bcos != nullptr) ? d_bio_dmax_bcos[p] : 0.0;
                bool has_star_upd = (owns_star && fabs(d_max_bcos) > 0.0 && b_val[(uint32_t)s_star] != 0u);
                double star_dp = 0.0, star_n2 = 1.0, inv_sn = 0.0;
                if (has_star_upd) {
                    uint32_t us = (uint32_t)s_star;
                    const float* bks = b_keys + (size_t)us * dk;
                    double dp_l = 0.0, n2_l = 0.0;
                    for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                        double kv = (double)scar_dev_sanitize(bks[d]);
                        dp_l += (double)scar_dev_sanitize(qp[d]) * kv;
                        n2_l += kv * kv;
                    }
                    star_dp = scar_dev_coop256_reduce_sum_f64(dp_l, warp, lane);
                    star_n2 = scar_dev_coop256_reduce_sum_f64(n2_l, warp, lane);
                    inv_sn  = scar_unit_inv_norm_f64(star_n2);
                }

                for (uint32_t d = (uint32_t)tid; d < dk; d += 256u) {
                    double q_u = (double)scar_dev_sanitize(qp[d]);
                    double dq_delta = 0.0;
                    for (uint32_t k = 0u; k < m_bkt; ++k) {
                        double g_dc = s_mem.rb.g_dc[k];
                        if (g_dc == 0.0) continue;
                        uint32_t s = s_base + k;
                        double inv_dn = s_mem.rb.inv_dn[k];
                        double dc_eff = s_mem.rb.dc_eff[k];
                        double bd_u   = (double)scar_dev_sanitize(b_duals[(size_t)s * dk + d]) * inv_dn;
                        double gd_d   = s_mem.rb.cap_flag[k] ? ((q_u - dc_eff * bd_u) * inv_dn) : q_u;
                        dq_delta += g_dc * bd_u;
                        gb_duals[(size_t)s * dk + d] = scar_dev_clamp_f64_to_f32(
                            (double)scar_dev_sanitize(gb_duals[(size_t)s * dk + d]) + g_dc * gd_d
                        );
                    }
                    if (has_star_upd) {
                        uint32_t us = (uint32_t)s_star;
                        double bk_u = (double)scar_dev_sanitize(b_keys[(size_t)us * dk + d]) * inv_sn;
                        double gk_d = (inv_sn > 0.0) ? ((q_u - (star_dp * inv_sn) * bk_u) * inv_sn) : 0.0;
                        dq_delta += d_max_bcos * bk_u;
                        gb_keys[(size_t)us * dk + d] = scar_dev_clamp_f64_to_f32(
                            (double)scar_dev_sanitize(gb_keys[(size_t)us * dk + d]) + d_max_bcos * gk_d
                        );
                    }
                    if (dq_delta != 0.0) {
                        scar_dev_atomic_add_sat_f64_to_f32(&d_dq_inout[(size_t)p * dk + d], dq_delta);
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* M5.13 Pure-.shared 128T Behrens-Scharf + unit_2e backward pullback (0 global scratch, unbounded dk,
 * 1-pass 8-dot reductions cut 32 barriers -> 4 barriers; supports d_y_out == d_clean_in, requires d_y_out != y_in). */
SCAR_DEV void scar_dev_behrens_scharf_bwd128(
    const float* y_in,
    const float* clean_out,
    const float* d_clean_in,
    float* d_y_out,
    const float* d_behrens_scharf,
    float* d_grad_behrens_scharf,
    uint32_t dk,
    int tid,
    int warp,
    int lane,
    int non_atomic_grad = 0
) {
    double v0_n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        float v = scar_dev_sanitize(y_in[d]);
        v0_n2 += (double)v * (double)v;
    }
    double inv_v0_d = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(v0_n2, warp, lane));

    if (d_behrens_scharf != nullptr) {
        const float* u_tilde = d_behrens_scharf;
        const float* u_jam   = d_behrens_scharf + (size_t)SCAR_BEHRENS_RANK * dk;

        double dp_a[SCAR_BEHRENS_RANK], alpha8[SCAR_BEHRENS_RANK];
        #pragma unroll
        for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) dp_a[k] = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double v0_d = (double)(float)((double)scar_dev_sanitize(y_in[d]) * inv_v0_d);
            #pragma unroll
            for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
                dp_a[k] += (double)scar_dev_sanitize(u_tilde[(size_t)k * dk + d]) * v0_d;
            }
        }
        scar_dev_coop128_reduce_sum8_f64(dp_a, alpha8, warp, lane);
        float a8_f[SCAR_BEHRENS_RANK];
        #pragma unroll
        for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) a8_f[k] = scar_dev_clamp_f64_to_f32(alpha8[k]);

        double bs_n2 = 0.0, dot_dc = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double bs = (double)(float)((double)scar_dev_sanitize(y_in[d]) * inv_v0_d);
            #pragma unroll
            for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
                bs -= (double)a8_f[k] * (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]);
            }
            bs_n2  += bs * bs;
            dot_dc += (double)scar_dev_sanitize(d_clean_in[d]) * (double)scar_dev_sanitize(clean_out[d]);
        }
        double inv_bs = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(bs_n2, warp, lane));
        double f_dc   = scar_dev_coop128_reduce_sum_f64(dot_dc, warp, lane);

        double dp_p[SCAR_BEHRENS_RANK], proj8[SCAR_BEHRENS_RANK];
        #pragma unroll
        for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) dp_p[k] = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            float d_bs = scar_dev_unit_proj_grad_f32(d_clean_in[d], clean_out[d], f_dc, inv_bs);
            #pragma unroll
            for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
                dp_p[k] += (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]) * (double)d_bs;
            }
        }
        scar_dev_coop128_reduce_sum8_f64(dp_p, proj8, warp, lane);
        float p8_f[SCAR_BEHRENS_RANK];
        #pragma unroll
        for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) p8_f[k] = scar_dev_clamp_f64_to_f32(proj8[k]);

        double dot_u0 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double v0_d   = (double)(float)((double)scar_dev_sanitize(y_in[d]) * inv_v0_d);
            double d_bs_d = ((double)scar_dev_sanitize(d_clean_in[d]) - f_dc * (double)scar_dev_sanitize(clean_out[d])) * inv_bs;
            if (d_grad_behrens_scharf != nullptr) {
                #pragma unroll
                for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
                    float g_ut = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(-(double)p8_f[k] * v0_d), -SCAR_BEHRENS_GRAD_CLAMP_F32, SCAR_BEHRENS_GRAD_CLAMP_F32);
                    float g_uj = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(-(double)a8_f[k] * d_bs_d), -SCAR_BEHRENS_GRAD_CLAMP_F32, SCAR_BEHRENS_GRAD_CLAMP_F32);
                    if (non_atomic_grad != 0) {
                        if (g_ut != 0.0f) d_grad_behrens_scharf[(size_t)k * dk + d] = scar_dev_sanitize(d_grad_behrens_scharf[(size_t)k * dk + d] + g_ut);
                        if (g_uj != 0.0f) d_grad_behrens_scharf[(size_t)(SCAR_BEHRENS_RANK + (uint32_t)k) * dk + d] = scar_dev_sanitize(d_grad_behrens_scharf[(size_t)(SCAR_BEHRENS_RANK + (uint32_t)k) * dk + d] + g_uj);
                    } else {
                        if (g_ut != 0.0f) atomicAdd(&d_grad_behrens_scharf[(size_t)k * dk + d], g_ut);
                        if (g_uj != 0.0f) atomicAdd(&d_grad_behrens_scharf[(size_t)(SCAR_BEHRENS_RANK + (uint32_t)k) * dk + d], g_uj);
                    }
                }
            }
            float d_bs = scar_dev_clamp_f64_to_f32(d_bs_d);
            double acc_bs = (double)d_bs;
            #pragma unroll
            for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
                acc_bs -= (double)p8_f[k] * (double)scar_dev_sanitize(u_tilde[(size_t)k * dk + d]);
            }
            d_bs = scar_dev_clamp_f64_to_f32(acc_bs);
            dot_u0 += (double)d_bs * v0_d;
            d_y_out[d] = d_bs;
        }
        double f_u0 = scar_dev_coop128_reduce_sum_f64(dot_u0, warp, lane);
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            float v0_f = (float)((double)scar_dev_sanitize(y_in[d]) * inv_v0_d);
            d_y_out[d] = scar_dev_unit_proj_grad_f32(d_y_out[d], v0_f, f_u0, inv_v0_d);
        }
    } else {
        double dot_dc = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            dot_dc += (double)scar_dev_sanitize(d_clean_in[d]) * (double)scar_dev_sanitize(clean_out[d]);
        }
        double f_dc = scar_dev_coop128_reduce_sum_f64(dot_dc, warp, lane);
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            d_y_out[d] = scar_dev_unit_proj_grad_f32(d_clean_in[d], clean_out[d], f_dc, inv_v0_d);
        }
    }
    __syncthreads();
}

/* Single-source 128T 1-hop key-binding backward stats (inv_b, dot_dk) reused for pulse p and pulse p+1. */
SCAR_DEV void scar_dev_key_1hop_bwd_stats128(
    const float* kc_cur,
    const float* kc_prev,
    const float* kp,
    const float* dkp,
    uint32_t dk,
    int tid,
    int warp,
    int lane,
    double* out_inv_b,
    double* out_f_dk
) {
    double bind_n2 = 0.0, dot_dk = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        uint32_t rcol = scar_core_rolled64_src_col(d, SCAR_KEY_1HOP_ROLL_SHIFT);
        double kv = (double)SCAR_KEY_1HOP_CUR_W_F32  * (double)scar_dev_sanitize(kc_cur[d])
                  + (double)SCAR_KEY_1HOP_PREV_W_F32 * (double)scar_dev_sanitize(kc_prev[rcol]);
        bind_n2 += kv * kv;
        dot_dk  += (double)scar_dev_sanitize(dkp[d]) * (double)scar_dev_sanitize(kp[d]);
    }
    *out_inv_b = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(bind_n2, warp, lane));
    *out_f_dk  = scar_dev_coop128_reduce_sum_f64(dot_dk, warp, lane);
}

/* M5.13 / Phase 2b Split QKV Backward (Stage 8A):
 * Decomposed into 3 small, low-register, Law-6-pure kernels on the same stream (reusing
 * scar_bus_prep_behrens_bwd_kernel DRY for both q and k!) to avoid CUDA 13.0 ptxas sm_120 -O2/-O3
 * register-spill / 64-bit pointer truncation on monolithic 22-arg kernels. */

/* 8A.1 & 8A.3 (DRY): Behrens-Scharf + unit_2e pullback for q (col_off=0) or k (col_off=dk, in-place).
 * NOTE (Law 6 anti-aliasing): d_clean_in and d_dy_qkv_out alias on the in-place k pass, so NEITHER
 * pointer may carry __restrict__. */
__global__ void scar_bus_prep_behrens_bwd_kernel(
    const float* __restrict__ d_y_qkv,          /* [max_P, out_qkv] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_behrens_scharf, /* [16, dk] or NULL */
    const float* __restrict__ d_clean_out,      /* [max_P, dk] (d_q_all or d_k_clean_saved) */
    const float* d_clean_in,                    /* [max_P, in_stride] (d_dq or d_dy_qkv_out in-place) */
    float* d_dy_qkv_out,                        /* [max_P, out_qkv] */
    uint32_t B,
    uint32_t max_P,
    uint32_t in_stride,
    uint32_t in_col_off,
    uint32_t out_qkv,
    uint32_t out_col_off,
    uint32_t dk,
    float* __restrict__ d_grad_behrens_scharf,  /* [16, dk] (atomic) OR [gridDim.x, 16, dk] (partial, non-atomic!) */
    int use_cta_partial = 0
) {
    if (d_y_qkv == nullptr || d_clean_out == nullptr ||
        d_clean_in == nullptr || d_dy_qkv_out == nullptr ||
        (uint64_t)in_col_off + (uint64_t)dk > (uint64_t)in_stride ||
        (uint64_t)out_col_off + (uint64_t)dk > (uint64_t)out_qkv) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    float* gbs_dst = (use_cta_partial != 0 && d_grad_behrens_scharf != nullptr)
        ? (d_grad_behrens_scharf + (size_t)blockIdx.x * (size_t)SCAR_BEHRENS_TOTAL_ROWS * (size_t)dk)
        : d_grad_behrens_scharf;

    #pragma unroll 1
    for (uint32_t p = blockIdx.x; p < max_P; p += gridDim.x) {
        uint32_t b = scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p);
        if (b >= B) continue;
        const float* y_slice    = d_y_qkv + (size_t)p * out_qkv + out_col_off;
        const float* clean_row  = d_clean_out + (size_t)p * dk;
        const float* dclean_row = d_clean_in + (size_t)p * in_stride + in_col_off;
        float* dy_slice         = d_dy_qkv_out + (size_t)p * out_qkv + out_col_off;

        scar_dev_behrens_scharf_bwd128(
            y_slice, clean_row, dclean_row, dy_slice,
            d_behrens_scharf, gbs_dst, dk, tid, warp, lane, use_cta_partial
        );
    }
}

/* Deterministic FP64 reduction of [n_ctas, 16, dk] non-atomic Behrens-Scharf partial grads -> d_grad_behrens_scharf (+=!) */
__global__ void scar_bus_reduce_behrens_grad_kernel(
    const float* __restrict__ d_gbs_partial,    /* [n_ctas, 16, dk] */
    float* __restrict__ d_grad_behrens_scharf,  /* [16, dk] accumulated (+=) */
    uint32_t n_ctas,
    uint32_t total_elems                        /* SCAR_BEHRENS_TOTAL_ROWS * dk */
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= (size_t)total_elems) return;
    double acc = (double)scar_dev_sanitize(d_grad_behrens_scharf[idx]);
    #pragma unroll 1
    for (uint32_t c = 0u; c < n_ctas; ++c) {
        acc += (double)scar_dev_sanitize(d_gbs_partial[(size_t)c * (size_t)total_elems + idx]);
    }
    d_grad_behrens_scharf[idx] = scar_dev_clamp_f64_to_f32(acc);
}

/* 8A.2: Pullback dk through exact 1-hop stencil (p & p+1) -> writes intermediate d_k_clean into dy_row[dk..2*dk). */
__global__ void scar_bus_prep_dk_1hop_bwd_kernel(
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_k_all,          /* [max_P, dk] */
    const float* __restrict__ d_k_clean_saved,  /* [max_P, dk] */
    const float* __restrict__ d_init_k_prev,    /* [B, dk] or NULL */
    const uint8_t* __restrict__ d_init_has_prev,/* [B] or NULL */
    const float* __restrict__ d_dk,             /* [max_P, dk] */
    float* __restrict__ d_dy_qkv_out,           /* [max_P, out_qkv] */
    uint32_t B,
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk
) {
    uint32_t p = blockIdx.x;
    uint32_t b = scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p);
    if (p >= max_P || b >= B || d_k_all == nullptr || d_k_clean_saved == nullptr ||
        d_dk == nullptr || d_dy_qkv_out == nullptr ||
        (dk & 63u) != 0u || 2ULL * (uint64_t)dk > (uint64_t)out_qkv) return;

    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    float* dy_k      = d_dy_qkv_out + (size_t)p * out_qkv + dk;
    const float* kp  = d_k_all + (size_t)p * dk;
    const float* kc  = d_k_clean_saved + (size_t)p * dk;
    const float* dkp = d_dk + (size_t)p * dk;

    bool use_prev_pulse = ((int32_t)p > p0 && p > 0u);
    int had_prev_cur = use_prev_pulse
        ? 1
        : ((d_init_has_prev != nullptr && d_init_k_prev != nullptr) ? (int)d_init_has_prev[b] : 0);
    const float* prev_kc = use_prev_pulse
        ? (d_k_clean_saved + (size_t)(p - 1u) * dk)
        : ((d_init_k_prev != nullptr) ? (d_init_k_prev + (size_t)b * dk) : nullptr);

    double inv_b_cur = 0.0, f_dk_cur = 0.0;
    if (had_prev_cur && prev_kc != nullptr) {
        scar_dev_key_1hop_bwd_stats128(kc, prev_kc, kp, dkp, dk, tid, warp, lane, &inv_b_cur, &f_dk_cur);
    }

    bool has_nxt = ((int32_t)p + 1 < p1) && ((p + 1u) < max_P);
    double inv_b_nxt = 0.0, f_dk_nxt = 0.0;
    const float* kp_nxt  = has_nxt ? (d_k_all + (size_t)(p + 1u) * dk) : nullptr;
    const float* kc_nxt  = has_nxt ? (d_k_clean_saved + (size_t)(p + 1u) * dk) : nullptr;
    const float* dkp_nxt = has_nxt ? (d_dk + (size_t)(p + 1u) * dk) : nullptr;
    if (has_nxt) {
        scar_dev_key_1hop_bwd_stats128(kc_nxt, kc, kp_nxt, dkp_nxt, dk, tid, warp, lane, &inv_b_nxt, &f_dk_nxt);
    }

    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        float cur_term = (had_prev_cur && prev_kc != nullptr)
            ? scar_dev_clamp_f64_to_f32((double)SCAR_KEY_1HOP_CUR_W_F32 *
                (double)scar_dev_unit_proj_grad_f32(dkp[d], kp[d], f_dk_cur, inv_b_cur))
            : scar_dev_sanitize(dkp[d]);
        float nxt_term = 0.0f;
        if (has_nxt) {
            uint32_t dst_plus7 = scar_core_rolled64_dst_col(d, SCAR_KEY_1HOP_ROLL_SHIFT);
            float dbind_p7 = scar_dev_unit_proj_grad_f32(dkp_nxt[dst_plus7], kp_nxt[dst_plus7], f_dk_nxt, inv_b_nxt);
            nxt_term = scar_dev_clamp_f64_to_f32((double)SCAR_KEY_1HOP_PREV_W_F32 * (double)dbind_p7);
        }
        dy_k[d] = scar_dev_clamp_f64_to_f32((double)cur_term + (double)nxt_term);
    }
}

/* 8A.4: Pullback dv through zero-preserving saturation + dbeta through algebraic sigmoid -> dy_row[2*dk..2*dk+db+G). */
__global__ void scar_bus_prep_dv_dbeta_bwd_kernel(
    const float* __restrict__ d_y_qkv,          /* [max_P, out_qkv] */
    const float* __restrict__ d_pulse_surprise, /* [max_P] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_v_all,          /* [max_P, db] */
    const float* __restrict__ d_dv,             /* [max_P, db] */
    const float* __restrict__ d_dbeta,          /* [max_P, G] */
    float* __restrict__ d_dy_qkv_out,           /* [max_P, out_qkv] */
    uint32_t B,
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G
) {
    uint32_t p = blockIdx.x;
    uint32_t b = scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p);
    if (p >= max_P || b >= B || d_y_qkv == nullptr || d_pulse_surprise == nullptr ||
        d_v_all == nullptr || d_dv == nullptr || d_dbeta == nullptr ||
        d_dy_qkv_out == nullptr ||
        2ULL * (uint64_t)dk + (uint64_t)db + (uint64_t)G > (uint64_t)out_qkv) return;

    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* yrow  = d_y_qkv + (size_t)p * out_qkv;
    float* dy_row      = d_dy_qkv_out + (size_t)p * out_qkv;
    const float* v_raw = yrow + 2u * dk;
    const float* vp    = d_v_all + (size_t)p * db;
    const float* dvp   = d_dv + (size_t)p * db;

    double vn2 = 0.0, dot_dv = 0.0;
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        float vv = scar_dev_sanitize(v_raw[d]);
        vn2    += (double)vv * (double)vv;
        dot_dv += (double)scar_dev_sanitize(dvp[d]) * (double)scar_dev_sanitize(vp[d]);
    }
    double d_vsat = scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(vn2, warp, lane));
    double d_dv_s = scar_dev_coop128_reduce_sum_f64(dot_dv, warp, lane);

    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        dy_row[2u * dk + d] = scar_dev_unit_proj_grad_f32(dvp[d], vp[d], d_dv_s, d_vsat);
    }

    double surp_d = (double)scar_core_clamp_unit_f32(d_pulse_surprise[p]);
    const float* b_raw = yrow + 2u * dk + db;
    const float* dbp   = d_dbeta + (size_t)p * G;
    for (uint32_t g = (uint32_t)tid; g < G; g += 128u) {
        double br_d = (double)scar_dev_sanitize(b_raw[g]);
        double d1   = 1.0 + br_d * br_d;
        double dsig = 0.5 / (d1 * sqrt(d1));
        double gb   = (double)scar_dev_sanitize(dbp[g]) * surp_d * (double)SCAR_WY_BETA_SPAN_F32 * dsig;
        dy_row[2u * dk + db + g] = scar_dev_clamp_f64_to_f32(gb);
    }
    for (uint32_t c = 2u * dk + db + G + (uint32_t)tid; c < out_qkv; c += 128u) {
        dy_row[c] = 0.0f;
    }
}

/* M5.13 Massively Parallel Tri-Compass + GoldenSlice + 1-Hop Velocity Stencil Backward (Stage 8B, <<<max_P, 128>>>).
 * Writes g_c2[p] into d_grad_tri_in_inout[p, dw..2*dw) for Stage 8C while NEVER touching slice 2 [2*dw..3*dw)
 * so cross-pulse read of slice 2 at p+1 is 100% race-free! */
__global__ void scar_bus_tricompass_bwd_parallel_kernel(
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_golden_u_lang,  /* [8, dw] */
    const float* __restrict__ d_tri_in,         /* [max_P, 3 * dw] */
    const float* __restrict__ d_orig_saved,     /* [max_P, dw] */
    const float* __restrict__ d_hprev_saved,    /* [max_P, dw] */
    float* d_grad_tri_in_inout,                 /* [max_P, 3 * dw]: in gt_row, out [0..dw)=g_c1, [dw..2*dw)=g_c2, [2*dw..3*dw) const */
    float* __restrict__ d_grad_pulse_hw_out,    /* [max_P, dw] accumulated (+=) */
    uint32_t B,
    uint32_t max_P,
    uint32_t dw
) {
    uint32_t p = blockIdx.x;
    uint32_t b = scar_dev_find_batch_for_pulse(d_pulse_offsets, B, (int32_t)p);
    if (p >= max_P || b >= B || d_tri_in == nullptr || d_grad_tri_in_inout == nullptr ||
        d_golden_u_lang == nullptr || d_orig_saved == nullptr || d_hprev_saved == nullptr) return;

    int32_t p1 = d_pulse_offsets[b + 1u];
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* hwp    = d_pulse_hw + (size_t)p * dw;
    const float* t_row  = d_tri_in + (size_t)p * (3u * dw);
    float* gt_row       = d_grad_tri_in_inout + (size_t)p * (3u * dw);
    const float* h_orig = d_orig_saved + (size_t)p * dw;
    const float* h_prev = d_hprev_saved + (size_t)p * dw;

    /* 1. Compute P_perp_lang(hwp) -> 1-pass 6-stat reduction (2 barriers vs 12!) */
    double proj_gs[SCAR_GOLDEN_SLICE_ROWS];
    scar_dev_mat8_dot128_f64(d_golden_u_lang, hwp, dw, proj_gs, tid, warp, lane);

    double loc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double tot8[8];
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double hv = (double)scar_dev_sanitize(hwp[d]);
        double c1_raw = (double)scar_dev_clamp_f64_to_f32(scar_dev_mat8_sub_elem_f64(hv, d_golden_u_lang, proj_gs, dw, d));
        double c2_raw = hv - (double)scar_dev_sanitize(h_orig[d]);
        double c3_raw = hv - (double)scar_dev_sanitize(h_prev[d]);
        loc8[0] += c1_raw * c1_raw;
        loc8[1] += c2_raw * c2_raw;
        loc8[2] += c3_raw * c3_raw;
        loc8[3] += (double)scar_dev_sanitize(gt_row[d])           * (double)scar_dev_sanitize(t_row[d]);
        loc8[4] += (double)scar_dev_sanitize(gt_row[dw + d])      * (double)scar_dev_sanitize(t_row[dw + d]);
        loc8[5] += (double)scar_dev_sanitize(gt_row[2u * dw + d]) * (double)scar_dev_sanitize(t_row[2u * dw + d]);
    }
    scar_dev_coop128_reduce_sum8_f64(loc8, tot8, warp, lane);
    double inv_c1 = scar_unit_inv_norm_f64(tot8[0]);
    double inv_c2 = scar_tricompass_inv_norm_f64(tot8[1]);
    double inv_c3 = scar_tricompass_inv_norm_f64(tot8[2]);
    double f_gt1  = tot8[3];
    double f_gt2  = tot8[4];
    double f_gt3  = tot8[5];

    /* 2. dc1 -> in-place GoldenSlice projection inside gt_row[0..dw) -> g_c1 */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        gt_row[d] = scar_dev_unit_proj_grad_f32(gt_row[d], t_row[d], f_gt1, inv_c1);
    }
    __syncthreads();
    scar_dev_goldenslice_project128_f32<false>(gt_row, gt_row, d_golden_u_lang, dw, tid, warp, lane);

    /* 3. Optional 1-hop velocity carry (-g_c3[p+1]) reading strictly const slice 2 [2*dw..3*dw) at p+1! */
    bool has_nxt = ((int32_t)p + 1 < p1) && ((p + 1u) < max_P);
    double inv_c3_nxt = 0.0, f_gt3_nxt = 0.0;
    const float* t_nxt  = has_nxt ? (d_tri_in + (size_t)(p + 1u) * (3u * dw)) : nullptr;
    const float* gt_nxt = has_nxt ? (d_grad_tri_in_inout + (size_t)(p + 1u) * (3u * dw)) : nullptr;
    if (has_nxt) {
        const float* hw_nxt = d_pulse_hw + (size_t)(p + 1u) * dw;
        const float* hp_nxt = d_hprev_saved + (size_t)(p + 1u) * dw;
        double cn2 = 0.0, dgt = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double c3r = (double)scar_dev_sanitize(hw_nxt[d]) - (double)scar_dev_sanitize(hp_nxt[d]);
            cn2 += c3r * c3r;
            dgt += (double)scar_dev_sanitize(gt_nxt[2u * dw + d]) * (double)scar_dev_sanitize(t_nxt[2u * dw + d]);
        }
        inv_c3_nxt = scar_tricompass_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(cn2, warp, lane));
        f_gt3_nxt  = scar_dev_coop128_reduce_sum_f64(dgt, warp, lane);
    }

    /* 4. Accumulate g_c1 + g_c2 + g_c3 - g_c3[p+1] into d_grad_pulse_hw_out[p] & save g_c2 -> gt_row[dw..2*dw) for Stage 8C */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        float g_c1 = gt_row[d];
        float g_c2 = scar_dev_unit_proj_grad_f32(gt_row[dw + d],      t_row[dw + d],      f_gt2, inv_c2);
        float g_c3 = scar_dev_unit_proj_grad_f32(gt_row[2u * dw + d], t_row[2u * dw + d], f_gt3, inv_c3);
        float carry_c3 = 0.0f;
        if (has_nxt) {
            carry_c3 = -scar_dev_unit_proj_grad_f32(gt_nxt[2u * dw + d], t_nxt[2u * dw + d], f_gt3_nxt, inv_c3_nxt);
        }
        gt_row[dw + d] = g_c2;
        if (d_grad_pulse_hw_out != nullptr) {
            float tot_hw = scar_dev_clamp_f64_to_f32((double)g_c1 + (double)g_c2 + (double)g_c3 + (double)carry_c3);
            d_grad_pulse_hw_out[(size_t)p * dw + d] = scar_dev_clamp_f64_to_f32(
                (double)scar_dev_sanitize(d_grad_pulse_hw_out[(size_t)p * dw + d]) + (double)tot_hw
            );
        }
    }
}

/* M5.13 Minimal Causal h_origin Backward Carry Kernel (Stage 8C, <<<B, 256>>>: zero GoldenSlice, zero Behrens-Scharf, zero QKV!) */
__global__ void scar_bus_horig_bwd_causal_kernel(
    const float* __restrict__ d_pulse_hw,          /* [max_P, dw] */
    const int32_t* __restrict__ d_pulse_offsets,   /* [B + 1] */
    const float* __restrict__ d_orig_saved,        /* [max_P, dw] */
    const float* __restrict__ d_init_h_origin,     /* [B, dw] or NULL */
    const uint8_t* __restrict__ d_orig_mode_saved, /* [max_P] or NULL */
    const float* __restrict__ d_g_c2_saved_tri,    /* [max_P, 3 * dw], reads slice [dw..2*dw) */
    float* __restrict__ d_grad_pulse_hw_out,       /* [max_P, dw] accumulated (+=) */
    float* d_bwd_carry_work,                       /* [B, dk + 2*dw + max(dk, dw)] -> uses [0..dw) per batch */
    uint32_t B,
    uint32_t max_P,
    uint32_t dk,
    uint32_t dw
) {
    uint32_t b = blockIdx.x;
    if (b >= B || d_pulse_offsets == nullptr || d_orig_saved == nullptr ||
        d_g_c2_saved_tri == nullptr || d_bwd_carry_work == nullptr) return;
    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 > (int32_t)max_P) p1 = (int32_t)max_P;
    if (p0 < 0 || p1 <= p0) return;

    int tid  = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    uint32_t max_kd = (dk > dw) ? dk : dw;
    size_t carry_stride = (size_t)dk + 2ULL * (size_t)dw + (size_t)max_kd;
    float* g_horig_carry = d_bwd_carry_work + (size_t)b * carry_stride;

    for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) g_horig_carry[d] = 0.0f;
    __syncthreads();

    #pragma unroll 1
    for (int32_t p = p1 - 1; p >= p0; --p) {
        const float* g_c2  = d_g_c2_saved_tri + (size_t)p * (3u * dw) + dw;
        uint8_t omode = d_orig_mode_saved ? d_orig_mode_saved[p] : 0u;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
            float g_ho_tot = scar_dev_clamp_f64_to_f32((double)g_horig_carry[d] - (double)scar_dev_sanitize(g_c2[d]));
            if (omode == 1u) {
                if (d_grad_pulse_hw_out != nullptr) {
                    d_grad_pulse_hw_out[(size_t)p * dw + d] = scar_dev_clamp_f64_to_f32(
                        (double)scar_dev_sanitize(d_grad_pulse_hw_out[(size_t)p * dw + d]) + (double)g_ho_tot
                    );
                }
                g_horig_carry[d] = 0.0f;
            } else {
                g_horig_carry[d] = g_ho_tot;
            }
        }
        __syncthreads();

        if (omode == 2u) {
            const float* hwp    = d_pulse_hw + (size_t)p * dw;
            const float* h_orig = d_orig_saved + (size_t)p * dw;
            const float* prev_horig = (p == p0)
                ? (d_init_h_origin ? (d_init_h_origin + (size_t)b * dw) : nullptr)
                : (d_orig_saved + (size_t)(p - 1) * dw);
            double raw_n2 = 0.0, dot_go_u = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
                float pr  = prev_horig ? scar_dev_sanitize(prev_horig[d]) : 0.0f;
                double rv = (double)pr + (double)scar_dev_sanitize(hwp[d]);
                raw_n2   += rv * rv;
                dot_go_u += (double)g_horig_carry[d] * (double)scar_dev_sanitize(h_orig[d]);
            }
            double inv_raw  = scar_unit_inv_norm_f64(scar_dev_coop256_reduce_sum_f64(raw_n2, warp, lane));
            double f_dot_go = scar_dev_coop256_reduce_sum_f64(dot_go_u, warp, lane);
            for (uint32_t d = (uint32_t)tid; d < dw; d += 256u) {
                float g_raw = scar_dev_unit_proj_grad_f32(g_horig_carry[d], h_orig[d], f_dot_go, inv_raw);
                g_horig_carry[d] = g_raw;
                if (d_grad_pulse_hw_out != nullptr) {
                    d_grad_pulse_hw_out[(size_t)p * dw + d] = scar_dev_clamp_f64_to_f32(
                        (double)scar_dev_sanitize(d_grad_pulse_hw_out[(size_t)p * dw + d]) + (double)g_raw
                    );
                }
            }
            __syncthreads();
        }
    }
}

__global__ void scar_bus_split_dx_qkv_kernel(
    const float* __restrict__ d_dx_qkv,
    const uint32_t* __restrict__ d_T_pulsos,
    float* __restrict__ d_grad_hf,
    float* __restrict__ d_grad_hw,
    uint32_t max_P,
    uint32_t df,
    uint32_t dw
) {
    uint32_t p = blockIdx.x;
    uint32_t n_p = d_T_pulsos ? d_T_pulsos[0] : max_P;
    if (p >= n_p || p >= max_P) return;
    uint32_t in_qkv = df + dw;
    const float* src = d_dx_qkv + (size_t)p * in_qkv;
    if (d_grad_hf) {
        for (uint32_t c = threadIdx.x; c < df; c += 128u) d_grad_hf[(size_t)p * df + c] += scar_dev_sanitize(src[c]);
    }
    if (d_grad_hw) {
        for (uint32_t c = threadIdx.x; c < dw; c += 128u) d_grad_hw[(size_t)p * dw + c] += scar_dev_sanitize(src[df + c]);
    }
}

static size_t cuda_scache_bus_workspace_floats_ex(
    uint32_t B,
    uint32_t max_P,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t d_key,
    uint32_t G,
    int r_s,
    int r_fast,
    int need_bwd,
    uint32_t ring_len,
    uint32_t biorth_slots,
    uint32_t biorth_buckets,
    int include_bio_chol,
    int enable_scache_mh = 0
) {
    ScarCudaArenaBuilder ab;
    auto mul_sz = [&](size_t a, size_t b) -> size_t { return ab.mul_sz(a, b); };
    auto add_sz = [&](size_t a, size_t b) -> size_t { return ab.add_sz(a, b); };

    size_t p_cap = (size_t)max_P;
    uint32_t in_qkv  = d_form + d_world;
    uint32_t out_qkv = scar_model_qkv_rows(d_key, d_bus, G);
    uint32_t w_kdim  = scar_core_wy_head_key_dim(d_key, enable_scache_mh);
    size_t wf_floats = mul_sz(mul_sz((size_t)B, (size_t)d_bus), (size_t)w_kdim);

    size_t max_gemm_dim = (size_t)in_qkv;
    if ((size_t)out_qkv > max_gemm_dim) max_gemm_dim = (size_t)out_qkv;
    if (3ULL * (size_t)d_world > max_gemm_dim) max_gemm_dim = 3ULL * (size_t)d_world;
    size_t r_tot = (size_t)scar_op_xa_scratch_per_row_floats((uint32_t)((r_s > 0 ? r_s : 0) + (r_fast > 0 ? r_fast : 0)));
    size_t b32 = mul_sz((size_t)B, 32ULL);
    size_t top_bkt_elems = (p_cap > b32) ? mul_sz(p_cap, 2ULL) : mul_sz((size_t)B, 64ULL);

    bool split_rb_ws = scar_scache_use_split_rb_fast(
        enable_scache_mh, 1, ring_len, biorth_slots, biorth_buckets, d_key, d_bus
    );

    size_t per_p_fwd = (size_t)in_qkv + (size_t)out_qkv + 3ULL * (size_t)d_key + 4ULL * (size_t)d_bus
                     + (size_t)G + 3ULL * (size_t)d_world + 2ULL + max_gemm_dim + r_tot
                     + (enable_scache_mh != 0 ? 2ULL * (size_t)d_key : 0ULL);
    size_t fwd_floats = mul_sz(p_cap, per_p_fwd);
    if (split_rb_ws) {
        if (ring_len > 0u) {
            fwd_floats = add_sz(fwd_floats, mul_sz(p_cap, (size_t)d_bus));
            fwd_floats = add_sz(fwd_floats, add_sz(mul_sz(p_cap, 2ULL), 16ULL)); /* d_ring_inv_ws (double, 64B-aligned) */
        }
        if (biorth_slots > 0u) {
            fwd_floats = add_sz(fwd_floats, mul_sz(p_cap, (size_t)d_bus));
            fwd_floats = add_sz(fwd_floats, add_sz(mul_sz(p_cap, 2ULL), 16ULL)); /* d_bio_max_pack (uint64_t, 64B-aligned) */
        }
    }
    fwd_floats = add_sz(fwd_floats, mul_sz((size_t)B, (size_t)d_world));
    fwd_floats = add_sz(fwd_floats, wf_floats);
    fwd_floats = add_sz(fwd_floats, top_bkt_elems);
    fwd_floats = add_sz(fwd_floats, mul_sz((size_t)B, scar_rrr_per_batch_work_floats(d_world, d_key, d_bus)));
    fwd_floats = add_sz(fwd_floats, 512ULL);

    size_t max_kd = (d_key > d_world) ? (size_t)d_key : (size_t)d_world;
    size_t bwd_floats = 0ULL;
    if (need_bwd) {
        size_t wy_slots = (size_t)scar_wy_default_ckpt_slots(w_kdim, enable_scache_mh);
        size_t per_p_bwd = (2ULL * (size_t)d_world + 1ULL) + 4ULL * (size_t)d_bus
                         + 2ULL * (size_t)d_key + (size_t)G
                         + 3ULL * (size_t)d_world + (size_t)out_qkv + (size_t)in_qkv;
        bwd_floats = add_sz(bwd_floats, mul_sz(add_sz(1ULL, wy_slots), wf_floats));
        bwd_floats = add_sz(bwd_floats, mul_sz((size_t)B, 1ULL + 2ULL * (size_t)d_key + 3ULL * (size_t)d_world + max_kd));
        bwd_floats = add_sz(bwd_floats, mul_sz(p_cap, per_p_bwd));

        if (split_rb_ws) {
            if (ring_len > 0u) {
                /* Banded Ring bwd: d_ring_gr_rd (double) + pre-batch init_ring snapshot (NO d_r_ev and NO rb_gr/rb_r!) */
                bwd_floats = add_sz(bwd_floats, add_sz(mul_sz(p_cap, 2ULL), 16ULL));
                size_t r_k_fl = mul_sz(mul_sz((size_t)B, (size_t)ring_len), (size_t)d_key);
                size_t r_v_fl = mul_sz(mul_sz((size_t)B, (size_t)ring_len), (size_t)d_bus);
                size_t r_u8   = mul_sz((size_t)B, (size_t)ring_len);
                size_t r_u8_fl = (r_u8 > SIZE_MAX - 3ULL) ? (ab.ovf = true, 0ULL) : ((r_u8 + 3ULL) / 4ULL);
                bwd_floats = add_sz(bwd_floats, add_sz(add_sz(r_k_fl, r_v_fl), add_sz((size_t)B, r_u8_fl)));
            }
            if (biorth_slots > 0u) {
                /* 2-Stage Biorth bwd: d_bio_dmax_bcos (double) + d_b_wslot/ev + biorth-only replay/grad slab */
                bwd_floats = add_sz(bwd_floats, add_sz(mul_sz(p_cap, 2ULL), 16ULL));
                bwd_floats = add_sz(bwd_floats, mul_sz(p_cap, 2ULL + (size_t)d_key + (size_t)d_bus));
                size_t b_k_fl    = mul_sz(mul_sz((size_t)B, (size_t)biorth_slots), (size_t)d_key);
                size_t b_v_fl    = mul_sz(mul_sz((size_t)B, (size_t)biorth_slots), (size_t)d_bus);
                size_t b_grad_fl = add_sz(mul_sz(2ULL, b_k_fl), b_v_fl);
                size_t b_u8_cnt  = mul_sz((size_t)B, (size_t)biorth_slots);
                size_t rb_bytes  = add_sz(mul_sz(mul_sz(2ULL, b_grad_fl), sizeof(float)), b_u8_cnt);
                if (rb_bytes > SIZE_MAX - 63ULL) { ab.ovf = true; rb_bytes = 0u; }
                size_t rb_fl = add_sz(SCAR_ALIGN64(rb_bytes) / sizeof(float), 16ULL);
                bwd_floats = add_sz(bwd_floats, rb_fl);
            }
        } else {
            if (ring_len > 0u) {
                bwd_floats = add_sz(bwd_floats, mul_sz(p_cap, (size_t)d_bus)); /* d_ring_save */
                bwd_floats = add_sz(bwd_floats, mul_sz(p_cap, 2ULL + (size_t)d_key + (size_t)d_bus)); /* d_r_wslot/ev */
            }
            if (biorth_slots > 0u) {
                bwd_floats = add_sz(bwd_floats, mul_sz(p_cap, (size_t)d_bus)); /* d_bio_save */
                bwd_floats = add_sz(bwd_floats, mul_sz(p_cap, 2ULL + (size_t)d_key + (size_t)d_bus)); /* d_b_wslot/ev */
            }
            if (ring_len > 0u || biorth_slots > 0u) {
                size_t r_k_fl  = mul_sz(mul_sz((size_t)B, (size_t)ring_len), (size_t)d_key);
                size_t r_v_fl  = mul_sz(mul_sz((size_t)B, (size_t)ring_len), (size_t)d_bus);
                size_t b_k_fl  = mul_sz(mul_sz((size_t)B, (size_t)biorth_slots), (size_t)d_key);
                size_t b_v_fl  = mul_sz(mul_sz((size_t)B, (size_t)biorth_slots), (size_t)d_bus);
                size_t grad_fl = add_sz(add_sz(r_k_fl, r_v_fl), add_sz(mul_sz(2ULL, b_k_fl), b_v_fl));
                size_t u8_cnt  = add_sz(mul_sz((size_t)B, (size_t)ring_len), mul_sz((size_t)B, (size_t)biorth_slots));
                size_t rb_bytes = add_sz(mul_sz(mul_sz(2ULL, grad_fl), sizeof(float)), u8_cnt);
                if (rb_bytes > SIZE_MAX - 63ULL) { ab.ovf = true; rb_bytes = 0u; }
                size_t rb_fl = add_sz(SCAR_ALIGN64(rb_bytes) / sizeof(float), 16ULL);
                bwd_floats = add_sz(bwd_floats, rb_fl);
            }
        }
    }

    size_t bio_chol_fl = 0ULL;
    if (include_bio_chol && biorth_slots > 0u) {
        uint32_t n_bkts = (biorth_buckets > 0u && biorth_slots >= biorth_buckets) ? biorth_buckets : 1u;
        size_t spb = (size_t)(biorth_slots / n_bkts);
        if (spb > SCAR_BIORTH_BUCKET_SMEM_MAX) {
            size_t per_b_d = add_sz(mul_sz(spb, spb), mul_sz(129ULL, spb));
            size_t chol_bytes = mul_sz(mul_sz((size_t)B, per_b_d), sizeof(double));
            if (chol_bytes > SIZE_MAX - 63ULL) { ab.ovf = true; chol_bytes = 0u; }
            bio_chol_fl = add_sz(SCAR_ALIGN64(chol_bytes) / sizeof(float), 16ULL);
        }
    }

    size_t total_fl = add_sz(add_sz(fwd_floats, bwd_floats), bio_chol_fl);
    return ab.ovf ? SIZE_MAX : total_fl;
}

size_t cuda_scache_bus_workspace_floats(
    uint32_t B,
    uint32_t max_P,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t d_key,
    uint32_t G,
    int r_s,
    int r_fast,
    int need_bwd,
    uint32_t ring_len,
    uint32_t biorth_slots,
    uint32_t biorth_buckets,
    int enable_scache_mh
) {
    return cuda_scache_bus_workspace_floats_ex(
        B, max_P, d_form, d_world, d_bus, d_key, G,
        r_s, r_fast, need_bwd, ring_len, biorth_slots, biorth_buckets, 1, enable_scache_mh
    );
}

int cuda_bus_concat_hf_hw(
    const float* d_hf,
    const float* d_hw,
    const uint32_t* d_T_pulsos,
    float* d_x_qkv_out,
    uint32_t max_P,
    uint32_t df,
    uint32_t dw,
    cudaStream_t stream
) {
    if (max_P == 0u || (df == 0u && dw == 0u)) return 0;
    if (d_x_qkv_out == nullptr || (df > 0u && d_hf == nullptr) || (dw > 0u && d_hw == nullptr)) return -1;
    scar_bus_concat_hf_hw_kernel<<<max_P, 128, 0, stream>>>(
        d_hf, d_hw, d_T_pulsos, d_x_qkv_out, max_P, df, dw
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_scache_mh_inner_prep_qkv_fwd(
    const float* d_y_qkv,
    const float* d_pulse_surprise,
    const uint32_t* d_T_pulsos,
    float* d_q_out,
    float* d_k_out,
    float* d_v_out,
    float* d_beta_out,
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G,
    cudaStream_t stream
) {
    if (max_P == 0u) return 0;
    if (!d_y_qkv || !d_pulse_surprise || !d_q_out || !d_k_out || !d_v_out || !d_beta_out ||
        !scar_core_mh_geometry_valid(db, dk, G)) return -1;
    scar_scache_mh_inner_prep_qkv_fwd_kernel<<<max_P, 128, 0, stream>>>(
        d_y_qkv, d_pulse_surprise, d_T_pulsos,
        d_q_out, d_k_out, d_v_out, d_beta_out,
        max_P, out_qkv, dk, db, G
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_scache_mh_inner_bus_inject_fwd(
    const float* d_wy_out,
    const uint32_t* d_T_pulsos,
    float* d_pbus_inout,
    uint32_t max_P,
    uint32_t db,
    cudaStream_t stream
) {
    if (max_P == 0u || db == 0u) return 0;
    if (!d_wy_out || !d_pbus_inout) return -1;
    scar_scache_mh_inner_bus_inject_fwd_kernel<<<max_P, 128, 0, stream>>>(
        d_wy_out, d_T_pulsos, d_pbus_inout, max_P, db
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_scache_mh_inner_bus_uninject_and_sat_bwd(
    const float* d_wy_out,
    const float* d_g_pbus,
    const uint32_t* d_T_pulsos,
    float* d_pbus_inout,
    float* d_g_wy_out,
    uint32_t max_P,
    uint32_t db,
    cudaStream_t stream
) {
    if (max_P == 0u || db == 0u) return 0;
    if (!d_wy_out || !d_g_pbus || !d_g_wy_out) return -1;
    scar_scache_mh_inner_bus_uninject_and_sat_bwd_kernel<<<max_P, 128, 0, stream>>>(
        d_wy_out, d_g_pbus, d_T_pulsos, d_pbus_inout, d_g_wy_out, max_P, db
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_scache_mh_inner_prep_qkv_bwd(
    const float* d_y_qkv,
    const float* d_pulse_surprise,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_dq,
    const float* d_dk,
    const float* d_dv,
    const float* d_dbeta,
    const uint32_t* d_T_pulsos,
    float* d_dy_qkv_out,
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G,
    cudaStream_t stream
) {
    if (max_P == 0u) return 0;
    if (!d_y_qkv || !d_pulse_surprise || !d_q || !d_k || !d_v ||
        !d_dq || !d_dk || !d_dv || !d_dbeta || !d_dy_qkv_out ||
        !scar_core_mh_geometry_valid(db, dk, G)) return -1;
    scar_scache_mh_inner_prep_qkv_bwd_kernel<<<max_P, 128, 0, stream>>>(
        d_y_qkv, d_pulse_surprise, d_q, d_k, d_v, d_dq, d_dk, d_dv, d_dbeta,
        d_T_pulsos, d_dy_qkv_out, max_P, out_qkv, dk, db, G
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_scache_mh_inner_accum_dx_hf_hw(
    const float* d_dx_qkv,
    const uint32_t* d_T_pulsos,
    float* d_g_phf_inout,
    float* d_g_phw_inout,
    uint32_t max_P,
    uint32_t df,
    uint32_t dw,
    cudaStream_t stream
) {
    if (max_P == 0u || (df == 0u && dw == 0u)) return 0;
    if (!d_dx_qkv) return -1;
    scar_bus_split_dx_qkv_kernel<<<max_P, 128, 0, stream>>>(
        d_dx_qkv, d_T_pulsos, d_g_phf_inout, d_g_phw_inout, max_P, df, dw
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int scar_cuda_launch_online_rrr_4stage(
    ScarBusStateO1* state,
    ScarCudaUscarMirror* uscar,
    const float* d_pulse_hw,
    const float* d_k_all,
    const int32_t* d_pulse_offsets,
    float rrr_rho_thresh,
    float* rrr_cur,
    int32_t* d_top_bk,
    uint32_t B,
    uint32_t G,
    uint32_t d_sub,
    uint32_t dk,
    uint32_t db,
    uint32_t dw,
    cudaStream_t stream
) {
    float* d_obs_q        = rrr_cur; rrr_cur += (size_t)B * 32ULL * dw;
    float* d_obs_k        = rrr_cur; rrr_cur += (size_t)B * 32ULL * dk;
    float* d_obs_y        = rrr_cur; rrr_cur += (size_t)B * 32ULL * db;
    float* d_obs_up       = rrr_cur; rrr_cur += (size_t)B * 32ULL * db;
    float* d_svd_work     = rrr_cur; rrr_cur += (size_t)B * (size_t)db * 16ULL;
    int32_t* d_obs_cnt    = (int32_t*)rrr_cur; rrr_cur += (size_t)B;
    int32_t* d_rt_bkts    = (int32_t*)rrr_cur; rrr_cur += (size_t)B * 2ULL;
    int32_t* d_asgn_bkt   = (int32_t*)rrr_cur; rrr_cur += (size_t)B;
    int32_t* d_asgn_slot  = (int32_t*)rrr_cur; rrr_cur += (size_t)B;
    uint32_t* d_bkt_own   = (uint32_t*)rrr_cur; rrr_cur += (size_t)B;
    uint32_t* d_any_tr    = (uint32_t*)rrr_cur; rrr_cur += 16ULL;

    cudaError_t err = cudaMemsetAsync(d_any_tr, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) return -((int)err);

    int is_mh = (state->enable_scache_mh != 0u) ? 1 : 0;
    scar_online_rrr_check_load_and_prep_obs_kernel<<<B, 128, 0, stream>>>(
        state->w_fast, state->biorth_world_anchors, state->biorth_keys, state->biorth_vals, state->biorth_valid,
        d_pulse_hw, d_k_all, d_pulse_offsets,
        d_obs_q, d_obs_k, d_obs_y, d_obs_cnt, d_any_tr,
        rrr_rho_thresh, B, G, d_sub, dk, db, dw, state->biorth_slots, is_mh
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return -((int)err);

    int rc = cuda_uscar_query_o1(uscar, d_obs_q, nullptr, (int)(B * 32u), d_obs_up, stream, d_top_bk, d_any_tr);
    if (rc != 0) return rc;

    rc = cuda_uscar_route_e8_top_buckets(
        d_obs_q, nullptr, uscar->d_bucket_centroids_e8, uscar->d_bucket_counts,
        uscar->max_leaf_cap, 1, d_rt_bkts,
        (int)B, dw, uscar->num_buckets, 1u, stream, 32u * dw,
        nullptr, d_any_tr
    );
    if (rc != 0) return rc;

    /* Step A: Deterministic disjoint (bucket, slot) assignment + unique dirty-bucket owner */
    scar_online_rrr_assign_slots_kernel<<<1u, 32u, 0, stream>>>(
        state->rrr_drain_count, d_obs_cnt, d_rt_bkts, *uscar,
        d_asgn_bkt, d_asgn_slot, d_bkt_own, B, d_any_tr
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return -((int)err);

    /* Step B: Parallel Ridge + Jacobi SVD + disjoint cartridge mint across all B batches */
    scar_online_rrr_mint_batch_kernel<<<B, 128u, 0, stream>>>(
        d_obs_q, d_obs_y, d_obs_up, d_obs_cnt, d_asgn_bkt, d_asgn_slot,
        *uscar, d_svd_work, B, db, dw, d_any_tr
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return -((int)err);

    /* Step C: Parallel orthogonal Cholesky-QR2 deflation (B*G CTAs in MH4, B CTAs in legacy!) */
    if (is_mh != 0) {
        scar_online_rrr_deflate_wfast_kernel<true><<<dim3(B, G), 128u, 0, stream>>>(
            state->w_fast, d_obs_k, d_obs_cnt, B, G, d_sub, dk, db, d_any_tr
        );
    } else {
        scar_online_rrr_deflate_wfast_kernel<false><<<dim3(B, 1u), 128u, 0, stream>>>(
            state->w_fast, d_obs_k, d_obs_cnt, B, G, d_sub, dk, db, d_any_tr
        );
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return -((int)err);

    /* Step D: Parallel unique-owner dirty-bucket 2^E dual refresh (0 B .local stack!) */
    scar_online_rrr_refresh_bucket_duals_kernel<<<B, 128u, 0, stream>>>(
        d_asgn_bkt, d_bkt_own, *uscar, B, dw, d_any_tr
    );
    err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -((int)err);
}

int cuda_scache_bus_full_fwd_bwd(
    ScarBusStateO1* state,
    ScarCudaUscarMirror* uscar,
    ScarStreamingE8Accum* e8_accum,
    const float* d_pulse_hf,
    const float* d_pulse_hw,
    const float* d_pulse_surprise,
    const int32_t* d_pulse_offsets,
    const uint32_t* d_T_pulsos,
    const uint8_t* d_qkv_codes_u8,
    const void* d_qkv_vor,
    uint32_t vernier_bits,
    const uint8_t* d_qkv_ta,
    const uint8_t* d_qkv_tb,
    const __half* d_qkv_bp,
    const __half* d_qkv_ap,
    const float* d_qkv_signs,
    const float* d_qkv_tau_gamma,
    float host_qkv_tau,
    float host_qkv_gamma,
    const uint8_t* d_tc_codes_u8,
    const void* d_tc_vor,
    const uint8_t* d_tc_ta,
    const uint8_t* d_tc_tb,
    const __half* d_tc_bp,
    const __half* d_tc_ap,
    const float* d_tc_signs,
    const float* d_tc_tau_gamma,
    float host_tc_tau,
    float host_tc_gamma,
    const float* d_golden_u_lang,
    const float* d_behrens_scharf,
    const float* d_head_scalars,
    float rrr_rho_thresh,
    uint32_t wy_chunk_size,
    int r_s,
    int r_fast,
    int update_state,
    float* d_bus_ctx_out,
    const float* d_grad_bus_ctx,
    float* d_grad_pulse_hf_out,
    float* d_grad_pulse_hw_out,
    float* d_bus_work_arena,
    size_t bus_work_floats,
    uint32_t B,
    uint32_t max_P,
    uint32_t d_form,
    uint32_t d_world,
    cudaStream_t stream,
    const uint8_t* d_pulse_ctrl,
    float s1_g0_theta,
    float s2_surprise_theta,
    float* d_out_x_qkv,
    float* d_out_dy_qkv,
    float* d_out_tri_in,
    float* d_out_g_tri,
    float* d_grad_hscalars_accum,
    int enable_proper_time_phase,
    float* d_pulse_hf_phase_inout,
    float* d_out_prop_t_pulse,
    int tc_r_s,
    int tc_r_fast,
    float* d_grad_behrens_scharf,
    uint32_t* d_uscar_hits,
    const uint16_t* d_qkv_shells_u16,
    const uint16_t* d_tc_shells_u16,
    float* d_sat_inv_inout,
    int skip_uscar_recompute_bwd,
    int fast_1slice,
    const ScarStepControlBlock* d_step_ctrl
) {
    (void)e8_accum;
    if (state == nullptr || B == 0u || max_P == 0u) return 0;

    uint32_t df = d_form;
    uint32_t dw = d_world;
    uint32_t db = state->d_bus;
    uint32_t dk = state->d_key;
    uint32_t G  = state->num_subspaces;
    uint32_t d_sub = db / ((G > 0u) ? G : 1u);
    int is_mh = (state->enable_scache_mh != 0u) ? 1 : 0;
    if (is_mh != 0 && !scar_core_mh_geometry_valid(db, dk, G)) return -2;
    uint32_t w_kdim  = scar_core_wy_head_key_dim(dk, is_mh);
    uint32_t wy_slots = scar_wy_default_ckpt_slots(w_kdim, is_mh);
    uint32_t in_qkv  = df + dw;
    uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
    int need_bwd = (d_grad_bus_ctx != nullptr) ? 1 : 0;
    int skip_uscar_eff = (skip_uscar_recompute_bwd != 0 && need_bwd != 0 &&
                          d_sat_inv_inout != nullptr && d_bus_ctx_out != nullptr) ? 1 : 0;
    int has_tc = (d_tc_codes_u8 != nullptr && d_golden_u_lang != nullptr) ? 1 : 0;
    int eff_tc_rs = (tc_r_s >= 0) ? tc_r_s : r_s;
    int eff_tc_rf = (tc_r_fast >= 0) ? tc_r_fast : r_fast;
    int max_rs    = (r_s > eff_tc_rs) ? r_s : eff_tc_rs;
    int max_rf    = (r_fast > eff_tc_rf) ? r_fast : eff_tc_rf;

    size_t p_cap = (size_t)max_P;
    size_t wf_floats = (size_t)B * (size_t)db * (size_t)w_kdim;
    size_t max_gemm_dim = (size_t)in_qkv;
    if ((size_t)out_qkv > max_gemm_dim) max_gemm_dim = (size_t)out_qkv;
    if (3ULL * (size_t)dw > max_gemm_dim) max_gemm_dim = 3ULL * (size_t)dw;
    size_t r_tot_sc = (size_t)scar_op_xa_scratch_per_row_floats((uint32_t)((max_rs > 0 ? max_rs : 0) + (max_rf > 0 ? max_rf : 0)));
    size_t top_bkt_elems = (p_cap > (size_t)B * 32ULL) ? (p_cap * 2ULL) : ((size_t)B * 64ULL);

    uint32_t eff_rl = (state->ring_len > 0u && state->ring_keys != nullptr &&
                       state->ring_vals != nullptr && state->ring_valid != nullptr) ? state->ring_len : 0u;
    uint32_t eff_bslots = (state->biorth_slots > 0u && state->biorth_keys != nullptr &&
                           state->biorth_dual_keys != nullptr && state->biorth_vals != nullptr &&
                           state->biorth_valid != nullptr &&
                           (!update_state || (state->biorth_world_anchors != nullptr && state->biorth_salience != nullptr)))
                          ? state->biorth_slots : 0u;
    bool use_split_rb = scar_scache_use_split_rb_fast(
        is_mh, update_state, eff_rl, eff_bslots, state->biorth_buckets, dk, db
    );

    size_t non_chol_req_floats = cuda_scache_bus_workspace_floats_ex(B, max_P, df, dw, db, dk, G, max_rs, max_rf, need_bwd, eff_rl, eff_bslots, state->biorth_buckets, 0, is_mh);
    size_t full_req_floats = cuda_scache_bus_workspace_floats(B, max_P, df, dw, db, dk, G, max_rs, max_rf, need_bwd, eff_rl, eff_bslots, state->biorth_buckets, is_mh);
    if (non_chol_req_floats > SIZE_MAX / sizeof(float) ||
        full_req_floats > SIZE_MAX / sizeof(float)) return -1;

    float* tmp_work = nullptr;
    double* tmp_bio_chol = nullptr;
    double* bio_chol_ptr = nullptr;
    uint8_t* tmp_rb_bwd = nullptr;
    float* work_base = d_bus_work_arena;
    size_t work_cap_fl = bus_work_floats;
    if (work_base == nullptr || work_cap_fl < non_chol_req_floats) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_work, full_req_floats * sizeof(float), stream));
        work_base = tmp_work;
        work_cap_fl = full_req_floats;
    }
    float* cur = work_base;
    auto align_cur64 = [&]() {
        uintptr_t a = (uintptr_t)(void*)cur;
        uintptr_t al = (a + 63u) & ~(uintptr_t)63u;
        cur = (float*)(void*)al;
    };

    auto fail_ret = [&](int code) -> int {
        if (tmp_rb_bwd)   scar_cuda_free_async(tmp_rb_bwd, stream);
        if (tmp_bio_chol) scar_cuda_free_async(tmp_bio_chol, stream);
        if (tmp_work)     scar_cuda_free_async(tmp_work, stream);
        return code;
    };

    size_t bio_chol_arena_floor_fl = work_cap_fl;
    uint32_t n_bkts = (state->biorth_buckets > 0u && eff_bslots >= state->biorth_buckets) ? state->biorth_buckets : 1u;
    uint32_t slots_per_bkt = (eff_bslots > 0u) ? (eff_bslots / n_bkts) : 0u;
    if (slots_per_bkt > SCAR_BIORTH_BUCKET_SMEM_MAX && (update_state || need_bwd)) {
        size_t spb = (size_t)slots_per_bkt;
        if (spb > (SIZE_MAX / sizeof(double)) / (spb + 129ULL) ||
            (size_t)B > (SIZE_MAX / sizeof(double)) / (spb * spb + 129ULL * spb)) {
            return fail_ret(-1);
        }
        size_t chol_bytes = (size_t)B * (spb * spb + 129ULL * spb) * sizeof(double);
        bool sliced_from_arena = false;
        if (work_cap_fl >= non_chol_req_floats && work_cap_fl <= SIZE_MAX / sizeof(float)) {
            uintptr_t base_addr   = (uintptr_t)(void*)work_base;
            size_t    cap_bytes   = work_cap_fl * sizeof(float);
            size_t    start_bytes = non_chol_req_floats * sizeof(float);
            if (cap_bytes <= (size_t)(UINTPTR_MAX - base_addr) && start_bytes <= cap_bytes) {
                uintptr_t end_addr     = base_addr + (uintptr_t)cap_bytes;
                uintptr_t start_addr   = base_addr + (uintptr_t)start_bytes;
                uintptr_t aligned_addr = 0u;
                if (scar_align64_uptr(start_addr, &aligned_addr) == 0 && aligned_addr <= end_addr &&
                    (end_addr - aligned_addr) >= chol_bytes) {
                    bio_chol_ptr = (double*)(void*)aligned_addr;
                    bio_chol_arena_floor_fl = (size_t)((aligned_addr - base_addr) / sizeof(float));
                    sliced_from_arena = true;
                }
            }
        }
        if (!sliced_from_arena) {
            cudaError_t ce = scar_cuda_malloc_async((void**)&tmp_bio_chol, chol_bytes, stream);
            if (ce != cudaSuccess) return fail_ret(-((int)ce));
            bio_chol_ptr = tmp_bio_chol;
        }
    }

    /* Fixed forward prefix offsets (preserved so d_y_qkv & cuda_scache_online_rrr_mint_and_deflate d_k_all never shift!)
     * Direct-write into caller d_out_x_qkv / d_out_tri_in / d_sat_inv_inout while advancing cur identically! */
    float* d_x_qkv      = (need_bwd && d_out_x_qkv != nullptr) ? d_out_x_qkv : cur; cur += p_cap * in_qkv;
    float* d_y_qkv      = cur; cur += p_cap * out_qkv;
    float* d_q_all      = cur; cur += p_cap * dk;
    float* d_k_all      = cur; cur += p_cap * dk;
    float* d_kc_save    = cur; cur += p_cap * dk;
    float* d_v_all      = cur; cur += p_cap * db;
    float* d_bet_all    = cur; cur += p_cap * G;
    float* d_wy_out     = cur; cur += p_cap * db;
    float* d_uscar_d    = cur; cur += p_cap * db;
    float* d_tri_in     = (need_bwd && has_tc && d_out_tri_in != nullptr) ? d_out_tri_in : cur; cur += p_cap * (3ULL * dw);
    float* d_tri_out    = cur; cur += p_cap * db;
    float* d_sat_inv    = (d_sat_inv_inout != nullptr) ? d_sat_inv_inout : cur; cur += p_cap;
    float* d_prop_t_p   = cur; cur += p_cap;
    float* d_horig_work = cur; cur += (size_t)B * dw;
    float* d_gemm_rot   = cur; cur += p_cap * max_gemm_dim;
    float* d_gemm_xa    = cur; cur += p_cap * r_tot_sc;
    int32_t* d_top_bk   = (int32_t*)cur; cur += top_bkt_elems;
    float* d_q_mh       = is_mh ? cur : nullptr; if (is_mh) cur += p_cap * dk;
    float* d_k_mh       = is_mh ? cur : nullptr; if (is_mh) cur += p_cap * dk;

    /* Wave 7A-1b Split-RB forward transient slabs strictly AFTER fixed prefix (64B-aligned double/uint64_t!) */
    float*    d_ring_buf      = nullptr;
    double*   d_ring_inv_ws   = nullptr;
    float*    d_bio_raw       = nullptr;
    uint64_t* d_bio_max_pack  = nullptr;
    double*   d_ring_gr_rd    = nullptr;
    double*   d_bio_dmax_bcos = nullptr;
    float*    d_init_r_keys   = nullptr;
    float*    d_init_r_vals   = nullptr;
    uint32_t* d_init_r_head   = nullptr;
    uint8_t*  d_init_r_val    = nullptr;
    if (use_split_rb) {
        if (eff_rl > 0u) {
            d_ring_buf = cur; cur += p_cap * db;
            align_cur64();
            d_ring_inv_ws = (double*)(void*)cur; cur += p_cap * 2ULL;
        }
        if (eff_bslots > 0u) {
            d_bio_raw = cur; cur += p_cap * db;
            align_cur64();
            d_bio_max_pack = (uint64_t*)(void*)cur; cur += p_cap * 2ULL;
        }
    }

    float* d_w_init_snap   = nullptr;
    float* d_wy_ckpt       = nullptr;
    float* d_kprev_snap    = nullptr;
    uint8_t* d_hasprev_snap = nullptr;
    float* d_horig_snap    = nullptr;
    float* d_bwd_carry_work = nullptr;
    float* d_orig_hist     = nullptr;
    uint8_t* d_orig_mode   = nullptr;
    float* d_hprev_hist    = nullptr;
    float* d_ring_save     = nullptr;
    float* d_bio_save      = nullptr;
    int32_t* d_r_wslot     = nullptr;
    float* d_r_ev_key      = nullptr;
    float* d_r_ev_val      = nullptr;
    uint8_t* d_r_ev_valid  = nullptr;
    int32_t* d_b_wslot     = nullptr;
    float* d_b_ev_key      = nullptr;
    float* d_b_ev_val      = nullptr;
    uint8_t* d_b_ev_valid  = nullptr;

    if (need_bwd) {
        size_t max_kd = (dk > dw) ? (size_t)dk : (size_t)dw;
        d_w_init_snap    = cur; cur += wf_floats;
        d_wy_ckpt        = cur; cur += (size_t)wy_slots * wf_floats;
        d_kprev_snap     = cur; cur += (size_t)B * dk;
        d_hasprev_snap   = (uint8_t*)cur; cur += (size_t)B;
        d_horig_snap     = cur; cur += (size_t)B * dw;
        d_bwd_carry_work = cur; cur += (size_t)B * (dk + 2ULL * dw + max_kd);
        if (has_tc) {
            d_orig_hist  = cur; cur += p_cap * dw;
            d_orig_mode  = (uint8_t*)cur; cur += p_cap;
            d_hprev_hist = cur; cur += p_cap * dw;
        }
        if (use_split_rb) {
            d_ring_save = d_ring_buf;
            d_bio_save  = d_bio_raw;
            if (eff_rl > 0u) {
                align_cur64();
                d_ring_gr_rd = (double*)(void*)cur; cur += p_cap * 2ULL;
                if (update_state) {
                    d_init_r_keys = cur; cur += (size_t)B * eff_rl * dk;
                    d_init_r_vals = cur; cur += (size_t)B * eff_rl * db;
                    d_init_r_head = (uint32_t*)cur; cur += (size_t)B;
                    d_init_r_val  = (uint8_t*)cur; cur += ((size_t)B * eff_rl + 3ULL) / 4ULL;
                }
            }
            if (eff_bslots > 0u) {
                align_cur64();
                d_bio_dmax_bcos = (double*)(void*)cur; cur += p_cap * 2ULL;
                if (update_state) {
                    d_b_wslot    = (int32_t*)cur; cur += p_cap;
                    d_b_ev_key   = cur; cur += p_cap * dk;
                    d_b_ev_val   = cur; cur += p_cap * db;
                    d_b_ev_valid = (uint8_t*)cur; cur += p_cap;
                }
            }
        } else {
            if (eff_rl > 0u)     { d_ring_save = cur; cur += p_cap * db; }
            if (eff_bslots > 0u) { d_bio_save  = cur; cur += p_cap * db; }
            if (update_state && eff_rl > 0u) {
                d_r_wslot    = (int32_t*)cur; cur += p_cap;
                d_r_ev_key   = cur; cur += p_cap * dk;
                d_r_ev_val   = cur; cur += p_cap * db;
                d_r_ev_valid = (uint8_t*)cur; cur += p_cap;
            }
            if (update_state && eff_bslots > 0u) {
                d_b_wslot    = (int32_t*)cur; cur += p_cap;
                d_b_ev_key   = cur; cur += p_cap * dk;
                d_b_ev_val   = cur; cur += p_cap * db;
                d_b_ev_valid = (uint8_t*)cur; cur += p_cap;
            }
        }
        cudaError_t e1 = cudaMemcpyAsync(d_w_init_snap, state->w_fast, wf_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (e1 != cudaSuccess) return fail_ret(-((int)e1));
        e1 = cudaMemcpyAsync(d_kprev_snap, state->k_prev, (size_t)B * dk * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (e1 != cudaSuccess) return fail_ret(-((int)e1));
        e1 = cudaMemcpyAsync(d_hasprev_snap, state->has_prev_key, (size_t)B * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream);
        if (e1 != cudaSuccess) return fail_ret(-((int)e1));
        if (has_tc) {
            if (state->h_origin != nullptr) {
                e1 = cudaMemcpyAsync(d_horig_snap, state->h_origin, (size_t)B * dw * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            } else {
                e1 = cudaMemsetAsync(d_horig_snap, 0, (size_t)B * dw * sizeof(float), stream);
            }
            if (e1 != cudaSuccess) return fail_ret(-((int)e1));
        }
    }

    /* 1. Concatenate [pulse_hf (unrotated!), pulse_hw] & project via BUS_QKV_E8 */
    cudaError_t err = cudaMemsetAsync(d_x_qkv, 0, p_cap * in_qkv * sizeof(float), stream);
    if (err != cudaSuccess) return fail_ret(-((int)err));
    scar_bus_concat_hf_hw_kernel<<<max_P, 128, 0, stream>>>(
        d_pulse_hf, d_pulse_hw, d_T_pulsos, d_x_qkv, max_P, df, dw
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return fail_ret(-((int)err));

    int rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_x_qkv, d_qkv_codes_u8, d_qkv_vor, vernier_bits,
        d_qkv_ta, d_qkv_tb, d_qkv_bp, d_qkv_ap,
        d_qkv_signs, d_qkv_tau_gamma, host_qkv_tau, host_qkv_gamma,
        d_y_qkv, d_gemm_rot, d_gemm_xa,
        (int)max_P, (int)out_qkv, (int)in_qkv, r_s, r_fast, stream, d_T_pulsos, d_qkv_shells_u16, fast_1slice
    );
    if (rc != 0) return fail_ret(rc);

    /* 2. USCARv2 O(1) GPU lookup (skipped in Stage-8 skip_uscar_eff mode where d_bus_ctx_out & d_sat_inv_inout are preserved!) */
    if (!skip_uscar_eff) {
        err = cudaMemsetAsync(d_uscar_d, 0, p_cap * db * sizeof(float), stream);
        if (err != cudaSuccess) return fail_ret(-((int)err));
        if (uscar != nullptr && uscar->num_buckets > 0u) {
            rc = cuda_uscar_query_o1(uscar, d_pulse_hw, d_T_pulsos, (int)max_P, d_uscar_d, stream, d_top_bk, nullptr, d_uscar_hits);
            if (rc != 0) return fail_ret(rc);
        }
    }

    /* 3. M5.13 Massively Parallel Q, K_clean, 1-hop K_bind, V, beta, minimal causal state, and parallel Tri-Compass! */
    scar_bus_prep_qkv_parallel_kernel<<<max_P, 128, 0, stream>>>(
        d_y_qkv, d_pulse_surprise, d_pulse_offsets, d_behrens_scharf,
        d_q_all, d_kc_save, d_v_all, d_bet_all,
        B, max_P, out_qkv, dk, db, G
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return fail_ret(-((int)err));

    scar_bus_prep_1hop_bind_kernel<<<max_P, 128, 0, stream>>>(
        d_kc_save, state->k_prev, state->has_prev_key, d_pulse_offsets, d_k_all,
        B, max_P, dk
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return fail_ret(-((int)err));

    if (is_mh != 0) {
        scar_mh_head_unit_norm_qk_kernel<<<max_P, 128, 0, stream>>>(
            d_q_all, d_k_all, d_T_pulsos, d_q_mh, d_k_mh, max_P, G, dk
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));
    }

    scar_bus_prep_causal_state_kernel<<<B, 256, 0, stream>>>(
        d_pulse_hw, d_pulse_surprise, d_pulse_ctrl, d_pulse_offsets, d_kc_save,
        state->k_prev, state->has_prev_key, state->proper_time, state->h_origin, state->h_prev,
        has_tc ? d_tri_in : nullptr, d_orig_hist, d_orig_mode,
        (enable_proper_time_phase != 0 || d_out_prop_t_pulse != nullptr) ? d_prop_t_p : nullptr,
        d_horig_work, has_tc, update_state, B, max_P, dk, dw
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return fail_ret(-((int)err));

    if (has_tc) {
        scar_bus_tricompass_parallel_kernel<<<max_P, 128, 0, stream>>>(
            d_pulse_hw, d_pulse_offsets, d_golden_u_lang, d_orig_hist,
            (state->h_prev != nullptr) ? d_horig_work : nullptr,
            d_hprev_hist, d_tri_in, B, max_P, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));
    }

    if (d_out_prop_t_pulse != nullptr) {
        err = cudaMemcpyAsync(d_out_prop_t_pulse, d_prop_t_p, p_cap * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return fail_ret(-((int)err));
    }

    /* Optional Planar SO(2) ProperTime phase rotation AFTER BUS_QKV_E8 read & proper_time accumulation! */
    if (enable_proper_time_phase != 0 && d_pulse_hf_phase_inout != nullptr && !need_bwd) {
        rc = cuda_proper_time_so2_rotate_pulses(
            d_pulse_hf_phase_inout, nullptr, d_prop_t_p, d_T_pulsos, max_P, df, 1.0f, stream
        );
        if (rc != 0) return fail_ret(rc);
    }

    /* 4. Unified Chunkwise WY Scan (wy_chunk_size = 64 unclamped, gamma_i retention!)
     *    Keep w_fast_target distinct from d_w_init_snap so stateless bwd (update_state == 0) never overwrites W_0! */
    float* w_fast_target = state->w_fast;
    if (!update_state) {
        w_fast_target = cur; cur += wf_floats;
        err = cudaMemcpyAsync(w_fast_target, state->w_fast, wf_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return fail_ret(-((int)err));
    }
    rc = cuda_wy_fwd_scan(
        is_mh ? d_q_mh : d_q_all, is_mh ? d_k_mh : d_k_all, d_v_all, d_bet_all, d_pulse_offsets,
        w_fast_target, d_wy_out,
        B, max_P / B, G, d_sub, dk, wy_chunk_size, 1, stream, max_P, is_mh,
        need_bwd ? d_wy_ckpt : nullptr, need_bwd ? wy_slots : 0u
    );
    if (rc != 0) return fail_ret(rc);

    /* 5. Optional Tri-Compass E8 GEMM (skipped cleanly when d_tc_codes_u8 == nullptr OR Stage-8 skip_uscar_eff mode!) */
    if (has_tc && !skip_uscar_eff) {
        rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            d_tri_in, d_tc_codes_u8, d_tc_vor, vernier_bits,
            d_tc_ta, d_tc_tb, d_tc_bp, d_tc_ap,
            d_tc_signs, d_tc_tau_gamma, host_tc_tau, host_tc_gamma,
            d_tri_out, d_gemm_rot, d_gemm_xa,
            (int)max_P, (int)db, (int)(3u * dw), eff_tc_rs, eff_tc_rf, stream, d_T_pulsos, d_tc_shells_u16, fast_1slice
        );
        if (rc != 0) return fail_ret(rc);
    }

    /* 6. SlidingRing + BiorthogonalDualWheel + Zero-Preserving Saturation (Wave 7A-1b Split-RB vs Legacy) */
    uint32_t ring_grid_tiles = 1u;
    if (use_split_rb) {
        if (eff_rl > 0u) {
            uint32_t avg_L = ((max_P - 1u) / B) + 1u;
            ring_grid_tiles = ((avg_L - 1u) / SCAR_RING_BANDED_TILE_Q) + 1u;
            if (ring_grid_tiles > 65535u) ring_grid_tiles = 65535u;

            const float*    rk_init_src   = state->ring_keys;
            const float*    rv_init_src   = state->ring_vals;
            const uint8_t*  rval_init_src = state->ring_valid;
            const uint32_t* rhd_init_src  = state->ring_head;
            if (need_bwd && update_state) {
                if ((err = cudaMemcpyAsync(d_init_r_keys, state->ring_keys, (size_t)B * eff_rl * dk * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                if ((err = cudaMemcpyAsync(d_init_r_vals, state->ring_vals, (size_t)B * eff_rl * db * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                if ((err = cudaMemcpyAsync(d_init_r_val,  state->ring_valid, (size_t)B * eff_rl, cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                if (state->ring_head != nullptr) {
                    if ((err = cudaMemcpyAsync(d_init_r_head, state->ring_head, (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                } else {
                    if ((err = cudaMemsetAsync(d_init_r_head, 0, (size_t)B * sizeof(uint32_t), stream)) != cudaSuccess) return fail_ret(-((int)err));
                }
                rk_init_src   = d_init_r_keys;
                rv_init_src   = d_init_r_vals;
                rval_init_src = d_init_r_val;
                rhd_init_src  = d_init_r_head;
            }
            if ((err = cudaMemsetAsync(d_ring_buf,    0, p_cap * db * sizeof(float),  stream)) != cudaSuccess) return fail_ret(-((int)err));
            if ((err = cudaMemsetAsync(d_ring_inv_ws, 0, p_cap * sizeof(double),      stream)) != cudaSuccess) return fail_ret(-((int)err));
            scar_ring_banded_fwd_kernel<<<dim3(B, ring_grid_tiles), 128, 0, stream>>>(
                d_q_all, d_k_all, d_v_all, d_pulse_offsets,
                rk_init_src, rv_init_src, rval_init_src, rhd_init_src,
                d_ring_buf, d_ring_inv_ws, B, max_P, eff_rl, dk, db
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));

            if (update_state) {
                scar_ring_commit_final_state_kernel<<<B, 256, 0, stream>>>(
                    d_k_all, d_v_all, d_pulse_offsets,
                    state->ring_keys, state->ring_vals, state->ring_valid, state->ring_head,
                    B, max_P, eff_rl, dk, db
                );
                err = cudaGetLastError();
                if (err != cudaSuccess) return fail_ret(-((int)err));
            }
        }
        if (eff_bslots > 0u) {
            if ((err = cudaMemsetAsync(d_bio_raw,      0, p_cap * db * sizeof(float),    stream)) != cudaSuccess) return fail_ret(-((int)err));
            if ((err = cudaMemsetAsync(d_bio_max_pack, 0, p_cap * sizeof(uint64_t),      stream)) != cudaSuccess) return fail_ret(-((int)err));
            if (d_b_wslot != nullptr) {
                if ((err = cudaMemsetAsync(d_b_wslot, 0xFF, p_cap * sizeof(int32_t), stream)) != cudaSuccess) return fail_ret(-((int)err));
            }
            scar_biorth_bucket_fwd_kernel<<<dim3(B, n_bkts), 256, 0, stream>>>(
                d_q_all, d_k_all, d_v_all, d_pulse_hw, d_pulse_surprise, d_pulse_offsets,
                state->biorth_keys, state->biorth_dual_keys, state->biorth_vals,
                state->biorth_world_anchors, state->biorth_salience, state->biorth_valid,
                d_bio_raw, d_bio_max_pack,
                d_b_wslot, d_b_ev_key, d_b_ev_val, d_b_ev_valid,
                s2_surprise_theta, update_state, B, max_P, eff_bslots, n_bkts, dk, db, dw, d_step_ctrl
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));
        }
        if (!skip_uscar_eff) {
            scar_bus_fuse_parallel_kernel<<<max_P, 128, 0, stream>>>(
                d_pulse_offsets,
                d_wy_out, d_ring_buf, d_bio_raw, d_bio_max_pack,
                has_tc ? d_tri_out : nullptr, d_uscar_d, d_head_scalars,
                d_bus_ctx_out, d_sat_inv, B, max_P, db
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));
        }
    } else if (!skip_uscar_eff || eff_rl > 0u || eff_bslots > 0u) {
        scar_bus_ring_biorth_fuse_kernel<<<B, 256, 0, stream>>>(
            d_q_all, d_k_all, d_v_all, d_pulse_hw, d_pulse_surprise, d_pulse_offsets,
            skip_uscar_eff ? nullptr : d_wy_out,
            (has_tc && !skip_uscar_eff) ? d_tri_out : nullptr,
            skip_uscar_eff ? nullptr : d_uscar_d,
            d_head_scalars,
            state->ring_keys, state->ring_vals, state->ring_valid, state->ring_head,
            state->biorth_keys, state->biorth_dual_keys, state->biorth_vals,
            state->biorth_world_anchors, state->biorth_salience, state->biorth_valid,
            skip_uscar_eff ? nullptr : d_bus_ctx_out,
            skip_uscar_eff ? nullptr : d_sat_inv,
            d_ring_save, d_bio_save,
            s1_g0_theta, s2_surprise_theta, update_state, B, max_P,
            eff_rl, eff_bslots, state->biorth_buckets, dk, db, dw,
            bio_chol_ptr,
            d_r_wslot, d_r_ev_key, d_r_ev_val, d_r_ev_valid,
            d_b_wslot, d_b_ev_key, d_b_ev_val, d_b_ev_valid,
            is_mh, d_step_ctrl
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));
    }

    /* 7. Device-Triggered Online RRR Minting into USCARv2 + Orthogonal W_fast Deflation (BUG-10: ONLY when !need_bwd!) */
    if (!need_bwd && update_state && uscar != nullptr && uscar->num_buckets > 0u && rrr_rho_thresh > 0.0f) {
        rc = scar_cuda_launch_online_rrr_4stage(
            state, uscar, d_pulse_hw, d_k_all, d_pulse_offsets, rrr_rho_thresh,
            cur, d_top_bk, B, G, d_sub, dk, db, dw, stream
        );
        if (rc != 0) return fail_ret(rc);
    }

    /* 8. Connected Analytical Backward Pass (WY-64 + Ring + DualWheel + Tri-Compass + h_origin Adjoints!) */
    if (need_bwd) {
        float* d_g_wy     = cur; cur += p_cap * db;
        float* d_g_tri    = has_tc ? ((d_out_g_tri != nullptr) ? d_out_g_tri : cur) : nullptr; if (has_tc) cur += p_cap * db;
        float* d_g_drv    = cur; cur += p_cap * db;
        float* d_dq       = cur; cur += p_cap * dk;
        float* d_dk       = cur; cur += p_cap * dk;
        float* d_dv       = cur; cur += p_cap * db;
        float* d_dbeta    = cur; cur += p_cap * G;
        float* d_g_tri_in = has_tc ? cur : nullptr; if (has_tc) cur += p_cap * (3ULL * dw);
        float* d_dy_qkv   = (d_out_dy_qkv != nullptr) ? d_out_dy_qkv : cur; cur += p_cap * out_qkv;
        float* d_dx_qkv   = cur; cur += p_cap * in_qkv;

        scar_bus_fusion_bwd_kernel<<<max_P, 128, 0, stream>>>(
            d_grad_bus_ctx, d_bus_ctx_out, d_sat_inv,
            d_wy_out, d_ring_save, d_bio_save, d_head_scalars, d_T_pulsos,
            d_g_wy, d_g_tri, d_grad_hscalars_accum, max_P, db, d_g_drv,
            use_split_rb ? d_bio_max_pack : nullptr
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));

        /* Reverse Chunkwise WY-64 Adjoint (Level-1 checkpoints pre-populated by fwd!) */
        rc = cuda_wy_bwd_scan(
            is_mh ? d_q_mh : d_q_all, is_mh ? d_k_mh : d_k_all, d_v_all, d_bet_all, d_w_init_snap,
            d_g_wy, d_pulse_offsets,
            d_dq, d_dk, d_dv, d_dbeta,
            d_wy_ckpt, wy_slots, B, 0u, G, d_sub, dk, wy_chunk_size, 1, stream, max_P, is_mh, 1
        );
        if (rc != 0) return fail_ret(rc);

        /* Pull back MH per-head unit_2e BEFORE Ring & DualWheel accumulate global (d_dq, d_dk)! */
        if (is_mh != 0) {
            scar_mh_head_unit_norm_qk_bwd_inplace_kernel<<<max_P, 128, 0, stream>>>(
                d_q_all, d_k_all, d_q_mh, d_k_mh, d_T_pulsos, d_dq, d_dk, max_P, G, dk
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));
        }

        /* Ring & DualWheel Analytical Pullback into (d_dq, d_dk, d_dv) */
        uint32_t rl = eff_rl;
        uint32_t bslots = eff_bslots;
        if (use_split_rb) {
            if (rl > 0u) {
                if ((err = cudaMemsetAsync(d_ring_gr_rd, 0, p_cap * sizeof(double), stream)) != cudaSuccess) return fail_ret(-((int)err));
                scar_ring_banded_bwd_dq_kernel<<<dim3(B, ring_grid_tiles), 128, 0, stream>>>(
                    d_q_all, d_k_all, d_v_all, d_g_drv, d_ring_save, d_head_scalars, d_pulse_offsets,
                    update_state ? d_init_r_keys : state->ring_keys,
                    update_state ? d_init_r_vals : state->ring_vals,
                    update_state ? d_init_r_val  : state->ring_valid,
                    update_state ? d_init_r_head : state->ring_head,
                    d_ring_inv_ws, d_ring_gr_rd, d_dq, B, max_P, rl, dk, db
                );
                err = cudaGetLastError();
                if (err != cudaSuccess) return fail_ret(-((int)err));

                scar_ring_banded_bwd_dkv_kernel<<<dim3(B, ring_grid_tiles), 128, 0, stream>>>(
                    d_q_all, d_k_all, d_v_all, d_g_drv, d_head_scalars, d_pulse_offsets,
                    d_ring_inv_ws, d_ring_gr_rd, d_dk, d_dv, B, max_P, rl, dk, db
                );
                err = cudaGetLastError();
                if (err != cudaSuccess) return fail_ret(-((int)err));
            }
            if (bslots > 0u) {
                if ((err = cudaMemsetAsync(d_bio_dmax_bcos, 0, p_cap * sizeof(double), stream)) != cudaSuccess) return fail_ret(-((int)err));
                scar_biorth_bwd_prep_ghgate_kernel<<<max_P, 128, 0, stream>>>(
                    d_g_drv, d_bio_raw, d_bio_max_pack, d_head_scalars, d_pulse_offsets,
                    d_bio_dmax_bcos, B, max_P, db
                );
                err = cudaGetLastError();
                if (err != cudaSuccess) return fail_ret(-((int)err));

                if ((uint64_t)B > UINT64_MAX / ((uint64_t)bslots + 1ULL)) return fail_ret(-2);
                size_t b_k_fl = (size_t)B * bslots * dk;
                size_t b_v_fl = (size_t)B * bslots * db;
                if (b_k_fl > SIZE_MAX / 4ULL || b_v_fl > SIZE_MAX / 4ULL) return fail_ret(-2);
                size_t b_grad_fl = 2ULL * b_k_fl + b_v_fl;
                if (b_grad_fl > (SIZE_MAX / (2ULL * sizeof(float))) - (size_t)B * bslots) return fail_ret(-2);
                size_t copy_fl  = update_state ? b_grad_fl : 0ULL;
                size_t u8_cnt   = update_state ? ((size_t)B * bslots) : 0ULL;
                size_t rb_bytes = (copy_fl + b_grad_fl) * sizeof(float) + u8_cnt;
                size_t rb_need_fl = (rb_bytes > SIZE_MAX - 63ULL) ? SIZE_MAX : (SCAR_ALIGN64(rb_bytes) / sizeof(float));
                size_t used_fl = (size_t)(cur - work_base);
                size_t aligned_off_fl = (used_fl + 15ULL) & ~15ULL;
                uint8_t* rb_buf = nullptr;
                if (rb_need_fl != SIZE_MAX && aligned_off_fl <= bio_chol_arena_floor_fl && (bio_chol_arena_floor_fl - aligned_off_fl) >= rb_need_fl) {
                    rb_buf = (uint8_t*)(work_base + aligned_off_fl);
                } else {
                    err = scar_cuda_malloc_async((void**)&tmp_rb_bwd, rb_bytes, stream);
                    if (err != cudaSuccess) return fail_ret(-((int)err));
                    rb_buf = tmp_rb_bwd;
                }

                float* rb_f = (float*)(void*)rb_buf;
                float* rb_gb_k = rb_f; rb_f += b_k_fl;
                float* rb_gb_d = rb_f; rb_f += b_k_fl;
                float* rb_gb_v = rb_f; rb_f += b_v_fl;
                err = cudaMemsetAsync(rb_buf, 0, b_grad_fl * sizeof(float), stream);
                if (err != cudaSuccess) return fail_ret(-((int)err));

                float*   rb_b_k   = state->biorth_keys;
                float*   rb_b_d   = state->biorth_dual_keys;
                float*   rb_b_v   = state->biorth_vals;
                uint8_t* rb_b_val = state->biorth_valid;
                if (update_state) {
                    rb_b_k = rb_f; rb_f += b_k_fl;
                    rb_b_d = rb_f; rb_f += b_k_fl;
                    rb_b_v = rb_f; rb_f += b_v_fl;
                    rb_b_val = (uint8_t*)rb_f;
                    if ((err = cudaMemcpyAsync(rb_b_k,   state->biorth_keys,      b_k_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_b_d,   state->biorth_dual_keys, b_k_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_b_v,   state->biorth_vals,      b_v_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_b_val, state->biorth_valid,     (size_t)B * bslots,     cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                }

                scar_biorth_bucket_bwd_kernel<<<dim3(B, n_bkts), 256, 0, stream>>>(
                    d_q_all, d_g_drv, d_bio_max_pack, d_bio_dmax_bcos, d_head_scalars, d_pulse_offsets,
                    rb_b_k, rb_b_d, rb_b_v, rb_b_val,
                    d_b_wslot, d_b_ev_key, d_b_ev_val, d_b_ev_valid,
                    rb_gb_k, rb_gb_d, rb_gb_v,
                    d_dq, d_dk, d_dv, B, max_P, bslots, n_bkts, dk, db
                );
                err = cudaGetLastError();
                if (err != cudaSuccess) return fail_ret(-((int)err));
                if (tmp_rb_bwd) {
                    scar_cuda_free_async(tmp_rb_bwd, stream);
                    tmp_rb_bwd = nullptr;
                }
            }
        } else if (rl > 0u || bslots > 0u) {
            if ((uint64_t)B > UINT64_MAX / ((uint64_t)rl + (uint64_t)bslots + 1ULL)) return fail_ret(-2);
            size_t r_k_fl = (size_t)B * rl * dk;
            size_t r_v_fl = (size_t)B * rl * db;
            size_t b_k_fl = (size_t)B * bslots * dk;
            size_t b_v_fl = (size_t)B * bslots * db;
            if (b_k_fl > SIZE_MAX / 4ULL || r_k_fl > SIZE_MAX / 4ULL ||
                r_v_fl > SIZE_MAX / 4ULL || b_v_fl > SIZE_MAX / 4ULL) {
                return fail_ret(-2);
            }
            size_t grad_fl = r_k_fl + r_v_fl + 2ULL * b_k_fl + b_v_fl;
            if (grad_fl > (SIZE_MAX / (2ULL * sizeof(float))) - ((size_t)B * rl + (size_t)B * bslots)) {
                return fail_ret(-2);
            }
            size_t copy_fl = update_state ? grad_fl : 0ULL;
            size_t u8_cnt  = update_state ? ((size_t)B * rl + (size_t)B * bslots) : 0ULL;
            size_t rb_bytes = (copy_fl + grad_fl) * sizeof(float) + u8_cnt;
            size_t rb_need_fl = (rb_bytes > SIZE_MAX - 63ULL) ? SIZE_MAX : (SCAR_ALIGN64(rb_bytes) / sizeof(float));
            size_t used_fl = (size_t)(cur - work_base);
            size_t aligned_off_fl = (used_fl + 15ULL) & ~15ULL;
            uint8_t* rb_buf = nullptr;
            if (rb_need_fl != SIZE_MAX && aligned_off_fl <= bio_chol_arena_floor_fl && (bio_chol_arena_floor_fl - aligned_off_fl) >= rb_need_fl) {
                rb_buf = (uint8_t*)(work_base + aligned_off_fl);
            } else {
                err = scar_cuda_malloc_async((void**)&tmp_rb_bwd, rb_bytes, stream);
                if (err != cudaSuccess) return fail_ret(-((int)err));
                rb_buf = tmp_rb_bwd;
            }

            float* rb_f = (float*)(void*)rb_buf;
            float* rb_gr_k = rb_f; rb_f += r_k_fl;
            float* rb_gr_v = rb_f; rb_f += r_v_fl;
            float* rb_gb_k = rb_f; rb_f += b_k_fl;
            float* rb_gb_d = rb_f; rb_f += b_k_fl;
            float* rb_gb_v = rb_f; rb_f += b_v_fl;
            err = cudaMemsetAsync(rb_buf, 0, grad_fl * sizeof(float), stream);
            if (err != cudaSuccess) return fail_ret(-((int)err));

            float* rb_r_k  = state->ring_keys;
            float* rb_r_v  = state->ring_vals;
            uint8_t* rb_r_val = state->ring_valid;
            float* rb_b_k  = state->biorth_keys;
            float* rb_b_d  = state->biorth_dual_keys;
            float* rb_b_v  = state->biorth_vals;
            uint8_t* rb_b_val = state->biorth_valid;

            if (update_state) {
                rb_r_k = rb_f; rb_f += r_k_fl;
                rb_r_v = rb_f; rb_f += r_v_fl;
                rb_b_k = rb_f; rb_f += b_k_fl;
                rb_b_d = rb_f; rb_f += b_k_fl;
                rb_b_v = rb_f; rb_f += b_v_fl;
                uint8_t* rb_u8 = (uint8_t*)rb_f;
                rb_r_val = rb_u8; rb_u8 += (size_t)B * rl;
                rb_b_val = rb_u8;
                if (rl > 0u) {
                    if ((err = cudaMemcpyAsync(rb_r_k, state->ring_keys,  r_k_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_r_v, state->ring_vals,  r_v_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_r_val, state->ring_valid, (size_t)B * rl, cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                }
                if (bslots > 0u) {
                    if ((err = cudaMemcpyAsync(rb_b_k, state->biorth_keys,      b_k_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_b_d, state->biorth_dual_keys, b_k_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_b_v, state->biorth_vals,      b_v_fl * sizeof(float), cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                    if ((err = cudaMemcpyAsync(rb_b_val, state->biorth_valid,   (size_t)B * bslots, cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) return fail_ret(-((int)err));
                }
            }

            scar_bus_ring_biorth_bwd_kernel<<<B, 256, 0, stream>>>(
                d_q_all, d_g_drv, d_ring_save, d_bio_save, d_head_scalars, d_pulse_offsets,
                rb_r_k, rb_r_v, rb_r_val,
                rb_b_k, rb_b_d, rb_b_v, rb_b_val,
                d_r_wslot, d_r_ev_key, d_r_ev_val, d_r_ev_valid,
                d_b_wslot, d_b_ev_key, d_b_ev_val, d_b_ev_valid,
                rb_gr_k, rb_gr_v, rb_gb_k, rb_gb_d, rb_gb_v,
                d_dq, d_dk, d_dv, bio_chol_ptr,
                B, max_P, rl, bslots, state->biorth_buckets, dk, db
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));
            if (tmp_rb_bwd) {
                scar_cuda_free_async(tmp_rb_bwd, stream);
                tmp_rb_bwd = nullptr;
            }
        }

        if (has_tc) {
            /* Connected Tri-Compass E8 Backward -> d_g_tri_in [max_P, 3*dw] */
            rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                d_g_tri, d_tc_codes_u8, d_tc_vor, vernier_bits,
                d_tc_ta, d_tc_tb, d_tc_bp, d_tc_ap,
                d_tc_signs, d_tc_tau_gamma, host_tc_tau, host_tc_gamma,
                d_g_tri_in, d_gemm_rot, d_gemm_xa,
                (int)max_P, (int)db, (int)(3u * dw), eff_tc_rs, eff_tc_rf, stream, d_T_pulsos, d_tc_shells_u16, fast_1slice
            );
            if (rc != 0) return fail_ret(rc);
        }

        /* M5.13 / Wave 7A-1a Split Parallel QKV/1-hop/Behrens-Scharf Backward (zero-atomic partial reduction over dead d_gemm_rot!) */
        err = cudaMemsetAsync(d_dy_qkv, 0, p_cap * out_qkv * sizeof(float), stream);
        if (err != cudaSuccess) return fail_ret(-((int)err));

        size_t bs_per_cta = (size_t)SCAR_BEHRENS_TOTAL_ROWS * (size_t)dk;
        size_t gemm_rot_floats = 0ULL;
        uint32_t bs_ctas = 0u;
        if (d_behrens_scharf != nullptr && d_grad_behrens_scharf != nullptr && bs_per_cta > 0ULL &&
            scar_checked_mul_sz(p_cap, max_gemm_dim, &gemm_rot_floats) == 0) {
            size_t cap_ctas = gemm_rot_floats / bs_per_cta;
            if (cap_ctas > (size_t)SCAR_BEHRENS_BWD_MAX_CTAS) cap_ctas = (size_t)SCAR_BEHRENS_BWD_MAX_CTAS;
            if (cap_ctas > p_cap) cap_ctas = p_cap;
            bs_ctas = (uint32_t)cap_ctas;
        }
        if (bs_ctas >= 1u) {
            err = cudaMemsetAsync(d_gemm_rot, 0, (size_t)bs_ctas * bs_per_cta * sizeof(float), stream);
            if (err != cudaSuccess) return fail_ret(-((int)err));
        }

        uint32_t bs_grid = (bs_ctas >= 1u) ? bs_ctas : max_P;
        float* bs_g_dst  = (bs_ctas >= 1u) ? d_gemm_rot : d_grad_behrens_scharf;
        int bs_partial   = (bs_ctas >= 1u) ? 1 : 0;

        scar_bus_prep_behrens_bwd_kernel<<<bs_grid, 128, 0, stream>>>(
            d_y_qkv, d_pulse_offsets, d_behrens_scharf,
            d_q_all, d_dq, d_dy_qkv,
            B, max_P, dk, 0u, out_qkv, 0u, dk, bs_g_dst, bs_partial
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));
        scar_bus_prep_dk_1hop_bwd_kernel<<<max_P, 128, 0, stream>>>(
            d_pulse_offsets, d_k_all, d_kc_save, d_kprev_snap, d_hasprev_snap, d_dk,
            d_dy_qkv, B, max_P, out_qkv, dk
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));
        scar_bus_prep_behrens_bwd_kernel<<<bs_grid, 128, 0, stream>>>(
            d_y_qkv, d_pulse_offsets, d_behrens_scharf,
            d_kc_save, d_dy_qkv, d_dy_qkv,
            B, max_P, out_qkv, dk, out_qkv, dk, dk, bs_g_dst, bs_partial
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));
        if (bs_ctas >= 1u) {
            uint32_t red_blocks = (uint32_t)((bs_per_cta + 127ULL) / 128ULL);
            scar_bus_reduce_behrens_grad_kernel<<<red_blocks, 128, 0, stream>>>(
                d_gemm_rot, d_grad_behrens_scharf, bs_ctas, (uint32_t)bs_per_cta
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));
        }
        scar_bus_prep_dv_dbeta_bwd_kernel<<<max_P, 128, 0, stream>>>(
            d_y_qkv, d_pulse_surprise, d_pulse_offsets, d_v_all, d_dv, d_dbeta,
            d_dy_qkv, B, max_P, out_qkv, dk, db, G
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));

        if (has_tc) {
            scar_bus_tricompass_bwd_parallel_kernel<<<max_P, 128, 0, stream>>>(
                d_pulse_hw, d_pulse_offsets, d_golden_u_lang,
                d_tri_in, d_orig_hist, d_hprev_hist,
                d_g_tri_in, d_grad_pulse_hw_out, B, max_P, dw
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));

            scar_bus_horig_bwd_causal_kernel<<<B, 256, 0, stream>>>(
                d_pulse_hw, d_pulse_offsets, d_orig_hist, d_horig_snap, d_orig_mode,
                d_g_tri_in, d_grad_pulse_hw_out, d_bwd_carry_work, B, max_P, dk, dw
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return fail_ret(-((int)err));
        }

        /* BUS_QKV_E8 Backward -> d_dx_qkv -> accumulate into d_grad_pulse_hf_out & d_grad_pulse_hw_out */
        rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
            d_dy_qkv, d_qkv_codes_u8, d_qkv_vor, vernier_bits,
            d_qkv_ta, d_qkv_tb, d_qkv_bp, d_qkv_ap,
            d_qkv_signs, d_qkv_tau_gamma, host_qkv_tau, host_qkv_gamma,
            d_dx_qkv, d_gemm_rot, d_gemm_xa,
            (int)max_P, (int)out_qkv, (int)in_qkv, r_s, r_fast, stream, d_T_pulsos, d_qkv_shells_u16, fast_1slice
        );
        if (rc != 0) return fail_ret(rc);

        scar_bus_split_dx_qkv_kernel<<<max_P, 128, 0, stream>>>(
            d_dx_qkv, d_T_pulsos, d_grad_pulse_hf_out, d_grad_pulse_hw_out, max_P, df, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_ret(-((int)err));
    }

    if (tmp_rb_bwd)   { cudaError_t ferr = scar_cuda_free_async(tmp_rb_bwd, stream);   if (err == cudaSuccess) err = ferr; }
    if (tmp_bio_chol) { cudaError_t ferr = scar_cuda_free_async(tmp_bio_chol, stream); if (err == cudaSuccess) err = ferr; }
    if (tmp_work)     { cudaError_t ferr = scar_cuda_free_async(tmp_work, stream);     if (err == cudaSuccess) err = ferr; }
    if (err != cudaSuccess) return -((int)err);
    return 0;
}

int cuda_scache_online_rrr_mint_and_deflate(
    ScarBusStateO1* state,
    ScarCudaUscarMirror* uscar,
    const float* d_pulse_hw,
    const float* d_k_all,
    const int32_t* d_pulse_offsets,
    float rrr_rho_thresh,
    float* d_bus_work_arena,
    size_t bus_work_floats,
    uint32_t B,
    uint32_t max_P,
    uint32_t d_form,
    uint32_t d_world,
    cudaStream_t stream
) {
    if (state == nullptr || uscar == nullptr || uscar->num_buckets == 0u ||
        !(rrr_rho_thresh > 0.0f) || B == 0u || max_P == 0u) {
        return 0;
    }

    uint32_t df = d_form;
    uint32_t dw = d_world;
    uint32_t db = state->d_bus;
    uint32_t dk = state->d_key;
    uint32_t G  = state->num_subspaces;
    uint32_t d_sub = db / ((G > 0u) ? G : 1u);
    if (state->enable_scache_mh != 0u && !scar_core_mh_geometry_valid(db, dk, G)) return -2;
    uint32_t in_qkv  = df + dw;
    uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
    size_t p_cap = (size_t)max_P;

    const float* k_all_use = d_k_all;
    size_t k_end_offset = 0ULL;
    if (k_all_use == nullptr) {
        size_t k_all_offset = p_cap * (size_t)(in_qkv + out_qkv + dk);
        k_end_offset = k_all_offset + p_cap * (size_t)dk;
        if (d_bus_work_arena == nullptr || bus_work_floats < k_end_offset) {
            return -1;
        }
        k_all_use = d_bus_work_arena + k_all_offset;
    }

    size_t per_b_rrr = scar_rrr_per_batch_work_floats(dw, dk, db);
    if ((size_t)B > (SIZE_MAX / sizeof(float)) / (per_b_rrr + 64ULL)) return -1;
    size_t top_bkt_elems = (p_cap > (size_t)B * 32ULL) ? (p_cap * 2ULL) : ((size_t)B * 64ULL);
    if (top_bkt_elems > (SIZE_MAX / sizeof(float)) - ((size_t)B * per_b_rrr + 64ULL)) return -1;
    size_t rrr_floats = top_bkt_elems + (size_t)B * per_b_rrr + 64ULL;

    float* tmp_rrr = nullptr;
    float* rrr_cur = nullptr;
    if (d_bus_work_arena != nullptr && rrr_floats <= SIZE_MAX - k_end_offset && bus_work_floats >= k_end_offset + rrr_floats) {
        rrr_cur = d_bus_work_arena + k_end_offset;
    } else {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_rrr, rrr_floats * sizeof(float), stream));
        rrr_cur = tmp_rrr;
    }

    int32_t* d_top_bk = (int32_t*)rrr_cur; rrr_cur += top_bkt_elems;
    int rc = scar_cuda_launch_online_rrr_4stage(
        state, uscar, d_pulse_hw, k_all_use, d_pulse_offsets, rrr_rho_thresh,
        rrr_cur, d_top_bk, B, G, d_sub, dk, db, dw, stream
    );
    if (tmp_rrr) {
        cudaError_t ferr = scar_cuda_free_async(tmp_rrr, stream);
        if (rc == 0 && ferr != cudaSuccess) rc = -((int)ferr);
    }
    return rc;
}

/* ============================================================================
 * 7. Conflict-Free Geodesic Tangent Merge on S^{D-1} (Zero 1/M Dilution!)
 *    Orthogonal worker tangent vectors merge with weight ~ 1.0; collinear copies
 *    automatically normalize to 1/M via normalized Gram SPD Cholesky!
 * ============================================================================ */

__global__ void scar_conflict_free_tangent_merge_kernel(
    const float* __restrict__ d_base_poles,     /* [R, D] */
    const float* __restrict__ d_worker_deltas,  /* [M_workers, R, D] */
    float* __restrict__ d_merged_poles_out,     /* [R, D] */
    int M_workers,
    int R,
    int D,
    float ridge_gram
) {
    int r = (int)blockIdx.x;
    if (r >= R || D <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ double s_vnorm[32];
    __shared__ double s_wdot[32];
    __shared__ double s_gram[32 * 32];
    __shared__ double s_coeff[32];

    int M_eff = (M_workers <= 32) ? M_workers : 32;
    const float* w_base = d_base_poles + (size_t)r * (size_t)D;
    float* w_out = d_merged_poles_out + (size_t)r * (size_t)D;

    /* Unit-normalize base pole w_r */
    double w2 = 0.0;
    for (int d = tid; d < D; d += 128) {
        float wv = scar_dev_sanitize(w_base[d]);
        w2 += (double)wv * (double)wv;
    }
    double inv_w_d = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(w2, warp, lane));

    if (M_eff <= 0 || inv_w_d == 0.0) {
        for (int d = tid; d < D; d += 128) {
            w_out[d] = (inv_w_d > 0.0) ? (float)((double)scar_dev_sanitize(w_base[d]) * inv_w_d) : ((d == 0) ? 1.0f : 0.0f);
        }
        return;
    }

    /* Project each worker delta onto T_{w_r} S^{D-1} and compute tangent norms in FP64 */
    #pragma unroll 1
    for (int m = 0; m < M_eff; ++m) {
        const float* dm = d_worker_deltas + ((size_t)m * (size_t)R + (size_t)r) * (size_t)D;
        double dw = 0.0;
        for (int d = tid; d < D; d += 128) {
            double wu = (double)scar_dev_sanitize(w_base[d]) * inv_w_d;
            dw += (double)scar_dev_sanitize(dm[d]) * wu;
        }
        double dw_tot = scar_dev_coop128_reduce_sum_f64(dw, warp, lane);
        if (tid == 0) s_wdot[m] = dw_tot;
        __syncthreads();

        double vn2 = 0.0;
        for (int d = tid; d < D; d += 128) {
            double wu = (double)scar_dev_sanitize(w_base[d]) * inv_w_d;
            double vt = (double)scar_dev_sanitize(dm[d]) - dw_tot * wu;
            vn2 += vt * vt;
        }
        double vn2_tot = scar_dev_coop128_reduce_sum_f64(vn2, warp, lane);
        if (tid == 0) s_vnorm[m] = sqrt(fmax(vn2_tot, 0.0));
        __syncthreads();
    }

    /* Build cosine Gram matrix G_hat[i, j] = <v_hat_i, v_hat_j> + ridge * delta_ij */
    double reg = (scar_isfinite_f32(ridge_gram) && ridge_gram > 1e-6f) ? (double)ridge_gram : 1e-3;
    #pragma unroll 1
    for (int i = 0; i < M_eff; ++i) {
        #pragma unroll 1
        for (int j = 0; j <= i; ++j) {
            double g_ij = 0.0;
            if (s_vnorm[i] > 1e-30 && s_vnorm[j] > 1e-30) {
                const float* di = d_worker_deltas + ((size_t)i * (size_t)R + (size_t)r) * (size_t)D;
                const float* dj = d_worker_deltas + ((size_t)j * (size_t)R + (size_t)r) * (size_t)D;
                double inv_ni = 1.0 / s_vnorm[i];
                double inv_nj = 1.0 / s_vnorm[j];
                for (int d = tid; d < D; d += 128) {
                    double wu = (double)scar_dev_sanitize(w_base[d]) * inv_w_d;
                    double vi = ((double)scar_dev_sanitize(di[d]) - s_wdot[i] * wu) * inv_ni;
                    double vj = ((double)scar_dev_sanitize(dj[d]) - s_wdot[j] * wu) * inv_nj;
                    g_ij += vi * vj;
                }
                g_ij = scar_dev_coop128_reduce_sum_f64(g_ij, warp, lane);
                if (i == j) g_ij += reg;
            } else if (i == j) {
                g_ij = 1.0;
            }
            if (tid == 0) {
                s_gram[i * M_eff + j] = g_ij;
                s_gram[j * M_eff + i] = g_ij;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        for (int m = 0; m < M_eff; ++m) {
            s_coeff[m] = (s_vnorm[m] > 1e-30) ? 1.0 : 0.0;
        }
        scar_dev_spd_cholesky_solve_f64(M_eff, 1, s_gram, s_coeff);
        for (int m = 0; m < M_eff; ++m) {
            if (!(s_coeff[m] >= 0.0)) s_coeff[m] = 0.0;
            if (s_coeff[m] > 2.0) s_coeff[m] = 2.0;
        }
    }
    __syncthreads();

    /* Form merged tangent vector Delta = sum_m coeff[m] * v_m in FP64 and retract via Exp_{w_r}(Delta) */
    double del_n2 = 0.0;
    for (int d = tid; d < D; d += 128) {
        double wu = (double)scar_dev_sanitize(w_base[d]) * inv_w_d;
        double acc_d = 0.0;
        for (int m = 0; m < M_eff; ++m) {
            if (s_vnorm[m] > 1e-30 && s_coeff[m] > 0.0) {
                const float* dm = d_worker_deltas + ((size_t)m * (size_t)R + (size_t)r) * (size_t)D;
                double vt = (double)scar_dev_sanitize(dm[d]) - s_wdot[m] * wu;
                acc_d += s_coeff[m] * vt;
            }
        }
        del_n2 += acc_d * acc_d;
    }
    double del_norm = sqrt(fmax(scar_dev_coop128_reduce_sum_f64(del_n2, warp, lane), 0.0));
    double theta_eff = fmin(del_norm, SCAR_PI_F64);
    double c_th = cos(theta_eff);
    double s_scale = (del_norm > 1e-30) ? (sin(theta_eff) / del_norm) : 0.0;

    double out_n2 = 0.0;
    for (int d = tid; d < D; d += 128) {
        double wu = (double)scar_dev_sanitize(w_base[d]) * inv_w_d;
        double acc_d = 0.0;
        for (int m = 0; m < M_eff; ++m) {
            if (s_vnorm[m] > 1e-30 && s_coeff[m] > 0.0) {
                const float* dm = d_worker_deltas + ((size_t)m * (size_t)R + (size_t)r) * (size_t)D;
                double vt = (double)scar_dev_sanitize(dm[d]) - s_wdot[m] * wu;
                acc_d += s_coeff[m] * vt;
            }
        }
        double rd = c_th * wu + s_scale * acc_d;
        out_n2 += rd * rd;
        w_out[d] = scar_dev_clamp_f64_to_f32(rd);
    }
    double inv_out = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(out_n2, warp, lane));
    if (inv_out > 0.0) {
        for (int d = tid; d < D; d += 128) {
            w_out[d] = scar_dev_sanitize((float)((double)w_out[d] * inv_out));
        }
    }
}

int cuda_biorthogonal_conflict_free_tangent_merge(
    const float* d_base_poles,
    const float* d_worker_deltas,
    float* d_merged_poles_out,
    int M_workers,
    int R,
    int D,
    float ridge_gram,
    cudaStream_t stream
) {
    if (M_workers > 32) return -2;
    if (R <= 0 || D <= 0) return 0;
    scar_conflict_free_tangent_merge_kernel<<<R, 128, 0, stream>>>(
        d_base_poles, d_worker_deltas, d_merged_poles_out,
        M_workers, R, D, ridge_gram
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

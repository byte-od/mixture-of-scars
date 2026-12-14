/*
 * native/src/cuda/cayley_mos_grouped.cu
 *
 * Phase 2 & 3 Sovereign CUDA Unrestricted-Rank Symplectic Cayley-Woodbury,
 * Fused Conjugate Lie Adjoint, Active-Row Indirect Execution, Grouped 2-Bit Radix MoS,
 * and Reversible FWHT-64 + BlockCayley Harmonic Mixers:
 *   - Unrestricted rank (r = 4, 8, 16, 32, 64+) via 2x2 Schur Complement (r_tile <= 16) + Strang
 *   - Fused O(1)-activation Conjugate Symplectic Lie Adjoint (M_fwd^{-T} = J M_rev^{-1} J^T + Midpoint rule)
 *   - In-generator Top-K MoS (0 invert_bank!) for E up to 1024+ in strict 2-bit ternary:
 *     GPU atomic histogram (expert_counts) + exclusive scan (expert_offsets) + radix scatter (sorted_pair_idx)
 *   - Exact Rational C^1 Riemannian tangent pullback psi'(z) = 3*tau^2*z^2 / (tau^2 + |z|^3)^2 (<grad, w> = 0, Zero-STE!)
 *   - Reversible FWHT-64 + BlockCayley harmonic mixer (MIX_W_E8, MIX_F_E8)
 */

#include "scar_cuda_common.cuh"

/* ============================================================================
 * 1. Unrestricted-Rank Symplectic Cayley-Woodbury Forward/Inverse via 2x2 Schur + Strang
 *    Uses single-source SCAR_HD scar_gauss_jordan_f64_inline() from scar_math_2e.h
 *    (NaN/Inf pivot rejection + 0.0 failure return).
 *    Layout: d_x [N, D], d_u [N, r_tot, D], d_v [N, r_tot, D] (coalesced along D!)
 * ============================================================================ */

/* Single-source active Cayley-Woodbury rank trimming from MoS top-K gates */
SCAR_DEV int scar_dev_cayley_eff_rank(
    const float* d_topk_gates,
    int n,
    int r_tot,
    int rb,
    int K,
    int rm
) {
    int r_eff = r_tot;
    if (d_topk_gates != nullptr && K > 0 && rm > 0 && rb >= 0 && r_tot > 0 &&
        (uint64_t)(unsigned)rb + (uint64_t)(unsigned)K * (uint64_t)(unsigned)rm <= (uint64_t)(unsigned)r_tot) {
        int n_pos = 0;
        const float* g_row = d_topk_gates + (size_t)n * (size_t)K;
        for (int q = 0; q < K; ++q) {
            if (scar_dev_sanitize(g_row[q]) > 0.0f) {
                n_pos = q + 1;
            }
        }
        r_eff = (int)((uint64_t)(unsigned)rb + (uint64_t)(unsigned)n_pos * (uint64_t)(unsigned)rm);
    }
    return r_eff;
}

/* Single-source 128T Cayley-Woodbury tile16 Gram + 2x2 Schur/Full-GJ solve + state/adjoint update.
 * Pure .shared SMEM (0 generic SMEM pointers, 0 .local spills; IsBwd=0 forward, IsBwd=1 reverse adjoint). */
template <int IsBwd>
SCAR_DEV void scar_dev_cayley_tile16_step(
    const float* u_tile,
    const float* v_tile,
    float* cur_x,
    float* cur_gx,
    float* gu_tile,
    float* gv_tile,
    int D,
    int r,
    double dt_tile,
    int tid
) {
    constexpr int NRHS = IsBwd ? 2 : 1;
    const double alpha_fwd   = 0.5 * dt_tile;
    const double alpha_solve = IsBwd ? -alpha_fwd : alpha_fwd;

    __shared__ double s_vtu[SCAR_CAYLEY_R_TILE_MAX][SCAR_CAYLEY_R_TILE_MAX];
    __shared__ double s_vtv[SCAR_CAYLEY_R_TILE_MAX][SCAR_CAYLEY_R_TILE_MAX];
    __shared__ double s_utu[SCAR_CAYLEY_R_TILE_MAX][SCAR_CAYLEY_R_TILE_MAX];
    __shared__ double s_b1[SCAR_CAYLEY_R_TILE_MAX][NRHS];
    __shared__ double s_b2[SCAR_CAYLEY_R_TILE_MAX][NRHS];
    __shared__ double s_w1[SCAR_CAYLEY_R_TILE_MAX][NRHS];
    __shared__ double s_w2[SCAR_CAYLEY_R_TILE_MAX][NRHS];
    union CayleyTileSmem {
        struct {
            float u_c[SCAR_CAYLEY_R_TILE_MAX][65];
            float v_c[SCAR_CAYLEY_R_TILE_MAX][65];
            float x_c[64];
            float g_c[64];
        } gram;
        struct {
            double A_mat[SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX];
            double aug[SCAR_CAYLEY_R_TILE_MAX * (SCAR_CAYLEY_R_TILE_MAX + NRHS)];
            double S_mat[SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX];
            double rhs2[SCAR_CAYLEY_R_TILE_MAX * NRHS];
        } s;
        struct {
            double M_full[(2 * SCAR_CAYLEY_R_TILE_MAX) * (2 * SCAR_CAYLEY_R_TILE_MAX)];
            double rhs_full[(2 * SCAR_CAYLEY_R_TILE_MAX) * NRHS];
        } f;
    };
    __shared__ CayleyTileSmem sm;

    for (int idx = tid; idx < SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX; idx += 128) {
        int gi = idx >> 4;
        int gj = idx & 15;
        s_vtu[gi][gj] = 0.0;
        s_vtv[gi][gj] = 0.0;
        s_utu[gi][gj] = 0.0;
    }
    if (tid < SCAR_CAYLEY_R_TILE_MAX) {
        #pragma unroll
        for (int c = 0; c < NRHS; ++c) {
            s_b1[tid][c] = 0.0;
            s_b2[tid][c] = 0.0;
        }
    }
    __syncthreads();

    const int rr  = r * r;
    const int r64 = r * 64;
    #pragma unroll 1
    for (int d0 = 0; d0 < D; d0 += 64) {
        int cnt = (D - d0 >= 64) ? 64 : (D - d0);
        if (tid < cnt) {
            sm.gram.x_c[tid] = cur_x[d0 + tid];
            if constexpr (IsBwd != 0) {
                sm.gram.g_c[tid] = cur_gx[d0 + tid];
            }
        }
        for (int idx = tid; idx < r64; idx += 128) {
            int ri = idx >> 6;
            int ci = idx & 63;
            if (ci < cnt) {
                size_t off = (size_t)ri * (size_t)D + (size_t)(d0 + ci);
                sm.gram.u_c[ri][ci] = scar_dev_clamp_finite(u_tile[off], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS);
                sm.gram.v_c[ri][ci] = scar_dev_clamp_finite(v_tile[off], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS);
            } else {
                sm.gram.u_c[ri][ci] = 0.0f;
                sm.gram.v_c[ri][ci] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < r) {
            double vx = 0.0, ux = 0.0;
            double vg = 0.0, ug = 0.0;
            for (int c = 0; c < cnt; ++c) {
                double xd = (double)sm.gram.x_c[c];
                double ud = (double)sm.gram.u_c[tid][c];
                double vd = (double)sm.gram.v_c[tid][c];
                vx += vd * xd;
                ux += ud * xd;
                if constexpr (IsBwd != 0) {
                    double gd = (double)sm.gram.g_c[c];
                    vg += vd * gd;
                    ug += ud * gd;
                }
            }
            s_b1[tid][0] += vx;
            s_b2[tid][0] += ux;
            if constexpr (IsBwd != 0) {
                s_b1[tid][1] += vg;
                s_b2[tid][1] += ug;
            }
        }
        for (int idx = tid; idx < rr; idx += 128) {
            int i = idx / r;
            int j = idx - i * r;
            double d_vu = 0.0;
            if (j <= i) {
                double d_vv = 0.0, d_uu = 0.0;
                for (int c = 0; c < cnt; ++c) {
                    double vi_c = (double)sm.gram.v_c[i][c];
                    double ui_c = (double)sm.gram.u_c[i][c];
                    double vj_c = (double)sm.gram.v_c[j][c];
                    double uj_c = (double)sm.gram.u_c[j][c];
                    d_vu += vi_c * uj_c;
                    d_vv += vi_c * vj_c;
                    d_uu += ui_c * uj_c;
                }
                s_vtu[i][j] += d_vu;
                s_vtv[i][j] += d_vv;
                s_utu[i][j] += d_uu;
            } else {
                for (int c = 0; c < cnt; ++c) {
                    d_vu += (double)sm.gram.v_c[i][c] * (double)sm.gram.u_c[j][c];
                }
                s_vtu[i][j] += d_vu;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < rr; idx += 128) {
        int i = idx / r;
        int j = idx - i * r;
        if (j < i) {
            s_vtv[j][i] = s_vtv[i][j];
            s_utu[j][i] = s_utu[i][j];
        }
    }
    __syncthreads();

    if (tid == 0) {
        double* A_mat = sm.s.A_mat;
        double* aug   = sm.s.aug;
        int nrhs1 = r + NRHS;
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < r; ++j) {
                A_mat[i * r + j]     = ((i == j) ? 1.0 : 0.0) + alpha_solve * s_vtu[i][j];
                aug[i * nrhs1 + j]   = -alpha_solve * s_vtv[i][j];
            }
            #pragma unroll
            for (int c = 0; c < NRHS; ++c) {
                aug[i * nrhs1 + r + c] = s_b1[i][c];
            }
        }
        double piv_a = scar_gauss_jordan_f64_inline(r, nrhs1, A_mat, aug);
        bool solved = false;
        if (piv_a > SCAR_CAYLEY_SCHUR_PIV_A_F64) {
            double* S_mat = sm.s.S_mat;
            double* rhs2  = sm.s.rhs2;
            for (int i = 0; i < r; ++i) {
                #pragma unroll
                for (int c = 0; c < NRHS; ++c) {
                    double c2_w = 0.0;
                    for (int k = 0; k < r; ++k) {
                        c2_w += (alpha_solve * s_utu[i][k]) * aug[k * nrhs1 + r + c];
                    }
                    rhs2[i * NRHS + c] = s_b2[i][c] - c2_w;
                }
                for (int j = 0; j < r; ++j) {
                    double d2_ij = ((i == j) ? 1.0 : 0.0) - alpha_solve * s_vtu[j][i];
                    double c2_wb = 0.0;
                    for (int k = 0; k < r; ++k) {
                        c2_wb += (alpha_solve * s_utu[i][k]) * aug[k * nrhs1 + j];
                    }
                    S_mat[i * r + j] = d2_ij - c2_wb;
                }
            }
            if (scar_gauss_jordan_f64_inline(r, NRHS, S_mat, rhs2) > SCAR_CAYLEY_SCHUR_PIV_S_F64) {
                for (int i = 0; i < r; ++i) {
                    #pragma unroll
                    for (int c = 0; c < NRHS; ++c) s_w2[i][c] = rhs2[i * NRHS + c];
                }
                for (int i = 0; i < r; ++i) {
                    #pragma unroll
                    for (int c = 0; c < NRHS; ++c) {
                        double wb = 0.0;
                        for (int j = 0; j < r; ++j) wb += aug[i * nrhs1 + j] * s_w2[j][c];
                        s_w1[i][c] = aug[i * nrhs1 + r + c] - wb;
                    }
                }
                solved = true;
            }
        }
        if (!solved) {
            int n2 = 2 * r;
            double* M_full   = sm.f.M_full;
            double* rhs_full = sm.f.rhs_full;
            for (int i = 0; i < r; ++i) {
                #pragma unroll
                for (int c = 0; c < NRHS; ++c) {
                    rhs_full[i * NRHS + c]       = s_b1[i][c];
                    rhs_full[(r + i) * NRHS + c] = s_b2[i][c];
                }
                for (int j = 0; j < r; ++j) {
                    M_full[i * n2 + j]             = ((i == j) ? 1.0 : 0.0) + alpha_solve * s_vtu[i][j];
                    M_full[i * n2 + (r + j)]       = -alpha_solve * s_vtv[i][j];
                    M_full[(r + i) * n2 + j]       =  alpha_solve * s_utu[i][j];
                    M_full[(r + i) * n2 + (r + j)] = ((i == j) ? 1.0 : 0.0) - alpha_solve * s_vtu[j][i];
                }
            }
            if (scar_gauss_jordan_f64_inline(n2, NRHS, M_full, rhs_full) >= SCAR_CAYLEY_GJ_PIV_F64) {
                for (int i = 0; i < r; ++i) {
                    #pragma unroll
                    for (int c = 0; c < NRHS; ++c) {
                        s_w1[i][c] = rhs_full[i * NRHS + c];
                        s_w2[i][c] = rhs_full[(r + i) * NRHS + c];
                    }
                }
            } else {
                for (int i = 0; i < r; ++i) {
                    #pragma unroll
                    for (int c = 0; c < NRHS; ++c) {
                        s_w1[i][c] = 0.0;
                        s_w2[i][c] = 0.0;
                    }
                }
            }
        }
    }
    __syncthreads();

    if constexpr (IsBwd == 0) {
        for (int d = tid; d < D; d += 128) {
            double pz = 0.0;
            for (int i = 0; i < r; ++i) {
                pz += (double)scar_dev_clamp_finite(u_tile[(size_t)i * (size_t)D + (size_t)d], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS) * s_w1[i][0] -
                      (double)scar_dev_clamp_finite(v_tile[(size_t)i * (size_t)D + (size_t)d], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS) * s_w2[i][0];
            }
            cur_x[d] = (float)((double)cur_x[d] - dt_tile * pz);
        }
    } else {
        for (int d = tid; d < D; d += 128) {
            double yd  = (double)cur_x[d];
            double gyd = (double)cur_gx[d];
            double p_wy = 0.0, p_wg = 0.0;
            for (int i = 0; i < r; ++i) {
                double ud = (double)scar_dev_clamp_finite(u_tile[(size_t)i * (size_t)D + (size_t)d], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS);
                double vd = (double)scar_dev_clamp_finite(v_tile[(size_t)i * (size_t)D + (size_t)d], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS);
                p_wy += ud * s_w1[i][0] - vd * s_w2[i][0];
                p_wg += ud * s_w1[i][1] - vd * s_w2[i][1];
            }
            double md   = yd  + alpha_fwd * p_wy;
            double lamd = gyd + alpha_fwd * p_wg;
            cur_x[d]  = scar_dev_sanitize((float)(yd  + dt_tile * p_wy));
            cur_gx[d] = scar_dev_sanitize((float)(gyd + dt_tile * p_wg));
            if (gu_tile && gv_tile) {
                for (int i = 0; i < r; ++i) {
                    double gu_id = -dt_tile * (s_w1[i][0] * lamd - s_w1[i][1] * md);
                    double gv_id =  dt_tile * (s_w2[i][0] * lamd - s_w2[i][1] * md);
                    gu_tile[(size_t)i * (size_t)D + (size_t)d] = scar_dev_sanitize((float)gu_id);
                    gv_tile[(size_t)i * (size_t)D + (size_t)d] = scar_dev_sanitize((float)gv_id);
                }
            }
        }
    }
    __syncthreads();
}

__global__ void scar_cayley_schur_strang_fwd_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_u,
    const float* __restrict__ d_v,
    const float* __restrict__ d_topk_gates,
    float* __restrict__ d_y_out,
    int N,
    int D,
    int r_tot,
    int rb,
    int K,
    int rm,
    float dt,
    int reverse_strang,
    const uint32_t* __restrict__ d_N_active
) {
    int n = (int)blockIdx.x;
    if (n >= N || D <= 0 || D > INT32_MAX - 128 || r_tot > INT32_MAX - SCAR_CAYLEY_R_TILE_MAX) return;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    float* y_cur = d_y_out + (size_t)n * (size_t)D;
    if (d_N_active != nullptr && (uint32_t)n >= d_N_active[0]) {
        for (int d = tid; d < D; d += 128) {
            y_cur[d] = 0.0f;
        }
        return;
    }

    const float* x_in = d_x + (size_t)n * (size_t)D;

    /* Copy sanitized input x -> y_cur with 2^E dynamic range check */
    float lmax = 0.0f;
    for (int d = tid; d < D; d += 128) {
        float xv = scar_dev_sanitize(x_in[d]);
        lmax = fmaxf(lmax, fabsf(xv));
        y_cur[d] = xv;
    }
    float x_amax = scar_dev_coop128_reduce_amax_f32(lmax, warp, lane);

    int r_eff = scar_dev_cayley_eff_rank(d_topk_gates, n, r_tot, rb, K, rm);

    if (r_eff <= 0 || dt == 0.0f || !scar_isfinite_f32(dt) || x_amax == 0.0f) {
        return;
    }

    /* Optional 2^E row scaling if |x| > 1e15 or < 1e-15 (Gate 1 extreme safety!) */
    bool need_sx = (x_amax > SCAR_SAT_FP32_AMAX_FALLBACK_F32 || x_amax < 1e-15f);
    int e_x = 0;
    if (need_sx) {
        float s1, s2, inv1, inv2;
        int iz;
        scar_pow2_scales_from_amax_2e(x_amax, &s1, &s2, &inv1, &inv2, &e_x, &iz);
        for (int d = tid; d < D; d += 128) {
            y_cur[d] = (y_cur[d] * s1) * s2;
        }
        __syncthreads();
    }

    const int r_tile_max = SCAR_CAYLEY_R_TILE_MAX;
    const int num_tiles  = (int)(((uint64_t)(unsigned)r_eff + (uint64_t)(unsigned)(r_tile_max - 1)) / (uint64_t)(unsigned)r_tile_max);
    const double dt_tile = (double)dt;

    const float* u_base = d_u + (size_t)n * (size_t)r_tot * (size_t)D;
    const float* v_base = d_v + (size_t)n * (size_t)r_tot * (size_t)D;

    #pragma unroll 1
    for (int step = 0; step < num_tiles; ++step) {
        int t_idx = reverse_strang ? (num_tiles - 1 - step) : step;
        int r0 = t_idx * r_tile_max;
        int r = (r_eff - r0 >= r_tile_max) ? r_tile_max : (r_eff - r0);
        scar_dev_cayley_tile16_step<0>(
            u_base + (size_t)r0 * (size_t)D,
            v_base + (size_t)r0 * (size_t)D,
            y_cur, nullptr, nullptr, nullptr,
            D, r, dt_tile, tid
        );
    }

    if (need_sx) {
        for (int d = tid; d < D; d += 128) {
            y_cur[d] = scar_dev_scale_2step(y_cur[d], e_x);
        }
    }
}

int cuda_cayley_woodbury_schur_strang_fwd(
    const float* d_x,
    const float* d_u,
    const float* d_v,
    float* d_y_out,
    int N,
    int D,
    int r_tot,
    float dt,
    int reverse_strang,
    cudaStream_t stream,
    const float* d_topk_gates,
    int rb,
    int K,
    int rm,
    const uint32_t* d_N_active
) {
    if (N <= 0 || D <= 0) return 0;
    if (D > INT32_MAX - 128 || r_tot > INT32_MAX - SCAR_CAYLEY_R_TILE_MAX) return -2;
    scar_cayley_schur_strang_fwd_kernel<<<N, 128, 0, stream>>>(
        d_x, d_u, d_v, d_topk_gates, d_y_out, N, D, r_tot, rb, K, rm, dt, reverse_strang, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * 3. Fused Conjugate Symplectic Lie Adjoint (O(1) Activations, Unrestricted Rank!)
 *    Uses M_fwd^{-T} = J M_rev^{-1} J^T & Rank-2 Midpoint m = 0.5*(x_prev + y),
 *    lambda = 0.5*(grad_y + grad_x), simultaneously solving [w_y | w_gy] via 2x2 Schur!
 * ============================================================================ */

__global__ void scar_cayley_adjoint_halfstep_kernel(
    const float* __restrict__ d_y_cur,
    const float* __restrict__ d_u,
    const float* __restrict__ d_v,
    const float* __restrict__ d_topk_gates,
    const float* __restrict__ d_grad_y,
    float* __restrict__ d_x_prev_out,
    float* __restrict__ d_grad_x_out,
    float* __restrict__ d_grad_u_out,
    float* __restrict__ d_grad_v_out,
    int N,
    int D,
    int r_tot,
    int rb,
    int K,
    int rm,
    float dt
) {
    int n = (int)blockIdx.x;
    if (n >= N || D <= 0 || D > INT32_MAX - 128 || r_tot > INT32_MAX - SCAR_CAYLEY_R_TILE_MAX) return;

    int tid = (int)threadIdx.x; /* 128 threads */

    const float* y_in  = d_y_cur + (size_t)n * (size_t)D;
    const float* gy_in = d_grad_y + (size_t)n * (size_t)D;
    float* cur_x  = d_x_prev_out + (size_t)n * (size_t)D;
    float* cur_gx = d_grad_x_out + (size_t)n * (size_t)D;

    for (int d = tid; d < D; d += 128) {
        cur_x[d]  = scar_dev_sanitize(y_in[d]);
        cur_gx[d] = scar_dev_sanitize(gy_in[d]);
    }
    __syncthreads();

    int r_eff = scar_dev_cayley_eff_rank(d_topk_gates, n, r_tot, rb, K, rm);

    if (r_eff <= 0 || dt == 0.0f || !scar_isfinite_f32(dt)) {
        if (d_grad_u_out && d_grad_v_out && r_tot > 0) {
            size_t tot_rd = (size_t)r_tot * (size_t)D;
            float* gu_b = d_grad_u_out + (size_t)n * tot_rd;
            float* gv_b = d_grad_v_out + (size_t)n * tot_rd;
            for (size_t idx = (size_t)tid; idx < tot_rd; idx += 128ULL) {
                gu_b[idx] = 0.0f;
                gv_b[idx] = 0.0f;
            }
        }
        return;
    }

    const int r_tile_max = SCAR_CAYLEY_R_TILE_MAX;
    const int num_tiles  = (int)(((uint64_t)(unsigned)r_eff + (uint64_t)(unsigned)(r_tile_max - 1)) / (uint64_t)(unsigned)r_tile_max);
    const double dt_tile = (double)dt;

    const float* u_base = d_u + (size_t)n * (size_t)r_tot * (size_t)D;
    const float* v_base = d_v + (size_t)n * (size_t)r_tot * (size_t)D;
    float* gu_base = d_grad_u_out ? (d_grad_u_out + (size_t)n * (size_t)r_tot * (size_t)D) : nullptr;
    float* gv_base = d_grad_v_out ? (d_grad_v_out + (size_t)n * (size_t)r_tot * (size_t)D) : nullptr;

    if (r_eff < r_tot && gu_base && gv_base) {
        size_t tail_start = (size_t)r_eff * (size_t)D;
        size_t tot_rd     = (size_t)r_tot * (size_t)D;
        for (size_t idx = tail_start + (size_t)tid; idx < tot_rd; idx += 128ULL) {
            gu_base[idx] = 0.0f;
            gv_base[idx] = 0.0f;
        }
    }

    /* Traverse Strang tiles in EXACT reverse order (num_tiles - 1 .. 0) */
    #pragma unroll 1
    for (int t_idx = num_tiles - 1; t_idx >= 0; --t_idx) {
        int r0 = t_idx * r_tile_max;
        int r  = (r_eff - r0 >= r_tile_max) ? r_tile_max : (r_eff - r0);
        scar_dev_cayley_tile16_step<1>(
            u_base + (size_t)r0 * (size_t)D,
            v_base + (size_t)r0 * (size_t)D,
            cur_x, cur_gx,
            gu_base ? (gu_base + (size_t)r0 * (size_t)D) : nullptr,
            gv_base ? (gv_base + (size_t)r0 * (size_t)D) : nullptr,
            D, r, dt_tile, tid
        );
    }
}

int cuda_cayley_adjoint_halfstep(
    const float* d_y_cur,
    const float* d_u,
    const float* d_v,
    const float* d_grad_y,
    float* d_x_prev_out,
    float* d_grad_x_out,
    float* d_grad_u_out,
    float* d_grad_v_out,
    int N,
    int D,
    int r_tot,
    float dt,
    cudaStream_t stream,
    const float* d_topk_gates,
    int rb,
    int K,
    int rm
) {
    if (N <= 0 || D <= 0) return 0;
    if (D > INT32_MAX - 128 || r_tot > INT32_MAX - SCAR_CAYLEY_R_TILE_MAX) return -2;
    scar_cayley_adjoint_halfstep_kernel<<<N, 128, 0, stream>>>(
        d_y_cur, d_u, d_v, d_topk_gates, d_grad_y,
        d_x_prev_out, d_grad_x_out, d_grad_u_out, d_grad_v_out,
        N, D, r_tot, rb, K, rm, dt
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * 4. In-Generator Top-K Grouped 2-Bit Radix MoS (0 invert_bank, 0 FP32 copies!)
 *    Supports E up to 4096+ with GPU Atomic Histogram + Exclusive Scan + Grouped GEMM
 * ============================================================================ */

/* Pass 1: Score E specialist poles with C^1 cap & select Top-K (K <= 4), increment expert_counts */
__global__ void scar_mos_score_topk_hist_kernel(
    const float* __restrict__ d_h_cond,     /* [M_act, d_cond] */
    const float* __restrict__ d_mos_poles,  /* [E, d_cond] */
    const float* __restrict__ d_mos_kg,     /* [2, E] row0=kappa, row1=gamma */
    int32_t* __restrict__ d_topk_ids,       /* [M_act, K] */
    float* __restrict__ d_topk_gates,       /* [M_act, K] */
    int32_t* __restrict__ d_expert_counts,  /* [E] */
    int M_act,
    int d_cond,
    int E,
    int K,
    const uint32_t* __restrict__ d_N_active
) {
    int m = (int)blockIdx.x;
    if (m >= M_act || d_cond <= 0 || d_cond > INT32_MAX - 512 || E <= 0 || E > INT32_MAX - 128 || K <= 0 || K > INT32_MAX - 128) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    if (d_N_active != nullptr && (uint32_t)m >= d_N_active[0]) {
        for (int q = tid; q < K; q += 128) {
            d_topk_ids[(size_t)m * (size_t)K + (size_t)q] = 0;
            d_topk_gates[(size_t)m * (size_t)K + (size_t)q] = 0.0f;
        }
        return;
    }
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_hc[512]; /* 512-channel SMEM tile (2 KiB SMEM, supports arbitrary d_cond) */

    const float* hc_raw = d_h_cond + (size_t)m * (size_t)d_cond;
    double hc_sq = 0.0;
    for (int c = tid; c < d_cond; c += 128) {
        float v = scar_dev_sanitize(hc_raw[c]);
        hc_sq += (double)v * (double)v;
    }
    double inv_hc = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(hc_sq, warp, lane));

    /* Per-thread top-K candidates across assigned experts e = tid, tid+128, ... */
    int k_eff = (K > (int)SCAR_MOS_MAX_TOPK) ? (int)SCAR_MOS_MAX_TOPK : K;
    if (k_eff > E) k_eff = E;
    float best_eff[SCAR_MOS_MAX_TOPK] = {-1.0f, -1.0f, -1.0f, -1.0f};
    float best_g[SCAR_MOS_MAX_TOPK]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int   best_e[SCAR_MOS_MAX_TOPK]   = {0, 0, 0, 0};

    /* 128-expert outer / 512-channel inner SMEM tiling: zero d_cond ceiling */
    #pragma unroll 1
    for (int e0 = 0; e0 < E; e0 += 128) {
        int e = e0 + tid;
        const float* p_row = (e < E) ? (d_mos_poles + (size_t)e * (size_t)d_cond) : nullptr;
        double dot = 0.0;
        double p_sq = 0.0;
        #pragma unroll 1
        for (int c0 = 0; c0 < d_cond; c0 += 512) {
            int c_lim = (c0 + 512 <= d_cond) ? 512 : (d_cond - c0);
            for (int k = tid; k < c_lim; k += 128) {
                s_hc[k] = (float)((double)scar_dev_sanitize(hc_raw[c0 + k]) * inv_hc);
            }
            __syncthreads();
            if (p_row) {
                const float* p_chunk = p_row + c0;
                for (int k = 0; k < c_lim; ++k) {
                    double pv = (double)scar_dev_sanitize(p_chunk[k]);
                    dot += (double)s_hc[k] * pv;
                    p_sq += pv * pv;
                }
            }
            __syncthreads();
        }
        if (e >= E) continue;
        float cos_sim = scar_dev_safe_cos_from_dots_f64(dot, p_sq);
        float eff = scar_core_mos_effective_gate(cos_sim, d_mos_kg[e], d_mos_kg[(size_t)E + (size_t)e]);
        if (eff <= 0.0f) continue;

        /* Insert into sorted thread top-4 */
        for (int slot = 0; slot < k_eff; ++slot) {
            if (eff > best_eff[slot] || (eff == best_eff[slot] && e < best_e[slot])) {
                for (int s2 = k_eff - 1; s2 > slot; --s2) {
                    best_eff[s2] = best_eff[s2 - 1];
                    best_g[s2]   = best_g[s2 - 1];
                    best_e[s2]   = best_e[s2 - 1];
                }
                best_eff[slot] = eff;
                best_g[slot]   = eff; /* stores full gate = gam * cap_resonance matching scar_engine_cpu.c:704! */
                best_e[slot]   = e;
                break;
            }
        }
    }

    /* Merge across 128 threads via SMEM for exact deterministic Top-K */
    __shared__ float s_cand_eff[128][SCAR_MOS_MAX_TOPK];
    __shared__ float s_cand_g[128][SCAR_MOS_MAX_TOPK];
    __shared__ int   s_cand_e[128][SCAR_MOS_MAX_TOPK];
    #pragma unroll
    for (int slot = 0; slot < (int)SCAR_MOS_MAX_TOPK; ++slot) {
        s_cand_eff[tid][slot] = best_eff[slot];
        s_cand_g[tid][slot]   = best_g[slot];
        s_cand_e[tid][slot]   = best_e[slot];
    }
    __syncthreads();

    if (tid == 0) {
        float win_eff[SCAR_MOS_MAX_TOPK] = {-1.0f, -1.0f, -1.0f, -1.0f};
        float win_g[SCAR_MOS_MAX_TOPK]   = {0.0f, 0.0f, 0.0f, 0.0f};
        int   win_e[SCAR_MOS_MAX_TOPK]   = {0, 0, 0, 0};

        int max_t = (E < 128) ? E : 128;
        for (int t = 0; t < max_t; ++t) {
            for (int sl = 0; sl < k_eff; ++sl) {
                float ce = s_cand_eff[t][sl];
                if (ce < 0.0f) break;
                float cg = s_cand_g[t][sl];
                int   ci = s_cand_e[t][sl];
                /* Avoid duplicate expert IDs if E < 128 * k_eff */
                bool dup = false;
                for (int q = 0; q < k_eff; ++q) {
                    if (win_eff[q] >= 0.0f && win_e[q] == ci) { dup = true; break; }
                }
                if (dup) continue;
                for (int q = 0; q < k_eff; ++q) {
                    if (ce > win_eff[q] || (ce == win_eff[q] && ci < win_e[q])) {
                        for (int q2 = k_eff - 1; q2 > q; --q2) {
                            win_eff[q2] = win_eff[q2 - 1];
                            win_g[q2]   = win_g[q2 - 1];
                            win_e[q2]   = win_e[q2 - 1];
                        }
                        win_eff[q] = ce;
                        win_g[q]   = cg;
                        win_e[q]   = ci;
                        break;
                    }
                }
            }
        }

        for (int q = 0; q < K; ++q) {
            int eid = (q < k_eff && win_eff[q] >= 0.0f) ? win_e[q] : 0;
            float gv = (q < k_eff && win_eff[q] >= 0.0f) ? win_g[q] : 0.0f;
            d_topk_ids[(size_t)m * (size_t)K + (size_t)q] = eid;
            d_topk_gates[(size_t)m * (size_t)K + (size_t)q] = gv;
            if (gv > 0.0f) {
                atomicAdd(&d_expert_counts[eid], 1);
            }
        }
    }
}

/* Pass 2: Exclusive Prefix-Scan of expert_counts[E] -> expert_offsets[E+1] & expert_write_cur[E] */
__global__ void scar_mos_prefix_scan_offsets_kernel(
    const int32_t* __restrict__ d_expert_counts,
    int32_t* __restrict__ d_expert_offsets,
    int32_t* __restrict__ d_expert_write_cur,
    int E
) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    for (int e = 0; e < E; ++e) {
        d_expert_offsets[e] = acc;
        d_expert_write_cur[e] = acc;
        acc += d_expert_counts[e];
    }
    d_expert_offsets[E] = acc;
}

/* Pass 3: Radix Token Scatter into d_sorted_pair_idx (deterministic per-expert contiguous spans!) */
__global__ void scar_mos_radix_scatter_kernel(
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_gates,
    int32_t* __restrict__ d_expert_write_cur,
    int32_t* __restrict__ d_sorted_pair_idx,
    size_t total_mk,
    int K,
    const uint32_t* __restrict__ d_N_active
) {
    for (size_t mk = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
         mk < total_mk;
         mk += (size_t)gridDim.x * (size_t)blockDim.x) {
        if (d_N_active != nullptr && (mk / (size_t)K) >= (size_t)d_N_active[0]) continue;
        float g = d_topk_gates[mk];
        if (g > 0.0f) {
            int e = d_topk_ids[mk];
            int dst = atomicAdd(&d_expert_write_cur[e], 1);
            d_sorted_pair_idx[dst] = (int32_t)mk;
        }
    }
}

/* Exact Rational C^1 Ternary antiderivative psi(z) = z^3 / (tau^2 + |z|^3) in (-1, +1)
 * whose exact derivative wrt z is scar_rational_c1_ternary_psi_prime(z, tau)! */
SCAR_DEV float scar_dev_rational_c1_ternary_psi(float z, float tau) {
    return scar_rational_c1_ternary_psi(z, tau);
}

SCAR_DEV float scar_dev_eval_mos_elem(
    const uint8_t* packed_row,
    const float* c1_row,
    double inv_wn,
    float inv_sigma,
    float c1_tau,
    int c
) {
    if (c1_row != nullptr) {
        float wu = (float)((double)scar_dev_sanitize(c1_row[c]) * inv_wn);
        float z = wu * inv_sigma;
        return scar_dev_rational_c1_ternary_psi(z, c1_tau);
    }
    return scar_unpack_ternary_elem(packed_row, (size_t)c);
}

SCAR_DEV void scar_dev_mos_eval_row_norms_128(
    const uint8_t* u_r,
    const uint8_t* b_r,
    const float* cu_r,
    const float* ca_r,
    const float* cb_r,
    int d_target,
    int d_in,
    float inv_sig_t,
    float c1_tau,
    int tid,
    int warp,
    int lane,
    double* out_inv_wn_u,
    double* out_inv_wn_a,
    double* out_inv_wn_b,
    double* out_inv_un,
    double* out_inv_bn
) {
    double inv_wn_u = 1.0, inv_wn_a = 1.0, inv_wn_b = 1.0;
    if (cu_r) {
        double sq = 0.0;
        for (int d = tid; d < d_target; d += 128) { float v = scar_dev_sanitize(cu_r[d]); sq += (double)v * (double)v; }
        inv_wn_u = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(sq, warp, lane));
    }
    if (ca_r) {
        double sq = 0.0;
        for (int c = tid; c < d_in; c += 128) { float v = scar_dev_sanitize(ca_r[c]); sq += (double)v * (double)v; }
        inv_wn_a = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(sq, warp, lane));
    }
    if (cb_r) {
        double sq = 0.0;
        for (int d = tid; d < d_target; d += 128) { float v = scar_dev_sanitize(cb_r[d]); sq += (double)v * (double)v; }
        inv_wn_b = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(sq, warp, lane));
    }
    double u_sq = 0.0, b_sq = 0.0;
    for (int d = tid; d < d_target; d += 128) {
        float uv = scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d);
        float bv = scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d);
        u_sq += (double)uv * (double)uv;
        b_sq += (double)bv * (double)bv;
    }
    *out_inv_wn_u = inv_wn_u;
    *out_inv_wn_a = inv_wn_a;
    *out_inv_wn_b = inv_wn_b;
    *out_inv_un   = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(u_sq, warp, lane));
    *out_inv_bn   = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(b_sq, warp, lane));
}

/*
 * Pass 4: Persistent Grouped 2-Bit Ternary MoS GEMM!
 * ONLY experts with d_expert_counts[e] > 0 execute; inactive experts exit on line 1 with 0 memory reads!
 * Matches scar_append_mos_in_generator_factors in scar_engine_cpu.c 1-to-1!
 */
__global__ void scar_mos_grouped_2bit_exec_fwd_kernel(
    const float* __restrict__ d_h_cond,         /* [M_act, d_cond] */
    const float* __restrict__ d_bus_ctx,        /* [M_act, d_bus] */
    const uint8_t* __restrict__ d_mos_u_2bit,   /* [E * r_m, d_target / 4] */
    const uint8_t* __restrict__ d_mos_a_2bit,   /* [E * r_m, (d_cond + d_bus) / 4] */
    const uint8_t* __restrict__ d_mos_b_2bit,   /* [E * r_m, d_target / 4] */
    const float* __restrict__ d_mos_c1_u,       /* Optional [E * r_m, d_target] */
    const float* __restrict__ d_mos_c1_a,       /* Optional [E * r_m, d_cond + d_bus] */
    const float* __restrict__ d_mos_c1_b,       /* Optional [E * r_m, d_target] */
    float c1_tau,
    const float* __restrict__ d_topk_gates,     /* [M_act, K] */
    const int32_t* __restrict__ d_expert_counts,/* [E] */
    const int32_t* __restrict__ d_expert_offsets,/* [E + 1] */
    const int32_t* __restrict__ d_sorted_pair_idx,
    float* __restrict__ d_u_mos_out,            /* [M_act, K * r_m, d_target] */
    float* __restrict__ d_v_mos_out,            /* [M_act, K * r_m, d_target] */
    float* __restrict__ d_mos_inv_r_out,        /* [M_act, K * r_m] optional */
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    const uint32_t* __restrict__ d_N_active
) {
    int e = (int)blockIdx.x;
    if (e >= E || d_cond <= 0 || d_bus <= 0 || d_target <= 0 || d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus || K <= 0 || r_m <= 0) return;
    int cnt = d_expert_counts[e];
    size_t chunk_base = (size_t)blockIdx.y * 32ULL;
    if (cnt <= 0 || chunk_base >= (size_t)cnt) return; /* Exact 0-leakage skip for inactive/excess CTAs! */

    int tid = (int)threadIdx.x; /* 128 threads = 4 independent warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    int off0 = d_expert_offsets[e];
    if (off0 < 0) return;
    int d_in = d_cond + d_bus;
    int dt_q = (int)scar_ternary_row_bytes((uint32_t)d_target);
    int di_q = (int)scar_ternary_row_bytes((uint32_t)d_in);

    float inv_sqrt_ab = rsqrtf((float)d_in);
    float inv_sig_t = scar_dev_ternary_inv_sigma_f32((uint32_t)d_target);
    float inv_sig_i = scar_dev_ternary_inv_sigma_f32((uint32_t)d_in);

    size_t er_base = (size_t)e * (size_t)r_m;
    const uint8_t* u_e = d_mos_u_2bit + er_base * (size_t)dt_q;
    const uint8_t* a_e = d_mos_a_2bit + er_base * (size_t)di_q;
    const uint8_t* b_e = d_mos_b_2bit + er_base * (size_t)dt_q;

    #pragma unroll 1
    for (int r = 0; r < r_m; ++r) {
        size_t er = er_base + (size_t)r;
        const uint8_t* a_r = a_e + (size_t)r * (size_t)di_q;
        const uint8_t* u_r = u_e + (size_t)r * (size_t)dt_q;
        const uint8_t* b_r = b_e + (size_t)r * (size_t)dt_q;
        const float* cu_r = d_mos_c1_u ? (d_mos_c1_u + (size_t)er * (size_t)d_target) : nullptr;
        const float* ca_r = d_mos_c1_a ? (d_mos_c1_a + (size_t)er * (size_t)d_in)     : nullptr;
        const float* cb_r = d_mos_c1_b ? (d_mos_c1_b + (size_t)er * (size_t)d_target) : nullptr;

        double inv_wn_u = 1.0, inv_wn_a = 1.0, inv_wn_b = 1.0, inv_un = 0.0, inv_bn = 0.0;
        scar_dev_mos_eval_row_norms_128(
            u_r, b_r, cu_r, ca_r, cb_r, d_target, d_in, inv_sig_t, c1_tau, tid, warp, lane,
            &inv_wn_u, &inv_wn_a, &inv_wn_b, &inv_un, &inv_bn
        );

        /* 4 warps process independent tokens across multi-CTA chunks (0 __syncthreads per token!) */
        for (size_t idx0 = chunk_base; idx0 < (size_t)cnt; idx0 += (size_t)gridDim.y * 32ULL) {
            size_t c_end = ((size_t)cnt - idx0 > 32ULL) ? (idx0 + 32ULL) : (size_t)cnt;
            for (size_t idx = idx0 + (size_t)warp; idx < c_end; idx += 4ULL) {
                int mk = d_sorted_pair_idx[(size_t)off0 + idx];
                if (mk < 0) continue;
                int m = mk / K;
                int k_slot = mk - m * K;
                if (m < 0 || m >= M_act || k_slot < 0 || k_slot >= K) continue;
                if (d_N_active != nullptr && (uint32_t)m >= d_N_active[0]) continue;

                float g = scar_dev_sanitize(d_topk_gates[mk]);
                if (!(g > 0.0f)) continue;
                float rt_g = sqrtf(g);

                const float* hc = d_h_cond + (size_t)m * (size_t)d_cond;
                const float* bc = d_bus_ctx + (size_t)m * (size_t)d_bus;

                double dot_a = 0.0;
                for (int c = lane; c < d_in; c += 32) {
                    float jv = (c < d_cond) ? scar_dev_sanitize(hc[c]) : scar_dev_sanitize(bc[c - d_cond]);
                    float av = scar_dev_eval_mos_elem(a_r, ca_r, inv_wn_a, inv_sig_i, c1_tau, c);
                    dot_a += (double)jv * (double)av;
                }
                dot_a = scar_warp_reduce_sum_f64(dot_a);

                double s_j_d = dot_a * (double)inv_sqrt_ab;
                float s_j = scar_dev_clamp_f64_to_f32(s_j_d);
                size_t r_out_idx = (size_t)k_slot * (size_t)r_m + (size_t)r;
                size_t base_off = ((size_t)m * ((size_t)K * (size_t)r_m) + r_out_idx) * (size_t)d_target;
                if (lane == 0 && d_mos_inv_r_out) {
                    d_mos_inv_r_out[(size_t)m * ((size_t)K * (size_t)r_m) + r_out_idx] = s_j;
                }
                double su = (double)rt_g * inv_un;
                double sv = (double)rt_g * s_j_d * inv_bn;
                for (int d = lane; d < d_target; d += 32) {
                    float uv = scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d);
                    float bv = scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d);
                    d_u_mos_out[base_off + (size_t)d] = scar_dev_clamp_f64_to_f32(su * (double)uv);
                    d_v_mos_out[base_off + (size_t)d] = scar_dev_clamp_f64_to_f32(sv * (double)bv);
                }
            }
        }
        __syncthreads();
    }
}

int cuda_mos_grouped_2bit_fwd(
    const float* d_h_cond,
    const float* d_bus_ctx,
    const float* d_mos_poles,
    const float* d_mos_kg,
    const uint8_t* d_mos_u_2bit,
    const uint8_t* d_mos_a_2bit,
    const uint8_t* d_mos_b_2bit,
    int32_t* d_topk_ids,
    float* d_topk_gates,
    int32_t* d_expert_counts,
    int32_t* d_expert_offsets,
    int32_t* d_expert_write_cur,
    int32_t* d_sorted_pair_idx,
    float* d_u_mos_out,
    float* d_v_mos_out,
    float* d_mos_inv_r_out,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream,
    const float* d_mos_c1_u,
    const float* d_mos_c1_a,
    const float* d_mos_c1_b,
    float c1_tau,
    const uint32_t* d_N_active
) {
    if (M_act <= 0 || E <= 0 || K <= 0 || r_m <= 0) return 0;
    if (d_cond <= 0 || d_bus <= 0 || d_target <= 0 ||
        d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus ||
        E > INT32_MAX - 128 || K > INT32_MAX - 128 ||
        (uint64_t)(unsigned)M_act * (uint64_t)(unsigned)K > (uint64_t)INT32_MAX ||
        (uint64_t)(unsigned)K * (uint64_t)(unsigned)r_m > (uint64_t)INT32_MAX) {
        return -2;
    }

    size_t kr_sz = (size_t)K * (size_t)r_m;
    size_t mkr_sz = 0u, inv_r_bytes = 0u, u_elems = 0u, u_bytes = 0u;
    if (scar_checked_mul_sz((size_t)M_act, kr_sz, &mkr_sz) != 0 ||
        scar_checked_mul_sz(mkr_sz, sizeof(float), &inv_r_bytes) != 0 ||
        scar_checked_mul_sz(mkr_sz, (size_t)d_target, &u_elems) != 0 ||
        scar_checked_mul_sz(u_elems, sizeof(float), &u_bytes) != 0) {
        return -2;
    }
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_u_mos_out, 0, u_bytes, stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_v_mos_out, 0, u_bytes, stream));
    if (d_mos_inv_r_out) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_mos_inv_r_out, 0, inv_r_bytes, stream));
    }
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_expert_counts, 0, (size_t)E * sizeof(int32_t), stream));

    scar_mos_score_topk_hist_kernel<<<M_act, 128, 0, stream>>>(
        d_h_cond, d_mos_poles, d_mos_kg,
        d_topk_ids, d_topk_gates, d_expert_counts,
        M_act, d_cond, E, K, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    scar_mos_prefix_scan_offsets_kernel<<<1, 32, 0, stream>>>(
        d_expert_counts, d_expert_offsets, d_expert_write_cur, E
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    size_t total_mk = (size_t)M_act * (size_t)K;
    size_t gx_mk = (total_mk + 127ULL) / 128ULL;
    uint32_t grid_mk = (gx_mk > 2147483647ULL) ? 2147483647u : (uint32_t)gx_mk;
    scar_mos_radix_scatter_kernel<<<grid_mk, 128, 0, stream>>>(
        d_topk_ids, d_topk_gates, d_expert_write_cur, d_sorted_pair_idx, total_mk, K, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    size_t chunks_mk = (total_mk + 31ULL) / 32ULL;
    uint32_t gy_chunks = (chunks_mk > 65535ULL) ? 65535u : ((chunks_mk > 0ULL) ? (uint32_t)chunks_mk : 1u);
    scar_mos_grouped_2bit_exec_fwd_kernel<<<dim3((uint32_t)E, gy_chunks, 1u), 128, 0, stream>>>(
        d_h_cond, d_bus_ctx,
        d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
        d_mos_c1_u, d_mos_c1_a, d_mos_c1_b, c1_tau,
        d_topk_gates, d_expert_counts, d_expert_offsets, d_sorted_pair_idx,
        d_u_mos_out, d_v_mos_out, d_mos_inv_r_out,
        M_act, d_cond, d_bus, d_target, E, K, r_m, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * 5. Grouped 2-Bit MoS Analytical Pullback + Rational C^1 Zero-STE Update
 *    psi'(z) = 3 * tau^2 * z^2 / (tau^2 + |z|^3)^2, <grad_w, w> == 0 exact!
 * ============================================================================ */

SCAR_DEV void scar_dev_apply_rational_c1_row_update(
    uint8_t* d_packed_row,          /* [(cols + 3) / 4] updated in-place or NULL */
    const uint8_t* d_packed_src,    /* [(cols + 3) / 4] read-only source */
    float* d_latent_row,            /* [cols] optional continuous unit row or NULL */
    float* d_gtan_out,              /* [cols] optional Riemannian tangent grad (<g, w> == 0) or NULL */
    const float* s_grad_q,          /* [cols] exact gradient dL/d(psi_or_ternary) */
    int cols,
    float lr_mos,
    float c1_tau,
    int tid,
    uint64_t step_seed,
    uint64_t domain_tag,
    int expert_id
) {
    uint64_t qmc_seed = scar_splitmix64(
        step_seed ^
        domain_tag ^
        ((uint64_t)(uint32_t)expert_id * 0x9E3779B97F4A7C15ULL) ^
        ((uint64_t)(uint32_t)cols * 0xD1B54A32D192ED03ULL)
    );
    scar_dev_apply_rational_c1_ternary_row_common<128>(
        d_packed_row, d_packed_src, d_latent_row, d_gtan_out, s_grad_q,
        cols, lr_mos, c1_tau, tid, qmc_seed, expert_id, 0
    );
}

template <bool UseSmem>
__global__ void scar_mos_grouped_2bit_accum_bwd_parallel_kernel(
    const float* __restrict__ d_h_cond,
    const float* __restrict__ d_bus_ctx,
    const float* __restrict__ d_mos_poles,
    const float* __restrict__ d_mos_kg,
    const uint8_t* __restrict__ d_mos_u_2bit,
    const uint8_t* __restrict__ d_mos_a_2bit,
    const uint8_t* __restrict__ d_mos_b_2bit,
    const float* __restrict__ d_topk_gates,
    const int32_t* __restrict__ d_expert_counts,
    const int32_t* __restrict__ d_expert_offsets,
    const int32_t* __restrict__ d_sorted_pair_idx,
    const float* __restrict__ d_gu_mos,
    const float* __restrict__ d_gv_mos,
    float* __restrict__ d_gh_cond_out,
    float* __restrict__ d_gbus_ctx_out,
    float* d_gpoles_out,
    float* __restrict__ d_gkg_out,
    const float* __restrict__ d_mos_latent_u,
    const float* __restrict__ d_mos_latent_a,
    const float* __restrict__ d_mos_latent_b,
    float* d_gq_accum, /* [E * r_m, 2 * d_target + d_in] */
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m
) {
    int e = (int)blockIdx.x;
    if (e >= E || d_cond <= 0 || d_bus <= 0 || d_target <= 0 || d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus || K <= 0 || r_m <= 0) return;
    int cnt = d_expert_counts[e];
    size_t chunk_base = (size_t)blockIdx.y * 32ULL;
    if (cnt <= 0 || chunk_base >= (size_t)cnt) return;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    extern __shared__ float s_gq_dyn[];

    int off0 = d_expert_offsets[e];
    if (off0 < 0) return;
    int d_in = d_cond + d_bus;
    int dt_q = (int)scar_ternary_row_bytes((uint32_t)d_target);
    int di_q = (int)scar_ternary_row_bytes((uint32_t)d_in);
    size_t gq_stride = (size_t)d_target * 2ULL + (size_t)d_in;
    const size_t s_a_off = (size_t)d_target;
    const size_t s_b_off = s_a_off + (size_t)d_in;
    const size_t s_p_off = s_b_off + (size_t)d_target;

    if constexpr (UseSmem) {
        if (d_gpoles_out) {
            for (int c = tid; c < d_cond; c += 128) {
                s_gq_dyn[s_p_off + (size_t)c] = 0.0f;
            }
        }
    }

    float raw_kap_e = d_mos_kg[e];
    float kap_e = scar_isfinite_f32(raw_kap_e)
        ? fminf(fmaxf(raw_kap_e, SCAR_MOS_KAPPA_CLAMP_LO), SCAR_MOS_KAPPA_DORMANT_CEIL)
        : SCAR_MOS_KAPPA_DORMANT_CEIL;
    float raw_gam_e = scar_dev_sanitize(d_mos_kg[(size_t)E + (size_t)e]);
    float gam_e = fminf(fmaxf(raw_gam_e, 0.0f), SCAR_MOS_GAMMA_READ_MAX);
    size_t denom_kr = 2ULL * (size_t)((K > 0) ? K : 1) * (size_t)((r_m > 0) ? r_m : 1);
    size_t denom_pr = (size_t)((cnt > 0) ? cnt : 1) * (size_t)((r_m > 0) ? r_m : 1);
    double atomic_cap_kr  = scar_dev_atomic_grad_cap_f64((double)denom_kr, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);
    double atomic_cap_pr  = scar_dev_atomic_grad_cap_f64((double)denom_pr, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);
    double atomic_cap_cta = scar_dev_atomic_grad_cap_f64((double)((gridDim.y > 0u) ? gridDim.y : 1u), SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);
    float inv_sqrt_ab = rsqrtf((float)d_in);
    float inv_sig_t = scar_dev_ternary_inv_sigma_f32((uint32_t)d_target);
    float inv_sig_i = scar_dev_ternary_inv_sigma_f32((uint32_t)d_in);

    size_t er_base = (size_t)e * (size_t)r_m;
    const uint8_t* u_e = d_mos_u_2bit + er_base * (size_t)dt_q;
    const uint8_t* a_e = d_mos_a_2bit + er_base * (size_t)di_q;
    const uint8_t* b_e = d_mos_b_2bit + er_base * (size_t)dt_q;
    const float* pole_e = d_mos_poles + (size_t)e * (size_t)d_cond;

    double p_sq = 0.0;
    for (int c = tid; c < d_cond; c += 128) {
        float pv = scar_dev_sanitize(pole_e[c]);
        p_sq += (double)pv * (double)pv;
    }
    double inv_pn_d = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(p_sq, warp, lane));

    double g_kap_w = 0.0;
    double g_gam_w = 0.0;

    #pragma unroll 1
    for (int r = 0; r < r_m; ++r) {
        size_t er = er_base + (size_t)r;
        const uint8_t* u_r = u_e + (size_t)r * (size_t)dt_q;
        const uint8_t* a_r = a_e + (size_t)r * (size_t)di_q;
        const uint8_t* b_r = b_e + (size_t)r * (size_t)dt_q;
        const float* cu_r = d_mos_latent_u ? (d_mos_latent_u + er * (size_t)d_target) : nullptr;
        const float* ca_r = d_mos_latent_a ? (d_mos_latent_a + er * (size_t)d_in)     : nullptr;
        const float* cb_r = d_mos_latent_b ? (d_mos_latent_b + er * (size_t)d_target) : nullptr;

        double inv_wn_u = 1.0, inv_wn_a = 1.0, inv_wn_b = 1.0, inv_un_d = 0.0, inv_bn_d = 0.0;
        scar_dev_mos_eval_row_norms_128(
            u_r, b_r, cu_r, ca_r, cb_r, d_target, d_in, inv_sig_t, c1_tau, tid, warp, lane,
            &inv_wn_u, &inv_wn_a, &inv_wn_b, &inv_un_d, &inv_bn_d
        );

        float* g_u_glob = d_gq_accum + er * gq_stride;
        float* g_a_glob = g_u_glob + (size_t)d_target;
        float* g_b_glob = g_a_glob + (size_t)d_in;

        #pragma unroll 1
        for (size_t idx0 = chunk_base; idx0 < (size_t)cnt; idx0 += (size_t)gridDim.y * 32ULL) {
            if constexpr (UseSmem) {
                for (int d = tid; d < d_target; d += 128) {
                    s_gq_dyn[(size_t)d] = 0.0f;
                    s_gq_dyn[s_b_off + (size_t)d] = 0.0f;
                }
                for (int c = tid; c < d_in; c += 128) {
                    s_gq_dyn[s_a_off + (size_t)c] = 0.0f;
                }
                __syncthreads();
            }

            size_t c_end = ((size_t)cnt - idx0 > 32ULL) ? (idx0 + 32ULL) : (size_t)cnt;
            for (size_t idx = idx0 + (size_t)warp; idx < c_end; idx += 4ULL) {
                int mk = d_sorted_pair_idx[(size_t)off0 + idx];
                if (mk < 0) continue;
                int m = mk / K;
                int k_slot = mk - m * K;
                if (m < 0 || m >= M_act || k_slot < 0 || k_slot >= K) continue;

                float g = scar_dev_sanitize(d_topk_gates[mk]);
                if (!(g > 0.0f)) continue;
                float rt_g = sqrtf(g);

                size_t r_out_idx = (size_t)k_slot * (size_t)r_m + (size_t)r;
                size_t base_off = ((size_t)m * ((size_t)K * (size_t)r_m) + r_out_idx) * (size_t)d_target;

                const float* hc = d_h_cond + (size_t)m * (size_t)d_cond;
                const float* bc = d_bus_ctx + (size_t)m * (size_t)d_bus;

                double hc_sq = 0.0;
                for (int c = lane; c < d_cond; c += 32) {
                    float hv = scar_dev_sanitize(hc[c]);
                    hc_sq += (double)hv * (double)hv;
                }
                hc_sq = scar_warp_reduce_sum_f64(hc_sq);
                double inv_hcn_d = scar_unit_inv_norm_f64(hc_sq);

                double dot_a_d = 0.0;
                for (int c = lane; c < d_in; c += 32) {
                    float jv = (c < d_cond) ? scar_dev_sanitize(hc[c]) : scar_dev_sanitize(bc[c - d_cond]);
                    float av = scar_dev_eval_mos_elem(a_r, ca_r, inv_wn_a, inv_sig_i, c1_tau, c);
                    dot_a_d += (double)jv * (double)av;
                }
                dot_a_d = scar_warp_reduce_sum_f64(dot_a_d);
                double s_j_d = dot_a_d * (double)inv_sqrt_ab;

                double dot_gu_d = 0.0, dot_gv_d = 0.0;
                for (int d = lane; d < d_target; d += 32) {
                    float u_unit = (float)((double)scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d) * inv_un_d);
                    float b_unit = (float)((double)scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d) * inv_bn_d);
                    float gu_s = scar_dev_sanitize(d_gu_mos[base_off + (size_t)d]);
                    float gv_s = scar_dev_sanitize(d_gv_mos[base_off + (size_t)d]);
                    dot_gu_d += (double)gu_s * (double)u_unit;
                    dot_gv_d += (double)gv_s * (double)b_unit;
                }
                double f_dot_gu_d = scar_warp_reduce_sum_f64(dot_gu_d);
                double f_dot_gv_d = scar_warp_reduce_sum_f64(dot_gv_d);

                double sc_u_pb = (double)rt_g * inv_un_d;
                double sc_b_pb = (double)rt_g * s_j_d * inv_bn_d;
                for (int d = lane; d < d_target; d += 32) {
                    float u_unit = (float)((double)scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d) * inv_un_d);
                    float b_unit = (float)((double)scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d) * inv_bn_d);
                    float gu_s = scar_dev_sanitize(d_gu_mos[base_off + (size_t)d]);
                    float gv_s = scar_dev_sanitize(d_gv_mos[base_off + (size_t)d]);
                    float du = scar_dev_clamp_f64_to_f32(fmin(fmax(sc_u_pb * ((double)gu_s - f_dot_gu_d * (double)u_unit), -atomic_cap_pr), atomic_cap_pr));
                    float db_v = scar_dev_clamp_f64_to_f32(fmin(fmax(sc_b_pb * ((double)gv_s - f_dot_gv_d * (double)b_unit), -atomic_cap_pr), atomic_cap_pr));
                    if constexpr (UseSmem) {
                        if (du != 0.0f) atomicAdd(&s_gq_dyn[(size_t)d], du);
                        if (db_v != 0.0f) atomicAdd(&s_gq_dyn[s_b_off + (size_t)d], db_v);
                    } else {
                        if (du != 0.0f) atomicAdd(&g_u_glob[d], du);
                        if (db_v != 0.0f) atomicAdd(&g_b_glob[d], db_v);
                    }
                }

                double d_rt_g_d  = f_dot_gu_d + s_j_d * f_dot_gv_d;
                double d_gate_d  = d_rt_g_d * (0.5 / fmax((double)rt_g, 1e-12));
                double d_s_j_d   = (double)rt_g * f_dot_gv_d;
                double d_dot_a_d = d_s_j_d * (double)inv_sqrt_ab;

                for (int c = lane; c < d_in; c += 32) {
                    float jv = (c < d_cond) ? scar_dev_sanitize(hc[c]) : scar_dev_sanitize(bc[c - d_cond]);
                    float av = scar_dev_eval_mos_elem(a_r, ca_r, inv_wn_a, inv_sig_i, c1_tau, c);
                    float da = scar_dev_clamp_f64_to_f32(fmin(fmax(d_dot_a_d * (double)jv, -atomic_cap_pr), atomic_cap_pr));
                    if (da != 0.0f) {
                        if constexpr (UseSmem) {
                            atomicAdd(&s_gq_dyn[s_a_off + (size_t)c], da);
                        } else {
                            atomicAdd(&g_a_glob[c], da);
                        }
                    }
                    double gj_d = fmin(fmax(d_dot_a_d * (double)av, -atomic_cap_kr), atomic_cap_kr);
                    float gj = scar_dev_sanitize((float)gj_d);
                    if (c < d_cond) {
                        if (d_gh_cond_out && gj != 0.0f) atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)c], gj);
                    } else {
                        if (d_gbus_ctx_out && gj != 0.0f) atomicAdd(&d_gbus_ctx_out[(size_t)m * (size_t)d_bus + (size_t)(c - d_cond)], gj);
                    }
                }

                double cos_d = 0.0;
                for (int c = lane; c < d_cond; c += 32) {
                    float hu = (float)((double)scar_dev_sanitize(hc[c]) * inv_hcn_d);
                    float pu = (float)((double)scar_dev_sanitize(pole_e[c]) * inv_pn_d);
                    cos_d += (double)hu * (double)pu;
                }
                float cos_e = (float)scar_warp_reduce_sum_f64(cos_d);

                float cap_val = scar_c1_cap_resonance(cos_e, kap_e);
                float dcap_dcos = scar_c1_cap_resonance_deriv(cos_e, kap_e);
                double d_cap_d = d_gate_d * (double)gam_e;
                double d_cos_d = d_cap_d * (double)dcap_dcos;

                if (lane == 0) {
                    if (raw_gam_e <= SCAR_MOS_GAMMA_READ_MAX) {
                        g_gam_w += d_gate_d * (double)cap_val;
                    }
                    if (dcap_dcos > 0.0f) {
                        float denom_k = fmaxf(1.0f - kap_e, SCAR_CAP_RES_DENOM_MIN_F32);
                        double dcap_dkap_d = -(double)dcap_dcos * ((1.0 - (double)cos_e) / (double)denom_k);
                        g_kap_w += d_cap_d * dcap_dkap_d;
                    }
                }
                if (fabs(d_cos_d) > 1e-14) {
                    for (int c = lane; c < d_cond; c += 32) {
                        float hu = (float)((double)scar_dev_sanitize(hc[c]) * inv_hcn_d);
                        float pu = (float)((double)scar_dev_sanitize(pole_e[c]) * inv_pn_d);
                        if (d_gh_cond_out) {
                            double ghc_d = fmin(fmax(d_cos_d * ((double)pu - (double)cos_e * (double)hu) * inv_hcn_d, -atomic_cap_kr), atomic_cap_kr);
                            float ghc_f = scar_dev_sanitize((float)ghc_d);
                            if (ghc_f != 0.0f) atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)c], ghc_f);
                        }
                        if (d_gpoles_out) {
                            double gpo_d = fmin(fmax(d_cos_d * ((double)hu - (double)cos_e * (double)pu) * inv_pn_d, -atomic_cap_pr), atomic_cap_pr);
                            float gpo_f = scar_dev_sanitize((float)gpo_d);
                            if (gpo_f != 0.0f) {
                                if constexpr (UseSmem) {
                                    atomicAdd(&s_gq_dyn[s_p_off + (size_t)c], gpo_f);
                                } else {
                                    atomicAdd(&d_gpoles_out[(size_t)e * (size_t)d_cond + (size_t)c], gpo_f);
                                }
                            }
                        }
                    }
                }
            }

            if constexpr (UseSmem) {
                __syncthreads();
                for (int d = tid; d < d_target; d += 128) {
                    double vu_d = fmin(fmax((double)scar_dev_sanitize(s_gq_dyn[(size_t)d]), -atomic_cap_cta), atomic_cap_cta);
                    double vb_d = fmin(fmax((double)scar_dev_sanitize(s_gq_dyn[s_b_off + (size_t)d]), -atomic_cap_cta), atomic_cap_cta);
                    float vu = scar_dev_clamp_f64_to_f32(vu_d);
                    float vb = scar_dev_clamp_f64_to_f32(vb_d);
                    if (vu != 0.0f) atomicAdd(&g_u_glob[d], vu);
                    if (vb != 0.0f) atomicAdd(&g_b_glob[d], vb);
                }
                for (int c = tid; c < d_in; c += 128) {
                    double va_d = fmin(fmax((double)scar_dev_sanitize(s_gq_dyn[s_a_off + (size_t)c]), -atomic_cap_cta), atomic_cap_cta);
                    float va = scar_dev_clamp_f64_to_f32(va_d);
                    if (va != 0.0f) atomicAdd(&g_a_glob[c], va);
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }

    if constexpr (UseSmem) {
        if (d_gpoles_out) {
            __syncthreads();
            float* gp_glob = d_gpoles_out + (size_t)e * (size_t)d_cond;
            for (int c = tid; c < d_cond; c += 128) {
                double vp_d = fmin(fmax((double)scar_dev_sanitize(s_gq_dyn[s_p_off + (size_t)c]), -atomic_cap_cta), atomic_cap_cta);
                float vp = scar_dev_clamp_f64_to_f32(vp_d);
                if (vp != 0.0f) atomicAdd(&gp_glob[c], vp);
            }
        }
    }

    if (d_gkg_out) {
        double kap_sum = scar_dev_coop128_reduce_sum_f64((lane == 0) ? g_kap_w : 0.0, warp, lane);
        double gam_sum = scar_dev_coop128_reduce_sum_f64((lane == 0) ? g_gam_w : 0.0, warp, lane);
        if (tid == 0) {
            double kap_tot = fmin(fmax(kap_sum, -atomic_cap_cta), atomic_cap_cta);
            double gam_tot = fmin(fmax(gam_sum, -atomic_cap_cta), atomic_cap_cta);
            if (kap_tot != 0.0) atomicAdd(&d_gkg_out[e], scar_dev_clamp_f64_to_f32(kap_tot));
            if (gam_tot != 0.0) atomicAdd(&d_gkg_out[(size_t)E + (size_t)e], scar_dev_clamp_f64_to_f32(gam_tot));
        }
    }
}

__global__ void scar_mos_grouped_2bit_c1_update_kernel(
    const uint8_t* d_mos_u_2bit,
    const uint8_t* d_mos_a_2bit,
    const uint8_t* d_mos_b_2bit,
    const int32_t* __restrict__ d_expert_counts,
    const float* __restrict__ d_gq_accum, /* [E * r_m, 2 * d_target + d_in] */
    uint8_t* d_mos_u_upd_2bit,
    uint8_t* d_mos_a_upd_2bit,
    uint8_t* d_mos_b_upd_2bit,
    float* __restrict__ d_mos_latent_u,
    float* __restrict__ d_mos_latent_a,
    float* __restrict__ d_mos_latent_b,
    float* __restrict__ d_gtan_u_out,
    float* __restrict__ d_gtan_a_out,
    float* __restrict__ d_gtan_b_out,
    float lr_mos,
    float c1_tau,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int r_m,
    uint64_t step_seed
) {
    int e = (int)blockIdx.x;
    if (e >= E || d_cond <= 0 || d_bus <= 0 || d_target <= 0 || d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus || r_m <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads */

    int d_in = d_cond + d_bus;
    int dt_q = (int)scar_ternary_row_bytes((uint32_t)d_target);
    int di_q = (int)scar_ternary_row_bytes((uint32_t)d_in);
    if (d_expert_counts[e] <= 0) {
        uint8_t mask_t = scar_ternary_tail_mask((uint32_t)d_target);
        uint8_t mask_i = scar_ternary_tail_mask((uint32_t)d_in);
        auto copy_tern_masked = [&](uint8_t* dst_base, const uint8_t* src_base, size_t er, int nq, uint8_t mask) {
            if (!dst_base || dst_base == src_base) return;
            const uint8_t* src = src_base + er * (size_t)nq;
            uint8_t* dst       = dst_base + er * (size_t)nq;
            for (int q = tid; q < nq; q += 128) dst[q] = (q == nq - 1) ? (uint8_t)(src[q] & mask) : src[q];
        };
        auto zero_gtan_row = [&](float* dst_base, size_t er, int cols) {
            if (!dst_base) return;
            float* dst = dst_base + er * (size_t)cols;
            for (int c = tid; c < cols; c += 128) dst[c] = 0.0f;
        };
        for (size_t r = (size_t)blockIdx.y; r < (size_t)r_m; r += (size_t)gridDim.y) {
            size_t er = (size_t)e * (size_t)r_m + r;
            copy_tern_masked(d_mos_u_upd_2bit, d_mos_u_2bit, er, dt_q, mask_t);
            copy_tern_masked(d_mos_a_upd_2bit, d_mos_a_2bit, er, di_q, mask_i);
            copy_tern_masked(d_mos_b_upd_2bit, d_mos_b_2bit, er, dt_q, mask_t);
            zero_gtan_row(d_gtan_u_out, er, d_target);
            zero_gtan_row(d_gtan_a_out, er, d_in);
            zero_gtan_row(d_gtan_b_out, er, d_target);
        }
        return;
    }

    size_t gq_stride = (size_t)d_target * 2ULL + (size_t)d_in;

    #pragma unroll 1
    for (size_t r = (size_t)blockIdx.y; r < (size_t)r_m; r += (size_t)gridDim.y) {
        size_t er = (size_t)e * (size_t)r_m + r;
        const uint8_t* u_r = d_mos_u_2bit + er * (size_t)dt_q;
        const uint8_t* a_r = d_mos_a_2bit + er * (size_t)di_q;
        const uint8_t* b_r = d_mos_b_2bit + er * (size_t)dt_q;
        const float* g_u_glob = d_gq_accum + er * gq_stride;
        const float* g_a_glob = g_u_glob + (size_t)d_target;
        const float* g_b_glob = g_a_glob + (size_t)d_in;

        uint64_t r_tag = (uint64_t)r * 0xBF58476D1CE4E5B9ULL;
        if (d_mos_u_upd_2bit || d_gtan_u_out) {
            scar_dev_apply_rational_c1_row_update(
                d_mos_u_upd_2bit ? (d_mos_u_upd_2bit + er * (size_t)dt_q) : nullptr,
                u_r,
                d_mos_latent_u ? (d_mos_latent_u + er * (size_t)d_target) : nullptr,
                d_gtan_u_out ? (d_gtan_u_out + er * (size_t)d_target) : nullptr,
                g_u_glob, d_target, lr_mos, c1_tau, tid,
                step_seed, 0x554D4F535F303031ULL ^ r_tag, e
            );
        }
        if (d_mos_a_upd_2bit || d_gtan_a_out) {
            scar_dev_apply_rational_c1_row_update(
                d_mos_a_upd_2bit ? (d_mos_a_upd_2bit + er * (size_t)di_q) : nullptr,
                a_r,
                d_mos_latent_a ? (d_mos_latent_a + er * (size_t)d_in) : nullptr,
                d_gtan_a_out ? (d_gtan_a_out + er * (size_t)d_in) : nullptr,
                g_a_glob, d_in, lr_mos, c1_tau, tid,
                step_seed, 0x414D4F535F303032ULL ^ r_tag, e
            );
        }
        if (d_mos_b_upd_2bit || d_gtan_b_out) {
            scar_dev_apply_rational_c1_row_update(
                d_mos_b_upd_2bit ? (d_mos_b_upd_2bit + er * (size_t)dt_q) : nullptr,
                b_r,
                d_mos_latent_b ? (d_mos_latent_b + er * (size_t)d_target) : nullptr,
                d_gtan_b_out ? (d_gtan_b_out + er * (size_t)d_target) : nullptr,
                g_b_glob, d_target, lr_mos, c1_tau, tid,
                step_seed, 0x424D4F535F303033ULL ^ r_tag, e
            );
        }
    }
}

int cuda_mos_grouped_2bit_bwd(
    const float* d_h_cond,
    const float* d_bus_ctx,
    const float* d_mos_poles,
    const float* d_mos_kg,
    const uint8_t* d_mos_u_2bit,
    const uint8_t* d_mos_a_2bit,
    const uint8_t* d_mos_b_2bit,
    const int32_t* d_topk_ids,
    const float* d_topk_gates,
    const int32_t* d_expert_counts,
    const int32_t* d_expert_offsets,
    const int32_t* d_sorted_pair_idx,
    const float* d_u_mos,
    const float* d_v_mos,
    const float* d_mos_inv_r,
    const float* d_gu_mos,
    const float* d_gv_mos,
    float* d_gh_cond_out,
    float* d_gbus_ctx_out,
    float* d_gpoles_out,
    float* d_gkg_out,
    uint8_t* d_mos_u_upd_2bit,
    uint8_t* d_mos_a_upd_2bit,
    uint8_t* d_mos_b_upd_2bit,
    float* d_mos_latent_u,
    float* d_mos_latent_a,
    float* d_mos_latent_b,
    float lr_mos,
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream,
    float* d_gtan_u_out,
    float* d_gtan_a_out,
    float* d_gtan_b_out,
    uint64_t step_seed,
    float* d_mos_gq_ws
) {
    (void)d_topk_ids;
    (void)d_u_mos;
    (void)d_v_mos;
    (void)d_mos_inv_r;
    if (M_act <= 0 || E <= 0 || K <= 0 || r_m <= 0) return 0;
    if (d_cond <= 0 || d_bus <= 0 || d_target <= 0 ||
        d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus ||
        E > INT32_MAX - 128 || K > INT32_MAX - 128 ||
        (uint64_t)(unsigned)M_act * (uint64_t)(unsigned)K > (uint64_t)INT32_MAX ||
        (uint64_t)(unsigned)K * (uint64_t)(unsigned)r_m > (uint64_t)INT32_MAX) {
        return -2;
    }

    int d_in = d_cond + d_bus;
    size_t dt2 = 0u, gq_floats = 0u, er_tot = 0u, total_gq_floats = 0u, total_gq_bytes = 0u;
    size_t smem_extra = d_gpoles_out ? (size_t)d_cond : 0u;
    size_t smem_floats = 0u, smem_bytes = 0u;
    if (scar_checked_mul_sz((size_t)d_target, 2u, &dt2) != 0 ||
        dt2 > SIZE_MAX - (size_t)d_in) {
        return -2;
    }
    gq_floats = dt2 + (size_t)d_in;
    if (gq_floats > SIZE_MAX - smem_extra) {
        return -2;
    }
    smem_floats = gq_floats + smem_extra;
    if (scar_checked_mul_sz((size_t)E, (size_t)r_m, &er_tot) != 0 ||
        scar_checked_mul_sz(er_tot, gq_floats, &total_gq_floats) != 0 ||
        scar_checked_mul_sz(total_gq_floats, sizeof(float), &total_gq_bytes) != 0 ||
        scar_checked_mul_sz(smem_floats, sizeof(float), &smem_bytes) != 0) {
        return -2;
    }

    float* d_gq_alloc = nullptr;
    float* d_gq = d_mos_gq_ws;
    if (!d_gq) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&d_gq_alloc, total_gq_bytes, stream));
        d_gq = d_gq_alloc;
    }
    cudaError_t err = cudaMemsetAsync(d_gq, 0, total_gq_bytes, stream);
    if (err != cudaSuccess) {
        if (d_gq_alloc) (void)scar_cuda_free_async(d_gq_alloc, stream);
        SCAR_CUDA_CHECK(err);
    }

    int use_smem = (smem_bytes <= 46080ULL) ? 1 : 0; /* strictly <= 45 KiB + static <= 48 KiB! */

    size_t total_mk = (size_t)M_act * (size_t)K;
    size_t chunks_mk = (total_mk + 31ULL) / 32ULL;
    uint32_t gy_chunks = (chunks_mk > 65535ULL) ? 65535u : ((chunks_mk > 0ULL) ? (uint32_t)chunks_mk : 1u);

    if (use_smem) {
        scar_mos_grouped_2bit_accum_bwd_parallel_kernel<true><<<dim3((uint32_t)E, gy_chunks, 1u), 128, smem_bytes, stream>>>(
            d_h_cond, d_bus_ctx, d_mos_poles, d_mos_kg,
            d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
            d_topk_gates, d_expert_counts, d_expert_offsets, d_sorted_pair_idx,
            d_gu_mos, d_gv_mos,
            d_gh_cond_out, d_gbus_ctx_out, d_gpoles_out, d_gkg_out,
            d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
            d_gq, c1_tau, M_act, d_cond, d_bus, d_target, E, K, r_m
        );
    } else {
        scar_mos_grouped_2bit_accum_bwd_parallel_kernel<false><<<dim3((uint32_t)E, gy_chunks, 1u), 128, 0, stream>>>(
            d_h_cond, d_bus_ctx, d_mos_poles, d_mos_kg,
            d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
            d_topk_gates, d_expert_counts, d_expert_offsets, d_sorted_pair_idx,
            d_gu_mos, d_gv_mos,
            d_gh_cond_out, d_gbus_ctx_out, d_gpoles_out, d_gkg_out,
            d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
            d_gq, c1_tau, M_act, d_cond, d_bus, d_target, E, K, r_m
        );
    }
    err = cudaGetLastError();

    if (err == cudaSuccess &&
        (d_mos_u_upd_2bit || d_mos_a_upd_2bit || d_mos_b_upd_2bit ||
         d_gtan_u_out || d_gtan_a_out || d_gtan_b_out)) {
        uint32_t gy_rm = ((uint32_t)r_m > 65535u) ? 65535u : (uint32_t)r_m;
        scar_mos_grouped_2bit_c1_update_kernel<<<dim3((uint32_t)E, gy_rm, 1u), 128, 0, stream>>>(
            d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
            d_expert_counts, d_gq,
            d_mos_u_upd_2bit, d_mos_a_upd_2bit, d_mos_b_upd_2bit,
            d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
            d_gtan_u_out, d_gtan_a_out, d_gtan_b_out,
            lr_mos, c1_tau, d_cond, d_bus, d_target, E, r_m, step_seed
        );
        err = cudaGetLastError();
    }

    if (d_gq_alloc) {
        cudaError_t free_err = scar_cuda_free_async(d_gq_alloc, stream);
        if (err == cudaSuccess) err = free_err;
    }
    SCAR_CUDA_CHECK(err);
    return 0;
}

int cuda_mos_grouped_2bit_bwd(
    const float* d_h_cond,
    const float* d_bus_ctx,
    const float* d_mos_poles,
    const float* d_mos_kg,
    const uint8_t* d_mos_u_2bit,
    const uint8_t* d_mos_a_2bit,
    const uint8_t* d_mos_b_2bit,
    const int32_t* d_topk_ids,
    const float* d_topk_gates,
    const int32_t* d_expert_counts,
    const int32_t* d_expert_offsets,
    const int32_t* d_sorted_pair_idx,
    const float* d_u_mos,
    const float* d_v_mos,
    const float* d_mos_inv_r,
    const float* d_gu_mos,
    const float* d_gv_mos,
    float* d_gh_cond_out,
    float* d_gbus_ctx_out,
    float* d_gpoles_out,
    float* d_gkg_out,
    uint8_t* d_mos_u_upd_2bit,
    uint8_t* d_mos_a_upd_2bit,
    uint8_t* d_mos_b_upd_2bit,
    float* d_mos_latent_u,
    float* d_mos_latent_a,
    float* d_mos_latent_b,
    float lr_mos,
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream,
    float* d_gtan_u_out,
    float* d_gtan_a_out,
    float* d_gtan_b_out
) {
    return cuda_mos_grouped_2bit_bwd(
        d_h_cond, d_bus_ctx, d_mos_poles, d_mos_kg,
        d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
        d_topk_ids, d_topk_gates, d_expert_counts, d_expert_offsets, d_sorted_pair_idx,
        d_u_mos, d_v_mos, d_mos_inv_r, d_gu_mos, d_gv_mos,
        d_gh_cond_out, d_gbus_ctx_out, d_gpoles_out, d_gkg_out,
        d_mos_u_upd_2bit, d_mos_a_upd_2bit, d_mos_b_upd_2bit,
        d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
        lr_mos, c1_tau, M_act, d_cond, d_bus, d_target, E, K, r_m,
        stream, d_gtan_u_out, d_gtan_a_out, d_gtan_b_out, 0ULL
    );
}

/* ============================================================================
 * 6. Reversible FWHT-64 + BlockCayley Harmonic Mixer (MIX_W_E8, MIX_F_E8)
 *    Replaces non-reversible BipartiteSphericalCapMixer with exact O(1) inversion!
 * ============================================================================ */

__global__ void scar_concat_cond_bus_kernel(
    const float* __restrict__ d_h_cond,
    const float* __restrict__ d_bus_ctx,
    float* __restrict__ d_cat_out,
    int M_act,
    int d_cond,
    int d_bus,
    const uint32_t* __restrict__ d_N_active
) {
    int m = (int)blockIdx.x;
    if (m >= M_act) return;
    int d_in = d_cond + d_bus;
    float* dst = d_cat_out + (size_t)m * (size_t)d_in;
    if (d_N_active != nullptr && (uint32_t)m >= d_N_active[0]) {
        for (int c = (int)threadIdx.x; c < d_in; c += 128) dst[c] = 0.0f;
        return;
    }
    const float* hc = d_h_cond + (size_t)m * (size_t)d_cond;
    const float* bc = d_bus_ctx + (size_t)m * (size_t)d_bus;
    for (int c = (int)threadIdx.x; c < d_in; c += 128) {
        dst[c] = (c < d_cond) ? scar_dev_sanitize(hc[c]) : scar_dev_sanitize(bc[c - d_cond]);
    }
}

/*
 * Exact 64-Channel Reversible FWHT-64 + Rank-1 BlockCayley Rotation:
 *   Matches scar_apply_block_cayley_harmonic_mix in scar_engine_cpu.c 1-to-1!
 *   h_rot = FWHT64(h_in)
 *   u64 = unit_row_2e(g_gen_blk), v64[i] = u64[(i + 63) & 63]
 *   Applies exact 2x2 Rank-1 Skew Cayley(u64, v64, dt_mix) on h_rot, then FWHT64(y_rot)!
 *   Orthogonal to machine precision & exact 1-step inverse at -dt_mix!
 */
__global__ void scar_fwht64_block_cayley_kernel(
    const float* __restrict__ d_h_in,       /* [M_act, d_target] */
    const float* __restrict__ d_g_gen,      /* [M_act, d_target] */
    const float* __restrict__ d_signs_tgt,  /* [d_target] or NULL (pure FWHT-64) */
    float* __restrict__ d_h_out,            /* [M_act, d_target] */
    size_t total_blks64,
    size_t t_blks64,
    float dt_mix,
    const uint32_t* __restrict__ d_N_active
) {
    int tid = (int)threadIdx.x; /* 0..63 */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem64[64];
    __shared__ double s_u[64];

    #pragma unroll 1
    for (size_t blk = (size_t)blockIdx.x; blk < total_blks64; blk += (size_t)gridDim.x) {
        size_t m = blk / t_blks64;
        size_t b64 = blk - m * t_blks64;
        size_t idx = (blk << 6) + (size_t)tid;
        if (d_N_active != nullptr && m >= (size_t)d_N_active[0]) {
            d_h_out[idx] = scar_dev_sanitize(d_h_in[idx]);
            continue;
        }

        float sgn = d_signs_tgt ? d_signs_tgt[(b64 << 6) + (size_t)tid] : 1.0f;

        /* 1. Rotate h_in into FWHT-64 domain */
        float x_rot = scar_dev_fwht64_2stage_smem(d_h_in[idx], sgn, tid, smem64, 0);

        /* 2. Unit-normalize generator block into u64 on S^63 (FP64 / 2^E safe across 1e-42 .. FLT_MAX!) */
        double gv = (double)scar_dev_sanitize(d_g_gen[idx]);
        double tot_g2 = scar_dev_coop64_reduce_sum_f64(gv * gv, warp, lane);
        double inv_n = scar_unit_inv_norm_f64(tot_g2);
        if (inv_n == 0.0 || dt_mix == 0.0f || !scar_isfinite_f32(dt_mix)) {
            d_h_out[idx] = scar_dev_fwht64_2stage_smem(x_rot, sgn, tid, smem64, 1);
            continue;
        }
        double ui = gv * inv_n;
        s_u[tid] = ui;
        __syncthreads();

        double vi = s_u[(tid + 63) & 63];

        /* 3. Exact 2x2 Rank-1 Skew Cayley step: Omega = u v^T - v u^T (||u||^2 == ||v||^2 == 1.0) */
        double a_norm = 1.0;
        double c_dot = scar_dev_coop64_reduce_sum_f64(ui * vi, warp, lane);
        double vx = scar_dev_coop64_reduce_sum_f64(vi * (double)x_rot, warp, lane);
        double ux = scar_dev_coop64_reduce_sum_f64(ui * (double)x_rot, warp, lane);

        double alpha = 0.5 * (double)dt_mix;
        double m00 = 1.0 + alpha * c_dot;
        double m01 = -alpha * a_norm;
        double m10 =  alpha * a_norm;
        double m11 = 1.0 - alpha * c_dot;
        double det = m00 * m11 - m01 * m10;
        if (det < SCAR_BLOCK_CAYLEY_DET_EPS_F64) det = 1.0;
        double inv_det = 1.0 / det;

        double z1 = ( m11 * vx - m01 * ux) * inv_det;
        double z2 = (-m10 * vx + m00 * ux) * inv_det;

        float y_rot = scar_dev_clamp_f64_to_f32((double)x_rot - (double)dt_mix * (ui * z1 - vi * z2));

        /* 4. Inverse FWHT-64 back to standard domain */
        d_h_out[idx] = scar_dev_fwht64_2stage_smem(y_rot, sgn, tid, smem64, 1);
    }
}

/*
 * Exact O(1)-Activation Conjugate Lie Adjoint of scar_fwht64_block_cayley_kernel:
 *   Reconstructs h_prev at -dt_mix AND computes exact dL/d(h_prev) AND dL/d(g_gen)
 *   through the 2x2 Rank-1 Skew Cayley midpoint identity, cyclic shift v[i]=u[(i+63)&63],
 *   and unit-64 spherical projection u = g / ||g||_2!
 */
__global__ void scar_fwht64_block_cayley_bwd_kernel(
    const float* __restrict__ d_h_cur,          /* [M_act, d_target] */
    const float* __restrict__ d_grad_h_cur,     /* [M_act, d_target] */
    const float* __restrict__ d_g_gen,          /* [M_act, d_target] */
    const float* __restrict__ d_signs_tgt,      /* [d_target] or NULL */
    float* __restrict__ d_h_prev_out,           /* [M_act, d_target] */
    float* __restrict__ d_grad_h_prev_out,      /* [M_act, d_target] */
    float* __restrict__ d_grad_gen_out,         /* [M_act, d_target] */
    size_t total_blks64,
    size_t t_blks64,
    float dt_mix,
    const uint32_t* __restrict__ d_N_active
) {
    int tid = (int)threadIdx.x; /* 0..63 */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem64[64];
    __shared__ double s_u[64];
    __shared__ double s_gv[64];

    #pragma unroll 1
    for (size_t blk = (size_t)blockIdx.x; blk < total_blks64; blk += (size_t)gridDim.x) {
        size_t m = blk / t_blks64;
        size_t b64 = blk - m * t_blks64;
        size_t idx = (blk << 6) + (size_t)tid;
        if (d_N_active != nullptr && m >= (size_t)d_N_active[0]) {
            float hc = scar_dev_sanitize(d_h_cur[idx]);
            float gc = scar_dev_sanitize(d_grad_h_cur[idx]);
            d_h_prev_out[idx]      = hc;
            d_grad_h_prev_out[idx] = gc;
            d_grad_gen_out[idx]    = 0.0f;
            continue;
        }

        float sgn = d_signs_tgt ? d_signs_tgt[(b64 << 6) + (size_t)tid] : 1.0f;

        /* 1. Invert/pull back trailing H_1(y_rot) via H_1^{-1} = H_1^T = H_0 */
        double y_rot  = (double)scar_dev_fwht64_2stage_smem(d_h_cur[idx], sgn, tid, smem64, 0);
        double gy_rot = (double)scar_dev_fwht64_2stage_smem(d_grad_h_cur[idx], sgn, tid, smem64, 0);

        double gv = (double)scar_dev_sanitize(d_g_gen[idx]);
        double tot_g2 = scar_dev_coop64_reduce_sum_f64(gv * gv, warp, lane);
        double inv_n = scar_unit_inv_norm_f64(tot_g2);
        if (inv_n == 0.0 || dt_mix == 0.0f || !scar_isfinite_f32(dt_mix)) {
            d_h_prev_out[idx]      = scar_dev_fwht64_2stage_smem(scar_dev_clamp_f64_to_f32(y_rot), sgn, tid, smem64, 1);
            d_grad_h_prev_out[idx] = scar_dev_fwht64_2stage_smem(scar_dev_clamp_f64_to_f32(gy_rot), sgn, tid, smem64, 1);
            d_grad_gen_out[idx]    = 0.0f;
            continue;
        }
        double ui = gv * inv_n;
        s_u[tid] = ui;
        __syncthreads();
        double vi = s_u[(tid + 63) & 63];

        double c_dot = scar_dev_coop64_reduce_sum_f64(ui * vi, warp, lane);
        double vy    = scar_dev_coop64_reduce_sum_f64(vi * y_rot, warp, lane);
        double uy    = scar_dev_coop64_reduce_sum_f64(ui * y_rot, warp, lane);
        double vgy   = scar_dev_coop64_reduce_sum_f64(vi * gy_rot, warp, lane);
        double ugy   = scar_dev_coop64_reduce_sum_f64(ui * gy_rot, warp, lane);

        /* 2. Solve M_rev = I_2 - alpha_fwd * Q^T P simultaneously for w_y and w_gy */
        double dt_d = (double)scar_dev_sanitize(dt_mix);
        double alpha_fwd = 0.5 * dt_d;
        double r00 = 1.0 - alpha_fwd * c_dot;
        double r01 =  alpha_fwd;
        double r10 = -alpha_fwd;
        double r11 = 1.0 + alpha_fwd * c_dot;
        double det = r00 * r11 - r01 * r10;
        double inv_det = (det > SCAR_BLOCK_CAYLEY_DET_EPS_F64) ? (1.0 / det) : 1.0;

        double wy1 = ( r11 * vy  - r01 * uy ) * inv_det;
        double wy2 = (-r10 * vy  + r00 * uy ) * inv_det;
        double wg1 = ( r11 * vgy - r01 * ugy) * inv_det;
        double wg2 = (-r10 * vgy + r00 * ugy) * inv_det;

        double p_wy = ui * wy1 - vi * wy2;
        double p_wg = ui * wg1 - vi * wg2;
        double md   = y_rot  + alpha_fwd * p_wy;
        double lamd = gy_rot + alpha_fwd * p_wg;

        double x_rot  = y_rot  + dt_d * p_wy;
        double gx_rot = gy_rot + dt_d * p_wg;

        /* 3. Exact generator adjoint wrt u, v, cyclic shift v[(k+1)&63] == u[k], and unit-64 Jacobian */
        double gu_i = -dt_d * (wy1 * lamd - wg1 * md);
        double gv_i =  dt_d * (wy2 * lamd - wg2 * md);
        s_gv[tid] = gv_i;
        __syncthreads();
        double gu_tot = gu_i + s_gv[(tid + 1) & 63];

        double dot_gu = scar_dev_coop64_reduce_sum_f64(gu_tot * ui, warp, lane);

        double g_gen_i = (gu_tot - dot_gu * ui) * inv_n;
        d_grad_gen_out[idx] = scar_dev_clamp_f64_to_f32(g_gen_i);

        /* 4. Invert/pull back leading H_0(h_prev) via H_0^{-1} = H_0^T = H_1 */
        d_h_prev_out[idx]      = scar_dev_fwht64_2stage_smem(scar_dev_clamp_f64_to_f32(x_rot), sgn, tid, smem64, 1);
        d_grad_h_prev_out[idx] = scar_dev_fwht64_2stage_smem(scar_dev_clamp_f64_to_f32(gx_rot), sgn, tid, smem64, 1);
    }
}

__global__ void scar_scatter_dx_cat_kernel(
    const float* __restrict__ d_dx_cat,
    float* __restrict__ d_grad_cond_accum,
    float* __restrict__ d_grad_bus_accum,
    int M_act,
    int d_cond,
    int d_bus,
    const uint32_t* __restrict__ d_N_active
) {
    int m = (int)blockIdx.x;
    if (m >= M_act) return;
    if (d_N_active != nullptr && (uint32_t)m >= d_N_active[0]) return;
    int d_in = d_cond + d_bus;
    const float* src = d_dx_cat + (size_t)m * (size_t)d_in;
    for (int c = (int)threadIdx.x; c < d_in; c += 128) {
        float g = scar_dev_sanitize(src[c]);
        if (c < d_cond) {
            if (d_grad_cond_accum) d_grad_cond_accum[(size_t)m * (size_t)d_cond + (size_t)c] += g;
        } else {
            if (d_grad_bus_accum) d_grad_bus_accum[(size_t)m * (size_t)d_bus + (size_t)(c - d_cond)] += g;
        }
    }
}

int cuda_harmonic_block_cayley_mixer_step(
    const float* d_h_target,
    const float* d_h_cond,
    const float* d_bus_ctx,
    const uint8_t* d_mix_codes_u8,
    const void* d_mix_vor,
    uint32_t vernier_bits,
    const float* d_signs_in,
    const float* d_signs_target,
    const float* d_tau_gamma,
    float host_tau,
    float dt_mix,
    int reverse_mode,
    float* d_h_target_out,
    float* d_scratch_cat,
    float* d_scratch_gen,
    int M_act,
    int d_target,
    int d_cond,
    int d_bus,
    cudaStream_t stream,
    float* d_gemm_rot_scratch,
    float* d_gemm_xa_scratch,
    const uint32_t* d_N_active,
    const uint8_t* d_ta_2bit,
    const uint8_t* d_tb_2bit,
    float host_gamma,
    int r_s
) {
    if (M_act <= 0 || d_target <= 0) return 0;
    if (d_cond <= 0 || d_bus <= 0 || d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus) return -2;
    if ((d_target & 63) != 0 || ((d_cond + d_bus) & 63) != 0) return -2;

    scar_concat_cond_bus_kernel<<<M_act, 128, 0, stream>>>(
        d_h_cond, d_bus_ctx, d_scratch_cat, M_act, d_cond, d_bus, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    int eff_rs = (r_s > 0 && d_ta_2bit != nullptr && d_tb_2bit != nullptr) ? r_s : 0;
    int rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_scratch_cat, d_mix_codes_u8, d_mix_vor, vernier_bits,
        eff_rs > 0 ? d_ta_2bit : nullptr, eff_rs > 0 ? d_tb_2bit : nullptr,
        nullptr, nullptr, d_signs_in,
        d_tau_gamma, host_tau, eff_rs > 0 ? host_gamma : 0.0f,
        d_scratch_gen, d_gemm_rot_scratch, d_gemm_xa_scratch,
        M_act, d_target, d_cond + d_bus, eff_rs, 0, stream, d_N_active
    );
    if (rc != 0) return rc;

    float eff_dt = reverse_mode ? (-dt_mix) : dt_mix;
    size_t t_blks64 = (size_t)(d_target >> 6);
    size_t total_blks64 = (size_t)M_act * t_blks64;
    uint32_t gx = (total_blks64 > 2147483647ULL) ? 2147483647u : (uint32_t)total_blks64;
    scar_fwht64_block_cayley_kernel<<<gx, 64, 0, stream>>>(
        d_h_target, d_scratch_gen, d_signs_target, d_h_target_out,
        total_blks64, t_blks64, eff_dt, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_harmonic_block_cayley_mixer_bwd(
    const float* d_h_target_cur,
    const float* d_grad_h_target,
    const float* d_h_cond,
    const float* d_bus_ctx,
    const uint8_t* d_mix_codes_u8,
    const void* d_mix_vor,
    uint32_t vernier_bits,
    const float* d_signs_in,
    const float* d_signs_target,
    const float* d_tau_gamma,
    float host_tau,
    float dt_mix,
    float* d_h_target_prev_out,
    float* d_grad_h_target_prev_out,
    float* d_grad_h_cond_accum,
    float* d_grad_bus_accum,
    float* d_out_x_cat,
    float* d_out_grad_gen,
    float* d_scratch_gen,
    float* d_scratch_dx_cat,
    int M_act,
    int d_target,
    int d_cond,
    int d_bus,
    cudaStream_t stream,
    float* d_gemm_rot_scratch,
    float* d_gemm_xa_scratch,
    const uint32_t* d_N_active,
    const uint8_t* d_ta_2bit,
    const uint8_t* d_tb_2bit,
    float host_gamma,
    int r_s
) {
    if (M_act <= 0 || d_target <= 0) return 0;
    if (d_cond <= 0 || d_bus <= 0 || d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus) return -2;
    int d_in = d_cond + d_bus;
    if ((d_target & 63) != 0 || (d_in & 63) != 0) return -2;

    scar_concat_cond_bus_kernel<<<M_act, 128, 0, stream>>>(
        d_h_cond, d_bus_ctx, d_out_x_cat, M_act, d_cond, d_bus, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    int eff_rs = (r_s > 0 && d_ta_2bit != nullptr && d_tb_2bit != nullptr) ? r_s : 0;
    int rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_out_x_cat, d_mix_codes_u8, d_mix_vor, vernier_bits,
        eff_rs > 0 ? d_ta_2bit : nullptr, eff_rs > 0 ? d_tb_2bit : nullptr,
        nullptr, nullptr, d_signs_in,
        d_tau_gamma, host_tau, eff_rs > 0 ? host_gamma : 0.0f,
        d_scratch_gen, d_gemm_rot_scratch, d_gemm_xa_scratch,
        M_act, d_target, d_in, eff_rs, 0, stream, d_N_active
    );
    if (rc != 0) return rc;

    size_t t_blks64 = (size_t)(d_target >> 6);
    size_t total_blks64 = (size_t)M_act * t_blks64;
    uint32_t gx = (total_blks64 > 2147483647ULL) ? 2147483647u : (uint32_t)total_blks64;
    scar_fwht64_block_cayley_bwd_kernel<<<gx, 64, 0, stream>>>(
        d_h_target_cur, d_grad_h_target, d_scratch_gen, d_signs_target,
        d_h_target_prev_out, d_grad_h_target_prev_out, d_out_grad_gen,
        total_blks64, t_blks64, dt_mix, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    if (d_grad_h_cond_accum || d_grad_bus_accum) {
        rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
            d_out_grad_gen, d_mix_codes_u8, d_mix_vor, vernier_bits,
            eff_rs > 0 ? d_ta_2bit : nullptr, eff_rs > 0 ? d_tb_2bit : nullptr,
            nullptr, nullptr, d_signs_in,
            d_tau_gamma, host_tau, eff_rs > 0 ? host_gamma : 0.0f,
            d_scratch_dx_cat, d_gemm_rot_scratch, d_gemm_xa_scratch,
            M_act, d_target, d_in, eff_rs, 0, stream, d_N_active
        );
        if (rc != 0) return rc;

        scar_scatter_dx_cat_kernel<<<M_act, 128, 0, stream>>>(
            d_scratch_dx_cat, d_grad_h_cond_accum, d_grad_bus_accum,
            M_act, d_cond, d_bus, d_N_active
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

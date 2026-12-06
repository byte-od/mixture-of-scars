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
#include <atomic>
#include <mutex>

static inline cudaError_t scar_cayley_malloc_async(void** ptr, size_t bytes, cudaStream_t stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
    return cudaMallocAsync(ptr, bytes, stream);
#else
    (void)stream;
    return cudaMalloc(ptr, bytes);
#endif
}

static inline cudaError_t scar_cayley_free_async(void* ptr, cudaStream_t stream) {
    if (!ptr) return cudaSuccess;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
    return cudaFreeAsync(ptr, stream);
#else
    (void)stream;
    return cudaFree(ptr);
#endif
}

/* ============================================================================
 * 1. Device FP64 Partial-Pivoting Gauss-Jordan Solver for r_tile <= 16 (or 2r <= 32)
 *    Guarantees < 1e-6 symplectic norm preservation & exact O(1) inversion!
 * ============================================================================ */

SCAR_DEV double scar_dev_gauss_jordan_f64(int n, int nrhs, double* mat, double* rhs) {
    double min_piv = 1e300;
    #pragma unroll 1
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = fabs(mat[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double av = fabs(mat[r * n + col]);
            if (av > best) {
                best = av;
                piv = r;
            }
        }
        if (best < min_piv) min_piv = best;
        if (best < 1e-15) return 0.0;

        if (piv != col) {
            for (int c = col; c < n; ++c) {
                double t = mat[col * n + c];
                mat[col * n + c] = mat[piv * n + c];
                mat[piv * n + c] = t;
            }
            for (int c = 0; c < nrhs; ++c) {
                double t = rhs[col * nrhs + c];
                rhs[col * nrhs + c] = rhs[piv * nrhs + c];
                rhs[piv * nrhs + c] = t;
            }
        }

        double inv_d = 1.0 / mat[col * n + col];
        mat[col * n + col] = 1.0;
        for (int c = col + 1; c < n; ++c) mat[col * n + c] *= inv_d;
        for (int c = 0; c < nrhs; ++c)     rhs[col * nrhs + c] *= inv_d;

        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = mat[r * n + col];
            if (f == 0.0) continue;
            mat[r * n + col] = 0.0;
            for (int c = col + 1; c < n; ++c) mat[r * n + c] -= f * mat[col * n + c];
            for (int c = 0; c < nrhs; ++c)     rhs[r * nrhs + c] -= f * rhs[col * nrhs + c];
        }
    }
    return min_piv;
}

/* ============================================================================
 * 2. Unrestricted-Rank Symplectic Cayley-Woodbury Forward/Inverse via 2x2 Schur + Strang
 *    Layout: d_x [N, D], d_u [N, r_tot, D], d_v [N, r_tot, D] (coalesced along D!)
 * ============================================================================ */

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
    if (n >= N || D <= 0) return;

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
    __shared__ float s_max[4];
    lmax = scar_warp_reduce_max(lmax);
    if (lane == 0) s_max[warp] = lmax;
    __syncthreads();
    if (tid == 0) s_max[0] = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    __syncthreads();

    int r_eff = r_tot;
    if (d_topk_gates != nullptr && K > 0 && rm > 0 && rb >= 0 && rb + K * rm <= r_tot) {
        int n_pos = 0;
        const float* g_row = d_topk_gates + (size_t)n * (size_t)K;
        for (int q = 0; q < K; ++q) {
            if (scar_dev_sanitize(g_row[q]) > 0.0f) {
                n_pos = q + 1;
            }
        }
        r_eff = rb + n_pos * rm;
    }

    float x_amax = s_max[0];
    if (r_eff <= 0 || dt == 0.0f || !scar_isfinite_f32(dt) || x_amax == 0.0f) {
        return;
    }

    /* Optional 2^E row scaling if |x| > 1e15 or < 1e-15 (Gate 1 extreme safety!) */
    bool need_sx = (x_amax > 1e15f || x_amax < 1e-15f);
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

    __shared__ double s_vtu[16][16];
    __shared__ double s_vtv[16][16];
    __shared__ double s_utu[16][16];
    __shared__ double s_b1[16];
    __shared__ double s_b2[16];
    __shared__ double s_z1[16];
    __shared__ double s_z2[16];
    __shared__ double sd_red[4];

    const int r_tile_max = 16;
    const int num_tiles = (r_eff + r_tile_max - 1) / r_tile_max;
    const double dt_tile = (double)dt;
    const double alpha = 0.5 * dt_tile;

    const float* u_base = d_u + (size_t)n * (size_t)r_tot * (size_t)D;
    const float* v_base = d_v + (size_t)n * (size_t)r_tot * (size_t)D;

    for (int step = 0; step < num_tiles; ++step) {
        int t_idx = reverse_strang ? (num_tiles - 1 - step) : step;
        int r0 = t_idx * r_tile_max;
        int r = (r0 + r_tile_max <= r_eff) ? r_tile_max : (r_eff - r0);

        const float* u_tile = u_base + (size_t)r0 * (size_t)D;
        const float* v_tile = v_base + (size_t)r0 * (size_t)D;

        /* Cooperatively compute V^T x, U^T x, V^T U, V^T V, U^T U across D */
        for (int i = 0; i < r; ++i) {
            const float* ui = u_tile + (size_t)i * (size_t)D;
            const float* vi = v_tile + (size_t)i * (size_t)D;
            double dvx = 0.0, dux = 0.0;
            for (int d = tid; d < D; d += 128) {
                double xd = (double)y_cur[d];
                dvx += (double)scar_dev_clamp_finite(vi[d], -1e8f, 1e8f) * xd;
                dux += (double)scar_dev_clamp_finite(ui[d], -1e8f, 1e8f) * xd;
            }
            dvx = scar_warp_reduce_sum_f64(dvx);
            if (lane == 0) sd_red[warp] = dvx;
            __syncthreads();
            if (tid == 0) s_b1[i] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();

            dux = scar_warp_reduce_sum_f64(dux);
            if (lane == 0) sd_red[warp] = dux;
            __syncthreads();
            if (tid == 0) s_b2[i] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();

            for (int j = 0; j < r; ++j) {
                const float* uj = u_tile + (size_t)j * (size_t)D;
                const float* vj = v_tile + (size_t)j * (size_t)D;
                double d_vu = 0.0;
                for (int d = tid; d < D; d += 128) {
                    d_vu += (double)scar_dev_clamp_finite(vi[d], -1e8f, 1e8f) *
                            (double)scar_dev_clamp_finite(uj[d], -1e8f, 1e8f);
                }
                d_vu = scar_warp_reduce_sum_f64(d_vu);
                if (lane == 0) sd_red[warp] = d_vu;
                __syncthreads();
                if (tid == 0) s_vtu[i][j] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                __syncthreads();

                if (j <= i) {
                    double d_vv = 0.0, d_uu = 0.0;
                    for (int d = tid; d < D; d += 128) {
                        d_vv += (double)scar_dev_clamp_finite(vi[d], -1e8f, 1e8f) *
                                (double)scar_dev_clamp_finite(vj[d], -1e8f, 1e8f);
                        d_uu += (double)scar_dev_clamp_finite(ui[d], -1e8f, 1e8f) *
                                (double)scar_dev_clamp_finite(uj[d], -1e8f, 1e8f);
                    }
                    d_vv = scar_warp_reduce_sum_f64(d_vv);
                    if (lane == 0) sd_red[warp] = d_vv;
                    __syncthreads();
                    if (tid == 0) {
                        double vv = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                        s_vtv[i][j] = vv;
                        s_vtv[j][i] = vv;
                    }
                    __syncthreads();

                    d_uu = scar_warp_reduce_sum_f64(d_uu);
                    if (lane == 0) sd_red[warp] = d_uu;
                    __syncthreads();
                    if (tid == 0) {
                        double uu = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                        s_utu[i][j] = uu;
                        s_utu[j][i] = uu;
                    }
                    __syncthreads();
                }
            }
        }

        /* 2x2 Schur Complement Solve (r x r, r <= 16) matching scar_cayley_schur_tile16_f32 1-to-1!
         * Shared scratch avoids 14.25 KiB per-thread .local stack frames on sm_120 (CUDA 13.0). */
        union CayleyFwdSolveSmem {
            struct {
                double A_mat[16 * 16];
                double aug_rhs1[16 * 17];
                double S_mat[16 * 16];
                double rhs2[16];
            } s;
            struct {
                double M_full[32 * 32];
                double b_full[32];
            } f;
        };
        __shared__ CayleyFwdSolveSmem s_cay_fwd;
        if (tid == 0) {
            double* A_mat    = s_cay_fwd.s.A_mat;
            double* aug_rhs1 = s_cay_fwd.s.aug_rhs1;
            int nrhs1 = r + 1;
            for (int i = 0; i < r; ++i) {
                for (int j = 0; j < r; ++j) {
                    A_mat[i * r + j] = ((i == j) ? 1.0 : 0.0) + alpha * s_vtu[i][j];
                    aug_rhs1[i * nrhs1 + j] = -alpha * s_vtv[i][j];
                }
                aug_rhs1[i * nrhs1 + r] = s_b1[i];
            }
            double piv_a = scar_dev_gauss_jordan_f64(r, nrhs1, A_mat, aug_rhs1);
            bool solved = false;
            if (piv_a > 1e-8) {
                double* S_mat = s_cay_fwd.s.S_mat;
                double* rhs2  = s_cay_fwd.s.rhs2;
                for (int i = 0; i < r; ++i) {
                    double c2_w1 = 0.0;
                    for (int k = 0; k < r; ++k) {
                        c2_w1 += (alpha * s_utu[i][k]) * aug_rhs1[k * nrhs1 + r];
                    }
                    rhs2[i] = s_b2[i] - c2_w1;
                    for (int j = 0; j < r; ++j) {
                        double d2_ij = ((i == j) ? 1.0 : 0.0) - alpha * s_vtu[j][i];
                        double c2_wb = 0.0;
                        for (int k = 0; k < r; ++k) {
                            c2_wb += (alpha * s_utu[i][k]) * aug_rhs1[k * nrhs1 + j];
                        }
                        S_mat[i * r + j] = d2_ij - c2_wb;
                    }
                }
                if (scar_dev_gauss_jordan_f64(r, 1, S_mat, rhs2) > 1e-12) {
                    for (int i = 0; i < r; ++i) s_z2[i] = rhs2[i];
                    for (int i = 0; i < r; ++i) {
                        double wb_z2 = 0.0;
                        for (int j = 0; j < r; ++j) wb_z2 += aug_rhs1[i * nrhs1 + j] * s_z2[j];
                        s_z1[i] = aug_rhs1[i * nrhs1 + r] - wb_z2;
                    }
                    solved = true;
                }
            }
            if (!solved) {
                int n2 = 2 * r;
                double* M_full = s_cay_fwd.f.M_full;
                double* b_full = s_cay_fwd.f.b_full;
                for (int i = 0; i < r; ++i) {
                    b_full[i] = s_b1[i];
                    b_full[r + i] = s_b2[i];
                    for (int j = 0; j < r; ++j) {
                        M_full[i * n2 + j]             = ((i == j) ? 1.0 : 0.0) + alpha * s_vtu[i][j];
                        M_full[i * n2 + (r + j)]       = -alpha * s_vtv[i][j];
                        M_full[(r + i) * n2 + j]       =  alpha * s_utu[i][j];
                        M_full[(r + i) * n2 + (r + j)] = ((i == j) ? 1.0 : 0.0) - alpha * s_vtu[j][i];
                    }
                }
                scar_dev_gauss_jordan_f64(n2, 1, M_full, b_full);
                for (int i = 0; i < r; ++i) {
                    s_z1[i] = b_full[i];
                    s_z2[i] = b_full[r + i];
                }
            }
        }
        __syncthreads();

        for (int d = tid; d < D; d += 128) {
            double pz = 0.0;
            for (int i = 0; i < r; ++i) {
                pz += (double)scar_dev_clamp_finite(u_tile[(size_t)i * (size_t)D + (size_t)d], -1e8f, 1e8f) * s_z1[i] -
                      (double)scar_dev_clamp_finite(v_tile[(size_t)i * (size_t)D + (size_t)d], -1e8f, 1e8f) * s_z2[i];
            }
            y_cur[d] = (float)((double)y_cur[d] - dt_tile * pz);
        }
        __syncthreads();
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
    if (n >= N || D <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* y_in  = d_y_cur + (size_t)n * (size_t)D;
    const float* gy_in = d_grad_y + (size_t)n * (size_t)D;
    float* cur_x  = d_x_prev_out + (size_t)n * (size_t)D;
    float* cur_gx = d_grad_x_out + (size_t)n * (size_t)D;

    for (int d = tid; d < D; d += 128) {
        cur_x[d]  = scar_dev_sanitize(y_in[d]);
        cur_gx[d] = scar_dev_sanitize(gy_in[d]);
    }
    __syncthreads();

    int r_eff = r_tot;
    if (d_topk_gates != nullptr && K > 0 && rm > 0 && rb >= 0 && rb + K * rm <= r_tot) {
        int n_pos = 0;
        const float* g_row = d_topk_gates + (size_t)n * (size_t)K;
        for (int q = 0; q < K; ++q) {
            if (scar_dev_sanitize(g_row[q]) > 0.0f) {
                n_pos = q + 1;
            }
        }
        r_eff = rb + n_pos * rm;
    }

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

    __shared__ double s_vtu[16][16];
    __shared__ double s_vtv[16][16];
    __shared__ double s_utu[16][16];
    __shared__ double s_by1[16], s_by2[16];
    __shared__ double s_bg1[16], s_bg2[16];
    __shared__ double s_wy1[16], s_wy2[16];
    __shared__ double s_wg1[16], s_wg2[16];
    __shared__ double sd_red[4];

    const int r_tile_max = 16;
    const int num_tiles = (r_eff + r_tile_max - 1) / r_tile_max;
    const double dt_tile = (double)dt;
    /* Reverse step uses alpha_rev = -0.5 * dt_tile, so M_rev = I_{2r} - alpha_fwd * Q^T P */
    const double alpha_fwd = 0.5 * dt_tile;
    const double alpha_rev = -alpha_fwd;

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
    for (int t_idx = num_tiles - 1; t_idx >= 0; --t_idx) {
        int r0 = t_idx * r_tile_max;
        int r = (r0 + r_tile_max <= r_eff) ? r_tile_max : (r_eff - r0);

        const float* u_tile = u_base + (size_t)r0 * (size_t)D;
        const float* v_tile = v_base + (size_t)r0 * (size_t)D;

        for (int i = 0; i < r; ++i) {
            const float* ui = u_tile + (size_t)i * (size_t)D;
            const float* vi = v_tile + (size_t)i * (size_t)D;

            double vy = 0.0, uy = 0.0, vg = 0.0, ug = 0.0;
            for (int d = tid; d < D; d += 128) {
                double yd  = (double)cur_x[d];
                double gyd = (double)cur_gx[d];
                double ud  = (double)scar_dev_clamp_finite(ui[d], -1e8f, 1e8f);
                double vd  = (double)scar_dev_clamp_finite(vi[d], -1e8f, 1e8f);
                vy += vd * yd;
                uy += ud * yd;
                vg += vd * gyd;
                ug += ud * gyd;
            }
            vy = scar_warp_reduce_sum_f64(vy);
            if (lane == 0) sd_red[warp] = vy;
            __syncthreads();
            if (tid == 0) s_by1[i] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();

            uy = scar_warp_reduce_sum_f64(uy);
            if (lane == 0) sd_red[warp] = uy;
            __syncthreads();
            if (tid == 0) s_by2[i] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();

            vg = scar_warp_reduce_sum_f64(vg);
            if (lane == 0) sd_red[warp] = vg;
            __syncthreads();
            if (tid == 0) s_bg1[i] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();

            ug = scar_warp_reduce_sum_f64(ug);
            if (lane == 0) sd_red[warp] = ug;
            __syncthreads();
            if (tid == 0) s_bg2[i] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();

            for (int j = 0; j < r; ++j) {
                const float* uj = u_tile + (size_t)j * (size_t)D;
                const float* vj = v_tile + (size_t)j * (size_t)D;
                double d_vu = 0.0;
                for (int d = tid; d < D; d += 128) {
                    d_vu += (double)scar_dev_clamp_finite(vi[d], -1e8f, 1e8f) *
                            (double)scar_dev_clamp_finite(uj[d], -1e8f, 1e8f);
                }
                d_vu = scar_warp_reduce_sum_f64(d_vu);
                if (lane == 0) sd_red[warp] = d_vu;
                __syncthreads();
                if (tid == 0) s_vtu[i][j] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                __syncthreads();

                if (j <= i) {
                    double d_vv = 0.0, d_uu = 0.0;
                    for (int d = tid; d < D; d += 128) {
                        d_vv += (double)scar_dev_clamp_finite(vi[d], -1e8f, 1e8f) *
                                (double)scar_dev_clamp_finite(vj[d], -1e8f, 1e8f);
                        d_uu += (double)scar_dev_clamp_finite(ui[d], -1e8f, 1e8f) *
                                (double)scar_dev_clamp_finite(uj[d], -1e8f, 1e8f);
                    }
                    d_vv = scar_warp_reduce_sum_f64(d_vv);
                    if (lane == 0) sd_red[warp] = d_vv;
                    __syncthreads();
                    if (tid == 0) {
                        double vv = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                        s_vtv[i][j] = vv; s_vtv[j][i] = vv;
                    }
                    __syncthreads();

                    d_uu = scar_warp_reduce_sum_f64(d_uu);
                    if (lane == 0) sd_red[warp] = d_uu;
                    __syncthreads();
                    if (tid == 0) {
                        double uu = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                        s_utu[i][j] = uu; s_utu[j][i] = uu;
                    }
                    __syncthreads();
                }
            }
        }

        /* Solve M_rev * [w_y | w_gy] = [Q^T y | Q^T gy] simultaneously via 2x2 Schur (nrhs = r + 2)!
         * Shared scratch avoids 14.75 KiB per-thread .local stack frames on sm_120 (CUDA 13.0). */
        union CayleyBwdSolveSmem {
            struct {
                double A_mat[16 * 16];
                double aug1[16 * 18];
                double S_mat[16 * 16];
                double rhs2[16 * 2];
            } s;
            struct {
                double M_full[32 * 32];
                double rhs_full[32 * 2];
            } f;
        };
        __shared__ CayleyBwdSolveSmem s_cay_bwd;
        if (tid == 0) {
            double* A_mat = s_cay_bwd.s.A_mat;
            double* aug1  = s_cay_bwd.s.aug1;
            int nrhs1 = r + 2;
            for (int i = 0; i < r; ++i) {
                for (int j = 0; j < r; ++j) {
                    A_mat[i * r + j] = ((i == j) ? 1.0 : 0.0) + alpha_rev * s_vtu[i][j];
                    aug1[i * nrhs1 + j] = -alpha_rev * s_vtv[i][j];
                }
                aug1[i * nrhs1 + r]     = s_by1[i];
                aug1[i * nrhs1 + r + 1] = s_bg1[i];
            }
            double piv_a = scar_dev_gauss_jordan_f64(r, nrhs1, A_mat, aug1);
            bool solved = false;
            if (piv_a > 1e-8) {
                double* S_mat = s_cay_bwd.s.S_mat;
                double* rhs2  = s_cay_bwd.s.rhs2;
                for (int i = 0; i < r; ++i) {
                    double c2_wy1 = 0.0, c2_wg1 = 0.0;
                    for (int k = 0; k < r; ++k) {
                        double c_ik = alpha_rev * s_utu[i][k];
                        c2_wy1 += c_ik * aug1[k * nrhs1 + r];
                        c2_wg1 += c_ik * aug1[k * nrhs1 + r + 1];
                    }
                    rhs2[i * 2 + 0] = s_by2[i] - c2_wy1;
                    rhs2[i * 2 + 1] = s_bg2[i] - c2_wg1;

                    for (int j = 0; j < r; ++j) {
                        double d2_ij = ((i == j) ? 1.0 : 0.0) - alpha_rev * s_vtu[j][i];
                        double c2_wb = 0.0;
                        for (int k = 0; k < r; ++k) {
                            c2_wb += (alpha_rev * s_utu[i][k]) * aug1[k * nrhs1 + j];
                        }
                        S_mat[i * r + j] = d2_ij - c2_wb;
                    }
                }
                if (scar_dev_gauss_jordan_f64(r, 2, S_mat, rhs2) > 1e-12) {
                    for (int i = 0; i < r; ++i) {
                        s_wy2[i] = rhs2[i * 2 + 0];
                        s_wg2[i] = rhs2[i * 2 + 1];
                    }
                    for (int i = 0; i < r; ++i) {
                        double wby = 0.0, wbg = 0.0;
                        for (int j = 0; j < r; ++j) {
                            wby += aug1[i * nrhs1 + j] * s_wy2[j];
                            wbg += aug1[i * nrhs1 + j] * s_wg2[j];
                        }
                        s_wy1[i] = aug1[i * nrhs1 + r] - wby;
                        s_wg1[i] = aug1[i * nrhs1 + r + 1] - wbg;
                    }
                    solved = true;
                }
            }
            if (!solved) {
                int n2 = 2 * r;
                double* M_full   = s_cay_bwd.f.M_full;
                double* rhs_full = s_cay_bwd.f.rhs_full;
                for (int i = 0; i < r; ++i) {
                    rhs_full[i * 2 + 0]       = s_by1[i];
                    rhs_full[i * 2 + 1]       = s_bg1[i];
                    rhs_full[(r + i) * 2 + 0] = s_by2[i];
                    rhs_full[(r + i) * 2 + 1] = s_bg2[i];
                    for (int j = 0; j < r; ++j) {
                        M_full[i * n2 + j]             = ((i == j) ? 1.0 : 0.0) + alpha_rev * s_vtu[i][j];
                        M_full[i * n2 + (r + j)]       = -alpha_rev * s_vtv[i][j];
                        M_full[(r + i) * n2 + j]       =  alpha_rev * s_utu[i][j];
                        M_full[(r + i) * n2 + (r + j)] = ((i == j) ? 1.0 : 0.0) - alpha_rev * s_vtu[j][i];
                    }
                }
                scar_dev_gauss_jordan_f64(n2, 2, M_full, rhs_full);
                for (int i = 0; i < r; ++i) {
                    s_wy1[i] = rhs_full[i * 2 + 0];
                    s_wg1[i] = rhs_full[i * 2 + 1];
                    s_wy2[i] = rhs_full[(r + i) * 2 + 0];
                    s_wg2[i] = rhs_full[(r + i) * 2 + 1];
                }
            }

            /* Observe exact identities at midpoint m = y + alpha_fwd * P w_y and lambda = gy + alpha_fwd * P w_gy:
             *   Q^T m = Q^T y + alpha_fwd * (Q^T P) w_y = (M_rev + alpha_fwd * Q^T P) w_y = I_{2r} * w_y = w_y!!
             *   Wait — CHECK THAT ALGEBRAIC MIRACLE!!
             *   M_rev = I_{2r} - alpha_fwd * Q^T P => M_rev * w_y = Q^T y
             *   => w_y - alpha_fwd * (Q^T P) w_y = Q^T y
             *   => w_y = Q^T y + alpha_fwd * Q^T (P w_y) = Q^T (y + alpha_fwd * P w_y) = Q^T m!!
             *   THAT MEANS:
             *     <V_i, m> == s_wy1[i],   <U_i, m> == s_wy2[i],
             *     <V_i, lambda> == s_wg1[i], <U_i, lambda> == s_wg2[i]
             *   WITHOUT EVEN NEEDING ANOTHER REDUCTION PASS OVER D!! */
        }
        __syncthreads();

        float* gu_tile = gu_base ? (gu_base + (size_t)r0 * (size_t)D) : nullptr;
        float* gv_tile = gv_base ? (gv_base + (size_t)r0 * (size_t)D) : nullptr;

        for (int d = tid; d < D; d += 128) {
            double yd  = (double)cur_x[d];
            double gyd = (double)cur_gx[d];

            double p_wy = 0.0;
            double p_wg = 0.0;
            for (int i = 0; i < r; ++i) {
                double ud = (double)scar_dev_clamp_finite(u_tile[(size_t)i * (size_t)D + (size_t)d], -1e8f, 1e8f);
                double vd = (double)scar_dev_clamp_finite(v_tile[(size_t)i * (size_t)D + (size_t)d], -1e8f, 1e8f);
                p_wy += ud * s_wy1[i] - vd * s_wy2[i];
                p_wg += ud * s_wg1[i] - vd * s_wg2[i];
            }

            /* Midpoint m = 0.5*(x_prev + y) = y + alpha_fwd * P w_y;
             * Adjoint midpoint lambda = 0.5*(grad_x + grad_y) = gy + alpha_fwd * P w_gy */
            double md   = yd  + alpha_fwd * p_wy;
            double lamd = gyd + alpha_fwd * p_wg;

            /* Reconstructed previous state x_prev & pulled-back gradient grad_x */
            cur_x[d]  = scar_dev_sanitize((float)(yd  + dt_tile * p_wy));
            cur_gx[d] = scar_dev_sanitize((float)(gyd + dt_tile * p_wg));

            if (gu_tile && gv_tile) {
                for (int i = 0; i < r; ++i) {
                    /* dL / dU[i, d] = -dt_tile * (<V_i, m> * lambda[d] - <V_i, lambda> * m[d])
                     * dL / dV[i, d] = +dt_tile * (<U_i, m> * lambda[d] - <U_i, lambda> * m[d]) */
                    double gu_id = -dt_tile * (s_wy1[i] * lamd - s_wg1[i] * md);
                    double gv_id =  dt_tile * (s_wy2[i] * lamd - s_wg2[i] * md);
                    gu_tile[(size_t)i * (size_t)D + (size_t)d] = scar_dev_sanitize((float)gu_id);
                    gv_tile[(size_t)i * (size_t)D + (size_t)d] = scar_dev_sanitize((float)gv_id);
                }
            }
        }
        __syncthreads();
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
    if (m >= M_act || E <= 0 || K <= 0) return;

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
    __shared__ double sd_red[4];

    const float* hc_raw = d_h_cond + (size_t)m * (size_t)d_cond;
    double hc_sq = 0.0;
    for (int c = tid; c < d_cond; c += 128) {
        float v = scar_dev_sanitize(hc_raw[c]);
        hc_sq += (double)v * (double)v;
    }
    hc_sq = scar_warp_reduce_sum_f64(hc_sq);
    if (lane == 0) sd_red[warp] = hc_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    double inv_hc = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;

    /* Per-thread top-4 candidates across assigned experts e = tid, tid+128, ... */
    int k_eff = (K > 4) ? 4 : K;
    if (k_eff > E) k_eff = E;
    float best_eff[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    float best_g[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int   best_e[4]   = {0, 0, 0, 0};

    /* 128-expert outer / 512-channel inner SMEM tiling: zero d_cond ceiling */
    for (int e0 = 0; e0 < E; e0 += 128) {
        int e = e0 + tid;
        const float* p_row = (e < E) ? (d_mos_poles + (size_t)e * (size_t)d_cond) : nullptr;
        double dot = 0.0;
        double p_sq = 0.0;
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
        float cos_sim = (p_sq > 1e-300) ? (float)(dot / sqrt(p_sq)) : 0.0f;
        float raw_kap = d_mos_kg[e];
        float kap = ((__float_as_uint(raw_kap) & 0x7F800000u) != 0x7F800000u)
            ? fminf(fmaxf(raw_kap, -1.0f), 1.05f)
            : 1.05f;
        float gam = fminf(scar_dev_sanitize(d_mos_kg[E + e]), 64.0f);
        float g_e = scar_c1_cap_resonance(cos_sim, kap);
        float eff = gam * g_e;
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
    __shared__ float s_cand_eff[128][4];
    __shared__ float s_cand_g[128][4];
    __shared__ int   s_cand_e[128][4];
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        s_cand_eff[tid][slot] = best_eff[slot];
        s_cand_g[tid][slot]   = best_g[slot];
        s_cand_e[tid][slot]   = best_e[slot];
    }
    __syncthreads();

    if (tid == 0) {
        float win_eff[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        float win_g[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
        int   win_e[4]   = {0, 0, 0, 0};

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
    if (e >= E) return;
    int cnt = d_expert_counts[e];
    if (cnt <= 0) return; /* Exact 0-leakage skip for inactive specialists! */

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    int off0 = d_expert_offsets[e];
    int d_in = d_cond + d_bus;
    int dt_q = (d_target + 3) >> 2;
    int di_q = (d_in + 3) >> 2;

    float inv_sqrt_ab = rsqrtf((float)d_in);
    float inv_sig_t = 1.0f / fmaxf(0.68f * rsqrtf((float)d_target), 1e-8f);
    float inv_sig_i = 1.0f / fmaxf(0.68f * rsqrtf((float)d_in), 1e-8f);

    size_t er_base = (size_t)e * (size_t)r_m;
    const uint8_t* u_e = d_mos_u_2bit + er_base * (size_t)dt_q;
    const uint8_t* a_e = d_mos_a_2bit + er_base * (size_t)di_q;
    const uint8_t* b_e = d_mos_b_2bit + er_base * (size_t)dt_q;

    for (int r = 0; r < r_m; ++r) {
        size_t er = er_base + (size_t)r;
        const uint8_t* a_r = a_e + (size_t)r * (size_t)di_q;
        const uint8_t* u_r = u_e + (size_t)r * (size_t)dt_q;
        const uint8_t* b_r = b_e + (size_t)r * (size_t)dt_q;
        const float* cu_r = d_mos_c1_u ? (d_mos_c1_u + (size_t)er * (size_t)d_target) : nullptr;
        const float* ca_r = d_mos_c1_a ? (d_mos_c1_a + (size_t)er * (size_t)d_in)     : nullptr;
        const float* cb_r = d_mos_c1_b ? (d_mos_c1_b + (size_t)er * (size_t)d_target) : nullptr;

        double inv_wn_u = 1.0, inv_wn_a = 1.0, inv_wn_b = 1.0;
        if (cu_r) {
            double sq = 0.0;
            for (int d = tid; d < d_target; d += 128) { float v = scar_dev_sanitize(cu_r[d]); sq += (double)v * (double)v; }
            sq = scar_warp_reduce_sum_f64(sq); if (lane == 0) sd_red[warp] = sq; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            inv_wn_u = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
            __syncthreads();
        }
        if (ca_r) {
            double sq = 0.0;
            for (int c = tid; c < d_in; c += 128) { float v = scar_dev_sanitize(ca_r[c]); sq += (double)v * (double)v; }
            sq = scar_warp_reduce_sum_f64(sq); if (lane == 0) sd_red[warp] = sq; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            inv_wn_a = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
            __syncthreads();
        }
        if (cb_r) {
            double sq = 0.0;
            for (int d = tid; d < d_target; d += 128) { float v = scar_dev_sanitize(cb_r[d]); sq += (double)v * (double)v; }
            sq = scar_warp_reduce_sum_f64(sq); if (lane == 0) sd_red[warp] = sq; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            inv_wn_b = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
            __syncthreads();
        }

        /* Precompute unit norms of u_vec and b_vec once per expert rank! */
        double u_sq = 0.0, b_sq = 0.0;
        for (int d = tid; d < d_target; d += 128) {
            float uv = scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d);
            float bv = scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d);
            u_sq += (double)uv * (double)uv;
            b_sq += (double)bv * (double)bv;
        }
        u_sq = scar_warp_reduce_sum_f64(u_sq); if (lane == 0) sd_red[warp] = u_sq; __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        double inv_un = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        __syncthreads();

        b_sq = scar_warp_reduce_sum_f64(b_sq); if (lane == 0) sd_red[warp] = b_sq; __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        double inv_bn = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        __syncthreads();

        for (int idx = 0; idx < cnt; ++idx) {
            int mk = d_sorted_pair_idx[off0 + idx];
            int m = mk / K;
            int k_slot = mk - m * K;
            if (m < 0 || m >= M_act) continue;
            if (d_N_active != nullptr && (uint32_t)m >= d_N_active[0]) continue;

            float g = d_topk_gates[mk];
            if (g <= 0.0f) continue;
            float rt_g = sqrtf(g);

            const float* hc = d_h_cond + (size_t)m * (size_t)d_cond;
            const float* bc = d_bus_ctx + (size_t)m * (size_t)d_bus;

            double dot_a = 0.0;
            for (int c = tid; c < d_in; c += 128) {
                float jv = (c < d_cond) ? scar_dev_sanitize(hc[c]) : scar_dev_sanitize(bc[c - d_cond]);
                float av = scar_dev_eval_mos_elem(a_r, ca_r, inv_wn_a, inv_sig_i, c1_tau, c);
                dot_a += (double)jv * (double)av;
            }
            dot_a = scar_warp_reduce_sum_f64(dot_a);
            if (lane == 0) sd_red[warp] = dot_a;
            __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();

            double s_j_d = sd_red[0] * (double)inv_sqrt_ab;
            float s_j = scar_dev_clamp_f64_to_f32(s_j_d);
            size_t r_out_idx = (size_t)k_slot * (size_t)r_m + (size_t)r;
            size_t base_off = ((size_t)m * ((size_t)K * (size_t)r_m) + r_out_idx) * (size_t)d_target;
            if (tid == 0 && d_mos_inv_r_out) {
                d_mos_inv_r_out[(size_t)m * ((size_t)K * (size_t)r_m) + r_out_idx] = s_j;
            }
            double su = (double)rt_g * inv_un;
            double sv = (double)rt_g * s_j_d * inv_bn;
            for (int d = tid; d < d_target; d += 128) {
                float uv = scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d);
                float bv = scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d);
                d_u_mos_out[base_off + (size_t)d] = scar_dev_clamp_f64_to_f32(su * (double)uv);
                d_v_mos_out[base_off + (size_t)d] = scar_dev_clamp_f64_to_f32(sv * (double)bv);
            }
            __syncthreads();
        }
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
    if ((uint64_t)(unsigned)M_act * (uint64_t)(unsigned)K > (uint64_t)INT32_MAX ||
        (uint64_t)(unsigned)K * (uint64_t)(unsigned)r_m > (uint64_t)INT32_MAX) {
        return -2;
    }

    size_t u_bytes = (size_t)M_act * (size_t)(K * r_m) * (size_t)d_target * sizeof(float);
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_u_mos_out, 0, u_bytes, stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_v_mos_out, 0, u_bytes, stream));
    if (d_mos_inv_r_out) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_mos_inv_r_out, 0, (size_t)M_act * (size_t)(K * r_m) * sizeof(float), stream));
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

    scar_mos_grouped_2bit_exec_fwd_kernel<<<E, 128, 0, stream>>>(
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
    double sd_red[4],
    uint64_t step_seed,
    uint64_t domain_tag
) {
    if (cols <= 0) return;
    int warp = tid >> 5;
    int lane = tid & 31;

    float sigma = 0.68f * rsqrtf((float)cols);
    float inv_sigma = 1.0f / fmaxf(sigma, 1e-8f);

    /* Reconstruct unit row w_u = w / ||w||_2 in S^{cols - 1} */
    double w_sq = 0.0;
    for (int c = tid; c < cols; c += 128) {
        float wv = d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c);
        w_sq += (double)wv * (double)wv;
    }
    w_sq = scar_warp_reduce_sum_f64(w_sq);
    if (lane == 0) sd_red[warp] = w_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    double inv_wn_d = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
    double inv_wn_eff_d = (inv_wn_d > 0.0) ? inv_wn_d : 1.0;
    __syncthreads();

    /* Exact Rational C^1 pullback wrt unit vector w_u, projected onto T_{w_u} S^{cols-1}:
     *   g_u_c = s_grad_q[c] * psi'(w_u_c / sigma) / sigma
     *   g_tan_c = (g_u_c - <g_u, w_u> * w_u_c) * inv_wn   (exact Jacobian of w -> w / ||w||_2!)
     *   Verify: <g_tan, w> == (<g_u, w_u> - <g_u, w_u> * ||w_u||^2) == 0.0 EXACT! */
    double dot_gw = 0.0;
    for (int c = tid; c < cols; c += 128) {
        float wc = (inv_wn_d > 0.0)
                       ? (float)((double)(d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c)) * inv_wn_d)
                       : ((c == 0) ? 1.0f : 0.0f);
        float zc = wc * inv_sigma;
        float psi_p = scar_rational_c1_ternary_psi_prime(zc, c1_tau);
        if (!d_latent_row && psi_p < 0.05f) psi_p = 0.05f;
        double gr_d = (double)scar_dev_sanitize(s_grad_q[c]) * (double)psi_p * (double)inv_sigma;
        dot_gw += gr_d * (double)wc;
    }
    dot_gw = scar_warp_reduce_sum_f64(dot_gw);
    if (lane == 0) sd_red[warp] = dot_gw;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    double f_dot_gw_d = sd_red[0];
    __syncthreads();

    double gtan_sq = 0.0;
    for (int c = tid; c < cols; c += 128) {
        float wc = (inv_wn_d > 0.0)
                       ? (float)((double)(d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c)) * inv_wn_d)
                       : ((c == 0) ? 1.0f : 0.0f);
        float zc = wc * inv_sigma;
        float psi_p = scar_rational_c1_ternary_psi_prime(zc, c1_tau);
        if (!d_latent_row && psi_p < 0.05f) psi_p = 0.05f;
        double gr_d = (double)scar_dev_sanitize(s_grad_q[c]) * (double)psi_p * (double)inv_sigma;
        double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
        if (d_gtan_out) {
            d_gtan_out[c] = scar_dev_clamp_f64_to_f32(gt_d);
        }
        gtan_sq += gt_d * gt_d;
    }
    gtan_sq = scar_warp_reduce_sum_f64(gtan_sq);
    if (lane == 0) sd_red[warp] = gtan_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    double g_nrm_d = (sd_red[0] > 0.0) ? sqrt(sd_red[0]) : 0.0;
    float g_nrm = scar_dev_clamp_f64_to_f32(g_nrm_d);
    __syncthreads();
    if (!(g_nrm_d > 1e-12) || !(scar_dev_sanitize(lr_mos) > 0.0f) || !d_packed_row) {
        if (d_packed_row && d_packed_src) {
            int cols4 = (cols + 3) >> 2;
            uint8_t trail_mask = ((cols & 3) == 0) ? 0xFFu : (uint8_t)((1u << ((cols & 3) << 1)) - 1u);
            for (int q = tid; q < cols4; q += 128) {
                uint8_t b = d_packed_src[q];
                if (q == cols4 - 1) b &= trail_mask;
                d_packed_row[q] = b;
            }
        }
        __syncthreads();
        return;
    }

    float lr_c = fminf(scar_dev_sanitize(lr_mos), 1.25f);
    float c_th = cosf(lr_c);
    double s_th_d = (double)sinf(lr_c) / g_nrm_d;

    double wnew_sq = 0.0;
    for (int c = tid; c < cols; c += 128) {
        float wc = (inv_wn_d > 0.0)
                       ? (float)((double)(d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c)) * inv_wn_d)
                       : ((c == 0) ? 1.0f : 0.0f);
        float zc = wc * inv_sigma;
        float psi_p = scar_rational_c1_ternary_psi_prime(zc, c1_tau);
        if (!d_latent_row && psi_p < 0.05f) psi_p = 0.05f;
        double gr_d = (double)scar_dev_sanitize(s_grad_q[c]) * (double)psi_p * (double)inv_sigma;
        double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
        float wn = scar_dev_clamp_f64_to_f32((double)c_th * (double)wc - s_th_d * gt_d);
        if (d_latent_row) d_latent_row[c] = wn;
        wnew_sq += (double)wn * (double)wn;
    }
    wnew_sq = scar_warp_reduce_sum_f64(wnew_sq);
    if (lane == 0) sd_red[warp] = wnew_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    float rms = sqrtf(scar_dev_clamp_f64_to_f32(sd_red[0] / (double)cols));
    float thresh = 0.68f * rms;
    uint64_t qmc_seed = scar_splitmix64(
        step_seed ^
        domain_tag ^
        ((uint64_t)blockIdx.x * 0x9E3779B97F4A7C15ULL) ^
        ((uint64_t)(uint32_t)cols * 0xD1B54A32D192ED03ULL) ^
        (uint64_t)__float_as_uint(g_nrm)
    );

    int cols4 = (cols + 3) >> 2;
    for (int q = tid; q < cols4; q += 128) {
        int base = q << 2;
        int8_t t_q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = base + j;
            if (c >= cols) {
                t_q[j] = 0;
                continue;
            }
            if (d_latent_row) {
                t_q[j] = scar_quantize_ternary_elem(d_latent_row[c], thresh);
            } else {
                /* Unbiased Noble-8 Kronecker QMC Zero-Shadow 2-Bit Ternary Transition (Zero-Gaussian!) */
                float t_raw = scar_unpack_ternary_elem(d_packed_src, (size_t)c);
                float wc = (inv_wn_d > 0.0) ? (float)((double)t_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
                float zc = wc * inv_sigma;
                float psi_p = scar_rational_c1_ternary_psi_prime(zc, c1_tau);
                if (psi_p < 0.05f) psi_p = 0.05f;
                double gr_d = (double)scar_dev_sanitize(s_grad_q[c]) * (double)psi_p * (double)inv_sigma;
                double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
                float wn = scar_dev_clamp_f64_to_f32((double)c_th * (double)wc - s_th_d * gt_d);
                float delta = wn - wc;
                float u_qmc = fminf(fmaxf(scar_dev_noble8_kronecker_dither(qmc_seed & 0xFFFFFFFFULL, (int)blockIdx.x, c) + 0.5f, 1e-4f), 0.9999f);
                if (t_raw == 0.0f) {
                    if (wn > thresh || (delta > 0.0f && delta > u_qmc * thresh)) {
                        t_q[j] = 1;
                    } else if (wn < -thresh || (delta < 0.0f && (-delta) > u_qmc * thresh)) {
                        t_q[j] = -1;
                    } else {
                        t_q[j] = 0;
                    }
                } else if (t_raw > 0.0f) {
                    float gap = fmaxf(wc - thresh, 0.15f * rms);
                    if (wn < -thresh) {
                        t_q[j] = -1;
                    } else if (wn < thresh || (delta < 0.0f && (-delta) > u_qmc * gap)) {
                        t_q[j] = 0;
                    } else {
                        t_q[j] = 1;
                    }
                } else {
                    float gap = fmaxf((-wc) - thresh, 0.15f * rms);
                    if (wn > thresh) {
                        t_q[j] = 1;
                    } else if (wn > -thresh || (delta > 0.0f && delta > u_qmc * gap)) {
                        t_q[j] = 0;
                    } else {
                        t_q[j] = -1;
                    }
                }
            }
        }
        d_packed_row[q] = scar_pack_ternary4(t_q[0], t_q[1], t_q[2], t_q[3]);
    }
    __syncthreads();
}

__global__ void scar_mos_grouped_2bit_bwd_kernel(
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
    float* __restrict__ d_gpoles_out,
    float* __restrict__ d_gkg_out,
    uint8_t* __restrict__ d_mos_u_upd_2bit,
    uint8_t* __restrict__ d_mos_a_upd_2bit,
    uint8_t* __restrict__ d_mos_b_upd_2bit,
    float* __restrict__ d_mos_latent_u,
    float* __restrict__ d_mos_latent_a,
    float* __restrict__ d_mos_latent_b,
    float* __restrict__ d_gtan_u_out,
    float* __restrict__ d_gtan_a_out,
    float* __restrict__ d_gtan_b_out,
    float lr_mos,
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    float* __restrict__ d_gq_fallback,
    uint64_t step_seed
) {
    int e = (int)blockIdx.x;
    if (e >= E) return;
    int cnt = d_expert_counts[e];
    if (cnt <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ double sd_red[4];
    extern __shared__ float s_gq_dyn[];

    int off0 = d_expert_offsets[e];
    int d_in = d_cond + d_bus;
    int dt_q = (d_target + 3) >> 2;
    int di_q = (d_in + 3) >> 2;

    size_t gq_stride = (size_t)d_target * 2ULL + (size_t)d_in;
    float* gq_base = d_gq_fallback ? (d_gq_fallback + (size_t)e * gq_stride) : s_gq_dyn;
    float* s_gq_u = gq_base;
    float* s_gq_a = gq_base + (size_t)d_target;
    float* s_gq_b = s_gq_a + (size_t)d_in;

    float raw_kap_e = d_mos_kg[e];
    float kap_e = ((__float_as_uint(raw_kap_e) & 0x7F800000u) != 0x7F800000u)
        ? fminf(fmaxf(raw_kap_e, -1.0f), 1.05f)
        : 1.05f;
    float raw_gam_e = scar_dev_sanitize(d_mos_kg[E + e]);
    float gam_e = fminf(raw_gam_e, 64.0f);
    double atomic_cap_kr = 0.25 * (double)FLT_MAX / (double)((K * r_m > 0) ? (K * r_m * 2) : 2);
    double atomic_cap_pr = 0.25 * (double)FLT_MAX / (double)((cnt * r_m > 0) ? ((size_t)cnt * (size_t)r_m) : 1ULL);
    float inv_sqrt_ab = rsqrtf((float)d_in);
    float inv_sig_t = 1.0f / fmaxf(0.68f * rsqrtf((float)d_target), 1e-8f);
    float inv_sig_i = 1.0f / fmaxf(0.68f * rsqrtf((float)d_in), 1e-8f);

    /* Incoming gu_mos/gv_mos is already normalized by 1/(B*T) in training and 1.0 in FD checks (fixes M-02!) */
    const float grad_scale = 1.0f;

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
    p_sq = scar_warp_reduce_sum_f64(p_sq);
    if (lane == 0) sd_red[warp] = p_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    double inv_pn_d = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;

    double g_kap_acc = 0.0;
    double g_gam_acc = 0.0;

    for (int r = 0; r < r_m; ++r) {
        size_t er = er_base + (size_t)r;
        for (int d = tid; d < d_target; d += 128) { s_gq_u[d] = 0.0f; s_gq_b[d] = 0.0f; }
        for (int c = tid; c < d_in; c += 128)     { s_gq_a[c] = 0.0f; }
        __syncthreads();

        const uint8_t* u_r = u_e + (size_t)r * (size_t)dt_q;
        const uint8_t* a_r = a_e + (size_t)r * (size_t)di_q;
        const uint8_t* b_r = b_e + (size_t)r * (size_t)dt_q;
        const float* cu_r = d_mos_latent_u ? (d_mos_latent_u + (size_t)er * (size_t)d_target) : nullptr;
        const float* ca_r = d_mos_latent_a ? (d_mos_latent_a + (size_t)er * (size_t)d_in)     : nullptr;
        const float* cb_r = d_mos_latent_b ? (d_mos_latent_b + (size_t)er * (size_t)d_target) : nullptr;

        double inv_wn_u = 1.0, inv_wn_a = 1.0, inv_wn_b = 1.0;
        if (cu_r) {
            double sq = 0.0;
            for (int d = tid; d < d_target; d += 128) { float v = scar_dev_sanitize(cu_r[d]); sq += (double)v * (double)v; }
            sq = scar_warp_reduce_sum_f64(sq); if (lane == 0) sd_red[warp] = sq; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            inv_wn_u = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
            __syncthreads();
        }
        if (ca_r) {
            double sq = 0.0;
            for (int c = tid; c < d_in; c += 128) { float v = scar_dev_sanitize(ca_r[c]); sq += (double)v * (double)v; }
            sq = scar_warp_reduce_sum_f64(sq); if (lane == 0) sd_red[warp] = sq; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            inv_wn_a = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
            __syncthreads();
        }
        if (cb_r) {
            double sq = 0.0;
            for (int d = tid; d < d_target; d += 128) { float v = scar_dev_sanitize(cb_r[d]); sq += (double)v * (double)v; }
            sq = scar_warp_reduce_sum_f64(sq); if (lane == 0) sd_red[warp] = sq; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            inv_wn_b = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
            __syncthreads();
        }

        double u_sq = 0.0, b_sq = 0.0;
        for (int d = tid; d < d_target; d += 128) {
            float uv = scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d);
            float bv = scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d);
            u_sq += (double)uv * (double)uv;
            b_sq += (double)bv * (double)bv;
        }
        u_sq = scar_warp_reduce_sum_f64(u_sq); if (lane == 0) sd_red[warp] = u_sq; __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        double inv_un_d = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        __syncthreads();

        b_sq = scar_warp_reduce_sum_f64(b_sq); if (lane == 0) sd_red[warp] = b_sq; __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        double inv_bn_d = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        __syncthreads();

        for (int idx = 0; idx < cnt; ++idx) {
            int mk = d_sorted_pair_idx[off0 + idx];
            int m = mk / K;
            int k_slot = mk - m * K;
            if (m < 0 || m >= M_act) continue;

            float g = d_topk_gates[mk];
            if (g <= 0.0f) continue;
            float rt_g = sqrtf(g);

            size_t r_out_idx = (size_t)k_slot * (size_t)r_m + (size_t)r;
            size_t base_off = ((size_t)m * ((size_t)K * (size_t)r_m) + r_out_idx) * (size_t)d_target;

            const float* hc = d_h_cond + (size_t)m * (size_t)d_cond;
            const float* bc = d_bus_ctx + (size_t)m * (size_t)d_bus;

            double hc_sq = 0.0;
            for (int c = tid; c < d_cond; c += 128) {
                float hv = scar_dev_sanitize(hc[c]);
                hc_sq += (double)hv * (double)hv;
            }
            hc_sq = scar_warp_reduce_sum_f64(hc_sq); if (lane == 0) sd_red[warp] = hc_sq; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            double inv_hcn_d = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
            __syncthreads();

            double dot_a_d = 0.0;
            for (int c = tid; c < d_in; c += 128) {
                float jv = (c < d_cond) ? scar_dev_sanitize(hc[c]) : scar_dev_sanitize(bc[c - d_cond]);
                float av = scar_dev_eval_mos_elem(a_r, ca_r, inv_wn_a, inv_sig_i, c1_tau, c);
                dot_a_d += (double)jv * (double)av;
            }
            dot_a_d = scar_warp_reduce_sum_f64(dot_a_d); if (lane == 0) sd_red[warp] = dot_a_d; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            double s_j_d = sd_red[0] * (double)inv_sqrt_ab;
            __syncthreads();

            /* Compute <gu, u_unit> and <gv, b_unit> */
            double dot_gu_d = 0.0, dot_gv_d = 0.0;
            for (int d = tid; d < d_target; d += 128) {
                float u_unit = (float)((double)scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d) * inv_un_d);
                float b_unit = (float)((double)scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d) * inv_bn_d);
                float gu_s = scar_dev_sanitize(d_gu_mos[base_off + (size_t)d]);
                float gv_s = scar_dev_sanitize(d_gv_mos[base_off + (size_t)d]);
                dot_gu_d += (double)gu_s * (double)u_unit;
                dot_gv_d += (double)gv_s * (double)b_unit;
            }
            dot_gu_d = scar_warp_reduce_sum_f64(dot_gu_d); if (lane == 0) sd_red[warp] = dot_gu_d; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            double f_dot_gu_d = sd_red[0];
            __syncthreads();

            dot_gv_d = scar_warp_reduce_sum_f64(dot_gv_d); if (lane == 0) sd_red[warp] = dot_gv_d; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            double f_dot_gv_d = sd_red[0];
            __syncthreads();

            /* Accumulate exact unit-row pullback into s_gq_u and s_gq_b */
            {
                double sc_u_pb = (double)rt_g * inv_un_d * (double)grad_scale;
                double sc_b_pb = (double)rt_g * s_j_d * inv_bn_d * (double)grad_scale;
                for (int d = tid; d < d_target; d += 128) {
                    float u_unit = (float)((double)scar_dev_eval_mos_elem(u_r, cu_r, inv_wn_u, inv_sig_t, c1_tau, d) * inv_un_d);
                    float b_unit = (float)((double)scar_dev_eval_mos_elem(b_r, cb_r, inv_wn_b, inv_sig_t, c1_tau, d) * inv_bn_d);
                    float gu_s = scar_dev_sanitize(d_gu_mos[base_off + (size_t)d]);
                    float gv_s = scar_dev_sanitize(d_gv_mos[base_off + (size_t)d]);
                    s_gq_u[d] = scar_dev_clamp_f64_to_f32((double)s_gq_u[d] + sc_u_pb * ((double)gu_s - f_dot_gu_d * (double)u_unit));
                    s_gq_b[d] = scar_dev_clamp_f64_to_f32((double)s_gq_b[d] + sc_b_pb * ((double)gv_s - f_dot_gv_d * (double)b_unit));
                }
            }

            double d_rt_g_d  = f_dot_gu_d + s_j_d * f_dot_gv_d;
            double d_gate_d  = d_rt_g_d * (0.5 / fmax((double)rt_g, 1e-12));
            double d_s_j_d   = (double)rt_g * f_dot_gv_d;
            double d_dot_a_d = d_s_j_d * (double)inv_sqrt_ab;

            /* Pullback d_dot_a -> cond_ab & s_gq_a */
            for (int c = tid; c < d_in; c += 128) {
                float jv = (c < d_cond) ? scar_dev_sanitize(hc[c]) : scar_dev_sanitize(bc[c - d_cond]);
                float av = scar_dev_eval_mos_elem(a_r, ca_r, inv_wn_a, inv_sig_i, c1_tau, c);
                s_gq_a[c] = scar_dev_clamp_f64_to_f32((double)s_gq_a[c] + d_dot_a_d * (double)jv * (double)grad_scale);
                double gj_d = fmin(fmax(d_dot_a_d * (double)av, -atomic_cap_kr), atomic_cap_kr);
                float gj = scar_dev_sanitize((float)gj_d);
                if (c < d_cond) {
                    if (d_gh_cond_out) atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)c], gj);
                } else {
                    if (d_gbus_ctx_out) atomicAdd(&d_gbus_ctx_out[(size_t)m * (size_t)d_bus + (size_t)(c - d_cond)], gj);
                }
            }

            /* Pullback d_gate -> gam_e, kap_e, mos_poles[e], h_cond */
            double cos_d = 0.0;
            for (int c = tid; c < d_cond; c += 128) {
                float hu = (float)((double)scar_dev_sanitize(hc[c]) * inv_hcn_d);
                float pu = (float)((double)scar_dev_sanitize(pole_e[c]) * inv_pn_d);
                cos_d += (double)hu * (double)pu;
            }
            cos_d = scar_warp_reduce_sum_f64(cos_d); if (lane == 0) sd_red[warp] = cos_d; __syncthreads();
            if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            float cos_e = (float)sd_red[0];
            __syncthreads();

            float cap_val = scar_c1_cap_resonance(cos_e, kap_e);
            float dcap_dcos = scar_c1_cap_resonance_deriv(cos_e, kap_e);
            double d_cap_d = d_gate_d * (double)gam_e;
            double d_cos_d = d_cap_d * (double)dcap_dcos;

            if (tid == 0) {
                if (raw_gam_e <= 64.0f) {
                    g_gam_acc += d_gate_d * (double)cap_val * (double)grad_scale;
                }
                if (dcap_dcos > 0.0f) {
                    float denom_k = fmaxf(1.0f - kap_e, 1e-6f);
                    double dcap_dkap_d = -(double)dcap_dcos * ((1.0 - (double)cos_e) / (double)denom_k);
                    g_kap_acc += d_cap_d * dcap_dkap_d * (double)grad_scale;
                }
            }
            if (fabs(d_cos_d) > 1e-14) {
                for (int c = tid; c < d_cond; c += 128) {
                    float hu = (float)((double)scar_dev_sanitize(hc[c]) * inv_hcn_d);
                    float pu = (float)((double)scar_dev_sanitize(pole_e[c]) * inv_pn_d);
                    if (d_gh_cond_out) {
                        double ghc_d = fmin(fmax(d_cos_d * ((double)pu - (double)cos_e * (double)hu) * inv_hcn_d, -atomic_cap_kr), atomic_cap_kr);
                        atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)c], scar_dev_sanitize((float)ghc_d));
                    }
                    if (d_gpoles_out) {
                        double gpo_d = fmin(fmax(d_cos_d * ((double)hu - (double)cos_e * (double)pu) * inv_pn_d * (double)grad_scale, -atomic_cap_pr), atomic_cap_pr);
                        atomicAdd(&d_gpoles_out[(size_t)e * (size_t)d_cond + (size_t)c], scar_dev_sanitize((float)gpo_d));
                    }
                }
            }
            __syncthreads();
        }

        /* Rational C^1 Zero-STE Riemannian tangent pullback (<gtan, w> == 0) & optional geodesic update! */
        if (lr_mos > 0.0f || d_gtan_u_out || d_gtan_a_out || d_gtan_b_out) {
            uint64_t r_tag = (uint64_t)(uint32_t)r * 0x9E3779B97F4A7C15ULL;
            if (d_mos_u_upd_2bit || d_gtan_u_out) {
                scar_dev_apply_rational_c1_row_update(
                    d_mos_u_upd_2bit ? (d_mos_u_upd_2bit + er * (size_t)dt_q) : nullptr,
                    u_r,
                    d_mos_latent_u ? (d_mos_latent_u + er * (size_t)d_target) : nullptr,
                    d_gtan_u_out ? (d_gtan_u_out + er * (size_t)d_target) : nullptr,
                    s_gq_u, d_target, lr_mos, c1_tau, tid, sd_red,
                    step_seed, 0x554D4F535F303031ULL ^ r_tag
                );
            }
            if (d_mos_a_upd_2bit || d_gtan_a_out) {
                scar_dev_apply_rational_c1_row_update(
                    d_mos_a_upd_2bit ? (d_mos_a_upd_2bit + er * (size_t)di_q) : nullptr,
                    a_r,
                    d_mos_latent_a ? (d_mos_latent_a + er * (size_t)d_in) : nullptr,
                    d_gtan_a_out ? (d_gtan_a_out + er * (size_t)d_in) : nullptr,
                    s_gq_a, d_in, lr_mos, c1_tau, tid, sd_red,
                    step_seed, 0x414D4F535F303032ULL ^ r_tag
                );
            }
            if (d_mos_b_upd_2bit || d_gtan_b_out) {
                scar_dev_apply_rational_c1_row_update(
                    d_mos_b_upd_2bit ? (d_mos_b_upd_2bit + er * (size_t)dt_q) : nullptr,
                    b_r,
                    d_mos_latent_b ? (d_mos_latent_b + er * (size_t)d_target) : nullptr,
                    d_gtan_b_out ? (d_gtan_b_out + er * (size_t)d_target) : nullptr,
                    s_gq_b, d_target, lr_mos, c1_tau, tid, sd_red,
                    step_seed, 0x424D4F535F303033ULL ^ r_tag
                );
            }
        }
    }

    if (tid == 0 && d_gkg_out) {
        atomicAdd(&d_gkg_out[e], scar_dev_clamp_f64_to_f32(g_kap_acc));
        atomicAdd(&d_gkg_out[E + e], scar_dev_clamp_f64_to_f32(g_gam_acc));
    }
}

static std::atomic<int> g_mos_bwd_max_optin_smem[32];
static std::atomic<int> g_mos_bwd_configured_smem[32];
static std::mutex g_mos_bwd_smem_mu;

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
    uint64_t step_seed
) {
    (void)d_topk_ids;
    (void)d_u_mos;
    (void)d_v_mos;
    (void)d_mos_inv_r;
    if (M_act <= 0 || E <= 0 || K <= 0 || r_m <= 0) return 0;
    if ((uint64_t)(unsigned)M_act * (uint64_t)(unsigned)K > (uint64_t)INT32_MAX ||
        (uint64_t)(unsigned)K * (uint64_t)(unsigned)r_m > (uint64_t)INT32_MAX) {
        return -2;
    }

    int d_in = d_cond + d_bus;
    size_t gq_floats = (size_t)d_target * 2ULL + (size_t)d_in;
    size_t smem_bytes = gq_floats * sizeof(float);

    int dev = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev));
    int max_optin = 49152;
    if (dev >= 0 && dev < 32) {
        int cached = g_mos_bwd_max_optin_smem[dev].load(std::memory_order_acquire);
        if (cached <= 0) {
            std::lock_guard<std::mutex> lock(g_mos_bwd_smem_mu);
            cached = g_mos_bwd_max_optin_smem[dev].load(std::memory_order_acquire);
            if (cached <= 0) {
                int attr_val = 49152;
                cudaError_t qerr = cudaDeviceGetAttribute(&attr_val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
                if (qerr != cudaSuccess || attr_val < 49152) attr_val = 49152;
                g_mos_bwd_max_optin_smem[dev].store(attr_val, std::memory_order_release);
                cached = attr_val;
            }
        }
        max_optin = cached;
    } else {
        int attr_val = 49152;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && attr_val >= 49152) {
            max_optin = attr_val;
        }
    }

    /* Leave 1 KiB headroom for static SMEM (sd_red) + driver alignment */
    size_t dyn_cap = (max_optin > 1024) ? (size_t)(max_optin - 1024) : 0ULL;
    float* d_gq_fallback = nullptr;
    size_t launch_smem = 0ULL;

    if (smem_bytes <= dyn_cap && smem_bytes <= (size_t)INT32_MAX) {
        if (smem_bytes > 48128ULL) {
            int already = (dev >= 0 && dev < 32) ? g_mos_bwd_configured_smem[dev].load(std::memory_order_acquire) : 0;
            if ((size_t)already < smem_bytes) {
                std::lock_guard<std::mutex> lock(g_mos_bwd_smem_mu);
                already = (dev >= 0 && dev < 32) ? g_mos_bwd_configured_smem[dev].load(std::memory_order_acquire) : 0;
                if ((size_t)already < smem_bytes) {
                    SCAR_CUDA_CHECK(cudaFuncSetAttribute(
                        (const void*)scar_mos_grouped_2bit_bwd_kernel,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        (int)smem_bytes
                    ));
                    if (dev >= 0 && dev < 32) {
                        g_mos_bwd_configured_smem[dev].store((int)smem_bytes, std::memory_order_release);
                    }
                }
            }
        }
        launch_smem = smem_bytes;
    } else {
        SCAR_CUDA_CHECK(scar_cayley_malloc_async((void**)&d_gq_fallback, (size_t)E * smem_bytes, stream));
    }

    scar_mos_grouped_2bit_bwd_kernel<<<E, 128, launch_smem, stream>>>(
        d_h_cond, d_bus_ctx, d_mos_poles, d_mos_kg,
        d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
        d_topk_gates, d_expert_counts, d_expert_offsets, d_sorted_pair_idx,
        d_gu_mos, d_gv_mos,
        d_gh_cond_out, d_gbus_ctx_out, d_gpoles_out, d_gkg_out,
        d_mos_u_upd_2bit, d_mos_a_upd_2bit, d_mos_b_upd_2bit,
        d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
        d_gtan_u_out, d_gtan_a_out, d_gtan_b_out,
        lr_mos, c1_tau, M_act, d_cond, d_bus, d_target, E, K, r_m,
        d_gq_fallback, step_seed
    );
    cudaError_t launch_err = cudaGetLastError();
    if (d_gq_fallback) {
        cudaError_t free_err = scar_cayley_free_async(d_gq_fallback, stream);
        if (launch_err == cudaSuccess) launch_err = free_err;
    }
    SCAR_CUDA_CHECK(launch_err);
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
    __shared__ double sd_red[2];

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
        double g2 = scar_warp_reduce_sum_f64(gv * gv);
        if (lane == 0) sd_red[warp] = g2;
        __syncthreads();
        double tot_g2 = sd_red[0] + sd_red[1];
        __syncthreads();
        if (tot_g2 <= 1e-300 || dt_mix == 0.0f || !scar_isfinite_f32(dt_mix)) {
            d_h_out[idx] = scar_dev_fwht64_2stage_smem(x_rot, sgn, tid, smem64, 1);
            continue;
        }
        double inv_n = 1.0 / sqrt(tot_g2);
        double ui = gv * inv_n;
        s_u[tid] = ui;
        __syncthreads();

        double vi = s_u[(tid + 63) & 63];

        /* 3. Exact 2x2 Rank-1 Skew Cayley step: Omega = u v^T - v u^T (||u||^2 == ||v||^2 == 1.0) */
        double a_norm = 1.0;
        double c_dot = scar_warp_reduce_sum_f64(ui * vi);
        if (lane == 0) sd_red[warp] = c_dot;
        __syncthreads();
        c_dot = sd_red[0] + sd_red[1];
        __syncthreads();

        double vx = scar_warp_reduce_sum_f64(vi * (double)x_rot);
        if (lane == 0) sd_red[warp] = vx;
        __syncthreads();
        vx = sd_red[0] + sd_red[1];
        __syncthreads();

        double ux = scar_warp_reduce_sum_f64(ui * (double)x_rot);
        if (lane == 0) sd_red[warp] = ux;
        __syncthreads();
        ux = sd_red[0] + sd_red[1];
        __syncthreads();

        double alpha = 0.5 * (double)dt_mix;
        double m00 = 1.0 + alpha * c_dot;
        double m01 = -alpha * a_norm;
        double m10 =  alpha * a_norm;
        double m11 = 1.0 - alpha * c_dot;
        double det = m00 * m11 - m01 * m10;
        if (det < 1e-15) det = 1.0;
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
    __shared__ double sd_red[2];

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
        double g2 = scar_warp_reduce_sum_f64(gv * gv);
        if (lane == 0) sd_red[warp] = g2;
        __syncthreads();
        double tot_g2 = sd_red[0] + sd_red[1];
        __syncthreads();
        if (tot_g2 <= 1e-300 || dt_mix == 0.0f || !scar_isfinite_f32(dt_mix)) {
            d_h_prev_out[idx]      = scar_dev_fwht64_2stage_smem(scar_dev_clamp_f64_to_f32(y_rot), sgn, tid, smem64, 1);
            d_grad_h_prev_out[idx] = scar_dev_fwht64_2stage_smem(scar_dev_clamp_f64_to_f32(gy_rot), sgn, tid, smem64, 1);
            d_grad_gen_out[idx]    = 0.0f;
            continue;
        }

        double inv_n = 1.0 / sqrt(tot_g2);
        double ui = gv * inv_n;
        s_u[tid] = ui;
        __syncthreads();
        double vi = s_u[(tid + 63) & 63];

        double c_dot = scar_warp_reduce_sum_f64(ui * vi);
        if (lane == 0) sd_red[warp] = c_dot;
        __syncthreads();
        c_dot = sd_red[0] + sd_red[1];
        __syncthreads();

        double vy = scar_warp_reduce_sum_f64(vi * y_rot);
        if (lane == 0) sd_red[warp] = vy;
        __syncthreads();
        vy = sd_red[0] + sd_red[1];
        __syncthreads();

        double uy = scar_warp_reduce_sum_f64(ui * y_rot);
        if (lane == 0) sd_red[warp] = uy;
        __syncthreads();
        uy = sd_red[0] + sd_red[1];
        __syncthreads();

        double vgy = scar_warp_reduce_sum_f64(vi * gy_rot);
        if (lane == 0) sd_red[warp] = vgy;
        __syncthreads();
        vgy = sd_red[0] + sd_red[1];
        __syncthreads();

        double ugy = scar_warp_reduce_sum_f64(ui * gy_rot);
        if (lane == 0) sd_red[warp] = ugy;
        __syncthreads();
        ugy = sd_red[0] + sd_red[1];
        __syncthreads();

        /* 2. Solve M_rev = I_2 - alpha_fwd * Q^T P simultaneously for w_y and w_gy */
        double dt_d = (double)scar_dev_sanitize(dt_mix);
        double alpha_fwd = 0.5 * dt_d;
        double r00 = 1.0 - alpha_fwd * c_dot;
        double r01 =  alpha_fwd;
        double r10 = -alpha_fwd;
        double r11 = 1.0 + alpha_fwd * c_dot;
        double det = r00 * r11 - r01 * r10;
        double inv_det = (det > 1e-15) ? (1.0 / det) : 1.0;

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

        double dot_gu = scar_warp_reduce_sum_f64(gu_tot * ui);
        if (lane == 0) sd_red[warp] = dot_gu;
        __syncthreads();
        dot_gu = sd_red[0] + sd_red[1];
        __syncthreads();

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
    const uint32_t* d_N_active
) {
    if (M_act <= 0 || d_target <= 0) return 0;
    if ((d_target & 63) != 0 || ((d_cond + d_bus) & 63) != 0) return -2;

    scar_concat_cond_bus_kernel<<<M_act, 128, 0, stream>>>(
        d_h_cond, d_bus_ctx, d_scratch_cat, M_act, d_cond, d_bus, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    int rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_scratch_cat, d_mix_codes_u8, d_mix_vor, vernier_bits,
        nullptr, nullptr, nullptr, nullptr, d_signs_in,
        d_tau_gamma, host_tau, 0.0f,
        d_scratch_gen, d_gemm_rot_scratch, d_gemm_xa_scratch,
        M_act, d_target, d_cond + d_bus, 0, 0, stream, d_N_active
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
    const uint32_t* d_N_active
) {
    if (M_act <= 0 || d_target <= 0) return 0;
    int d_in = d_cond + d_bus;
    if ((d_target & 63) != 0 || (d_in & 63) != 0) return -2;

    scar_concat_cond_bus_kernel<<<M_act, 128, 0, stream>>>(
        d_h_cond, d_bus_ctx, d_out_x_cat, M_act, d_cond, d_bus, d_N_active
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    int rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_out_x_cat, d_mix_codes_u8, d_mix_vor, vernier_bits,
        nullptr, nullptr, nullptr, nullptr, d_signs_in,
        d_tau_gamma, host_tau, 0.0f,
        d_scratch_gen, d_gemm_rot_scratch, d_gemm_xa_scratch,
        M_act, d_target, d_in, 0, 0, stream, d_N_active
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
            nullptr, nullptr, nullptr, nullptr, d_signs_in,
            d_tau_gamma, host_tau, 0.0f,
            d_scratch_dx_cat, d_gemm_rot_scratch, d_gemm_xa_scratch,
            M_act, d_target, d_in, 0, 0, stream, d_N_active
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

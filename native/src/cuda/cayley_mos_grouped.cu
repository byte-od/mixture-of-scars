/*
 * native/src/cuda/cayley_mos_grouped.cu
 *
 * Phase 2 & 3 Sovereign CUDA Unrestricted-Rank Symplectic Cayley-Woodbury,
 * Fused Conjugate Lie Adjoint, Active-Row Indirect Execution, Grouped 2-Bit Radix MoS,
 * and Reversible FWHT-64 + BlockCayley Harmonic Mixers:
 *   - Unrestricted rank (r = 4, 8, 16, 20, 24, 32, 64+) via 2x2 Schur Complement (r_tile <= 24) + Strang
 *   - Fused O(1)-activation Conjugate Symplectic Lie Adjoint (M_fwd^{-T} = J M_rev^{-1} J^T + Midpoint rule)
 *   - In-generator Top-K MoS (0 invert_bank!) for E up to 1024+ in strict 2-bit ternary:
 *     GPU atomic histogram (expert_counts) + exclusive scan (expert_offsets) + radix scatter (sorted_pair_idx)
 *   - Exact Rational C^1 Riemannian tangent pullback psi'(z) = 3*tau^2*z^2 / (tau^2 + |z|^3)^2 (<grad, w> = 0, Zero-STE!)
 *   - Reversible FWHT-64 + BlockCayley harmonic mixer (MIX_W_E8, MIX_F_E8)
 */

#include "scar_cuda_common.cuh"

/* ============================================================================
 * 1. Unrestricted-Rank Symplectic Cayley-Woodbury Forward/Inverse via 2x2 Schur + Strang
 *    Wave 7A-2: r_tile <= 24 (SCAR_CAYLEY_R_TILE_MAX), packed symmetric s_vtv/s_utu,
 *    128T parallel Gauss-Jordan in pure .shared SMEM, and guarded FP32 Apply fast path.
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

/* Wave 7A-2: Cooperative 128T FP64 Gauss-Jordan solver in pure .shared SMEM (n <= 48, 0 generic ptrs,
 * deterministic 2-warp partial pivoting with smallest-row tie-break, Law-3 uniform barriers). */
struct CayleyGjSmem {
    double col_f[2 * SCAR_CAYLEY_R_TILE_MAX];
    double warp_max[4];
    int    warp_row[4];
    double inv_d;
    double min_piv;
    int    piv_row;
    int    ok;
};

SCAR_DEV double scar_dev_cayley_gj128_f64(
    int n,
    int nrhs,
    double* mat,
    double* rhs,
    double piv_floor,
    CayleyGjSmem& gj,
    int tid
) {
    static_assert(2 * SCAR_CAYLEY_R_TILE_MAX <= 64,
                  "scar_dev_cayley_gj128_f64 2-warp pivot merge requires 2*SCAR_CAYLEY_R_TILE_MAX <= 64");
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        gj.ok      = (n > 0 && n <= 2 * SCAR_CAYLEY_R_TILE_MAX && nrhs > 0) ? 1 : 0;
        gj.min_piv = 1.0e300;
    }
    __syncthreads();
    if (!gj.ok) return 0.0;

    const int nn    = n * n;
    const int n_rhs = n * nrhs;
    int loc_bad = 0;
    for (int idx = tid; idx < nn; idx += 128) {
        if (!scar_isfinite_f64(mat[idx])) loc_bad = 1;
    }
    for (int idx = tid; idx < n_rhs; idx += 128) {
        if (!scar_isfinite_f64(rhs[idx])) loc_bad = 1;
    }
    if (loc_bad) atomicExch(&gj.ok, 0);
    __syncthreads();
    if (!gj.ok) return 0.0;

    #pragma unroll 1
    for (int col = 0; col < n; ++col) {
        /* 1. Deterministic 2-warp partial pivot search over rows [col .. n-1] (n <= 48 <= 64) */
        double my_v = -1.0;
        int    my_r = n;
        if (tid >= col && tid < n) {
            double av = fabs(mat[tid * n + col]);
            if (scar_isfinite_f64(av)) {
                my_v = av;
                my_r = tid;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            double ov   = __shfl_down_sync(SCAR_FULL_WARP_MASK, my_v, off);
            int    orow = __shfl_down_sync(SCAR_FULL_WARP_MASK, my_r, off);
            if (ov > my_v || (ov == my_v && orow < my_r)) {
                my_v = ov;
                my_r = orow;
            }
        }
        if (lane == 0) {
            gj.warp_max[warp] = my_v;
            gj.warp_row[warp] = my_r;
        }
        __syncthreads();

        if (tid == 0) {
            double best_v = gj.warp_max[0];
            int    best_r = gj.warp_row[0];
            if (gj.warp_max[1] > best_v || (gj.warp_max[1] == best_v && gj.warp_row[1] < best_r)) {
                best_v = gj.warp_max[1];
                best_r = gj.warp_row[1];
            }
            if (!scar_isfinite_f64(best_v) || best_v < piv_floor || best_r < col || best_r >= n) {
                gj.ok = 0;
            } else {
                double diag  = mat[best_r * n + col];
                double inv_d = 1.0 / diag;
                if (!scar_isfinite_f64(inv_d)) {
                    gj.ok = 0;
                } else {
                    if (best_v < gj.min_piv) gj.min_piv = best_v;
                    gj.piv_row = best_r;
                    gj.inv_d   = inv_d;
                }
            }
        }
        __syncthreads();
        if (!gj.ok) return 0.0;

        /* 2. CTA-uniform parallel row swap when piv != col */
        const int piv = gj.piv_row;
        if (piv != col) {
            for (int c = col + tid; c < n; c += 128) {
                double tmp = mat[col * n + c];
                mat[col * n + c] = mat[piv * n + c];
                mat[piv * n + c] = tmp;
            }
            for (int c = tid; c < nrhs; c += 128) {
                double tmp = rhs[col * nrhs + c];
                rhs[col * nrhs + c] = rhs[piv * nrhs + c];
                rhs[piv * nrhs + c] = tmp;
            }
            __syncthreads();
        }

        /* 3. Disjoint pivot-row scaling + column snapshot gj.col_f[0..n-1] (0 WAR/RAW races!) */
        const double inv_d = gj.inv_d;
        int bad_step = 0;
        if (tid == 0) {
            mat[col * n + col] = 1.0;
        }
        for (int c = col + 1 + tid; c < n; c += 128) {
            double v = mat[col * n + c] * inv_d;
            if (!scar_isfinite_f64(v)) bad_step = 1;
            mat[col * n + c] = v;
        }
        for (int c = tid; c < nrhs; c += 128) {
            double v = rhs[col * nrhs + c] * inv_d;
            if (!scar_isfinite_f64(v)) bad_step = 1;
            rhs[col * nrhs + c] = v;
        }
        if (tid < n) {
            if (tid == col) {
                gj.col_f[tid] = 0.0;
            } else {
                gj.col_f[tid] = mat[tid * n + col];
                mat[tid * n + col] = 0.0;
            }
        }
        if (bad_step) atomicExch(&gj.ok, 0);
        __syncthreads();
        if (!gj.ok) return 0.0;

        /* 4. Parallel off-diagonal elimination on mat[:, col+1..n-1] and rhs[:, 0..nrhs-1] */
        const int rem_c   = n - (col + 1);
        const int total_m = n * rem_c;
        int bad_elim = 0;
        for (int idx = tid; idx < total_m; idx += 128) {
            int row = idx / rem_c;
            int c   = (col + 1) + (idx - row * rem_c);
            double f = gj.col_f[row];
            if (row != col && f != 0.0) {
                double v = mat[row * n + c] - f * mat[col * n + c];
                if (!scar_isfinite_f64(v)) bad_elim = 1;
                mat[row * n + c] = v;
            }
        }
        for (int idx = tid; idx < n_rhs; idx += 128) {
            int row = idx / nrhs;
            int c   = idx - row * nrhs;
            double f = gj.col_f[row];
            if (row != col && f != 0.0) {
                double v = rhs[row * nrhs + c] - f * rhs[col * nrhs + c];
                if (!scar_isfinite_f64(v)) bad_elim = 1;
                rhs[row * nrhs + c] = v;
            }
        }
        if (bad_elim) atomicExch(&gj.ok, 0);
        __syncthreads();
        if (!gj.ok) return 0.0;
    }
    return gj.min_piv;
}

/* Single-source 128T Cayley-Woodbury tile Gram + 128T 2x2 Schur/Full-GJ solve + guarded FP32/FP64 update.
 * Pure .shared SMEM (single template instantiation per IsBwd => 29.95 KiB <= 32 KiB at R=24, IsBwd=1). */
template <int IsBwd>
SCAR_DEV void scar_dev_cayley_tile_step(
    const float* u_tile,
    const float* v_tile,
    float* cur_x,
    float* cur_gx,
    float* gu_tile,
    float* gv_tile,
    int D,
    int r,
    double dt_tile,
    int tid,
    bool accum_gu
) {
    constexpr int NRHS = IsBwd ? 2 : 1;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const double alpha_fwd   = 0.5 * dt_tile;
    const double alpha_solve = IsBwd ? -alpha_fwd : alpha_fwd;

    __shared__ double s_vtu[SCAR_CAYLEY_R_TILE_MAX][SCAR_CAYLEY_R_TILE_MAX];
    __shared__ double s_vtv[SCAR_CAYLEY_R_TILE_TRI];
    __shared__ double s_utu[SCAR_CAYLEY_R_TILE_TRI];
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
    __shared__ CayleyGjSmem   gj;
    __shared__ int s_tile_fp32_ok;
    __shared__ int s_chunk_mag_mask;
    __shared__ int s_all_fp32_ok;
    __shared__ int s_solved_schur;
    __shared__ int s_schur_fin_ok;

    for (int idx = tid; idx < SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX; idx += 128) {
        int gi = idx / SCAR_CAYLEY_R_TILE_MAX;
        int gj_i = idx - gi * SCAR_CAYLEY_R_TILE_MAX;
        s_vtu[gi][gj_i] = 0.0;
    }
    for (int idx = tid; idx < SCAR_CAYLEY_R_TILE_TRI; idx += 128) {
        s_vtv[idx] = 0.0;
        s_utu[idx] = 0.0;
    }
    if (tid < SCAR_CAYLEY_R_TILE_MAX) {
        #pragma unroll
        for (int c = 0; c < NRHS; ++c) {
            s_b1[tid][c] = 0.0;
            s_b2[tid][c] = 0.0;
        }
    }
    if (tid == 0) {
        s_all_fp32_ok  = 1;
        s_solved_schur = 0;
    }
    __syncthreads();

    const int rr    = r * r;
    const int r_tri = (r * (r + 1)) >> 1;
    const int r64   = r * 64;
    float x_amax_loc  = 0.0f;
    float gx_amax_loc = 0.0f;
    float uv_amax_loc = 0.0f;

    constexpr float kGramTinyFloor = 1.0e-12f;
    #pragma unroll 1
    for (int d0 = 0; d0 < D; d0 += 64) {
        int cnt = (D - d0 >= 64) ? 64 : (D - d0);
        if (tid == 0) {
            s_tile_fp32_ok   = 1;
            s_chunk_mag_mask = 0;
        }
        __syncthreads();
        int loc_ext = 0;
        int loc_mag = 0;
        if (tid < cnt) {
            float xv = cur_x[d0 + tid];
            sm.gram.x_c[tid] = xv;
            if (!scar_isfinite_f32(xv) || fabsf(xv) > SCAR_CUDA_FP32_FAST_AMAX_F32) {
                loc_ext = 1;
            } else {
                float ax = fabsf(xv);
                x_amax_loc = fmaxf(x_amax_loc, ax);
                if (ax > 0.0f) loc_mag |= (ax < kGramTinyFloor) ? 1 : 2;
            }
            if constexpr (IsBwd != 0) {
                float gv = cur_gx[d0 + tid];
                sm.gram.g_c[tid] = gv;
                if (!scar_isfinite_f32(gv) || fabsf(gv) > SCAR_CUDA_FP32_FAST_AMAX_F32) {
                    loc_ext = 1;
                } else {
                    float ag = fabsf(gv);
                    gx_amax_loc = fmaxf(gx_amax_loc, ag);
                    if (ag > 0.0f) loc_mag |= (ag < kGramTinyFloor) ? 4 : 8;
                }
            }
        }
        for (int idx = tid; idx < r64; idx += 128) {
            int ri = idx >> 6;
            int ci = idx & 63;
            if (ci < cnt) {
                size_t off = (size_t)ri * (size_t)D + (size_t)(d0 + ci);
                float raw_u = u_tile[off];
                float raw_v = v_tile[off];
                if (!scar_isfinite_f32(raw_u) || !scar_isfinite_f32(raw_v)) {
                    loc_ext = 1;
                }
                float uv = scar_dev_clamp_finite(raw_u, -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS);
                float vv = scar_dev_clamp_finite(raw_v, -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS);
                sm.gram.u_c[ri][ci] = uv;
                sm.gram.v_c[ri][ci] = vv;
                float a_uv = fmaxf(fabsf(uv), fabsf(vv));
                uv_amax_loc = fmaxf(uv_amax_loc, a_uv);
                if (a_uv > SCAR_CUDA_FP32_FAST_AMAX_F32) loc_ext = 1;
                else if (a_uv > 0.0f) loc_mag |= (a_uv < kGramTinyFloor) ? 16 : 32;
            } else {
                sm.gram.u_c[ri][ci] = 0.0f;
                sm.gram.v_c[ri][ci] = 0.0f;
            }
        }
        if (loc_ext != 0) {
            atomicExch(&s_tile_fp32_ok, 0);
            atomicExch(&s_all_fp32_ok, 0);
        }
        if (loc_mag != 0) atomicOr(&s_chunk_mag_mask, loc_mag);
        __syncthreads();

        /* Route pure-tiny/subnormal chunks (amax in (0, 1e-12)) to exact FP64 Gram (zero FTZ underflow!) */
        const int mag_m = s_chunk_mag_mask;
        const bool chunk_tiny_only = (((mag_m & 3) == 1) || ((mag_m & 12) == 4) || ((mag_m & 48) == 16));

        /* Wave 4 & 7A-2: Equilibrated FP32 Gram fast path with automatic exact FP64 fallback */
        if (s_tile_fp32_ok != 0 && !chunk_tiny_only) {
            if (tid < r) {
                float vx = 0.0f, ux = 0.0f;
                float vg = 0.0f, ug = 0.0f;
                for (int c = 0; c < cnt; ++c) {
                    float xf = sm.gram.x_c[c];
                    float uf = sm.gram.u_c[tid][c];
                    float vf = sm.gram.v_c[tid][c];
                    vx += vf * xf;
                    ux += uf * xf;
                    if constexpr (IsBwd != 0) {
                        float gf = sm.gram.g_c[c];
                        vg += vf * gf;
                        ug += uf * gf;
                    }
                }
                s_b1[tid][0] += (double)vx;
                s_b2[tid][0] += (double)ux;
                if constexpr (IsBwd != 0) {
                    s_b1[tid][1] += (double)vg;
                    s_b2[tid][1] += (double)ug;
                }
            }
            for (int idx = tid; idx < rr; idx += 128) {
                int i = idx / r;
                int j = idx - i * r;
                float f_vu = 0.0f;
                if (j <= i) {
                    float f_vv = 0.0f, f_uu = 0.0f;
                    for (int c = 0; c < cnt; ++c) {
                        float vi_c = sm.gram.v_c[i][c];
                        float ui_c = sm.gram.u_c[i][c];
                        float vj_c = sm.gram.v_c[j][c];
                        float uj_c = sm.gram.u_c[j][c];
                        f_vu += vi_c * uj_c;
                        f_vv += vi_c * vj_c;
                        f_uu += ui_c * uj_c;
                    }
                    uint32_t tri = scar_core_tri_sym_idx((uint32_t)i, (uint32_t)j);
                    s_vtu[i][j] += (double)f_vu;
                    s_vtv[tri]  += (double)f_vv;
                    s_utu[tri]  += (double)f_uu;
                } else {
                    for (int c = 0; c < cnt; ++c) {
                        f_vu += sm.gram.v_c[i][c] * sm.gram.u_c[j][c];
                    }
                    s_vtu[i][j] += (double)f_vu;
                }
            }
        } else {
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
                    uint32_t tri = scar_core_tri_sym_idx((uint32_t)i, (uint32_t)j);
                    s_vtu[i][j] += d_vu;
                    s_vtv[tri]  += d_vv;
                    s_utu[tri]  += d_uu;
                } else {
                    for (int c = 0; c < cnt; ++c) {
                        d_vu += (double)sm.gram.v_c[i][c] * (double)sm.gram.u_c[j][c];
                    }
                    s_vtu[i][j] += d_vu;
                }
            }
        }
        __syncthreads();
    }

    /* Parallel 128T Gram amax + finiteness check (reusing canonical scar_dev_coop128_reduce_amax_f64) */
    double loc_gram_amax = 0.0;
    int loc_gram_bad = 0;
    for (int idx = tid; idx < rr; idx += 128) {
        int i = idx / r;
        int j = idx - i * r;
        double v = s_vtu[i][j];
        if (!scar_isfinite_f64(v)) loc_gram_bad = 1;
        else loc_gram_amax = fmax(loc_gram_amax, fabs(v));
    }
    for (int idx = tid; idx < r_tri; idx += 128) {
        double v1 = s_vtv[idx];
        double v2 = s_utu[idx];
        if (!scar_isfinite_f64(v1) || !scar_isfinite_f64(v2)) loc_gram_bad = 1;
        else {
            loc_gram_amax = fmax(loc_gram_amax, fabs(v1));
            loc_gram_amax = fmax(loc_gram_amax, fabs(v2));
        }
    }
    if (loc_gram_bad) atomicExch(&s_all_fp32_ok, 0);
    double gram_amax    = scar_dev_coop128_reduce_amax_f64(loc_gram_amax, warp, lane);
    float  x_amax_tile  = scar_dev_coop128_reduce_amax_f32(x_amax_loc, warp, lane);
    float  gx_amax_tile = (IsBwd != 0) ? scar_dev_coop128_reduce_amax_f32(gx_amax_loc, warp, lane) : 0.0f;
    float  uv_amax_tile = scar_dev_coop128_reduce_amax_f32(uv_amax_loc, warp, lane);

    /* Wave 7A-2: Cooperative 128T 2x2 Schur complement solve (with automatic 2r x 2r fallback) */
    const int nrhs1 = r + NRHS;
    if (scar_isfinite_f64(alpha_solve) && fabs(alpha_solve) * gram_amax <= SCAR_CAYLEY_SCHUR_MAX_SCALE_F64) {
        for (int idx = tid; idx < rr; idx += 128) {
            int i = idx / r;
            int j = idx - i * r;
            uint32_t tri = scar_core_tri_sym_idx((uint32_t)i, (uint32_t)j);
            sm.s.A_mat[idx]            = ((i == j) ? 1.0 : 0.0) + alpha_solve * s_vtu[i][j];
            sm.s.aug[i * nrhs1 + j]    = -alpha_solve * s_vtv[tri];
        }
        if (tid < r) {
            #pragma unroll
            for (int c = 0; c < NRHS; ++c) {
                sm.s.aug[tid * nrhs1 + r + c] = s_b1[tid][c];
            }
        }
        __syncthreads();

        double piv_a = scar_dev_cayley_gj128_f64(r, nrhs1, sm.s.A_mat, sm.s.aug, SCAR_CAYLEY_SCHUR_PIV_A_F64, gj, tid);
        if (piv_a > SCAR_CAYLEY_SCHUR_PIV_A_F64) {
            /* Parallel 128T Schur complement S = D2 - C2 * W_B and rhs2 = b2 - C2 * w1 */
            for (int idx = tid; idx < rr; idx += 128) {
                int i = idx / r;
                int j = idx - i * r;
                double d2_ij = ((i == j) ? 1.0 : 0.0) - alpha_solve * s_vtu[j][i];
                double c2_wb = 0.0;
                for (int k = 0; k < r; ++k) {
                    c2_wb += (alpha_solve * s_utu[scar_core_tri_sym_idx((uint32_t)i, (uint32_t)k)]) * sm.s.aug[k * nrhs1 + j];
                }
                sm.s.S_mat[idx] = d2_ij - c2_wb;
            }
            if (tid < r) {
                #pragma unroll
                for (int c = 0; c < NRHS; ++c) {
                    double c2_w = 0.0;
                    for (int k = 0; k < r; ++k) {
                        c2_w += (alpha_solve * s_utu[scar_core_tri_sym_idx((uint32_t)tid, (uint32_t)k)]) * sm.s.aug[k * nrhs1 + r + c];
                    }
                    sm.s.rhs2[tid * NRHS + c] = s_b2[tid][c] - c2_w;
                }
            }
            __syncthreads();

            double piv_s = scar_dev_cayley_gj128_f64(r, NRHS, sm.s.S_mat, sm.s.rhs2, SCAR_CAYLEY_SCHUR_PIV_S_F64, gj, tid);
            if (piv_s > SCAR_CAYLEY_SCHUR_PIV_S_F64) {
                if (tid == 0) s_schur_fin_ok = 1;
                if (tid < r) {
                    #pragma unroll
                    for (int c = 0; c < NRHS; ++c) s_w2[tid][c] = sm.s.rhs2[tid * NRHS + c];
                }
                __syncthreads();
                int loc_w_nf = 0;
                if (tid < r) {
                    #pragma unroll
                    for (int c = 0; c < NRHS; ++c) {
                        double wb = 0.0;
                        for (int j = 0; j < r; ++j) wb += sm.s.aug[tid * nrhs1 + j] * s_w2[j][c];
                        double w1v = sm.s.aug[tid * nrhs1 + r + c] - wb;
                        s_w1[tid][c] = w1v;
                        if (!scar_isfinite_f64(w1v) || !scar_isfinite_f64(s_w2[tid][c])) loc_w_nf = 1;
                    }
                }
                if (loc_w_nf) atomicExch(&s_schur_fin_ok, 0);
                __syncthreads();
                if (tid == 0 && s_schur_fin_ok != 0) s_solved_schur = 1;
                __syncthreads();
            }
        }
    }

    if (s_solved_schur == 0) {
        /* Explicit barrier before switching union CayleyTileSmem sm.s -> sm.f */
        __syncthreads();
        const int n2 = 2 * r;
        for (int idx = tid; idx < rr; idx += 128) {
            int i = idx / r;
            int j = idx - i * r;
            uint32_t tri = scar_core_tri_sym_idx((uint32_t)i, (uint32_t)j);
            sm.f.M_full[i * n2 + j]             = ((i == j) ? 1.0 : 0.0) + alpha_solve * s_vtu[i][j];
            sm.f.M_full[i * n2 + (r + j)]       = -alpha_solve * s_vtv[tri];
            sm.f.M_full[(r + i) * n2 + j]       =  alpha_solve * s_utu[tri];
            sm.f.M_full[(r + i) * n2 + (r + j)] = ((i == j) ? 1.0 : 0.0) - alpha_solve * s_vtu[j][i];
        }
        if (tid < r) {
            #pragma unroll
            for (int c = 0; c < NRHS; ++c) {
                sm.f.rhs_full[tid * NRHS + c]       = s_b1[tid][c];
                sm.f.rhs_full[(r + tid) * NRHS + c] = s_b2[tid][c];
            }
        }
        __syncthreads();

        double piv_f = scar_dev_cayley_gj128_f64(n2, NRHS, sm.f.M_full, sm.f.rhs_full, SCAR_CAYLEY_GJ_PIV_F64, gj, tid);
        if (piv_f >= SCAR_CAYLEY_GJ_PIV_F64) {
            if (tid < r) {
                #pragma unroll
                for (int c = 0; c < NRHS; ++c) {
                    s_w1[tid][c] = sm.f.rhs_full[tid * NRHS + c];
                    s_w2[tid][c] = sm.f.rhs_full[(r + tid) * NRHS + c];
                }
            }
        } else {
            if (tid < r) {
                #pragma unroll
                for (int c = 0; c < NRHS; ++c) {
                    s_w1[tid][c] = 0.0;
                    s_w2[tid][c] = 0.0;
                }
            }
        }
        __syncthreads();
    }

    /* Post-solve guarded FP32 Apply qualification (whole-tile range + solution conditioning + FTZ floor) */
    double loc_wy_amax = 0.0;
    double loc_wg_amax = 0.0;
    int loc_w_bad = 0;
    if (tid < r) {
        double a10 = s_w1[tid][0], a20 = s_w2[tid][0];
        if (!scar_isfinite_f64(a10) || !scar_isfinite_f64(a20)) loc_w_bad = 1;
        else loc_wy_amax = fmax(fabs(a10), fabs(a20));
        if constexpr (IsBwd != 0) {
            double a11 = s_w1[tid][1], a21 = s_w2[tid][1];
            if (!scar_isfinite_f64(a11) || !scar_isfinite_f64(a21)) loc_w_bad = 1;
            else loc_wg_amax = fmax(fabs(a11), fabs(a21));
        }
    }
    if (loc_w_bad) atomicExch(&s_all_fp32_ok, 0);
    double wy_amax = scar_dev_coop128_reduce_amax_f64(loc_wy_amax, warp, lane);
    double wg_amax = (IsBwd != 0) ? scar_dev_coop128_reduce_amax_f64(loc_wg_amax, warp, lane) : 0.0;

    constexpr float  kApplyAmaxF = 1.0e4f;
    constexpr double kApplyAmaxD = 1.0e4;
    constexpr double kApplyAminD = (double)SCAR_CUDA_FP32_FAST_AMIN_F32;
    auto range_f32_ok = [](float v) -> bool {
        return (v == 0.0f) || (v >= SCAR_CUDA_FP32_FAST_AMIN_F32 && v <= kApplyAmaxF);
    };
    auto sol_f32_ok = [](double w_amax, float ref_amax) -> bool {
        return (w_amax <= kApplyAmaxD) &&
               (w_amax == 0.0 || w_amax >= kApplyAminD) &&
               (w_amax <= 64.0 * (double)ref_amax + 1.0e-12);
    };

    bool apply_fp32 = (s_all_fp32_ok != 0) &&
                      (s_solved_schur != 0) &&
                      (uv_amax_tile <= kApplyAmaxF) &&
                      (gram_amax <= 1.0e3) &&
                      scar_isfinite_f64(dt_tile) &&
                      (dt_tile == 0.0 || (fabs(dt_tile) >= kApplyAminD && fabs(dt_tile) <= 4.0)) &&
                      (fabs(alpha_solve) * gram_amax <= (double)SCAR_CAYLEY_SCHUR_MAX_SCALE_F32) &&
                      range_f32_ok(x_amax_tile) &&
                      sol_f32_ok(wy_amax, x_amax_tile);
    if constexpr (IsBwd != 0) {
        apply_fp32 = apply_fp32 &&
                     range_f32_ok(gx_amax_tile) &&
                     sol_f32_ok(wg_amax, gx_amax_tile);
    }

    if (apply_fp32) {
        const float dt_f = (float)dt_tile;
        const float af_f = (float)alpha_fwd;
        if constexpr (IsBwd == 0) {
            for (int d = tid; d < D; d += 128) {
                float pz = 0.0f;
                for (int i = 0; i < r; ++i) {
                    size_t off = (size_t)i * (size_t)D + (size_t)d;
                    pz += u_tile[off] * (float)s_w1[i][0] - v_tile[off] * (float)s_w2[i][0];
                }
                cur_x[d] = cur_x[d] - dt_f * pz;
            }
        } else {
            for (int d = tid; d < D; d += 128) {
                float yf  = cur_x[d];
                float gyf = cur_gx[d];
                float p_wy = 0.0f, p_wg = 0.0f;
                for (int i = 0; i < r; ++i) {
                    size_t off = (size_t)i * (size_t)D + (size_t)d;
                    float uf = u_tile[off];
                    float vf = v_tile[off];
                    p_wy += uf * (float)s_w1[i][0] - vf * (float)s_w2[i][0];
                    p_wg += uf * (float)s_w1[i][1] - vf * (float)s_w2[i][1];
                }
                float mf   = yf  + af_f * p_wy;
                float lamf = gyf + af_f * p_wg;
                cur_x[d]  = scar_dev_sanitize(yf  + dt_f * p_wy);
                cur_gx[d] = scar_dev_sanitize(gyf + dt_f * p_wg);
                if (gu_tile && gv_tile) {
                    for (int i = 0; i < r; ++i) {
                        float gu_id = -dt_f * ((float)s_w1[i][0] * lamf - (float)s_w1[i][1] * mf);
                        float gv_id =  dt_f * ((float)s_w2[i][0] * lamf - (float)s_w2[i][1] * mf);
                        size_t off = (size_t)i * (size_t)D + (size_t)d;
                        if (accum_gu) {
                            gu_tile[off] = scar_dev_sanitize(gu_tile[off] + gu_id);
                            gv_tile[off] = scar_dev_sanitize(gv_tile[off] + gv_id);
                        } else {
                            gu_tile[off] = scar_dev_sanitize(gu_id);
                            gv_tile[off] = scar_dev_sanitize(gv_id);
                        }
                    }
                }
            }
        }
    } else {
        if constexpr (IsBwd == 0) {
            for (int d = tid; d < D; d += 128) {
                double pz = 0.0;
                for (int i = 0; i < r; ++i) {
                    pz += (double)scar_dev_clamp_finite(u_tile[(size_t)i * (size_t)D + (size_t)d], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS) * s_w1[i][0] -
                          (double)scar_dev_clamp_finite(v_tile[(size_t)i * (size_t)D + (size_t)d], -SCAR_CAYLEY_UV_CLAMP_ABS, SCAR_CAYLEY_UV_CLAMP_ABS) * s_w2[i][0];
                }
                cur_x[d] = scar_dev_clamp_f64_to_f32((double)cur_x[d] - dt_tile * pz);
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
                        size_t off = (size_t)i * (size_t)D + (size_t)d;
                        if (accum_gu) {
                            gu_tile[off] = scar_dev_sanitize((float)((double)gu_tile[off] + gu_id));
                            gv_tile[off] = scar_dev_sanitize((float)((double)gv_tile[off] + gv_id));
                        } else {
                            gu_tile[off] = scar_dev_sanitize((float)gu_id);
                            gv_tile[off] = scar_dev_sanitize((float)gv_id);
                        }
                    }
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

    const int r_tile_max   = SCAR_CAYLEY_R_TILE_MAX;
    const int num_tiles    = (int)(((uint64_t)(unsigned)r_eff + (uint64_t)(unsigned)(r_tile_max - 1)) / (uint64_t)(unsigned)r_tile_max);
    const int num_substeps = scar_core_cayley_strang_num_substeps(num_tiles, dt);

    const float* u_base = d_u + (size_t)n * (size_t)r_tot * (size_t)D;
    const float* v_base = d_v + (size_t)n * (size_t)r_tot * (size_t)D;

    #pragma unroll 1
    for (int step = 0; step < num_substeps; ++step) {
        int t_idx = 0;
        float dt_sub = dt;
        scar_core_cayley_strang_substep(num_tiles, step, reverse_strang, dt, &t_idx, &dt_sub);
        int r0 = t_idx * r_tile_max;
        int r = (r_eff - r0 >= r_tile_max) ? r_tile_max : (r_eff - r0);
        scar_dev_cayley_tile_step<0>(
            u_base + (size_t)r0 * (size_t)D,
            v_base + (size_t)r0 * (size_t)D,
            y_cur, nullptr, nullptr, nullptr,
            D, r, (double)dt_sub, tid, false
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
    float dt,
    const uint32_t* __restrict__ d_N_active
) {
    int n = (int)blockIdx.x;
    if (n >= N || (d_N_active != nullptr && (uint32_t)n >= d_N_active[0]) ||
        D <= 0 || D > INT32_MAX - 128 || r_tot > INT32_MAX - SCAR_CAYLEY_R_TILE_MAX) return;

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

    const int r_tile_max   = SCAR_CAYLEY_R_TILE_MAX;
    const int num_tiles    = (int)(((uint64_t)(unsigned)r_eff + (uint64_t)(unsigned)(r_tile_max - 1)) / (uint64_t)(unsigned)r_tile_max);
    const int num_substeps = scar_core_cayley_strang_num_substeps(num_tiles, dt);

    const float* u_base = d_u + (size_t)n * (size_t)r_tot * (size_t)D;
    const float* v_base = d_v + (size_t)n * (size_t)r_tot * (size_t)D;
    float* gu_base = d_grad_u_out ? (d_grad_u_out + (size_t)n * (size_t)r_tot * (size_t)D) : nullptr;
    float* gv_base = d_grad_v_out ? (d_grad_v_out + (size_t)n * (size_t)r_tot * (size_t)D) : nullptr;

    /* Wave 7A-2: Single undivided tile (num_substeps == 1, r_eff <= 24) overwrites [0..r_eff*D) directly
     * and only zeroes inactive tail [r_eff*D..r_tot*D); multi-tile Strang zeroes [0..r_tot*D) and uses +=. */
    if (num_substeps == 1) {
        if (gu_base && gv_base && r_tot > r_eff) {
            size_t tail_off = (size_t)r_eff * (size_t)D;
            size_t tot_rd   = (size_t)r_tot * (size_t)D;
            for (size_t idx = tail_off + (size_t)tid; idx < tot_rd; idx += 128ULL) {
                gu_base[idx] = 0.0f;
                gv_base[idx] = 0.0f;
            }
            __syncthreads();
        }
        scar_dev_cayley_tile_step<1>(
            u_base, v_base,
            cur_x, cur_gx,
            gu_base, gv_base,
            D, r_eff, (double)dt, tid, false
        );
    } else {
        if (gu_base && gv_base && r_tot > 0) {
            size_t tot_rd = (size_t)r_tot * (size_t)D;
            for (size_t idx = (size_t)tid; idx < tot_rd; idx += 128ULL) {
                gu_base[idx] = 0.0f;
                gv_base[idx] = 0.0f;
            }
            __syncthreads();
        }
        #pragma unroll 1
        for (int step = 0; step < num_substeps; ++step) {
            int t_idx = 0;
            float dt_sub = dt;
            scar_core_cayley_strang_substep(num_tiles, step, 1, dt, &t_idx, &dt_sub);
            int r0 = t_idx * r_tile_max;
            int r  = (r_eff - r0 >= r_tile_max) ? r_tile_max : (r_eff - r0);
            scar_dev_cayley_tile_step<1>(
                u_base + (size_t)r0 * (size_t)D,
                v_base + (size_t)r0 * (size_t)D,
                cur_x, cur_gx,
                gu_base ? (gu_base + (size_t)r0 * (size_t)D) : nullptr,
                gv_base ? (gv_base + (size_t)r0 * (size_t)D) : nullptr,
                D, r, (double)dt_sub, tid, true
            );
        }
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
    int rm,
    const uint32_t* d_N_active
) {
    if (N <= 0 || D <= 0) return 0;
    if (D > INT32_MAX - 128 || r_tot > INT32_MAX - SCAR_CAYLEY_R_TILE_MAX) return -2;
    scar_cayley_adjoint_halfstep_kernel<<<N, 128, 0, stream>>>(
        d_y_cur, d_u, d_v, d_topk_gates, d_grad_y,
        d_x_prev_out, d_grad_x_out, d_grad_u_out, d_grad_v_out,
        N, D, r_tot, rb, K, rm, dt, d_N_active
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
    const uint32_t* __restrict__ d_N_active,
    int dual_cone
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
    const bool use_dc = (dual_cone != 0 && (d_cond & 63) == 0);

    __shared__ float s_hc[512];     /* 512-channel SMEM tile (2 KiB SMEM, supports arbitrary d_cond) */
    __shared__ float s_hc_mix[512]; /* Wave 6A (V2.4): Block-64 R_mix(h_u) tile (2 KiB SMEM) */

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

    /* Coalesced 4-warp fast path when E <= 32 (all 128 threads active, 100% coalesced d_mos_poles reads;
     * uses FP32 in normal range with warp-uniform __all_sync guard and exact FP64 extreme fallback!) */
    if (E <= 32) {
        __shared__ float s_e_eff[32];
        if (tid < 32) s_e_eff[tid] = -1.0f;
        __syncthreads();
        const double amax_hi_d = (double)SCAR_SAT_FP32_AMAX_FALLBACK_F32;
        const double amax_lo_d = 1.0 / amax_hi_d;
        const float  amax_lo_f = 1.0f / SCAR_SAT_FP32_AMAX_FALLBACK_F32;
        bool hc_normal = (inv_hc <= amax_hi_d && inv_hc >= amax_lo_d);
        float inv_hc_f = hc_normal ? (float)inv_hc : 0.0f;
        #pragma unroll 1
        for (int e = warp; e < E; e += 4) {
            const float* p_row = d_mos_poles + (size_t)e * (size_t)d_cond;
            double dot_t  = 0.0;
            double dot1_t = 0.0;
            double psq_t  = 0.0;
            bool fp32_ok = false;
            if (hc_normal) {
                float dot_f  = 0.0f;
                float dot1_f = 0.0f;
                float psq_f  = 0.0f;
                float pamax  = 0.0f;
                if (use_dc) {
                    for (int b64 = 0; b64 < d_cond; b64 += 64) {
                        int c0 = b64 + (lane << 1);
                        float hv0 = scar_dev_sanitize(hc_raw[c0])     * inv_hc_f;
                        float hv1 = scar_dev_sanitize(hc_raw[c0 + 1]) * inv_hc_f;
                        float pv0 = scar_dev_sanitize(p_row[c0]);
                        float pv1 = scar_dev_sanitize(p_row[c0 + 1]);
                        pamax = fmaxf(pamax, fmaxf(fabsf(pv0), fabsf(pv1)));
                        dot_f += hv0 * pv0 + hv1 * pv1;
                        psq_f += pv0 * pv0 + pv1 * pv1;
                        float rv0 = hv0, rv1 = hv1;
                        scar_dev_warp32_rmix64_f32(rv0, rv1, lane);
                        dot1_f += rv0 * pv0 + rv1 * pv1;
                    }
                } else {
                    for (int c = lane; c < d_cond; c += 32) {
                        float hv = scar_dev_sanitize(hc_raw[c]) * inv_hc_f;
                        float pv = scar_dev_sanitize(p_row[c]);
                        pamax = fmaxf(pamax, fabsf(pv));
                        dot_f += hv * pv;
                        psq_f += pv * pv;
                    }
                }
                float pmax_w = scar_warp_reduce_max(pamax);
                int all_fin = __all_sync(
                    SCAR_FULL_WARP_MASK,
                    (scar_isfinite_f32(dot_f) && scar_isfinite_f32(dot1_f) && scar_isfinite_f32(psq_f)) ? 1 : 0
                );
                if (all_fin && pmax_w <= SCAR_SAT_FP32_AMAX_FALLBACK_F32 && pmax_w >= amax_lo_f) {
                    dot_t  = scar_warp_reduce_sum_f64((double)dot_f);
                    dot1_t = use_dc ? scar_warp_reduce_sum_f64((double)dot1_f) : 0.0;
                    psq_t  = scar_warp_reduce_sum_f64((double)psq_f);
                    fp32_ok = true;
                }
            }
            if (!fp32_ok) {
                double dot_d = 0.0, dot1_d = 0.0, psq_d = 0.0;
                if (use_dc) {
                    for (int b64 = 0; b64 < d_cond; b64 += 64) {
                        int c0 = b64 + (lane << 1);
                        double hv0 = (double)scar_dev_sanitize(hc_raw[c0])     * inv_hc;
                        double hv1 = (double)scar_dev_sanitize(hc_raw[c0 + 1]) * inv_hc;
                        double pv0 = (double)scar_dev_sanitize(p_row[c0]);
                        double pv1 = (double)scar_dev_sanitize(p_row[c0 + 1]);
                        dot_d += hv0 * pv0 + hv1 * pv1;
                        psq_d += pv0 * pv0 + pv1 * pv1;
                        double rv0 = hv0, rv1 = hv1;
                        scar_dev_warp32_rmix64_f64(rv0, rv1, lane);
                        dot1_d += rv0 * pv0 + rv1 * pv1;
                    }
                } else {
                    for (int c = lane; c < d_cond; c += 32) {
                        double hv = (double)scar_dev_sanitize(hc_raw[c]) * inv_hc;
                        double pv = (double)scar_dev_sanitize(p_row[c]);
                        dot_d += hv * pv;
                        psq_d += pv * pv;
                    }
                }
                dot_t  = scar_warp_reduce_sum_f64(dot_d);
                dot1_t = use_dc ? scar_warp_reduce_sum_f64(dot1_d) : 0.0;
                psq_t  = scar_warp_reduce_sum_f64(psq_d);
            }
            if (lane == 0) {
                float cos_sim = scar_dev_safe_cos_from_dots_f64(dot_t, psq_t);
                float eff = use_dc
                    ? scar_core_mos_dual_cone_gate(
                          cos_sim, scar_dev_safe_cos_from_dots_f64(dot1_t, psq_t),
                          d_mos_kg[e], d_mos_kg[(size_t)E + (size_t)e]
                      )
                    : scar_core_mos_effective_gate(cos_sim, d_mos_kg[e], d_mos_kg[(size_t)E + (size_t)e]);
                if (eff > 0.0f) s_e_eff[e] = eff;
            }
        }
        __syncthreads();
        if (tid < E) {
            float eff = s_e_eff[tid];
            if (eff > 0.0f) {
                best_eff[0] = eff;
                best_g[0]   = eff;
                best_e[0]   = tid;
            }
        }
    } else {
        /* 128-expert outer / 512-channel inner SMEM tiling: zero d_cond ceiling for large E > 32 */
        #pragma unroll 1
        for (int e0 = 0; e0 < E; e0 += 128) {
            int e = e0 + tid;
            const float* p_row = (e < E) ? (d_mos_poles + (size_t)e * (size_t)d_cond) : nullptr;
            double dot  = 0.0;
            double dot1 = 0.0;
            double p_sq = 0.0;
            #pragma unroll 1
            for (int c0 = 0; c0 < d_cond; c0 += 512) {
                int c_lim = (c0 + 512 <= d_cond) ? 512 : (d_cond - c0);
                for (int k = tid; k < c_lim; k += 128) {
                    s_hc[k] = (float)((double)scar_dev_sanitize(hc_raw[c0 + k]) * inv_hc);
                }
                __syncthreads();
                if (use_dc) {
                    int n_blk = c_lim >> 6;
                    for (int b = warp; b < n_blk; b += 4) {
                        int base = b << 6;
                        float v0 = s_hc[base + (lane << 1)];
                        float v1 = s_hc[base + (lane << 1) + 1];
                        scar_dev_warp32_rmix64_f32(v0, v1, lane);
                        s_hc_mix[base + (lane << 1)]     = v0;
                        s_hc_mix[base + (lane << 1) + 1] = v1;
                    }
                    __syncthreads();
                }
                if (p_row) {
                    const float* p_chunk = p_row + c0;
                    if (use_dc) {
                        for (int k = 0; k < c_lim; ++k) {
                            double pv = (double)scar_dev_sanitize(p_chunk[k]);
                            dot  += (double)s_hc[k]     * pv;
                            dot1 += (double)s_hc_mix[k] * pv;
                            p_sq += pv * pv;
                        }
                    } else {
                        for (int k = 0; k < c_lim; ++k) {
                            double pv = (double)scar_dev_sanitize(p_chunk[k]);
                            dot += (double)s_hc[k] * pv;
                            p_sq += pv * pv;
                        }
                    }
                }
                __syncthreads();
            }
            if (e >= E) continue;
            float cos_sim = scar_dev_safe_cos_from_dots_f64(dot, p_sq);
            float eff = use_dc
                ? scar_core_mos_dual_cone_gate(
                      cos_sim, scar_dev_safe_cos_from_dots_f64(dot1, p_sq),
                      d_mos_kg[e], d_mos_kg[(size_t)E + (size_t)e]
                  )
                : scar_core_mos_effective_gate(cos_sim, d_mos_kg[e], d_mos_kg[(size_t)E + (size_t)e]);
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

SCAR_DEV void scar_dev_mos_eval_chunk_norms_128(
    const uint8_t* u_e,
    const uint8_t* b_e,
    const float* d_c1_u,
    const float* d_c1_a,
    const float* d_c1_b,
    size_t er_base,
    int r0,
    int r_chunk,
    int d_target,
    int d_in,
    int dt_q,
    float inv_sig_t,
    float c1_tau,
    double s_inv_wn_u[32],
    double s_inv_wn_a[32],
    double s_inv_wn_b[32],
    double s_inv_un[32],
    double s_inv_bn[32],
    int tid,
    int warp,
    int lane
) {
    #pragma unroll 1
    for (int rr = 0; rr < r_chunk; ++rr) {
        size_t r_abs = (size_t)(r0 + rr);
        size_t er = er_base + r_abs;
        const uint8_t* u_r = u_e + r_abs * (size_t)dt_q;
        const uint8_t* b_r = b_e + r_abs * (size_t)dt_q;
        const float* cu_r = d_c1_u ? (d_c1_u + er * (size_t)d_target) : nullptr;
        const float* ca_r = d_c1_a ? (d_c1_a + er * (size_t)d_in)     : nullptr;
        const float* cb_r = d_c1_b ? (d_c1_b + er * (size_t)d_target) : nullptr;
        double inv_wn_u = 1.0, inv_wn_a = 1.0, inv_wn_b = 1.0, inv_un = 0.0, inv_bn = 0.0;
        scar_dev_mos_eval_row_norms_128(
            u_r, b_r, cu_r, ca_r, cb_r, d_target, d_in, inv_sig_t, c1_tau, tid, warp, lane,
            &inv_wn_u, &inv_wn_a, &inv_wn_b, &inv_un, &inv_bn
        );
        if (tid == 0) {
            s_inv_wn_u[rr] = inv_wn_u;
            s_inv_wn_a[rr] = inv_wn_a;
            s_inv_wn_b[rr] = inv_wn_b;
            s_inv_un[rr]   = inv_un;
            s_inv_bn[rr]   = inv_bn;
        }
    }
    __syncthreads();
}

SCAR_DEV void scar_dev_mos_load_chunk_meta_128(
    const int32_t* d_sorted_pair_idx,
    const float* d_topk_gates,
    const uint32_t* d_N_active,
    int off0,
    size_t idx0,
    int cnt_chunk,
    int M_act,
    int K,
    int32_t s_m[32],
    int32_t s_kslot[32],
    float s_rt_g[32],
    int tid
) {
    if (tid < 32) {
        int m_val = -1;
        int ks_val = 0;
        float rtg_val = 0.0f;
        if (tid < cnt_chunk) {
            int mk = d_sorted_pair_idx[(size_t)off0 + idx0 + (size_t)tid];
            if (mk >= 0) {
                int m = mk / K;
                int k_slot = mk - m * K;
                if (m >= 0 && m < M_act && k_slot >= 0 && k_slot < K &&
                    (d_N_active == nullptr || (uint32_t)m < d_N_active[0])) {
                    float g = scar_dev_sanitize(d_topk_gates[mk]);
                    if (g > 0.0f) {
                        m_val = m;
                        ks_val = k_slot;
                        rtg_val = sqrtf(g);
                    }
                }
            }
        }
        s_m[tid] = m_val;
        s_kslot[tid] = ks_val;
        s_rt_g[tid] = rtg_val;
    }
    __syncthreads();
}

SCAR_DEV void scar_dev_mos_stage_ub_tile_128(
    const uint8_t* u_e,
    const uint8_t* b_e,
    const float* d_c1_u,
    const float* d_c1_b,
    const double s_inv_wn_u[32],
    const double s_inv_wn_b[32],
    const double s_inv_un[32],
    const double s_inv_bn[32],
    size_t er_base,
    int r0,
    int r_chunk,
    int d0,
    int d_target,
    int dt_q,
    float inv_sig_t,
    float c1_tau,
    float dst_u_unit[32][65],
    float dst_b_unit[32][65],
    int tid
) {
    int total_rc = r_chunk * 64;
    #pragma unroll 1
    for (int idx = tid; idx < total_rc; idx += 128) {
        int rr = idx >> 6;
        int ld = idx & 63;
        int d = d0 + ld;
        float uu = 0.0f, bu = 0.0f;
        if (d < d_target) {
            size_t r_abs = (size_t)(r0 + rr);
            size_t er = er_base + r_abs;
            const uint8_t* u_r = u_e + r_abs * (size_t)dt_q;
            const uint8_t* b_r = b_e + r_abs * (size_t)dt_q;
            const float* cu_r = d_c1_u ? (d_c1_u + er * (size_t)d_target) : nullptr;
            const float* cb_r = d_c1_b ? (d_c1_b + er * (size_t)d_target) : nullptr;
            float uv = scar_dev_eval_mos_elem(u_r, cu_r, s_inv_wn_u[rr], inv_sig_t, c1_tau, d);
            float bv = scar_dev_eval_mos_elem(b_r, cb_r, s_inv_wn_b[rr], inv_sig_t, c1_tau, d);
            uu = scar_dev_clamp_f64_to_f32((double)uv * s_inv_un[rr]);
            bu = scar_dev_clamp_f64_to_f32((double)bv * s_inv_bn[rr]);
        }
        dst_u_unit[rr][ld] = uu;
        dst_b_unit[rr][ld] = bu;
    }
    __syncthreads();
}

/* Single-source Tensor Core Dekker-WMMA projection s_j[32, r_chunk] = X_chunk[32, d_in] @ A_e[r_chunk, d_in]^T * rsqrt(d_in).
 * Shared by both MoS forward and MoS backward (BExactHalf=true for 2-bit ternary {-1,0,+1}, false for continuous C^1). */
template <bool HasC1A>
SCAR_DEV void scar_dev_mos_wmma_proj_a_32x32(
    ScarDekkerWmmaSmem32x32K64& wm,
    const float* d_h_cond,
    const float* d_bus_ctx,
    const uint8_t* a_e,
    const float* d_c1_a,
    const int32_t s_m[32],
    const double s_inv_wn_a[32],
    size_t er_base,
    int r0,
    int r_chunk,
    int d_cond,
    int d_bus,
    int d_in,
    int di_q,
    float inv_sig_i,
    float c1_tau,
    float inv_sqrt_ab,
    float s_sj_out[32][33],
    int tid
) {
    ScarDekkerWmmaAcc32x32 acc;
    scar_dev_dekker_wmma_acc32x32_init(wm, acc, tid);

    #pragma unroll 1
    for (int k0 = 0; k0 < d_in; k0 += 64) {
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 128;
            int row = idx >> 6;
            int lk  = idx & 63;
            int c   = k0 + lk;

            float xv = 0.0f;
            int m = s_m[row];
            if (m >= 0 && c < d_in) {
                xv = (c < d_cond)
                     ? scar_dev_sanitize(d_h_cond[(size_t)m * (size_t)d_cond + (size_t)c])
                     : scar_dev_sanitize(d_bus_ctx[(size_t)m * (size_t)d_bus + (size_t)(c - d_cond)]);
            }
            wm.a.f_stage[row][lk] = xv;

            float av = 0.0f;
            if (row < r_chunk && c < d_in) {
                size_t r_abs = (size_t)(r0 + row);
                if constexpr (HasC1A) {
                    const float* ca_r = d_c1_a + (er_base + r_abs) * (size_t)d_in;
                    av = scar_dev_eval_mos_elem(a_e + r_abs * (size_t)di_q, ca_r, s_inv_wn_a[row], inv_sig_i, c1_tau, c);
                } else {
                    av = scar_unpack_ternary_elem(a_e + r_abs * (size_t)di_q, (size_t)c);
                }
            }
            if constexpr (HasC1A) {
                wm.b.f_stage[row][lk] = av;
            } else {
                wm.b.h.hi[row][lk] = __half_as_ushort(__float2half_rn(av));
            }
        }
        scar_dev_dekker_wmma_step_32x32_k64_persist<!HasC1A, false>(wm, acc, tid);
    }
    scar_dev_dekker_wmma_acc32x32_finalize(wm, acc, tid);

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 5;
        int cn = idx & 31;
        float sj = 0.0f;
        if (cn < r_chunk && s_m[rm] >= 0) {
            sj = scar_dev_clamp_f64_to_f32(acc.acc8[u] * (double)inv_sqrt_ab);
        }
        s_sj_out[rm][cn] = sj;
    }
    __syncthreads();
}

/*
 * Pass 4: Persistent Grouped 2-Bit Ternary MoS WMMA GEMM!
 * ONLY experts with d_expert_counts[e] > 0 execute; inactive experts exit on line 1 with 0 memory reads!
 * Uses persistent 32x32x64 Dekker-WMMA for X @ A_e^T and 64-col SMEM staging of u_unit/b_unit (28.5 KiB SMEM).
 * Matches scar_append_mos_in_generator_factors in scar_engine_cpu.c 1-to-1!
 */
/* Wave 7A-2: Single-source strided Zero-Copy MoS U/V rank index (shared by exec_fwd & accum_bwd) */
SCAR_DEV size_t scar_dev_mos_uv_rank_base(
    int m,
    int kslot,
    int r_idx,
    int r_m,
    size_t uv_stride_ranks,
    size_t uv_rank_off
) {
    return (size_t)m * uv_stride_ranks + uv_rank_off + (size_t)kslot * (size_t)r_m + (size_t)r_idx;
}

__global__ void scar_mos_zero_strided_uv_kernel(
    float* __restrict__ d_u_out,
    float* __restrict__ d_v_out,
    int M_act,
    int kr_ranks,
    int d_target,
    size_t uv_stride_ranks,
    size_t uv_rank_off
) {
    int m = (int)blockIdx.x;
    if (m >= M_act || kr_ranks <= 0 || d_target <= 0) return;
    size_t base_r = scar_dev_mos_uv_rank_base(m, 0, 0, 0, uv_stride_ranks, uv_rank_off);
    size_t total = (size_t)kr_ranks * (size_t)d_target;
    for (size_t idx = (size_t)threadIdx.x; idx < total; idx += (size_t)blockDim.x) {
        size_t rr = idx / (size_t)d_target;
        size_t d  = idx - rr * (size_t)d_target;
        size_t off = (base_r + rr) * (size_t)d_target + d;
        d_u_out[off] = 0.0f;
        d_v_out[off] = 0.0f;
    }
}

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
    float* __restrict__ d_u_mos_out,            /* [M_act, uv_stride_ranks, d_target] */
    float* __restrict__ d_v_mos_out,            /* [M_act, uv_stride_ranks, d_target] */
    float* __restrict__ d_mos_inv_r_out,        /* [M_act, K * r_m] optional */
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    const uint32_t* __restrict__ d_N_active,
    size_t uv_stride_ranks,
    size_t uv_rank_off
) {
    int e = (int)blockIdx.x;
    if (e >= E || d_cond <= 0 || d_bus <= 0 || d_target <= 0 || d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus || K <= 0 || r_m <= 0) return;
    int cnt = d_expert_counts[e];
    size_t chunk_base = (size_t)blockIdx.y * 32ULL;
    if (cnt <= 0 || chunk_base >= (size_t)cnt) return; /* Exact 0-leakage skip for inactive/excess CTAs! */
    int off0 = d_expert_offsets[e];
    if (off0 < 0) return;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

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

    __shared__ union alignas(16) {
        ScarDekkerWmmaSmem32x32K64 wm;
        struct {
            float u_unit[32][65];
            float b_unit[32][65];
        } ub;
    } u_sm;
    __shared__ float   s_sj[32][33];
    __shared__ int32_t s_m[32];
    __shared__ int32_t s_kslot[32];
    __shared__ float   s_rt_g[32];
    __shared__ double  s_inv_wn_u[32];
    __shared__ double  s_inv_wn_a[32];
    __shared__ double  s_inv_wn_b[32];
    __shared__ double  s_inv_un[32];
    __shared__ double  s_inv_bn[32];

    #pragma unroll 1
    for (int r0 = 0; r0 < r_m; r0 += 32) {
        int r_chunk = ((r_m - r0) > 32) ? 32 : (r_m - r0);
        scar_dev_mos_eval_chunk_norms_128(
            u_e, b_e, d_mos_c1_u, d_mos_c1_a, d_mos_c1_b,
            er_base, r0, r_chunk, d_target, d_in, dt_q, inv_sig_t, c1_tau,
            s_inv_wn_u, s_inv_wn_a, s_inv_wn_b, s_inv_un, s_inv_bn, tid, warp, lane
        );

        #pragma unroll 1
        for (size_t idx0 = chunk_base; idx0 < (size_t)cnt; idx0 += (size_t)gridDim.y * 32ULL) {
            int cnt_chunk = (int)((((size_t)cnt - idx0) > 32ULL) ? 32ULL : ((size_t)cnt - idx0));
            scar_dev_mos_load_chunk_meta_128(
                d_sorted_pair_idx, d_topk_gates, d_N_active, off0, idx0, cnt_chunk, M_act, K,
                s_m, s_kslot, s_rt_g, tid
            );

            if (d_mos_c1_a == nullptr) {
                scar_dev_mos_wmma_proj_a_32x32<false>(
                    u_sm.wm, d_h_cond, d_bus_ctx, a_e, nullptr, s_m, s_inv_wn_a,
                    er_base, r0, r_chunk, d_cond, d_bus, d_in, di_q, inv_sig_i, c1_tau, inv_sqrt_ab,
                    s_sj, tid
                );
            } else {
                scar_dev_mos_wmma_proj_a_32x32<true>(
                    u_sm.wm, d_h_cond, d_bus_ctx, a_e, d_mos_c1_a, s_m, s_inv_wn_a,
                    er_base, r0, r_chunk, d_cond, d_bus, d_in, di_q, inv_sig_i, c1_tau, inv_sqrt_ab,
                    s_sj, tid
                );
            }

            if (d_mos_inv_r_out) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int idx = tid + u * 128;
                    int t = idx >> 5;
                    int rr = idx & 31;
                    if (t < cnt_chunk && rr < r_chunk && s_m[t] >= 0) {
                        size_t r_out_idx = (size_t)s_kslot[t] * (size_t)r_m + (size_t)(r0 + rr);
                        d_mos_inv_r_out[(size_t)s_m[t] * ((size_t)K * (size_t)r_m) + r_out_idx] = s_sj[t][rr];
                    }
                }
            }

            #pragma unroll 1
            for (int d0 = 0; d0 < d_target; d0 += 64) {
                scar_dev_mos_stage_ub_tile_128(
                    u_e, b_e, d_mos_c1_u, d_mos_c1_b,
                    s_inv_wn_u, s_inv_wn_b, s_inv_un, s_inv_bn,
                    er_base, r0, r_chunk, d0, d_target, dt_q, inv_sig_t, c1_tau,
                    u_sm.ub.u_unit, u_sm.ub.b_unit, tid
                );
                for (int t = warp; t < cnt_chunk; t += 4) {
                    int m = s_m[t];
                    if (m < 0) continue;
                    double rt_g_d = (double)s_rt_g[t];
                    size_t mk_base = scar_dev_mos_uv_rank_base(m, s_kslot[t], r0, r_m, uv_stride_ranks, uv_rank_off);
                    for (int rr = 0; rr < r_chunk; ++rr) {
                        double rt_sj_d = rt_g_d * (double)s_sj[t][rr];
                        size_t base_off = (mk_base + (size_t)rr) * (size_t)d_target + (size_t)d0;
                        int d_lo = d0 + lane;
                        if (d_lo < d_target) {
                            d_u_mos_out[base_off + (size_t)lane] = scar_dev_clamp_f64_to_f32(rt_g_d * (double)u_sm.ub.u_unit[rr][lane]);
                            d_v_mos_out[base_off + (size_t)lane] = scar_dev_clamp_f64_to_f32(rt_sj_d * (double)u_sm.ub.b_unit[rr][lane]);
                        }
                        int d_hi = d0 + 32 + lane;
                        if (d_hi < d_target) {
                            d_u_mos_out[base_off + (size_t)(32 + lane)] = scar_dev_clamp_f64_to_f32(rt_g_d * (double)u_sm.ub.u_unit[rr][32 + lane]);
                            d_v_mos_out[base_off + (size_t)(32 + lane)] = scar_dev_clamp_f64_to_f32(rt_sj_d * (double)u_sm.ub.b_unit[rr][32 + lane]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* Single-source MoS grouped 2-bit dimension validation & gq workspace byte calculation */
static inline int scar_mos_validate_base_dims(
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    int check_mk
) {
    if (d_cond <= 0 || d_bus <= 0 || d_target <= 0 ||
        d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus ||
        E <= 0 || E > INT32_MAX - 128 || r_m <= 0) {
        return -2;
    }
    if (check_mk) {
        if (M_act <= 0 || K <= 0 || K > INT32_MAX - 128 ||
            (uint64_t)(unsigned)M_act * (uint64_t)(unsigned)K > (uint64_t)INT32_MAX ||
            (uint64_t)(unsigned)K * (uint64_t)(unsigned)r_m > (uint64_t)INT32_MAX) {
            return -2;
        }
    }
    return 0;
}

static inline int scar_mos_compute_gq_bytes(
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int r_m,
    size_t* out_bytes
) {
    int d_in = d_cond + d_bus;
    size_t dt2 = 0u, gq_floats = 0u, er_tot = 0u, total_gq_floats = 0u, total_gq_bytes = 0u;
    if (scar_checked_mul_sz((size_t)d_target, 2u, &dt2) != 0 ||
        scar_checked_add_sz(dt2, (size_t)d_in, &gq_floats) != 0 ||
        scar_checked_mul_sz((size_t)E, (size_t)r_m, &er_tot) != 0 ||
        scar_checked_mul_sz(er_tot, gq_floats, &total_gq_floats) != 0 ||
        scar_checked_mul_sz(total_gq_floats, sizeof(float), &total_gq_bytes) != 0) {
        return -2;
    }
    if (out_bytes) *out_bytes = total_gq_bytes;
    return 0;
}

/* Single-source Zero-Copy strided MoS U/V stride/offset validation (fail-closed -2) */
static inline int scar_mos_validate_uv_stride(
    int M_act,
    int d_target,
    int K,
    int r_m,
    int uv_stride_ranks,
    int uv_rank_off,
    size_t* out_eff_stride,
    size_t* out_eff_off,
    size_t* out_contiguous_bytes
) {
    if (uv_stride_ranks < 0 || uv_rank_off < 0) return -2;
    if (uv_stride_ranks == 0 && uv_rank_off != 0) return -2;
    size_t kr_sz = (size_t)K * (size_t)r_m;
    size_t eff_stride = (uv_stride_ranks > 0) ? (size_t)uv_stride_ranks : kr_sz;
    size_t eff_off    = (size_t)uv_rank_off;
    size_t end_rank   = 0u;
    if (scar_checked_add_sz(eff_off, kr_sz, &end_rank) != 0 || end_rank > eff_stride) {
        return -2;
    }
    size_t total_ranks = 0u, total_elems = 0u, total_bytes = 0u;
    if (scar_checked_mul_sz((size_t)M_act, eff_stride, &total_ranks) != 0 ||
        scar_checked_mul_sz(total_ranks, (size_t)d_target, &total_elems) != 0 ||
        scar_checked_mul_sz(total_elems, sizeof(float), &total_bytes) != 0) {
        return -2;
    }
    if (out_eff_stride) *out_eff_stride = eff_stride;
    if (out_eff_off)    *out_eff_off    = eff_off;
    if (out_contiguous_bytes) *out_contiguous_bytes = total_bytes;
    return 0;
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
    const uint32_t* d_N_active,
    int dual_cone,
    int uv_stride_ranks,
    int uv_rank_off,
    int uv_skip_memset
) {
    if (M_act <= 0 || E <= 0 || K <= 0 || r_m <= 0) return 0;
    if (scar_mos_validate_base_dims(M_act, d_cond, d_bus, d_target, E, K, r_m, 1) != 0) {
        return -2;
    }

    size_t kr_sz = (size_t)K * (size_t)r_m;
    size_t mkr_sz = 0u, inv_r_bytes = 0u;
    size_t eff_uv_stride = 0u, eff_uv_off = 0u, u_bytes = 0u;
    if (scar_checked_mul_sz((size_t)M_act, kr_sz, &mkr_sz) != 0 ||
        scar_checked_mul_sz(mkr_sz, sizeof(float), &inv_r_bytes) != 0 ||
        scar_mos_validate_uv_stride(M_act, d_target, K, r_m, uv_stride_ranks, uv_rank_off,
                                    &eff_uv_stride, &eff_uv_off, &u_bytes) != 0) {
        return -2;
    }
    if (uv_skip_memset == 0) {
        if (uv_stride_ranks == 0) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_u_mos_out, 0, u_bytes, stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_v_mos_out, 0, u_bytes, stream));
        } else {
            scar_mos_zero_strided_uv_kernel<<<(uint32_t)M_act, 128u, 0, stream>>>(
                d_u_mos_out, d_v_mos_out, M_act, (int)kr_sz, d_target, eff_uv_stride, eff_uv_off
            );
            SCAR_CUDA_CHECK(cudaGetLastError());
        }
    }
    if (d_mos_inv_r_out) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_mos_inv_r_out, 0, inv_r_bytes, stream));
    }
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_expert_counts, 0, (size_t)E * sizeof(int32_t), stream));

    scar_mos_score_topk_hist_kernel<<<M_act, 128, 0, stream>>>(
        d_h_cond, d_mos_poles, d_mos_kg,
        d_topk_ids, d_topk_gates, d_expert_counts,
        M_act, d_cond, E, K, d_N_active, dual_cone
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
        M_act, d_cond, d_bus, d_target, E, K, r_m, d_N_active,
        eff_uv_stride, eff_uv_off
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

/* Static-SMEM (38.0 KiB < 48 KiB) Tensor-Core Dekker-WMMA Grouped 2-Bit MoS Pullback:
 * - Zero dynamic SMEM cliff (works at full WMMA speed for arbitrary d_cond, d_bus, d_target)
 * - Zero SMEM atomicAdd (FP64 register reductions for g_u, g_b, g_poles + 1 CTA-level flush)
 * - Computes token norms, cosines, cap derivatives, g_poles & ghc_gate ONCE per token chunk (not r_m times)
 * - Uses persistent 32x32x64 WMMA for X @ A_e^T and 32x64x32 WMMA for g_a = d_dot_a^T @ X & g_x = d_dot_a @ A_e */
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
    int r_m,
    int dual_cone,
    uint32_t cap_denom_mult,
    const uint32_t* __restrict__ d_N_active,
    size_t uv_stride_ranks,
    size_t uv_rank_off
) {
    int e = (int)blockIdx.x;
    if (e >= E || d_cond <= 0 || d_bus <= 0 || d_target <= 0 || d_target > INT32_MAX - 512 || d_cond > (INT32_MAX - 512) - d_bus || K <= 0 || r_m <= 0) return;
    int cnt = d_expert_counts[e];
    size_t chunk_base = (size_t)blockIdx.y * 32ULL;
    if (cnt <= 0 || chunk_base >= (size_t)cnt) return;
    int off0 = d_expert_offsets[e];
    if (off0 < 0) return;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    int warp = tid >> 5;
    int lane = tid & 31;
    const bool use_dc = (dual_cone != 0 && (d_cond & 63) == 0);

    int d_in = d_cond + d_bus;
    int dt_q = (int)scar_ternary_row_bytes((uint32_t)d_target);
    int di_q = (int)scar_ternary_row_bytes((uint32_t)d_in);
    size_t gq_stride = (size_t)d_target * 2ULL + (size_t)d_in;

    float raw_kap_e = d_mos_kg[e];
    float kap_e = scar_isfinite_f32(raw_kap_e)
        ? fminf(fmaxf(raw_kap_e, SCAR_MOS_KAPPA_CLAMP_LO), SCAR_MOS_KAPPA_DORMANT_CEIL)
        : SCAR_MOS_KAPPA_DORMANT_CEIL;
    float raw_gam_e = scar_dev_sanitize(d_mos_kg[(size_t)E + (size_t)e]);
    float gam_e = fminf(fmaxf(raw_gam_e, 0.0f), SCAR_MOS_GAMMA_READ_MAX);
    size_t denom_kr = 2ULL * (size_t)K * (size_t)r_m;
    size_t n_chunks = ((size_t)cnt + 31ULL) / 32ULL;
    double eff_chunks_d = (double)((n_chunks > 0ULL) ? n_chunks : 1ULL) *
                          (double)((cap_denom_mult > 0u) ? cap_denom_mult : 1u);
    double atomic_cap_kr    = scar_dev_atomic_grad_cap_f64((double)denom_kr, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);
    double atomic_cap_chunk = scar_dev_atomic_grad_cap_f64(eff_chunks_d, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);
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

    __shared__ union alignas(16) {
        ScarDekkerWmmaSmem32x32K64 wm32;
        ScarDekkerWmmaSmem32x64K32 wm32x64;
        struct {
            float u_unit[32][65];
            float b_unit[32][65];
        } ub;
    } u_sm;
    __shared__ float   s_sj[32][33];
    __shared__ float   s_fgu[32][33];
    __shared__ float   s_fgv[32][33]; /* Holds f_dot_gv during B3-B4, then d_dot_a during B5-B7 */
    __shared__ int32_t s_m[32];
    __shared__ int32_t s_kslot[32];
    __shared__ float   s_rt_g[32];
    __shared__ double  s_inv_hcn[32];
    __shared__ float   s_cos_e[32];
    __shared__ float   s_c1_e[32];
    __shared__ double  s_dgate_tot[32];
    __shared__ double  s_dc1_tot[32];
    __shared__ double  s_inv_wn_u[32];
    __shared__ double  s_inv_wn_a[32];
    __shared__ double  s_inv_wn_b[32];
    __shared__ double  s_inv_un[32];
    __shared__ double  s_inv_bn[32];

    double g_kap_w = 0.0;
    double g_gam_w = 0.0;

    #pragma unroll 1
    for (size_t idx0 = chunk_base; idx0 < (size_t)cnt; idx0 += (size_t)gridDim.y * 32ULL) {
        int cnt_chunk = (int)((((size_t)cnt - idx0) > 32ULL) ? 32ULL : ((size_t)cnt - idx0));

        /* Phase A: Load chunk metadata & compute token inv_hcn + cos_e ONCE per token (not r_m times!) */
        scar_dev_mos_load_chunk_meta_128(
            d_sorted_pair_idx, d_topk_gates, d_N_active, off0, idx0, cnt_chunk, M_act, K,
            s_m, s_kslot, s_rt_g, tid
        );
        if (tid < 32) {
            s_inv_hcn[tid]   = 0.0;
            s_cos_e[tid]     = 0.0f;
            s_c1_e[tid]      = 0.0f;
            s_dgate_tot[tid] = 0.0;
            s_dc1_tot[tid]   = 0.0;
        }
        __syncthreads();

        for (int t = warp; t < cnt_chunk; t += 4) {
            int m = s_m[t];
            if (m < 0) continue;
            const float* hc = d_h_cond + (size_t)m * (size_t)d_cond;
            double hc_sq = 0.0, hc_pole = 0.0, hc_mix_pole = 0.0;
            if (use_dc) {
                for (int b64 = 0; b64 < d_cond; b64 += 64) {
                    int c0 = b64 + (lane << 1);
                    double hv0 = (double)scar_dev_sanitize(hc[c0]);
                    double hv1 = (double)scar_dev_sanitize(hc[c0 + 1]);
                    double pv0 = (double)scar_dev_sanitize(pole_e[c0]);
                    double pv1 = (double)scar_dev_sanitize(pole_e[c0 + 1]);
                    hc_sq   += hv0 * hv0 + hv1 * hv1;
                    hc_pole += hv0 * pv0 + hv1 * pv1;
                    double rv0 = hv0, rv1 = hv1;
                    scar_dev_warp32_rmix64_f64(rv0, rv1, lane);
                    hc_mix_pole += rv0 * pv0 + rv1 * pv1;
                }
            } else {
                for (int c = lane; c < d_cond; c += 32) {
                    double hv = (double)scar_dev_sanitize(hc[c]);
                    double pv = (double)scar_dev_sanitize(pole_e[c]);
                    hc_sq   += hv * hv;
                    hc_pole += hv * pv;
                }
            }
            hc_sq       = scar_warp_reduce_sum_f64(hc_sq);
            hc_pole     = scar_warp_reduce_sum_f64(hc_pole);
            hc_mix_pole = use_dc ? scar_warp_reduce_sum_f64(hc_mix_pole) : 0.0;
            double inv_hcn_d = scar_unit_inv_norm_f64(hc_sq);
            double cos_d = (inv_hcn_d > 0.0 && inv_pn_d > 0.0) ? (hc_pole * inv_hcn_d * inv_pn_d) : 0.0;
            if (!scar_isfinite_f64(cos_d)) cos_d = 0.0;
            if (cos_d < -1.0) cos_d = -1.0;
            if (cos_d >  1.0) cos_d =  1.0;
            double c1_d = (use_dc && inv_hcn_d > 0.0 && inv_pn_d > 0.0) ? (hc_mix_pole * inv_hcn_d * inv_pn_d) : 0.0;
            if (!scar_isfinite_f64(c1_d)) c1_d = 0.0;
            if (c1_d < -1.0) c1_d = -1.0;
            if (c1_d >  1.0) c1_d =  1.0;
            if (lane == 0) {
                s_inv_hcn[t] = inv_hcn_d;
                s_cos_e[t]   = (float)cos_d;
                s_c1_e[t]    = (float)c1_d;
            }
        }
        __syncthreads();

        /* Phase B: Process ranks in chunks of up to 32 via Tensor Core Dekker-WMMA */
        #pragma unroll 1
        for (int r0 = 0; r0 < r_m; r0 += 32) {
            int r_chunk = ((r_m - r0) > 32) ? 32 : (r_m - r0);

            /* B1: Per-rank norms */
            scar_dev_mos_eval_chunk_norms_128(
                u_e, b_e, d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
                er_base, r0, r_chunk, d_target, d_in, dt_q, inv_sig_t, c1_tau,
                s_inv_wn_u, s_inv_wn_a, s_inv_wn_b, s_inv_un, s_inv_bn, tid, warp, lane
            );

            /* B2: s_sj[32, r_chunk] = X_chunk @ A_e^T * rsqrt(d_in) via persistent 32x32x64 WMMA */
            if (d_mos_latent_a == nullptr) {
                scar_dev_mos_wmma_proj_a_32x32<false>(
                    u_sm.wm32, d_h_cond, d_bus_ctx, a_e, nullptr, s_m, s_inv_wn_a,
                    er_base, r0, r_chunk, d_cond, d_bus, d_in, di_q, inv_sig_i, c1_tau, inv_sqrt_ab,
                    s_sj, tid
                );
            } else {
                scar_dev_mos_wmma_proj_a_32x32<true>(
                    u_sm.wm32, d_h_cond, d_bus_ctx, a_e, d_mos_latent_a, s_m, s_inv_wn_a,
                    er_base, r0, r_chunk, d_cond, d_bus, d_in, di_q, inv_sig_i, c1_tau, inv_sqrt_ab,
                    s_sj, tid
                );
            }

            /* B3: Compute f_dot_gu[t, rr] = <gu, u_unit> and f_dot_gv[t, rr] = <gv, b_unit> */
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = tid + u * 128;
                s_fgu[idx >> 5][idx & 31] = 0.0f;
                s_fgv[idx >> 5][idx & 31] = 0.0f;
            }
            __syncthreads();

            #pragma unroll 1
            for (int d0 = 0; d0 < d_target; d0 += 64) {
                scar_dev_mos_stage_ub_tile_128(
                    u_e, b_e, d_mos_latent_u, d_mos_latent_b,
                    s_inv_wn_u, s_inv_wn_b, s_inv_un, s_inv_bn,
                    er_base, r0, r_chunk, d0, d_target, dt_q, inv_sig_t, c1_tau,
                    u_sm.ub.u_unit, u_sm.ub.b_unit, tid
                );
                for (int t = warp; t < cnt_chunk; t += 4) {
                    int m = s_m[t];
                    if (m < 0) continue;
                    size_t mk_base = scar_dev_mos_uv_rank_base(m, s_kslot[t], r0, r_m, uv_stride_ranks, uv_rank_off);
                    for (int rr = 0; rr < r_chunk; ++rr) {
                        size_t base_off = (mk_base + (size_t)rr) * (size_t)d_target + (size_t)d0;
                        float p_gu_f = 0.0f, p_gv_f = 0.0f;
                        float g_amax = 0.0f;
                        if (d0 + lane < d_target) {
                            float gu0 = scar_dev_sanitize(d_gu_mos[base_off + (size_t)lane]);
                            float gv0 = scar_dev_sanitize(d_gv_mos[base_off + (size_t)lane]);
                            g_amax = fmaxf(g_amax, fmaxf(fabsf(gu0), fabsf(gv0)));
                            p_gu_f += gu0 * u_sm.ub.u_unit[rr][lane];
                            p_gv_f += gv0 * u_sm.ub.b_unit[rr][lane];
                        }
                        if (d0 + 32 + lane < d_target) {
                            float gu1 = scar_dev_sanitize(d_gu_mos[base_off + (size_t)(32 + lane)]);
                            float gv1 = scar_dev_sanitize(d_gv_mos[base_off + (size_t)(32 + lane)]);
                            g_amax = fmaxf(g_amax, fmaxf(fabsf(gu1), fabsf(gv1)));
                            p_gu_f += gu1 * u_sm.ub.u_unit[rr][32 + lane];
                            p_gv_f += gv1 * u_sm.ub.b_unit[rr][32 + lane];
                        }
                        bool w_fp32_ok = (__all_sync(SCAR_FULL_WARP_MASK,
                            (g_amax <= SCAR_CUDA_FP32_FAST_AMAX_F32) && scar_isfinite_f32(p_gu_f) && scar_isfinite_f32(p_gv_f)) != 0);
                        double p_gu = 0.0, p_gv = 0.0;
                        if (w_fp32_ok) {
                            float rg_u = scar_warp_reduce_sum(p_gu_f);
                            float rg_v = scar_warp_reduce_sum(p_gv_f);
                            if (scar_isfinite_f32(rg_u) && scar_isfinite_f32(rg_v)) {
                                p_gu = (double)rg_u;
                                p_gv = (double)rg_v;
                            } else {
                                w_fp32_ok = false;
                            }
                        }
                        if (!w_fp32_ok) {
                            if (d0 + lane < d_target) {
                                p_gu += (double)scar_dev_sanitize(d_gu_mos[base_off + (size_t)lane]) * (double)u_sm.ub.u_unit[rr][lane];
                                p_gv += (double)scar_dev_sanitize(d_gv_mos[base_off + (size_t)lane]) * (double)u_sm.ub.b_unit[rr][lane];
                            }
                            if (d0 + 32 + lane < d_target) {
                                p_gu += (double)scar_dev_sanitize(d_gu_mos[base_off + (size_t)(32 + lane)]) * (double)u_sm.ub.u_unit[rr][32 + lane];
                                p_gv += (double)scar_dev_sanitize(d_gv_mos[base_off + (size_t)(32 + lane)]) * (double)u_sm.ub.b_unit[rr][32 + lane];
                            }
                            p_gu = scar_warp_reduce_sum_f64(p_gu);
                            p_gv = scar_warp_reduce_sum_f64(p_gv);
                        }
                        if (lane == 0) {
                            s_fgu[t][rr] = scar_dev_clamp_f64_to_f32((double)s_fgu[t][rr] + p_gu);
                            s_fgv[t][rr] = scar_dev_clamp_f64_to_f32((double)s_fgv[t][rr] + p_gv);
                        }
                    }
                }
                __syncthreads();
            }

            /* B4: Accumulate g_u and g_b in FP64 registers (0 SMEM atomics, 1 coalesced CTA flush per element!) */
            int is_b_half = tid >> 6; /* 0 = g_u (threads 0..63), 1 = g_b (threads 64..127) */
            int ld = tid & 63;
            #pragma unroll 1
            for (int d0 = 0; d0 < d_target; d0 += 64) {
                scar_dev_mos_stage_ub_tile_128(
                    u_e, b_e, d_mos_latent_u, d_mos_latent_b,
                    s_inv_wn_u, s_inv_wn_b, s_inv_un, s_inv_bn,
                    er_base, r0, r_chunk, d0, d_target, dt_q, inv_sig_t, c1_tau,
                    u_sm.ub.u_unit, u_sm.ub.b_unit, tid
                );
                int d = d0 + ld;
                if (d < d_target) {
                    for (int rr = 0; rr < r_chunk; ++rr) {
                        double acc_g = 0.0;
                        if (!is_b_half) {
                            float u_unit_f = u_sm.ub.u_unit[rr][ld];
                            float inv_un_f = (float)s_inv_un[rr];
                            float acc_f = 0.0f;
                            bool fp32_ok = scar_isfinite_f32(inv_un_f) && (fabsf(inv_un_f) <= SCAR_CUDA_FP32_FAST_AMAX_F32) &&
                                           (inv_un_f == 0.0f || fabsf(inv_un_f) >= SCAR_CUDA_FP32_FAST_AMIN_F32);
                            if (fp32_ok) {
                                for (int t = 0; t < cnt_chunk; ++t) {
                                    int m = s_m[t];
                                    if (m < 0) continue;
                                    float rtg = s_rt_g[t];
                                    size_t off = scar_dev_mos_uv_rank_base(m, s_kslot[t], r0 + rr, r_m, uv_stride_ranks, uv_rank_off) * (size_t)d_target + (size_t)d;
                                    float gu_s = scar_dev_sanitize(d_gu_mos[off]);
                                    if (fabsf(rtg) > SCAR_CUDA_FP32_FAST_AMAX_F32 || (rtg != 0.0f && fabsf(rtg) < SCAR_CUDA_FP32_FAST_AMIN_F32) ||
                                        fabsf(gu_s) > SCAR_CUDA_FP32_FAST_AMAX_F32 || fabsf(s_fgu[t][rr]) > SCAR_CUDA_FP32_FAST_AMAX_F32) {
                                        fp32_ok = false; break;
                                    }
                                    acc_f += (rtg * inv_un_f) * (gu_s - s_fgu[t][rr] * u_unit_f);
                                }
                            }
                            if (fp32_ok && scar_isfinite_f32(acc_f)) {
                                acc_g = (double)acc_f;
                            } else {
                                double u_unit = (double)u_unit_f;
                                double inv_un_d = s_inv_un[rr];
                                for (int t = 0; t < cnt_chunk; ++t) {
                                    int m = s_m[t];
                                    if (m < 0) continue;
                                    size_t off = scar_dev_mos_uv_rank_base(m, s_kslot[t], r0 + rr, r_m, uv_stride_ranks, uv_rank_off) * (size_t)d_target + (size_t)d;
                                    double gu_s = (double)scar_dev_sanitize(d_gu_mos[off]);
                                    acc_g += ((double)s_rt_g[t] * inv_un_d) * (gu_s - (double)s_fgu[t][rr] * u_unit);
                                }
                            }
                            double vu_d = fmin(fmax(acc_g, -atomic_cap_chunk), atomic_cap_chunk);
                            float vu = scar_dev_clamp_f64_to_f32(vu_d);
                            if (vu != 0.0f) {
                                float* g_u_r = d_gq_accum + (er_base + (size_t)(r0 + rr)) * gq_stride;
                                atomicAdd(&g_u_r[d], vu);
                            }
                        } else {
                            float b_unit_f = u_sm.ub.b_unit[rr][ld];
                            float inv_bn_f = (float)s_inv_bn[rr];
                            float acc_f = 0.0f;
                            bool fp32_ok = scar_isfinite_f32(inv_bn_f) && (fabsf(inv_bn_f) <= SCAR_CUDA_FP32_FAST_AMAX_F32) &&
                                           (inv_bn_f == 0.0f || fabsf(inv_bn_f) >= SCAR_CUDA_FP32_FAST_AMIN_F32);
                            if (fp32_ok) {
                                for (int t = 0; t < cnt_chunk; ++t) {
                                    int m = s_m[t];
                                    if (m < 0) continue;
                                    float rtg = s_rt_g[t];
                                    float sjv = s_sj[t][rr];
                                    size_t off = scar_dev_mos_uv_rank_base(m, s_kslot[t], r0 + rr, r_m, uv_stride_ranks, uv_rank_off) * (size_t)d_target + (size_t)d;
                                    float gv_s = scar_dev_sanitize(d_gv_mos[off]);
                                    if (fabsf(rtg) > SCAR_CUDA_FP32_FAST_AMAX_F32 || (rtg != 0.0f && fabsf(rtg) < SCAR_CUDA_FP32_FAST_AMIN_F32) ||
                                        fabsf(sjv) > SCAR_CUDA_FP32_FAST_AMAX_F32 || (sjv != 0.0f && fabsf(sjv) < SCAR_CUDA_FP32_FAST_AMIN_F32) ||
                                        fabsf(gv_s) > SCAR_CUDA_FP32_FAST_AMAX_F32 || fabsf(s_fgv[t][rr]) > SCAR_CUDA_FP32_FAST_AMAX_F32) {
                                        fp32_ok = false; break;
                                    }
                                    acc_f += (rtg * sjv * inv_bn_f) * (gv_s - s_fgv[t][rr] * b_unit_f);
                                }
                            }
                            if (fp32_ok && scar_isfinite_f32(acc_f)) {
                                acc_g = (double)acc_f;
                            } else {
                                double b_unit = (double)b_unit_f;
                                double inv_bn_d = s_inv_bn[rr];
                                for (int t = 0; t < cnt_chunk; ++t) {
                                    int m = s_m[t];
                                    if (m < 0) continue;
                                    size_t off = scar_dev_mos_uv_rank_base(m, s_kslot[t], r0 + rr, r_m, uv_stride_ranks, uv_rank_off) * (size_t)d_target + (size_t)d;
                                    double gv_s = (double)scar_dev_sanitize(d_gv_mos[off]);
                                    acc_g += ((double)s_rt_g[t] * (double)s_sj[t][rr] * inv_bn_d) * (gv_s - (double)s_fgv[t][rr] * b_unit);
                                }
                            }
                            double vb_d = fmin(fmax(acc_g, -atomic_cap_chunk), atomic_cap_chunk);
                            float vb = scar_dev_clamp_f64_to_f32(vb_d);
                            if (vb != 0.0f) {
                                float* g_b_r = d_gq_accum + (er_base + (size_t)(r0 + rr)) * gq_stride + (size_t)d_target + (size_t)d_in;
                                atomicAdd(&g_b_r[d], vb);
                            }
                        }
                    }
                }
                __syncthreads();
            }

            /* B5: Accumulate total d_gate per token & convert s_fgv[t][rr] in-place into d_dot_a[t][rr] */
            if (tid < 32) {
                int t = tid;
                if (t < cnt_chunk && s_m[t] >= 0) {
                    double rt_g_d = (double)s_rt_g[t];
                    double inv_2rt = 0.5 / fmax(rt_g_d, 1e-12);
                    double dg_add = 0.0;
                    for (int rr = 0; rr < r_chunk; ++rr) {
                        double fgu = (double)s_fgu[t][rr];
                        double fgv = (double)s_fgv[t][rr];
                        double sj  = (double)s_sj[t][rr];
                        dg_add += (fgu + sj * fgv) * inv_2rt;
                        s_fgv[t][rr] = scar_dev_clamp_f64_to_f32(rt_g_d * fgv * (double)inv_sqrt_ab);
                    }
                    s_dgate_tot[t] += dg_add;
                    for (int rr = r_chunk; rr < 32; ++rr) s_fgv[t][rr] = 0.0f;
                } else {
                    for (int rr = 0; rr < 32; ++rr) s_fgv[t][rr] = 0.0f;
                }
            }
            __syncthreads();

            /* B6: g_a[r_chunk, d_in] += d_dot_a^T[r_chunk, 32] @ X_chunk[32, d_in] via 32x64x32 WMMA!
             *     Pack L = d_dot_a^T ONCE outside the c0 loop! */
            {
                int rr = tid >> 2;
                int sub = tid & 3;
                float vl8[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int t = j * 4 + sub;
                    vl8[j] = (rr < r_chunk && t < cnt_chunk && s_m[t] >= 0) ? s_fgv[t][rr] : 0.0f;
                }
                scar_dev_dekker_pack_l32x32_from_reg8(u_sm.wm32x64, vl8, tid);

                #pragma unroll 1
                for (int c0 = 0; c0 < d_in; c0 += 64) {
                    int lc = tid >> 1;
                    int k0 = (tid & 1) * 16;
                    int c = c0 + lc;
                    float vr16[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int t = k0 + j;
                        float xv = 0.0f;
                        if (c < d_in && t < cnt_chunk && s_m[t] >= 0) {
                            int m = s_m[t];
                            xv = (c < d_cond)
                                 ? scar_dev_sanitize(d_h_cond[(size_t)m * (size_t)d_cond + (size_t)c])
                                 : scar_dev_sanitize(d_bus_ctx[(size_t)m * (size_t)d_bus + (size_t)(c - d_cond)]);
                        }
                        vr16[j] = xv;
                    }
                    scar_dev_dekker_pack_r32x64_from_reg16(u_sm.wm32x64, vr16, tid);
                    scar_dev_dekker_wmma_exec_32x64_k32<false>(u_sm.wm32x64, tid);

                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        int idx = tid + u * 128;
                        int rm = idx >> 6;
                        int cn = idx & 63;
                        int col = c0 + cn;
                        if (rm < r_chunk && col < d_in) {
                            double va_d = fmin(fmax((double)scar_dev_sanitize(u_sm.wm32x64.c_out[rm][cn]), -atomic_cap_chunk), atomic_cap_chunk);
                            float va = scar_dev_clamp_f64_to_f32(va_d);
                            if (va != 0.0f) {
                                float* g_a_r = d_gq_accum + (er_base + (size_t)(r0 + rm)) * gq_stride + (size_t)d_target;
                                atomicAdd(&g_a_r[col], va);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            /* B7: g_x[32, d_in] += d_dot_a[32, r_chunk] @ A_e[r_chunk, d_in] via 32x64x32 WMMA!
             *     Sums all r_chunk ranks in Tensor Cores -> 4x-32x fewer global atomics on d_gh_cond/d_gbus_ctx! */
            if (d_gh_cond_out != nullptr || d_gbus_ctx_out != nullptr) {
                int t = tid >> 2;
                int sub = tid & 3;
                float vl8[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int rr = j * 4 + sub;
                    vl8[j] = (t < cnt_chunk && s_m[t] >= 0 && rr < r_chunk) ? s_fgv[t][rr] : 0.0f;
                }
                scar_dev_dekker_pack_l32x32_from_reg8(u_sm.wm32x64, vl8, tid);

                #pragma unroll 1
                for (int c0 = 0; c0 < d_in; c0 += 64) {
                    if (d_mos_latent_a == nullptr) {
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            int idx = tid + u * 128;
                            int rr = idx >> 6;
                            int lc = idx & 63;
                            int c = c0 + lc;
                            float av = (rr < r_chunk && c < d_in)
                                       ? scar_unpack_ternary_elem(a_e + (size_t)(r0 + rr) * (size_t)di_q, (size_t)c)
                                       : 0.0f;
                            u_sm.wm32x64.r_hi[rr][lc] = __half_as_ushort(__float2half_rn(av));
                        }
                        __syncthreads();
                        scar_dev_dekker_wmma_exec_32x64_k32<true>(u_sm.wm32x64, tid);
                    } else {
                        int lc = tid >> 1;
                        int k0 = (tid & 1) * 16;
                        int c = c0 + lc;
                        float vr16[16];
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            int rr = k0 + j;
                            float av = 0.0f;
                            if (rr < r_chunk && c < d_in) {
                                size_t r_abs = (size_t)(r0 + rr);
                                const float* ca_r = d_mos_latent_a + (er_base + r_abs) * (size_t)d_in;
                                av = scar_dev_eval_mos_elem(a_e + r_abs * (size_t)di_q, ca_r, s_inv_wn_a[rr], inv_sig_i, c1_tau, c);
                            }
                            vr16[j] = av;
                        }
                        scar_dev_dekker_pack_r32x64_from_reg16(u_sm.wm32x64, vr16, tid);
                        scar_dev_dekker_wmma_exec_32x64_k32<false>(u_sm.wm32x64, tid);
                    }

                    #pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        int idx = tid + u * 128;
                        int tm = idx >> 6;
                        int cn = idx & 63;
                        int col = c0 + cn;
                        if (tm < cnt_chunk && s_m[tm] >= 0 && col < d_in) {
                            double gj_d = fmin(fmax((double)scar_dev_sanitize(u_sm.wm32x64.c_out[tm][cn]), -atomic_cap_kr), atomic_cap_kr);
                            float gj = scar_dev_sanitize((float)gj_d);
                            if (gj != 0.0f) {
                                int m = s_m[tm];
                                if (col < d_cond) {
                                    if (d_gh_cond_out) atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)col], gj);
                                } else {
                                    if (d_gbus_ctx_out) atomicAdd(&d_gbus_ctx_out[(size_t)m * (size_t)d_bus + (size_t)(col - d_cond)], gj);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        /* Phase C: ONCE per chunk after ALL ranks complete — accumulate g_kap_w, g_gam_w, ghc_gate & g_poles! */
        if (tid < 32) {
            double d_cos_t = 0.0;
            double d_c1_t  = 0.0;
            if (tid < cnt_chunk && s_m[tid] >= 0) {
                double d_gate_d = s_dgate_tot[tid];
                float cos_e = s_cos_e[tid];
                if (use_dc) {
                    float c1_e = s_c1_e[tid];
                    float dg_dc0 = 0.0f, dg_dc1 = 0.0f, dg_dkap = 0.0f, dg_dgam = 0.0f;
                    (void)scar_core_mos_dual_cone_gate_and_deriv(
                        cos_e, c1_e, raw_kap_e, d_mos_kg[(size_t)E + (size_t)e],
                        &dg_dc0, &dg_dc1, &dg_dkap, &dg_dgam
                    );
                    d_cos_t = d_gate_d * (double)dg_dc0;
                    d_c1_t  = d_gate_d * (double)dg_dc1;
                    g_gam_w += d_gate_d * (double)dg_dgam;
                    g_kap_w += d_gate_d * (double)dg_dkap;
                } else {
                    float cap_val = scar_c1_cap_resonance(cos_e, kap_e);
                    float dcap_dcos = scar_c1_cap_resonance_deriv(cos_e, kap_e);
                    double d_cap_d = d_gate_d * (double)gam_e;
                    d_cos_t = d_cap_d * (double)dcap_dcos;
                    if (raw_gam_e <= SCAR_MOS_GAMMA_READ_MAX) {
                        g_gam_w += d_gate_d * (double)cap_val;
                    }
                    if (dcap_dcos > 0.0f) {
                        float denom_k = fmaxf(1.0f - kap_e, SCAR_CAP_RES_DENOM_MIN_F32);
                        double dcap_dkap_d = -(double)dcap_dcos * ((1.0 - (double)cos_e) / (double)denom_k);
                        g_kap_w += d_cap_d * dcap_dkap_d;
                    }
                }
            }
            s_dgate_tot[tid] = d_cos_t; /* Reuse s_dgate_tot[t] to hold d_cos_d[t] */
            s_dc1_tot[tid]   = d_c1_t;
        }
        __syncthreads();

        if (d_gh_cond_out != nullptr || d_gpoles_out != nullptr) {
            float* gp_glob = d_gpoles_out ? (d_gpoles_out + (size_t)e * (size_t)d_cond) : nullptr;
            if (use_dc) {
                /* Wave 6A (V2.4): Exact Block-64 Dual-Cone pullback using R_mix^T = -R_mix (0 extra SMEM!) */
                for (int b64 = (warp << 6); b64 < d_cond; b64 += 256) {
                    int c0 = b64 + (lane << 1);
                    double pu0 = (double)scar_dev_sanitize(pole_e[c0])     * inv_pn_d;
                    double pu1 = (double)scar_dev_sanitize(pole_e[c0 + 1]) * inv_pn_d;
                    double rpu0 = pu0, rpu1 = pu1;
                    scar_dev_warp32_rmix64_f64(rpu0, rpu1, lane);
                    double gpo_acc0 = 0.0, gpo_acc1 = 0.0;
                    for (int t = 0; t < cnt_chunk; ++t) {
                        int m = s_m[t];
                        double d_c0_d = s_dgate_tot[t];
                        double d_c1_d = s_dc1_tot[t];
                        if (m < 0 || (!(fabs(d_c0_d) > 1e-14) && !(fabs(d_c1_d) > 1e-14))) continue;
                        double inv_hcn_d = s_inv_hcn[t];
                        double cos_e = (double)s_cos_e[t];
                        double c1_e  = (double)s_c1_e[t];
                        const float* hc_m = d_h_cond + (size_t)m * (size_t)d_cond;
                        double hu0 = (double)scar_dev_sanitize(hc_m[c0])     * inv_hcn_d;
                        double hu1 = (double)scar_dev_sanitize(hc_m[c0 + 1]) * inv_hcn_d;
                        if (d_gh_cond_out) {
                            double g0 = (d_c0_d * (pu0 - cos_e * hu0) + d_c1_d * (-rpu0 - c1_e * hu0)) * inv_hcn_d;
                            double g1 = (d_c0_d * (pu1 - cos_e * hu1) + d_c1_d * (-rpu1 - c1_e * hu1)) * inv_hcn_d;
                            float gf0 = scar_dev_sanitize((float)fmin(fmax(g0, -atomic_cap_kr), atomic_cap_kr));
                            float gf1 = scar_dev_sanitize((float)fmin(fmax(g1, -atomic_cap_kr), atomic_cap_kr));
                            if (gf0 != 0.0f) atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)c0], gf0);
                            if (gf1 != 0.0f) atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)(c0 + 1)], gf1);
                        }
                        if (gp_glob) {
                            double rhu0 = hu0, rhu1 = hu1;
                            scar_dev_warp32_rmix64_f64(rhu0, rhu1, lane);
                            gpo_acc0 += (d_c0_d * (hu0 - cos_e * pu0) + d_c1_d * (rhu0 - c1_e * pu0)) * inv_pn_d;
                            gpo_acc1 += (d_c0_d * (hu1 - cos_e * pu1) + d_c1_d * (rhu1 - c1_e * pu1)) * inv_pn_d;
                        }
                    }
                    if (gp_glob) {
                        float vp0 = scar_dev_clamp_f64_to_f32(fmin(fmax(gpo_acc0, -atomic_cap_chunk), atomic_cap_chunk));
                        float vp1 = scar_dev_clamp_f64_to_f32(fmin(fmax(gpo_acc1, -atomic_cap_chunk), atomic_cap_chunk));
                        if (vp0 != 0.0f) atomicAdd(&gp_glob[c0],     vp0);
                        if (vp1 != 0.0f) atomicAdd(&gp_glob[c0 + 1], vp1);
                    }
                }
            } else {
                for (int c = tid; c < d_cond; c += 128) {
                    double pu = (double)scar_dev_sanitize(pole_e[c]) * inv_pn_d;
                    double gpo_acc = 0.0;
                    for (int t = 0; t < cnt_chunk; ++t) {
                        int m = s_m[t];
                        double d_cos_d = s_dgate_tot[t];
                        if (m < 0 || !(fabs(d_cos_d) > 1e-14)) continue;
                        double inv_hcn_d = s_inv_hcn[t];
                        double cos_e = (double)s_cos_e[t];
                        double hu = (double)scar_dev_sanitize(d_h_cond[(size_t)m * (size_t)d_cond + (size_t)c]) * inv_hcn_d;
                        if (d_gh_cond_out) {
                            double ghc_d = fmin(fmax(d_cos_d * (pu - cos_e * hu) * inv_hcn_d, -atomic_cap_kr), atomic_cap_kr);
                            float ghc_f = scar_dev_sanitize((float)ghc_d);
                            if (ghc_f != 0.0f) atomicAdd(&d_gh_cond_out[(size_t)m * (size_t)d_cond + (size_t)c], ghc_f);
                        }
                        if (gp_glob) {
                            gpo_acc += d_cos_d * (hu - cos_e * pu) * inv_pn_d;
                        }
                    }
                    if (gp_glob) {
                        double vp_d = fmin(fmax(gpo_acc, -atomic_cap_chunk), atomic_cap_chunk);
                        float vp = scar_dev_clamp_f64_to_f32(vp_d);
                        if (vp != 0.0f) atomicAdd(&gp_glob[c], vp);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (d_gkg_out) {
        double kap_sum = scar_dev_coop128_reduce_sum_f64(g_kap_w, warp, lane);
        double gam_sum = scar_dev_coop128_reduce_sum_f64(g_gam_w, warp, lane);
        if (tid == 0) {
            double kap_tot = fmin(fmax(kap_sum, -atomic_cap_chunk), atomic_cap_chunk);
            double gam_tot = fmin(fmax(gam_sum, -atomic_cap_chunk), atomic_cap_chunk);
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

int cuda_mos_grouped_2bit_bwd_accum(
    const float* d_h_cond,
    const float* d_bus_ctx,
    const float* d_mos_poles,
    const float* d_mos_kg,
    const uint8_t* d_mos_u_2bit,
    const uint8_t* d_mos_a_2bit,
    const uint8_t* d_mos_b_2bit,
    const float* d_topk_gates,
    const int32_t* d_expert_counts,
    const int32_t* d_expert_offsets,
    const int32_t* d_sorted_pair_idx,
    const float* d_gu_mos,
    const float* d_gv_mos,
    float* d_gh_cond_out,
    float* d_gbus_ctx_out,
    float* d_gpoles_out,
    float* d_gkg_out,
    const float* d_mos_latent_u,
    const float* d_mos_latent_a,
    const float* d_mos_latent_b,
    float* d_mos_gq_ws,
    int zero_gq,
    uint32_t cap_denom_mult,
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream,
    int dual_cone,
    const uint32_t* d_N_active,
    int uv_stride_ranks,
    int uv_rank_off
) {
    if (M_act <= 0 || E <= 0 || K <= 0 || r_m <= 0) return 0;
    if (!d_mos_gq_ws || !d_expert_counts || !d_expert_offsets || !d_sorted_pair_idx) return -2;
    if (scar_mos_validate_base_dims(M_act, d_cond, d_bus, d_target, E, K, r_m, 1) != 0) {
        return -2;
    }

    size_t total_gq_bytes = 0u;
    size_t eff_uv_stride = 0u, eff_uv_off = 0u;
    if (scar_mos_compute_gq_bytes(d_cond, d_bus, d_target, E, r_m, &total_gq_bytes) != 0 ||
        scar_mos_validate_uv_stride(M_act, d_target, K, r_m, uv_stride_ranks, uv_rank_off,
                                    &eff_uv_stride, &eff_uv_off, nullptr) != 0) {
        return -2;
    }
    if (zero_gq != 0) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_mos_gq_ws, 0, total_gq_bytes, stream));
    }

    size_t total_mk = (size_t)M_act * (size_t)K;
    size_t chunks_mk = (total_mk + 31ULL) / 32ULL;
    uint32_t gy_chunks = (chunks_mk > 65535ULL) ? 65535u : ((chunks_mk > 0ULL) ? (uint32_t)chunks_mk : 1u);
    uint32_t eff_cap_mult = (cap_denom_mult > 0u) ? cap_denom_mult : 1u;

    scar_mos_grouped_2bit_accum_bwd_parallel_kernel<<<dim3((uint32_t)E, gy_chunks, 1u), 128, 0, stream>>>(
        d_h_cond, d_bus_ctx, d_mos_poles, d_mos_kg,
        d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
        d_topk_gates, d_expert_counts, d_expert_offsets, d_sorted_pair_idx,
        d_gu_mos, d_gv_mos,
        d_gh_cond_out, d_gbus_ctx_out, d_gpoles_out, d_gkg_out,
        d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
        d_mos_gq_ws, c1_tau, M_act, d_cond, d_bus, d_target, E, K, r_m,
        dual_cone, eff_cap_mult, d_N_active,
        eff_uv_stride, eff_uv_off
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_mos_grouped_2bit_bwd_commit(
    const uint8_t* d_mos_u_2bit,
    const uint8_t* d_mos_a_2bit,
    const uint8_t* d_mos_b_2bit,
    const int32_t* d_expert_counts,
    const float* d_mos_gq_ws,
    uint8_t* d_mos_u_upd_2bit,
    uint8_t* d_mos_a_upd_2bit,
    uint8_t* d_mos_b_upd_2bit,
    float* d_mos_latent_u,
    float* d_mos_latent_a,
    float* d_mos_latent_b,
    float lr_mos,
    float c1_tau,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int r_m,
    cudaStream_t stream,
    float* d_gtan_u_out,
    float* d_gtan_a_out,
    float* d_gtan_b_out,
    uint64_t step_seed
) {
    if (E <= 0 || r_m <= 0) return 0;
    if (!d_mos_gq_ws || !d_expert_counts) return -2;
    if (scar_mos_validate_base_dims(1, d_cond, d_bus, d_target, E, 1, r_m, 0) != 0) {
        return -2;
    }
    if (scar_mos_compute_gq_bytes(d_cond, d_bus, d_target, E, r_m, nullptr) != 0) {
        return -2;
    }
    if (d_mos_u_upd_2bit || d_mos_a_upd_2bit || d_mos_b_upd_2bit ||
        d_gtan_u_out || d_gtan_a_out || d_gtan_b_out) {
        uint32_t gy_rm = ((uint32_t)r_m > 65535u) ? 65535u : (uint32_t)r_m;
        scar_mos_grouped_2bit_c1_update_kernel<<<dim3((uint32_t)E, gy_rm, 1u), 128, 0, stream>>>(
            d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
            d_expert_counts, d_mos_gq_ws,
            d_mos_u_upd_2bit, d_mos_a_upd_2bit, d_mos_b_upd_2bit,
            d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
            d_gtan_u_out, d_gtan_a_out, d_gtan_b_out,
            lr_mos, c1_tau, d_cond, d_bus, d_target, E, r_m, step_seed
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }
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
    float* d_gtan_b_out,
    uint64_t step_seed,
    float* d_mos_gq_ws,
    int dual_cone
) {
    (void)d_topk_ids;
    (void)d_u_mos;
    (void)d_v_mos;
    (void)d_mos_inv_r;
    if (M_act <= 0 || E <= 0 || K <= 0 || r_m <= 0) return 0;
    if (scar_mos_validate_base_dims(M_act, d_cond, d_bus, d_target, E, K, r_m, 1) != 0) {
        return -2;
    }

    size_t total_gq_bytes = 0u;
    if (scar_mos_compute_gq_bytes(d_cond, d_bus, d_target, E, r_m, &total_gq_bytes) != 0) {
        return -2;
    }

    float* d_gq_alloc = nullptr;
    float* d_gq = d_mos_gq_ws;
    if (!d_gq) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&d_gq_alloc, total_gq_bytes, stream));
        d_gq = d_gq_alloc;
    }

    int rc = cuda_mos_grouped_2bit_bwd_accum(
        d_h_cond, d_bus_ctx, d_mos_poles, d_mos_kg,
        d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
        d_topk_gates, d_expert_counts, d_expert_offsets, d_sorted_pair_idx,
        d_gu_mos, d_gv_mos,
        d_gh_cond_out, d_gbus_ctx_out, d_gpoles_out, d_gkg_out,
        d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
        d_gq, 1, 1u, c1_tau, M_act, d_cond, d_bus, d_target, E, K, r_m,
        stream, dual_cone, nullptr
    );
    if (rc == 0) {
        rc = cuda_mos_grouped_2bit_bwd_commit(
            d_mos_u_2bit, d_mos_a_2bit, d_mos_b_2bit,
            d_expert_counts, d_gq,
            d_mos_u_upd_2bit, d_mos_a_upd_2bit, d_mos_b_upd_2bit,
            d_mos_latent_u, d_mos_latent_a, d_mos_latent_b,
            lr_mos, c1_tau, d_cond, d_bus, d_target, E, r_m,
            stream, d_gtan_u_out, d_gtan_a_out, d_gtan_b_out, step_seed
        );
    }

    if (d_gq_alloc) {
        cudaError_t free_err = scar_cuda_free_async(d_gq_alloc, stream);
        if (rc == 0 && free_err != cudaSuccess) {
            SCAR_CUDA_CHECK(free_err);
        }
    }
    return rc;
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

        /* 2. Unit-normalize generator block into u64 on S^63 (Wave 4: FP32 fast path + exact FP64 fallback on extremes!) */
        float gv_f = scar_dev_sanitize(d_g_gen[idx]);
        float g_amax = scar_dev_coop64_reduce_amax_f32(fabsf(gv_f), warp, lane);
        float x_amax = scar_dev_coop64_reduce_amax_f32(fabsf(x_rot), warp, lane);
        if (g_amax == 0.0f || dt_mix == 0.0f || !scar_isfinite_f32(dt_mix)) {
            d_h_out[idx] = scar_dev_fwht64_2stage_smem(x_rot, sgn, tid, smem64, 1);
            continue;
        }
        bool fp32_ok = (g_amax >= SCAR_CUDA_FP32_FAST_AMIN_F32 && g_amax <= SCAR_CUDA_FP32_FAST_AMAX_F32 &&
                        x_amax <= SCAR_CUDA_FP32_FAST_AMAX_F32 && fabsf(dt_mix) <= 1.0e3f);
        float y_rot = 0.0f;
        if (fp32_ok) {
            float tot_g2_f = scar_dev_coop64_reduce_sum_f32(gv_f * gv_f, warp, lane);
            if (tot_g2_f > 1.0e-12f && tot_g2_f < 1.0e18f) {
                float inv_nf = rsqrtf(tot_g2_f);
                float ui_f = gv_f * inv_nf;
                smem64[tid] = ui_f;
                __syncthreads();
                float vi_f = smem64[(tid + 63) & 63];
                __syncthreads();
                float c_dot_f = scar_dev_coop64_reduce_sum_f32(ui_f * vi_f, warp, lane);
                float vx_f    = scar_dev_coop64_reduce_sum_f32(vi_f * x_rot, warp, lane);
                float ux_f    = scar_dev_coop64_reduce_sum_f32(ui_f * x_rot, warp, lane);
                float alpha_f = 0.5f * dt_mix;
                float m00 = 1.0f + alpha_f * c_dot_f;
                float m01 = -alpha_f;
                float m10 =  alpha_f;
                float m11 = 1.0f - alpha_f * c_dot_f;
                float det = m00 * m11 - m01 * m10;
                if (det > 1.0e-6f && scar_isfinite_f32(det)) {
                    float inv_det = 1.0f / det;
                    float z1 = ( m11 * vx_f - m01 * ux_f) * inv_det;
                    float z2 = (-m10 * vx_f + m00 * ux_f) * inv_det;
                    float yr = x_rot - dt_mix * (ui_f * z1 - vi_f * z2);
                    /* Law 3: CTA-uniform finiteness check via canonical coop64 reduction (0 barrier divergence!) */
                    float bad_any = scar_dev_coop64_reduce_amax_f32(scar_isfinite_f32(yr) ? 0.0f : 1.0f, warp, lane);
                    if (bad_any == 0.0f) {
                        y_rot = yr;
                    } else {
                        fp32_ok = false;
                    }
                } else {
                    fp32_ok = false;
                }
            } else {
                fp32_ok = false;
            }
        }
        if (!fp32_ok) {
            double gv = (double)gv_f;
            double tot_g2 = scar_dev_coop64_reduce_sum_f64(gv * gv, warp, lane);
            double inv_n = scar_unit_inv_norm_f64(tot_g2);
            if (inv_n == 0.0) {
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

            y_rot = scar_dev_clamp_f64_to_f32((double)x_rot - (double)dt_mix * (ui * z1 - vi * z2));
        }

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
        float y_rot_f  = scar_dev_fwht64_2stage_smem(d_h_cur[idx], sgn, tid, smem64, 0);
        float gy_rot_f = scar_dev_fwht64_2stage_smem(d_grad_h_cur[idx], sgn, tid, smem64, 0);
        float gv_f     = scar_dev_sanitize(d_g_gen[idx]);
        float g_amax   = scar_dev_coop64_reduce_amax_f32(fabsf(gv_f), warp, lane);
        float yg_amax  = scar_dev_coop64_reduce_amax_f32(fmaxf(fabsf(y_rot_f), fabsf(gy_rot_f)), warp, lane);
        if (g_amax == 0.0f || dt_mix == 0.0f || !scar_isfinite_f32(dt_mix)) {
            d_h_prev_out[idx]      = scar_dev_fwht64_2stage_smem(y_rot_f, sgn, tid, smem64, 1);
            d_grad_h_prev_out[idx] = scar_dev_fwht64_2stage_smem(gy_rot_f, sgn, tid, smem64, 1);
            d_grad_gen_out[idx]    = 0.0f;
            continue;
        }
        bool fp32_ok = (g_amax >= SCAR_CUDA_FP32_FAST_AMIN_F32 && g_amax <= SCAR_CUDA_FP32_FAST_AMAX_F32 &&
                        yg_amax <= SCAR_CUDA_FP32_FAST_AMAX_F32 && fabsf(dt_mix) <= 1.0e3f);
        float x_rot_out_f = 0.0f, gx_rot_out_f = 0.0f, g_gen_out_f = 0.0f;
        if (fp32_ok) {
            float tot_g2_f = scar_dev_coop64_reduce_sum_f32(gv_f * gv_f, warp, lane);
            if (tot_g2_f > 1.0e-12f && tot_g2_f < 1.0e18f) {
                float inv_nf = rsqrtf(tot_g2_f);
                float ui_f   = gv_f * inv_nf;
                smem64[tid] = ui_f;
                __syncthreads();
                float vi_f = smem64[(tid + 63) & 63];
                __syncthreads();

                float c_dot_f = scar_dev_coop64_reduce_sum_f32(ui_f * vi_f, warp, lane);
                float vy_f    = scar_dev_coop64_reduce_sum_f32(vi_f * y_rot_f, warp, lane);
                float uy_f    = scar_dev_coop64_reduce_sum_f32(ui_f * y_rot_f, warp, lane);
                float vgy_f   = scar_dev_coop64_reduce_sum_f32(vi_f * gy_rot_f, warp, lane);
                float ugy_f   = scar_dev_coop64_reduce_sum_f32(ui_f * gy_rot_f, warp, lane);

                float alpha_f = 0.5f * dt_mix;
                float r00 = 1.0f - alpha_f * c_dot_f;
                float r01 =  alpha_f;
                float r10 = -alpha_f;
                float r11 = 1.0f + alpha_f * c_dot_f;
                float det = r00 * r11 - r01 * r10;
                if (det > 1.0e-6f && scar_isfinite_f32(det)) {
                    float inv_det = 1.0f / det;
                    float wy1 = ( r11 * vy_f  - r01 * uy_f ) * inv_det;
                    float wy2 = (-r10 * vy_f  + r00 * uy_f ) * inv_det;
                    float wg1 = ( r11 * vgy_f - r01 * ugy_f) * inv_det;
                    float wg2 = (-r10 * vgy_f + r00 * ugy_f) * inv_det;

                    float p_wy = ui_f * wy1 - vi_f * wy2;
                    float p_wg = ui_f * wg1 - vi_f * wg2;
                    float md   = y_rot_f  + alpha_f * p_wy;
                    float lamd = gy_rot_f + alpha_f * p_wg;

                    float xr  = y_rot_f  + dt_mix * p_wy;
                    float gxr = gy_rot_f + dt_mix * p_wg;

                    float gu_i = -dt_mix * (wy1 * lamd - wg1 * md);
                    float gv_i =  dt_mix * (wy2 * lamd - wg2 * md);
                    smem64[tid] = gv_i;
                    __syncthreads();
                    float gu_tot = gu_i + smem64[(tid + 1) & 63];
                    __syncthreads();

                    float dot_gu = scar_dev_coop64_reduce_sum_f32(gu_tot * ui_f, warp, lane);
                    float gg_i   = (gu_tot - dot_gu * ui_f) * inv_nf;
                    /* Law 3: CTA-uniform finiteness + anti-clamp check via canonical coop64 reduction! */
                    float lane_bad = (scar_isfinite_f32(xr) && scar_isfinite_f32(gxr) &&
                                      scar_isfinite_f32(gg_i) && fabsf(dot_gu) < 1.0e30f) ? 0.0f : 1.0f;
                    float bad_any = scar_dev_coop64_reduce_amax_f32(lane_bad, warp, lane);
                    if (bad_any == 0.0f) {
                        x_rot_out_f  = xr;
                        gx_rot_out_f = gxr;
                        g_gen_out_f  = gg_i;
                    } else {
                        fp32_ok = false;
                    }
                } else {
                    fp32_ok = false;
                }
            } else {
                fp32_ok = false;
            }
        }
        if (!fp32_ok) {
            double y_rot  = (double)y_rot_f;
            double gy_rot = (double)gy_rot_f;
            double gv     = (double)gv_f;
            double tot_g2 = scar_dev_coop64_reduce_sum_f64(gv * gv, warp, lane);
            double inv_n  = scar_unit_inv_norm_f64(tot_g2);
            if (inv_n == 0.0) {
                d_h_prev_out[idx]      = scar_dev_fwht64_2stage_smem(y_rot_f, sgn, tid, smem64, 1);
                d_grad_h_prev_out[idx] = scar_dev_fwht64_2stage_smem(gy_rot_f, sgn, tid, smem64, 1);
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

            double gu_i = -dt_d * (wy1 * lamd - wg1 * md);
            double gv_i =  dt_d * (wy2 * lamd - wg2 * md);
            s_gv[tid] = gv_i;
            __syncthreads();
            double gu_tot = gu_i + s_gv[(tid + 1) & 63];

            double dot_gu = scar_dev_coop64_reduce_sum_f64(gu_tot * ui, warp, lane);

            double g_gen_i = (gu_tot - dot_gu * ui) * inv_n;
            g_gen_out_f  = scar_dev_clamp_f64_to_f32(g_gen_i);
            x_rot_out_f  = scar_dev_clamp_f64_to_f32(x_rot);
            gx_rot_out_f = scar_dev_clamp_f64_to_f32(gx_rot);
        }

        d_grad_gen_out[idx] = g_gen_out_f;

        /* 4. Invert/pull back leading H_0(h_prev) via H_0^{-1} = H_0^T = H_1 */
        d_h_prev_out[idx]      = scar_dev_fwht64_2stage_smem(x_rot_out_f, sgn, tid, smem64, 1);
        d_grad_h_prev_out[idx] = scar_dev_fwht64_2stage_smem(gx_rot_out_f, sgn, tid, smem64, 1);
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
    int r_s,
    const uint16_t* d_mix_shells_u16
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
        M_act, d_target, d_cond + d_bus, eff_rs, 0, stream, d_N_active, d_mix_shells_u16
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
    int r_s,
    const uint16_t* d_mix_shells_u16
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
        M_act, d_target, d_in, eff_rs, 0, stream, d_N_active, d_mix_shells_u16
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
            M_act, d_target, d_in, eff_rs, 0, stream, d_N_active, d_mix_shells_u16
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

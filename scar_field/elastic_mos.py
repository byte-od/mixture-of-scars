"""Elastic Capacity Gearshift & Geodesic Mixture-of-Scars (`MoS`) Ternary Specialist Banks (`v9.1-Elastic`).

Implements Zero-Tax Runtime Capacity Switching for `ScarField-Edge` & `ScarField-Core`:
  1. `ElasticCapacityGear`: Switches active symplectic macro-cycles (`1..N`), `S1/S2` geodesic sub-steps,
     perceptual surprise gating, and `MoS` specialist `top_k` mid-session with `Delta = 0 B` change to
     `d_bus` or `KalmanBusState` (`0.0` episodic state loss).
  2. `MoSSymplecticDomainSpecialist` & `MoSGeodesicDomainBank`: Modular `2-bit` ternary (`{-1, 0, +1}`)
     symplectic Cayley geodesic specialists (`"code"`, `"math"`, `"science"`, `"polyglot"`, ...) mounted
     onto the shared `1.000 bpw` Gosset `E_8` crystal:
       - Zero legacy `nn.Linear`, `RMSNorm`, `ReLU`, or `Softmax`.
       - Exact `||h||_2 == 1.000000` unit-sphere preservation via `cayley_woodbury_step`.
       - Exact `0.000000` attach perturbation at `step = 0` (`gamma = 0` -> `V = 0` -> `Phi_0(h) == h`)
         WITH non-zero `step = 1` gradient (`U != 0` asymmetric Lie-algebra saddle breaker!).
       - Exact `0.000000` cross-domain leakage outside each specialist's `C^1` spherical horizon cap.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from scar_codec.binary_format import ScarFieldMmapContainer, save_scarfield_v7_container
from scar_field.cayley_geodesic import (
    _apply_step_mask_where,
    _get_scalar_dt_tensor,
    _invert_and_cayley_adjoint_halfstep,
    _unit_rows_bwd_2e,
    _unit_rows_with_2e_cache,
    c1_spherical_cap_resonance,
    cayley_woodbury_step,
    cayley_woodbury_step_with_gate_deriv,
)
from scar_field.e8_lattice import (
    _pow2_row_scales_2e,
    _scale_global_2e,
    build_harmonic_unit_frame,
    pack_ternary_2bit,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    rational_c1_ternary_riemannian_pullback,
    riemannian_exp_retract_2d,
    unpack_ternary_2bit,
)
import scar_field.triton_kernels as _triton_mod
from scar_field.metal_kernels import (
    _MSL_COMMON_2E_HEADER,
    _MSL_FLOAT_DTYPES,
    _MSL_SUPPORTED,
    _get_dummy_buf,
    msl_halley_spd_inv,
)


_MOS_COMBS_CACHE: Dict[Tuple[int, int, str, Optional[int]], torch.Tensor] = {}
_MOS_SHADER_LOCK = threading.RLock()
_MOS_SHADER_LIB: Any = None


def _build_mos_cayley_source() -> str:
    return _MSL_COMMON_2E_HEADER + r"""
kernel void mos_cayley_inv_step_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* c_in [[buffer(1)]],
    device const int* d_idx [[buffer(2)]],
    device const float* u_t [[buffer(3)]],
    device const float* b_t [[buffer(4)]],
    device const float* g_uu [[buffer(5)]],
    device const float* g_ub [[buffer(6)]],
    device const float* g_bb [[buffer(7)]],
    device const int* r_per_d [[buffer(8)]],
    device float* y_out [[buffer(9)]],
    constant uint& B [[buffer(10)]],
    constant uint& D [[buffer(11)]],
    constant uint& M [[buffer(12)]],
    constant uint& r_max [[buffer(13)]],
    constant float& dt [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint sg_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = tg_id * 4u + sg_id;
    if (row >= B) return;

    int d_val = d_idx[row];
    uint d_i = (d_val >= 0 && uint(d_val) < M) ? uint(d_val) : 0u;
    int r_val = r_per_d[d_i];
    uint r = (r_val > 0 && uint(r_val) <= r_max && uint(r_val) <= 8u) ? uint(r_val) : 0u;
    if (r == 0u) {
        device const float* xr = x_in + size_t(row) * size_t(D);
        device float* yr = y_out + size_t(row) * size_t(D);
        for (uint d = lane; d < D; d += 32u) yr[d] = xr[d];
        return;
    }

    const uint m = 2u * r;
    const float alpha = 0.5f * dt;

    threadgroup float aug[4][16][32];
    threadgroup float c_sm[4][8];
    threadgroup float sm_ux[4][8];
    threadgroup float sm_bx[4][8];
    threadgroup float sm_vec[4][16];
    threadgroup float sm_cu[4][8];
    threadgroup float sm_cb[4][8];

    device const float* c_row = c_in + size_t(row) * size_t(r_max);
    if (lane < r) {
        float cv = c_row[lane];
        uint cab = as_type<uint>(cv) & 0x7FFFFFFFu;
        c_sm[sg_id][lane] = (cab < 0x7F800000u) ? cv : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const float* guu_d = g_uu + size_t(d_i) * size_t(r_max) * size_t(r_max);
    device const float* gub_d = g_ub + size_t(d_i) * size_t(r_max) * size_t(r_max);
    device const float* gbb_d = g_bb + size_t(d_i) * size_t(r_max) * size_t(r_max);

    uint lmax_m = 0u;
    for (uint ri = 0u; ri < m; ++ri) {
        if (lane < m) {
            float qtp = 0.0f;
            if (ri < r) {
                if (lane < r) {
                    qtp = c_sm[sg_id][ri] * gub_d[lane * r_max + ri];
                } else {
                    uint j2 = lane - r;
                    qtp = -c_sm[sg_id][ri] * c_sm[sg_id][j2] * gbb_d[ri * r_max + j2];
                }
            } else {
                uint i2 = ri - r;
                if (lane < r) {
                    qtp = guu_d[i2 * r_max + lane];
                } else {
                    uint j2 = lane - r;
                    qtp = -gub_d[i2 * r_max + j2] * c_sm[sg_id][j2];
                }
            }
            float mv = ((ri == lane) ? 1.0f : 0.0f) + alpha * qtp;
            uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) lmax_m = max(lmax_m, ab);
            aug[sg_id][ri][lane] = (ab < 0x7F800000u) ? mv : ((ri == lane) ? 1.0f : 0.0f);
            aug[sg_id][ri][m + lane] = (ri == lane) ? 1.0f : 0.0f;
        }
    }
    uint max_ab_m = simd_max(lmax_m);
    int e_m = scar_extract_max_exp_from_abs_bits(max_ab_m);
    if (max_ab_m == 0u || e_m != 0) {
        if (lane < m) {
            for (uint ri = 0u; ri < m; ++ri) {
                aug[sg_id][ri][lane] = (max_ab_m == 0u) ? 0.0f : scar_scale_f32_by_exp(aug[sg_id][ri][lane], -e_m, true);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < m; ++k) {
        float col_val = (lane >= k && lane < m) ? fabs(aug[sg_id][lane][k]) : -1.0f;
        float piv_max = simd_max(col_val);
        uint cand_r = (col_val == piv_max && lane >= k && lane < m) ? lane : m;
        uint piv_r = simd_min(cand_r);
        if (piv_r >= m) piv_r = k;

        if (piv_r != k && lane < 2u * m) {
            float tmp = aug[sg_id][k][lane];
            aug[sg_id][k][lane] = aug[sg_id][piv_r][lane];
            aug[sg_id][piv_r][lane] = tmp;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float piv = aug[sg_id][k][k];
        if (fabs(piv) <= 1e-30f) continue;
        float inv_piv = 1.0f / piv;
        if (lane < 2u * m) {
            aug[sg_id][k][lane] *= inv_piv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float piv_row_lane = (lane < 2u * m) ? aug[sg_id][k][lane] : 0.0f;
        for (uint ri = 0u; ri < m; ++ri) {
            if (ri == k) continue;
            float factor = aug[sg_id][ri][k];
            if (lane < 2u * m) {
                aug[sg_id][ri][lane] -= factor * piv_row_lane;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (max_ab_m == 0u || e_m != 0) {
        if (lane < m) {
            for (uint ri = 0u; ri < m; ++ri) {
                float inv_s = aug[sg_id][ri][m + lane];
                aug[sg_id][ri][m + lane] = (max_ab_m == 0u) ? ((ri == lane) ? 1.0f : 0.0f)
                                                            : scar_scale_f32_by_exp(inv_s, -e_m, true);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* x_row = x_in + size_t(row) * size_t(D);
    device float* y_row = y_out + size_t(row) * size_t(D);
    device const float* u_d = u_t + size_t(d_i) * size_t(r_max) * size_t(D);
    device const float* b_d = b_t + size_t(d_i) * size_t(r_max) * size_t(D);

    uint lmax_x = 0u;
    uint lnf_x = 0u;
    float x_loc[4];
    if (D <= 128u) {
        uint t = 0u;
        for (uint d = lane; d < D; d += 32u) {
            float xv = x_row[d];
            x_loc[t++] = xv;
            uint ab = as_type<uint>(xv) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) {
                lmax_x = max(lmax_x, ab);
            } else {
                lnf_x = 1u;
            }
        }
    } else {
        for (uint d = lane; d < D; d += 32u) {
            uint ab = as_type<uint>(x_row[d]) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) {
                lmax_x = max(lmax_x, ab);
            } else {
                lnf_x = 1u;
            }
        }
    }
    uint max_ab_x = simd_max(lmax_x);
    bool has_nf_x = simd_max(lnf_x) != 0u;
    if (max_ab_x == 0u && !has_nf_x) {
        if (D <= 128u) {
            uint t = 0u;
            for (uint d = lane; d < D; d += 32u) y_row[d] = x_loc[t++];
        } else {
            for (uint d = lane; d < D; d += 32u) y_row[d] = x_row[d];
        }
        return;
    }
    int e_x = scar_extract_max_exp_from_abs_bits(max_ab_x);
    const bool scale_x = (max_ab_x != 0u) && (e_x != 0);

    float acc_u[8];
    float acc_b[8];
    for (uint a = 0u; a < r; ++a) {
        acc_u[a] = 0.0f;
        acc_b[a] = 0.0f;
    }
    if (D <= 128u) {
        uint t = 0u;
        for (uint d = lane; d < D; d += 32u) {
            float xv = x_loc[t];
            float xs = scale_x ? scar_scale_f32_preserve_nf(xv, -e_x, true) : xv;
            x_loc[t++] = xs;
            for (uint a = 0u; a < r; ++a) {
                acc_u[a] += u_d[size_t(a) * size_t(D) + size_t(d)] * xs;
                acc_b[a] += b_d[size_t(a) * size_t(D) + size_t(d)] * xs;
            }
        }
    } else {
        for (uint d = lane; d < D; d += 32u) {
            float xv = x_row[d];
            float xs = scale_x ? scar_scale_f32_preserve_nf(xv, -e_x, true) : xv;
            for (uint a = 0u; a < r; ++a) {
                acc_u[a] += u_d[size_t(a) * size_t(D) + size_t(d)] * xs;
                acc_b[a] += b_d[size_t(a) * size_t(D) + size_t(d)] * xs;
            }
        }
    }
    for (uint a = 0u; a < r; ++a) {
        float uxs = simd_sum(acc_u[a]);
        float bxs = simd_sum(acc_b[a]);
        if (lane == 0u) {
            sm_ux[sg_id][a] = uxs;
            sm_bx[sg_id][a] = bxs;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < m) {
        sm_vec[sg_id][lane] = (lane < r)
            ? (c_sm[sg_id][lane] * sm_bx[sg_id][lane])
            : sm_ux[sg_id][lane - r];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < m) {
        float w_val = 0.0f;
        for (uint j = 0u; j < m; ++j) {
            w_val += aug[sg_id][lane][m + j] * sm_vec[sg_id][j];
        }
        if (lane < r) {
            sm_cu[sg_id][lane] = (-2.0f * alpha) * w_val;
        } else {
            uint a = lane - r;
            sm_cb[sg_id][a] = (2.0f * alpha) * c_sm[sg_id][a] * w_val;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float cu_loc[8];
    float cb_loc[8];
    for (uint a = 0u; a < r; ++a) {
        cu_loc[a] = sm_cu[sg_id][a];
        cb_loc[a] = sm_cb[sg_id][a];
    }
    if (D <= 128u) {
        uint t = 0u;
        for (uint d = lane; d < D; d += 32u) {
            float xs = x_loc[t++];
            float delta = 0.0f;
            for (uint a = 0u; a < r; ++a) {
                delta += cu_loc[a] * u_d[size_t(a) * size_t(D) + size_t(d)]
                       + cb_loc[a] * b_d[size_t(a) * size_t(D) + size_t(d)];
            }
            float ys = xs + delta;
            y_row[d] = scale_x ? scar_scale_f32_preserve_nf(ys, e_x, true) : ys;
        }
    } else {
        for (uint d = lane; d < D; d += 32u) {
            float xv = x_row[d];
            float xs = scale_x ? scar_scale_f32_preserve_nf(xv, -e_x, true) : xv;
            float delta = 0.0f;
            for (uint a = 0u; a < r; ++a) {
                delta += cu_loc[a] * u_d[size_t(a) * size_t(D) + size_t(d)]
                       + cb_loc[a] * b_d[size_t(a) * size_t(D) + size_t(d)];
            }
            float ys = xs + delta;
            y_row[d] = scale_x ? scar_scale_f32_preserve_nf(ys, e_x, true) : ys;
        }
    }
}

kernel void mos_cayley_inv_deriv_step_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* c_base [[buffer(1)]],
    device const float* gate_in [[buffer(2)]],
    device const int* d_idx [[buffer(3)]],
    device const float* u_t [[buffer(4)]],
    device const float* b_t [[buffer(5)]],
    device const float* g_uu [[buffer(6)]],
    device const float* g_ub [[buffer(7)]],
    device const float* g_bb [[buffer(8)]],
    device const int* r_per_d [[buffer(9)]],
    device const float* x_dot [[buffer(10)]],
    device const float* c_dot [[buffer(11)]],
    device float* y_out [[buffer(12)]],
    device float* dy_self_out [[buffer(13)]],
    device float* y_dot_out [[buffer(14)]],
    constant uint& B [[buffer(15)]],
    constant uint& D [[buffer(16)]],
    constant uint& M [[buffer(17)]],
    constant uint& r_max [[buffer(18)]],
    constant uint& K_dot [[buffer(19)]],
    constant float& dt [[buffer(20)]],
    constant uint& flags [[buffer(21)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint sg_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = tg_id * 4u + sg_id;
    if (row >= B) return;

    const bool need_self = (flags & 1u) != 0u;
    const bool has_xdot = (flags & 2u) != 0u;
    const bool has_cdot = (flags & 4u) != 0u;

    int d_val = d_idx[row];
    uint d_i = (d_val >= 0 && uint(d_val) < M) ? uint(d_val) : 0u;
    int r_val = r_per_d[d_i];
    uint r = (r_val > 0 && uint(r_val) <= r_max && uint(r_val) <= 8u) ? uint(r_val) : 0u;
    if (r == 0u) {
        device const float* xr = x_in + size_t(row) * size_t(D);
        device float* yr = y_out + size_t(row) * size_t(D);
        for (uint d = lane; d < D; d += 32u) yr[d] = xr[d];
        if (need_self) {
            device float* dyr = dy_self_out + size_t(row) * size_t(D);
            for (uint d = lane; d < D; d += 32u) dyr[d] = 0.0f;
        }
        for (uint k = 0u; k < K_dot; ++k) {
            device const float* xdr = x_dot + (size_t(row) * size_t(K_dot) + size_t(k)) * size_t(D);
            device float* ydr = y_dot_out + (size_t(row) * size_t(K_dot) + size_t(k)) * size_t(D);
            for (uint d = lane; d < D; d += 32u) ydr[d] = has_xdot ? xdr[d] : 0.0f;
        }
        return;
    }

    const uint m = 2u * r;
    const float alpha = 0.5f * dt;
    float gf = gate_in[row];
    uint g_ab = as_type<uint>(gf) & 0x7FFFFFFFu;
    if (g_ab >= 0x7F800000u) gf = 0.0f;

    threadgroup float aug[4][16][32];
    threadgroup float c_sm[4][8];
    threadgroup float cb_sm[4][8];
    threadgroup float sm_ux[4][8];
    threadgroup float sm_bx[4][8];
    threadgroup float sm_umid[4][8];
    threadgroup float sm_bmid[4][8];
    threadgroup float sm_su[4][8];
    threadgroup float sm_sb[4][8];
    threadgroup float sm_vec[4][16];
    threadgroup float sm_cu[4][8];
    threadgroup float sm_cb[4][8];

    device const float* cbase_row = c_base + size_t(row) * size_t(r_max);
    if (lane < r) {
        float cbv = cbase_row[lane];
        uint cab = as_type<uint>(cbv) & 0x7FFFFFFFu;
        float cbf = (cab < 0x7F800000u) ? cbv : 0.0f;
        cb_sm[sg_id][lane] = cbf;
        c_sm[sg_id][lane] = (gf != 0.0f) ? (gf * cbf) : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const float* guu_d = g_uu + size_t(d_i) * size_t(r_max) * size_t(r_max);
    device const float* gub_d = g_ub + size_t(d_i) * size_t(r_max) * size_t(r_max);
    device const float* gbb_d = g_bb + size_t(d_i) * size_t(r_max) * size_t(r_max);

    uint lmax_m = 0u;
    for (uint ri = 0u; ri < m; ++ri) {
        if (lane < m) {
            float qtp = 0.0f;
            if (ri < r) {
                if (lane < r) {
                    qtp = c_sm[sg_id][ri] * gub_d[lane * r_max + ri];
                } else {
                    uint j2 = lane - r;
                    qtp = -c_sm[sg_id][ri] * c_sm[sg_id][j2] * gbb_d[ri * r_max + j2];
                }
            } else {
                uint i2 = ri - r;
                if (lane < r) {
                    qtp = guu_d[i2 * r_max + lane];
                } else {
                    uint j2 = lane - r;
                    qtp = -gub_d[i2 * r_max + j2] * c_sm[sg_id][j2];
                }
            }
            float mv = ((ri == lane) ? 1.0f : 0.0f) + alpha * qtp;
            uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) lmax_m = max(lmax_m, ab);
            aug[sg_id][ri][lane] = (ab < 0x7F800000u) ? mv : ((ri == lane) ? 1.0f : 0.0f);
            aug[sg_id][ri][m + lane] = (ri == lane) ? 1.0f : 0.0f;
        }
    }
    uint max_ab_m = simd_max(lmax_m);
    int e_m = scar_extract_max_exp_from_abs_bits(max_ab_m);
    if (max_ab_m == 0u || e_m != 0) {
        if (lane < m) {
            for (uint ri = 0u; ri < m; ++ri) {
                aug[sg_id][ri][lane] = (max_ab_m == 0u) ? 0.0f : scar_scale_f32_by_exp(aug[sg_id][ri][lane], -e_m, true);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < m; ++k) {
        float col_val = (lane >= k && lane < m) ? fabs(aug[sg_id][lane][k]) : -1.0f;
        float piv_max = simd_max(col_val);
        uint cand_r = (col_val == piv_max && lane >= k && lane < m) ? lane : m;
        uint piv_r = simd_min(cand_r);
        if (piv_r >= m) piv_r = k;

        if (piv_r != k && lane < 2u * m) {
            float tmp = aug[sg_id][k][lane];
            aug[sg_id][k][lane] = aug[sg_id][piv_r][lane];
            aug[sg_id][piv_r][lane] = tmp;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float piv = aug[sg_id][k][k];
        if (fabs(piv) <= 1e-30f) continue;
        float inv_piv = 1.0f / piv;
        if (lane < 2u * m) {
            aug[sg_id][k][lane] *= inv_piv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float piv_row_lane = (lane < 2u * m) ? aug[sg_id][k][lane] : 0.0f;
        for (uint ri = 0u; ri < m; ++ri) {
            if (ri == k) continue;
            float factor = aug[sg_id][ri][k];
            if (lane < 2u * m) {
                aug[sg_id][ri][lane] -= factor * piv_row_lane;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (max_ab_m == 0u || e_m != 0) {
        if (lane < m) {
            for (uint ri = 0u; ri < m; ++ri) {
                float inv_s = aug[sg_id][ri][m + lane];
                aug[sg_id][ri][m + lane] = (max_ab_m == 0u) ? ((ri == lane) ? 1.0f : 0.0f)
                                                            : scar_scale_f32_by_exp(inv_s, -e_m, true);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* x_row = x_in + size_t(row) * size_t(D);
    device float* y_row = y_out + size_t(row) * size_t(D);
    device const float* u_d = u_t + size_t(d_i) * size_t(r_max) * size_t(D);
    device const float* b_d = b_t + size_t(d_i) * size_t(r_max) * size_t(D);

    uint lmax_x = 0u;
    uint lnf_x = 0u;
    float x_loc[4];
    if (D <= 128u) {
        uint t = 0u;
        for (uint d = lane; d < D; d += 32u) {
            float xv = x_row[d];
            x_loc[t++] = xv;
            uint ab = as_type<uint>(xv) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) {
                lmax_x = max(lmax_x, ab);
            } else {
                lnf_x = 1u;
            }
        }
    } else {
        for (uint d = lane; d < D; d += 32u) {
            uint ab = as_type<uint>(x_row[d]) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) {
                lmax_x = max(lmax_x, ab);
            } else {
                lnf_x = 1u;
            }
        }
    }
    uint max_ab_x = simd_max(lmax_x);
    bool has_nf_x = simd_max(lnf_x) != 0u;
    int e_x = scar_extract_max_exp_from_abs_bits(max_ab_x);
    const bool scale_x = (max_ab_x != 0u) && (e_x != 0);

    if (max_ab_x == 0u && !has_nf_x) {
        if (D <= 128u) {
            uint t = 0u;
            for (uint d = lane; d < D; d += 32u) y_row[d] = x_loc[t++];
        } else {
            for (uint d = lane; d < D; d += 32u) y_row[d] = x_row[d];
        }
        if (lane < r) {
            sm_ux[sg_id][lane] = 0.0f;
            sm_bx[sg_id][lane] = 0.0f;
            sm_umid[sg_id][lane] = 0.0f;
            sm_bmid[sg_id][lane] = 0.0f;
        }
        if (need_self) {
            device float* dyr = dy_self_out + size_t(row) * size_t(D);
            for (uint d = lane; d < D; d += 32u) dyr[d] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float acc_u[8];
        float acc_b[8];
        for (uint a = 0u; a < r; ++a) {
            acc_u[a] = 0.0f;
            acc_b[a] = 0.0f;
        }
        if (D <= 128u) {
            uint t = 0u;
            for (uint d = lane; d < D; d += 32u) {
                float xv = x_loc[t];
                float xs = scale_x ? scar_scale_f32_preserve_nf(xv, -e_x, true) : xv;
                x_loc[t++] = xs;
                for (uint a = 0u; a < r; ++a) {
                    acc_u[a] += u_d[size_t(a) * size_t(D) + size_t(d)] * xs;
                    acc_b[a] += b_d[size_t(a) * size_t(D) + size_t(d)] * xs;
                }
            }
        } else {
            for (uint d = lane; d < D; d += 32u) {
                float xv = x_row[d];
                float xs = scale_x ? scar_scale_f32_preserve_nf(xv, -e_x, true) : xv;
                for (uint a = 0u; a < r; ++a) {
                    acc_u[a] += u_d[size_t(a) * size_t(D) + size_t(d)] * xs;
                    acc_b[a] += b_d[size_t(a) * size_t(D) + size_t(d)] * xs;
                }
            }
        }
        for (uint a = 0u; a < r; ++a) {
            float uxs = simd_sum(acc_u[a]);
            float bxs = simd_sum(acc_b[a]);
            if (lane == 0u) {
                sm_ux[sg_id][a] = uxs;
                sm_bx[sg_id][a] = bxs;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < m) {
            sm_vec[sg_id][lane] = (lane < r)
                ? (c_sm[sg_id][lane] * sm_bx[sg_id][lane])
                : sm_ux[sg_id][lane - r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < m) {
            float w_val = 0.0f;
            for (uint j = 0u; j < m; ++j) {
                w_val += aug[sg_id][lane][m + j] * sm_vec[sg_id][j];
            }
            if (lane < r) {
                sm_cu[sg_id][lane] = (-2.0f * alpha) * w_val;
            } else {
                uint a = lane - r;
                sm_cb[sg_id][a] = (2.0f * alpha) * c_sm[sg_id][a] * w_val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float cu_loc[8];
        float cb_loc[8];
        for (uint a = 0u; a < r; ++a) {
            cu_loc[a] = sm_cu[sg_id][a];
            cb_loc[a] = sm_cb[sg_id][a];
        }
        if (D <= 128u) {
            uint t = 0u;
            for (uint d = lane; d < D; d += 32u) {
                float xs = x_loc[t++];
                float delta = 0.0f;
                for (uint a = 0u; a < r; ++a) {
                    delta += cu_loc[a] * u_d[size_t(a) * size_t(D) + size_t(d)]
                           + cb_loc[a] * b_d[size_t(a) * size_t(D) + size_t(d)];
                }
                float ys = xs + delta;
                y_row[d] = scale_x ? scar_scale_f32_preserve_nf(ys, e_x, true) : ys;
            }
        } else {
            for (uint d = lane; d < D; d += 32u) {
                float xv = x_row[d];
                float xs = scale_x ? scar_scale_f32_preserve_nf(xv, -e_x, true) : xv;
                float delta = 0.0f;
                for (uint a = 0u; a < r; ++a) {
                    delta += cu_loc[a] * u_d[size_t(a) * size_t(D) + size_t(d)]
                           + cb_loc[a] * b_d[size_t(a) * size_t(D) + size_t(d)];
                }
                float ys = xs + delta;
                y_row[d] = scale_x ? scar_scale_f32_preserve_nf(ys, e_x, true) : ys;
            }
        }

        if (lane < r) {
            float du = 0.0f;
            float db = 0.0f;
            for (uint b = 0u; b < r; ++b) {
                float cub = sm_cu[sg_id][b];
                float cbb = sm_cb[sg_id][b];
                du += guu_d[lane * r_max + b] * cub + gub_d[lane * r_max + b] * cbb;
                db += gub_d[b * r_max + lane] * cub + gbb_d[lane * r_max + b] * cbb;
            }
            sm_umid[sg_id][lane] = sm_ux[sg_id][lane] + 0.5f * du;
            sm_bmid[sg_id][lane] = sm_bx[sg_id][lane] + 0.5f * db;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (need_self) {
            if (lane < r) {
                float cbl = cb_sm[sg_id][lane];
                sm_su[sg_id][lane] = (-2.0f * alpha) * cbl * sm_bmid[sg_id][lane];
                sm_sb[sg_id][lane] = (2.0f * alpha) * cbl * sm_umid[sg_id][lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < m) {
                float s_val = 0.0f;
                if (lane < r) {
                    for (uint b = 0u; b < r; ++b) {
                        s_val += gub_d[b * r_max + lane] * sm_su[sg_id][b]
                               + gbb_d[lane * r_max + b] * sm_sb[sg_id][b];
                    }
                    sm_vec[sg_id][lane] = c_sm[sg_id][lane] * s_val;
                } else {
                    uint a = lane - r;
                    for (uint b = 0u; b < r; ++b) {
                        s_val += guu_d[a * r_max + b] * sm_su[sg_id][b]
                               + gub_d[a * r_max + b] * sm_sb[sg_id][b];
                    }
                    sm_vec[sg_id][lane] = s_val;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < m) {
                float w_zs = 0.0f;
                for (uint j = 0u; j < m; ++j) {
                    w_zs += aug[sg_id][lane][m + j] * sm_vec[sg_id][j];
                }
                if (lane < r) {
                    sm_cu[sg_id][lane] = sm_su[sg_id][lane] - alpha * w_zs;
                } else {
                    uint a = lane - r;
                    sm_cb[sg_id][a] = sm_sb[sg_id][a] + alpha * c_sm[sg_id][a] * w_zs;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            device float* dy_row = dy_self_out + size_t(row) * size_t(D);
            for (uint a = 0u; a < r; ++a) {
                cu_loc[a] = sm_cu[sg_id][a];
                cb_loc[a] = sm_cb[sg_id][a];
            }
            for (uint d = lane; d < D; d += 32u) {
                float ds = 0.0f;
                for (uint a = 0u; a < r; ++a) {
                    ds += cu_loc[a] * u_d[size_t(a) * size_t(D) + size_t(d)]
                        + cb_loc[a] * b_d[size_t(a) * size_t(D) + size_t(d)];
                }
                dy_row[d] = (max_ab_x == 0u) ? ds : scar_scale_f32_preserve_nf(ds, e_x, true);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (K_dot == 0u) return;

    if (lane < r && max_ab_x != 0u && e_x != 0) {
        sm_umid[sg_id][lane] = scar_scale_f32_preserve_nf(sm_umid[sg_id][lane], e_x, true);
        sm_bmid[sg_id][lane] = scar_scale_f32_preserve_nf(sm_bmid[sg_id][lane], e_x, true);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < K_dot; ++k) {
        device const float* xd_row = x_dot + (size_t(row) * size_t(K_dot) + size_t(k)) * size_t(D);
        device float* yd_row = y_dot_out + (size_t(row) * size_t(K_dot) + size_t(k)) * size_t(D);

        if (has_xdot) {
            float acc_u[8];
            float acc_b[8];
            for (uint a = 0u; a < r; ++a) {
                acc_u[a] = 0.0f;
                acc_b[a] = 0.0f;
            }
            for (uint d = lane; d < D; d += 32u) {
                float xdv = xd_row[d];
                for (uint a = 0u; a < r; ++a) {
                    acc_u[a] += u_d[size_t(a) * size_t(D) + size_t(d)] * xdv;
                    acc_b[a] += b_d[size_t(a) * size_t(D) + size_t(d)] * xdv;
                }
            }
            for (uint a = 0u; a < r; ++a) {
                float uxs = simd_sum(acc_u[a]);
                float bxs = simd_sum(acc_b[a]);
                if (lane == 0u) {
                    sm_ux[sg_id][a] = uxs;
                    sm_bx[sg_id][a] = bxs;
                }
            }
        } else if (lane < r) {
            sm_ux[sg_id][lane] = 0.0f;
            sm_bx[sg_id][lane] = 0.0f;
        }

        if (has_cdot && lane < r) {
            float cd = c_dot[(size_t(row) * size_t(K_dot) + size_t(k)) * size_t(r_max) + size_t(lane)];
            uint cab = as_type<uint>(cd) & 0x7FFFFFFFu;
            float cdf = (cab < 0x7F800000u) ? cd : 0.0f;
            sm_su[sg_id][lane] = (-2.0f * alpha) * cdf * sm_bmid[sg_id][lane];
            sm_sb[sg_id][lane] = (2.0f * alpha) * cdf * sm_umid[sg_id][lane];
        } else if (lane < r) {
            sm_su[sg_id][lane] = 0.0f;
            sm_sb[sg_id][lane] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < m) {
            if (lane < r) {
                float sum = 2.0f * sm_bx[sg_id][lane];
                if (has_cdot) {
                    for (uint b = 0u; b < r; ++b) {
                        sum += gub_d[b * r_max + lane] * sm_su[sg_id][b]
                             + gbb_d[lane * r_max + b] * sm_sb[sg_id][b];
                    }
                }
                sm_vec[sg_id][lane] = c_sm[sg_id][lane] * sum;
            } else {
                uint a = lane - r;
                float sum = 2.0f * sm_ux[sg_id][a];
                if (has_cdot) {
                    for (uint b = 0u; b < r; ++b) {
                        sum += guu_d[a * r_max + b] * sm_su[sg_id][b]
                             + gub_d[a * r_max + b] * sm_sb[sg_id][b];
                    }
                }
                sm_vec[sg_id][lane] = sum;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < m) {
            float w_rk = 0.0f;
            for (uint j = 0u; j < m; ++j) {
                w_rk += aug[sg_id][lane][m + j] * sm_vec[sg_id][j];
            }
            if (lane < r) {
                sm_cu[sg_id][lane] = sm_su[sg_id][lane] - alpha * w_rk;
            } else {
                uint a = lane - r;
                sm_cb[sg_id][a] = sm_sb[sg_id][a] + alpha * c_sm[sg_id][a] * w_rk;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float cu_loc[8];
        float cb_loc[8];
        for (uint a = 0u; a < r; ++a) {
            cu_loc[a] = sm_cu[sg_id][a];
            cb_loc[a] = sm_cb[sg_id][a];
        }
        for (uint d = lane; d < D; d += 32u) {
            float xdv = has_xdot ? xd_row[d] : 0.0f;
            float delta = 0.0f;
            for (uint a = 0u; a < r; ++a) {
                delta += cu_loc[a] * u_d[size_t(a) * size_t(D) + size_t(d)]
                       + cb_loc[a] * b_d[size_t(a) * size_t(D) + size_t(d)];
            }
            yd_row[d] = xdv + delta;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


def _get_mos_shader_lib() -> Any:
    global _MOS_SHADER_LIB
    lib = _MOS_SHADER_LIB
    if lib is not None:
        return lib
    with _MOS_SHADER_LOCK:
        if _MOS_SHADER_LIB is None:
            _MOS_SHADER_LIB = torch.mps.compile_shader(_build_mos_cayley_source())
        return _MOS_SHADER_LIB


@torch.no_grad()
def _mos_cayley_inv_step(
    x: torch.Tensor,
    c: torch.Tensor,
    d_idx: torch.Tensor,
    u_t_stk: torch.Tensor,
    b_t_stk: torch.Tensor,
    g_uu: torch.Tensor,
    g_ub: torch.Tensor,
    g_bb: torch.Tensor,
    r_per_d: torch.Tensor,
    dt: float = -1.0,
    step_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused factored-Gram Cayley step (`1` Metal dispatch for `r_max <= 8`, fused Triton on CUDA `r_max <= 16`)."""
    if x.numel() == 0:
        return x.clone()
    orig_dtype = x.dtype
    b_cnt = int(x.shape[0])
    d_dim = int(x.shape[1])
    m_cnt = int(u_t_stk.shape[0])
    r_max = int(c.shape[1])
    if x.device.type == "mps" and _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and r_max <= 8:
        fmax_m = float(torch.finfo(torch.float32).max)
        xf_raw = torch.nan_to_num(x.detach().float(), nan=0.0, posinf=fmax_m, neginf=-fmax_m)
        amax_x = xf_raw.abs().amax(dim=-1, keepdim=True)
        need_sx = amax_x > 1e15
        sx1, sx2, iz_x = _pow2_row_scales_2e(amax_x)
        sx1 = torch.where(need_sx, sx1, torch.ones_like(sx1))
        sx2 = torch.where(need_sx, sx2, torch.ones_like(sx2))
        xf = torch.where(iz_x, torch.zeros_like(xf_raw), (xf_raw * sx1) * sx2).contiguous()
        cf = torch.nan_to_num(c.detach().float(), nan=0.0, posinf=1e6, neginf=-1e6).contiguous()
        di = d_idx.detach().to(torch.int32).contiguous()
        y_out = torch.empty((b_cnt, d_dim), dtype=torch.float32, device=xf.device)
        n_tg = (b_cnt + 3) // 4
        lib = _get_mos_shader_lib()
        lib.mos_cayley_inv_step_kernel(
            xf,
            cf,
            di,
            u_t_stk,
            b_t_stk,
            g_uu,
            g_ub,
            g_bb,
            r_per_d,
            y_out,
            int(b_cnt),
            int(d_dim),
            int(m_cnt),
            int(r_max),
            float(dt),
            threads=(n_tg * 128, 1, 1),
            group_size=(128, 1, 1),
        )
        y_unsc = torch.where(iz_x, torch.zeros_like(y_out), (y_out / sx1) / sx2)
        y_clean = torch.nan_to_num(y_unsc, nan=0.0, posinf=fmax_m, neginf=-fmax_m)
        y_res = _apply_step_mask_where(y_clean, xf_raw, step_mask)
        return y_res.to(orig_dtype)
    d_long = d_idx.long()
    u_b = u_t_stk[d_long].transpose(-2, -1)
    c_clean = torch.nan_to_num(c.float(), nan=0.0, posinf=1e6, neginf=-1e6)
    v_b = b_t_stk[d_long].transpose(-2, -1) * c_clean.unsqueeze(1)
    dt_arg: Union[float, torch.Tensor] = (
        _get_scalar_dt_tensor(x.device, float(dt)) if x.device.type == "cuda" else float(dt)
    )
    if x.device.type == "cuda" and 1 <= r_max <= 16:
        fn_tri = getattr(_triton_mod, "triton_cayley_woodbury_step", None)
        if fn_tri is not None:
            res_tri = fn_tri(x.float(), u_b, v_b, dt_arg, step_mask=step_mask)
            if res_tri is not None:
                return res_tri.to(orig_dtype)
    return cayley_woodbury_step(x.float(), u_b, v_b, dt=dt_arg, step_mask=step_mask).to(orig_dtype)


@torch.no_grad()
def _mos_cayley_inv_deriv_step(
    x: torch.Tensor,
    c_base: torch.Tensor,
    gate: torch.Tensor,
    d_idx: torch.Tensor,
    u_t_stk: torch.Tensor,
    b_t_stk: torch.Tensor,
    g_uu: torch.Tensor,
    g_ub: torch.Tensor,
    g_bb: torch.Tensor,
    r_per_d: torch.Tensor,
    dt: float = -1.0,
    need_self: bool = True,
    x_dot: Optional[torch.Tensor] = None,
    c_dot: Optional[torch.Tensor] = None,
    step_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused factored-Gram Cayley + analytic gate/state Jacobian step (`1` Metal dispatch / fused Triton on CUDA)."""
    orig_dtype = x.dtype
    b_cnt = int(x.shape[0])
    d_dim = int(x.shape[1])
    m_cnt = int(u_t_stk.shape[0])
    r_max = int(c_base.shape[1])
    k_dot = (
        int(x_dot.shape[1])
        if x_dot is not None
        else (int(c_dot.shape[1]) if c_dot is not None else 0)
    )
    if x.numel() == 0:
        dy_0 = torch.zeros_like(x) if need_self else None
        yd_0 = torch.empty((0, k_dot, d_dim), dtype=orig_dtype, device=x.device) if k_dot > 0 else None
        return x.clone(), dy_0, yd_0

    if x.device.type == "mps" and _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and r_max <= 8:
        xf = x.detach().float().contiguous()
        cbf = c_base.detach().float().contiguous()
        gf = gate.detach().float().contiguous()
        di = d_idx.detach().to(torch.int32).contiguous()
        y_out = torch.empty((b_cnt, d_dim), dtype=torch.float32, device=xf.device)
        dy_out = (
            torch.empty((b_cnt, d_dim), dtype=torch.float32, device=xf.device)
            if need_self
            else _get_dummy_buf(xf.device, torch.float32)
        )
        has_xdot = x_dot is not None and k_dot > 0
        has_cdot = c_dot is not None and k_dot > 0
        xd_buf = (
            x_dot.detach().float().contiguous()
            if has_xdot
            else _get_dummy_buf(xf.device, torch.float32)
        )
        cd_buf = (
            c_dot.detach().float().contiguous()
            if has_cdot
            else _get_dummy_buf(xf.device, torch.float32)
        )
        yd_out = (
            torch.empty((b_cnt, k_dot, d_dim), dtype=torch.float32, device=xf.device)
            if k_dot > 0
            else _get_dummy_buf(xf.device, torch.float32)
        )
        flags = (1 if need_self else 0) | (2 if has_xdot else 0) | (4 if has_cdot else 0)
        n_tg = (b_cnt + 3) // 4
        lib = _get_mos_shader_lib()
        lib.mos_cayley_inv_deriv_step_kernel(
            xf,
            cbf,
            gf,
            di,
            u_t_stk,
            b_t_stk,
            g_uu,
            g_ub,
            g_bb,
            r_per_d,
            xd_buf,
            cd_buf,
            y_out,
            dy_out,
            yd_out,
            int(b_cnt),
            int(d_dim),
            int(m_cnt),
            int(r_max),
            int(k_dot),
            float(dt),
            int(flags),
            threads=(n_tg * 128, 1, 1),
            group_size=(128, 1, 1),
        )
        if step_mask is not None:
            y_out = _apply_step_mask_where(y_out, xf, step_mask)
            if need_self:
                dy_out = _apply_step_mask_where(dy_out, torch.zeros_like(dy_out), step_mask)
            if k_dot > 0:
                xd_orig = xd_buf if has_xdot else torch.zeros_like(yd_out)
                yd_out = _apply_step_mask_where(yd_out, xd_orig, step_mask.reshape(b_cnt, 1, 1))
        return (
            y_out.to(orig_dtype),
            dy_out.to(orig_dtype) if need_self else None,
            yd_out.to(orig_dtype) if k_dot > 0 else None,
        )

    d_long = d_idx.long()
    u_b = u_t_stk[d_long].transpose(-2, -1)
    b_b = b_t_stk[d_long].transpose(-2, -1)
    vb = b_b * c_base.float().unsqueeze(1)
    vd_ext = (b_b.unsqueeze(1) * c_dot.float().unsqueeze(2)) if (c_dot is not None and k_dot > 0) else None
    dt_arg: Union[float, torch.Tensor] = (
        _get_scalar_dt_tensor(x.device, float(dt)) if x.device.type == "cuda" else float(dt)
    )
    if x.device.type == "cuda" and 1 <= r_max <= 16 and k_dot == 0:
        fn_deriv = getattr(_triton_mod, "triton_cayley_woodbury_deriv_step", None)
        if fn_deriv is not None:
            eps_g = 9.094947017729282e-13
            g_row = gate.float().reshape(b_cnt)
            g_row = torch.where(torch.isfinite(g_row), g_row, torch.zeros_like(g_row))
            g_probe = torch.where(g_row.abs() <= eps_g, torch.full_like(g_row, eps_g), g_row)
            dt_probe = g_probe * float(dt)
            res_d = fn_deriv(x.float(), u_b, vb, dt_probe, step_mask=step_mask)
            if res_d is not None:
                fmax_c = float(torch.finfo(torch.float32).max)
                xf_clean = torch.nan_to_num(x.float(), nan=0.0, posinf=fmax_c, neginf=-fmax_c)
                y_d = torch.where((g_row == 0.0).unsqueeze(-1), xf_clean, res_d[0].float())
                dy_d = (res_d[1].float() * (1.0 / g_probe).unsqueeze(-1)) if need_self else None
                if step_mask is not None:
                    y_d = _apply_step_mask_where(y_d, xf_clean, step_mask)
                    if dy_d is not None:
                        dy_d = _apply_step_mask_where(dy_d, torch.zeros_like(dy_d), step_mask)
                return y_d.to(orig_dtype), (dy_d.to(orig_dtype) if dy_d is not None else None), None
    y, dy_self, y_dot, _ = cayley_woodbury_step_with_gate_deriv(
        x.float(),
        u_b,
        vb,
        gate.float(),
        dt=dt_arg,
        x_dot=x_dot.float() if x_dot is not None else None,
        v_dot_extra=vd_ext,
        step_mask=step_mask,
        need_m_inv=False,
    )
    return (
        y.to(orig_dtype),
        dy_self.to(orig_dtype) if need_self else None,
        y_dot.to(orig_dtype) if (y_dot is not None and k_dot > 0) else None,
    )


@torch.no_grad()
def _solve_closed_form_2x2(
    j_mat: torch.Tensor,
    r_vec: torch.Tensor,
    mu_vec: torch.Tensor,
) -> torch.Tensor:
    """Cancellation-free closed-form `2x2` Cramer damped normal-equation solve with Tikhonov ridge guard."""
    j_fin = torch.where(torch.isfinite(j_mat), j_mat, torch.zeros_like(j_mat))
    r_fin = torch.where(torch.isfinite(r_vec), r_vec, torch.zeros_like(r_vec))
    j_sc = j_fin.abs().amax(dim=(-2, -1)).clamp(min=1e-6)
    inv_sc = 1.0 / j_sc
    jn = j_fin * inv_sc.view(-1, 1, 1)
    rn = r_fin * inv_sc.unsqueeze(-1)
    mu_eff = (mu_vec * (inv_sc * inv_sc)).clamp(min=1e-7)

    j00 = jn[:, 0, 0]
    j01 = jn[:, 0, 1]
    j10 = jn[:, 1, 0]
    j11 = jn[:, 1, 1]
    r0 = rn[:, 0]
    r1 = rn[:, 1]

    s0 = j00 * j00 + j10 * j10
    s1 = j01 * j01 + j11 * j11
    a00 = s0 + mu_eff
    a11 = s1 + mu_eff
    a01 = j00 * j01 + j10 * j11
    b0 = -(j00 * r0 + j10 * r1)
    b1 = -(j01 * r0 + j11 * r1)

    cross = j00 * j11 - j01 * j10
    det_exact = cross * cross + mu_eff * (s0 + s1) + mu_eff * mu_eff
    bad_det = (~torch.isfinite(det_exact)) | (det_exact <= 1e-12 * (a00 * a11 + 1e-24))
    delta_ridge = torch.maximum(torch.full_like(a00, 1e-6), 1e-4 * (a00 + a11))
    a00_eff = torch.where(bad_det, a00 + delta_ridge, a00)
    a11_eff = torch.where(bad_det, a11 + delta_ridge, a11)
    det_eff = torch.where(
        bad_det,
        (a00_eff * a11_eff - a01 * a01).clamp(min=1e-12),
        det_exact.clamp(min=1e-24),
    )
    inv_det = 1.0 / det_eff
    dg0 = (a11_eff * b0 - a01 * b1) * inv_det
    dg1 = (a00_eff * b1 - a01 * b0) * inv_det
    dg = torch.stack((dg0, dg1), dim=-1)
    return torch.where(torch.isfinite(dg), dg, torch.zeros_like(dg))


@torch.no_grad()
def _solve_spd_cholesky_device(a_sys: torch.Tensor, rhs: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Pure device batched Cholesky SPD solve (0 host syncs, 0 `torch.linalg.solve` fallback)."""
    d_m = int(a_sys.shape[-1])
    row_idx = torch.arange(d_m, device=dev)
    l_cols: List[torch.Tensor] = []
    for k in range(d_m):
        if k == 0:
            diag_k = a_sys[:, 0, 0].clamp(min=1e-12).sqrt()
            col_k = a_sys[:, :, 0] / diag_k.unsqueeze(-1)
        else:
            prev = torch.stack(l_cols, dim=-1)
            prev_k = prev[:, k, :]
            diag_k = (a_sys[:, k, k] - (prev_k * prev_k).sum(dim=-1)).clamp(min=1e-12).sqrt()
            rem_dot = torch.bmm(prev, prev_k.unsqueeze(-1)).squeeze(-1)
            col_k = (a_sys[:, :, k] - rem_dot) / diag_k.unsqueeze(-1)
        col_k = torch.where((row_idx > k).unsqueeze(0), col_k, torch.zeros_like(col_k))
        col_k = torch.where((row_idx == k).unsqueeze(0), diag_k.unsqueeze(-1), col_k)
        l_cols.append(col_k)
    l_mat = torch.stack(l_cols, dim=-1)
    y_cols: List[torch.Tensor] = []
    for k in range(d_m):
        if k == 0:
            yk = rhs[:, 0] / l_mat[:, 0, 0].clamp(min=1e-12)
        else:
            y_prev = torch.stack(y_cols, dim=-1)
            yk = (rhs[:, k] - (l_mat[:, k, :k] * y_prev).sum(dim=-1)) / l_mat[:, k, k].clamp(min=1e-12)
        y_cols.append(yk)
    y_vec = torch.stack(y_cols, dim=-1)
    x_cols: List[Optional[torch.Tensor]] = [None] * d_m
    for k in range(d_m - 1, -1, -1):
        if k == d_m - 1:
            xk = y_vec[:, k] / l_mat[:, k, k].clamp(min=1e-12)
        else:
            x_tail = torch.stack([x_cols[j] for j in range(k + 1, d_m)], dim=-1)  # type: ignore[misc]
            xk = (y_vec[:, k] - (l_mat[:, k + 1 :, k] * x_tail).sum(dim=-1)) / l_mat[:, k, k].clamp(min=1e-12)
        x_cols[k] = xk
    return torch.stack(x_cols, dim=-1)  # type: ignore[arg-type]


@torch.no_grad()
def _solve_lm_normal_eq(
    j_mat: torch.Tensor,
    r_vec: torch.Tensor,
    mu_vec: torch.Tensor,
    eye_mat: torch.Tensor,
) -> torch.Tensor:
    """Zero-Sync device normal-equation solve (`2x2` closed-form Cramer or `k >= 3` MSL/Cholesky)."""
    d_m = int(j_mat.shape[-1])
    if d_m == 2:
        return _solve_closed_form_2x2(j_mat, r_vec, mu_vec)
    dev = j_mat.device
    j_fin = torch.where(torch.isfinite(j_mat), j_mat, torch.zeros_like(j_mat))
    r_fin = torch.where(torch.isfinite(r_vec), r_vec, torch.zeros_like(r_vec))
    j_sc = j_fin.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    jn = j_fin / j_sc
    rn = r_fin / j_sc.squeeze(-1)
    jt = jn.transpose(-2, -1)
    s_sq = (j_sc.squeeze(-1).squeeze(-1) ** 2).clamp(min=1e-12)
    mu_eff = (mu_vec / s_sq).clamp(min=1e-7)
    a_sys = torch.matmul(jt, jn) + mu_eff.view(-1, 1, 1) * eye_mat.unsqueeze(0)
    jtr = torch.matmul(jt, rn.unsqueeze(-1))
    if dev.type == "mps" and _MSL_SUPPORTED and 1 <= d_m <= 64:
        a_inv = msl_halley_spd_inv(a_sys)
        dg_out = torch.matmul(a_inv, -jtr).squeeze(-1)
    else:
        dg_out = _solve_spd_cholesky_device(a_sys, -jtr.squeeze(-1), dev)
    return torch.where(torch.isfinite(dg_out), dg_out, torch.zeros_like(dg_out))


def _get_combinations_device(m_cnt: int, k_eff: int, dev: torch.device) -> torch.Tensor:
    """Builds `[C(m_cnt, k_eff), k_eff]` long index table 100% on `dev` (`0` `nonzero`, `0` `lift_fresh`, `0` `cpu->mps`)."""
    key = (int(m_cnt), int(k_eff), dev.type, dev.index)
    cached = _MOS_COMBS_CACHE.get(key)
    if cached is not None:
        return cached
    if k_eff == 2:
        n_c = (m_cnt * (m_cnt - 1)) // 2
        p = torch.arange(n_c, device=dev, dtype=torch.float32)
        i = m_cnt - 2 - torch.floor(
            torch.sqrt((-8.0 * p + 4.0 * float(m_cnt * (m_cnt - 1)) - 7.0).clamp(min=0.0)) * 0.5 - 0.5 + 1e-5
        ).long()
        j = p.long() + i + 1 - n_c + ((m_cnt - i) * (m_cnt - i - 1) // 2)
        c_t = torch.stack((i, j), dim=-1)
    else:
        vals = torch.arange(m_cnt, device=dev, dtype=torch.long)
        combs = list(itertools.combinations(range(m_cnt), k_eff))
        c_t = torch.stack([torch.cat([vals[idx : idx + 1] for idx in c]) for c in combs], dim=0)
    _MOS_COMBS_CACHE[key] = c_t
    return c_t


def _build_device_candidate_masks(
    g_raw_full: torch.Tensor, best_g: torch.Tensor, k_eff: int, m_cnt: int
) -> torch.Tensor:
    """Returns `[N, C_cand, k_eff]` candidate specialist indices 100% on `g_raw_full.device`."""
    dev = g_raw_full.device
    n_rows = int(g_raw_full.shape[0])
    comb_total = math.comb(m_cnt, k_eff) if k_eff < m_cnt else 1
    if comb_total <= 32:
        c_all = _get_combinations_device(m_cnt, k_eff, dev)
        return c_all.unsqueeze(0).expand(n_rows, c_all.shape[0], k_eff)
    ord_r = torch.argsort(g_raw_full, dim=-1, descending=True)
    ord_b = torch.argsort(best_g, dim=-1, descending=True)
    ord_s = torch.argsort(g_raw_full + best_g, dim=-1, descending=True)
    base = torch.sort(torch.stack((ord_r[:, :k_eff], ord_b[:, :k_eff], ord_s[:, :k_eff]), dim=1), dim=-1).values
    in_r = ord_r[:, :k_eff]
    n_out = min(m_cnt - k_eff, 8)
    out_r = ord_r[:, k_eff : k_eff + n_out]
    swaps: List[torch.Tensor] = []
    for i_cut in range(k_eff):
        for j_cut in range(n_out):
            cand = in_r.clone()
            cand[:, i_cut] = out_r[:, j_cut]
            swaps.append(torch.sort(cand, dim=-1).values)
    if swaps:
        return torch.cat((base, torch.stack(swaps, dim=1)), dim=1)
    return base


@dataclass(frozen=True)
class ElasticCapacityGear:
    """Zero-tax runtime compute gear (`d_bus` and `KalmanBusState` remain 100% invariant across gears)."""

    name: str
    active_macro_cycles: int
    s1_steps: int
    s2_steps: int
    enable_percept_s1_gate: bool
    mos_top_k: int = 1

    @classmethod
    def from_preset(cls, preset: str, max_macro_cycles: int) -> "ElasticCapacityGear":
        key = preset.strip().lower()
        c_max = max(1, int(max_macro_cycles))
        if key == "eco":
            return cls(
                name="eco",
                active_macro_cycles=1,
                s1_steps=1,
                s2_steps=1,
                enable_percept_s1_gate=True,
                mos_top_k=1,
            )
        if key == "balanced":
            return cls(
                name="balanced",
                active_macro_cycles=min(2, c_max),
                s1_steps=1,
                s2_steps=4,
                enable_percept_s1_gate=True,
                mos_top_k=1,
            )
        if key == "deep":
            return cls(
                name="deep",
                active_macro_cycles=c_max,
                s1_steps=1,
                s2_steps=8,
                enable_percept_s1_gate=False,
                mos_top_k=2,
            )
        if key == "frontier":
            return cls(
                name="frontier",
                active_macro_cycles=c_max,
                s1_steps=2,
                s2_steps=12,
                enable_percept_s1_gate=False,
                mos_top_k=2,
            )
        raise ValueError(f"Unknown ElasticCapacityGear preset `{preset}` (expected eco|balanced|deep|frontier)")


def _stiefel_unit_rows(rows: int, cols: int, generator: torch.Generator, device: torch.device | str = "cpu") -> torch.Tensor:
    return build_harmonic_unit_frame(rows, cols, device=device, dtype=torch.float32, generator=generator)


class MoSSymplecticDomainSpecialist(nn.Module):
    """Single `2-bit` Ternary Symplectic Geodesic Domain Specialist on `S^{D_f-1} x S^{D_w-1}`."""

    def __init__(
        self,
        domain_name: str,
        d_form: int,
        d_world: int,
        d_bus: int,
        scar_rank: int = 8,
        horizon_kappa: float = 0.28,
        seed: int = 2026091,
        init_pole: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if scar_rank <= 0 or (scar_rank % 4 != 0):
            raise ValueError(f"scar_rank ({scar_rank}) must be > 0 and divisible by 4 for 2-bit ternary packing")
        if d_form % 4 != 0 or d_world % 4 != 0 or (d_form + d_bus) % 4 != 0:
            raise ValueError("d_form, d_world, and (d_form + d_bus) must be divisible by 4")

        self.domain_name = str(domain_name)
        self.d_form = int(d_form)
        self.d_world = int(d_world)
        self.d_bus = int(d_bus)
        self.joint_ctx_dim = int(d_form + d_bus)
        self.scar_rank = int(scar_rank)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        if init_pole is not None:
            pole_init = project_rows_to_unit_sphere(init_pole.detach().float().reshape(1, d_world)).squeeze(0)
        else:
            pole_init = build_harmonic_unit_frame(1, d_world, generator=gen).squeeze(0)

        self.domain_pole = nn.Parameter(pole_init)
        self.horizon_kappa = nn.Parameter(torch.tensor(float(horizon_kappa), dtype=torch.float32))

        # Non-zero Stiefel-orthonormal ternary planes (`U != 0`, `A != 0`, `B != 0`) paired with
        # `gamma_form = 0.0` & `gamma_world = 0.0` at `step = 0` -> exact `0.000000` attach shock
        # AND non-zero `dL/d(gamma)` immediately on backward `step = 1`!
        self.u_form_scar = nn.Parameter(_stiefel_unit_rows(scar_rank, d_form, gen))
        self.a_form_scar = nn.Parameter(_stiefel_unit_rows(scar_rank, d_world, gen))
        self.b_form_scar = nn.Parameter(_stiefel_unit_rows(d_form, scar_rank, gen))
        self.gamma_form = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.u_world_scar = nn.Parameter(_stiefel_unit_rows(scar_rank, d_world, gen), requires_grad=False)
        self.a_world_scar = nn.Parameter(_stiefel_unit_rows(scar_rank, self.joint_ctx_dim, gen), requires_grad=False)
        self.b_world_scar = nn.Parameter(_stiefel_unit_rows(d_world, scar_rank, gen), requires_grad=False)
        self.gamma_world = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=False)
        self.requires_grad_(False)

    @property
    def packed_ternary_bytes(self) -> int:
        n_tern = (
            self.u_form_scar.numel()
            + self.a_form_scar.numel()
            + self.b_form_scar.numel()
            + self.u_world_scar.numel()
            + self.a_world_scar.numel()
            + self.b_world_scar.numel()
        )
        pole_fp16 = self.d_world * 2
        scalars_f32 = 3 * 4  # kappa, gamma_form, gamma_world
        return (n_tern // 4) + pole_fp16 + scalars_f32

    def compute_resonance(self, h_world_2d: torch.Tensor) -> torch.Tensor:
        """Returns `C^1` spherical-cap resonance `g_d in [0, 1]` (`[N]`, exact `0.0` outside horizon)."""
        pole = project_rows_to_unit_sphere(self.domain_pole.float().unsqueeze(0)).squeeze(0)
        kap = self.horizon_kappa.float().clamp(-0.20, 0.92)
        cos_sim = torch.matmul(h_world_2d.float(), pole)  # [N]
        return c1_spherical_cap_resonance(cos_sim, kap)

    def _quantize_ternary_planes(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantizes the 6 ternary planes and returns `(u_f_base, af_q, bf_q, u_w_base, aw_q, bw_q)`."""
        uf_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.u_form_scar))   # [r, D_f]
        af_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.a_form_scar))   # [r, D_w]
        bf_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.b_form_scar))   # [D_f, r]

        uw_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.u_world_scar))  # [r, D_w]
        aw_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.a_world_scar))  # [r, D_f+D_b]
        bw_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.b_world_scar))  # [D_w, r]

        u_f_base = project_rows_to_unit_sphere(uf_q).T  # [D_f, r]
        u_w_base = project_rows_to_unit_sphere(uw_q).T  # [D_w, r]
        return u_f_base, af_q, bf_q, u_w_base, aw_q, bw_q

    @torch.no_grad()
    def _quantize_ternary_planes_with_cache(
        self,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple,
        tuple,
    ]:
        uf_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.u_form_scar))
        af_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.a_form_scar))
        bf_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.b_form_scar))

        uw_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.u_world_scar))
        aw_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.a_world_scar))
        bw_q, _ = quantize_ternary_pure(project_rows_to_unit_sphere(self.b_world_scar))

        uf_u, uf_nrm = _unit_rows_with_2e_cache(uf_q.float())
        uw_u, uw_nrm = _unit_rows_with_2e_cache(uw_q.float())
        return uf_u.T, af_q.float(), bf_q.float(), uw_u.T, aw_q.float(), bw_q.float(), uf_nrm, uw_nrm

    @torch.no_grad()
    def invert_and_local_credit_rows(
        self,
        hf_out: torch.Tensor,
        hw_out: torch.Tensor,
        bc_sel: torch.Tensor,
        gate_sel: torch.Tensor,
        ghf_out: torch.Tensor,
        ghw_out: torch.Tensor,
        gate_hw_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Pure `@torch.no_grad()` exact Cayley reversal + rational `C^1` ternary Riemannian tangent credit."""
        assert not torch.is_grad_enabled()
        m_rows = int(hf_out.shape[0])
        dev = hf_out.device
        if m_rows == 0:
            zero_grads = {
                "u_form_scar": torch.zeros_like(self.u_form_scar),
                "a_form_scar": torch.zeros_like(self.a_form_scar),
                "b_form_scar": torch.zeros_like(self.b_form_scar),
                "gamma_form": torch.zeros_like(self.gamma_form),
                "u_world_scar": torch.zeros_like(self.u_world_scar),
                "a_world_scar": torch.zeros_like(self.a_world_scar),
                "b_world_scar": torch.zeros_like(self.b_world_scar),
                "gamma_world": torch.zeros_like(self.gamma_world),
                "domain_pole": torch.zeros_like(self.domain_pole),
                "horizon_kappa": torch.zeros_like(self.horizon_kappa),
            }
            return hf_out, hw_out, ghf_out, ghw_out, torch.zeros_like(bc_sel), zero_grads

        r = self.scar_rank
        scale_f = 1.0 / math.sqrt(float(self.d_world * r))
        scale_w = 1.0 / math.sqrt(float(self.joint_ctx_dim * r))
        u_f_base, af_q, bf_q, u_w_base, aw_q, bw_q, uf_nrm, uw_nrm = self._quantize_ternary_planes_with_cache()
        gf_f = self.gamma_form.detach().float()
        gw_f = self.gamma_world.detach().float()
        gate_f = gate_sel.detach().float()
        eye_2r = torch.eye(2 * r, dtype=torch.float32, device=dev).unsqueeze(0)

        # 1. Reverse world step (`hw_out -> hw_in`)
        dt_pos_adj: Union[float, torch.Tensor] = (
            _get_scalar_dt_tensor(dev, 1.0) if dev.type == "cuda" else 1.0
        )
        jctx_raw = torch.cat((hf_out.detach().float(), bc_sel.detach().float()), dim=-1)
        joint_ctx, jctx_nrm = _unit_rows_with_2e_cache(jctx_raw)
        u_w = u_w_base.unsqueeze(0).expand(m_rows, self.d_world, r)
        proj_aw = torch.matmul(joint_ctx, aw_q.T)  # [M, r]
        coef_w = proj_aw * (gate_f.unsqueeze(-1) * gw_f * scale_w)
        v_w = bw_q.unsqueeze(0) * coef_w.unsqueeze(1)
        hw_in, ghw_mid, g_uw, g_vw = _invert_and_cayley_adjoint_halfstep(
            hw_out.detach().float(), u_w, v_w, dt_pos_adj, ghw_out.detach().float(), eye_2r
        )

        g_uw_base = _unit_rows_bwd_2e(g_uw.sum(dim=0).T, u_w_base.T, uw_nrm)
        g_u_world = rational_c1_ternary_riemannian_pullback(g_uw_base, self.u_world_scar)
        g_bw_q = (g_vw * coef_w.unsqueeze(1)).sum(dim=0)
        g_b_world = rational_c1_ternary_riemannian_pullback(g_bw_q, self.b_world_scar)
        g_coef_w = (g_vw * bw_q.unsqueeze(0)).sum(dim=1)  # [M, r]
        g_gamma_world = (g_coef_w * proj_aw * gate_f.unsqueeze(-1)).sum() * scale_w
        g_gate_w = (g_coef_w * proj_aw).sum(dim=-1) * (gw_f * scale_w)
        g_proj_aw = g_coef_w * (gate_f.unsqueeze(-1) * gw_f * scale_w)
        g_a_world = rational_c1_ternary_riemannian_pullback(g_proj_aw.T @ joint_ctx, self.a_world_scar)
        g_jctx = _unit_rows_bwd_2e(g_proj_aw @ aw_q, joint_ctx, jctx_nrm)
        ghf_mid = ghf_out.detach().float() + g_jctx[:, : self.d_form]
        g_bc = g_jctx[:, self.d_form :]

        # 2. Reverse form step (`hf_out -> hf_in`)
        u_f = u_f_base.unsqueeze(0).expand(m_rows, self.d_form, r)
        proj_af = torch.matmul(hw_in, af_q.T)  # [M, r]
        coef_f = proj_af * (gate_f.unsqueeze(-1) * gf_f * scale_f)
        v_f = bf_q.unsqueeze(0) * coef_f.unsqueeze(1)
        hf_in, ghf_in, g_uf, g_vf = _invert_and_cayley_adjoint_halfstep(
            hf_out.detach().float(), u_f, v_f, dt_pos_adj, ghf_mid, eye_2r
        )

        g_uf_base = _unit_rows_bwd_2e(g_uf.sum(dim=0).T, u_f_base.T, uf_nrm)
        g_u_form = rational_c1_ternary_riemannian_pullback(g_uf_base, self.u_form_scar)
        g_bf_q = (g_vf * coef_f.unsqueeze(1)).sum(dim=0)
        g_b_form = rational_c1_ternary_riemannian_pullback(g_bf_q, self.b_form_scar)
        g_coef_f = (g_vf * bf_q.unsqueeze(0)).sum(dim=1)
        g_gamma_form = (g_coef_f * proj_af * gate_f.unsqueeze(-1)).sum() * scale_f
        g_gate_f = (g_coef_f * proj_af).sum(dim=-1) * (gf_f * scale_f)
        g_proj_af = g_coef_f * (gate_f.unsqueeze(-1) * gf_f * scale_f)
        g_a_form = rational_c1_ternary_riemannian_pullback(g_proj_af.T @ hw_in, self.a_form_scar)
        ghw_in = ghw_mid + (g_proj_af @ af_q)

        # 3. Spherical-cap resonance gate gradient wrt `domain_pole`, `horizon_kappa`, `hw_in` (or pre-bank `gate_hw_in`)
        g_gate = g_gate_w + g_gate_f
        hw_for_gate = gate_hw_in.detach().float() if gate_hw_in is not None else hw_in
        pole, pole_nrm = _unit_rows_with_2e_cache(self.domain_pole.detach().float().unsqueeze(0))
        kap_raw = self.horizon_kappa.detach().float()
        kap = kap_raw.clamp(-0.20, 0.92)
        cos_sim = torch.matmul(hw_for_gate, pole.squeeze(0))
        delta = cos_sim - kap
        pos = (delta > 0.0).float()
        dc = delta.clamp(min=0.0)
        w_base = 1.0 - kap
        w = w_base.clamp(min=0.08)
        w2 = w * w
        denom = w2 + dc * dc
        inv_d2 = 1.0 / (denom * denom).clamp(min=1e-24)
        d_cos = g_gate * (2.0 * dc * w2 * inv_d2) * pos
        d_w = -g_gate * (2.0 * dc * dc * w * inv_d2) * pos
        in_kap = ((kap_raw > -0.20) & (kap_raw < 0.92)).float()
        in_w = (w_base > 0.08).float()
        g_kappa = ((-d_cos).sum() - (d_w * in_w).sum()) * in_kap
        g_pole = _unit_rows_bwd_2e((d_cos.unsqueeze(-1) * hw_for_gate).sum(dim=0, keepdim=True), pole, pole_nrm).squeeze(0)
        ghw_gate = d_cos.unsqueeze(-1) * pole
        if gate_hw_in is None:
            ghw_in = ghw_in + ghw_gate

        grads = {
            "u_form_scar": g_u_form.to(self.u_form_scar.dtype),
            "a_form_scar": g_a_form.to(self.a_form_scar.dtype),
            "b_form_scar": g_b_form.to(self.b_form_scar.dtype),
            "gamma_form": g_gamma_form.to(self.gamma_form.dtype),
            "u_world_scar": g_u_world.to(self.u_world_scar.dtype),
            "a_world_scar": g_a_world.to(self.a_world_scar.dtype),
            "b_world_scar": g_b_world.to(self.b_world_scar.dtype),
            "gamma_world": g_gamma_world.to(self.gamma_world.dtype),
            "domain_pole": g_pole.to(self.domain_pole.dtype),
            "horizon_kappa": g_kappa.to(self.horizon_kappa.dtype),
        }
        if gate_hw_in is not None:
            grads["_ghw_gate"] = ghw_gate
        return (
            hf_in.to(hf_out.dtype),
            hw_in.to(hw_out.dtype),
            ghf_in.to(ghf_out.dtype),
            ghw_in.to(ghw_out.dtype),
            g_bc.to(bc_sel.dtype),
            grads,
        )

    def forward_active_rows(
        self,
        hf_sel: torch.Tensor,
        hw_sel: torch.Tensor,
        bc_sel: torch.Tensor,
        gate_sel: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies exact `cayley_woodbury_step` on selected active rows `[M, D]` (`||out||_2 == 1.0`)."""
        m_rows = hf_sel.shape[0]
        if m_rows == 0:
            return hf_sel, hw_sel

        r = self.scar_rank
        scale_f = 1.0 / math.sqrt(float(self.d_world * r))
        scale_w = 1.0 / math.sqrt(float(self.joint_ctx_dim * r))

        u_f_base, af_q, bf_q, u_w_base, aw_q, bw_q = self._quantize_ternary_planes()
        u_f_base_f = u_f_base.float()
        af_q_f = af_q.float()
        bf_q_f = bf_q.float()
        u_w_base_f = u_w_base.float()
        aw_q_f = aw_q.float()
        bw_q_f = bw_q.float()
        gf_f = self.gamma_form.float()
        gw_f = self.gamma_world.float()
        gate_f = gate_sel.float()
        act_m = step_mask if step_mask is not None else (gate_f > 0.0)
        dt_pos: Union[float, torch.Tensor] = (
            _get_scalar_dt_tensor(hf_sel.device, 1.0) if hf_sel.device.type == "cuda" else 1.0
        )

        u_f = u_f_base_f.unsqueeze(0).expand(m_rows, self.d_form, r)
        coef_f = torch.matmul(hw_sel.float(), af_q_f.T) * (gate_f.unsqueeze(-1) * gf_f * scale_f)  # [M, r]
        v_f = bf_q_f.unsqueeze(0) * coef_f.unsqueeze(1)  # [M, D_f, r]
        hf_next = cayley_woodbury_step(hf_sel.float(), u_f, v_f, dt=dt_pos, step_mask=act_m)

        joint_ctx = project_rows_to_unit_sphere(torch.cat((hf_next.float(), bc_sel.float()), dim=-1))
        u_w = u_w_base_f.unsqueeze(0).expand(m_rows, self.d_world, r)
        coef_w = torch.matmul(joint_ctx, aw_q_f.T) * (gate_f.unsqueeze(-1) * gw_f * scale_w)  # [M, r]
        v_w = bw_q_f.unsqueeze(0) * coef_w.unsqueeze(1)  # [M, D_w, r]
        hw_next = cayley_woodbury_step(hw_sel.float(), u_w, v_w, dt=dt_pos, step_mask=act_m)
        return hf_next.to(hf_sel.dtype), hw_next.to(hw_sel.dtype)

    @torch.no_grad()
    def _invert_rows_given_gate(
        self,
        hf_next: torch.Tensor,
        hw_next: torch.Tensor,
        bc_sel: torch.Tensor,
        gate_sel: torch.Tensor,
        planes: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form `dt=-1.0` Cayley inversion for `(hf_next, hw_next)` given scalar gates `gate_sel`."""
        m_rows = hf_next.shape[0]
        if m_rows == 0:
            return hf_next, hw_next
        r = self.scar_rank
        scale_f = 1.0 / math.sqrt(float(self.d_world * r))
        scale_w = 1.0 / math.sqrt(float(self.joint_ctx_dim * r))
        u_f_base, af_q, bf_q, u_w_base, aw_q, bw_q = (
            planes if planes is not None else self._quantize_ternary_planes()
        )
        u_f_base = u_f_base.float()
        af_q = af_q.float()
        bf_q = bf_q.float()
        u_w_base = u_w_base.float()
        aw_q = aw_q.float()
        bw_q = bw_q.float()
        gf_f = self.gamma_form.float()
        gw_f = self.gamma_world.float()
        gate_f = gate_sel.float()
        act_m = gate_f > 0.0
        dt_neg: Union[float, torch.Tensor] = (
            _get_scalar_dt_tensor(hf_next.device, -1.0) if hf_next.device.type == "cuda" else -1.0
        )

        # 1. Invert hw_next -> hw_prev (`joint_ctx` depends only on known `hf_next` & `bc_sel`)
        joint_ctx = project_rows_to_unit_sphere(torch.cat((hf_next.float(), bc_sel.float()), dim=-1))
        u_w = u_w_base.unsqueeze(0).expand(m_rows, self.d_world, r)
        coef_w = torch.matmul(joint_ctx, aw_q.T) * (gate_f.unsqueeze(-1) * gw_f * scale_w)
        v_w = bw_q.unsqueeze(0) * coef_w.unsqueeze(1)
        hw_prev = cayley_woodbury_step(hw_next.float(), u_w, v_w, dt=dt_neg, step_mask=act_m)

        # 2. Invert hf_next -> hf_prev using exact recovered `hw_prev`
        u_f = u_f_base.unsqueeze(0).expand(m_rows, self.d_form, r)
        coef_f = torch.matmul(hw_prev.float(), af_q.T) * (gate_f.unsqueeze(-1) * gf_f * scale_f)
        v_f = bf_q.unsqueeze(0) * coef_f.unsqueeze(1)
        hf_prev = cayley_woodbury_step(hf_next.float(), u_f, v_f, dt=dt_neg, step_mask=act_m)
        return hf_prev.to(hf_next.dtype), hw_prev.to(hw_next.dtype)

    @torch.no_grad()
    def invert_active_rows(
        self,
        hf_sel: torch.Tensor,
        hw_sel: torch.Tensor,
        bc_sel: torch.Tensor,
        gate_sel: Optional[torch.Tensor] = None,
        max_iters: int = 32,
        tol: float = 1e-6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inverts `forward_active_rows` without cached inputs (`gate_sel=None` solves `g = R(hw_prev(g))` Zero-Sync)."""
        m_rows = int(hf_sel.shape[0])
        if m_rows == 0:
            return hf_sel.detach(), hw_sel.detach()
        if gate_sel is not None:
            return self._invert_rows_given_gate(hf_sel, hw_sel, bc_sel, gate_sel)

        planes = self._quantize_ternary_planes()
        u_f_base, af_q, bf_q, u_w_base, aw_q, bw_q = planes
        planes_f = (
            u_f_base.float(),
            af_q.float(),
            bf_q.float(),
            u_w_base.float(),
            aw_q.float(),
            bw_q.float(),
        )
        _, _, _, u_w_f, aw_f, bw_f = planes_f
        gw_f = self.gamma_world.float()
        r = self.scar_rank
        scale_w = 1.0 / math.sqrt(float(self.joint_ctx_dim * r))
        joint_ctx = project_rows_to_unit_sphere(torch.cat((hf_sel.float(), bc_sel.float()), dim=-1))
        coef_w_base = torch.matmul(joint_ctx, aw_f.T) * (gw_f * scale_w)  # [M, r]
        hw_f = hw_sel.float()
        dev = hf_sel.device

        u_w_t_1 = u_w_f.T.contiguous().unsqueeze(0)  # [1, r, D_w]
        b_w_t_1 = bw_f.T.contiguous().unsqueeze(0)  # [1, r, D_w]
        g_uu_1 = torch.bmm(u_w_t_1, u_w_t_1.transpose(-2, -1))
        g_ub_1 = torch.bmm(u_w_t_1, b_w_t_1.transpose(-2, -1))
        g_bb_1 = torch.bmm(b_w_t_1, b_w_t_1.transpose(-2, -1))
        d_idx_0 = torch.zeros(m_rows, dtype=torch.int32, device=dev)
        r_per_1 = torch.full((1,), r, dtype=torch.int32, device=dev)

        pole_u = project_rows_to_unit_sphere(self.domain_pole.float().unsqueeze(0)).squeeze(0)
        kap_f = self.horizon_kappa.float().clamp(-0.20, 0.92)
        w_cap = (1.0 - kap_f).clamp(min=0.08)
        w2_cap = w_cap * w_cap

        g_cur = self.compute_resonance(hw_f)
        g0_init = g_cur.clone()
        best_g = g_cur.clone()
        best_res = torch.full_like(g_cur, float("inf"))
        alpha = torch.full_like(g_cur, 0.75)
        res_prev = torch.full_like(g_cur, float("inf"))
        g_prev = torch.zeros_like(g_cur)
        r_prev = torch.zeros_like(g_cur)
        has_prev = torch.zeros(m_rows, dtype=torch.bool, device=dev)
        active_mask = torch.ones(m_rows, dtype=torch.bool, device=dev)

        n_picard = min(4, max(1, int(max_iters)))
        for _ in range(n_picard):
            cw = coef_w_base * g_cur.unsqueeze(-1)
            hw_prev = _mos_cayley_inv_step(
                hw_f,
                cw,
                d_idx_0,
                u_w_t_1,
                b_w_t_1,
                g_uu_1,
                g_ub_1,
                g_bb_1,
                r_per_1,
                dt=-1.0,
                step_mask=active_mask & (g_cur > 0.0),
            )
            g_new = self.compute_resonance(hw_prev)
            r_cur = g_new - g_cur
            row_res = r_cur.abs()

            improved = active_mask & (row_res < best_res)
            best_res = torch.where(improved, row_res, best_res)
            best_g = torch.where(improved, g_cur, best_g)

            still = active_mask & (row_res > tol)
            grew = has_prev & (row_res > res_prev * 1.02)
            a_act = torch.where(grew, (alpha * 0.5).clamp(min=0.15), alpha)
            alpha = torch.where(still, a_act, alpha)

            dg = g_cur - g_prev
            dr = r_cur - r_prev
            use_and = has_prev & (~grew) & ((dr * dr) > 1e-16)
            theta = torch.where(use_and, (r_cur * dr) / (dr * dr).clamp(min=1e-16), torch.zeros_like(r_cur)).clamp(-0.5, 1.5)
            g_next = (g_cur - theta * dg + a_act * (r_cur - theta * dr)).clamp(0.0, 1.0)

            g_prev = torch.where(still, g_cur, g_prev)
            r_prev = torch.where(still, r_cur, r_prev)
            res_prev = torch.where(still, row_res, res_prev)
            has_prev = has_prev | still
            g_cur = torch.where(still, g_next, g_cur)
            active_mask = still

        tol_nb = min(float(tol), 1e-7)
        need_nb = (best_res > tol_nb) & (gw_f.abs() > 0.0)
        lo = torch.zeros(m_rows, dtype=torch.float32, device=dev)
        hi = torch.ones(m_rows, dtype=torch.float32, device=dev)
        g_nb = torch.where(g0_init > 0.0, torch.full_like(g0_init, 0.5), torch.zeros_like(g0_init))
        best_g_nb = g_nb.clone()
        best_res_nb = torch.full_like(g_nb, float("inf"))
        for _ in range(14):
            still_nb = need_nb & (best_res_nb > tol_nb)
            hw_prev, dhw_dg, _ = _mos_cayley_inv_deriv_step(
                hw_f,
                coef_w_base,
                g_nb,
                d_idx_0,
                u_w_t_1,
                b_w_t_1,
                g_uu_1,
                g_ub_1,
                g_bb_1,
                r_per_1,
                dt=-1.0,
                need_self=True,
                step_mask=still_nb,
            )
            assert dhw_dg is not None
            cos_sim = torch.matmul(hw_prev, pole_u)
            delta = cos_sim - kap_f
            pos = (delta > 0.0).float()
            dc = delta.clamp(min=0.0)
            denom = w2_cap + dc * dc
            r_val = (dc * dc) / denom
            f_val = r_val - g_nb
            abs_f = f_val.abs()
            imp_nb = still_nb & (abs_f < best_res_nb)
            best_res_nb = torch.where(imp_nb, abs_f, best_res_nb)
            best_g_nb = torch.where(imp_nb, g_nb, best_g_nb)

            dR_dcos = pos * (2.0 * dc * w2_cap / (denom * denom).clamp(min=1e-24))
            fp = dR_dcos * torch.matmul(dhw_dg, pole_u) - 1.0
            lo = torch.where(still_nb & (f_val >= 0.0), g_nb, lo)
            hi = torch.where(still_nb & (f_val <= 0.0), g_nb, hi)
            fp_safe = torch.where(fp.abs() > 1e-6, fp, -torch.ones_like(fp))
            g_nw = g_nb - f_val / fp_safe
            use_nw = (g_nw > lo) & (g_nw < hi) & (fp < -1e-6) & torch.isfinite(g_nw)
            g_nb_next = torch.where(use_nw, g_nw, 0.5 * (lo + hi))
            g_nb = torch.where(still_nb, g_nb_next, g_nb)

        take_nb = need_nb & (best_res_nb < best_res)
        best_g = torch.where(take_nb, best_g_nb, best_g)

        return self._invert_rows_given_gate(hf_sel, hw_sel, bc_sel, best_g, planes=planes_f)

    @torch.no_grad()
    def export_packed_arrays(self) -> Dict[str, np.ndarray]:
        pfx = f"mos::{self.domain_name}"
        out: Dict[str, np.ndarray] = {}
        for tag, param in (
            ("u_form", self.u_form_scar),
            ("a_form", self.a_form_scar),
            ("b_form", self.b_form_scar),
            ("u_world", self.u_world_scar),
            ("a_world", self.a_world_scar),
            ("b_world", self.b_world_scar),
        ):
            _, q_i8 = quantize_ternary_pure(project_rows_to_unit_sphere(param.detach().float()))
            out[f"{pfx}::{tag}::u8"] = pack_ternary_2bit(q_i8).cpu().numpy()
            out[f"{pfx}::{tag}::shape"] = np.asarray(list(param.shape), dtype=np.int32)
        out[f"{pfx}::pole"] = (
            project_rows_to_unit_sphere(self.domain_pole.detach().float().unsqueeze(0))
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        out[f"{pfx}::scalars"] = np.asarray(
            [
                float(self.horizon_kappa.item()),
                float(self.gamma_form.item()),
                float(self.gamma_world.item()),
            ],
            dtype=np.float32,
        )
        return out

    @torch.no_grad()
    def load_packed_arrays_(self, arrays: Dict[str, Any]) -> None:
        pfx = f"mos::{self.domain_name}"
        for tag, param in (
            ("u_form", self.u_form_scar),
            ("a_form", self.a_form_scar),
            ("b_form", self.b_form_scar),
            ("u_world", self.u_world_scar),
            ("a_world", self.a_world_scar),
            ("b_world", self.b_world_scar),
        ):
            u8_t = torch.from_numpy(np.array(arrays[f"{pfx}::{tag}::u8"], copy=True))
            shp = tuple(int(x) for x in arrays[f"{pfx}::{tag}::shape"])
            unp = unpack_ternary_2bit(u8_t).reshape(shp).to(device=param.device, dtype=param.dtype)
            param.copy_(project_rows_to_unit_sphere(unp))
        pole_t = torch.from_numpy(np.array(arrays[f"{pfx}::pole"], copy=True)).to(
            device=self.domain_pole.device, dtype=self.domain_pole.dtype
        )
        self.domain_pole.copy_(project_rows_to_unit_sphere(pole_t.unsqueeze(0)).squeeze(0))
        sc = arrays[f"{pfx}::scalars"]
        self.horizon_kappa.fill_(float(sc[0]))
        self.gamma_form.fill_(float(sc[1]))
        self.gamma_world.fill_(float(sc[2]))


class MoSGeodesicDomainBank(nn.Module):
    """On-Demand Mixture-of-Scars (`MoS`) Specialist Bank with `C^1` Spherical Auto-Routing."""

    def __init__(self, d_form: int, d_world: int, d_bus: int, top_k: int = 1) -> None:
        super().__init__()
        self.d_form = int(d_form)
        self.d_world = int(d_world)
        self.d_bus = int(d_bus)
        self.top_k = max(1, int(top_k))
        self.specialists = nn.ModuleDict()
        self.pinned_domains: Optional[Tuple[str, ...]] = None
        self.enabled: bool = True
        self.collect_telemetry: bool = False
        self._last_domain_activity_host: Dict[str, float] = {}
        self._last_domain_activity_t: Optional[torch.Tensor] = None
        self._last_mos_detail_t: Optional[torch.Tensor] = None
        self._last_mos_margin_t: Optional[torch.Tensor] = None
        self._last_domain_names: Tuple[str, ...] = ()
        self.register_buffer("_device_anchor", torch.empty(0, dtype=torch.float32), persistent=False)

    @property
    def last_domain_activity(self) -> Dict[str, float]:
        if self._last_domain_activity_t is not None and self._last_domain_names:
            vals = self._last_domain_activity_t.detach().cpu().tolist()
            self._last_domain_activity_host = {
                nm: float(v) for nm, v in zip(self._last_domain_names, vals)
            }
            self._last_domain_activity_t = None
        return self._last_domain_activity_host

    @last_domain_activity.setter
    def last_domain_activity(self, value: Dict[str, float]) -> None:
        self._last_domain_activity_host = dict(value)
        self._last_domain_activity_t = None

    def register_specialist(
        self,
        domain_name: str,
        scar_rank: int = 8,
        horizon_kappa: float = 0.28,
        seed: int = 2026091,
        init_pole: Optional[torch.Tensor] = None,
    ) -> MoSSymplecticDomainSpecialist:
        spec = MoSSymplecticDomainSpecialist(
            domain_name=domain_name,
            d_form=self.d_form,
            d_world=self.d_world,
            d_bus=self.d_bus,
            scar_rank=scar_rank,
            horizon_kappa=horizon_kappa,
            seed=seed,
            init_pole=init_pole,
        )
        spec.requires_grad_(False)
        dev = next(self.parameters()).device if len(list(self.parameters())) > 0 else self._device_anchor.device
        self.specialists[domain_name] = spec.to(dev)
        return spec

    def unmount_specialist(self, domain_name: str) -> bool:
        if domain_name in self.specialists:
            del self.specialists[domain_name]
            if self.pinned_domains is not None:
                rem = tuple(d for d in self.pinned_domains if d != domain_name)
                self.pinned_domains = rem if rem else None
            return True
        return False

    def set_pinned_domains(self, domains: Optional[Iterable[str]]) -> None:
        self.pinned_domains = tuple(str(d) for d in domains) if domains is not None else None

    @property
    def total_packed_bytes(self) -> int:
        return sum(spec.packed_ternary_bytes for spec in self.specialists.values())  # type: ignore[attr-defined]

    @torch.no_grad()
    def forward(
        self,
        h_form: torch.Tensor,
        h_world: torch.Tensor,
        bus_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if (not self.enabled) or len(self.specialists) == 0:
            return h_form.detach(), h_world.detach()

        if self.pinned_domains is not None:
            cand_names = [d for d in self.pinned_domains if d in self.specialists]
        else:
            cand_names = list(self.specialists.keys())
        if not cand_names:
            return h_form.detach(), h_world.detach()

        orig_shape = h_form.shape[:-1]
        n_rows = int(h_form.numel() // self.d_form)
        hf_2d = h_form.reshape(n_rows, self.d_form)
        hw_2d = h_world.reshape(n_rows, self.d_world)
        bc_2d = bus_ctx.reshape(n_rows, self.d_bus)

        specs: List[MoSSymplecticDomainSpecialist] = [
            self.specialists[d_name] for d_name in cand_names  # type: ignore[misc]
        ]
        poles_mat = project_rows_to_unit_sphere(
            torch.stack([sp.domain_pole.float() for sp in specs], dim=0)
        )
        kappas_vec = torch.stack(
            [sp.horizon_kappa.float().clamp(-0.20, 0.92) for sp in specs], dim=0
        )
        cos_sim = torch.matmul(hw_2d.float(), poles_mat.T)
        gates_mat = c1_spherical_cap_resonance(cos_sim, kappas_vec.unsqueeze(0))  # [N, D_cand]

        k_eff = min(self.top_k, len(cand_names))
        if k_eff < len(cand_names):
            top_vals, top_idx = torch.topk(gates_mat, k=k_eff, dim=-1)
            keep_mask = torch.zeros_like(gates_mat)
            keep_mask.scatter_(1, top_idx, 1.0)
            routed_gates = gates_mat * keep_mask
        else:
            routed_gates = gates_mat

        hf_cur = hf_2d
        hw_cur = hw_2d
        row_chunk = 32768 if hf_2d.device.type == "cuda" else 4096
        if n_rows > 0:
            for d_idx, d_name in enumerate(cand_names):
                spec = self.specialists[d_name]  # type: ignore[assignment]
                g_col = routed_gates[:, d_idx]  # [N]
                act_1d = g_col > 0.0
                act_mask = act_1d.unsqueeze(-1)
                if n_rows <= row_chunk:
                    hf_sub, hw_sub = spec.forward_active_rows(hf_cur, hw_cur, bc_2d, g_col, step_mask=act_1d)
                    hf_cur = torch.where(act_mask, hf_sub, hf_cur)
                    hw_cur = torch.where(act_mask, hw_sub, hw_cur)
                else:
                    hf_parts: List[torch.Tensor] = []
                    hw_parts: List[torch.Tensor] = []
                    for r0 in range(0, n_rows, row_chunk):
                        r1 = min(n_rows, r0 + row_chunk)
                        hf_s, hw_s = spec.forward_active_rows(
                            hf_cur[r0:r1], hw_cur[r0:r1], bc_2d[r0:r1], g_col[r0:r1], step_mask=act_1d[r0:r1]
                        )
                        m_s = act_mask[r0:r1]
                        hf_parts.append(torch.where(m_s, hf_s, hf_cur[r0:r1]))
                        hw_parts.append(torch.where(m_s, hw_s, hw_cur[r0:r1]))
                    hf_cur = torch.cat(hf_parts, dim=0)
                    hw_cur = torch.cat(hw_parts, dim=0)
            act_col = (routed_gates > 0.0).float().mean(dim=0)
            self._last_domain_names = tuple(cand_names)
            self._last_domain_activity_t = act_col
            if self.collect_telemetry:
                gm_f = torch.nan_to_num(gates_mat.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1e6)
                cs_f = torch.nan_to_num(cos_sim.detach().float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1e6, 1e6)
                mean_g = gm_f.mean(dim=0)
                mean_c = cs_f.mean(dim=0)
                std_g = torch.sqrt((gm_f - mean_g.unsqueeze(0)).square().mean(dim=0).clamp(min=0.0))
                self._last_mos_detail_t = torch.stack((act_col, mean_g, mean_c, std_g), dim=-1)
                if gm_f.shape[-1] >= 2:
                    t2_m = torch.topk(gm_f, k=2, dim=-1).values
                    self._last_mos_margin_t = (t2_m[:, 0] - t2_m[:, 1]).mean()
                else:
                    self._last_mos_margin_t = gm_f[:, 0].mean()
        return hf_cur.reshape(*orig_shape, self.d_form).detach(), hw_cur.reshape(*orig_shape, self.d_world).detach()

    @torch.no_grad()
    def invert_bank(
        self,
        hf_out: torch.Tensor,
        hw_out: torch.Tensor,
        bus_ctx: torch.Tensor,
        max_iters: int = 32,
        tol: float = 1e-6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact `dt=-1.0` algebraic reversal of `MoSGeodesicDomainBank.forward` (ZERO cached inputs, 100% Zero-Sync).

        Diffeomorphic Domain Contract:
          - Recovers exact preimages (`||fwd(rec) - out|| < 2e-5` in `float32`) across both single-specialist
            (`k_eff == 1`) and overlapping multi-specialist (`k_eff >= 2`) regimes via Zero-Sync Anderson-1 Picard +
            exact analytic Cayley Jacobian with closed-form `1x1` safeguarded Newton-bisection / `2x2` Cramer /
            device SPD solve (`0` CPU fallback, `0` host syncs).
        """
        if (not self.enabled) or len(self.specialists) == 0:
            return hf_out.detach(), hw_out.detach()

        if self.pinned_domains is not None:
            cand_names = [d for d in self.pinned_domains if d in self.specialists]
        else:
            cand_names = list(self.specialists.keys())
        if not cand_names or hf_out.numel() == 0:
            return hf_out.detach(), hw_out.detach()

        orig_shape = hf_out.shape[:-1]
        n_rows = int(hf_out.numel() // self.d_form)
        if n_rows == 0:
            return hf_out.detach(), hw_out.detach()

        dev = hf_out.device
        fmax_mos = float(torch.finfo(torch.float32).max)
        hf_2d = torch.nan_to_num(hf_out.reshape(n_rows, self.d_form).float(), nan=0.0, posinf=fmax_mos, neginf=-fmax_mos)
        hw_2d = torch.nan_to_num(hw_out.reshape(n_rows, self.d_world).float(), nan=0.0, posinf=fmax_mos, neginf=-fmax_mos)
        bc_2d = torch.nan_to_num(bus_ctx.reshape(n_rows, self.d_bus).float(), nan=0.0, posinf=fmax_mos, neginf=-fmax_mos)

        specs: List[MoSSymplecticDomainSpecialist] = [
            self.specialists[d] for d in cand_names  # type: ignore[misc]
        ]
        m_cnt = len(specs)
        planes_list = [spec._quantize_ternary_planes() for spec in specs]
        k_eff = min(self.top_k, m_cnt)

        poles_mat = torch.stack(
            [project_rows_to_unit_sphere(sp.domain_pole.float().unsqueeze(0)).squeeze(0) for sp in specs],
            dim=0,
        )  # [M, d_world]
        kappas_vec = torch.stack(
            [sp.horizon_kappa.float().clamp(-0.20, 0.92) for sp in specs],
            dim=0,
        )  # [M]

        joint_dim = self.d_form + self.d_bus
        r_max = max(int(sp.scar_rank) for sp in specs)
        u_f_t_stk = torch.zeros((m_cnt, r_max, self.d_form), dtype=torch.float32, device=dev)
        bf_t_stk = torch.zeros((m_cnt, r_max, self.d_form), dtype=torch.float32, device=dev)
        af_stk = torch.zeros((m_cnt, r_max, self.d_world), dtype=torch.float32, device=dev)
        u_w_t_stk = torch.zeros((m_cnt, r_max, self.d_world), dtype=torch.float32, device=dev)
        bw_t_stk = torch.zeros((m_cnt, r_max, self.d_world), dtype=torch.float32, device=dev)
        aw_stk = torch.zeros((m_cnt, r_max, joint_dim), dtype=torch.float32, device=dev)
        r_per_d = torch.zeros((m_cnt,), dtype=torch.int32, device=dev)

        for d_i, (sp, pl) in enumerate(zip(specs, planes_list)):
            r_d = int(sp.scar_rank)
            u_f_t_stk[d_i, :r_d].copy_(pl[0].float().T)
            af_stk[d_i, :r_d].copy_(pl[1].float())
            bf_t_stk[d_i, :r_d].copy_(pl[2].float().T)
            u_w_t_stk[d_i, :r_d].copy_(pl[3].float().T)
            aw_stk[d_i, :r_d].copy_(pl[4].float())
            bw_t_stk[d_i, :r_d].copy_(pl[5].float().T)
            r_per_d[d_i].fill_(r_d)

        g_scale_f = torch.stack(
            [sp.gamma_form.float() / math.sqrt(float(self.d_world * sp.scar_rank)) for sp in specs],
            dim=0,
        )
        g_scale_w = torch.stack(
            [sp.gamma_world.float() / math.sqrt(float(joint_dim * sp.scar_rank)) for sp in specs],
            dim=0,
        )
        g_uu_w = torch.bmm(u_w_t_stk, u_w_t_stk.transpose(-2, -1))
        g_ub_w = torch.bmm(u_w_t_stk, bw_t_stk.transpose(-2, -1))
        g_bb_w = torch.bmm(bw_t_stk, bw_t_stk.transpose(-2, -1))
        g_uu_f = torch.bmm(u_f_t_stk, u_f_t_stk.transpose(-2, -1))
        g_ub_f = torch.bmm(u_f_t_stk, bf_t_stk.transpose(-2, -1))
        g_bb_f = torch.bmm(bf_t_stk, bf_t_stk.transpose(-2, -1))
        jctx_0_all, _ = _unit_rows_with_2e_cache(torch.cat((hf_2d, bc_2d), dim=-1))
        aw_flat_t = aw_stk.reshape(m_cnt * r_max, joint_dim).T.contiguous()
        af_flat_t = af_stk.reshape(m_cnt * r_max, self.d_world).T.contiguous()
        cw_0_all = torch.matmul(jctx_0_all, aw_flat_t).view(n_rows, m_cnt, r_max) * g_scale_w.view(1, m_cnt, 1)

        def _safe_hw_proj(hw_t: torch.Tensor, mat_t: torch.Tensor, max_val: float = 1e6) -> torch.Tensor:
            hw_c = torch.nan_to_num(hw_t.float(), nan=0.0, posinf=fmax_mos, neginf=-fmax_mos)
            amax_h = hw_c.detach().abs().amax(dim=-1, keepdim=True)
            need_h = amax_h > 1e15
            sh1, sh2, iz_h = _pow2_row_scales_2e(amax_h)
            hw_s = torch.where(need_h, (hw_c * sh1) * sh2, hw_c)
            p_s = torch.matmul(hw_s, mat_t)
            p_big = torch.where(iz_h, torch.zeros_like(p_s), (p_s / sh1) / sh2)
            return torch.nan_to_num(torch.where(need_h, p_big, p_s), nan=0.0, posinf=max_val, neginf=-max_val)

        def _eval_all_gates(hw_cand: torch.Tensor) -> torch.Tensor:
            cos_sim = _safe_hw_proj(hw_cand, poles_mat.T, max_val=1e16)  # [N_sub, M]
            res = c1_spherical_cap_resonance(cos_sim, kappas_vec.unsqueeze(0))
            return torch.where(cos_sim > 1e15, torch.ones_like(res), res)

        def _eval_routed_gates(hw_cand: torch.Tensor) -> torch.Tensor:
            g_mat = _eval_all_gates(hw_cand)  # [N_sub, M]
            if k_eff < m_cnt:
                _, top_idx = torch.topk(g_mat, k=k_eff, dim=-1)
                keep_mask = torch.zeros_like(g_mat)
                keep_mask.scatter_(1, top_idx, 1.0)
                return g_mat * keep_mask
            return g_mat

        def _psi_subset(row_idx: torch.Tensor, g_sub: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            hf_cur = hf_2d[row_idx].clone()
            hw_cur = hw_2d[row_idx].clone()
            bc_sub = bc_2d[row_idx]
            n_sub = int(row_idx.shape[0])
            row_chunk = 8192 if dev.type == "cuda" else 4096
            for d_idx in range(m_cnt - 1, -1, -1):
                g_col = g_sub[:, d_idx]
                act_1d = g_col > 0.0
                act_m = act_1d.unsqueeze(-1)
                g_sw = g_scale_w[d_idx]
                g_sf = g_scale_f[d_idx]
                aw_d = aw_stk[d_idx]
                af_d = af_stk[d_idx]
                if n_sub <= row_chunk:
                    d_rep = torch.full((n_sub,), d_idx, dtype=torch.int32, device=dev)
                    if d_idx == m_cnt - 1:
                        cw = cw_0_all[row_idx, d_idx] * g_col.unsqueeze(-1)
                    else:
                        jctx, _ = _unit_rows_with_2e_cache(torch.cat((hf_cur, bc_sub), dim=-1))
                        cw = torch.matmul(jctx, aw_d.T) * (g_col.unsqueeze(-1) * g_sw)
                    hw_s = _mos_cayley_inv_step(
                        hw_cur, cw, d_rep, u_w_t_stk, bw_t_stk, g_uu_w, g_ub_w, g_bb_w, r_per_d, dt=-1.0, step_mask=act_1d
                    )
                    cf = _safe_hw_proj(hw_s, af_d.T) * (g_col.unsqueeze(-1) * g_sf)
                    hf_s = _mos_cayley_inv_step(
                        hf_cur, cf, d_rep, u_f_t_stk, bf_t_stk, g_uu_f, g_ub_f, g_bb_f, r_per_d, dt=-1.0, step_mask=act_1d
                    )
                    hf_cur = torch.where(act_m, hf_s, hf_cur)
                    hw_cur = torch.where(act_m, hw_s, hw_cur)
                else:
                    hf_parts: List[torch.Tensor] = []
                    hw_parts: List[torch.Tensor] = []
                    for r0 in range(0, n_sub, row_chunk):
                        r1 = min(n_sub, r0 + row_chunk)
                        cnt = r1 - r0
                        d_rep = torch.full((cnt,), d_idx, dtype=torch.int32, device=dev)
                        gc_s = g_col[r0:r1]
                        a1_s = act_1d[r0:r1]
                        if d_idx == m_cnt - 1:
                            cw = cw_0_all[row_idx[r0:r1], d_idx] * gc_s.unsqueeze(-1)
                        else:
                            jctx, _ = _unit_rows_with_2e_cache(torch.cat((hf_cur[r0:r1], bc_sub[r0:r1]), dim=-1))
                            cw = torch.matmul(jctx, aw_d.T) * (gc_s.unsqueeze(-1) * g_sw)
                        hw_s = _mos_cayley_inv_step(
                            hw_cur[r0:r1], cw, d_rep, u_w_t_stk, bw_t_stk, g_uu_w, g_ub_w, g_bb_w, r_per_d, dt=-1.0, step_mask=a1_s
                        )
                        cf = _safe_hw_proj(hw_s, af_d.T) * (gc_s.unsqueeze(-1) * g_sf)
                        hf_s = _mos_cayley_inv_step(
                            hf_cur[r0:r1], cf, d_rep, u_f_t_stk, bf_t_stk, g_uu_f, g_ub_f, g_bb_f, r_per_d, dt=-1.0, step_mask=a1_s
                        )
                        m_s = act_m[r0:r1]
                        hf_parts.append(torch.where(m_s, hf_s, hf_cur[r0:r1]))
                        hw_parts.append(torch.where(m_s, hw_s, hw_cur[r0:r1]))
                    hf_cur = torch.cat(hf_parts, dim=0)
                    hw_cur = torch.cat(hw_parts, dim=0)
            return hf_cur, hw_cur

        def _psi_all_w(g_sub: torch.Tensor, row_active: Optional[torch.Tensor] = None) -> torch.Tensor:
            """Evaluates `hw_in(g_sub)` across all rows (`skip_d0_hf=True` since `hf` at `d=0` is unused for gates)."""
            hf_cur = hf_2d.clone()
            hw_cur = hw_2d.clone()
            row_chunk = 8192 if dev.type == "cuda" else 4096
            for d_idx in range(m_cnt - 1, -1, -1):
                g_col = g_sub[:, d_idx]
                act_1d = (g_col > 0.0) & row_active if row_active is not None else (g_col > 0.0)
                act_m = act_1d.unsqueeze(-1)
                g_sw = g_scale_w[d_idx]
                g_sf = g_scale_f[d_idx]
                aw_d = aw_stk[d_idx]
                af_d = af_stk[d_idx]
                if n_rows <= row_chunk:
                    d_rep = torch.full((n_rows,), d_idx, dtype=torch.int32, device=dev)
                    if d_idx == m_cnt - 1:
                        cw = cw_0_all[:, d_idx] * g_col.unsqueeze(-1)
                    else:
                        jctx, _ = _unit_rows_with_2e_cache(torch.cat((hf_cur, bc_2d), dim=-1))
                        cw = torch.matmul(jctx, aw_d.T) * (g_col.unsqueeze(-1) * g_sw)
                    hw_s = _mos_cayley_inv_step(
                        hw_cur, cw, d_rep, u_w_t_stk, bw_t_stk, g_uu_w, g_ub_w, g_bb_w, r_per_d, dt=-1.0, step_mask=act_1d
                    )
                    hw_cur = torch.where(act_m, hw_s, hw_cur)
                    if d_idx > 0:
                        cf = torch.matmul(hw_cur, af_d.T) * (g_col.unsqueeze(-1) * g_sf)
                        hf_s = _mos_cayley_inv_step(
                            hf_cur, cf, d_rep, u_f_t_stk, bf_t_stk, g_uu_f, g_ub_f, g_bb_f, r_per_d, dt=-1.0, step_mask=act_1d
                        )
                        hf_cur = torch.where(act_m, hf_s, hf_cur)
                else:
                    hf_parts: List[torch.Tensor] = []
                    hw_parts: List[torch.Tensor] = []
                    for r0 in range(0, n_rows, row_chunk):
                        r1 = min(n_rows, r0 + row_chunk)
                        cnt = r1 - r0
                        d_rep = torch.full((cnt,), d_idx, dtype=torch.int32, device=dev)
                        gc_s = g_col[r0:r1]
                        a1_s = act_1d[r0:r1]
                        if d_idx == m_cnt - 1:
                            cw = cw_0_all[r0:r1, d_idx] * gc_s.unsqueeze(-1)
                        else:
                            jctx, _ = _unit_rows_with_2e_cache(torch.cat((hf_cur[r0:r1], bc_2d[r0:r1]), dim=-1))
                            cw = torch.matmul(jctx, aw_d.T) * (gc_s.unsqueeze(-1) * g_sw)
                        hw_s = _mos_cayley_inv_step(
                            hw_cur[r0:r1], cw, d_rep, u_w_t_stk, bw_t_stk, g_uu_w, g_ub_w, g_bb_w, r_per_d, dt=-1.0, step_mask=a1_s
                        )
                        m_s = act_m[r0:r1]
                        hw_c_s = torch.where(m_s, hw_s, hw_cur[r0:r1])
                        hw_parts.append(hw_c_s)
                        if d_idx > 0:
                            cf = torch.matmul(hw_c_s, af_d.T) * (gc_s.unsqueeze(-1) * g_sf)
                            hf_s = _mos_cayley_inv_step(
                                hf_cur[r0:r1], cf, d_rep, u_f_t_stk, bf_t_stk, g_uu_f, g_ub_f, g_bb_f, r_per_d, dt=-1.0, step_mask=a1_s
                            )
                            hf_parts.append(torch.where(m_s, hf_s, hf_cur[r0:r1]))
                    hw_cur = torch.cat(hw_parts, dim=0)
                    if d_idx > 0:
                        hf_cur = torch.cat(hf_parts, dim=0)
            return hw_cur

        # Stage 0: Lightweight Zero-Sync Anderson-1 Picard (`4-6` steps)
        all_rows = torch.arange(n_rows, device=dev, dtype=torch.long)
        g_raw_full = _eval_all_gates(hw_2d)
        if k_eff < m_cnt:
            _, top_idx0 = torch.topk(g_raw_full, k=k_eff, dim=-1)
            km0 = torch.zeros_like(g_raw_full)
            km0.scatter_(1, top_idx0, 1.0)
            g_cur = g_raw_full * km0
        else:
            g_cur = g_raw_full.clone()

        best_g = g_cur.clone()
        best_res = torch.full((n_rows,), float("inf"), dtype=torch.float32, device=dev)
        alpha = torch.full((n_rows, 1), 0.75, dtype=torch.float32, device=dev)
        res_prev = torch.full((n_rows,), float("inf"), dtype=torch.float32, device=dev)
        g_prev = torch.zeros_like(g_cur)
        r_prev = torch.zeros_like(g_cur)
        has_prev = torch.zeros(n_rows, dtype=torch.bool, device=dev)
        active_mask = torch.ones(n_rows, dtype=torch.bool, device=dev)

        n_picard = min(4, max(1, int(max_iters)))
        for _ in range(n_picard):
            hw_cand = _psi_all_w(g_cur, row_active=active_mask)
            g_new = _eval_routed_gates(hw_cand)
            r_cur = g_new - g_cur
            row_res = r_cur.abs().amax(dim=-1)

            improved = active_mask & (row_res < best_res)
            best_res = torch.where(improved, row_res, best_res)
            best_g = torch.where(improved.unsqueeze(-1), g_cur, best_g)

            still = active_mask & (row_res > tol)
            grew = has_prev & (row_res > res_prev * 1.02)
            a_act = torch.where(grew.unsqueeze(-1), (alpha * 0.5).clamp(min=0.15), alpha)
            alpha = torch.where(still.unsqueeze(-1), a_act, alpha)

            dg = g_cur - g_prev
            dr = r_cur - r_prev
            dr2 = (dr * dr).sum(dim=-1, keepdim=True)
            use_and = (has_prev & (~grew)).unsqueeze(-1) & (dr2 > 1e-16)
            dot_r_dr = (r_cur * dr).sum(dim=-1, keepdim=True)
            theta = torch.where(use_and, dot_r_dr / dr2.clamp(min=1e-16), torch.zeros_like(dr2)).clamp(-0.5, 1.5)
            g_next = (g_cur - theta * dg + a_act * (r_cur - theta * dr)).clamp(0.0, 1.0)

            still_u = still.unsqueeze(-1)
            g_prev = torch.where(still_u, g_cur, g_prev)
            r_prev = torch.where(still_u, r_cur, r_prev)
            res_prev = torch.where(still, row_res, res_prev)
            has_prev = has_prev | still
            g_cur = torch.where(still_u, g_next, g_cur)
            active_mask = still

        if k_eff == 1:
            # Vectorized `[M, chunk_rows]` safeguarded `1x1` Newton-bisection reusing `cw_0_all` (`0` redundant gathers!)
            need_nb = best_res > tol
            smooth_tol_1 = min(float(tol), 1e-7)
            pair_budget_1 = (16384 if (self.d_world * r_max) <= 8192 else 8192) if dev.type == "cuda" else (8192 if r_max <= 8 else 2048)
            row_chunk_1 = max(128, pair_budget_1 // max(1, m_cnt))
            d_grid_base = torch.arange(m_cnt, device=dev, dtype=torch.int32).unsqueeze(1)
            w_cap_m = (1.0 - kappas_vec).clamp(min=0.08)
            w2_cap_m = w_cap_m * w_cap_m

            for r0 in range(0, n_rows, row_chunk_1):
                r1 = min(n_rows, r0 + row_chunk_1)
                r_cnt = r1 - r0
                cnt = m_cnt * r_cnt
                need_r = need_nb[r0:r1]
                need_flat = need_r.unsqueeze(0).expand(m_cnt, r_cnt).reshape(cnt)
                dp = d_grid_base.expand(m_cnt, r_cnt).reshape(cnt)
                hw_p0 = hw_2d[r0:r1].unsqueeze(0).expand(m_cnt, r_cnt, self.d_world).reshape(cnt, self.d_world)
                cw_base = cw_0_all[r0:r1].transpose(0, 1).reshape(cnt, r_max)
                pole_p = poles_mat.unsqueeze(1).expand(m_cnt, r_cnt, self.d_world).reshape(cnt, self.d_world)
                kap_p = kappas_vec.unsqueeze(1).expand(m_cnt, r_cnt).reshape(cnt)
                w2_cap = w2_cap_m.unsqueeze(1).expand(m_cnt, r_cnt).reshape(cnt)

                g0_sub = g_raw_full[r0:r1].transpose(0, 1).reshape(cnt)
                lo = torch.zeros(cnt, dtype=torch.float32, device=dev)
                hi = torch.ones(cnt, dtype=torch.float32, device=dev)
                g_nb = torch.where(
                    g0_sub > 0.0,
                    torch.full((cnt,), 0.5, dtype=torch.float32, device=dev),
                    torch.zeros(cnt, dtype=torch.float32, device=dev),
                )
                best_g_p = g_nb.clone()
                best_hw_p = hw_p0.clone()
                best_res_p = torch.full((cnt,), float("inf"), dtype=torch.float32, device=dev)

                for _ in range(14):
                    still_p = need_flat & (best_res_p > smooth_tol_1)
                    hw_prev, dhw_dg, _ = _mos_cayley_inv_deriv_step(
                        hw_p0,
                        cw_base,
                        g_nb,
                        dp,
                        u_w_t_stk,
                        bw_t_stk,
                        g_uu_w,
                        g_ub_w,
                        g_bb_w,
                        r_per_d,
                        dt=-1.0,
                        need_self=True,
                        step_mask=still_p,
                    )
                    assert dhw_dg is not None
                    cos_sim = (hw_prev * pole_p).sum(dim=-1)
                    delta = cos_sim - kap_p
                    pos = (delta > 0.0).float()
                    dc = delta.clamp(min=0.0)
                    denom = w2_cap + dc * dc
                    r_val = (dc * dc) / denom
                    r_val = torch.where(cos_sim > 1e15, torch.ones_like(r_val), r_val)
                    f_val = r_val - g_nb
                    abs_f = f_val.abs()
                    imp_p = still_p & (abs_f < best_res_p)
                    best_res_p = torch.where(imp_p, abs_f, best_res_p)
                    best_g_p = torch.where(imp_p, g_nb, best_g_p)
                    best_hw_p = torch.where(imp_p.unsqueeze(-1), hw_prev, best_hw_p)

                    dR_dcos = pos * (2.0 * dc * w2_cap / (denom * denom).clamp(min=1e-24))
                    fp = dR_dcos * (dhw_dg * pole_p).sum(dim=-1) - 1.0
                    lo = torch.where(still_p & (f_val >= 0.0), g_nb, lo)
                    hi = torch.where(still_p & (f_val <= 0.0), g_nb, hi)
                    fp_safe = torch.where(fp.abs() > 1e-6, fp, -torch.ones_like(fp))
                    g_nw = g_nb - f_val / fp_safe
                    use_nw = (g_nw > lo) & (g_nw < hi) & (fp < -1e-6) & torch.isfinite(g_nw)
                    g_nb = torch.where(still_p, torch.where(use_nw, g_nw, 0.5 * (lo + hi)), g_nb)

                g_sol_mr = best_g_p.view(m_cnt, r_cnt).transpose(0, 1)  # [r_cnt, M]
                g_vec_d = torch.diag_embed(g_sol_mr)  # [r_cnt, M, M]
                routed_mr = _eval_routed_gates(best_hw_p).view(m_cnt, r_cnt, m_cnt).transpose(0, 1)  # [r_cnt, M, M]
                cand_res = (routed_mr - g_vec_d).abs().amax(dim=-1)  # [r_cnt, M]
                min_cand_res, best_d_idx = torch.min(cand_res, dim=-1)
                loc_r1 = torch.arange(r_cnt, device=dev, dtype=torch.long)
                best_g_cand = g_vec_d[loc_r1, best_d_idx]
                take_1 = need_r & (min_cand_res < best_res[r0:r1])
                best_res[r0:r1] = torch.where(take_1, min_cand_res, best_res[r0:r1])
                best_g[r0:r1] = torch.where(take_1.unsqueeze(-1), best_g_cand, best_g[r0:r1])
        else:
            # Knife-edge top_k guard on Stage-0 converged rows (catches < 5e-6 tie disagreements with self.forward)
            if k_eff < m_cnt:
                hf_cv, hw_cv = _psi_subset(all_rows, best_g)
                g_cv = _eval_all_gates(hw_cv)
                top_cv, _ = torch.topk(g_cv, k=k_eff + 1, dim=-1)
                gap_cv = top_cv[:, k_eff - 1] - top_cv[:, k_eff]
                hf_ef, hw_ef = self.forward(hf_cv, hw_cv, bc_2d)
                fwd_err = torch.maximum(
                    (hf_ef - hf_2d).abs().amax(dim=-1),
                    (hw_ef - hw_2d).abs().amax(dim=-1),
                )
                bad_edge = (best_res <= tol) & (gap_cv < 5e-6) & (fwd_err > max(float(tol) * 10.0, 1.5e-5))
                best_res = torch.where(bad_edge, fwd_err, best_res)

            # Vectorized `[C_masks, chunk_rows, D]` Single-Pass Batched Analytic-Jacobian LM (`<= 20` batched calls!)
            cand_masks = _build_device_candidate_masks(g_raw_full, best_g, k_eff, m_cnt)  # [N, C, k_eff]
            c_cnt = int(cand_masks.shape[1])

            eye_k = torch.eye(k_eff, dtype=torch.float32, device=dev)
            ls_vec = torch.stack(
                (torch.ones((), dtype=torch.float32, device=dev), torch.full((), 0.25, dtype=torch.float32, device=dev))
            ).view(2, 1, 1)
            ls_prio = torch.arange(2, 0, -1, device=dev, dtype=torch.int64).unsqueeze(1)
            smooth_tol = min(float(tol), 1e-7)
            if dev.type == "cuda":
                pair_budget_lm = 8192 if (self.d_world * r_max) <= 8192 else 4096
                if k_eff > 2:
                    pair_budget_lm = max(2048, pair_budget_lm // k_eff)
                row_chunk_lm = max(256, pair_budget_lm // max(1, c_cnt))
            else:
                pair_cap_host = (
                    (6144 if (r_max <= 8 and c_cnt > 6) else (4096 if r_max <= 8 else 1024))
                    if k_eff <= 2
                    else max(256, 2048 // k_eff)
                )
                row_chunk_lm = max(64, pair_cap_host // max(1, c_cnt))

            c_keep = min(c_cnt, 4)
            warm_iters = 1 if c_cnt > c_keep else 0
            polish_iters = 6

            for r0 in range(0, n_rows, row_chunk_lm):
                r1 = min(n_rows, r0 + row_chunk_lm)
                r_cnt = r1 - r0
                hf_slice = hf_2d[r0:r1]
                hw_slice = hw_2d[r0:r1]
                bc_slice = bc_2d[r0:r1]
                cw0_slice = cw_0_all[r0:r1]
                row_unc_r = best_res[r0:r1] > tol
                m_cr = cand_masks[r0:r1].transpose(0, 1).contiguous()  # [c_cnt, r_cnt, k_eff]

                def _eval_slice_fwd(
                    m_sub_cr: torch.Tensor,
                    g_sub_cr: torch.Tensor,
                    act_sub_cr: torch.Tensor,
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    l_out = int(m_sub_cr.shape[0])
                    b_tot = l_out * r_cnt
                    loc_f = torch.arange(b_tot, device=dev, dtype=torch.long)
                    hf_c = hf_slice.unsqueeze(0).expand(l_out, r_cnt, self.d_form).reshape(b_tot, self.d_form).clone()
                    hw_c = hw_slice.unsqueeze(0).expand(l_out, r_cnt, self.d_world).reshape(b_tot, self.d_world).clone()
                    bc_exp = bc_slice.unsqueeze(0).expand(l_out, r_cnt, self.d_bus).reshape(b_tot, self.d_bus)
                    act_flat = act_sub_cr.reshape(b_tot)
                    for pos_rev in range(k_eff - 1, -1, -1):
                        d_2d = m_sub_cr[:, :, pos_rev]
                        d_col = d_2d.reshape(b_tot)
                        g_col = g_sub_cr[:, :, pos_rev].reshape(b_tot)
                        step_m = act_flat & (g_col > 0.0)
                        act_m = step_m.unsqueeze(-1)
                        if pos_rev == k_eff - 1:
                            cw0_sel = torch.gather(
                                cw0_slice.unsqueeze(0).expand(l_out, r_cnt, m_cnt, r_max),
                                2,
                                d_2d.view(l_out, r_cnt, 1, 1).expand(l_out, r_cnt, 1, r_max),
                            ).squeeze(2).reshape(b_tot, r_max)
                            cw = cw0_sel * g_col.unsqueeze(-1)
                        else:
                            jctx, _ = _unit_rows_with_2e_cache(torch.cat((hf_c, bc_exp), dim=-1))
                            cw = torch.matmul(jctx, aw_flat_t).view(b_tot, m_cnt, r_max)[loc_f, d_col] * (
                                g_col * g_scale_w[d_col]
                            ).unsqueeze(-1)
                        hw_prev = _mos_cayley_inv_step(
                            hw_c, cw, d_col, u_w_t_stk, bw_t_stk, g_uu_w, g_ub_w, g_bb_w, r_per_d, dt=-1.0, step_mask=step_m
                        )
                        hw_c = torch.where(act_m, hw_prev, hw_c)
                        if pos_rev > 0:
                            cf = torch.matmul(hw_c, af_flat_t).view(b_tot, m_cnt, r_max)[loc_f, d_col] * (
                                g_col * g_scale_f[d_col]
                            ).unsqueeze(-1)
                            hf_prev = _mos_cayley_inv_step(
                                hf_c, cf, d_col, u_f_t_stk, bf_t_stk, g_uu_f, g_ub_f, g_bb_f, r_per_d, dt=-1.0, step_mask=step_m
                            )
                            hf_c = torch.where(act_m, hf_prev, hf_c)
                    g_all = _eval_all_gates(hw_c).view(l_out, r_cnt, m_cnt)
                    return torch.gather(g_all, 2, m_sub_cr) - g_sub_cr, g_all

                def _eval_slice_analytic_jac(
                    m_sub_cr: torch.Tensor,
                    g_sub_cr: torch.Tensor,
                    act_sub_cr: torch.Tensor,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    c_cur = int(m_sub_cr.shape[0])
                    b_cnt = c_cur * r_cnt
                    m_idx_b = m_sub_cr.reshape(b_cnt, k_eff)
                    g_sub_b = g_sub_cr.reshape(b_cnt, k_eff)
                    act_flat = act_sub_cr.reshape(b_cnt)
                    loc_b = torch.arange(b_cnt, device=dev, dtype=torch.long)
                    hf_c = hf_slice.unsqueeze(0).expand(c_cur, r_cnt, self.d_form).reshape(b_cnt, self.d_form).clone()
                    hw_c = hw_slice.unsqueeze(0).expand(c_cur, r_cnt, self.d_world).reshape(b_cnt, self.d_world).clone()
                    bc_exp = bc_slice.unsqueeze(0).expand(c_cur, r_cnt, self.d_bus).reshape(b_cnt, self.d_bus)
                    hf_dot = torch.zeros((b_cnt, k_eff, self.d_form), dtype=torch.float32, device=dev)
                    hw_dot = torch.zeros((b_cnt, k_eff, self.d_world), dtype=torch.float32, device=dev)
                    zeros_bc_tail = torch.zeros((b_cnt, max(0, k_eff - 1), self.d_bus), dtype=torch.float32, device=dev)

                    for j in range(k_eff - 1, -1, -1):
                        d_2d = m_sub_cr[:, :, j]
                        d_col = d_2d.reshape(b_cnt)
                        g_col = g_sub_b[:, j]
                        act_m = (act_flat & (g_col > 0.0)).unsqueeze(-1)
                        k_prev = k_eff - 1 - j

                        g_sw_d = g_scale_w[d_col]
                        if j == k_eff - 1:
                            c_w_base = torch.gather(
                                cw0_slice.unsqueeze(0).expand(c_cur, r_cnt, m_cnt, r_max),
                                2,
                                d_2d.view(c_cur, r_cnt, 1, 1).expand(c_cur, r_cnt, 1, r_max),
                            ).squeeze(2).reshape(b_cnt, r_max)
                            c_w_dot: Optional[torch.Tensor] = None
                            hw_dot_in: Optional[torch.Tensor] = None
                        else:
                            jctx_raw = torch.cat((hf_c, bc_exp), dim=-1)
                            jctx, jctx_nrm = _unit_rows_with_2e_cache(jctx_raw)
                            c_w_base = torch.matmul(jctx, aw_flat_t).view(b_cnt, m_cnt, r_max)[loc_b, d_col] * g_sw_d.unsqueeze(-1)
                            jctx_dot_in = torch.cat((hf_dot[:, j + 1 :, :], zeros_bc_tail[:, :k_prev, :]), dim=-1)
                            nrm_s, s1_s, s2_s, iz_s = jctx_nrm
                            jctx_exp = jctx.unsqueeze(1).expand(b_cnt, k_prev, joint_dim)
                            nrm_exp = (
                                nrm_s.unsqueeze(1).expand(b_cnt, k_prev, 1),
                                s1_s.unsqueeze(1).expand(b_cnt, k_prev, 1),
                                s2_s.unsqueeze(1).expand(b_cnt, k_prev, 1),
                                iz_s.unsqueeze(1).expand(b_cnt, k_prev, 1),
                            )
                            jctx_dot = _unit_rows_bwd_2e(jctx_dot_in, jctx_exp, nrm_exp)
                            d_exp_w = d_col.view(b_cnt, 1, 1, 1).expand(b_cnt, k_prev, 1, r_max)
                            c_w_dot = (
                                torch.gather(torch.matmul(jctx_dot, aw_flat_t).view(b_cnt, k_prev, m_cnt, r_max), 2, d_exp_w).squeeze(2)
                                * (g_col * g_sw_d).view(b_cnt, 1, 1)
                            )
                            hw_dot_in = hw_dot[:, j + 1 :, :]

                        hw_prev_c, dhw_dg_self, hw_dot_tail = _mos_cayley_inv_deriv_step(
                            hw_c,
                            c_w_base,
                            g_col,
                            d_col,
                            u_w_t_stk,
                            bw_t_stk,
                            g_uu_w,
                            g_ub_w,
                            g_bb_w,
                            r_per_d,
                            dt=-1.0,
                            need_self=True,
                            x_dot=hw_dot_in,
                            c_dot=c_w_dot,
                            step_mask=act_flat,
                        )
                        assert dhw_dg_self is not None
                        hw_c = torch.where(act_m, hw_prev_c, hw_c)
                        hw_dot[:, j, :] = dhw_dg_self
                        if k_prev > 0 and hw_dot_tail is not None:
                            hw_dot[:, j + 1 :, :] = torch.where(act_m.unsqueeze(1), hw_dot_tail, hw_dot[:, j + 1 :, :])

                        if j > 0:
                            g_sf_d = g_scale_f[d_col]
                            k_f = k_eff - j
                            c_f_base = torch.matmul(hw_c, af_flat_t).view(b_cnt, m_cnt, r_max)[loc_b, d_col] * g_sf_d.unsqueeze(-1)
                            d_exp_f = d_col.view(b_cnt, 1, 1, 1).expand(b_cnt, k_f, 1, r_max)
                            c_f_dot = (
                                torch.gather(
                                    torch.matmul(hw_dot[:, j:, :], af_flat_t).view(b_cnt, k_f, m_cnt, r_max),
                                    2,
                                    d_exp_f,
                                ).squeeze(2)
                                * (g_col * g_sf_d).view(b_cnt, 1, 1)
                            )
                            hf_dot_in = hf_dot[:, j:, :] if (j < k_eff - 1) else None
                            hf_prev_c, dhf_dg_self, hf_dot_tail = _mos_cayley_inv_deriv_step(
                                hf_c,
                                c_f_base,
                                g_col,
                                d_col,
                                u_f_t_stk,
                                bf_t_stk,
                                g_uu_f,
                                g_ub_f,
                                g_bb_f,
                                r_per_d,
                                dt=-1.0,
                                need_self=True,
                                x_dot=hf_dot_in,
                                c_dot=c_f_dot,
                                step_mask=act_flat,
                            )
                            assert dhf_dg_self is not None and hf_dot_tail is not None
                            hf_c = torch.where(act_m, hf_prev_c, hf_c)
                            hf_dot[:, j:, :] = torch.where(act_m.unsqueeze(1), hf_dot_tail, hf_dot[:, j:, :])
                            hf_dot[:, j, :] = hf_dot[:, j, :] + dhf_dg_self

                    cos_all = torch.matmul(hw_c.float(), poles_mat.T)  # [B, M]
                    res_all = c1_spherical_cap_resonance(cos_all, kappas_vec.unsqueeze(0))
                    g_all = torch.where(cos_all > 1e15, torch.ones_like(res_all), res_all)
                    r_sub = torch.gather(g_all, 1, m_idx_b) - g_sub_b

                    p_sel = poles_mat[m_idx_b]  # [B, k, D_w]
                    kap_sel = kappas_vec[m_idx_b]  # [B, k]
                    cos_sim = torch.gather(cos_all, 1, m_idx_b)  # [B, k]
                    delta = cos_sim - kap_sel
                    pos = (delta > 0.0).float()
                    dc = delta.clamp(min=0.0)
                    w_cap = (1.0 - kap_sel).clamp(min=0.08)
                    w2_cap = w_cap * w_cap
                    denom = w2_cap + dc * dc
                    dR_dcos = pos * (2.0 * dc * w2_cap / (denom * denom).clamp(min=1e-24))  # [B, k]
                    dcos_dg = torch.bmm(p_sel, hw_dot.transpose(-2, -1))  # [B, k, k]
                    j_mat = dR_dcos.unsqueeze(-1) * dcos_dg - eye_k.unsqueeze(0)
                    return r_sub.view(c_cur, r_cnt, k_eff), j_mat, g_all.view(c_cur, r_cnt, m_cnt)

                def _run_lm_stage(
                    m_st_cr: torch.Tensor,
                    g_init_cr: torch.Tensor,
                    r_init_cr: torch.Tensor,
                    ga_init_cr: torch.Tensor,
                    n_iters: int,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    c_cur = int(m_st_cr.shape[0])
                    p_cnt = c_cur * r_cnt
                    m_idx_p = m_st_cr.reshape(p_cnt, k_eff)
                    row_unc_p = row_unc_r.unsqueeze(0).expand(c_cur, r_cnt).reshape(p_cnt)
                    loc_p = torch.arange(p_cnt, device=dev, dtype=torch.long)

                    g_s = g_init_cr.reshape(p_cnt, k_eff).clone()
                    r_s = r_init_cr.reshape(p_cnt, k_eff).clone()
                    best_local_g_all = ga_init_cr.reshape(p_cnt, m_cnt).clone()
                    res_s = r_s.abs().amax(dim=-1)
                    n2_s = (r_s * r_s).sum(dim=-1)
                    best_local_g = g_s.clone()
                    best_local_r = r_s.clone()
                    best_local_res = res_s.clone()
                    mu_s = torch.full((p_cnt,), 1e-4, dtype=torch.float32, device=dev)
                    stall_s = torch.zeros((p_cnt,), dtype=torch.long, device=dev)
                    m_rep2 = m_st_cr.repeat(2, 1, 1)

                    for _ in range(n_iters):
                        still_s = row_unc_p & (res_s > smooth_tol) & (stall_s < 4)
                        still_cr = still_s.view(c_cur, r_cnt)
                        r_eval_cr, jm, _ = _eval_slice_analytic_jac(m_st_cr, g_s.view(c_cur, r_cnt, k_eff), still_cr)
                        dg_s = _solve_lm_normal_eq(jm, r_eval_cr.reshape(p_cnt, k_eff), mu_s, eye_k)
                        dg_s = torch.where(still_s.unsqueeze(-1), dg_s, torch.zeros_like(dg_s))

                        g_try_2 = (g_s.unsqueeze(0) + ls_vec * dg_s.unsqueeze(0)).clamp(0.0, 1.0)
                        r_try_cr, g_all_cr = _eval_slice_fwd(
                            m_rep2,
                            g_try_2.reshape(2 * c_cur, r_cnt, k_eff),
                            still_cr.repeat(2, 1),
                        )
                        r_try_2 = r_try_cr.reshape(2, p_cnt, k_eff)
                        g_all_2 = g_all_cr.reshape(2, p_cnt, m_cnt)
                        n2_try_2 = (r_try_2 * r_try_2).sum(dim=-1)
                        ok_2 = still_s.unsqueeze(0) & (n2_try_2 < (n2_s.unsqueeze(0) * (1.0 - 1e-4 * ls_vec.squeeze(-1))))
                        acc_s = ok_2.any(dim=0)
                        best_ls_idx = torch.argmax(torch.where(ok_2, ls_prio, 0), dim=0)
                        g_ac = g_try_2[best_ls_idx, loc_p]
                        r_ac = r_try_2[best_ls_idx, loc_p]
                        n2_ac = n2_try_2[best_ls_idx, loc_p]
                        g_all_ac = g_all_2[best_ls_idx, loc_p]

                        mu_s = torch.where(
                            still_s,
                            torch.where(acc_s, (mu_s * 0.3).clamp(min=1e-9), (mu_s * 4.0).clamp(max=1e4)),
                            mu_s,
                        )
                        stall_s = torch.where(
                            still_s,
                            torch.where(acc_s, torch.zeros_like(stall_s), torch.where(mu_s >= 1e2, stall_s + 1, stall_s)),
                            stall_s,
                        )
                        g_s = torch.where(acc_s.unsqueeze(-1), g_ac, g_s)
                        r_s = torch.where(acc_s.unsqueeze(-1), r_ac, r_s)
                        n2_s = torch.where(acc_s, n2_ac, n2_s)
                        ra_max = r_ac.abs().amax(dim=-1)
                        res_s = torch.where(acc_s, ra_max, res_s)
                        imp = acc_s & (ra_max < best_local_res)
                        best_local_res = torch.where(imp, ra_max, best_local_res)
                        best_local_g = torch.where(imp.unsqueeze(-1), g_ac, best_local_g)
                        best_local_r = torch.where(imp.unsqueeze(-1), r_ac, best_local_r)
                        best_local_g_all = torch.where(imp.unsqueeze(-1), g_all_ac, best_local_g_all)

                    g_full_sol = torch.zeros(p_cnt, m_cnt, dtype=torch.float32, device=dev)
                    g_full_sol.scatter_(1, m_idx_p, best_local_g)
                    if k_eff < m_cnt:
                        _, top_idx_p = torch.topk(best_local_g_all, k=k_eff, dim=-1)
                        keep_mask_p = torch.zeros_like(best_local_g_all)
                        keep_mask_p.scatter_(1, top_idx_p, 1.0)
                        tres_p = ((best_local_g_all * keep_mask_p) - g_full_sol).abs().amax(dim=-1)
                        in_sum = torch.gather(best_local_g_all, 1, m_idx_p).sum(dim=-1)
                        topk_sum = torch.topk(best_local_g_all, k=k_eff, dim=-1).values.sum(dim=-1)
                        sc_p = best_local_res + (topk_sum - in_sum).clamp(min=0.0)
                    else:
                        tres_p = (best_local_g_all - g_full_sol).abs().amax(dim=-1)
                        sc_p = best_local_res
                    tres_cr = torch.where(row_unc_p, tres_p, float("inf")).view(c_cur, r_cnt)
                    sc_cr = sc_p.view(c_cur, r_cnt)
                    return (
                        tres_cr,
                        best_local_g.view(c_cur, r_cnt, k_eff),
                        sc_cr,
                        best_local_r.view(c_cur, r_cnt, k_eff),
                        best_local_g_all.view(c_cur, r_cnt, m_cnt),
                    )

                # Multi-start initialization (`3-4` starts evaluated in `[c_cnt, r_cnt]` without `4x` peak HBM!)
                g_best_cr = torch.gather(
                    best_g[r0:r1].unsqueeze(0).expand(c_cnt, r_cnt, m_cnt), 2, m_cr
                ).clamp(0.0, 1.0)
                g_raw_cr = torch.gather(
                    g_raw_full[r0:r1].unsqueeze(0).expand(c_cnt, r_cnt, m_cnt), 2, m_cr
                ).clamp(0.0, 1.0)
                if c_cnt > 6:
                    g_alt_cr = torch.where(
                        g_raw_cr > 0.25,
                        0.5 * g_raw_cr,
                        torch.full_like(g_raw_cr, 0.35),
                    )
                    starts_list = (g_best_cr, g_raw_cr, g_alt_cr)
                else:
                    starts_list = (
                        g_best_cr,
                        g_raw_cr,
                        0.5 * g_raw_cr,
                        torch.full_like(g_raw_cr, 0.35),
                    )
                act_init_cr = row_unc_r.unsqueeze(0).expand(c_cnt, r_cnt)
                g_init_cr = starts_list[0]
                r_init_cr, ga_init_cr = _eval_slice_fwd(m_cr, g_init_cr, act_init_cr)
                res_init_cr = r_init_cr.abs().amax(dim=-1)
                for st_cand in starts_list[1:]:
                    r_st_c, ga_st_c = _eval_slice_fwd(m_cr, st_cand, act_init_cr)
                    res_st_c = r_st_c.abs().amax(dim=-1)
                    imp_st = res_st_c < res_init_cr
                    res_init_cr = torch.where(imp_st, res_st_c, res_init_cr)
                    g_init_cr = torch.where(imp_st.unsqueeze(-1), st_cand, g_init_cr)
                    r_init_cr = torch.where(imp_st.unsqueeze(-1), r_st_c, r_init_cr)
                    ga_init_cr = torch.where(imp_st.unsqueeze(-1), ga_st_c, ga_init_cr)

                if warm_iters > 0:
                    _, warm_g, warm_sc, warm_r, warm_ga = _run_lm_stage(
                        m_cr, g_init_cr, r_init_cr, ga_init_cr, warm_iters
                    )
                    _, keep_idx = torch.topk(warm_sc, k=c_keep, dim=0, largest=False)
                    m_cr = torch.gather(m_cr, 0, keep_idx.unsqueeze(-1).expand(c_keep, r_cnt, k_eff))
                    g_init_cr = torch.gather(warm_g, 0, keep_idx.unsqueeze(-1).expand(c_keep, r_cnt, k_eff))
                    r_init_cr = torch.gather(warm_r, 0, keep_idx.unsqueeze(-1).expand(c_keep, r_cnt, k_eff))
                    ga_init_cr = torch.gather(warm_ga, 0, keep_idx.unsqueeze(-1).expand(c_keep, r_cnt, m_cnt))

                pol_tres, pol_g, pol_sc, _, _ = _run_lm_stage(
                    m_cr, g_init_cr, r_init_cr, ga_init_cr, polish_iters
                )
                min_tres, min_t_idx = torch.min(pol_tres, dim=0)
                min_sc, min_s_idx = torch.min(pol_sc, dim=0)
                use_soft_tie = (min_tres > tol) & (min_sc < min_tres)
                min_c_idx = torch.where(use_soft_tie, min_s_idx, min_t_idx)
                eff_cand_res = torch.where(use_soft_tie, min_sc, min_tres)
                loc_r2 = torch.arange(r_cnt, device=dev, dtype=torch.long)
                best_c_g = pol_g[min_c_idx, loc_r2]
                best_c_mask = m_cr[min_c_idx, loc_r2]
                g_cand_r = torch.zeros(r_cnt, m_cnt, dtype=torch.float32, device=dev)
                g_cand_r.scatter_(1, best_c_mask, best_c_g)
                take_r = row_unc_r & (eff_cand_res < best_res[r0:r1])
                best_res[r0:r1] = torch.where(take_r, eff_cand_res, best_res[r0:r1])
                best_g[r0:r1] = torch.where(take_r.unsqueeze(-1), g_cand_r, best_g[r0:r1])

        hf_in, hw_in = _psi_subset(all_rows, best_g)
        if k_eff < m_cnt:
            hf_chk, hw_chk = self.forward(hf_in, hw_in, bc_2d)
            chk_err = torch.maximum(
                (hf_chk - hf_2d).abs().amax(dim=-1),
                (hw_chk - hw_2d).abs().amax(dim=-1),
            )
            cos_in = torch.matmul(hw_in.float(), poles_mat.T)
            in_m = best_g > 0.0
            in_cnt = in_m.sum(dim=-1)
            cos_in_min = torch.where(in_m, cos_in, torch.full_like(cos_in, 1e9)).amin(dim=-1)
            idx_in_min = torch.where(in_m, cos_in, torch.full_like(cos_in, 1e9)).argmin(dim=-1)
            cos_out_max = torch.where(~in_m, cos_in, torch.full_like(cos_in, -1e9)).amax(dim=-1)
            idx_out_max = torch.where(~in_m, cos_in, torch.full_like(cos_in, -1e9)).argmax(dim=-1)
            cos_gap = cos_out_max - cos_in_min
            need_tie_nudge = (
                (chk_err > max(float(tol) * 10.0, 1.5e-5))
                & (in_cnt == k_eff)
                & (cos_gap >= -1e-6)
                & (cos_gap <= 5e-6)
            )
            p_diff = poles_mat[idx_in_min] - poles_mat[idx_out_max]
            p_diff_u = project_rows_to_unit_sphere(p_diff)
            nudge_eps = (cos_gap.clamp(min=0.0) + 5e-7).clamp(max=4e-6).unsqueeze(-1)
            hw_nudged = project_rows_to_unit_sphere(hw_in + nudge_eps * p_diff_u)
            hf_nchk, hw_nchk = self.forward(hf_in, hw_nudged, bc_2d)
            nchk_err = torch.maximum(
                (hf_nchk - hf_2d).abs().amax(dim=-1),
                (hw_nchk - hw_2d).abs().amax(dim=-1),
            )
            accept_nudge = need_tie_nudge & (nchk_err < chk_err)
            hw_in = torch.where(accept_nudge.unsqueeze(-1), hw_nudged, hw_in)
        return (
            hf_in.to(hf_out.dtype).reshape(*orig_shape, self.d_form).detach(),
            hw_in.to(hw_out.dtype).reshape(*orig_shape, self.d_world).detach(),
        )

    @torch.no_grad()
    def invert_and_local_credit(
        self,
        hf_out: torch.Tensor,
        hw_out: torch.Tensor,
        bus_ctx: torch.Tensor,
        ghf_out: torch.Tensor,
        ghw_out: torch.Tensor,
    ) -> Dict[str, Any]:
        """Pure `@torch.no_grad()` MoS bank reversal + chunked local credit (`0` host syncs, `<= 64 MB`)."""
        assert not torch.is_grad_enabled()
        if (not self.enabled) or len(self.specialists) == 0 or hf_out.numel() == 0:
            return {
                "hf_in": hf_out.detach(),
                "hw_in": hw_out.detach(),
                "ghf_in": ghf_out.detach(),
                "ghw_in": ghw_out.detach(),
                "grad_bus": torch.zeros_like(bus_ctx),
                "spec_grads": {},
            }

        if self.pinned_domains is not None:
            cand_names = [d for d in self.pinned_domains if d in self.specialists]
        else:
            cand_names = list(self.specialists.keys())
        if not cand_names:
            return {
                "hf_in": hf_out.detach(),
                "hw_in": hw_out.detach(),
                "ghf_in": ghf_out.detach(),
                "ghw_in": ghw_out.detach(),
                "grad_bus": torch.zeros_like(bus_ctx),
                "spec_grads": {},
            }

        orig_shape = hf_out.shape[:-1]
        n_rows = int(hf_out.numel() // self.d_form)
        hf_in_full, hw_in_full = self.invert_bank(hf_out, hw_out, bus_ctx)
        hf_in_2d = hf_in_full.reshape(n_rows, self.d_form).float()
        hw_in_2d = hw_in_full.reshape(n_rows, self.d_world).float()
        hf_out_2d = hf_out.detach().reshape(n_rows, self.d_form).float()
        hw_out_2d = hw_out.detach().reshape(n_rows, self.d_world).float()
        bc_2d = bus_ctx.detach().reshape(n_rows, self.d_bus).float()
        ghf_out_2d = ghf_out.detach().reshape(n_rows, self.d_form).float()
        ghw_out_2d = ghw_out.detach().reshape(n_rows, self.d_world).float()

        gates_list = [self.specialists[d].compute_resonance(hw_in_2d) for d in cand_names]  # type: ignore[attr-defined]
        gates_mat = torch.stack(gates_list, dim=-1)  # [N, M]
        k_eff = min(self.top_k, len(cand_names))
        if k_eff < len(cand_names):
            _, top_idx = torch.topk(gates_mat, k=k_eff, dim=-1)
            keep_mask = torch.zeros_like(gates_mat)
            keep_mask.scatter_(1, top_idx, 1.0)
            routed_gates = gates_mat * keep_mask
        else:
            routed_gates = gates_mat

        spec_grads: Dict[str, Dict[str, torch.Tensor]] = {}
        for d_name in cand_names:
            sp: MoSSymplecticDomainSpecialist = self.specialists[d_name]  # type: ignore[assignment]
            spec_grads[d_name] = {
                "u_form_scar": torch.zeros_like(sp.u_form_scar, dtype=torch.float32),
                "a_form_scar": torch.zeros_like(sp.a_form_scar, dtype=torch.float32),
                "b_form_scar": torch.zeros_like(sp.b_form_scar, dtype=torch.float32),
                "gamma_form": torch.zeros_like(sp.gamma_form, dtype=torch.float32),
                "u_world_scar": torch.zeros_like(sp.u_world_scar, dtype=torch.float32),
                "a_world_scar": torch.zeros_like(sp.a_world_scar, dtype=torch.float32),
                "b_world_scar": torch.zeros_like(sp.b_world_scar, dtype=torch.float32),
                "gamma_world": torch.zeros_like(sp.gamma_world, dtype=torch.float32),
                "domain_pole": torch.zeros_like(sp.domain_pole, dtype=torch.float32),
                "horizon_kappa": torch.zeros_like(sp.horizon_kappa, dtype=torch.float32),
            }

        ghf_in_parts: List[torch.Tensor] = []
        ghw_in_parts: List[torch.Tensor] = []
        gbus_parts: List[torch.Tensor] = []
        row_chunk = 2048
        for r0 in range(0, n_rows, row_chunk):
            r1 = min(n_rows, r0 + row_chunk)
            hf_cur = hf_out_2d[r0:r1].clone()
            hw_cur = hw_out_2d[r0:r1].clone()
            ghf_cur = ghf_out_2d[r0:r1].clone()
            ghw_cur = ghw_out_2d[r0:r1].clone()
            bc_c = bc_2d[r0:r1]
            hw_gate_c = hw_in_2d[r0:r1]
            gbus_c = torch.zeros_like(bc_c)
            ghw_gate_c = torch.zeros_like(hw_cur)

            for d_idx in range(len(cand_names) - 1, -1, -1):
                d_name = cand_names[d_idx]
                sp = self.specialists[d_name]  # type: ignore[assignment]
                g_col = routed_gates[r0:r1, d_idx]
                act_m = (g_col > 0.0).unsqueeze(-1)
                ghf_m = torch.where(act_m, ghf_cur, torch.zeros_like(ghf_cur))
                ghw_m = torch.where(act_m, ghw_cur, torch.zeros_like(ghw_cur))
                g_m = torch.where(g_col > 0.0, g_col, torch.zeros_like(g_col))
                hf_d, hw_d, ghf_d, ghw_d, gbc_d, g_dict = sp.invert_and_local_credit_rows(
                    hf_cur, hw_cur, bc_c, g_m, ghf_m, ghw_m, gate_hw_in=hw_gate_c
                )
                ghw_gate_d = g_dict.pop("_ghw_gate", None)
                hf_cur = torch.where(act_m, hf_d, hf_cur)
                hw_cur = torch.where(act_m, hw_d, hw_cur)
                ghf_cur = torch.where(act_m, ghf_d, ghf_cur)
                ghw_cur = torch.where(act_m, ghw_d, ghw_cur)
                if ghw_gate_d is not None:
                    ghw_gate_c = ghw_gate_c + torch.where(act_m, ghw_gate_d, torch.zeros_like(ghw_gate_d))
                gbus_c = gbus_c + torch.where(act_m, gbc_d, torch.zeros_like(gbc_d))
                acc = spec_grads[d_name]
                for k_g, v_g in g_dict.items():
                    acc[k_g].add_(v_g.float())

            ghf_in_parts.append(ghf_cur)
            ghw_in_parts.append(ghw_cur + ghw_gate_c)
            gbus_parts.append(gbus_c)

        ghf_in_2d = torch.cat(ghf_in_parts, dim=0)
        ghw_in_2d = torch.cat(ghw_in_parts, dim=0)
        gbus_2d = torch.cat(gbus_parts, dim=0)
        return {
            "hf_in": hf_in_2d.to(hf_out.dtype).reshape(*orig_shape, self.d_form),
            "hw_in": hw_in_2d.to(hw_out.dtype).reshape(*orig_shape, self.d_world),
            "ghf_in": ghf_in_2d.to(ghf_out.dtype).reshape(*orig_shape, self.d_form),
            "ghw_in": ghw_in_2d.to(ghw_out.dtype).reshape(*orig_shape, self.d_world),
            "grad_bus": gbus_2d.to(bus_ctx.dtype).reshape(*orig_shape, self.d_bus),
            "spec_grads": spec_grads,
        }

    @torch.no_grad()
    def step_no_grad_(
        self,
        mos_cred: Dict[str, Any],
        e8_lr: float = 1.6e-2,
        pole_lr: float = 2.0e-2,
        scalar_lr: float = 4.0e-3,
    ) -> int:
        """Pure `@torch.no_grad()` Riemannian tangent update across active MoS specialists (`0` syncs)."""
        assert not torch.is_grad_enabled()
        spec_grads: Dict[str, Dict[str, torch.Tensor]] = mos_cred.get("spec_grads", {})
        updated = 0
        for d_name, g_dict in spec_grads.items():
            if d_name not in self.specialists:
                continue
            sp: MoSSymplecticDomainSpecialist = self.specialists[d_name]  # type: ignore[assignment]
            for attr_nm in (
                "u_form_scar",
                "a_form_scar",
                "b_form_scar",
                "u_world_scar",
                "a_world_scar",
                "b_world_scar",
            ):
                p_obj = getattr(sp, attr_nm)
                g_obj = g_dict[attr_nm]
                p_u = project_rows_to_unit_sphere(p_obj.data.float())
                g_f = torch.where(torch.isfinite(g_obj), g_obj.float(), torch.zeros_like(g_obj))
                g_tan = g_f - (g_f * p_u).sum(dim=-1, keepdim=True) * p_u
                g_s, _, iz = _scale_global_2e(g_tan)
                nrm = torch.linalg.vector_norm(g_s, ord=2, dim=-1, keepdim=True)
                act = (~iz) & (nrm > 1e-8) & torch.isfinite(nrm)
                u_tan = torch.where(act, g_s / nrm.clamp(min=1e-8), torch.zeros_like(g_s))
                p_next = riemannian_exp_retract_2d(p_u, -float(e8_lr) * u_tan)
                p_obj.data.copy_(p_next.to(p_obj.dtype))

            # Domain pole tangent retraction on S^{D_w - 1}
            pole_u = project_rows_to_unit_sphere(sp.domain_pole.data.float().unsqueeze(0))
            gp = g_dict["domain_pole"].float().unsqueeze(0)
            gp = torch.where(torch.isfinite(gp), gp, torch.zeros_like(gp))
            gp_tan = gp - (gp * pole_u).sum(dim=-1, keepdim=True) * pole_u
            gp_s, _, iz_p = _scale_global_2e(gp_tan)
            pnrm = torch.linalg.vector_norm(gp_s, ord=2, dim=-1, keepdim=True)
            p_act = (~iz_p) & (pnrm > 1e-8) & torch.isfinite(pnrm)
            pu_tan = torch.where(p_act, gp_s / pnrm.clamp(min=1e-8), torch.zeros_like(gp_s))
            pole_next = riemannian_exp_retract_2d(pole_u, -float(pole_lr) * pu_tan).squeeze(0)
            sp.domain_pole.data.copy_(pole_next.to(sp.domain_pole.dtype))

            # Scalar gates gamma_form, gamma_world, horizon_kappa
            for s_attr, lo_v, hi_v in (("gamma_form", -2.5, 2.5), ("gamma_world", -2.5, 2.5), ("horizon_kappa", -0.20, 0.92)):
                p_sc = getattr(sp, s_attr)
                g_sc = g_dict[s_attr].float()
                g_sc = torch.where(torch.isfinite(g_sc), g_sc, torch.zeros_like(g_sc))
                # Normalize extreme magnitudes smoothly while preserving small-step proportionality
                g_abs = g_sc.abs()
                g_eff = torch.where(g_abs > 1.0, g_sc / g_abs, g_sc)
                p_next_sc = (p_sc.data.float() - float(scalar_lr) * g_eff).clamp(lo_v, hi_v)
                p_sc.data.copy_(p_next_sc.to(p_sc.dtype))
            updated += 1
        return updated

    @torch.no_grad()
    def save_packed_mos_container(self, path: Union[str, Path]) -> int:
        meta = {
            "kind": "mos_geodesic_domain_bank_v9_1",
            "d_form": self.d_form,
            "d_world": self.d_world,
            "d_bus": self.d_bus,
            "top_k": self.top_k,
            "domains": [
                {"name": name, "scar_rank": int(spec.scar_rank)}  # type: ignore[attr-defined]
                for name, spec in self.specialists.items()
            ],
        }
        arrays: Dict[str, np.ndarray] = {}
        for spec in self.specialists.values():
            arrays.update(spec.export_packed_arrays())  # type: ignore[attr-defined]
        return save_scarfield_v7_container(meta, arrays, path)

    @classmethod
    @torch.no_grad()
    def load_packed_mos_container(cls, path: Union[str, Path], verify_crc: bool = True) -> "MoSGeodesicDomainBank":
        ct = ScarFieldMmapContainer(path, verify_crc=verify_crc)
        cfg = ct.config
        bank = cls(
            d_form=int(cfg["d_form"]),
            d_world=int(cfg["d_world"]),
            d_bus=int(cfg["d_bus"]),
            top_k=int(cfg.get("top_k", 1)),
        )
        for d_meta in cfg.get("domains", []):
            spec = bank.register_specialist(
                domain_name=str(d_meta["name"]),
                scar_rank=int(d_meta["scar_rank"]),
            )
            spec.load_packed_arrays_(ct.arrays)
        ct.close()
        return bank

"""Zero-Gaussian harmonic substrate, 2^E Sterbenz-Dekker math, Gosset E8, and C^1 ternary scars."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from scar_field.e8_lattice import (
    _align_outer_pair_2e,
    _combine_row_dots_2e,
    _cuda_tc_bmm_f32,
    _cuda_tc_dtype,
    _cuda_tc_gemm_f32,
    _cuda_tc_outer_f32,
    _pow2_exp_f32,
    _pow2_row_scales_2e,
    _riemannian_sphere_tangent_pullback_2e,
    _scale_by_pow2_2step,
    _scale_by_pow2_3step,
    _scale_global_2e,
    _scale_rows_2e,
    _unscale_2e_pair,
    build_canonical_e8_lut256,
    build_harmonic_unit_frame,
    fwht64_rademacher,
    project_rows_to_unit_sphere as _base_project_rows_to_unit_sphere,
    quantize_ternary_pure,
    rademacher_signs_det,
    rational_c1_ternary_riemannian_pullback,
    riemannian_exp_retract_2d,
    svd_reduced_safe,
)
from scar_field.metal_kernels import (
    _MSL_FLOAT_DTYPES,
    _MSL_SUPPORTED,
    msl_conway_sloane_e8_encode,
    msl_e8_fwht64_ternary_vernier_bwd_x,
    msl_e8_fwht64_ternary_vernier_fwd,
)
from scar_field.triton_kernels import conway_sloane_e8_cuda_fast

_SCALAR_TENSOR_CACHE: Dict[Tuple[str, Optional[int], float, torch.dtype], torch.Tensor] = {}


def get_scalar_tensor(
    device: torch.device,
    val: float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Returns a cached 0-D device scalar tensor (CUDA-Graph safe, zero per-step host alloc)."""
    fval = float(val)
    key = (device.type, device.index, fval, dtype)
    cached = _SCALAR_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.full((), fval, dtype=dtype, device=device)
    if len(_SCALAR_TENSOR_CACHE) >= 128:
        _SCALAR_TENSOR_CACHE.pop(next(iter(_SCALAR_TENSOR_CACHE)))
    _SCALAR_TENSOR_CACHE[key] = t
    return t


def cuda_tc_dtype(dev: torch.device) -> torch.dtype:
    """Returns `bfloat16` on Ampere+ (`sm >= 8.0`) and `float16` on Volta/Turing (`sm < 8.0`)."""
    return _cuda_tc_dtype(dev)


def tc_gemm_f32(
    a_f32: torch.Tensor,
    b_2d: torch.Tensor,
    *,
    a_is_2e_scaled: bool = False,
    b_is_bounded: bool = True,
) -> torch.Tensor:
    """Portable FP32-accumulating GEMM using Tensor Cores on CUDA and FP32 matmul elsewhere."""
    if a_f32.device.type == "cuda":
        return _cuda_tc_gemm_f32(
            a_f32,
            b_2d,
            a_is_2e_scaled=a_is_2e_scaled,
            b_is_bounded=b_is_bounded,
        )
    return torch.matmul(a_f32.float(), b_2d.float())


def tc_bmm_f32(
    a_nd: torch.Tensor,
    b_nd: torch.Tensor,
    *,
    a_is_2e_scaled: bool = False,
    b_is_bounded: bool = False,
) -> torch.Tensor:
    """Portable FP32-accumulating batched GEMM across CUDA, MPS, and CPU."""
    if a_nd.device.type == "cuda":
        return _cuda_tc_bmm_f32(
            a_nd,
            b_nd,
            a_is_2e_scaled=a_is_2e_scaled,
            b_is_bounded=b_is_bounded,
        )
    return torch.matmul(a_nd.float(), b_nd.float())


def tc_outer_f32(lhs_2d: torch.Tensor, rhs_2d: torch.Tensor) -> torch.Tensor:
    """Portable FP32-accumulating outer product `lhs_2d.T @ rhs_2d`."""
    if lhs_2d.device.type == "cuda":
        return _cuda_tc_outer_f32(lhs_2d, rhs_2d)
    return lhs_2d.float().T @ rhs_2d.float()


pow2_row_scales_2e = _pow2_row_scales_2e
pow2_exp_f32 = _pow2_exp_f32
scale_by_pow2_2step = _scale_by_pow2_2step
scale_by_pow2_3step = _scale_by_pow2_3step
scale_rows_2e = _scale_rows_2e
scale_global_2e = _scale_global_2e
unscale_2e_pair = _unscale_2e_pair
align_outer_pair_2e = _align_outer_pair_2e
combine_row_dots_2e = _combine_row_dots_2e


@torch.no_grad()
def project_rows_to_unit_sphere(w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Sterbenz-Dekker 2^E row-wise unit-sphere projection (`||w_o||_2 == 1`, zero row stays `0.0`)."""
    if w.numel() == 0:
        return w.clone()
    out = _base_project_rows_to_unit_sphere(w.float(), eps=eps)
    return out.to(w.dtype)


project_rows_to_unit_sphere_2e = project_rows_to_unit_sphere


@torch.no_grad()
def unit_rows_with_2e_cache(
    x: torch.Tensor, eps: float = 1e-8
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Computes `u = x / ||x||_2` via FTZ-immune 2^E scaling and returns `(u, (x_ref, e_x, is_zero, nrm_s))`."""
    if x.numel() == 0:
        empty_i = x.new_empty((*x.shape[:-1], 1), dtype=torch.int32)
        empty_f = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
        return x.clone(), (
            x.float(),
            empty_i,
            torch.ones((*x.shape[:-1], 1), dtype=torch.bool, device=x.device),
            empty_f,
        )
    xf = x.float()
    xs, e_x, is_zero = _scale_rows_2e(xf)
    nrm_s = torch.linalg.vector_norm(xs, ord=2, dim=-1, keepdim=True)
    nrm_safe = torch.where(is_zero, xs.new_full(nrm_s.shape, eps), nrm_s).clamp(min=eps)
    u = torch.where(is_zero, torch.zeros_like(xs), xs / nrm_safe)
    return u.to(x.dtype), (xf, e_x, is_zero, nrm_safe)


@torch.no_grad()
def unit_rows_bwd_2e(
    g_u: torch.Tensor,
    u: torch.Tensor,
    cache_2e: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Exact degree-(-1) Riemannian tangent pullback through `unit_rows_with_2e_cache`."""
    x_ref, _, _, _ = cache_2e
    return _riemannian_sphere_tangent_pullback_2e(g_u.float(), x_ref).to(g_u.dtype)


@torch.no_grad()
def safe_l2_norm_2e(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """2^E-safe L2 norm immune to overflow/underflow across `1e-40 .. 1e20`."""
    if x.numel() == 0:
        out_shape = list(x.shape)
        if keepdim:
            out_shape[dim] = 1
        else:
            out_shape.pop(dim)
        return x.new_zeros(out_shape)
    xf = x.float()
    amax = xf.abs().amax(dim=dim, keepdim=True)
    e_x, iz = _pow2_exp_f32(amax)
    xs = _scale_by_pow2_2step(xf, -e_x)
    nrm_s = torch.linalg.vector_norm(xs, ord=2, dim=dim, keepdim=True)
    nrm = torch.where(iz, torch.zeros_like(nrm_s), _scale_by_pow2_2step(nrm_s, e_x))
    if not keepdim:
        nrm = nrm.squeeze(dim)
    return nrm.to(x.dtype)


@torch.no_grad()
def safe_unit_anchor_dot_2e(x: torch.Tensor, anchors_u: torch.Tensor) -> torch.Tensor:
    """Computes `x @ anchors_u.T` clamped to `[-1, 1]` with `2^E` safety."""
    if x.numel() == 0:
        return x.new_zeros((*x.shape[:-1], anchors_u.shape[0]))
    if x.device.type == "cuda":
        dots = _cuda_tc_gemm_f32(x.float(), anchors_u.float().T, a_is_2e_scaled=True, b_is_bounded=True)
    else:
        dots = torch.matmul(x.float(), anchors_u.float().T)
    return torch.nan_to_num(dots, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0).to(x.dtype)


@torch.no_grad()
def encode_e8_conway_sloane(
    w_rot_scaled: torch.Tensor,
    lut_e8: torch.Tensor,
    *,
    need_codes: bool = True,
    need_dequant_f32: bool = False,
    need_dequant_tc: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Portable Conway-Sloane Gosset `E8` (`1.000 bpw`) encoder across MPS, CUDA, and CPU."""
    dev = w_rot_scaled.device
    if dev.type == "mps":
        if _MSL_SUPPORTED and w_rot_scaled.dtype in _MSL_FLOAT_DTYPES:
            return msl_conway_sloane_e8_encode(
                w_rot_scaled,
                lut_e8,
                need_codes=need_codes,
                need_dequant_f32=need_dequant_f32,
                need_dequant_bf16=need_dequant_tc,
            )
    elif dev.type == "cuda":
        codes, deq_f32, deq_tc = conway_sloane_e8_cuda_fast(
            w_rot_scaled.reshape(-1, w_rot_scaled.shape[-1]),
            lut_e8,
            need_codes=need_codes,
            need_dequant_f32=need_dequant_f32,
            need_dequant_bf16=need_dequant_tc,
        )
        lead = w_rot_scaled.shape[:-1]
        in_f = w_rot_scaled.shape[-1]
        return (
            codes.reshape(*lead, in_f // 8) if codes is not None else None,
            deq_f32.reshape(*lead, in_f) if deq_f32 is not None else None,
            deq_tc.reshape(*lead, in_f) if deq_tc is not None else None,
        )
    w2d = w_rot_scaled.reshape(-1, w_rot_scaled.shape[-1])
    codes, deq_f32, deq_tc = conway_sloane_e8_cuda_fast(
        w2d,
        lut_e8,
        need_codes=need_codes,
        need_dequant_f32=need_dequant_f32,
        need_dequant_bf16=need_dequant_tc,
    )
    lead = w_rot_scaled.shape[:-1]
    in_f = w_rot_scaled.shape[-1]
    return (
        codes.reshape(*lead, in_f // 8) if codes is not None else None,
        deq_f32.reshape(*lead, in_f) if deq_f32 is not None else None,
        deq_tc.reshape(*lead, in_f) if deq_tc is not None else None,
    )


class LeanE8TernaryLinear(nn.Module):
    """Zero-Shadow `1.000 bpw` Gosset `E8` substrate + `C^1` rational ternary scars (zero `STE`, zero `UVV`).

    Forward reads strictly from the packed `uint8` `E8` crystal buffer `codes_u8` plus pure ternary
    scars `(a_scar, b_scar, gamma_scar)`. There is NO `weight_sphere FP32` shadow and NO anneal shock.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scar_rank: int = 4,
        phase_seed: int = 101,
        init_tau: float = 1.0,
        init_gamma: float = 0.25,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if in_features <= 0 or in_features % 64 != 0:
            raise ValueError(f"in_features must be positive and divisible by 64, got {in_features}")
        if out_features <= 0:
            raise ValueError(f"out_features must be positive, got {out_features}")
        if scar_rank < 0 or (scar_rank > 0 and scar_rank % 4 != 0):
            raise ValueError(f"scar_rank must be 0 or divisible by 4, got {scar_rank}")

        dev = torch.device(device)
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.scar_rank: int = int(scar_rank)

        lut_e8 = build_canonical_e8_lut256(dev)
        signs = rademacher_signs_det(self.in_features, dev)
        self.register_buffer("lut_e8", lut_e8)
        self.register_buffer("signs", signs)

        w_init = build_harmonic_unit_frame(
            self.out_features,
            self.in_features,
            phase_seed=int(phase_seed),
            device=dev,
            dtype=torch.float32,
        )
        w_rot = fwht64_rademacher(w_init, signs, inverse=False) * math.sqrt(float(self.in_features))
        codes_u8, _, _ = encode_e8_conway_sloane(w_rot, lut_e8, need_codes=True)
        assert codes_u8 is not None
        self.register_buffer("codes_u8", codes_u8.reshape(self.out_features, self.in_features // 8).contiguous())

        self.tau_base = nn.Parameter(
            torch.full((), float(init_tau), dtype=torch.float32, device=dev),
            requires_grad=False,
        )
        if self.scar_rank > 0:
            a_init = build_harmonic_unit_frame(
                self.scar_rank,
                self.in_features,
                phase_seed=int(phase_seed) + 37,
                device=dev,
                dtype=torch.float32,
            )
            b_init = build_harmonic_unit_frame(
                self.out_features,
                self.scar_rank,
                phase_seed=int(phase_seed) + 73,
                device=dev,
                dtype=torch.float32,
            )
            self.a_scar: Optional[nn.Parameter] = nn.Parameter(a_init, requires_grad=False)
            self.b_scar: Optional[nn.Parameter] = nn.Parameter(b_init, requires_grad=False)
            self.gamma_scar: Optional[nn.Parameter] = nn.Parameter(
                torch.full((), float(init_gamma), dtype=torch.float32, device=dev),
                requires_grad=False,
            )
        else:
            self.a_scar = None
            self.b_scar = None
            self.gamma_scar = None

    @torch.no_grad()
    def _dequant_w_rot(self) -> torch.Tensor:
        return self.lut_e8.float()[self.codes_u8.long()].reshape(self.out_features, self.in_features)

    @torch.no_grad()
    def reseed_from_harmonic_(self, w_unit: torch.Tensor) -> None:
        """Re-encodes a deterministic harmonic matrix onto the `E8` crystal (`0` FP32 shadow retained)."""
        dev = self.codes_u8.device
        w_rot = fwht64_rademacher(w_unit.to(dev).float(), self.signs.float(), inverse=False) * math.sqrt(
            float(self.in_features)
        )
        codes_new, _, _ = encode_e8_conway_sloane(w_rot, self.lut_e8.float(), need_codes=True)
        assert codes_new is not None
        self.codes_u8.copy_(codes_new.reshape(self.out_features, self.in_features // 8))

    @torch.no_grad()
    def forward_cached(
        self, x_unit_2d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Forward returning `(y_2d, x_rot_2d, xa_2d, ys_2d)` directly from `codes_u8` + ternary scars."""
        if x_unit_2d.numel() == 0:
            n_rows = int(x_unit_2d.shape[0]) if x_unit_2d.ndim >= 1 else 0
            return (
                x_unit_2d.new_zeros((n_rows, self.out_features)),
                x_unit_2d.new_zeros((n_rows, self.in_features), dtype=torch.float32),
                None,
                None,
            )
        dev = x_unit_2d.device
        xf = x_unit_2d.float()
        tau_f = self.tau_base.detach().float()
        inv_sqrt_i = 1.0 / math.sqrt(float(self.in_features))

        if dev.type == "mps" and _MSL_SUPPORTED and xf.dtype in _MSL_FLOAT_DTYPES:
            y_base, x_rot = msl_e8_fwht64_ternary_vernier_fwd(
                xf,
                self.codes_u8,
                None,
                None,
                tau_f,
                0.0,
                lut_e8=self.lut_e8.float(),
            )
        else:
            x_rot = fwht64_rademacher(xf, self.signs.float(), inverse=False)
            w_q_rot = self._dequant_w_rot()
            if dev.type == "cuda":
                tc_dt = _cuda_tc_dtype(dev)
                y_base = _cuda_tc_gemm_f32(
                    x_rot,
                    w_q_rot.to(tc_dt).T,
                    a_is_2e_scaled=False,
                    b_is_bounded=True,
                ) * (tau_f * inv_sqrt_i)
            else:
                y_base = (x_rot @ w_q_rot.T) * (tau_f * inv_sqrt_i)

        if self.scar_rank > 0 and self.a_scar is not None and self.b_scar is not None and self.gamma_scar is not None:
            a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
            b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
            xa = xf @ a_t.T
            ys = xa @ b_t.T
            gam_f = self.gamma_scar.detach().float()
            sc_s = gam_f / math.sqrt(float(self.in_features * self.scar_rank))
            y_out = y_base + ys * sc_s
            return y_out.to(x_unit_2d.dtype), x_rot, xa, ys
        return y_base.to(x_unit_2d.dtype), x_rot, None, None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies `E8` + `C^1` ternary projection to `[..., in_features]`."""
        lead = x.shape[:-1]
        y_2d, _, _, _ = self.forward_cached(x.reshape(-1, self.in_features))
        return y_2d.reshape(*lead, self.out_features)

    @torch.no_grad()
    def analytic_bwd(
        self,
        gy_2d: torch.Tensor,
        x_2d: torch.Tensor,
        x_rot_2d: torch.Tensor,
        xa_2d: Optional[torch.Tensor],
        ys_2d: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Exact `2^E`-scaled analytical backward returning `(grad_x_2d, param_grads)`."""
        if gy_2d.numel() == 0:
            return torch.zeros_like(x_2d), {
                "grad_w_rot": None,
                "grad_tau": None,
                "grad_a_t": None,
                "grad_b_t": None,
                "grad_gamma": None,
            }
        dev = gy_2d.device
        fmax_x = float(torch.finfo(x_2d.dtype).max)
        inv_sqrt_i = 1.0 / math.sqrt(float(self.in_features))
        signs_f = self.signs.float()
        tau_f = self.tau_base.detach().float()
        w_q_rot = self._dequant_w_rot()

        gy_r_s, e_gy_r, iz_gy_r = _scale_rows_2e(gy_2d.detach().float())
        tau_s, e_tau, iz_tau = _scale_global_2e(tau_f)

        if dev.type == "cuda":
            tc_dt = _cuda_tc_dtype(dev)
            grad_xr_r_s = _cuda_tc_gemm_f32(
                gy_r_s, w_q_rot.to(tc_dt), a_is_2e_scaled=True, b_is_bounded=True
            )
        else:
            grad_xr_r_s = gy_r_s @ w_q_rot

        gx_rot_s = fwht64_rademacher(grad_xr_r_s * (tau_s * inv_sqrt_i), signs_f, inverse=True)

        xr_r_s, e_xr_r, iz_xr_r = _scale_rows_2e(x_rot_2d.detach().float())
        gy_w, xr_w, e_gw_max, has_gw = _align_outer_pair_2e(gy_r_s, e_gy_r, iz_gy_r, xr_r_s, e_xr_r, iz_xr_r)
        gw_rot_s = tc_outer_f32(gy_w, xr_w)
        gw_rot_s = torch.where(has_gw, gw_rot_s, torch.zeros_like(gw_rot_s))
        grad_w_rot = _scale_by_pow2_3step(gw_rot_s * inv_sqrt_i, e_gw_max)

        dots_tau_s = (grad_xr_r_s * xr_r_s).sum(dim=-1)
        sum_tau_s, e_tau_sum = _combine_row_dots_2e(
            dots_tau_s, (e_gy_r + e_xr_r).squeeze(-1), (iz_gy_r | iz_xr_r).squeeze(-1)
        )
        grad_tau = _scale_by_pow2_3step(sum_tau_s * inv_sqrt_i, e_tau_sum).reshape(())

        grad_a_t: Optional[torch.Tensor] = None
        grad_b_t: Optional[torch.Tensor] = None
        grad_gamma: Optional[torch.Tensor] = None

        if (
            self.scar_rank > 0
            and self.a_scar is not None
            and self.b_scar is not None
            and self.gamma_scar is not None
            and xa_2d is not None
            and ys_2d is not None
        ):
            a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
            b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
            gam_f = self.gamma_scar.detach().float()
            scale_s_u = 1.0 / math.sqrt(float(self.in_features * self.scar_rank))
            gam_s, e_gam, iz_gam = _scale_global_2e(gam_f)
            sc_s_scaled = gam_s * scale_s_u

            if dev.type == "cuda":
                tc_dt = _cuda_tc_dtype(dev)
                g_xa_r_s = _cuda_tc_gemm_f32(
                    gy_r_s, b_t.to(tc_dt), a_is_2e_scaled=True, b_is_bounded=True
                ) * sc_s_scaled
                gx_scar_s = _cuda_tc_gemm_f32(
                    g_xa_r_s, a_t.to(tc_dt), a_is_2e_scaled=False, b_is_bounded=True
                )
            else:
                g_xa_r_s = (gy_r_s @ b_t) * sc_s_scaled
                gx_scar_s = g_xa_r_s @ a_t

            xa_r_s, e_xa_r, iz_xa_r = _scale_rows_2e(xa_2d.detach().float())
            gy_b, xa_b, e_gb_max, has_gb = _align_outer_pair_2e(gy_r_s, e_gy_r, iz_gy_r, xa_r_s, e_xa_r, iz_xa_r)
            gb_s = tc_outer_f32(gy_b, xa_b) * sc_s_scaled
            gb_s = torch.where(has_gb & (~iz_gam), gb_s, torch.zeros_like(gb_s))
            grad_b_t = _scale_by_pow2_3step(gb_s, e_gb_max + e_gam)

            xf_r_s, e_xf_r, iz_xf_r = _scale_rows_2e(x_2d.detach().float())
            gxa_a, xf_a, e_ga_max, has_ga = _align_outer_pair_2e(
                g_xa_r_s, e_gy_r + e_gam, iz_gy_r | iz_gam, xf_r_s, e_xf_r, iz_xf_r
            )
            ga_s = torch.where(has_ga, tc_outer_f32(gxa_a, xf_a), torch.zeros_like(a_t))
            grad_a_t = _scale_by_pow2_3step(ga_s, e_ga_max)

            ys_r_s, e_ys_r, iz_ys_r = _scale_rows_2e(ys_2d.detach().float())
            dots_gam_s = (gy_r_s * ys_r_s).sum(dim=-1)
            sum_gam_s, e_gam_sum = _combine_row_dots_2e(
                dots_gam_s, (e_gy_r + e_ys_r).squeeze(-1), (iz_gy_r | iz_ys_r).squeeze(-1)
            )
            grad_gamma = _scale_by_pow2_3step(sum_gam_s * scale_s_u, e_gam_sum).reshape(())

            e_comb = torch.where(
                iz_tau,
                torch.where(iz_gam, torch.zeros_like(e_tau), e_gam),
                torch.where(iz_gam, e_tau, torch.maximum(e_tau, e_gam)),
            )
            t_rot = torch.where(iz_tau, torch.zeros_like(gx_rot_s), _scale_by_pow2_2step(gx_rot_s, e_tau - e_comb))
            t_scar = torch.where(iz_gam, torch.zeros_like(gx_scar_s), _scale_by_pow2_2step(gx_scar_s, e_gam - e_comb))
            grad_x = _scale_by_pow2_3step(t_rot + t_scar, e_gy_r + e_comb)
            grad_x = torch.where(iz_gy_r | (iz_tau & iz_gam), torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x)
        else:
            grad_x = _scale_by_pow2_3step(gx_rot_s, e_gy_r + e_tau)
            grad_x = torch.where(iz_gy_r | iz_tau, torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x)

        return grad_x.to(x_2d.dtype), {
            "grad_w_rot": grad_w_rot,
            "grad_tau": grad_tau,
            "grad_a_t": grad_a_t,
            "grad_b_t": grad_b_t,
            "grad_gamma": grad_gamma,
        }


def _directed_ppmi_matrix_np(counts: np.ndarray, smooth: float = 0.5) -> np.ndarray:
    """Tsallis-1.5 algebraic positive mutual information `2 * (sqrt(r) - 1)_+` (zero `log`)."""
    c = counts.astype(np.float64) + smooth
    total = float(c.sum())
    p_ij = c / total
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    ratio = np.maximum(p_ij / np.maximum(p_i * p_j, 1e-15), 0.0)
    pmi_q15 = 2.0 * (np.sqrt(ratio) - 1.0)
    return np.maximum(pmi_q15, 0.0)


@torch.no_grad()
def initialize_bipartite_ppmi_frames(
    sample_byte_chunks: Sequence[bytes | bytearray | np.ndarray],
    orth_proj_rank: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extracts orthogonal `(F_left, F_right, W_sem)` `[256, 256]` spectral frames from UTF-8 chunks."""
    c_form = np.zeros((256, 256), dtype=np.float64)
    c_world = np.zeros((256, 256), dtype=np.float64)
    for ch in sample_byte_chunks:
        arr = np.frombuffer(ch, dtype=np.uint8) if isinstance(ch, (bytes, bytearray)) else np.asarray(ch, dtype=np.uint8)
        n = int(arr.size)
        if n < 4:
            continue
        np.add.at(c_form, (arr[:-1], arr[1:]), 1.0)
        if n > 2:
            np.add.at(c_form, (arr[:-2], arr[2:]), 0.45)
        for lag, w_lag in ((3, 1.0), (5, 0.85), (8, 0.70), (12, 0.55)):
            if n > lag:
                a_src, a_dst = arr[:-lag], arr[lag:]
                np.add.at(c_world, (a_src, a_dst), w_lag)
                np.add.at(c_world, (a_dst, a_src), w_lag)

    ppmi_f = torch.from_numpy(_directed_ppmi_matrix_np(c_form, smooth=0.5).astype(np.float32))
    ppmi_w = torch.from_numpy(_directed_ppmi_matrix_np(c_world, smooth=0.5).astype(np.float32))
    u_f, s_f, vh_f = svd_reduced_safe(ppmi_f)
    rt_sf = torch.sqrt(s_f.clamp(min=0.0)).unsqueeze(0)
    f_left = u_f * rt_sf
    f_right = vh_f.T * rt_sf

    k_p = min(max(1, int(orth_proj_rank)), 64)
    u_top = u_f[:, :k_p]
    proj_perp = torch.eye(256, dtype=torch.float32) - (u_top @ u_top.T)
    ppmi_w_perp = proj_perp @ ppmi_w @ proj_perp
    u_w, s_w, _ = svd_reduced_safe(ppmi_w_perp)
    w_sem = u_w * torch.sqrt(s_w.clamp(min=0.0)).unsqueeze(0)
    return f_left, f_right, w_sem


@torch.no_grad()
def initialize_lean_spectral_(
    engine: nn.Module,
    sample_byte_chunks: Sequence[bytes | bytearray | np.ndarray],
    seed: int = 20261001,
) -> None:
    """Seeds `LeanScarEngine` frontend poles & head anchors from bipartite PPMI frames (`0` dead code)."""
    dev = engine.frontend.byte_form_poles.device
    dtype = engine.frontend.byte_form_poles.dtype
    d_form = int(engine.cfg.d_model)
    d_bus = int(engine.cfg.d_bus)

    f_left, f_right, w_sem = initialize_bipartite_ppmi_frames(sample_byte_chunks, orth_proj_rank=16)
    f_left = f_left.to(dev)
    f_right = f_right.to(dev)
    w_sem = w_sem.to(dev)

    k_f = min(256, d_form)
    dim_mf = max(d_form, k_f)
    q_f = build_harmonic_unit_frame(dim_mf, dim_mf, phase_seed=int(seed) + 17, device=dev)
    iso_f = build_harmonic_unit_frame(256, d_form, phase_seed=int(seed) + 31, device=dev)
    bf_coupled = project_rows_to_unit_sphere(
        0.75 * project_rows_to_unit_sphere(f_left[:, :k_f] @ q_f[:k_f, :d_form]) + 0.25 * iso_f
    )
    rf_coupled = project_rows_to_unit_sphere(
        0.75 * project_rows_to_unit_sphere(f_right[:, :k_f] @ q_f[:k_f, :d_form]) + 0.25 * iso_f
    )
    engine.frontend.byte_form_poles.copy_(bf_coupled.to(dtype))
    engine.frontend.reflex_cap_poles.copy_(rf_coupled.to(dtype))
    engine.head.out_form_anchors.copy_(rf_coupled.to(dtype))

    q_w = build_harmonic_unit_frame(dim_mf, dim_mf, phase_seed=int(seed) + 53, device=dev)
    iso_w = build_harmonic_unit_frame(256, d_form, phase_seed=int(seed) + 67, device=dev)
    bw_poles = project_rows_to_unit_sphere(
        0.64 * project_rows_to_unit_sphere(w_sem[:, :k_f] @ q_w[:k_f, :d_form]) + 0.36 * iso_w
    )
    engine.frontend.byte_world_poles.copy_(bw_poles.to(dtype))
    engine.head.out_world_anchors.copy_(bw_poles.to(dtype))

    k_b = min(256, d_bus)
    dim_mb = max(d_bus, k_b)
    q_b = build_harmonic_unit_frame(dim_mb, dim_mb, phase_seed=int(seed) + 97, device=dev)
    iso_b = build_harmonic_unit_frame(256, d_bus, phase_seed=int(seed) + 109, device=dev)
    bb_poles = project_rows_to_unit_sphere(
        0.65 * project_rows_to_unit_sphere(w_sem[:, :k_b] @ q_b[:k_b, :d_bus]) + 0.35 * iso_b
    )
    engine.head.out_bus_anchors.copy_(bb_poles.to(dtype))


lean_spectral_init_ = initialize_lean_spectral_

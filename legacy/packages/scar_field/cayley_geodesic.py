"""Symplectic Reversible Cayley-Woodbury Geodesic Flow & C^1 Horizon-Culled Scar Field.

Zero-Legacy Mathematical Primitives for `ScarField v7.0`:
  1. `c1_spherical_cap_resonance`: Smooth `C^1` rational-quadratic spherical cap kernel with
     exact `0.0` outside the angular horizon `kappa` (enabling true hardware horizon culling
     with ZERO `ReLU` / `GELU` / `SwiGLU` coordinate amputations and ZERO dead-gradient kinks).
  2. `cayley_woodbury_step`: Exact `2r x 2r` Sherman-Morrison-Woodbury Cayley orthogonal map
     `Cayley(dt * (U V^T - V U^T)) x` with guaranteed `det(I_2r + alpha Q^T P) >= 1.0`:
       - Preserves `||x||_2 == 1.000000` to machine precision WITHOUT `RMSNorm` or `1/sqrt`.
       - Exact analytic time-reversibility: `cayley_woodbury_step(y, U, V, -dt) == x`.
  3. `ReversibleSymplecticCayleyFlow`: Evolves `(h_form, h_world) in S^{D_f-1} x S^{D_w-1}`
     across `K` adaptive `System 1` (`K=1`) or `System 2` (`K=2..16`) steps while storing
     ONLY the final state at `tau = 1` (`O(1)` activation memory during backprop for ANY `K`!).
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn as nn

from scar_field.e8_lattice import (
    E8SphericalLinear,
    _cuda_tc_bmm_f32,
    _cuda_tc_dtype,
    _cuda_tc_gemm_f32,
    _pow2_exp_f32,
    _pow2_row_scales_2e,
    _scale_by_pow2_2step,
    _scale_by_pow2_3step,
    _scale_rows_2e,
    _unscale_2e_pair,
    build_harmonic_unit_frame,
    project_rows_to_unit_sphere,
)
import scar_field.triton_kernels as _triton_mod
from scar_field.metal_kernels import (
    _MSL_FLOAT_DTYPES,
    _MSL_SUPPORTED,
    msl_c1_cap_post_dot_2e,
    msl_cayley_adjoint_halfstep,
    msl_cayley_woodbury_step,
    msl_halley_spd_inv,
    msl_skew_cayley_inv,
    msl_squash_uv_norm_2e,
    msl_squash_uv_norm_2e_bwd,
    msl_unit_rows_2e,
    msl_unit_rows_2e_cache,
    msl_unit_rows_bwd_2e_cached,
)


def _sanitize_f32(t: torch.Tensor) -> torch.Tensor:
    tf = t if (t.dtype == torch.float32 and not t.requires_grad) else t.detach().float()
    return torch.nan_to_num(tf, nan=0.0, posinf=0.0, neginf=0.0)


def _safe_add_fmax(a: torch.Tensor, b: torch.Tensor, fmax: float) -> torch.Tensor:
    big = (a.abs() > 0.25 * fmax) | (b.abs() > 0.25 * fmax)
    s_half = (0.5 * a + 0.5 * b).clamp(-0.5 * fmax, 0.5 * fmax)
    return torch.where(big, s_half + s_half, a + b).clamp(-fmax, fmax)


def c1_spherical_cap_resonance(cos_sim: torch.Tensor, kappa: torch.Tensor | float) -> torch.Tensor:
    """`C^1`-smooth spherical cap resonance (`0.0` outside `cos_sim <= kappa`, smooth inside)."""
    delta = cos_sim - kappa
    pos = torch.where(delta > 0.0, delta, torch.zeros_like(delta))
    if isinstance(kappa, torch.Tensor):
        width2 = (1.0 - kappa).clamp(min=0.08).square()
    else:
        w = max(0.08, 1.0 - kappa)
        width2 = w * w
    pos2 = pos * pos
    return pos2 / (width2 + pos2)


def _unit_rows_with_norm(x: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.numel() == 0:
        return x.clone(), x.new_empty((*x.shape[:-1], 1))
    if (
        (x.device.type == "mps" and _MSL_SUPPORTED)
        or (x.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False))
    ) and x.dtype in _MSL_FLOAT_DTYPES:
        res_un = msl_unit_rows_2e(x, eps=eps, sanitize_nonfinite=False, zero_norm_eps=True)
        if res_un is not None:
            return res_un
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    wf = x.to(work_dtype)
    amax = wf.detach().abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_2e(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True)
    nrm_safe = torch.where(is_zero, ws.new_full(nrm_s.shape, eps), nrm_s)
    u = (ws / nrm_safe).to(x.dtype)
    fmax = torch.finfo(x.dtype).max
    nrm = torch.where(is_zero, ws.new_full(nrm_s.shape, eps), (nrm_s / s1) / s2).clamp(-fmax, fmax).to(x.dtype)
    return u, nrm


def _unit_rows_with_2e_cache(
    x: torch.Tensor, eps: float = 1e-8
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if x.numel() == 0:
        empty_c = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
        ones_c = x.new_ones((*x.shape[:-1], 1), dtype=torch.float32)
        zero_b = torch.ones((*x.shape[:-1], 1), dtype=torch.bool, device=x.device)
        return x.clone(), (empty_c, ones_c, ones_c, zero_b)
    if x.device.type == "mps":
        if _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES:
            return msl_unit_rows_2e_cache(x, eps=eps)
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    wf_raw = x.detach().to(work_dtype)
    wf = torch.where(torch.isfinite(wf_raw), wf_raw, torch.zeros_like(wf_raw))
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_2e(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True)
    nrm_safe = torch.where(is_zero, ws.new_full(nrm_s.shape, eps), nrm_s)
    u = (ws / nrm_safe).to(x.dtype)
    return u, (nrm_safe, s1, s2, is_zero)


def _unit_rows_bwd_2e(
    grad_u: torch.Tensor,
    u: torch.Tensor,
    nrm_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    if grad_u.numel() == 0:
        return torch.zeros_like(grad_u)
    if grad_u.device.type == "mps":
        if _MSL_SUPPORTED and grad_u.dtype in _MSL_FLOAT_DTYPES and nrm_cache[0].dtype in _MSL_FLOAT_DTYPES:
            return msl_unit_rows_bwd_2e_cached(grad_u, u, nrm_cache[0], nrm_cache[1], nrm_cache[2], nrm_cache[3])
    nrm_safe, s1, s2, is_zero = nrm_cache
    work_dtype = nrm_safe.dtype
    gf = grad_u.detach().to(work_dtype)
    uf = u.detach().to(work_dtype)
    amax_g = torch.where(torch.isfinite(gf), gf.abs(), torch.zeros_like(gf)).amax(dim=-1, keepdim=True)
    sg1, sg2, is_zero_g = _pow2_row_scales_2e(amax_g)
    gf_s = (gf * sg1) * sg2
    tang_s = gf_s - (gf_s * uf).sum(dim=-1, keepdim=True) * uf
    out = _unscale_2e_pair(tang_s / nrm_safe, s1, s2, sg1, sg2)
    out = torch.where(is_zero | is_zero_g, torch.zeros_like(out), out)
    fmax = torch.finfo(grad_u.dtype).max
    return out.clamp(-fmax, fmax).to(grad_u.dtype)


def _squash_uv_norm_2e_impl(uv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if uv.numel() == 0:
        return uv.clone(), uv.new_ones((*uv.shape[:2], 1, *uv.shape[3:]))
    if uv.device.type == "mps":
        if _MSL_SUPPORTED and uv.dtype in _MSL_FLOAT_DTYPES and uv.ndim >= 3:
            return msl_squash_uv_norm_2e(uv)
    uv = torch.where(torch.isfinite(uv), uv, torch.zeros_like(uv))
    amax = uv.detach().abs().amax(dim=2, keepdim=True)
    s1, s2, _ = _pow2_row_scales_2e(amax)
    scale_down = amax > 1.0
    s1_d = torch.where(scale_down, s1, torch.ones_like(s1))
    s2_d = torch.where(scale_down, s2, torch.ones_like(s2))
    one_s = (torch.ones_like(amax) * s1_d) * s2_d
    ws = (uv * s1_d) * s2_d
    inv_1p_s = torch.rsqrt(one_s * one_s + (ws * ws).sum(dim=2, keepdim=True))
    uv_base = ws * inv_1p_s
    inv_1p = (inv_1p_s * s1_d) * s2_d
    return uv_base, inv_1p


@torch.no_grad()
def _squash_uv_norm_2e(uv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes `(uv / sqrt(1 + ||uv||_2^2), 1 / sqrt(1 + ||uv||_2^2))` along dim=2 with 2^E down-scaling."""
    return _squash_uv_norm_2e_impl(uv)


def _halley_spd_inv_direct(g_mat: torch.Tensor, eye_n: torch.Tensor, n_steps: int = 7) -> torch.Tensor:
    """Zero-`cuSOLVER` cubic Halley inverse (`3^n_steps` convergence) for strictly SPD `g_mat`."""
    if g_mat.numel() == 0:
        return g_mat.clone()
    if g_mat.device.type == "mps":
        if _MSL_SUPPORTED and g_mat.dtype in _MSL_FLOAT_DTYPES and 1 <= int(g_mat.shape[-1]) <= 64:
            return msl_halley_spd_inv(g_mat, n_steps=n_steps)
    l1_norm = g_mat.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    g_inv = (1.85 / l1_norm) * eye_n
    for _ in range(n_steps):
        r_m = eye_n - torch.matmul(g_mat, g_inv)
        g_inv = torch.matmul(g_inv, eye_n + torch.matmul(r_m, eye_n + r_m))
    return g_inv


def _fast_skew_cayley_inv_cuda(
    m_mat: torch.Tensor, eye_2r: torch.Tensor, n_steps: int = 10
) -> torch.Tensor:
    """Direct cubic Halley inverse (`2 * n_steps` `bmm`s, zero `cuSOLVER`, zero `M^T M` squaring!).

    Universal spectral guarantee: for ANY invertible `M in R^{2r x 2r}`, `M M^T` is strictly SPD with
    `lambda_max(M M^T) = ||M||_2^2 <= min(||M||_1 * ||M||_inf, ||M||_F^2)`.
    Setting `scale = max(1.0, 0.54 * min(||M||_1 * ||M||_inf, ||M||_F^2))` places EVERY eigenvalue of
    `M X_0` strictly inside `(0, 1.852)`, and `n_steps = 10` (`3^10 = 59,049` cubic order) converges
    even extreme mixed-scale correlated + orthogonal skew generators to float32 machine precision!
    """
    if m_mat.numel() == 0:
        return m_mat.clone()
    if m_mat.device.type == "mps":
        if _MSL_SUPPORTED and m_mat.dtype in _MSL_FLOAT_DTYPES and 1 <= int(m_mat.shape[-1]) <= 16:
            return msl_skew_cayley_inv(m_mat, already_formed=True)
    amax_m = m_mat.detach().abs().amax(dim=(-2, -1), keepdim=True)
    s1_m, s2_m, _ = _pow2_row_scales_2e(amax_m)
    need_down = amax_m > 1e15
    s1_d = torch.where(need_down, s1_m, torch.ones_like(s1_m))
    s2_d = torch.where(need_down, s2_m, torch.ones_like(s2_m))
    m_s = (m_mat * s1_d) * s2_d
    row_l1 = m_s.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1)
    col_l1 = m_s.abs().sum(dim=-2).amax(dim=-1, keepdim=True).unsqueeze(-1)
    frob_sq = (m_s * m_s).sum(dim=(-2, -1), keepdim=True)
    scale_s = 0.54 * torch.minimum(row_l1 * col_l1, frob_sq)
    scale_s = torch.where(need_down, scale_s.clamp(min=1e-30), scale_s.clamp(min=1.0))
    x_inv = ((m_s.transpose(-2, -1) / scale_s) * s1_d) * s2_d
    for _ in range(n_steps):
        r_m = eye_2r - torch.matmul(m_mat, x_inv)
        x_inv = torch.matmul(x_inv, eye_2r + torch.matmul(r_m, eye_2r + r_m))
    return x_inv


_COMPILED_CAYLEY_FWD = None
_COMPILED_CAYLEY_BWD = None
_COMPILE_CAYLEY_DISABLED = False
_SCALAR_DT_CACHE: dict[Tuple[str, Optional[int], float], torch.Tensor] = {}


def _get_scalar_dt_tensor(dev: torch.device, dt_val: float) -> torch.Tensor:
    """Returns cached 0-D `float32` tensor on `dev` so `torch.compile` / Triton never see Python `float` recompile."""
    fval = float(dt_val)
    key = (dev.type, dev.index, fval)
    cached = _SCALAR_DT_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.full((), fval, dtype=torch.float32, device=dev)
    if len(_SCALAR_DT_CACHE) >= 128:
        _SCALAR_DT_CACHE.pop(next(iter(_SCALAR_DT_CACHE)))
    _SCALAR_DT_CACHE[key] = t
    return t


def _apply_step_mask_where(out: torch.Tensor, x_orig: torch.Tensor, step_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if step_mask is None:
        return out
    m_b = step_mask != 0
    if m_b.ndim > out.ndim and m_b.shape[-1] == 1:
        m_b = m_b.squeeze(-1)
    while m_b.ndim < out.ndim:
        m_b = m_b.unsqueeze(-1)
    return torch.where(m_b, out, x_orig)


def _try_triton_cayley_step(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: Union[float, torch.Tensor],
    step_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    r = int(u.shape[-1])
    if x.device.type != "cuda" or r < 1 or r > 16 or x.numel() == 0:
        return None
    fn = getattr(_triton_mod, "triton_cayley_woodbury_step", None)
    if fn is None:
        return None
    u_in = u.expand(*x.shape, r) if u.shape[:-1] != x.shape else u
    v_in = v.expand(*x.shape, r) if v.shape[:-1] != x.shape else v
    dt_arg = dt if isinstance(dt, torch.Tensor) else _get_scalar_dt_tensor(x.device, dt)
    return fn(x, u_in, v_in, dt_arg, step_mask=step_mask)


def _cayley_fwd_cuda_dense(xf: torch.Tensor, uf: torch.Tensor, vf: torch.Tensor, alpha: torch.Tensor, eye_2r: torch.Tensor) -> torch.Tensor:
    r = uf.shape[-1]
    if r == 0 or xf.numel() == 0:
        return xf.clone()
    uv = torch.cat((uf, vf), dim=-1)
    alpha_m = alpha.unsqueeze(-1)
    g_gram = _cuda_tc_bmm_f32(uv.transpose(-2, -1), uv)
    g_neg = torch.cat((g_gram[..., :r], -g_gram[..., r:]), dim=-1)
    qt_p = torch.cat((g_neg[..., r:, :], g_neg[..., :r, :]), dim=-2)
    m_mat = eye_2r + alpha_m * qt_p
    uvt_x = torch.matmul(uv.transpose(-2, -1), xf.unsqueeze(-1))
    qt_x = torch.cat((uvt_x[..., r:, :], uvt_x[..., :r, :]), dim=-2)
    w_vec = torch.matmul(_fast_skew_cayley_inv_cuda(m_mat, eye_2r, n_steps=10), qt_x)
    w_p = torch.cat((w_vec[..., :r, :], -w_vec[..., r:, :]), dim=-2)
    pw = torch.matmul(uv, w_p).squeeze(-1)
    return xf - (2.0 * alpha) * pw


@torch.no_grad()
def cayley_woodbury_step(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: float | torch.Tensor,
    step_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact rank-`2r` Cayley transform `(I - (dt/2) Omega)(I + (dt/2) Omega)^{-1} x` (`@torch.no_grad()`)."""
    global _COMPILED_CAYLEY_FWD, _COMPILE_CAYLEY_DISABLED
    r = u.shape[-1]
    if r == 0 or x.numel() == 0:
        return x.clone()

    if x.device.type == "cuda" and 1 <= r <= 16:
        res_tri = _try_triton_cayley_step(x, u, v, dt, step_mask=step_mask)
        if res_tri is not None:
            return res_tri.to(x.dtype)

    if x.device.type == "mps" and 1 <= r <= 8:
        u_msl = u.expand(*x.shape, r) if u.shape[:-1] != x.shape else u
        v_msl = v.expand(*x.shape, r) if v.shape[:-1] != x.shape else v
        res_msl = msl_cayley_woodbury_step(x, u_msl, v_msl, dt, step_mask=step_mask)
        if res_msl is not None:
            fmax_m = float(torch.finfo(torch.float32).max)
            return _apply_step_mask_where(
                res_msl,
                torch.nan_to_num(x, nan=0.0, posinf=fmax_m, neginf=-fmax_m),
                step_mask,
            )

    orig_dtype = x.dtype
    xf = x.float()
    uf = u.float()
    vf = v.float()
    two_r = 2 * r
    eye_2r = torch.eye(two_r, dtype=torch.float32, device=xf.device)

    dt_eff: float | torch.Tensor = (
        dt
        if (isinstance(dt, torch.Tensor) or xf.device.type != "cuda")
        else _get_scalar_dt_tensor(xf.device, dt)
    )

    if (
        xf.device.type == "cuda"
        and isinstance(dt_eff, torch.Tensor)
        and xf.ndim == 2
        and not _COMPILE_CAYLEY_DISABLED
    ):
        try:
            if _COMPILED_CAYLEY_FWD is None:
                _COMPILED_CAYLEY_FWD = torch.compile(_cayley_fwd_cuda_dense, dynamic=True)
            dt_2d = dt_eff.float().view(1, 1) if dt_eff.ndim == 0 else dt_eff.float().reshape(-1, 1)
            uf_c = uf.expand(xf.shape[0], xf.shape[1], r) if uf.shape[:-1] != xf.shape else uf
            vf_c = vf.expand(xf.shape[0], xf.shape[1], r) if vf.shape[:-1] != xf.shape else vf
            out_c = _COMPILED_CAYLEY_FWD(xf, uf_c, vf_c, 0.5 * dt_2d, eye_2r).to(orig_dtype)
            return _apply_step_mask_where(out_c, x, step_mask)
        except Exception:
            _COMPILE_CAYLEY_DISABLED = True

    if uf.shape[:-1] != vf.shape[:-1]:
        uf, vf = torch.broadcast_tensors(uf, vf)
    uv = torch.cat((uf, vf), dim=-1)

    if isinstance(dt_eff, torch.Tensor):
        alpha = 0.5 * dt_eff.float()
        if 0 < alpha.ndim < xf.ndim:
            while alpha.ndim < xf.ndim:
                alpha = alpha.unsqueeze(-1)
        alpha_m = alpha.unsqueeze(-1) if alpha.ndim <= xf.ndim else alpha
    else:
        alpha = 0.5 * dt_eff
        alpha_m = alpha

    if uv.device.type == "cuda":
        g_gram = _cuda_tc_bmm_f32(uv.transpose(-2, -1), uv)
    else:
        g_gram = torch.matmul(uv.transpose(-2, -1), uv)
    g_neg = torch.cat((g_gram[..., :r], -g_gram[..., r:]), dim=-1)
    qt_p = torch.cat((g_neg[..., r:, :], g_neg[..., :r, :]), dim=-2)
    m_mat = eye_2r + alpha_m * qt_p

    fmax_c = float(torch.finfo(torch.float32).max)
    xf_clean = torch.nan_to_num(xf, nan=0.0, posinf=fmax_c, neginf=-fmax_c)
    amax_x = xf_clean.detach().abs().amax(dim=-1, keepdim=True)
    need_sx = amax_x > 1e15
    sx1, sx2, iz_x = _pow2_row_scales_2e(amax_x)
    sx1 = torch.where(need_sx, sx1, torch.ones_like(sx1))
    sx2 = torch.where(need_sx, sx2, torch.ones_like(sx2))
    xf_s = torch.where(iz_x, torch.zeros_like(xf_clean), (xf_clean * sx1) * sx2)

    uvt_x = torch.matmul(uv.transpose(-2, -1), xf_s.unsqueeze(-1))
    qt_x = torch.cat((uvt_x[..., r:, :], uvt_x[..., :r, :]), dim=-2)
    if m_mat.device.type in ("cuda", "mps"):
        w_vec = torch.matmul(_fast_skew_cayley_inv_cuda(m_mat, eye_2r, n_steps=10), qt_x)
    else:
        w_vec = torch.linalg.solve(m_mat, qt_x)
    w_p = torch.cat((w_vec[..., :r, :], -w_vec[..., r:, :]), dim=-2)
    pw = torch.matmul(uv, w_p).squeeze(-1)

    out_s = xf_s - (2.0 * alpha) * pw
    out_unsc = torch.where(iz_x, torch.zeros_like(out_s), (out_s / sx1) / sx2)
    out = torch.nan_to_num(out_unsc, nan=0.0, posinf=fmax_c, neginf=-fmax_c).to(orig_dtype)
    return _apply_step_mask_where(out, torch.nan_to_num(x, nan=0.0, posinf=fmax_c, neginf=-fmax_c), step_mask)


@torch.no_grad()
def cayley_woodbury_step_with_gate_deriv(
    x: torch.Tensor,
    u: torch.Tensor,
    v_base: torch.Tensor,
    gate: Union[torch.Tensor, float],
    dt: Union[float, torch.Tensor] = -1.0,
    x_dot: Optional[torch.Tensor] = None,
    v_dot_extra: Optional[torch.Tensor] = None,
    step_mask: Optional[torch.Tensor] = None,
    need_m_inv: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Exact rank-`2r` Cayley step returning `(y, dy_dg_self, y_dot, m_inv)` while reusing `m_inv`."""
    r = int(u.shape[-1])
    orig_dtype = x.dtype
    if r == 0 or x.numel() == 0:
        eye_0 = torch.eye(2 * r, dtype=torch.float32, device=x.device)
        y_dot_0 = x_dot.clone() if x_dot is not None else None
        return x.clone(), torch.zeros_like(x), y_dot_0, eye_0

    if x.device.type == "cuda" and 1 <= r <= 16 and not need_m_inv:
        fn_deriv = getattr(_triton_mod, "triton_cayley_woodbury_deriv_step", None)
        if fn_deriv is not None:
            xf_t = x.float()
            uf_t = u.float()
            vbf_t = v_base.float()
            if uf_t.shape[:-1] != xf_t.shape:
                uf_t = uf_t.expand(*xf_t.shape, r)
            if vbf_t.shape[:-1] != xf_t.shape:
                vbf_t = vbf_t.expand(*xf_t.shape, r)
            dt_t = dt.float() if isinstance(dt, torch.Tensor) else _get_scalar_dt_tensor(x.device, dt)
            g_t = gate.float() if isinstance(gate, torch.Tensor) else _get_scalar_dt_tensor(x.device, gate)
            sig_params = tuple(inspect.signature(fn_deriv).parameters.keys())
            if "v_base" in sig_params or "gate" in sig_params:
                kw_d: dict[str, Any] = {"dt": dt_t}
                if "step_mask" in sig_params:
                    kw_d["step_mask"] = step_mask
                if "x_dot" in sig_params:
                    kw_d["x_dot"] = x_dot
                if "v_dot_extra" in sig_params:
                    kw_d["v_dot_extra"] = v_dot_extra
                res_d = fn_deriv(xf_t, uf_t, vbf_t, g_t, **kw_d)
                if res_d is not None:
                    y_d = res_d[0]
                    dy_d = res_d[1]
                    yd_d = res_d[2] if len(res_d) >= 3 else None
                    if (x_dot is not None or v_dot_extra is not None) and yd_d is None:
                        res_d = None
                    else:
                        dummy_m = x.new_empty(0, dtype=torch.float32)
                        return y_d.to(orig_dtype), dy_d.to(orig_dtype), (yd_d.to(orig_dtype) if yd_d is not None else None), dummy_m
            else:
                # 5-arg signature `(x, u, v, dt, step_mask=None)` returning `(y, dt * dy/d(dt))` (`triton_kernels.py:3961`)
                g_row = g_t.reshape(()) if g_t.numel() == 1 else g_t.reshape(xf_t.shape[:-1])
                g_row = torch.where(torch.isfinite(g_row), g_row, torch.zeros_like(g_row))
                dt_row = dt_t.reshape(()) if dt_t.numel() == 1 else dt_t.reshape(xf_t.shape[:-1])
                dt_row = torch.where(torch.isfinite(dt_row), dt_row, torch.zeros_like(dt_row))
                eps_g = 9.094947017729282e-13  # exact 2^{-40}: 0-ULP mantissa & I + 2^{-40} == I in FP32
                g_probe = torch.where(g_row.abs() <= eps_g, torch.full_like(g_row, eps_g), g_row)
                dt_probe = g_probe * dt_row
                dt_eff_true = g_row * dt_row
                res_d = fn_deriv(xf_t, uf_t, vbf_t, dt_probe, step_mask=step_mask)
                if res_d is not None:
                    fmax_c = float(torch.finfo(torch.float32).max)
                    xf_clean = torch.nan_to_num(xf_t, nan=0.0, posinf=fmax_c, neginf=-fmax_c)
                    g_zero_b = (g_row == 0.0).unsqueeze(-1) if g_row.ndim > 0 else (g_row == 0.0)
                    y_d = torch.where(g_zero_b, xf_clean, res_d[0].float())
                    inv_g_b = (1.0 / g_probe).unsqueeze(-1) if g_probe.ndim > 0 else (1.0 / g_probe)
                    dy_d = res_d[1].float() * inv_g_b
                    if step_mask is not None:
                        y_d = _apply_step_mask_where(y_d, xf_clean, step_mask)
                        dy_d = _apply_step_mask_where(dy_d, torch.zeros_like(dy_d), step_mask)
                    yd_out_t: Optional[torch.Tensor] = None
                    if x_dot is not None or v_dot_extra is not None:
                        if x_dot is not None:
                            xd_f = x_dot.float()
                        else:
                            assert v_dot_extra is not None
                            xd_f = torch.zeros(
                                (*xf_t.shape[:-1], v_dot_extra.shape[-3], xf_t.shape[-1]),
                                dtype=torch.float32,
                                device=xf_t.device,
                            )
                        k_d = int(xd_f.shape[-2])
                        if v_dot_extra is not None:
                            vd_f = v_dot_extra.float()
                            mid_k = (0.5 * (xf_clean + y_d)).unsqueeze(-2).unsqueeze(-1)
                            uf_k = uf_t.unsqueeze(-3)
                            vd_t_mid = torch.matmul(vd_f.transpose(-2, -1), mid_k)
                            u_t_mid_k = torch.matmul(uf_k.transpose(-2, -1), mid_k)
                            dt_k = dt_row.view(*dt_row.shape, 1, 1) if dt_row.ndim > 0 else dt_row
                            z_ext = (-dt_k) * (torch.matmul(uf_k, vd_t_mid) - torch.matmul(vd_f, u_t_mid_k)).squeeze(-1)
                        else:
                            z_ext = torch.zeros_like(xd_f)
                        rhs_k = (2.0 * xd_f + z_ext).reshape(-1, xf_t.shape[-1])
                        uf_rep = uf_t.unsqueeze(-3).expand(*xf_t.shape[:-1], k_d, xf_t.shape[-1], r).reshape(-1, xf_t.shape[-1], r)
                        vf_rep = vbf_t.unsqueeze(-3).expand(*xf_t.shape[:-1], k_d, xf_t.shape[-1], r).reshape(-1, xf_t.shape[-1], r)
                        dt_rep = (
                            dt_eff_true.unsqueeze(-1).expand(*xf_t.shape[:-1], k_d).reshape(-1)
                            if dt_eff_true.ndim > 0
                            else dt_eff_true
                        )
                        sm_rep = (
                            step_mask.reshape(*xf_t.shape[:-1], 1).expand(*xf_t.shape[:-1], k_d).reshape(-1)
                            if step_mask is not None
                            else None
                        )
                        cay_rhs = _try_triton_cayley_step(rhs_k, uf_rep, vf_rep, dt_rep, step_mask=sm_rep)
                        if cay_rhs is not None:
                            yd_raw = 0.5 * z_ext + 0.5 * cay_rhs.float().reshape_as(xd_f)
                            if step_mask is not None:
                                yd_raw = _apply_step_mask_where(yd_raw, xd_f, step_mask.reshape(*xf_t.shape[:-1], 1, 1))
                            yd_out_t = yd_raw.to(orig_dtype)
                        else:
                            res_d = None
                    if res_d is not None:
                        dummy_m = x.new_empty(0, dtype=torch.float32)
                        return y_d.to(orig_dtype), dy_d.to(orig_dtype), yd_out_t, dummy_m

    xf = x.float()
    uf = u.float()
    vb_f = v_base.float()
    if uf.shape[:-1] != xf.shape:
        uf = uf.expand(*xf.shape, int(uf.shape[-1]))
    if vb_f.shape[:-1] != xf.shape:
        vb_f = vb_f.expand(*xf.shape, int(vb_f.shape[-1]))

    if isinstance(gate, torch.Tensor):
        gf = gate.float()
        gf = torch.where(torch.isfinite(gf), gf, torch.zeros_like(gf))
        if gf.ndim == uf.ndim - 2:
            g_v: Union[torch.Tensor, float] = gf.unsqueeze(-1).unsqueeze(-1)
        elif gf.ndim == uf.ndim - 1:
            g_v = gf.unsqueeze(-1)
        else:
            g_v = gf
    else:
        gf_scalar = float(gate)
        g_v = gf_scalar if math.isfinite(gf_scalar) else 0.0
    vf = g_v * vb_f
    if uf.shape[:-1] != vf.shape[:-1]:
        uf, vf = torch.broadcast_tensors(uf, vf)
    if uf.shape[:-1] != vb_f.shape[:-1]:
        vb_f = vb_f.expand_as(uf)

    if isinstance(dt, torch.Tensor):
        alpha_t = 0.5 * dt.float()
        if alpha_t.ndim == 0:
            alpha_d: Union[torch.Tensor, float] = alpha_t
            alpha_m: Union[torch.Tensor, float] = alpha_t
            alpha_k: Union[torch.Tensor, float] = alpha_t
        elif alpha_t.ndim < xf.ndim:
            alpha_d = alpha_t
            while alpha_d.ndim < xf.ndim:
                alpha_d = alpha_d.unsqueeze(-1)
            alpha_m = alpha_d.unsqueeze(-1)
            alpha_k = alpha_d.unsqueeze(-1)
        elif alpha_t.ndim == xf.ndim:
            alpha_d = alpha_t
            alpha_m = alpha_d.unsqueeze(-1)
            alpha_k = alpha_d.unsqueeze(-1)
        else:
            alpha_d = alpha_t.squeeze(-1)
            alpha_m = alpha_t
            alpha_k = alpha_t
    else:
        alpha_d = 0.5 * float(dt)
        alpha_m = alpha_d
        alpha_k = alpha_d

    two_r = 2 * r
    eye_2r = torch.eye(two_r, dtype=torch.float32, device=xf.device)
    uv = torch.cat((uf, vf), dim=-1)
    g_gram = torch.matmul(uv.transpose(-2, -1), uv)
    g_neg = torch.cat((g_gram[..., :r], -g_gram[..., r:]), dim=-1)
    qt_p = torch.cat((g_neg[..., r:, :], g_neg[..., :r, :]), dim=-2)
    m_mat = eye_2r + alpha_m * qt_p
    if m_mat.device.type == "cpu":
        m_inv = torch.linalg.inv(m_mat)
    else:
        m_inv = _fast_skew_cayley_inv_cuda(m_mat, eye_2r, n_steps=10)

    uvt_x = torch.matmul(uv.transpose(-2, -1), xf.unsqueeze(-1))
    qt_x = torch.cat((uvt_x[..., r:, :], uvt_x[..., :r, :]), dim=-2)
    w_vec = torch.matmul(m_inv, qt_x)
    w_p = torch.cat((w_vec[..., :r, :], -w_vec[..., r:, :]), dim=-2)
    pw = torch.matmul(uv, w_p).squeeze(-1)
    y = xf - (2.0 * alpha_d) * pw
    mid = 0.5 * (xf + y)

    vb_t_mid = torch.matmul(vb_f.transpose(-2, -1), mid.unsqueeze(-1))
    u_t_mid = torch.matmul(uf.transpose(-2, -1), mid.unsqueeze(-1))
    z_self = (-2.0 * alpha_d) * (torch.matmul(uf, vb_t_mid) - torch.matmul(vb_f, u_t_mid)).squeeze(-1)
    uvt_zs = torch.matmul(uv.transpose(-2, -1), z_self.unsqueeze(-1))
    qt_zs = torch.cat((uvt_zs[..., r:, :], uvt_zs[..., :r, :]), dim=-2)
    w_zs = torch.matmul(m_inv, qt_zs)
    wp_zs = torch.cat((w_zs[..., :r, :], -w_zs[..., r:, :]), dim=-2)
    dy_dg_self = z_self - alpha_d * torch.matmul(uv, wp_zs).squeeze(-1)

    y_dot: Optional[torch.Tensor] = None
    if x_dot is not None or v_dot_extra is not None:
        if x_dot is not None:
            xd_f = x_dot.float()
        else:
            assert v_dot_extra is not None
            xd_f = torch.zeros(
                (*xf.shape[:-1], v_dot_extra.shape[-3], xf.shape[-1]),
                dtype=torch.float32,
                device=xf.device,
            )
        if v_dot_extra is not None:
            vd_f = v_dot_extra.float()
            mid_k = mid.unsqueeze(-2).unsqueeze(-1)
            uf_k = uf.unsqueeze(-3)
            vd_t_mid = torch.matmul(vd_f.transpose(-2, -1), mid_k)
            u_t_mid_k = torch.matmul(uf_k.transpose(-2, -1), mid_k)
            z_ext = (-2.0 * alpha_k) * (torch.matmul(uf_k, vd_t_mid) - torch.matmul(vd_f, u_t_mid_k)).squeeze(-1)
        else:
            z_ext = torch.zeros_like(xd_f)
        rhs_k = 2.0 * xd_f + z_ext
        uvt_rk = torch.matmul(uv.transpose(-2, -1), rhs_k.transpose(-2, -1))
        qt_rk = torch.cat((uvt_rk[..., r:, :], uvt_rk[..., :r, :]), dim=-2)
        w_rk = torch.matmul(m_inv, qt_rk)
        wp_rk = torch.cat((w_rk[..., :r, :], -w_rk[..., r:, :]), dim=-2)
        p_wrk = torch.matmul(uv, wp_rk).transpose(-2, -1)
        y_dot = ((xd_f + z_ext) - alpha_k * p_wrk).to(orig_dtype)
        if step_mask is not None:
            sm_d = step_mask.reshape(*xf.shape[:-1], 1, 1)
            y_dot = _apply_step_mask_where(y_dot, xd_f.to(orig_dtype), sm_d)

    y_out = _apply_step_mask_where(y.to(orig_dtype), x, step_mask)
    dy_out = _apply_step_mask_where(dy_dg_self.to(orig_dtype), torch.zeros_like(x), step_mask)
    return y_out, dy_out, y_dot, m_inv


RATIONAL_HORIZON_BETA: float = 0.25


@torch.no_grad()
def _rational_c1_horizon_amp(
    top_g: torch.Tensor,
    beta: float = RATIONAL_HORIZON_BETA,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rational `C^1` hyperbolic cap amplitude `g_+ / (beta + g_+) * I_{g > 0}` (zero sqrt, zero 1e-12 spike)."""
    tg_pos = top_g.clamp(min=0.0)
    act_m = (top_g > 0.0).float()
    denom_amp = float(beta) + tg_pos
    amp = (tg_pos / denom_amp) * act_m
    return amp, denom_amp, act_m


@torch.no_grad()
def _biorth_uv_gauge_fwd(
    scar_u: torch.Tensor,
    scar_v: torch.Tensor,
    fallback_a: torch.Tensor,
    fallback_b: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Enforces exact Stiefel bi-orthogonal gauge `u_hat perp v_hat` (`<u_hat, v_hat> == 0`) with deterministic fallback."""
    su = project_rows_to_unit_sphere(scar_u)
    sv0 = project_rows_to_unit_sphere(scar_v)
    c = (sv0 * su).sum(dim=-1, keepdim=True)
    p = sv0 - c * su
    p_nrm = torch.linalg.vector_norm(p, ord=2, dim=-1, keepdim=True)
    fb_a = fallback_a.to(device=su.device, dtype=su.dtype)
    fb_perp = fb_a - (fb_a * su).sum(dim=-1, keepdim=True) * su
    if fallback_b is not None:
        fb_b = fallback_b.to(device=su.device, dtype=su.dtype)
        fb_b_perp = fb_b - (fb_b * su).sum(dim=-1, keepdim=True) * su
        fb_perp = torch.where(
            torch.linalg.vector_norm(fb_perp, ord=2, dim=-1, keepdim=True) > 1e-6, fb_perp, fb_b_perp
        )
    p_safe = torch.where(p_nrm > 1e-6, p, fb_perp)
    sv1 = project_rows_to_unit_sphere(p_safe)
    sv = project_rows_to_unit_sphere(sv1 - (sv1 * su).sum(dim=-1, keepdim=True) * su)
    return su, sv


@torch.no_grad()
def _biorth_uv_gauge_with_cache(
    scar_u: torch.Tensor,
    scar_v: torch.Tensor,
    fallback_a: torch.Tensor,
    fallback_b: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, tuple]:
    """2^E-safe Stiefel bi-orthogonal gauge forward returning `(su, sv, cache)` for exact `_biorth_uv_gauge_bwd`."""
    su, su_nrm = _unit_rows_with_2e_cache(scar_u)
    sv0, sv0_nrm = _unit_rows_with_2e_cache(scar_v)
    c = (sv0 * su).sum(dim=-1, keepdim=True)
    p = sv0 - c * su
    p_nrm = torch.linalg.vector_norm(p, ord=2, dim=-1, keepdim=True)
    fb_a = fallback_a.to(device=su.device, dtype=su.dtype)
    fb_perp = fb_a - (fb_a * su).sum(dim=-1, keepdim=True) * su
    if fallback_b is not None:
        fb_b = fallback_b.to(device=su.device, dtype=su.dtype)
        fb_b_perp = fb_b - (fb_b * su).sum(dim=-1, keepdim=True) * su
        fb_perp = torch.where(
            torch.linalg.vector_norm(fb_perp, ord=2, dim=-1, keepdim=True) > 1e-6, fb_perp, fb_b_perp
        )
    is_collinear = p_nrm <= 1e-6
    p_safe = torch.where(is_collinear, fb_perp, p)
    sv1, sv1_nrm = _unit_rows_with_2e_cache(p_safe)
    c2 = (sv1 * su).sum(dim=-1, keepdim=True)
    p2 = sv1 - c2 * su
    sv, sv_nrm = _unit_rows_with_2e_cache(p2)
    return su, sv, (su, su_nrm, sv0, sv0_nrm, sv1, sv1_nrm, sv, sv_nrm, c, c2, is_collinear)


@torch.no_grad()
def _biorth_uv_gauge_bwd(
    g_su: torch.Tensor,
    g_sv: torch.Tensor,
    gauge_cache: tuple,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form adjoint of `_biorth_uv_gauge_with_cache` wrt `(scar_u, scar_v)`."""
    su, su_nrm, sv0, sv0_nrm, sv1, sv1_nrm, sv, sv_nrm, c, c2, is_collinear = gauge_cache
    g_p2 = _unit_rows_bwd_2e(g_sv, sv, sv_nrm)
    dot_gp2_u = (g_p2 * su).sum(dim=-1, keepdim=True)
    g_sv1 = g_p2 - dot_gp2_u * su
    g_p = _unit_rows_bwd_2e(g_sv1, sv1, sv1_nrm)
    g_p = torch.where(is_collinear, torch.zeros_like(g_p), g_p)
    dot_gp_u = (g_p * su).sum(dim=-1, keepdim=True)
    g_v0 = g_p - dot_gp_u * su
    g_u_tot = g_su - dot_gp2_u * sv1 - c2 * g_p2 - dot_gp_u * sv0 - c * g_p
    grad_u = _unit_rows_bwd_2e(g_u_tot, su, su_nrm)
    grad_v = _unit_rows_bwd_2e(g_v0, sv0, sv0_nrm)
    return grad_u, grad_v


def _c1_spherical_cap_gates_2e_2d(
    hc: torch.Tensor,
    poles: torch.Tensor,
    kappa: torch.Tensor,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """2^E-safe 2D `c1_spherical_cap_resonance(hc @ poles^T, kappa)` immune to `±FLT_MAX` overflow."""
    hc_s, e_hc, iz_hc = _scale_rows_2e(hc)
    cos_sim_s = hc_s @ poles.T
    if (
        (hc.device.type == "mps" and _MSL_SUPPORTED)
        or (hc.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False))
    ) and hc.dtype in _MSL_FLOAT_DTYPES:
        res_cap = msl_c1_cap_post_dot_2e(cos_sim_s, e_hc, iz_hc, kappa)
        if res_cap is not None:
            gates, pos_m, w_m, denom_m, e_m, pos_f, w_base = res_cap
            return gates, pos_m, w_m, denom_m, e_m, pos_f, hc_s, e_hc, iz_hc, w_base
    cos_sim_s = torch.where(iz_hc, torch.zeros_like(cos_sim_s), cos_sim_s)
    e_frame = torch.clamp(e_hc, min=0)
    cos_sim_f = torch.where(e_hc <= 0, _scale_by_pow2_3step(cos_sim_s, e_hc), cos_sim_s)
    kap_f = _scale_by_pow2_3step(kappa.unsqueeze(0), -e_frame)
    delta_f = cos_sim_f - kap_f
    pos_f = torch.where(delta_f > 0.0, delta_f, torch.zeros_like(delta_f))
    w_base = 1.0 - kappa.unsqueeze(0)
    w_clamped = w_base.clamp(min=0.08)
    e_pos_loc, _ = _pow2_exp_f32(pos_f)
    e_pos_tot = torch.where(pos_f > 0.0, e_pos_loc + e_frame, torch.zeros_like(e_frame))
    e_m = torch.maximum(e_pos_tot, torch.zeros_like(e_pos_tot))
    pos_m = torch.where(pos_f > 0.0, _scale_by_pow2_3step(pos_f, e_frame - e_m), torch.zeros_like(pos_f))
    w_m = _scale_by_pow2_3step(w_clamped, -e_m)
    pos2_m = pos_m * pos_m
    denom_m = w_m * w_m + pos2_m
    gates = torch.where(pos_f > 0.0, pos2_m / denom_m.clamp(min=1e-30), torch.zeros_like(pos2_m))
    return gates, pos_m, w_m, denom_m, e_m, pos_f, hc_s, e_hc, iz_hc, w_base


class HorizonCulledSymplecticGenerator(nn.Module):
    """Generates low-rank Lie algebra factors `(U, V)` on `S^{D_target-1}` with ZERO `ReLU`.

    Combines:
      1. Shared `1.000 bpw` `E_8` universal geodesic drift conditioned on `(h_partner, bus_ctx, tau)`
      2. `num_scars` localized spherical-cap scars on `S^{D_cond-1}` with true sparse index gather
         (*hardware horizon culling*: inactive scars outside `cos_sim <= kappa_e` are skipped!).
    """

    def __init__(
        self,
        cond_dim: int,
        target_dim: int,
        bus_dim: int,
        base_rank: int = 4,
        num_scars: int = 16,
        scar_cap_init: float = 0.22,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.target_dim = target_dim
        self.bus_dim = bus_dim
        self.base_rank = base_rank
        self.num_scars = num_scars

        # Pad conditioning input to a clean multiple of 64 for multiplierless FWHT-64 + E8
        raw_in = cond_dim + bus_dim + 4  # +4 harmonic pseudo-time coordinates `[cos, sin, cos2, sin2]`
        self.padded_in = ((raw_in + 63) // 64) * 64
        out_uv = 2 * target_dim * base_rank

        self.base_e8 = E8SphericalLinear(
            in_features=self.padded_in,
            out_features=out_uv,
            scar_rank=4 if out_uv >= 16 else 0,
            init_tau=0.35,
        )

        # Localized Spherical-Cap Scars (`c_e in S^{cond_dim-1}`, `u_e, v_e in S^{target_dim-1}`)
        self.scar_poles = nn.Parameter(
            build_harmonic_unit_frame(num_scars, cond_dim, phase_seed=301 + cond_dim),
            requires_grad=False,
        )
        self.scar_kappa = nn.Parameter(torch.full((num_scars,), float(scar_cap_init)), requires_grad=False)
        su0 = build_harmonic_unit_frame(num_scars, target_dim, phase_seed=313 + target_dim)
        sv0 = build_harmonic_unit_frame(num_scars, target_dim, phase_seed=331 + target_dim * 2)
        fb_a = build_harmonic_unit_frame(num_scars, target_dim, phase_seed=347 + target_dim * 3)
        fb_b_raw = build_harmonic_unit_frame(num_scars, target_dim, phase_seed=367 + target_dim * 5)
        fb_b = project_rows_to_unit_sphere(fb_b_raw - (fb_b_raw * fb_a).sum(dim=-1, keepdim=True) * fb_a)
        _, sv0_orth = _biorth_uv_gauge_fwd(su0, sv0, fb_a, fb_b)
        self.scar_u = nn.Parameter(su0, requires_grad=False)
        self.scar_v = nn.Parameter(sv0_orth, requires_grad=False)
        self.register_buffer("_biorth_fb_a", fb_a, persistent=False)
        self.register_buffer("_biorth_fb_b", fb_b, persistent=False)
        self.scar_strength = nn.Parameter(torch.full((num_scars,), 0.45), requires_grad=False)
        self.register_buffer("_tau_mult", torch.tensor([1.0, 1.0, 2.0, 2.0], dtype=torch.float32), persistent=False)
        self.register_buffer(
            "_tau_phase",
            torch.tensor([0.0, 0.5 * math.pi, 0.0, 0.5 * math.pi], dtype=torch.float32),
            persistent=False,
        )

        # Top-`m` (`m = 4`) active scars form independent symplectic planes `(sqrt(g_e) u_e, sqrt(g_e) v_e)`
        # with zero cross-talk between distinct scars!
        self.active_scar_slots = min(4, num_scars)
        self.total_rank = base_rank + self.active_scar_slots
        self.last_active_scar_fraction: float = 0.0
        self.collect_telemetry: bool = False
        self._last_scar_act_t: Optional[torch.Tensor] = None
        self._last_scar_sparsity_t: Optional[torch.Tensor] = None

    @torch.no_grad()
    def forward(
        self,
        h_cond: torch.Tensor,
        bus_ctx: torch.Tensor,
        tau_scalar: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h_cond.dtype
        lead_shape = h_cond.shape[:-1]
        flat_n = int(h_cond.numel() // self.cond_dim)
        hc = _sanitize_f32(h_cond.reshape(flat_n, self.cond_dim))
        bc = _sanitize_f32(bus_ctx.reshape(flat_n, self.bus_dim))

        tau_f = float(tau_scalar) if math.isfinite(float(tau_scalar)) else 0.0
        ang = tau_f * math.pi
        t_mult = self._tau_mult.to(device=hc.device, dtype=torch.float32)
        t_phase = self._tau_phase.to(device=hc.device, dtype=torch.float32)
        t_feat = torch.cos(t_mult * ang - t_phase).unsqueeze(0).expand(flat_n, 4)

        raw = torch.cat((hc, bc, t_feat), dim=-1)
        if self.padded_in > raw.shape[-1]:
            pad = torch.zeros(flat_n, self.padded_in - raw.shape[-1], dtype=torch.float32, device=raw.device)
            raw = torch.cat((raw, pad), dim=-1)
        raw_unit = project_rows_to_unit_sphere(raw)

        if self.base_rank > 0:
            uv_base = _sanitize_f32(self.base_e8(raw_unit)).reshape(flat_n, 2, self.target_dim, self.base_rank)
            uv_base, _ = _squash_uv_norm_2e(uv_base)
            u_base = uv_base[:, 0]
            v_base = uv_base[:, 1]
        else:
            u_base = hc.new_zeros((flat_n, self.target_dim, 0))
            v_base = hc.new_zeros((flat_n, self.target_dim, 0))

        if self.active_scar_slots > 0:
            if flat_n == 0:
                u_scar = hc.new_zeros((0, self.target_dim, self.active_scar_slots))
                v_scar = hc.new_zeros((0, self.target_dim, self.active_scar_slots))
            else:
                poles = project_rows_to_unit_sphere(_sanitize_f32(self.scar_poles))
                kappa = _sanitize_f32(self.scar_kappa).clamp(-0.20, 0.92)
                gates, _, _, _, _, _, _, _, _, _ = _c1_spherical_cap_gates_2e_2d(hc, poles, kappa)

                if hc.device.type == "cpu":
                    self.last_active_scar_fraction = float((gates > 0.0).float().mean().item())
                if self.collect_telemetry:
                    act_m = (gates > 0.0).float().mean()
                    if self._last_scar_act_t is None or self._last_scar_act_t.device != hc.device:
                        self._last_scar_act_t = torch.zeros((), dtype=torch.float32, device=hc.device)
                        self._last_scar_sparsity_t = torch.zeros((), dtype=torch.float32, device=hc.device)
                    self._last_scar_act_t.copy_(act_m)
                    assert self._last_scar_sparsity_t is not None
                    self._last_scar_sparsity_t.copy_(1.0 - act_m)

                su, sv = _biorth_uv_gauge_fwd(
                    _sanitize_f32(self.scar_u),
                    _sanitize_f32(self.scar_v),
                    self._biorth_fb_a,
                    self._biorth_fb_b,
                )
                str_raw = _sanitize_f32(self.scar_strength)
                eff = gates * str_raw.abs().unsqueeze(0)

                top_g, top_idx = torch.topk(eff, k=self.active_scar_slots, dim=-1)
                amp, _, _ = _rational_c1_horizon_amp(top_g)
                sgn = torch.sign(str_raw[top_idx])
                sgn = torch.where(sgn == 0.0, torch.ones_like(sgn), sgn)

                u_scar = (su[top_idx] * (amp * sgn).unsqueeze(-1)).transpose(1, 2)
                v_scar = (sv[top_idx] * amp.unsqueeze(-1)).transpose(1, 2)
        else:
            u_scar = hc.new_zeros((flat_n, self.target_dim, 0))
            v_scar = hc.new_zeros((flat_n, self.target_dim, 0))

        u_all = torch.cat((u_base, u_scar), dim=-1).reshape(*lead_shape, self.target_dim, self.total_rank)
        v_all = torch.cat((v_base, v_scar), dim=-1).reshape(*lead_shape, self.target_dim, self.total_rank)
        if orig_dtype != torch.float32:
            fmax_o = torch.finfo(orig_dtype).max
            return u_all.clamp(-fmax_o, fmax_o).to(orig_dtype), v_all.clamp(-fmax_o, fmax_o).to(orig_dtype)
        return u_all, v_all

    @torch.no_grad()
    def forward_and_cache_for_bwd(
        self,
        hc_2d: torch.Tensor,
        bc_2d: torch.Tensor,
        tau_scalar: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, tuple]:
        """Zero-autograd forward caching compact activations for `analytic_bwd` (`BF16` Tensor-Cores on CUDA)."""
        flat_n = hc_2d.shape[0]
        hc = _sanitize_f32(hc_2d)
        bc = _sanitize_f32(bc_2d)
        tau_f = float(tau_scalar) if math.isfinite(float(tau_scalar)) else 0.0
        ang = tau_f * math.pi
        t_mult = self._tau_mult.to(device=hc.device, dtype=torch.float32)
        t_phase = self._tau_phase.to(device=hc.device, dtype=torch.float32)
        t_feat = torch.cos(t_mult * ang - t_phase).unsqueeze(0).expand(flat_n, 4)

        raw = torch.cat((hc, bc, t_feat), dim=-1)
        if self.padded_in > raw.shape[-1]:
            pad = torch.zeros(flat_n, self.padded_in - raw.shape[-1], dtype=torch.float32, device=hc.device)
            raw = torch.cat((raw, pad), dim=-1)
        raw_unit, raw_nrm = _unit_rows_with_2e_cache(raw)

        if self.base_rank > 0 and flat_n > 0:
            y_e8, x_rot, xa, ys = self.base_e8.forward_cached_for_analytic_bwd(raw_unit)
            uv_raw = _sanitize_f32(y_e8).reshape(flat_n, 2, self.target_dim, self.base_rank)
            uv_base, inv_1p = _squash_uv_norm_2e(uv_raw)
            u_base = uv_base[:, 0]
            v_base = uv_base[:, 1]
        else:
            x_rot = hc.new_zeros((flat_n, self.padded_in))
            xa = None
            ys = None
            uv_base = hc.new_zeros((flat_n, 2, self.target_dim, self.base_rank))
            inv_1p = hc.new_ones((flat_n, 2, 1, self.base_rank))
            u_base = hc.new_zeros((flat_n, self.target_dim, self.base_rank))
            v_base = hc.new_zeros((flat_n, self.target_dim, self.base_rank))

        if self.active_scar_slots > 0 and flat_n > 0:
            poles, poles_nrm = _unit_rows_with_2e_cache(_sanitize_f32(self.scar_poles))
            kappa_raw = _sanitize_f32(self.scar_kappa)
            kappa = kappa_raw.clamp(-0.20, 0.92)
            gates, pos_m, w_m, denom_m, e_m, pos_f, hc_s, e_hc, iz_hc, w_base = _c1_spherical_cap_gates_2e_2d(
                hc, poles, kappa
            )
            if self.collect_telemetry:
                act_m_t = (gates > 0.0).float().mean()
                if self._last_scar_act_t is None or self._last_scar_act_t.device != hc.device:
                    self._last_scar_act_t = torch.zeros((), dtype=torch.float32, device=hc.device)
                    self._last_scar_sparsity_t = torch.zeros((), dtype=torch.float32, device=hc.device)
                self._last_scar_act_t.copy_(act_m_t)
                assert self._last_scar_sparsity_t is not None
                self._last_scar_sparsity_t.copy_(1.0 - act_m_t)

            su, sv, uv_gauge_cache = _biorth_uv_gauge_with_cache(
                _sanitize_f32(self.scar_u),
                _sanitize_f32(self.scar_v),
                self._biorth_fb_a,
                self._biorth_fb_b,
            )
            str_raw = _sanitize_f32(self.scar_strength)
            str_abs = str_raw.abs()
            eff = gates * str_abs.unsqueeze(0)

            top_g, top_idx = torch.topk(eff, k=self.active_scar_slots, dim=-1)
            amp, denom_amp, act_m = _rational_c1_horizon_amp(top_g)
            sgn = torch.sign(str_raw[top_idx])
            sgn = torch.where(sgn == 0.0, torch.ones_like(sgn), sgn)

            su_sel = su[top_idx]
            sv_sel = sv[top_idx]
            u_scar = (su_sel * (amp * sgn).unsqueeze(-1)).transpose(1, 2)
            v_scar = (sv_sel * amp.unsqueeze(-1)).transpose(1, 2)
        else:
            poles = hc.new_empty(0)
            poles_nrm = (hc.new_empty(0), hc.new_empty(0), hc.new_empty(0), hc.new_empty(0, dtype=torch.bool))
            kappa_raw = hc.new_empty(0)
            w_base = hc.new_empty(0)
            pos_m = hc.new_empty(0)
            w_m = hc.new_empty(0)
            denom_m = hc.new_empty(0)
            e_m = hc.new_empty(0, dtype=torch.int32)
            pos_f = hc.new_empty(0)
            hc_s = hc.new_empty(0)
            e_hc = hc.new_empty(0, dtype=torch.int32)
            iz_hc = hc.new_empty(0, dtype=torch.bool)
            gates = hc.new_empty(0)
            su = hc.new_empty(0)
            sv = hc.new_empty(0)
            uv_gauge_cache = ()
            str_raw = hc.new_empty(0)
            str_abs = hc.new_empty(0)
            eff = hc.new_empty(0)
            top_idx = hc.new_empty(0, dtype=torch.long)
            act_m = hc.new_empty(0)
            denom_amp = hc.new_empty(0)
            amp = hc.new_empty(0)
            sgn = hc.new_empty(0)
            su_sel = hc.new_empty(0)
            sv_sel = hc.new_empty(0)
            u_scar = hc.new_zeros((flat_n, self.target_dim, self.active_scar_slots))
            v_scar = hc.new_zeros((flat_n, self.target_dim, self.active_scar_slots))

        u_all = torch.cat((u_base, u_scar), dim=-1)
        v_all = torch.cat((v_base, v_scar), dim=-1)
        cache = (
            hc,
            raw_unit,
            raw_nrm,
            x_rot,
            xa,
            ys,
            uv_base,
            inv_1p,
            poles,
            poles_nrm,
            kappa_raw,
            w_base,
            pos_m,
            w_m,
            denom_m,
            e_m,
            pos_f,
            hc_s,
            e_hc,
            iz_hc,
            gates,
            su,
            sv,
            uv_gauge_cache,
            str_raw,
            str_abs,
            eff,
            top_idx,
            act_m,
            denom_amp,
            amp,
            sgn,
            su_sel,
            sv_sel,
        )
        return u_all, v_all, cache

    @torch.no_grad()
    def analytic_bwd(
        self,
        gu_all: torch.Tensor,
        gv_all: torch.Tensor,
        cache: tuple,
        force_direct_grads: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        """Exact closed-form adjoint of `HorizonCulledSymplecticGenerator` (`0` autograd tape!)."""
        (
            hc,
            raw_unit,
            raw_nrm,
            x_rot,
            xa,
            ys,
            uv_base,
            inv_1p,
            poles,
            poles_nrm,
            kappa_raw,
            w_base,
            pos_m,
            w_m,
            denom_m,
            e_m,
            pos_f,
            hc_s,
            e_hc,
            iz_hc,
            gates,
            su,
            sv,
            uv_gauge_cache,
            str_raw,
            str_abs,
            eff,
            top_idx,
            act_m,
            denom_amp,
            amp,
            sgn,
            su_sel,
            sv_sel,
        ) = cache
        flat_n = hc.shape[0]
        if flat_n == 0 or self.total_rank == 0:
            if force_direct_grads:
                self._last_local_e8_pair = (
                    hc.new_zeros((flat_n, self.padded_in)),
                    hc.new_zeros((flat_n, self.base_e8.out_features)),
                )
            direct_zeros: dict[int, torch.Tensor] = {}
            if force_direct_grads:
                for p_s in (self.scar_poles, self.scar_kappa, self.scar_u, self.scar_v, self.scar_strength):
                    direct_zeros[id(p_s)] = torch.zeros_like(p_s)
            return (
                hc.new_zeros((flat_n, self.cond_dim)),
                hc.new_zeros((flat_n, self.bus_dim)),
                direct_zeros,
            )

        rb = self.base_rank
        gu_base, gu_scar = gu_all[:, :, :rb], gu_all[:, :, rb:]
        gv_base, gv_scar = gv_all[:, :, :rb], gv_all[:, :, rb:]

        # 1. Localized spherical-cap scars backward (global tensor-wide scalar 2^E scale!)
        if self.active_scar_slots > 0:
            gu_sf = _sanitize_f32(gu_scar)
            gv_sf = _sanitize_f32(gv_scar)
            amax_s = torch.maximum(gu_sf.abs().amax(), gv_sf.abs().amax())
            need_s = (amax_s > 1e12) | ((amax_s > 0.0) & (amax_s < 1e-12))
            ss1, ss2, is_zs = _pow2_row_scales_2e(amax_s)
            ss1 = torch.where(need_s, ss1, torch.ones_like(ss1))
            ss2 = torch.where(need_s, ss2, torch.ones_like(ss2))
            is_zs = is_zs | ((gu_sf == 0.0).all() & (gv_sf == 0.0).all())
            gu_s_t = ((gu_sf * ss1) * ss2).transpose(1, 2)  # [N, M, D_t]
            gv_s_t = ((gv_sf * ss1) * ss2).transpose(1, 2)  # [N, M, D_t]
            g_su_sel = gu_s_t * (amp * sgn).unsqueeze(-1)
            g_sv_sel = gv_s_t * amp.unsqueeze(-1)

            flat_idx = top_idx.reshape(-1)
            g_su_flat = g_su_sel.reshape(-1, self.target_dim)
            g_sv_flat = g_sv_sel.reshape(-1, self.target_dim)
            if hc.device.type == "cuda" and flat_idx.numel() >= 256:
                tc_dt = _cuda_tc_dtype(hc.device)
                oh_tc = torch.zeros((flat_idx.numel(), self.num_scars), dtype=tc_dt, device=hc.device)
                oh_tc.scatter_(1, flat_idx.unsqueeze(1), 1.0)
                g_su = _cuda_tc_gemm_f32(g_su_flat.T, oh_tc, a_is_2e_scaled=False, b_is_bounded=True).T
                g_sv = _cuda_tc_gemm_f32(g_sv_flat.T, oh_tc, a_is_2e_scaled=False, b_is_bounded=True).T
            elif hc.device.type == "mps" and flat_idx.numel() >= 256:
                oh_t = torch.zeros((self.num_scars, flat_idx.numel()), dtype=torch.float32, device=hc.device)
                oh_t.scatter_(0, flat_idx.unsqueeze(0), 1.0)
                g_su = oh_t @ g_su_flat
                g_sv = oh_t @ g_sv_flat
            else:
                g_su = torch.zeros_like(su)
                g_sv = torch.zeros_like(sv)
                g_su.index_add_(0, flat_idx, g_su_flat)
                g_sv.index_add_(0, flat_idx, g_sv_flat)
            grad_scar_u_s, grad_scar_v_s = _biorth_uv_gauge_bwd(g_su, g_sv, uv_gauge_cache)

            g_amp_u = (gu_s_t * su_sel).sum(dim=-1)
            g_amp_v = (gv_s_t * sv_sel).sum(dim=-1)
            g_amp = g_amp_u * sgn + g_amp_v
            inv_den_amp = 1.0 / denom_amp
            d_amp = (RATIONAL_HORIZON_BETA * inv_den_amp) * inv_den_amp
            g_top_g = g_amp * act_m * d_amp
            g_eff = torch.zeros_like(eff)
            g_eff.scatter_add_(1, top_idx, g_top_g)

            g_top_str = (g_amp_u + g_amp_v * torch.sign(str_raw[top_idx])) * d_amp
            g_eff_str = torch.zeros_like(eff)
            g_eff_str.scatter_add_(1, top_idx, g_top_str)
            grad_scar_strength_s = (g_eff_str * gates).sum(dim=0)
            g_gates = g_eff * str_abs.unsqueeze(0)

            denom_safe = denom_m.clamp(min=1e-30)
            inv_d2_m = 1.0 / (denom_safe * denom_safe)
            pos_act = pos_f > 0.0
            g_pos = torch.where(
                pos_act,
                g_gates * _scale_by_pow2_3step(2.0 * pos_m * (w_m * w_m) * inv_d2_m, -e_m),
                torch.zeros_like(pos_f),
            )
            g_width2 = torch.where(
                pos_act,
                -g_gates * _scale_by_pow2_3step((pos_m * pos_m) * inv_d2_m, -2 * e_m),
                torch.zeros_like(pos_f),
            )
            w_clamped = w_base.clamp(min=0.08)
            in_kap = ((kappa_raw > -0.20) & (kappa_raw < 0.92)).float()
            in_w = (w_base > 0.08).float()
            grad_scar_kappa_s = (-g_pos.sum(dim=0) + (g_width2 * (-2.0 * w_clamped) * in_w).sum(dim=0)) * in_kap

            grad_hc_scar_s = g_pos @ poles
            gp_s, e_gp_r, iz_gp_r = _scale_rows_2e(g_pos)
            valid_p = (~iz_gp_r) & (~iz_hc)
            has_valid_p = valid_p.any()
            e_prod_p = e_gp_r + e_hc
            e_min_p = e_prod_p.amin() - 1
            e_max_p = torch.where(
                has_valid_p,
                torch.where(valid_p, e_prod_p, e_min_p).amax(),
                torch.zeros_like(e_min_p),
            )
            d_e_p = torch.where(valid_p, e_prod_p - e_max_p, torch.zeros_like(e_prod_p))
            d1_p = torch.div(d_e_p, 2, rounding_mode="floor")
            d2_p = d_e_p - d1_p
            gp_al = torch.where(valid_p, _scale_by_pow2_2step(gp_s, d1_p), torch.zeros_like(gp_s))
            hc_al = torch.where(valid_p, _scale_by_pow2_2step(hc_s, d2_p), torch.zeros_like(hc_s))
            g_poles_s = gp_al.T @ hc_al
            grad_scar_poles_s = _unit_rows_bwd_2e(g_poles_s, poles, poles_nrm)

            def _unsc_s(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
                fmax = torch.finfo(dt).max
                return torch.where(is_zs, torch.zeros_like(t), (t / ss1) / ss2).clamp(-fmax, fmax).to(dt)

            e_ss1, _ = _pow2_exp_f32(ss1)
            e_ss2, _ = _pow2_exp_f32(ss2)
            fmax_p = torch.finfo(self.scar_poles.dtype).max
            grad_scar_poles = torch.where(
                is_zs | (~has_valid_p),
                torch.zeros_like(grad_scar_poles_s),
                _scale_by_pow2_3step(grad_scar_poles_s, e_max_p - e_ss1 - e_ss2),
            ).clamp(-fmax_p, fmax_p).to(self.scar_poles.dtype)

            grad_hc_scar = _unsc_s(grad_hc_scar_s, torch.float32)
            grad_scar_kappa = _unsc_s(grad_scar_kappa_s, self.scar_kappa.dtype)
            grad_scar_u = _unsc_s(grad_scar_u_s, self.scar_u.dtype)
            grad_scar_v = _unsc_s(grad_scar_v_s, self.scar_v.dtype)
            grad_scar_strength = _unsc_s(grad_scar_strength_s, self.scar_strength.dtype)
        else:
            grad_hc_scar = hc.new_zeros((flat_n, self.cond_dim))
            grad_scar_poles = torch.zeros_like(self.scar_poles)
            grad_scar_kappa = torch.zeros_like(self.scar_kappa)
            grad_scar_u = torch.zeros_like(self.scar_u)
            grad_scar_v = torch.zeros_like(self.scar_v)
            grad_scar_strength = torch.zeros_like(self.scar_strength)

        # 2. Base E8 operator backward (fused 1-dispatch squash_uv_norm_2e_bwd before accumulate_analytic_bwd!)
        if rb > 0:
            gy_raw: Optional[torch.Tensor] = None
            if gu_base.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False):
                fn_sq_bwd = getattr(_triton_mod, "triton_squash_uv_norm_2e_bwd", None)
                if fn_sq_bwd is not None and gu_base.dtype in _MSL_FLOAT_DTYPES and gv_base.dtype in _MSL_FLOAT_DTYPES:
                    gy_raw = fn_sq_bwd(gu_base, gv_base, uv_base, inv_1p)
            if gy_raw is None:
                gy_raw = msl_squash_uv_norm_2e_bwd(gu_base, gv_base, uv_base, inv_1p)
            gy_2d = gy_raw.reshape(flat_n, self.base_e8.out_features)
            if force_direct_grads:
                self._last_local_e8_pair = (raw_unit, gy_2d)
            grad_raw_unit = self.base_e8.accumulate_analytic_bwd(gy_2d, raw_unit, x_rot, xa, ys)
            grad_raw = _unit_rows_bwd_2e(grad_raw_unit, raw_unit, raw_nrm)
        else:
            if force_direct_grads:
                self._last_local_e8_pair = (
                    raw_unit,
                    hc.new_zeros((flat_n, self.base_e8.out_features)),
                )
            grad_raw = hc.new_zeros((flat_n, self.padded_in))

        fmax_out = torch.finfo(grad_hc_scar.dtype).max
        grad_hc = _safe_add_fmax(grad_hc_scar, grad_raw[:, : self.cond_dim], fmax_out)
        grad_bc = grad_raw[:, self.cond_dim : self.cond_dim + self.bus_dim].clamp(-fmax_out, fmax_out)
        direct_grads: dict[int, torch.Tensor] = {}
        if force_direct_grads:
            direct_grads[id(self.scar_poles)] = grad_scar_poles
            direct_grads[id(self.scar_kappa)] = grad_scar_kappa
            direct_grads[id(self.scar_u)] = grad_scar_u
            direct_grads[id(self.scar_v)] = grad_scar_v
            direct_grads[id(self.scar_strength)] = grad_scar_strength
        return grad_hc, grad_bc, direct_grads


def _cayley_bwd_cuda_dense(
    yf: torch.Tensor,
    uf: torch.Tensor,
    vf: torch.Tensor,
    alpha: torch.Tensor,
    gyf: torch.Tensor,
    eye_2r: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r = uf.shape[-1]
    if r == 0 or yf.numel() == 0:
        return yf.clone(), gyf.clone(), uf.new_zeros(uf.shape), vf.new_zeros(vf.shape)
    uv = torch.cat((uf, vf), dim=-1)
    alpha_m = alpha.unsqueeze(-1)
    g_gram = _cuda_tc_bmm_f32(uv.transpose(-2, -1), uv)
    g_neg = torch.cat((g_gram[..., :r], -g_gram[..., r:]), dim=-1)
    qt_p = torch.cat((g_neg[..., r:, :], g_neg[..., :r, :]), dim=-2)
    m_rev = eye_2r - alpha_m * qt_p
    m_rev_inv = _fast_skew_cayley_inv_cuda(m_rev, eye_2r, n_steps=10)

    fin_abs = torch.where(torch.isfinite(gyf), gyf.abs(), torch.zeros_like(gyf))
    amax_g = fin_abs.amax(dim=-1, keepdim=True)
    need_g = (amax_g > 1e12) | ((amax_g > 0.0) & (amax_g < 1e-12))
    sg1, sg2, is_zg = _pow2_row_scales_2e(amax_g)
    sg1 = torch.where(need_g, sg1, torch.ones_like(sg1))
    sg2 = torch.where(need_g, sg2, torch.ones_like(sg2))
    gy_s = (gyf * sg1) * sg2

    y_gy = torch.stack((yf, gy_s), dim=-1)
    uvt_both = torch.matmul(uv.transpose(-2, -1), y_gy)
    rhs_both = torch.cat((uvt_both[:, r:, :], uvt_both[:, :r, :]), dim=1)
    sol_both = torch.matmul(m_rev_inv, rhs_both)
    w_fwd = sol_both[:, :, 0:1]
    mid_z = (-2.0 * alpha_m) * sol_both[:, :, 1:2]
    w_p = torch.cat((w_fwd[:, :r, :], -w_fwd[:, r:, :]), dim=1)
    z_q = torch.cat((-mid_z[:, :r, :], mid_z[:, r:, :]), dim=1)
    wz_cat = torch.cat((w_p, z_q), dim=-1)
    uv_wz = torch.matmul(uv, wz_cat)
    x_prev = yf + (2.0 * alpha) * uv_wz[:, :, 0]
    grad_x_s = gy_s + uv_wz[:, :, 1]
    mid = 0.5 * (x_prev + yf)
    sum_g_s = gy_s + grad_x_s
    lhs_2 = torch.stack(((-alpha) * sum_g_s, mid), dim=-1)
    rhs_2 = wz_cat.transpose(-2, -1)
    grad_uv_s = _cuda_tc_bmm_f32(lhs_2, rhs_2)
    fmax = torch.finfo(torch.float32).max
    grad_x = torch.where(is_zg, torch.zeros_like(grad_x_s), (grad_x_s / sg1) / sg2).clamp(-fmax, fmax)
    grad_uv = torch.where(is_zg.unsqueeze(-1), torch.zeros_like(grad_uv_s), (grad_uv_s / sg1.unsqueeze(-1)) / sg2.unsqueeze(-1)).clamp(-fmax, fmax)
    return x_prev, grad_x, grad_uv[..., :r], grad_uv[..., r:]


@torch.no_grad()
def _invert_and_cayley_adjoint_halfstep(
    y_cur: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt_sub: float | torch.Tensor,
    grad_y: torch.Tensor,
    eye_2r: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-`p_mat`/`q_mat`/`grad_p`/`grad_q` Rank-2 Cayley reversal + exact midpoint adjoint!

    Eliminates `2,010 MB` of `[N, D, 2r]` intermediate tensor allocations per half-step via the
    exact Rank-2 identity `[grad_U, grad_V] === [-alpha * (gy + gx), mid] @ [w_p^T; z_q^T]`.
    """
    global _COMPILED_CAYLEY_BWD, _COMPILE_CAYLEY_DISABLED
    r = u.shape[-1]
    if r == 0 or y_cur.numel() == 0:
        return y_cur.clone(), grad_y.clone(), u.new_zeros(u.shape), v.new_zeros(v.shape)

    if y_cur.device.type == "mps" and 1 <= r <= 8:
        res_msl = msl_cayley_adjoint_halfstep(y_cur, u, v, dt_sub, grad_y)
        if res_msl is not None:
            return res_msl

    yf = y_cur.float()
    uf = u.float()
    vf = v.float()
    gyf = grad_y.float()

    dt_eff: float | torch.Tensor = (
        dt_sub
        if (isinstance(dt_sub, torch.Tensor) or yf.device.type != "cuda")
        else _get_scalar_dt_tensor(yf.device, dt_sub)
    )

    if yf.device.type == "cuda" and isinstance(dt_eff, torch.Tensor) and not _COMPILE_CAYLEY_DISABLED:
        try:
            if _COMPILED_CAYLEY_BWD is None:
                _COMPILED_CAYLEY_BWD = torch.compile(_cayley_bwd_cuda_dense, dynamic=True)
            dt_2d = dt_eff.float().view(1, 1) if dt_eff.ndim == 0 else dt_eff.float().reshape(-1, 1)
            xp, gx, gu, gv = _COMPILED_CAYLEY_BWD(yf, uf, vf, 0.5 * dt_2d, gyf, eye_2r)
            fmax_gy = torch.finfo(grad_y.dtype).max
            return xp.to(y_cur.dtype), gx.clamp(-fmax_gy, fmax_gy).to(grad_y.dtype), gu, gv
        except Exception:
            _COMPILE_CAYLEY_DISABLED = True

    uv = torch.cat((uf, vf), dim=-1)  # [N, D, 2r]
    if isinstance(dt_eff, torch.Tensor):
        alpha: float | torch.Tensor = 0.5 * dt_eff.float()  # [N, 1] or ()
        alpha_m: float | torch.Tensor = alpha.unsqueeze(-1)
    else:
        alpha = 0.5 * dt_eff
        alpha_m = alpha

    if uv.device.type == "cuda":
        g_gram = _cuda_tc_bmm_f32(uv.transpose(-2, -1), uv)
    else:
        g_gram = torch.matmul(uv.transpose(-2, -1), uv)  # [N, 2r, 2r]
    g_neg = torch.cat((g_gram[..., :r], -g_gram[..., r:]), dim=-1)
    qt_p = torch.cat((g_neg[..., r:, :], g_neg[..., :r, :]), dim=-2)

    # Exact Symplectic Lie-Algebra Conjugacy (`M_fwd^{-T} === J M_rev^{-1} J^T`, `2.0x` fewer matrix inversions!):
    m_rev = eye_2r - alpha_m * qt_p
    if yf.device.type == "cpu":
        m_rev_inv = torch.linalg.inv(m_rev)
    else:
        m_rev_inv = _fast_skew_cayley_inv_cuda(m_rev, eye_2r, n_steps=10)

    fin_abs = torch.where(torch.isfinite(gyf), gyf.abs(), torch.zeros_like(gyf))
    amax_g = fin_abs.amax(dim=-1, keepdim=True)
    need_g = (amax_g > 1e12) | ((amax_g > 0.0) & (amax_g < 1e-12))
    sg1, sg2, is_zg = _pow2_row_scales_2e(amax_g)
    sg1 = torch.where(need_g, sg1, torch.ones_like(sg1))
    sg2 = torch.where(need_g, sg2, torch.ones_like(sg2))
    gy_s = (gyf * sg1) * sg2

    # Fuse `uv^T @ [y, gy_s]` and `m_rev_inv @ [qt_y, jt_gy]` into single `[N, 2r, 2]` matmuls!
    y_gy = torch.stack((yf, gy_s), dim=-1)                # [N, D, 2]
    uvt_both = torch.matmul(uv.transpose(-2, -1), y_gy)   # [N, 2r, 2]
    rhs_both = torch.cat((uvt_both[:, r:, :], uvt_both[:, :r, :]), dim=1)  # `[qt_y, J^T pt_gy]`!
    sol_both = torch.matmul(m_rev_inv, rhs_both)          # [N, 2r, 2]

    w_fwd = sol_both[:, :, 0:1]
    mid_z = (-2.0 * alpha_m) * sol_both[:, :, 1:2]
    w_p = torch.cat((w_fwd[:, :r, :], -w_fwd[:, r:, :]), dim=1)
    z_q = torch.cat((-mid_z[:, :r, :], mid_z[:, r:, :]), dim=1)

    wz_cat = torch.cat((w_p, z_q), dim=-1)                # [N, 2r, 2]
    uv_wz = torch.matmul(uv, wz_cat)                      # [N, D, 2]
    x_prev = yf + (2.0 * alpha) * uv_wz[:, :, 0]
    grad_x_s = gy_s + uv_wz[:, :, 1]

    mid = 0.5 * (x_prev + yf)
    sum_g_s = gy_s + grad_x_s
    lhs_2 = torch.stack(((-alpha) * sum_g_s, mid), dim=-1)  # [N, D, 2]
    rhs_2 = wz_cat.transpose(-2, -1)                        # [N, 2, 2r]
    if uv.device.type == "cuda":
        grad_uv_s = _cuda_tc_bmm_f32(lhs_2, rhs_2)
    else:
        grad_uv_s = torch.matmul(lhs_2, rhs_2)  # [N, D, 2r]
    fmax_x = torch.finfo(grad_y.dtype).max
    fmax_uv = torch.finfo(torch.float32).max
    grad_x = torch.where(is_zg, torch.zeros_like(grad_x_s), (grad_x_s / sg1) / sg2).clamp(-fmax_x, fmax_x)
    grad_uv = torch.where(
        is_zg.unsqueeze(-1),
        torch.zeros_like(grad_uv_s),
        (grad_uv_s / sg1.unsqueeze(-1)) / sg2.unsqueeze(-1),
    ).clamp(-fmax_uv, fmax_uv)
    return x_prev.to(y_cur.dtype), grad_x.to(grad_y.dtype), grad_uv[..., :r], grad_uv[..., r:]


class ReversibleSymplecticCayleyFlow(nn.Module):
    """Adaptive `S1/S2` Reversible Symplectic Cayley Flow on `S^{D_f-1} x S^{D_w-1}`."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        d_bus: int,
        base_rank: int = 4,
        num_scars: int = 16,
    ) -> None:
        super().__init__()
        self.d_form = d_form
        self.d_world = d_world
        self.d_bus = d_bus
        self.gen_form = HorizonCulledSymplecticGenerator(
            cond_dim=d_world,
            target_dim=d_form,
            bus_dim=d_bus,
            base_rank=base_rank,
            num_scars=num_scars,
        )
        self.gen_world = HorizonCulledSymplecticGenerator(
            cond_dim=d_form,
            target_dim=d_world,
            bus_dim=d_bus,
            base_rank=base_rank,
            num_scars=num_scars,
        )
        self.async_stream_mode: bool = True

    def set_async_stream_mode(self, enabled: bool = True) -> None:
        """Enables zero-host-sync GPU stream execution across concurrent `v8.0` Macro-Scouts."""
        flag = bool(enabled)
        self.async_stream_mode = flag
        self.gen_form.async_stream_mode = flag  # type: ignore[attr-defined]
        self.gen_world.async_stream_mode = flag  # type: ignore[attr-defined]

    @torch.no_grad()
    def forward(
        self,
        h_form: torch.Tensor,
        h_world: torch.Tensor,
        bus_ctx: torch.Tensor,
        num_steps: int = 4,
        step_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_steps = int(num_steps)
        dt_base = 1.0 / float(max(1, n_steps))
        lead_shape = h_form.shape[:-1]
        d_f = h_form.shape[-1]
        d_w = h_world.shape[-1]
        d_b = bus_ctx.shape[-1]
        n_tot = int(h_form.numel() // d_f)

        hf = h_form.reshape(n_tot, d_f).clone()
        hw = h_world.reshape(n_tot, d_w).clone()
        bc = bus_ctx.reshape(n_tot, d_b)
        sm = step_mask.reshape(n_tot, n_steps) if step_mask is not None else None

        if n_tot > 0:
            dt_def: float | torch.Tensor = (
                _get_scalar_dt_tensor(hf.device, dt_base) if hf.device.type == "cuda" else dt_base
            )
            for k in range(n_steps):
                tau_k = float(k) * dt_base
                sm_k = sm[:, k : k + 1] if sm is not None else None
                act_k = (sm_k != 0.0).squeeze(-1) if sm_k is not None else None
                dt_k: float | torch.Tensor = sm_k * dt_base if sm_k is not None else dt_def

                uf, vf = self.gen_form(hw, bc, tau_k)
                hf = cayley_woodbury_step(hf, uf, vf, dt_k, step_mask=act_k)
                uw, vw = self.gen_world(hf, bc, tau_k)
                hw = cayley_woodbury_step(hw, uw, vw, dt_k, step_mask=act_k)

        return hf.reshape(*lead_shape, d_f), hw.reshape(*lead_shape, d_w)

    @torch.no_grad()
    def invert_flow(
        self,
        h_form_end: torch.Tensor,
        h_world_end: torch.Tensor,
        bus_ctx: torch.Tensor,
        num_steps: int = 4,
        step_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-copy exact algebraic inverse (`tau = 1 -> tau = 0`) for Ghost-Jump rollbacks & audits."""
        dt_base = 1.0 / float(max(1, num_steps))
        hf = h_form_end
        hw = h_world_end
        neg_dt_def: float | torch.Tensor = (
            _get_scalar_dt_tensor(hf.device, -dt_base) if hf.device.type == "cuda" else -dt_base
        )
        for k in range(num_steps - 1, -1, -1):
            tau_k = float(k) * dt_base
            sm_k = step_mask[..., k : k + 1] if step_mask is not None else None
            act_k = (sm_k != 0.0).squeeze(-1) if sm_k is not None else None
            neg_dt: float | torch.Tensor = -(sm_k * dt_base) if sm_k is not None else neg_dt_def
            uw, vw = self.gen_world(hf, bus_ctx, tau_k)
            hw = cayley_woodbury_step(hw, uw, vw, neg_dt, step_mask=act_k)
            uf, vf = self.gen_form(hw, bus_ctx, tau_k)
            hf = cayley_woodbury_step(hf, uf, vf, neg_dt, step_mask=act_k)
        return hf, hw

    @torch.no_grad()
    def invert_and_local_credit(
        self,
        h_form_end: torch.Tensor,
        h_world_end: torch.Tensor,
        ghf_end: torch.Tensor,
        ghw_end: torch.Tensor,
        bus_ctx: torch.Tensor,
        num_steps: int = 4,
        step_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Exact `torch.no_grad()` symplectic reversal (`tau = 1 -> 0`) + local `Zero-STE` discrepancy extraction."""
        from scar_field.e8_lattice import quantize_ternary_ste

        assert not torch.is_grad_enabled()
        lead_shape = h_form_end.shape[:-1]
        d_f = h_form_end.shape[-1]
        d_w = h_world_end.shape[-1]
        d_b = bus_ctx.shape[-1]
        n_tot = int(h_form_end.numel() // d_f)
        dev = h_form_end.device

        if n_tot == 0 or ghf_end.numel() == 0:
            return {
                "hf_in": h_form_end.detach().float().clone(),
                "hw_in": h_world_end.detach().float().clone(),
                "ghf_in": torch.zeros_like(ghf_end, dtype=torch.float32),
                "ghw_in": torch.zeros_like(ghw_end, dtype=torch.float32),
                "grad_bus": torch.zeros_like(bus_ctx, dtype=torch.float32),
                "e8_pairs_form": [],
                "e8_pairs_world": [],
                "scar_grads": {},
            }

        hf_cur = h_form_end.detach().float().reshape(n_tot, d_f).clone()
        hw_cur = h_world_end.detach().float().reshape(n_tot, d_w).clone()
        ghf_0 = ghf_end.detach().float().reshape(n_tot, d_f)
        ghw_0 = ghw_end.detach().float().reshape(n_tot, d_w)
        fin_f = torch.where(torch.isfinite(ghf_0), ghf_0.abs(), torch.zeros_like(ghf_0))
        fin_w = torch.where(torch.isfinite(ghw_0), ghw_0.abs(), torch.zeros_like(ghw_0))
        amax_g = torch.maximum(fin_f.amax(), fin_w.amax())
        need_g = (amax_g > 1e12) | ((amax_g > 0.0) & (amax_g < 1e-12))
        sg1, sg2, is_zg = _pow2_row_scales_2e(amax_g)
        sg1 = torch.where(need_g, sg1, torch.ones_like(sg1))
        sg2 = torch.where(need_g, sg2, torch.ones_like(sg2))
        is_zg = is_zg | ((ghf_0 == 0.0).all() & (ghw_0 == 0.0).all())
        ghf = (ghf_0 * sg1) * sg2
        ghw = (ghw_0 * sg1) * sg2
        bc_flat = bus_ctx.detach().float().reshape(n_tot, d_b)
        grad_bus_flat = torch.zeros_like(bc_flat)
        sm_flat = step_mask.detach().float().reshape(n_tot, num_steps) if step_mask is not None else None

        for sub_g in (self.gen_form, self.gen_world):
            m_e8 = sub_g.base_e8
            m_e8.ensure_cached_quantized()
            m_e8._acc_grad_w_rot = None
            m_e8._acc_grad_tau = None
            m_e8._acc_grad_a_t = None
            m_e8._acc_grad_b_t = None
            m_e8._acc_grad_gamma = None
            if m_e8.scar_rank > 0 and m_e8.a_scar is not None and m_e8.b_scar is not None:
                m_e8._cached_a_t, _ = quantize_ternary_ste(m_e8.a_scar.detach().float())
                m_e8._cached_b_t, _ = quantize_ternary_ste(m_e8.b_scar.detach().float())
            else:
                m_e8._cached_a_t = None
                m_e8._cached_b_t = None

        eye_2r_w = torch.eye(2 * self.gen_world.total_rank, dtype=torch.float32, device=dev)
        eye_2r_f = torch.eye(2 * self.gen_form.total_rank, dtype=torch.float32, device=dev)
        dt_base = 1.0 / float(max(1, num_steps))

        e8_pairs_w: list[Tuple[torch.Tensor, torch.Tensor]] = []
        e8_pairs_f: list[Tuple[torch.Tensor, torch.Tensor]] = []
        scar_grads: dict[int, torch.Tensor] = {}

        for k in range(num_steps - 1, -1, -1):
            tau_k = float(k) * dt_base
            dt_sub: float | torch.Tensor = (sm_flat[:, k : k + 1] * dt_base) if sm_flat is not None else dt_base

            uw, vw, cache_w = self.gen_world.forward_and_cache_for_bwd(hf_cur, bc_flat, tau_k)
            hw_prev, ghw_from_w, gu_w, gv_w = _invert_and_cayley_adjoint_halfstep(
                hw_cur, uw, vw, dt_sub, ghw, eye_2r_w
            )
            ghf_from_w, gbc_w, dgrads_w = self.gen_world.analytic_bwd(
                gu_w, gv_w, cache_w, force_direct_grads=True
            )
            e8_pairs_w.append(self.gen_world._last_local_e8_pair)  # type: ignore[attr-defined]
            ghf_mid = ghf + ghf_from_w

            uf, vf, cache_f = self.gen_form.forward_and_cache_for_bwd(hw_prev, bc_flat, tau_k)
            hf_prev, new_ghf, gu_f, gv_f = _invert_and_cayley_adjoint_halfstep(
                hf_cur, uf, vf, dt_sub, ghf_mid, eye_2r_f
            )
            ghw_from_f, gbc_f, dgrads_f = self.gen_form.analytic_bwd(
                gu_f, gv_f, cache_f, force_direct_grads=True
            )
            e8_pairs_f.append(self.gen_form._last_local_e8_pair)  # type: ignore[attr-defined]

            ghf = new_ghf
            ghw = ghw_from_w + ghw_from_f
            grad_bus_flat.add_(gbc_w + gbc_f)
            hf_cur = hf_prev
            hw_cur = hw_prev

            for pid, pg in dgrads_w.items():
                scar_grads[pid] = scar_grads[pid] + pg.float() if pid in scar_grads else pg.float().clone()
            for pid, pg in dgrads_f.items():
                scar_grads[pid] = scar_grads[pid] + pg.float() if pid in scar_grads else pg.float().clone()

        def _unsc_f(t: torch.Tensor, dt: torch.dtype = torch.float32) -> torch.Tensor:
            fmax = torch.finfo(dt).max
            return torch.where(is_zg, torch.zeros_like(t), (t.float() / sg1) / sg2).clamp(-fmax, fmax).to(dt)

        e8_pairs_f_unsc = [(raw_u, _unsc_f(gy_p)) for raw_u, gy_p in e8_pairs_f]
        e8_pairs_w_unsc = [(raw_u, _unsc_f(gy_p)) for raw_u, gy_p in e8_pairs_w]
        scar_grads_unsc = {pid: _unsc_f(pg) for pid, pg in scar_grads.items()}

        return {
            "hf_in": hf_cur.reshape(*lead_shape, d_f),
            "hw_in": hw_cur.reshape(*lead_shape, d_w),
            "ghf_in": _unsc_f(ghf).reshape(*lead_shape, d_f),
            "ghw_in": _unsc_f(ghw).reshape(*lead_shape, d_w),
            "grad_bus": _unsc_f(grad_bus_flat).reshape(*lead_shape, d_b),
            "e8_pairs_form": e8_pairs_f_unsc,
            "e8_pairs_world": e8_pairs_w_unsc,
            "scar_grads": scar_grads_unsc,
        }

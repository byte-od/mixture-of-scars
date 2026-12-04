"""Gosset E8 Root-Lattice Substrate (`1.000 bpw`) + Multiplierless Ternary Atomic Scars.

Zero-Legacy Mathematical Primitives for `ScarField v7.0`:
  1. `build_canonical_e8_lut256`: Exact 256-entry 8D codebook (`4 KB` FP16 L1 table):
       - Entry `0x00`: Exact physical vacuum `(0, 0, 0, 0, 0, 0, 0, 0)`.
       - Entries `1..240`: All 240 minimal roots of the Gosset `E_8` lattice (112 integer `D_8`
         roots `{0, ±2}^8` + 128 even-parity spinor roots `{±1}^8`), achieving Viazovska's
         Fields-Medal optimal 8D sphere packing at radius `sqrt(8)` (100% multiplierless!).
       - Entries `241..255`: 15 orthonormal Walsh-Hadamard `H_8` high-energy shell vectors
         capturing tail blocks without channel equilibration `d_eq` or per-block scale tables.
  2. `fwht64_rademacher`: Parameter-free, multiplierless 64-point Fast Walsh-Hadamard rotation
     guaranteeing Kashin concentration on `S^{I-1}` even for 1-hot axis-aligned features.
  3. `E8SphericalLinear` & `PackedE8TernaryMatrix`: `1.000 bit/weight` (`0.125 B/weight`)
     shared substrate + `{-1, 0, +1}` ternary atomic residual scars with closed-form `SVD/RRR`
     scar healing and exact `0.000000` PTQ export shock (zero `torch.nn.Linear` anywhere).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from scar_codec.core import _mps_safe_qr, _mps_safe_solve_spd_or_linear, _mps_safe_svd
from scar_codec.nd_e8 import build_canonical_e8_lut256_np
from scar_codec.numpy_engine import e8_spherical_ternary_gemm_np, get_compiled_c_lib
from scar_field.metal_kernels import (
    _MSL_FLOAT_DTYPES,
    _MSL_SUPPORTED,
    msl_conway_sloane_e8_encode,
    msl_e8_fwht64_ternary_vernier_bwd_x,
    msl_e8_fwht64_ternary_vernier_fwd,
    msl_fwht64_rademacher,
    msl_pow2_exp_f32,
    msl_pow2_row_scales_2e,
    msl_project_rows_to_unit_sphere,
    msl_quantize_ternary_pure,
    msl_rational_c1_ternary_pullback,
    msl_riemannian_exp_retract_2d,
    msl_scale_by_pow2,
    msl_scale_rows_2e,
    msl_unit_rows_bwd_2e,
    msl_unscale_2e_pair,
)
import scar_field.triton_kernels as _triton_mod
from scar_field.triton_kernels import conway_sloane_e8_cuda_fast


def rademacher_signs_det(dim: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Deterministic golden-ratio hash Rademacher signs `{-1.0, +1.0}` of length `dim`."""
    idx = torch.arange(dim, device=device, dtype=torch.int64)
    h = (idx * 2654435761) & 0xFFFFFFFF
    h = (((h >> 16) ^ h) * 0x45D9F3B) & 0xFFFFFFFF
    return torch.where((h & 1) == 0, 1.0, -1.0)


_HADAMARD64_CACHE: dict[Tuple[str, Optional[int], torch.dtype], torch.Tensor] = {}


def _get_hadamard64(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device.type, device.index, dtype)
    mat = _HADAMARD64_CACHE.get(key)
    if mat is None:
        h = torch.ones((1, 1), dtype=torch.float32, device=device)
        for _ in range(6):
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        mat = (h * 0.125).to(dtype=dtype).contiguous()
        _HADAMARD64_CACHE[key] = mat
    return mat


def fwht64_rademacher(x: torch.Tensor, signs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Multiplierless orthonormal 64-point Fast Walsh-Hadamard Transform (1 fused GEMM, zero `d_eq`)."""
    orig_shape = x.shape
    if orig_shape[-1] % 64 != 0:
        raise ValueError(f"Last dimension ({orig_shape[-1]}) must be divisible by 64")
    if x.numel() == 0:
        return x.clone()
    if x.device.type == "mps":
        if _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES:
            return msl_fwht64_rademacher(x, inverse=inverse)
    y = x if inverse else (x * signs)
    h64 = _get_hadamard64(y.device, y.dtype)
    out = torch.matmul(y.reshape(-1, 64), h64).reshape(orig_shape)
    return (out * signs) if inverse else out


def _hadamard8_matrix() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(3):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h / math.sqrt(8.0)


@torch.no_grad()
def build_canonical_e8_lut256(device: torch.device | str = "cpu") -> torch.Tensor:
    """Builds the exact `[256, 8]` `E8 + Vacuum + Outer Hadamard Shell` codebook via pure tensor ops.

    Shared single source of truth (`0.0` drift) with `scar_codec.build_canonical_e8_lut256_np`:
      - `0`: `(0, 0, 0, 0, 0, 0, 0, 0)` exact physical vacuum (`0x00`).
      - `1..112`: `D_8` roots `(±2, ±2, 0, 0, 0, 0, 0, 0)` (`||u||_2^2 = 8.0`, integer coords!).
      - `113..240`: Spinor roots `(±1, ..., ±1)` with even minus count (`||u||_2^2 = 8.0`, bipolar!).
      - `241..255`: 15 orthonormal `H_8` outer-shell vectors at `||u||_2^2 = 18.0` (`r = 3*sqrt(2)`).
    """
    dev = torch.device(device)
    vac = torch.zeros((1, 8), dtype=torch.float32, device=dev)
    ij = torch.triu_indices(8, 8, offset=1, device=dev)
    bits2 = torch.arange(4, device=dev, dtype=torch.int64)
    si = torch.where((bits2 & 2) == 0, -2.0, 2.0)
    sj = torch.where((bits2 & 1) == 0, -2.0, 2.0)
    d8_rows = torch.zeros((28, 4, 8), dtype=torch.float32, device=dev)
    p_ar = torch.arange(28, device=dev, dtype=torch.int64).unsqueeze(1)
    d8_rows[p_ar, bits2.unsqueeze(0), ij[0].unsqueeze(1)] = si.unsqueeze(0)
    d8_rows[p_ar, bits2.unsqueeze(0), ij[1].unsqueeze(1)] = sj.unsqueeze(0)
    d8_rows = d8_rows.reshape(112, 8)
    k128 = torch.arange(128, device=dev, dtype=torch.int64)
    top7 = (k128.unsqueeze(1) >> torch.arange(6, -1, -1, device=dev, dtype=torch.int64)) & 1
    b7 = top7.sum(dim=1, keepdim=True) & 1
    all8 = torch.cat((top7, b7), dim=1)
    spinors = torch.where(all8 == 0, -1.0, 1.0)
    h = torch.ones((1, 1), dtype=torch.float32, device=dev)
    for _ in range(3):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h8 = (h / math.sqrt(8.0)) * math.sqrt(18.0)
    h_tail = torch.stack((h8[1:], -h8[1:]), dim=1).reshape(14, 8)
    h_rows = torch.cat((h8[:1], h_tail), dim=0)
    return torch.cat((vac, d8_rows, spinors, h_rows), dim=0).contiguous()


def _pow2_row_scales_2e(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sterbenz-Dekker two-step exact power-of-2 row scale factors `(s1, s2, is_zero)` for `amax >= 0`.

    Splits `e_shift` into `e1, e2` (`[-64, 74]` for float32) using IEEE-754 exponent bitcast on float32
    (zero `aten::frexp` dependency so CPU, CUDA, and MPS execute natively with 0-ULP exact powers of 2
    and without MPS `ldexp(-126)==0` / `ldexp(subnormal, 132)==NaN`). Uses `frexp`+`ldexp` on float64.
    """
    if amax.device.type == "mps":
        if _MSL_SUPPORTED and amax.dtype in _MSL_FLOAT_DTYPES:
            return msl_pow2_row_scales_2e(amax)
    with torch.no_grad():
        is_zero = amax == 0.0
        if amax.dtype == torch.float32:
            is_sub = (amax > 0.0) & (amax < 1.17549435e-38)
            boost = torch.where(is_sub, 18446744073709551616.0, 1.0)
            amax_n = (amax * boost).contiguous()
            exp_bits = (amax_n.view(torch.int32) >> 23) & 0xFF
            valid = (amax_n > 0.0) & (exp_bits > 0) & (exp_bits < 255)
            e_shift = torch.where(valid, 127 - exp_bits + torch.where(is_sub, 64, 0), 0)
            e1 = torch.div(e_shift, 2, rounding_mode="floor")
            e2 = e_shift - e1
            s1 = ((127 + e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
            s2 = ((127 + e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        else:
            _, exp_p = torch.frexp(amax)
            tot_exp = -exp_p
            e1 = torch.div(tot_exp, 2, rounding_mode="floor")
            e2 = tot_exp - e1
            ones = torch.ones_like(amax)
            s1 = torch.ldexp(ones, e1)
            s2 = torch.ldexp(ones, e2)
    return s1, s2, is_zero


def _pow2_exp_f32(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns `(e_val: int32, is_zero: bool)` such that `amax ~ [1, 2) * 2^e_val` without MPS `frexp`/`ldexp`."""
    if amax.device.type == "mps":
        if _MSL_SUPPORTED and amax.dtype in _MSL_FLOAT_DTYPES:
            return msl_pow2_exp_f32(amax)
    with torch.no_grad():
        is_zero = amax == 0.0
        is_sub = (amax > 0.0) & (amax < 1.17549435e-38)
        boost = torch.where(is_sub, 18446744073709551616.0, 1.0)
        amax_n = (amax * boost).contiguous()
        exp_bits = (amax_n.view(torch.int32) >> 23) & 0xFF
        valid = (amax_n > 0.0) & (exp_bits > 0) & (exp_bits < 255)
        e_val = torch.where(valid, exp_bits - 127 - torch.where(is_sub, 64, 0), 0).to(torch.int32)
    return e_val, is_zero


def _scale_by_pow2_2step(x: torch.Tensor, shift_exp: torch.Tensor) -> torch.Tensor:
    """Scales `x` by `2^{shift_exp}` via two exact normal float32 powers of 2 (`0.0` if `shift_exp < -250`)."""
    if x.device.type == "mps":
        if _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES:
            return msl_scale_by_pow2(x, shift_exp, min_exp=-250, max_exp=250)
    with torch.no_grad():
        too_small = shift_exp < -250
        sc_exp = shift_exp.clamp(-250, 250)
        e1 = torch.div(sc_exp, 2, rounding_mode="floor")
        e2 = sc_exp - e1
        s1 = ((127 + e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        s2 = ((127 + e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    out = (x * s1) * s2
    return torch.where(too_small & torch.isfinite(x), torch.zeros_like(out), out)


def _scale_by_pow2_3step(x: torch.Tensor, shift_exp: torch.Tensor) -> torch.Tensor:
    """Scales `x` by `2^{shift_exp}` via three normal float32 powers of 2 (covers `[-375, +375]`)."""
    if x.device.type == "mps":
        if _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES:
            return msl_scale_by_pow2(x, shift_exp, min_exp=-375, max_exp=375)
    with torch.no_grad():
        too_small = shift_exp < -375
        sc_exp = shift_exp.clamp(-375, 375)
        e1 = torch.div(sc_exp, 3, rounding_mode="floor")
        rem = sc_exp - e1
        e2 = torch.div(rem, 2, rounding_mode="floor")
        e3 = rem - e2
        s1 = ((127 + e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        s2 = ((127 + e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        s3 = ((127 + e3).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    out = ((x * s1) * s2) * s3
    return torch.where(too_small & torch.isfinite(x), torch.zeros_like(out), out)


def _scale_rows_2e(x_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalizes each row of `x_2d` by a power of 2: `x_2d == x_s * 2^{e_x}`."""
    if x_2d.device.type == "mps":
        if _MSL_SUPPORTED and x_2d.dtype in _MSL_FLOAT_DTYPES:
            return msl_scale_rows_2e(x_2d)
    with torch.no_grad():
        is_all_zero = (x_2d == 0.0).all(dim=-1, keepdim=True)
        fin_abs = torch.where(torch.isfinite(x_2d), x_2d.abs(), torch.zeros_like(x_2d))
        amax = fin_abs.amax(dim=-1, keepdim=True)
        e_x, _ = _pow2_exp_f32(amax)
    x_s = _scale_by_pow2_2step(x_2d, -e_x)
    return x_s, e_x, is_all_zero


def _scale_global_2e(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalizes tensor `t` by a single global power of 2: `t == t_s * 2^{e_t}`."""
    with torch.no_grad():
        is_zero = (t == 0.0).all()
        amax = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).abs().amax() if t.numel() > 0 else t.new_zeros(())
        e_t, _ = _pow2_exp_f32(amax)
    t_s = _scale_by_pow2_2step(t, -e_t)
    return t_s, e_t, is_zero


def _combine_row_dots_2e(
    dots_s: torch.Tensor, e_row: torch.Tensor, iz_row: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sums per-row scaled dot products `dots_s[n] * 2^{e_row[n]}` without overflow or `0 * inf`."""
    with torch.no_grad():
        if dots_s.numel() == 0:
            return dots_s.new_zeros(()), e_row.new_zeros((), dtype=torch.int32)
        valid = ~iz_row
        has_valid = valid.any()
        e_min = e_row.min() - 1
        e_max = torch.where(has_valid, torch.where(valid, e_row, e_min).max(), e_row.new_zeros(()))
        d_e = torch.where(valid, e_row - e_max, e_row.new_zeros(()))
    aligned = torch.where(valid, _scale_by_pow2_3step(dots_s, d_e), torch.zeros_like(dots_s))
    sum_s = torch.where(has_valid, aligned.sum(), dots_s.new_zeros(()))
    return sum_s, e_max


def _align_outer_pair_2e(
    a_s: torch.Tensor,
    e_a: torch.Tensor,
    iz_a: torch.Tensor,
    b_s: torch.Tensor,
    e_b: torch.Tensor,
    iz_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aligns row-scaled `(a_s, b_s)` to a shared max exponent `e_max` for outer-product GEMM `a^T @ b`."""
    with torch.no_grad():
        if a_s.shape[0] == 0:
            z0 = e_a.new_zeros((), dtype=torch.int32)
            return torch.zeros_like(a_s), torch.zeros_like(b_s), z0, torch.zeros((), dtype=torch.bool, device=a_s.device)
        valid = (~iz_a) & (~iz_b)
        has_valid = valid.any()
        e_prod = e_a + e_b
        e_min = e_prod.min() - 1
        e_max = torch.where(has_valid, torch.where(valid, e_prod, e_min).max(), e_prod.new_zeros(()))
        d_e = torch.where(valid, e_prod - e_max, e_prod.new_zeros(()))
        d1 = torch.div(d_e, 2, rounding_mode="floor")
        d2 = d_e - d1
    a_out = torch.where(valid, _scale_by_pow2_2step(a_s, d1), torch.zeros_like(a_s))
    b_out = torch.where(valid, _scale_by_pow2_2step(b_s, d2), torch.zeros_like(b_s))
    return a_out, b_out, e_max, has_valid


def _accumulate_scaled_2e(
    acc: torch.Tensor, acc_exp: torch.Tensor, delta: torch.Tensor, delta_exp: torch.Tensor
) -> None:
    """In-place exponent-tracked accumulation `acc * 2^{acc_exp} += delta * 2^{delta_exp}` (0 host syncs)."""
    with torch.no_grad():
        if acc.numel() == 0 or delta.numel() == 0:
            return
        is_za = (acc == 0.0).all()
        is_zd = (delta == 0.0).all()
        fin_a = torch.where(torch.isfinite(acc), acc.abs(), torch.zeros_like(acc))
        e_a_loc, _ = _pow2_exp_f32(fin_a.amax())
        e_a_tot = e_a_loc + acc_exp
        fin_d = torch.where(torch.isfinite(delta), delta.abs(), torch.zeros_like(delta))
        e_d_loc, _ = _pow2_exp_f32(fin_d.amax())
        e_d_tot = e_d_loc + delta_exp
        e_target = torch.where(
            is_zd,
            torch.where(is_za, torch.zeros_like(e_a_tot), e_a_tot),
            torch.where(is_za, e_d_tot, torch.maximum(e_a_tot, e_d_tot)),
        )
        in_norm = (e_target >= -50) & (e_target <= 50)
        e_new = torch.where(in_norm, torch.zeros_like(e_target), e_target)
        acc_scaled = torch.where(is_za, torch.zeros_like(acc), _scale_by_pow2_2step(acc, acc_exp - e_new))
        del_scaled = torch.where(is_zd, torch.zeros_like(delta), _scale_by_pow2_2step(delta, delta_exp - e_new))
        acc.copy_(acc_scaled + del_scaled)
        acc_exp.copy_(e_new)


def _unscale_2e_pair(
    val: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    sg1: torch.Tensor,
    sg2: torch.Tensor,
) -> torch.Tensor:
    """Applies `(s1 * s2) / (sg1 * sg2)` to `val` without premature overflow, MPS FTZ underflow, or `0 * inf`."""
    if val.device.type == "mps":
        if _MSL_SUPPORTED and val.dtype in _MSL_FLOAT_DTYPES and s1.dtype in _MSL_FLOAT_DTYPES:
            return msl_unscale_2e_pair(val, s1, s2, sg1, sg2)
    same_side = (s1 >= 1.0) == (sg1 >= 1.0)
    r1 = torch.where(same_side, s1 / sg1, torch.ones_like(s1))
    r2 = torch.where(same_side, s2 / sg2, torch.ones_like(s2))
    out_same = (val * r1) * r2
    out_opp = (((val * s1) / sg1) * s2) / sg2
    return torch.where(same_side, out_same, out_opp)


def _riemannian_sphere_tangent_pullback_2e(
    g_wu: torch.Tensor, w: torch.Tensor, eps: float = 1e-8, g_exp: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Computes `((g_wu - <g_wu, u> u) / ||w||_2)` with Sterbenz-Dekker 2^E scaling (exact degree -1)."""
    if w.numel() == 0:
        return torch.zeros_like(w)
    if (
        (w.device.type == "mps" and _MSL_SUPPORTED)
        or (w.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False))
    ) and w.dtype in _MSL_FLOAT_DTYPES:
        res_bwd = msl_unit_rows_bwd_2e(w, g_wu, eps=eps, g_exp=g_exp, sanitize_nonfinite=False)
        if res_bwd is not None:
            return res_bwd
    work_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    wf = w.detach().to(work_dtype)
    gf = g_wu.detach().to(work_dtype)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_2e(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True)
    nrm_safe = torch.where(is_zero, ws.new_full(nrm_s.shape, eps), nrm_s)
    wu = ws / nrm_safe
    if g_exp is None:
        amax_g = gf.abs().amax(dim=-1, keepdim=True)
        sg1, sg2, is_zero_g = _pow2_row_scales_2e(amax_g)
        gf_s = (gf * sg1) * sg2
        tang_s = gf_s - (gf_s * wu).sum(dim=-1, keepdim=True) * wu
        out = _unscale_2e_pair(tang_s / nrm_safe, s1, s2, sg1, sg2)
    else:
        fin_gf = torch.where(torch.isfinite(gf), gf.abs(), torch.zeros_like(gf))
        amax_g = fin_gf.amax(dim=-1, keepdim=True)
        is_zero_g = (gf == 0.0).all(dim=-1, keepdim=True)
        if work_dtype == torch.float32:
            e_w, _ = _pow2_exp_f32(amax)
            e_g_loc, _ = _pow2_exp_f32(amax_g)
            gf_s = _scale_by_pow2_2step(gf, -e_g_loc)
            tang_s = gf_s - (gf_s * wu).sum(dim=-1, keepdim=True) * wu
            ge_t = g_exp.to(dtype=torch.int32, device=gf.device)
            if 0 < ge_t.ndim < w.ndim and ge_t.shape == w.shape[:-1]:
                ge_t = ge_t.unsqueeze(-1)
            shift = e_g_loc + ge_t - e_w
            out = _scale_by_pow2_3step(tang_s / nrm_safe, shift)
        else:
            sg1, sg2, _ = _pow2_row_scales_2e(amax_g)
            gf_s = (gf * sg1) * sg2
            tang_s = gf_s - (gf_s * wu).sum(dim=-1, keepdim=True) * wu
            ge_i64 = g_exp.to(dtype=torch.int64, device=gf.device)
            if 0 < ge_i64.ndim < w.ndim and ge_i64.shape == w.shape[:-1]:
                ge_i64 = ge_i64.unsqueeze(-1)
            out = torch.ldexp(
                _unscale_2e_pair(tang_s / nrm_safe, s1, s2, sg1, sg2),
                ge_i64,
            )
    out = torch.where(is_zero | is_zero_g, torch.zeros_like(out), out)
    fmax = torch.finfo(w.dtype).max
    return out.clamp(-fmax, fmax).to(w.dtype)


def project_rows_to_unit_sphere(w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Projects every row of `w` onto the unit hypersphere `S^{I-1}` (`||w_o||_2 == 1`)."""
    if w.numel() == 0:
        return w.clone()
    if (
        ((w.device.type == "mps" and _MSL_SUPPORTED) or (w.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False)))
        and w.dtype in _MSL_FLOAT_DTYPES
        and not w.requires_grad
    ):
        res_proj = msl_project_rows_to_unit_sphere(w, eps=eps)
        if res_proj is not None:
            return res_proj
    work_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    wf = w.to(work_dtype)
    amax = wf.detach().abs().amax(dim=-1, keepdim=True)
    s1, s2, _ = _pow2_row_scales_2e(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True).clamp(min=eps)
    return (ws / nrm_s).to(w.dtype)


def riemannian_log_chord_2d(w0: torch.Tensor, wm: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exact row-wise Riemannian logarithm `Log_{u_0}(u_m) in T_{u_0} S^{I-1}` (`<delta, u_0> == 0`)."""
    if w0.numel() == 0:
        return torch.zeros_like(w0, dtype=torch.float32)
    u0 = project_rows_to_unit_sphere(w0.float(), eps=eps)
    um = project_rows_to_unit_sphere(wm.float(), eps=eps)
    cos_t = (um * u0).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    v_perp = um - cos_t * u0
    v_perp = v_perp - (v_perp * u0).sum(dim=-1, keepdim=True) * u0
    sin_t = torch.linalg.vector_norm(v_perp, ord=2, dim=-1, keepdim=True)
    theta = torch.atan2(sin_t, cos_t)
    scale = torch.where(sin_t > 1e-4, theta / sin_t.clamp(min=1e-12), 1.0 + (theta * theta) / 6.0)
    return v_perp * scale


def riemannian_exp_retract_2d(w0: torch.Tensor, delta: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exact row-wise Riemannian exponential map `Exp_{u_0}(delta)` onto `S^{I-1}` (`||w_new||_2 == 1`)."""
    if w0.numel() == 0:
        return w0.clone()
    if (
        (w0.device.type == "mps" and _MSL_SUPPORTED)
        or (w0.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False))
    ) and w0.dtype in _MSL_FLOAT_DTYPES:
        res_exp = msl_riemannian_exp_retract_2d(w0, delta, dt=1.0, eps=eps)
        if res_exp is not None:
            return res_exp
    u0 = project_rows_to_unit_sphere(w0.float(), eps=eps)
    df = delta.float()
    s1_d, s2_d, is_zd = _pow2_row_scales_2e(df.detach().abs().amax(dim=-1, keepdim=True))
    df_s = (df * s1_d) * s2_d
    d_tan_s = df_s - (df_s * u0).sum(dim=-1, keepdim=True) * u0
    s1_t, s2_t, is_zt = _pow2_row_scales_2e(d_tan_s.detach().abs().amax(dim=-1, keepdim=True))
    d_s = (d_tan_s * s1_t) * s2_t
    theta_ss = torch.linalg.vector_norm(d_s, ord=2, dim=-1, keepdim=True)
    is_z = is_zd | is_zt | (theta_ss == 0.0)
    theta_1 = torch.where(is_z, torch.zeros_like(theta_ss), (theta_ss / s1_t) / s2_t)
    theta_raw = torch.where(is_z, torch.zeros_like(theta_1), (theta_1 / s1_d) / s2_d)
    over_theta = (~is_z) & (torch.isinf(theta_raw) | (theta_raw > 1e30))
    theta_trig = torch.where(over_theta, theta_1, theta_raw)
    theta_ss_safe = torch.where(is_z, torch.ones_like(theta_ss), theta_ss)
    d_unit = torch.where(is_z, torch.zeros_like(d_s), d_s / theta_ss_safe)
    small = (~over_theta) & (theta_raw <= 1e-4)
    d_tan_small = torch.where(small, (d_tan_s / s1_d) / s2_d, torch.zeros_like(d_tan_s))
    w_small = torch.cos(theta_trig) * u0 + (1.0 - (theta_trig * theta_trig) / 6.0) * d_tan_small
    w_large = torch.cos(theta_trig) * u0 + torch.sin(theta_trig) * d_unit
    w_exp = torch.where(small, w_small, w_large)
    return project_rows_to_unit_sphere(w_exp, eps=eps).to(w0.dtype)


_GF8_BENT_SIGNS_CPU: Optional[torch.Tensor] = None
_GF8_BENT_MUB_CACHE: dict[Tuple[str, Optional[int]], torch.Tensor] = {}
_HARMONIC_FRAME_CACHE: dict[Tuple[int, int, int, str, Optional[int], torch.dtype], torch.Tensor] = {}


def _gf8_mul_tensor(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    p = torch.zeros_like(a)
    aa = a & 7
    bb = b & 7
    for _ in range(3):
        p = torch.where((bb & 1) != 0, p ^ aa, p)
        carry = (aa & 4) != 0
        aa = (aa << 1) & 7
        aa = torch.where(carry, aa ^ 0b011, aa)
        bb = bb >> 1
    return p


def _get_gf8_bent_mub_blocks64(device: torch.device | str = "cpu") -> torch.Tensor:
    """Returns `[9, 64, 64]` exact real Kerdock / Bent Mutually Unbiased Orthonormal Bases in `R^64`.

    Achieves the exact information-theoretic Welch lower bound:
      - `B_k @ B_k.T == I_64` (`0.0` intra-block off-diagonal cosine) for all `k = 0..8`,
      - `|<B_{k,i}, B_{l,j}>| == 1 / sqrt(64) == 0.125000` for ALL `k != l` and ALL `i, j`!
    """
    dev = torch.device(device)
    key = (dev.type, dev.index)
    cached = _GF8_BENT_MUB_CACHE.get(key)
    if cached is not None:
        return cached

    z = torch.arange(8, device=dev, dtype=torch.int64)
    z2 = _gf8_mul_tensor(z, z)
    z4 = _gf8_mul_tensor(z2, z2)
    tr = (z ^ z2 ^ z4) & 1

    h64 = _get_hadamard64(dev, torch.float32)  # exact H_64 / 8 on `dev`
    x = torch.arange(64, device=dev, dtype=torch.int64)
    uv = _gf8_mul_tensor(x & 7, (x >> 3) & 7)
    gam = torch.arange(8, device=dev, dtype=torch.int64).unsqueeze(1)
    prod = _gf8_mul_tensor(gam, uv.unsqueeze(0))
    signs = torch.where(tr[prod] != 0, -1.0, 1.0)
    eye64 = torch.eye(64, dtype=torch.float32, device=dev).unsqueeze(0)
    mub8 = h64.unsqueeze(0) * signs.unsqueeze(1)
    res = torch.cat((eye64, mub8), dim=0).contiguous()  # [9, 64, 64]
    _GF8_BENT_MUB_CACHE[key] = res
    if dev.type == "cpu":
        global _GF8_BENT_SIGNS_CPU
        _GF8_BENT_SIGNS_CPU = res
    return res


@torch.no_grad()
def build_harmonic_unit_frame(
    rows: int,
    cols: int,
    phase_seed: Optional[int] = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Constructs `[rows, cols]` unit-norm Discrete Fresnel / Galois-Bent MUB Harmonic Frame on `S^{cols - 1}`.

    Strictly obeys Rule 5 (`Zero Gaussians from T = 0`): `0` calls to `torch.randn` or `normal_`.
    - When `rows <= cols`, rows are strictly orthonormal (`F @ F.T == I_rows`, `cos_offdiag == 0`).
    - When `rows > cols` and `cols % 64 == 0` (`rows <= 9 * cols`), constructs Galois-field `GF(8)`
      Bent / Kerdock Mutually Unbiased Orthonormal Bases rotated by a deterministic chirp matrix `R_seed`,
      yielding an exact Parseval tight frame (`||F^T F - (R/C) I|| == 0`) AND achieving the Welch coherence
      bound (`max_offdiag_cos == 0.125` in `64D`!).
    """
    dev = torch.device(device)
    if rows <= 0 or cols <= 0:
        return torch.zeros((max(0, rows), max(0, cols)), device=dev, dtype=dtype)

    if phase_seed is None:
        if generator is not None:
            s0 = int(generator.initial_seed())
            s_next = (s0 * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
            generator.manual_seed(s_next)
            seed_val = int(s_next % 1_000_002) + 1
        else:
            seed_val = ((int(rows) * 1_000_003 + int(cols) * 999_983 + 2026) % 1_000_003) + 1
    else:
        seed_val = int(phase_seed)

    use_cache = generator is None and (int(rows) * int(cols)) <= 262144
    cache_key = (int(rows), int(cols), seed_val, dev.type, dev.index, dtype)
    if use_cache:
        cached = _HARMONIC_FRAME_CACHE.get(cache_key)
        if cached is not None:
            return cached.clone()

    phi = (1.0 + math.sqrt(5.0)) * 0.5
    c_idx = torch.arange(cols, device=dev, dtype=torch.float32).unsqueeze(0)

    def _chirp_orthonormal_block(r_cnt: int, s: int, c_dim: int = cols) -> torch.Tensor:
        r_i = torch.arange(r_cnt, device=dev, dtype=torch.float32).unsqueeze(1)
        c_i = c_idx if c_dim == cols else torch.arange(c_dim, device=dev, dtype=torch.float32).unsqueeze(0)
        dn = float(max(2, c_dim))
        m_chirp = float((s * 7 + 1) % max(3, c_dim - 1)) + 0.3819660113 * float((s * 13 + 3) % 17 + 1)
        ang = (2.0 * math.pi / dn) * ((r_i + 0.5) * (c_i + 0.5) + m_chirp * ((c_i + 0.5) ** 2) / dn)
        ph = ((r_i + 1.0) * phi + float(s) * 0.7548776662) * (2.0 * math.pi)
        w = torch.cos(ang + ph) + torch.sin(ang - ph)
        if r_cnt == 1:
            return project_rows_to_unit_sphere(w).contiguous()
        if dev.type == "cpu":
            q, r_mat = torch.linalg.qr(w.T, mode="reduced")
        else:
            q, r_mat = _mps_safe_qr(w.T, mode="reduced")
        diag_s = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
        return (q * diag_s.unsqueeze(0)).T.contiguous()

    if rows <= cols:
        frame = _chirp_orthonormal_block(rows, seed_val)
    elif cols % 64 == 0:
        n_chunks = (rows + cols - 1) // cols
        mub64 = _get_gf8_bent_mub_blocks64(dev)  # [9, 64, 64]
        r_seed = _chirp_orthonormal_block(cols, seed_val)  # [cols, cols] orthogonal seed orientation
        k_mult = cols // 64
        q_mult = _chirp_orthonormal_block(k_mult, seed_val * 19 + 5, c_dim=k_mult) if k_mult > 1 else None
        chunks = []
        for k in range(n_chunks):
            take = min(cols, rows - k * cols)
            if k < 9:
                b64 = mub64[(k + (seed_val % 9)) % 9]  # [64, 64]
                blk_full = (torch.kron(q_mult, b64) if q_mult is not None else b64) @ r_seed
                chunks.append(blk_full[:take])
            else:
                chunks.append(_chirp_orthonormal_block(take, seed_val * 31 + k + 1))
        frame = torch.cat(chunks, dim=0)
    else:
        n_chunks = (rows + cols - 1) // cols
        chunks = [
            _chirp_orthonormal_block(min(cols, rows - k * cols), seed_val * 31 + k + 1)
            for k in range(n_chunks)
        ]
        frame = torch.cat(chunks, dim=0)

    out = project_rows_to_unit_sphere(frame).to(dtype=dtype)
    if use_cache:
        if len(_HARMONIC_FRAME_CACHE) >= 32:
            _HARMONIC_FRAME_CACHE.pop(next(iter(_HARMONIC_FRAME_CACHE)))
        _HARMONIC_FRAME_CACHE[cache_key] = out.detach().clone()
    return out


def svd_reduced_safe(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`full_matrices=False` SVD using Zero-Sync device-native `2^E`-scaled Jacobi SVD across all devices."""
    orig_dev = mat.device
    orig_dtype = mat.dtype
    if mat.numel() == 0:
        m, n = mat.shape[-2], mat.shape[-1]
        k = min(m, n)
        return (
            torch.zeros((*mat.shape[:-2], m, k), dtype=orig_dtype, device=orig_dev),
            torch.zeros((*mat.shape[:-2], k), dtype=orig_dtype, device=orig_dev),
            torch.zeros((*mat.shape[:-2], k, n), dtype=orig_dtype, device=orig_dev),
        )
    if orig_dev.type == "cpu":
        mat_c = torch.where(torch.isfinite(mat), mat, torch.zeros_like(mat))
        try:
            u_c, s_c, vh_c = torch.linalg.svd(mat_c, full_matrices=False)
            if torch.isfinite(u_c).all() and torch.isfinite(s_c).all() and torch.isfinite(vh_c).all():
                return u_c, s_c, vh_c
        except RuntimeError:
            pass
    mat_raw = mat.detach().float()
    mat_f = torch.where(torch.isfinite(mat_raw), mat_raw, torch.zeros_like(mat_raw))
    if mat_f.ndim == 2:
        u_m, s_m, vh_m = _mps_safe_svd(mat_f, full_matrices=False)
        return u_m.to(orig_dtype), s_m.to(orig_dtype), vh_m.to(orig_dtype)
    lead = mat_f.shape[:-2]
    m_r, n_c = mat_f.shape[-2], mat_f.shape[-1]
    flat = mat_f.reshape(-1, m_r, n_c)
    us, ss, vhs = [], [], []
    for idx in range(flat.shape[0]):
        ui, si, vhi = _mps_safe_svd(flat[idx], full_matrices=False)
        us.append(ui)
        ss.append(si)
        vhs.append(vhi)
    k_r = min(m_r, n_c)
    return (
        torch.stack(us, dim=0).reshape(*lead, m_r, k_r).to(orig_dtype),
        torch.stack(ss, dim=0).reshape(*lead, k_r).to(orig_dtype),
        torch.stack(vhs, dim=0).reshape(*lead, k_r, n_c).to(orig_dtype),
    )


def solve_safe(a: torch.Tensor, b: torch.Tensor, fallback_diag: float = 1e-6) -> torch.Tensor:
    """Linear solve using Zero-Sync device-native `2^E`-equilibrated solver across all devices."""
    orig_dev = a.device
    orig_dtype = a.dtype
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros_like(b)
    if orig_dev.type == "cpu":
        n = int(a.shape[-1])
        eye_n = torch.eye(n, dtype=orig_dtype, device=orig_dev)
        a_c = torch.where(torch.isfinite(a), a, eye_n)
        b_c = torch.where(torch.isfinite(b), b, torch.zeros_like(b))
        try:
            out_c = torch.linalg.solve(a_c, b_c)
            if torch.isfinite(out_c).all():
                return out_c
        except RuntimeError:
            pass
    if a.ndim == 2 and b.ndim in (1, 2):
        return _mps_safe_solve_spd_or_linear(a, b).to(orig_dtype)
    lead = a.shape[:-2]
    n_dim = int(a.shape[-1])
    b_is_1d = b.ndim == a.ndim - 1
    b_mat = b.unsqueeze(-1) if b_is_1d else b
    m_rhs = int(b_mat.shape[-1])
    a_flat = a.reshape(-1, n_dim, n_dim)
    b_flat = b_mat.reshape(-1, n_dim, m_rhs)
    sols = [_mps_safe_solve_spd_or_linear(a_flat[idx], b_flat[idx]) for idx in range(a_flat.shape[0])]
    out_sol = torch.stack(sols, dim=0).reshape(*lead, n_dim, m_rhs).to(orig_dtype)
    return out_sol.squeeze(-1) if b_is_1d else out_sol


def rational_c1_ternary_riemannian_pullback(
    grad_q: torch.Tensor, w: torch.Tensor, g_exp: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Closed-form Riemannian tangent pullback of `q_tilde(z) = z^3 / (tau^2 + |z|^3)` (`<grad_w, w> == 0.0`, `0` STE)."""
    if w.numel() == 0:
        return torch.zeros_like(w)
    if w.device.type == "mps":
        if _MSL_SUPPORTED and w.dtype in _MSL_FLOAT_DTYPES:
            return msl_rational_c1_ternary_pullback(grad_q, w, g_exp=g_exp)
    work_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    wf = w.detach().to(work_dtype)
    gf = grad_q.detach().to(work_dtype)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_2e(amax)
    ws = (wf * s1) * s2
    rms_s = torch.sqrt(torch.mean(ws * ws, dim=-1, keepdim=True))
    rms_safe = torch.where(is_zero, torch.ones_like(rms_s), rms_s)
    zf = torch.where(is_zero, torch.zeros_like(ws), ws / rms_safe)
    tau2 = 0.68 * 0.68
    z2 = zf * zf
    denom = tau2 + z2 * zf.abs()
    psi_prime = (3.0 * tau2 * z2) / (denom * denom)
    if g_exp is None:
        amax_g = gf.abs().amax(dim=-1, keepdim=True)
        sg1, sg2, is_zero_g = _pow2_row_scales_2e(amax_g)
        gf_s = (gf * sg1) * sg2
        jg_s = psi_prime * gf_s
        radial_proj_s = (jg_s * zf).mean(dim=-1, keepdim=True) * zf
        out = _unscale_2e_pair((jg_s - radial_proj_s) / rms_safe, s1, s2, sg1, sg2)
    else:
        fin_gf = torch.where(torch.isfinite(gf), gf.abs(), torch.zeros_like(gf))
        amax_g = fin_gf.amax(dim=-1, keepdim=True)
        is_zero_g = (gf == 0.0).all(dim=-1, keepdim=True)
        if work_dtype == torch.float32:
            e_w, _ = _pow2_exp_f32(amax)
            e_g_loc, _ = _pow2_exp_f32(amax_g)
            gf_s = _scale_by_pow2_2step(gf, -e_g_loc)
            jg_s = psi_prime * gf_s
            radial_proj_s = (jg_s * zf).mean(dim=-1, keepdim=True) * zf
            ge_t = g_exp.to(dtype=torch.int32, device=gf.device)
            if 0 < ge_t.ndim < w.ndim and ge_t.shape == w.shape[:-1]:
                ge_t = ge_t.unsqueeze(-1)
            shift = e_g_loc + ge_t - e_w
            out = _scale_by_pow2_3step((jg_s - radial_proj_s) / rms_safe, shift)
        else:
            sg1, sg2, _ = _pow2_row_scales_2e(amax_g)
            gf_s = (gf * sg1) * sg2
            jg_s = psi_prime * gf_s
            radial_proj_s = (jg_s * zf).mean(dim=-1, keepdim=True) * zf
            ge_i64 = g_exp.to(dtype=torch.int64, device=gf.device)
            if 0 < ge_i64.ndim < w.ndim and ge_i64.shape == w.shape[:-1]:
                ge_i64 = ge_i64.unsqueeze(-1)
            out = torch.ldexp(
                _unscale_2e_pair((jg_s - radial_proj_s) / rms_safe, s1, s2, sg1, sg2),
                ge_i64,
            )
    out = torch.where(is_zero | is_zero_g, torch.zeros_like(out), out)
    fmax = torch.finfo(w.dtype).max
    return out.clamp(-fmax, fmax).to(w.dtype)


@torch.no_grad()
def quantize_ternary_pure(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure discrete `torch.no_grad()` ternary projection `{-1, 0, +1}` (`0` autograd graph)."""
    if w.numel() == 0:
        return w.clone(), w.to(torch.int8)
    if w.device.type == "mps":
        if _MSL_SUPPORTED and w.dtype in _MSL_FLOAT_DTYPES:
            return msl_quantize_ternary_pure(w)
    work_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    wf = w.detach().to(work_dtype)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, _ = _pow2_row_scales_2e(amax)
    ws = (wf * s1) * s2
    rms_s = torch.sqrt(torch.mean(ws * ws, dim=-1, keepdim=True))
    thresh_s = 0.68 * rms_s
    q = torch.where(ws > thresh_s, 1.0, torch.where(ws < -thresh_s, -1.0, 0.0))
    return q.to(w.dtype), q.to(torch.int8)


@torch.no_grad()
def quantize_ternary_ste(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Post-backprop ternary projection `{-1, 0, +1}` delegating to `quantize_ternary_pure` (`0` autograd)."""
    return quantize_ternary_pure(w)


@torch.no_grad()
def pack_ternary_2bit(t_i8: torch.Tensor) -> torch.Tensor:
    """Packs `{-1, 0, +1}` int8 tensor `[..., K]` (`K % 4 == 0`) into `uint8` (`4` weights/byte)."""
    if t_i8.shape[-1] % 4 != 0:
        raise ValueError(f"Ternary last dim ({t_i8.shape[-1]}) must be divisible by 4")
    # Map {-1, 0, +1} -> {0, 1, 2} in 2 bits
    u2 = (t_i8.to(torch.int16) + 1).clamp(0, 2).to(torch.uint8)
    u2 = u2.reshape(*t_i8.shape[:-1], t_i8.shape[-1] // 4, 4)
    packed = u2[..., 0] | (u2[..., 1] << 2) | (u2[..., 2] << 4) | (u2[..., 3] << 6)
    return packed.contiguous()


@torch.no_grad()
def unpack_ternary_2bit(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpacks `uint8` 2-bit ternary codes back to `{-1.0, 0.0, +1.0}` float32."""
    c0 = (packed_u8 & 0x03).to(torch.int8) - 1
    c1 = ((packed_u8 >> 2) & 0x03).to(torch.int8) - 1
    c2 = ((packed_u8 >> 4) & 0x03).to(torch.int8) - 1
    c3 = ((packed_u8 >> 6) & 0x03).to(torch.int8) - 1
    out = torch.stack((c0, c1, c2, c3), dim=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 4)
    return out.float()


_CUDA_TC_DTYPE_CACHE: dict[Optional[int], torch.dtype] = {}


def _cuda_tc_dtype(dev: torch.device) -> torch.dtype:
    """Returns `torch.bfloat16` on Ampere+ (`sm >= 8.0`) and `torch.float16` on Volta/Turing (`sm 7.x`) (`0` syncs)."""
    idx = dev.index
    cached = _CUDA_TC_DTYPE_CACHE.get(idx)
    if cached is not None:
        return cached
    major: int = torch.cuda.get_device_capability(dev)[0]
    dt = torch.bfloat16 if major >= 8 else torch.float16
    _CUDA_TC_DTYPE_CACHE[idx] = dt
    return dt


def _cuda_tc_gemm_f32(
    a_f32: torch.Tensor,
    b_2d: torch.Tensor,
    *,
    a_is_2e_scaled: bool = False,
    b_is_bounded: bool = True,
) -> torch.Tensor:
    """Zero-Sync CUDA Tensor-Core GEMM (`BF16` on `sm>=8.0`, `2^E`-guarded `FP16` on `sm<8.0`) accumulating in `FP32`."""
    tc_dt = b_2d.dtype if b_2d.dtype in (torch.bfloat16, torch.float16) else _cuda_tc_dtype(a_f32.device)
    if a_is_2e_scaled and b_is_bounded:
        if tc_dt == torch.bfloat16:
            b_tc = b_2d if b_2d.dtype == torch.bfloat16 else b_2d.bfloat16()
            return (a_f32.bfloat16() @ b_tc).float()
        b_h = b_2d if b_2d.dtype == torch.float16 else b_2d.clamp(-4.0, 4.0).half()
        return ((a_f32 * 0.0625).clamp(-4096.0, 4096.0).half() @ b_h).float() * 16.0

    fmax = float(torch.finfo(torch.float32).max)
    a_2d = a_f32.reshape(-1, a_f32.shape[-1])
    a_clean = torch.where(torch.isfinite(a_2d), a_2d, 0.0)
    a_s, e_a, iz_a = _scale_rows_2e(a_clean)
    is_bf16 = tc_dt == torch.bfloat16
    a_tc = a_s.bfloat16() if is_bf16 else (a_s * 0.0625).half()
    post_mul = 1.0 if is_bf16 else 16.0
    if b_is_bounded:
        if is_bf16:
            b_clean_b = (
                b_2d
                if b_2d.dtype == torch.bfloat16
                else torch.where(torch.isfinite(b_2d.float()), b_2d.float(), 0.0).bfloat16()
            )
            b_tc = b_clean_b
        else:
            b_tc = (
                b_2d
                if b_2d.dtype == torch.float16
                else torch.where(torch.isfinite(b_2d), b_2d.float(), 0.0).clamp(-4.0, 4.0).half()
            )
        out_s = (a_tc @ b_tc).float() * post_mul
        out = torch.where(iz_a, torch.zeros_like(out_s), _scale_by_pow2_3step(out_s, e_a))
    else:
        b_clean = torch.where(torch.isfinite(b_2d.float()), b_2d.float(), 0.0)
        bt_s, e_b, iz_b = _scale_rows_2e(b_clean.T)
        bt_tc = bt_s.bfloat16() if is_bf16 else (bt_s * 0.25).half()
        mul_unb = 1.0 if is_bf16 else 64.0
        out_s = (a_tc @ bt_tc.T).float() * mul_unb
        out = torch.where(
            iz_a | iz_b.T,
            torch.zeros_like(out_s),
            _scale_by_pow2_3step(out_s, e_a + e_b.T),
        )
    out = torch.nan_to_num(out, nan=0.0, posinf=fmax, neginf=-fmax)
    return out.reshape(*a_f32.shape[:-1], b_2d.shape[-1])


def _cuda_tc_bmm_f32(
    a_nd: torch.Tensor,
    b_nd: torch.Tensor,
    *,
    a_is_2e_scaled: bool = False,
    b_is_bounded: bool = False,
) -> torch.Tensor:
    """Zero-Sync 3D/ND Tensor-Core batched matmul (`[..., M, K] @ [..., K, N]`) accumulating in `FP32`."""
    fmax = float(torch.finfo(torch.float32).max)
    if a_nd.numel() == 0 or b_nd.numel() == 0:
        return torch.nan_to_num(torch.matmul(a_nd.float(), b_nd.float()), nan=0.0, posinf=fmax, neginf=-fmax)
    if a_nd.device.type != "cuda":
        af = a_nd.float() if a_is_2e_scaled else torch.where(torch.isfinite(a_nd), a_nd.float(), 0.0)
        bf = b_nd.float() if b_is_bounded else torch.where(torch.isfinite(b_nd), b_nd.float(), 0.0)
        return torch.nan_to_num(torch.matmul(af, bf), nan=0.0, posinf=fmax, neginf=-fmax)

    tc_dt = b_nd.dtype if b_nd.dtype in (torch.bfloat16, torch.float16) else _cuda_tc_dtype(a_nd.device)
    is_bf16 = tc_dt == torch.bfloat16
    if a_is_2e_scaled and b_is_bounded:
        if is_bf16:
            a_tc = a_nd if a_nd.dtype == torch.bfloat16 else a_nd.bfloat16()
            b_tc = b_nd if b_nd.dtype == torch.bfloat16 else b_nd.bfloat16()
            return torch.matmul(a_tc, b_tc).float()
        a_h = (a_nd.float() * 0.0625).clamp(-4096.0, 4096.0).half()
        b_h = b_nd if b_nd.dtype == torch.float16 else b_nd.float().clamp(-4.0, 4.0).half()
        return torch.matmul(a_h, b_h).float() * 16.0

    a_clean = torch.where(torch.isfinite(a_nd), a_nd.float(), 0.0)
    a_s, e_a, iz_a = _scale_rows_2e(a_clean)
    a_tc = a_s.bfloat16() if is_bf16 else (a_s * 0.0625).half()
    if b_is_bounded:
        if is_bf16:
            b_tc = (
                b_nd
                if b_nd.dtype == torch.bfloat16
                else torch.where(torch.isfinite(b_nd), b_nd.float(), 0.0).bfloat16()
            )
        else:
            b_tc = (
                b_nd
                if b_nd.dtype == torch.float16
                else torch.where(torch.isfinite(b_nd), b_nd.float(), 0.0).clamp(-4.0, 4.0).half()
            )
        post_mul = 1.0 if is_bf16 else 16.0
        out_s = torch.matmul(a_tc, b_tc).float() * post_mul
        out = torch.where(iz_a, torch.zeros_like(out_s), _scale_by_pow2_3step(out_s, e_a))
    else:
        bt_clean = torch.where(torch.isfinite(b_nd), b_nd.float(), 0.0).transpose(-2, -1)
        bt_s, e_bt, iz_bt = _scale_rows_2e(bt_clean)
        bt_tc = bt_s.bfloat16() if is_bf16 else (bt_s * 0.25).half()
        mul_unb = 1.0 if is_bf16 else 64.0
        out_s = torch.matmul(a_tc, bt_tc.transpose(-2, -1)).float() * mul_unb
        e_b = e_bt.transpose(-2, -1)
        iz_b = iz_bt.transpose(-2, -1)
        out = torch.where(
            iz_a | iz_b,
            torch.zeros_like(out_s),
            _scale_by_pow2_3step(out_s, e_a + e_b),
        )
    return torch.nan_to_num(out, nan=0.0, posinf=fmax, neginf=-fmax)


def _cuda_tc_outer_f32(lhs_2d: torch.Tensor, rhs_2d: torch.Tensor) -> torch.Tensor:
    """Zero-Sync CUDA Tensor-Core outer product `lhs_2d.T @ rhs_2d` for `2^E`-scaled `(-2, 2)` token matrices."""
    dev = lhs_2d.device
    tc_dt = _cuda_tc_dtype(dev)
    if tc_dt == torch.bfloat16:
        return (lhs_2d.bfloat16().T @ rhs_2d.bfloat16()).float()
    n_tok: int = int(lhs_2d.shape[0])
    acc = torch.zeros((lhs_2d.shape[1], rhs_2d.shape[1]), dtype=torch.float32, device=dev)
    for t0 in range(0, n_tok, 4096):
        t1 = min(n_tok, t0 + 4096)
        lh = (lhs_2d[t0:t1] * 0.25).clamp(-4096.0, 4096.0).half()
        rh = (rhs_2d[t0:t1] * 0.25).clamp(-4096.0, 4096.0).half()
        acc.add_((lh.T @ rh).float(), alpha=16.0)
    return acc


class PackedE8TernaryMatrix:
    """Zero-shock `1.000 bpw` E8 substrate + 2-bit ternary atomic scars."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        scar_rank: int,
        codes_u8: torch.Tensor,
        a_tern_packed: torch.Tensor,
        b_tern_packed: torch.Tensor,
        tau_base: float,
        gamma_scar: float,
        _mmap_views: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> None:
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.scar_rank = int(scar_rank)
        self.codes_u8 = codes_u8
        self.a_tern_packed = a_tern_packed
        self.b_tern_packed = b_tern_packed
        self._tau_base_host: float = float(tau_base)
        self._gamma_scar_host: float = float(gamma_scar)
        self._mmap_views = _mmap_views
        self._tau_dev_override: Optional[torch.Tensor] = None
        self._gamma_dev_override: Optional[torch.Tensor] = None
        self._dev_scalars_cache: dict[Tuple[str, Optional[int]], Tuple[float, float, torch.Tensor, torch.Tensor]] = {}
        self._dev_tensors_cache: dict[
            Tuple[str, Optional[int]], list[Optional[Tuple[torch.Tensor, int, torch.Tensor]]]
        ] = {}
        self._dev_mmap_cache: dict[
            Tuple[str, Optional[int]], Tuple[Tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._cuda_w_bf16_cache: dict[Tuple[str, Optional[int]], Tuple[torch.Tensor, int, torch.Tensor]] = {}
        self._cuda_ab_f32_cache: dict[
            Tuple[str, Optional[int]], Tuple[torch.Tensor, int, torch.Tensor, int, torch.Tensor, torch.Tensor]
        ] = {}

    @property
    def tau_base(self) -> float:
        if self._tau_dev_override is not None:
            val = float(self._tau_dev_override.detach().item())
            self._tau_base_host = val
            self._tau_dev_override = None
        return self._tau_base_host

    @tau_base.setter
    def tau_base(self, val: float) -> None:
        self._tau_base_host = float(val)
        self._tau_dev_override = None

    @property
    def gamma_scar(self) -> float:
        if self._gamma_dev_override is not None:
            val = float(self._gamma_dev_override.detach().item())
            self._gamma_scar_host = val
            self._gamma_dev_override = None
        return self._gamma_scar_host

    @gamma_scar.setter
    def gamma_scar(self, val: float) -> None:
        self._gamma_scar_host = float(val)
        self._gamma_dev_override = None

    @property
    def substrate_bytes(self) -> int:
        if self._mmap_views is not None:
            return int(self._mmap_views[0].nbytes)
        return int(self.codes_u8.numel())

    @property
    def scar_bytes(self) -> int:
        if self._mmap_views is not None:
            return int(self._mmap_views[1].nbytes + self._mmap_views[2].nbytes)
        return int(self.a_tern_packed.numel() + self.b_tern_packed.numel())

    @property
    def total_bytes(self) -> int:
        return self.substrate_bytes + self.scar_bytes + 8  # +8B for 2 float32 scalars

    @property
    def substrate_bits_per_weight(self) -> float:
        denom = self.out_features * self.in_features
        if denom <= 0:
            return 0.0
        return (self.substrate_bytes * 8.0) / float(denom)

    def resolved_scalar_tensors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns cached 0-D device `(tau_base, gamma_scar)` tensors (`0` host syncs or per-step allocs)."""
        key = (device.type, device.index)
        t_val = float(self._tau_base_host)
        g_val = float(self._gamma_scar_host)
        cached = self._dev_scalars_cache.get(key)
        if cached is not None and cached[0] == t_val and cached[1] == g_val:
            t_buf, g_buf = cached[2], cached[3]
        else:
            t_buf = torch.full((), t_val, dtype=torch.float32, device=device)
            g_buf = torch.full((), g_val, dtype=torch.float32, device=device)
            self._dev_scalars_cache[key] = (t_val, g_val, t_buf, g_buf)
        if self._tau_dev_override is not None:
            t_buf = self._tau_dev_override.to(device=device, dtype=torch.float32)
        if self._gamma_dev_override is not None:
            g_buf = self._gamma_dev_override.to(device=device, dtype=torch.float32)
        return t_buf, g_buf

    def resolved_tensors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(codes_u8, a_tern_packed, b_tern_packed)` on `device`, caching each tensor independently."""
        if self._mmap_views is not None:
            key = (device.type, device.index)
            c_np, a_np, b_np = self._mmap_views
            sig = (int(c_np.ctypes.data), int(a_np.ctypes.data), int(b_np.ctypes.data))
            cached = self._dev_mmap_cache.get(key)
            if cached is not None and cached[0] == sig:
                return cached[1], cached[2], cached[3]
            def _np_u8_to_dev(arr_np: np.ndarray) -> torch.Tensor:
                if arr_np.nbytes == 0:
                    return torch.empty(arr_np.shape, dtype=torch.uint8, device=device)
                return torch.frombuffer(bytearray(arr_np.tobytes()), dtype=torch.uint8).reshape(arr_np.shape).to(device)

            res = (
                _np_u8_to_dev(c_np),
                _np_u8_to_dev(a_np),
                _np_u8_to_dev(b_np),
            )
            self._dev_mmap_cache[key] = (sig, *res)
            return res
        if (
            self.codes_u8.device == device
            and self.a_tern_packed.device == device
            and self.b_tern_packed.device == device
        ):
            return self.codes_u8, self.a_tern_packed, self.b_tern_packed
        key = (device.type, device.index)
        slots = self._dev_tensors_cache.get(key)
        if slots is None:
            slots = [None, None, None]
            self._dev_tensors_cache[key] = slots
        out_list: list[torch.Tensor] = []
        for idx, src in enumerate((self.codes_u8, self.a_tern_packed, self.b_tern_packed)):
            if src.device == device:
                slots[idx] = None
                out_list.append(src)
            else:
                ent = slots[idx]
                ver = int(src._version)
                if ent is not None and ent[0] is src and ent[1] == ver and ent[2].device == device:
                    out_list.append(ent[2])
                else:
                    dst = src.to(device)
                    slots[idx] = (src, ver, dst)
                    out_list.append(dst)
        return out_list[0], out_list[1], out_list[2]

    def resolved_w_rot_bf16(self, device: torch.device, lut_e8: torch.Tensor) -> torch.Tensor:
        """Returns version-tracked Tensor-Core (`BF16` on `sm>=80`, `FP16` on `sm<80`) rotated E8 substrate `[O, I]` (`0` syncs!)."""
        c_t, _, _ = self.resolved_tensors(device)
        tc_dt = _cuda_tc_dtype(device) if device.type == "cuda" else torch.bfloat16
        key = (device.type, device.index)
        ver = int(c_t._version)
        ent = self._cuda_w_bf16_cache.get(key)
        if ent is not None and ent[0] is c_t and ent[1] == ver and ent[2].device == device and ent[2].dtype == tc_dt:
            return ent[2]
        lut_tc = lut_e8.to(device=device, dtype=tc_dt)
        w_tc = lut_tc[c_t.long()].reshape(self.out_features, self.in_features).contiguous()
        self._cuda_w_bf16_cache[key] = (c_t, ver, w_tc)
        return w_tc

    def resolved_ab_f32(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns version-tracked unpacked ternary `(a_f32, b_f32)` (`1x` unpack per step, `0` syncs!)."""
        _, a_pk, b_pk = self.resolved_tensors(device)
        key = (device.type, device.index)
        va, vb = int(a_pk._version), int(b_pk._version)
        ent = self._cuda_ab_f32_cache.get(key)
        if ent is not None and ent[0] is a_pk and ent[1] == va and ent[2] is b_pk and ent[3] == vb:
            return ent[4], ent[5]
        af = unpack_ternary_2bit(a_pk)
        bf = unpack_ternary_2bit(b_pk)
        self._cuda_ab_f32_cache[key] = (a_pk, va, b_pk, vb, af, bf)
        return af, bf

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        lut_e8: torch.Tensor,
        signs: torch.Tensor,
        use_c_accel: bool = True,
    ) -> torch.Tensor:
        if self.out_features == 0:
            return x.new_zeros((*x.shape[:-1], 0))
        if self.in_features == 0:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        if use_c_accel and x.device.type == "cpu":
            if self._mmap_views is not None:
                c_np, a_np, b_np = self._mmap_views
            else:
                c_np = self.codes_u8.detach().cpu().numpy()
                a_np = self.a_tern_packed.detach().cpu().numpy()
                b_np = self.b_tern_packed.detach().cpu().numpy()
            y_np = e8_spherical_ternary_gemm_np(
                x_f32=x.detach().cpu().float().numpy(),
                codes_u8=c_np,
                lut_e8_f32=lut_e8.detach().cpu().float().numpy(),
                a_tern_u8=a_np,
                b_tern_u8=b_np,
                scar_rank=self.scar_rank,
                tau_base=self.tau_base,
                gamma_scar=self.gamma_scar,
                use_c_accel=True,
            )
            return torch.from_numpy(y_np).to(dtype=x.dtype)

        if x.device.type == "mps":
            if _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES and self.in_features % 64 == 0:
                c_t, a_t_pk, b_t_pk = self.resolved_tensors(x.device)
                tau_pk_t, gam_pk_t = self.resolved_scalar_tensors(x.device)
                has_scar: bool = (
                    self.scar_rank > 0
                    and a_t_pk.numel() > 0
                    and (abs(self._gamma_scar_host) > 0.0 or self._gamma_dev_override is not None)
                )
                y_msl, _ = msl_e8_fwht64_ternary_vernier_fwd(
                    x,
                    c_t,
                    a_t_pk if has_scar else None,
                    b_t_pk if has_scar else None,
                    tau_pk_t,
                    gam_pk_t if has_scar else 0.0,
                    lut_e8=lut_e8,
                )
                return y_msl

        xf = x.float()
        x_rot = fwht64_rademacher(xf, signs.to(xf.device), inverse=False)
        c_t, a_t_pk, b_t_pk = self.resolved_tensors(xf.device)
        tau_pk_t, gam_pk_t = self.resolved_scalar_tensors(xf.device)
        inv_sqrt_i = 1.0 / math.sqrt(float(self.in_features))
        if xf.device.type == "cuda":
            w_rot_tc = self.resolved_w_rot_bf16(xf.device, lut_e8)
            xr_2d = x_rot.reshape(-1, self.in_features)
            y = _cuda_tc_gemm_f32(xr_2d, w_rot_tc.T, a_is_2e_scaled=False, b_is_bounded=True).reshape(
                *xf.shape[:-1], self.out_features
            ) * (tau_pk_t * inv_sqrt_i)
        else:
            w_rot = lut_e8.to(xf.device)[c_t.long()].reshape(self.out_features, self.in_features)
            y = (x_rot @ w_rot.T) * (tau_pk_t * inv_sqrt_i)
        if (
            self.scar_rank > 0
            and a_t_pk.numel() > 0
            and (abs(self._gamma_scar_host) > 0.0 or self._gamma_dev_override is not None)
        ):
            a_f, b_f = self.resolved_ab_f32(xf.device)
            scale_s = gam_pk_t / math.sqrt(float(self.in_features * max(1, self.scar_rank)))
            y = y + ((xf @ a_f.T) @ b_f.T) * scale_s
        return y.to(x.dtype)


_SKIP_E8_INIT_ALLOC = False
_SHARED_E8_LUT_CPU: Optional[torch.Tensor] = None


class E8SphericalLinear(nn.Module):
    """Pure `1.000 bpw` Gosset `E_8` Spherical Operator + Ternary `{-1, 0, +1}` Atomic Scars.

    - ZERO `torch.nn.Linear` dense modules
    - ZERO `d_eq` channel equilibration vectors
    - ZERO per-block or per-row scale tables
    - Exact `0.000000` PTQ export shock between `forward()` and `to_packed().forward()`

    Architectural transparency (`AGENTS.md` §1):
      - All forward, symplectic-inversion, and `.sfield.scar` inference passes execute 100% over the
        discrete `1.000 bpw` Gosset `E_8` codewords (`_cached_w_q_rot`) + `2-bit` ternary scars.
      - During training (`before freeze_to_packed() / .sfield.scar export`), `weight_sphere` serves
        explicitly as the continuous sub-lattice geodesic phase accumulator on `S^{I-1}` so small
        angular updates (`lr ~ 0.016 rad < 0.12 rad` `E_8` Voronoi cell spacing) integrate across
        Voronoi walls without pinning; `weight_sphere` is discarded upon `.sfield.scar` export.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scar_rank: int = 8,
        init_tau: float = 1.0,
    ) -> None:
        super().__init__()
        if in_features % 64 != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by 64")
        if scar_rank < 0 or (scar_rank > 0 and scar_rank % 4 != 0):
            raise ValueError(f"scar_rank ({scar_rank}) must be 0 or divisible by 4")

        self.in_features = in_features
        self.out_features = out_features
        self.scar_rank = scar_rank
        self._frozen_packed: Optional[PackedE8TernaryMatrix] = None
        object.__setattr__(self, "_shared_crystal_source", None)
        object.__setattr__(self, "_fast_plasticity_ba", None)
        self._cached_q_key: Optional[Tuple[int, int, str, Optional[int]]] = None
        self._cached_w_q_rot: Optional[torch.Tensor] = None
        self._cached_w_q_rot_bf16: Optional[torch.Tensor] = None
        self._cached_nograd_key: Optional[Tuple[int, int, int, int, int, str, Optional[int]]] = None
        self._cached_a_t: Optional[torch.Tensor] = None
        self._cached_b_t: Optional[torch.Tensor] = None
        self._defer_grad_active: bool = False
        self._acc_grad_w_rot: Optional[torch.Tensor] = None
        self._acc_grad_tau: Optional[torch.Tensor] = None
        self._acc_grad_a_t: Optional[torch.Tensor] = None
        self._acc_grad_b_t: Optional[torch.Tensor] = None
        self._acc_grad_gamma: Optional[torch.Tensor] = None
        self._acc_grad_w_exp: Optional[torch.Tensor] = None
        self._acc_grad_tau_exp: Optional[torch.Tensor] = None
        self._acc_grad_a_exp: Optional[torch.Tensor] = None
        self._acc_grad_b_exp: Optional[torch.Tensor] = None
        self._acc_grad_gamma_exp: Optional[torch.Tensor] = None

        global _SHARED_E8_LUT_CPU
        if _SHARED_E8_LUT_CPU is None:
            _SHARED_E8_LUT_CPU = build_canonical_e8_lut256("cpu")
        lut = _SHARED_E8_LUT_CPU
        lut_half_norm2 = 0.5 * (lut * lut).sum(dim=-1)
        signs = rademacher_signs_det(in_features, "cpu")
        self.register_buffer("lut_e8", lut, persistent=False)
        self.register_buffer("lut_half_norm2", lut_half_norm2, persistent=False)
        self.register_buffer("signs", signs, persistent=False)

        if _SKIP_E8_INIT_ALLOC:
            self.register_parameter("weight_sphere", None)
            self.register_parameter("tau_base", None)
            self.register_parameter("a_scar", None)
            self.register_parameter("b_scar", None)
            self.register_parameter("gamma_scar", None)
            return

        w_init = build_harmonic_unit_frame(out_features, in_features, phase_seed=101 + out_features * 7 + in_features * 13)
        self.weight_sphere = nn.Parameter(w_init)
        self.tau_base = nn.Parameter(torch.tensor(float(init_tau), dtype=torch.float32))

        if scar_rank > 0:
            self.a_scar = nn.Parameter(build_harmonic_unit_frame(scar_rank, in_features, phase_seed=211 + scar_rank * 5 + in_features))
            self.b_scar = nn.Parameter(build_harmonic_unit_frame(out_features, scar_rank, phase_seed=223 + out_features * 3 + scar_rank))
            self.gamma_scar = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        else:
            self.register_parameter("a_scar", None)
            self.register_parameter("b_scar", None)
            self.register_parameter("gamma_scar", None)

        self.heal_residual_scars_svd()

    def _assign_e8_codes_and_dequant(
        self,
        w_rot_scaled: torch.Tensor,
        need_codes: bool = False,
        need_dequant: bool = True,
        need_dequant_bf16: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Zero-`GiB` exact Conway-Sloane (`C99` multithreaded on CPU / Fused `@triton.jit` on CUDA)."""
        n_blocks = (self.out_features * self.in_features) // 8
        dev_x = w_rot_scaled.device
        tc_dt = _cuda_tc_dtype(dev_x) if dev_x.type == "cuda" else torch.bfloat16
        if n_blocks == 0:
            return (
                torch.empty((self.out_features, self.in_features // 8), dtype=torch.uint8, device=dev_x)
                if need_codes
                else None,
                torch.empty((self.out_features, self.in_features), dtype=torch.float32, device=dev_x)
                if need_dequant
                else None,
                torch.empty((self.out_features, self.in_features), dtype=tc_dt, device=dev_x)
                if need_dequant_bf16
                else None,
            )
        if dev_x.type == "cpu":
            clib = get_compiled_c_lib()
            if clib is not None:
                x_contig = w_rot_scaled.detach().float().contiguous()
                lut_contig = self.lut_e8.detach().cpu().float().contiguous()
                codes_out = (
                    torch.empty((self.out_features, self.in_features // 8), dtype=torch.uint8, device="cpu")
                    if need_codes
                    else None
                )
                deq_out = (
                    torch.empty((self.out_features, self.in_features), dtype=torch.float32, device="cpu")
                    if (need_dequant or need_dequant_bf16)
                    else None
                )
                f32_p = ctypes.POINTER(ctypes.c_float)
                u8_p = ctypes.POINTER(ctypes.c_uint8)
                clib.scar_conway_sloane_e8_encode_f32(
                    ctypes.cast(x_contig.data_ptr(), f32_p),
                    ctypes.c_int64(n_blocks),
                    ctypes.cast(lut_contig.data_ptr(), f32_p),
                    ctypes.cast(codes_out.data_ptr(), u8_p) if codes_out is not None else ctypes.cast(0, u8_p),
                    ctypes.cast(deq_out.data_ptr(), f32_p) if deq_out is not None else ctypes.cast(0, f32_p),
                )
                deq_bf16 = deq_out.to(tc_dt) if (need_dequant_bf16 and deq_out is not None) else None
                return codes_out, (deq_out if need_dequant else None), deq_bf16

        if dev_x.type == "mps":
            if _MSL_SUPPORTED and w_rot_scaled.dtype in _MSL_FLOAT_DTYPES:
                return msl_conway_sloane_e8_encode(
                    w_rot_scaled,
                    self.lut_e8,
                    need_codes=need_codes,
                    need_dequant_f32=need_dequant,
                    need_dequant_bf16=need_dequant_bf16,
                )
            return conway_sloane_e8_cuda_fast(
                w_rot_scaled,
                self.lut_e8,
                need_codes=need_codes,
                need_dequant_f32=need_dequant,
                need_dequant_bf16=need_dequant_bf16,
            )

        if dev_x.type == "cuda":
            c_out, d_f32, d_tc = conway_sloane_e8_cuda_fast(
                w_rot_scaled,
                self.lut_e8,
                need_codes=need_codes,
                need_dequant_f32=need_dequant,
                need_dequant_bf16=need_dequant_bf16,
            )
            if d_tc is not None and d_tc.dtype != tc_dt:
                d_tc = d_tc.to(tc_dt)
            return c_out, d_f32, d_tc

        blks = w_rot_scaled.reshape(n_blocks, 8)
        codes_flat = torch.empty(n_blocks, dtype=torch.uint8, device=blks.device)
        lut_dev = self.lut_e8.detach().to(device=blks.device, dtype=torch.float32)
        hn2_dev = self.lut_half_norm2.detach().to(device=blks.device, dtype=torch.float32)
        lut_t = lut_dev.T.contiguous()
        neg_hn2 = -hn2_dev
        tile = 16384
        for s0 in range(0, n_blocks, tile):
            s1 = min(n_blocks, s0 + tile)
            sc = torch.addmm(neg_hn2, blks[s0:s1].float(), lut_t)
            codes_flat[s0:s1] = torch.argmax(sc, dim=-1).to(torch.uint8)

        codes_2d = codes_flat.reshape(self.out_features, self.in_features // 8) if need_codes else None
        deq_2d = (
            lut_dev[codes_flat.long()].reshape(self.out_features, self.in_features)
            if (need_dequant or need_dequant_bf16)
            else None
        )
        deq_bf16 = deq_2d.to(tc_dt) if (need_dequant_bf16 and deq_2d is not None) else None
        return codes_2d, (deq_2d if need_dequant else None), deq_bf16

    def _assign_e8_codes(self, w_rot_scaled: torch.Tensor) -> torch.Tensor:
        codes, _, _ = self._assign_e8_codes_and_dequant(w_rot_scaled, need_codes=True, need_dequant=False)
        assert codes is not None
        return codes

    @torch.no_grad()
    def heal_residual_scars_svd(self, row_weights: Optional[torch.Tensor] = None) -> None:
        """Closed-form `SVD/RRR` ternary scar healing over the exact `E_8` lattice residual.

        When `row_weights` (`[out_features] >= 0`) is provided, active output rows receive proportional
        priority in the `scar_rank` subspace so inactive padded channels never starve active classes.
        """
        if getattr(self, "_shared_crystal_source", None) is not None:
            return
        if self.weight_sphere is None:
            if self._frozen_packed is not None:
                upd_ref = getattr(self, "_fast_plasticity_updater_ref", None)
                upd = upd_ref() if upd_ref is not None else None
                if upd is not None and hasattr(upd, "heal_ternary_scars_only_"):
                    upd.heal_ternary_scars_only_()
            return
        if (
            self.out_features <= 0
            or self.in_features <= 0
            or self.scar_rank <= 0
            or self.a_scar is None
            or self.b_scar is None
            or self.gamma_scar is None
        ):
            w_clean = torch.where(
                torch.isfinite(self.weight_sphere),
                self.weight_sphere.float(),
                build_harmonic_unit_frame(
                    max(0, self.out_features),
                    max(0, self.in_features),
                    phase_seed=101 + self.out_features * 7 + self.in_features * 13,
                    device=self.weight_sphere.device,
                ),
            )
            self.weight_sphere.copy_(project_rows_to_unit_sphere(w_clean).to(self.weight_sphere.dtype))
            return
        w_clean = torch.where(
            torch.isfinite(self.weight_sphere),
            self.weight_sphere.float(),
            build_harmonic_unit_frame(
                self.out_features,
                self.in_features,
                phase_seed=101 + self.out_features * 7 + self.in_features * 13,
                device=self.weight_sphere.device,
            ),
        )
        self.weight_sphere.copy_(project_rows_to_unit_sphere(w_clean).to(self.weight_sphere.dtype))

        fmax_f32 = float(torch.finfo(torch.float32).max)
        if self.tau_base is not None:
            tau_raw = self.tau_base.detach().float()
            tau_clean = torch.where(torch.isnan(tau_raw), 0.0, tau_raw).clamp(-fmax_f32, fmax_f32)
            self.tau_base.copy_(tau_clean.to(self.tau_base.dtype))
            tau_t = self.tau_base.detach().float()
        else:
            tau_t = self.weight_sphere.new_full((), 1.0, dtype=torch.float32)
        gam_raw = self.gamma_scar.detach().float()
        self.gamma_scar.copy_(torch.where(torch.isfinite(gam_raw), gam_raw, 0.0).to(self.gamma_scar.dtype))

        sqrt_i = math.sqrt(float(self.in_features))
        w_unit = self.weight_sphere.float()
        w_rot = fwht64_rademacher(w_unit, self.signs, inverse=False) * sqrt_i
        _, w_q_rot_raw, _ = self._assign_e8_codes_and_dequant(w_rot, need_codes=False, need_dequant=True)
        assert w_q_rot_raw is not None
        w_q_rot = w_q_rot_raw / sqrt_i
        w_q = fwht64_rademacher(w_q_rot, self.signs, inverse=True)

        res_unit = w_unit - w_q
        res_unit = torch.where(torch.isfinite(res_unit), res_unit, torch.zeros_like(res_unit))
        tau_abs_t = tau_t.abs()
        tau_sgn_t = torch.where(tau_t < 0.0, -1.0, 1.0)
        use_direct_tau_t = (tau_abs_t >= 1e-12) & (tau_abs_t <= 1e12)
        res_svd_base = torch.where(use_direct_tau_t, tau_t * res_unit, res_unit)

        if row_weights is not None:
            rw = row_weights.detach().to(device=res_unit.device, dtype=torch.float32).reshape(self.out_features, 1)
            rw = torch.nan_to_num(rw, nan=0.0, posinf=fmax_f32, neginf=0.0).clamp(min=0.0)
            rw_max_t = rw.amax() if rw.numel() > 0 else rw.new_zeros(())
            act_mask: Optional[torch.Tensor] = torch.where(
                rw_max_t > 1e-8, (rw > (1e-6 * rw_max_t)).float(), torch.ones_like(rw)
            )
            res_svd = res_svd_base * act_mask
        else:
            act_mask = None
            res_svd = res_svd_base

        res_svd = torch.where(torch.isfinite(res_svd), res_svd, torch.zeros_like(res_svd))

        def _qr_reduced_safe(mat: torch.Tensor) -> torch.Tensor:
            mat_c = torch.where(torch.isfinite(mat), mat, torch.zeros_like(mat))
            if mat_c.device.type == "cpu":
                try:
                    q_mat, _ = torch.linalg.qr(mat_c, mode="reduced")
                    if torch.isfinite(q_mat).all():
                        return q_mat
                except RuntimeError:
                    pass
            q_mat, _ = _mps_safe_qr(mat_c.float(), mode="reduced")
            return q_mat.to(mat.dtype)

        r = min(self.scar_rank, self.out_features, self.in_features)
        use_subspace_svd = (min(self.out_features, self.in_features) >= 512 and r <= 16) or (
            res_svd.device.type in ("cuda", "mps") and min(self.out_features, self.in_features) >= 256 and r <= 16
        )
        if use_subspace_svd:
            # Fast 3-step Block Subspace Iteration (`~150x` faster than full `[O, I]` SVD, 0 global RNG mutation!)
            k_sub = min(2 * r + 4, self.in_features, self.out_features)
            a_clean = torch.where(
                torch.isfinite(self.a_scar),
                self.a_scar.detach().float(),
                torch.zeros_like(self.a_scar, dtype=torch.float32),
            )
            q_sub = project_rows_to_unit_sphere(a_clean)
            if q_sub.shape[0] < k_sub:
                n_ex = k_sub - q_sub.shape[0]
                idx_ex = torch.arange(n_ex * self.in_features, device=res_unit.device, dtype=torch.int64)
                h_ex = (((idx_ex * 2654435761) & 0xFFFFFFFF) ^ 0x9E3779B9) * 0x45D9F3B
                extra = torch.where((h_ex & 1) == 0, 1.0, -1.0).reshape(n_ex, self.in_features)
                q_sub = torch.cat((q_sub, project_rows_to_unit_sphere(extra)), dim=0)
            v_basis = _qr_reduced_safe(q_sub[:k_sub].T)  # [I, k_sub]
            use_tc_svd = res_svd.device.type == "cuda" and self.out_features >= 256
            for _ in range(3):
                u_proj = (
                    _cuda_tc_gemm_f32(res_svd, v_basis, a_is_2e_scaled=False, b_is_bounded=True)
                    if use_tc_svd
                    else (res_svd @ v_basis).float()
                )
                u_basis = _qr_reduced_safe(u_proj)
                v_proj = (
                    _cuda_tc_gemm_f32(res_svd.T, u_basis, a_is_2e_scaled=False, b_is_bounded=True)
                    if use_tc_svd
                    else (res_svd.T @ u_basis).float()
                )
                v_basis = _qr_reduced_safe(v_proj)
            b_small = res_svd @ v_basis  # [O, k_sub]
            b_small = torch.where(torch.isfinite(b_small), b_small, torch.zeros_like(b_small))
            if b_small.device.type == "cpu":
                gram_sm = 0.5 * ((b_small.T @ b_small) + (b_small.T @ b_small).T)
                gram_sm = torch.where(torch.isfinite(gram_sm), gram_sm, torch.zeros_like(gram_sm))
                evals_sm, evecs_sm = torch.linalg.eigh(gram_sm)
                idx_desc = torch.argsort(evals_sm, descending=True)[:r]
                s = torch.sqrt(evals_sm[idx_desc].clamp(min=1e-12)).to(dtype=torch.float32)
                v_sm = evecs_sm[:, idx_desc].to(dtype=torch.float32)
                u = project_rows_to_unit_sphere((b_small @ v_sm).T).T
                vh = v_sm.T @ v_basis.T
            else:
                _, s_bs, vh_bs = _mps_safe_svd(b_small.float(), full_matrices=False)
                s = s_bs[:r].clamp(min=1e-12)
                v_sm = vh_bs[:r, :].T
                u = project_rows_to_unit_sphere((b_small @ v_sm).T).T
                vh = v_sm.T @ v_basis.T
        else:
            u_f, s_f, vh_f = svd_reduced_safe(res_svd)
            u, s, vh = u_f[:, :r], s_f[:r], vh_f[:r, :]

        u = torch.where(use_direct_tau_t, u, tau_sgn_t * u)
        s_sqrt = torch.sqrt(s[:r].clamp(min=1e-8))
        b_dir = u[:, :r] * s_sqrt.unsqueeze(0)
        a_dir = s_sqrt.unsqueeze(1) * vh[:r, :]

        if r < self.scar_rank:
            pad_b = torch.zeros(self.out_features, self.scar_rank - r, device=res_unit.device)
            pad_a = torch.zeros(self.scar_rank - r, self.in_features, device=res_unit.device)
            b_dir = torch.cat((b_dir, pad_b), dim=1)
            a_dir = torch.cat((a_dir, pad_a), dim=0)

        self.a_scar.copy_(project_rows_to_unit_sphere(a_dir).to(self.a_scar.dtype))
        b_unit = project_rows_to_unit_sphere(b_dir)
        if act_mask is not None:
            b_unit = b_unit * act_mask
        self.b_scar.copy_(b_unit.to(self.b_scar.dtype))

        _, a_i8 = quantize_ternary_ste(self.a_scar)
        _, b_i8 = quantize_ternary_ste(self.b_scar)
        af = a_i8.float()
        bf = b_i8.float()
        res_fit = res_svd
        scale_ba = 1.0 / float(self.in_features * self.scar_rank)
        denom_t = ((bf.T @ bf) * (af @ af.T)).sum() * scale_ba
        numer_raw_t = ((bf.T @ res_fit) * af).sum() / math.sqrt(float(self.in_features * self.scar_rank))
        tau_s, e_tau, iz_tau = _scale_global_2e(tau_t)
        numer_non_direct = torch.where(
            iz_tau,
            torch.zeros_like(numer_raw_t),
            _scale_by_pow2_2step(tau_s * numer_raw_t, e_tau),
        )
        numer_t = torch.where(use_direct_tau_t, numer_raw_t, numer_non_direct)
        gam_cand = (numer_t / denom_t.clamp(min=1e-8)).clamp(-fmax_f32, fmax_f32)
        gam_valid = (denom_t > 1e-8) & torch.isfinite(numer_raw_t) & torch.isfinite(gam_cand)
        self.gamma_scar.copy_(torch.where(gam_valid, gam_cand, self.gamma_scar).to(self.gamma_scar.dtype))

    @torch.no_grad()
    def bind_shared_e8_crystal(self, master_mod: "E8SphericalLinear") -> None:
        """Binds this layer to `master_mod`'s read-only `1.000 bpw` Gosset `E_8` crystal (`0 B` `[O,I]` copy!).

        Used by `ScarField v8.0` Level-3 `SharedCrystalMacroSwarm`: frees local `weight_sphere` and
        `tau_base`, skips `[O, I]` weight-gradient GEMMs in backward, and evolves ONLY mutable
        low-rank ternary atomic scars `(a_scar, b_scar, gamma_scar)`.
        """
        if master_mod.in_features != self.in_features or master_mod.out_features != self.out_features:
            raise ValueError("Shared E8 crystal dimensions must match!")
        master_mod.ensure_cached_quantized()
        dev = master_mod._cached_w_q_rot.device if master_mod._cached_w_q_rot is not None else master_mod.signs.device
        self.lut_e8 = self.lut_e8.to(dev)
        self.lut_half_norm2 = self.lut_half_norm2.to(dev)
        self.signs = self.signs.to(dev)
        object.__setattr__(self, "_shared_crystal_source", master_mod)
        self.register_parameter("weight_sphere", None)
        self.register_parameter("tau_base", None)
        self._cached_w_q_rot = None
        self._cached_w_q_rot_bf16 = None
        if (
            self.scar_rank > 0
            and master_mod.a_scar is not None
            and master_mod.b_scar is not None
            and master_mod.gamma_scar is not None
        ):
            if self.a_scar is None or self.b_scar is None or self.gamma_scar is None:
                self.a_scar = nn.Parameter(master_mod.a_scar.detach().to(dev).clone())
                self.b_scar = nn.Parameter(master_mod.b_scar.detach().to(dev).clone())
                self.gamma_scar = nn.Parameter(master_mod.gamma_scar.detach().to(dev).clone())
            else:
                self.a_scar.copy_(master_mod.a_scar.detach().to(self.a_scar.device))
                self.b_scar.copy_(master_mod.b_scar.detach().to(self.b_scar.device))
                self.gamma_scar.copy_(master_mod.gamma_scar.detach().to(self.gamma_scar.device))
        elif self.scar_rank > 0 and master_mod._frozen_packed is not None:
            pk = master_mod._frozen_packed
            _, a_pk, b_pk = pk.resolved_tensors(dev)
            if a_pk.numel() > 0 and b_pk.numel() > 0:
                a_init = project_rows_to_unit_sphere(
                    unpack_ternary_2bit(a_pk).reshape(self.scar_rank, self.in_features)
                ).to(dev)
                b_init = project_rows_to_unit_sphere(
                    unpack_ternary_2bit(b_pk).reshape(self.out_features, self.scar_rank)
                ).to(dev)
            else:
                a_init = build_harmonic_unit_frame(
                    self.scar_rank,
                    self.in_features,
                    phase_seed=211 + self.scar_rank * 5 + self.in_features,
                    device=dev,
                )
                b_init = build_harmonic_unit_frame(
                    self.out_features,
                    self.scar_rank,
                    phase_seed=223 + self.out_features * 3 + self.scar_rank,
                    device=dev,
                )
            g_init = float(pk.gamma_scar)
            if self.a_scar is None or self.b_scar is None or self.gamma_scar is None:
                self.a_scar = nn.Parameter(a_init.clone())
                self.b_scar = nn.Parameter(b_init.clone())
                self.gamma_scar = nn.Parameter(torch.full((), g_init, dtype=torch.float32, device=dev))
            else:
                self.a_scar.copy_(a_init.to(self.a_scar.device))
                self.b_scar.copy_(b_init.to(self.b_scar.device))
                self.gamma_scar.fill_(g_init)

    def _resolve_frozen_crystal(
        self, dev: torch.device
    ) -> Optional[Tuple[PackedE8TernaryMatrix, torch.Tensor]]:
        src: Optional[E8SphericalLinear] = getattr(self, "_shared_crystal_source", None)
        if src is None:
            return None
        while getattr(src, "_shared_crystal_source", None) is not None:
            src = getattr(src, "_shared_crystal_source")
        if src._frozen_packed is None:
            return None
        pk = src._frozen_packed
        tau_t = src.tau_base.detach().float() if src.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
        return pk, tau_t

    def _active_crystal(self) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        src: Optional[E8SphericalLinear] = getattr(self, "_shared_crystal_source", None)
        if src is not None:
            return src._active_crystal()
        if self._frozen_packed is not None:
            pk = self._frozen_packed
            dev = self.signs.device
            c_u8, _, _ = pk.resolved_tensors(dev)
            w_r = self.lut_e8.to(dev)[c_u8.long()].reshape(self.out_features, self.in_features)
            w_bf = w_r.to(_cuda_tc_dtype(dev)) if dev.type == "cuda" else None
            tau_t = self.tau_base if self.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
            return w_r, w_bf, tau_t
        self.ensure_cached_quantized()
        assert self._cached_w_q_rot is not None and self.tau_base is not None
        return self._cached_w_q_rot, self._cached_w_q_rot_bf16, self.tau_base

    def ensure_cached_quantized(self) -> None:
        """Ensures `_cached_w_q_rot` (+ CUDA Tensor-Core view) and ternary scars are fresh (`0` host syncs)."""
        src: Optional[E8SphericalLinear] = getattr(self, "_shared_crystal_source", None)
        if src is not None:
            src.ensure_cached_quantized()
            return
        if self._frozen_packed is not None or self.weight_sphere is None:
            return
        dev = self.weight_sphere.device
        sqrt_i = math.sqrt(float(self.in_features))
        q_key = (self.weight_sphere._version, self.weight_sphere.data_ptr(), dev.type, dev.index)
        if self._cached_q_key != q_key or self._cached_w_q_rot is None or self._cached_w_q_rot.device != dev:
            with torch.no_grad():
                w_u_ng = project_rows_to_unit_sphere(self.weight_sphere.detach().float())
                w_r_ng = fwht64_rademacher(w_u_ng, self.signs, inverse=False) * sqrt_i
                _, deq_rot, deq_bf16 = self._assign_e8_codes_and_dequant(
                    w_r_ng, need_codes=False, need_dequant=True, need_dequant_bf16=(dev.type == "cuda")
                )
                assert deq_rot is not None
                self._cached_w_q_rot = deq_rot
                self._cached_w_q_rot_bf16 = (
                    deq_bf16.to(_cuda_tc_dtype(dev)) if (dev.type == "cuda" and deq_bf16 is not None) else deq_bf16
                )
                self._cached_q_key = q_key
        elif dev.type == "cuda" and (
            self._cached_w_q_rot_bf16 is None or self._cached_w_q_rot_bf16.dtype != _cuda_tc_dtype(dev)
        ):
            self._cached_w_q_rot_bf16 = self._cached_w_q_rot.to(_cuda_tc_dtype(dev))

    def begin_deferred_grad_pass(self) -> None:
        """Starts reversible-loop deferred weight gradient accumulation (`1x` sphere/FWHT instead of `Kx`)."""
        src: Optional[E8SphericalLinear] = getattr(self, "_shared_crystal_source", None)
        if self._frozen_packed is not None or (self.weight_sphere is None and src is None):
            return
        self.ensure_cached_quantized()

        self._defer_grad_active = True
        self._acc_grad_w_rot = (
            torch.zeros_like(self.weight_sphere, dtype=torch.float32)
            if (self.weight_sphere is not None and self.weight_sphere.requires_grad)
            else None
        )
        self._acc_grad_w_exp = (
            torch.zeros((), dtype=torch.int32, device=self.weight_sphere.device)
            if self._acc_grad_w_rot is not None
            else None
        )
        self._acc_grad_tau = (
            torch.zeros_like(self.tau_base, dtype=torch.float32)
            if (self.tau_base is not None and self.tau_base.requires_grad)
            else None
        )
        self._acc_grad_tau_exp = (
            torch.zeros((), dtype=torch.int32, device=self.tau_base.device)
            if self._acc_grad_tau is not None
            else None
        )
        if self.scar_rank > 0 and self.a_scar is not None and self.b_scar is not None and self.gamma_scar is not None:
            with torch.no_grad():
                self._cached_a_t, _ = quantize_ternary_ste(self.a_scar.detach().float())
                self._cached_b_t, _ = quantize_ternary_ste(self.b_scar.detach().float())
            self._acc_grad_a_t = (
                torch.zeros_like(self.a_scar, dtype=torch.float32) if self.a_scar.requires_grad else None
            )
            self._acc_grad_a_exp = (
                torch.zeros((), dtype=torch.int32, device=self.a_scar.device)
                if self._acc_grad_a_t is not None
                else None
            )
            self._acc_grad_b_t = (
                torch.zeros_like(self.b_scar, dtype=torch.float32) if self.b_scar.requires_grad else None
            )
            self._acc_grad_b_exp = (
                torch.zeros((), dtype=torch.int32, device=self.b_scar.device)
                if self._acc_grad_b_t is not None
                else None
            )
            self._acc_grad_gamma = (
                torch.zeros_like(self.gamma_scar, dtype=torch.float32) if self.gamma_scar.requires_grad else None
            )
            self._acc_grad_gamma_exp = (
                torch.zeros((), dtype=torch.int32, device=self.gamma_scar.device)
                if self._acc_grad_gamma is not None
                else None
            )
        else:
            self._acc_grad_a_t = None
            self._acc_grad_b_t = None
            self._acc_grad_gamma = None
            self._acc_grad_a_exp = None
            self._acc_grad_b_exp = None
            self._acc_grad_gamma_exp = None

    @torch.no_grad()
    def forward_cached_for_analytic_bwd(
        self, x_unit_2d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Zero-autograd `BF16` Tensor-Core forward returning `(y_2d, x_rot_2d, xa_2d, y_scar_unscaled_2d)`."""
        dev = x_unit_2d.device
        if self._frozen_packed is not None:
            pk = self._frozen_packed
            c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
            tau_pk_t, gam_pk_t = pk.resolved_scalar_tensors(dev)
            tau_t = self.tau_base.detach().float() if self.tau_base is not None else tau_pk_t
            fast_ba: Optional[Tuple[torch.Tensor, torch.Tensor]] = getattr(self, "_fast_plasticity_ba", None)
            if dev.type == "mps":
                if _MSL_SUPPORTED and x_unit_2d.dtype in _MSL_FLOAT_DTYPES and self.in_features % 64 == 0:
                    has_scar: bool = (
                        self.scar_rank > 0
                        and a_pk.numel() > 0
                        and (pk._gamma_dev_override is not None or abs(pk._gamma_scar_host) > 0.0)
                    )
                    ap_arg = fast_ba[1] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
                    bp_arg = fast_ba[0] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
                    y_msl, x_rot = msl_e8_fwht64_ternary_vernier_fwd(
                        x_unit_2d,
                        c_u8,
                        a_pk if has_scar else None,
                        b_pk if has_scar else None,
                        tau_t,
                        gam_pk_t if has_scar else 0.0,
                        ap_f16=ap_arg,
                        bp_f16=bp_arg,
                        lut_e8=self.lut_e8,
                    )
                    return y_msl, x_rot, None, None
            xf = x_unit_2d.float()
            x_rot = fwht64_rademacher(xf, self.signs.to(dev), inverse=False)
            scale_w = tau_t * (1.0 / math.sqrt(float(self.in_features)))
            if dev.type == "cuda":
                w_rot_tc = pk.resolved_w_rot_bf16(dev, self.lut_e8)
                y_base = _cuda_tc_gemm_f32(x_rot, w_rot_tc.T, a_is_2e_scaled=False, b_is_bounded=True) * scale_w
            else:
                w_q_rot = self.lut_e8.to(dev)[c_u8.long()].reshape(self.out_features, self.in_features)
                y_base = (x_rot @ w_q_rot.T) * scale_w
            if fast_ba is not None:
                bp_f, ap_f = fast_ba[0].to(dev).float(), fast_ba[1].to(dev).float()
                y_base = y_base + tau_t * ((xf @ ap_f.T) @ bp_f.T)
            if self.scar_rank > 0 and a_pk.numel() > 0 and (pk._gamma_dev_override is not None or abs(pk._gamma_scar_host) > 0.0):
                at, bt = pk.resolved_ab_f32(dev)
                xa = xf @ at.T
                ys = xa @ bt.T
                sc_s = gam_pk_t / math.sqrt(float(self.in_features * max(1, self.scar_rank)))
                return y_base + ys * sc_s, x_rot, xa, ys
            return y_base, x_rot, None, None

        frozen_shared = self._resolve_frozen_crystal(dev) if dev.type == "mps" else None
        if frozen_shared is not None and _MSL_SUPPORTED and x_unit_2d.dtype in _MSL_FLOAT_DTYPES and self.in_features % 64 == 0:
            pk_s, tau_s = frozen_shared
            c_u8, _, _ = pk_s.resolved_tensors(dev)
            y_base, x_rot = msl_e8_fwht64_ternary_vernier_fwd(
                x_unit_2d, c_u8, None, None, tau_s, 0.0, lut_e8=self.lut_e8
            )
            if (
                self.scar_rank > 0
                and self.a_scar is not None
                and self.b_scar is not None
                and self.gamma_scar is not None
            ):
                if self._cached_a_t is not None and self._cached_b_t is not None:
                    a_t, b_t = self._cached_a_t, self._cached_b_t
                else:
                    a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
                    b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
                xf = x_unit_2d.float()
                xa = xf @ a_t.T
                ys = xa @ b_t.T
                scale_s = self.gamma_scar.detach().float() / math.sqrt(float(self.in_features * max(1, self.scar_rank)))
                return y_base + ys * scale_s, x_rot, xa, ys
            return y_base, x_rot, None, None

        w_q_rot, w_q_rot_bf16, tau_ref = self._active_crystal()
        xf = x_unit_2d.float()
        x_rot = fwht64_rademacher(xf, self.signs, inverse=False)
        inv_sqrt_i = 1.0 / math.sqrt(float(self.in_features))
        scale_w = tau_ref.detach().float() * inv_sqrt_i
        if xf.device.type == "cuda" and w_q_rot_bf16 is not None:
            y_base = _cuda_tc_gemm_f32(x_rot, w_q_rot_bf16.T, a_is_2e_scaled=False, b_is_bounded=True) * scale_w
        else:
            y_base = (x_rot @ w_q_rot.T) * scale_w

        if (
            self.scar_rank > 0
            and self.a_scar is not None
            and self.b_scar is not None
            and self.gamma_scar is not None
        ):
            if self._cached_a_t is not None and self._cached_b_t is not None:
                a_t, b_t = self._cached_a_t, self._cached_b_t
            else:
                a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
                b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
            xa = xf @ a_t.T
            ys = xa @ b_t.T
            scale_s = self.gamma_scar.detach().float() / math.sqrt(float(self.in_features * max(1, self.scar_rank)))
            return y_base + ys * scale_s, x_rot, xa, ys
        return y_base, x_rot, None, None

    @torch.no_grad()
    def _analytic_bwd_core(
        self,
        gy_2d: torch.Tensor,
        xf_2d: torch.Tensor,
        x_rot_2d: torch.Tensor,
        xa_2d: Optional[torch.Tensor],
        ys_2d: Optional[torch.Tensor],
        w_q_rot: torch.Tensor,
        w_q_rot_bf16: Optional[torch.Tensor],
        tau_val: torch.Tensor,
        a_t: Optional[torch.Tensor],
        b_t: Optional[torch.Tensor],
        gam_val: torch.Tensor,
        x_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if gy_2d.numel() == 0 or self.out_features == 0 or self.in_features == 0:
            return gy_2d.new_zeros((gy_2d.shape[0], self.in_features))
        dev = gy_2d.device
        fmax_x = torch.finfo(x_dtype).max
        inv_sqrt_i = 1.0 / math.sqrt(float(self.in_features))
        signs_d = self.signs.to(dev)

        gy_r_s, e_gy_r, iz_gy_r = _scale_rows_2e(gy_2d.detach().float())
        tau_s, e_tau, iz_tau = _scale_global_2e(tau_val.detach().float())

        if dev.type == "cuda" and w_q_rot_bf16 is not None:
            grad_xr_r_s = _cuda_tc_gemm_f32(gy_r_s, w_q_rot_bf16, a_is_2e_scaled=True, b_is_bounded=True)
        else:
            grad_xr_r_s = gy_r_s @ w_q_rot

        gx_rot_s = fwht64_rademacher(grad_xr_r_s * (tau_s * inv_sqrt_i), signs_d, inverse=True)

        if (self._acc_grad_w_rot is not None or self._acc_grad_tau is not None) and x_rot_2d.numel() > 0:
            xr_r_s, e_xr_r, iz_xr_r = _scale_rows_2e(x_rot_2d.detach().float())
            if self._acc_grad_w_rot is not None:
                gy_w, xr_w, e_gw_max, has_gw = _align_outer_pair_2e(gy_r_s, e_gy_r, iz_gy_r, xr_r_s, e_xr_r, iz_xr_r)
                if dev.type == "cuda" and w_q_rot_bf16 is not None:
                    gw_rot_s = _cuda_tc_outer_f32(gy_w, xr_w)
                else:
                    gw_rot_s = gy_w.T @ xr_w
                gw_rot_s = torch.where(has_gw, gw_rot_s, torch.zeros_like(gw_rot_s))
                if self._acc_grad_w_exp is None:
                    self._acc_grad_w_exp = torch.zeros((), dtype=torch.int32, device=dev)
                _accumulate_scaled_2e(self._acc_grad_w_rot, self._acc_grad_w_exp, gw_rot_s, e_gw_max)
            if self._acc_grad_tau is not None:
                dots_tau_s = (grad_xr_r_s * xr_r_s).sum(dim=-1)
                sum_tau_s, e_tau_sum = _combine_row_dots_2e(
                    dots_tau_s, (e_gy_r + e_xr_r).squeeze(-1), (iz_gy_r | iz_xr_r).squeeze(-1)
                )
                if self._acc_grad_tau_exp is None:
                    self._acc_grad_tau_exp = torch.zeros((), dtype=torch.int32, device=dev)
                _accumulate_scaled_2e(
                    self._acc_grad_tau,
                    self._acc_grad_tau_exp,
                    (sum_tau_s * inv_sqrt_i).reshape_as(self._acc_grad_tau),
                    e_tau_sum,
                )

        if self.scar_rank > 0 and a_t is not None and b_t is not None and a_t.numel() > 0 and b_t.numel() > 0:
            scale_s_u = 1.0 / math.sqrt(float(self.in_features * max(1, self.scar_rank)))
            gam_s, e_gam, iz_gam = _scale_global_2e(gam_val.detach().float())
            sc_s_scaled = gam_s * scale_s_u
            if dev.type == "cuda":
                tc_dt = _cuda_tc_dtype(dev)
                g_xa_r_s = _cuda_tc_gemm_f32(gy_r_s, b_t.to(tc_dt), a_is_2e_scaled=True, b_is_bounded=True) * sc_s_scaled
                gx_scar_s = _cuda_tc_gemm_f32(g_xa_r_s, a_t.to(tc_dt), a_is_2e_scaled=False, b_is_bounded=True)
            else:
                g_xa_r_s = (gy_r_s @ b_t) * sc_s_scaled
                gx_scar_s = g_xa_r_s @ a_t

            if self._acc_grad_b_t is not None and xa_2d is not None and xa_2d.numel() > 0:
                xa_r_s, e_xa_r, iz_xa_r = _scale_rows_2e(xa_2d.detach().float())
                gy_b, xa_b, e_gb_max, has_gb = _align_outer_pair_2e(gy_r_s, e_gy_r, iz_gy_r, xa_r_s, e_xa_r, iz_xa_r)
                if dev.type == "cuda":
                    gb_s = _cuda_tc_outer_f32(gy_b, xa_b) * sc_s_scaled
                else:
                    gb_s = (gy_b.T @ xa_b) * sc_s_scaled
                gb_s = torch.where(has_gb & (~iz_gam), gb_s, torch.zeros_like(gb_s))
                if self._acc_grad_b_exp is None:
                    self._acc_grad_b_exp = torch.zeros((), dtype=torch.int32, device=dev)
                _accumulate_scaled_2e(self._acc_grad_b_t, self._acc_grad_b_exp, gb_s, e_gb_max + e_gam)

            if self._acc_grad_a_t is not None and xf_2d.numel() > 0:
                xf_r_s, e_xf_r, iz_xf_r = _scale_rows_2e(xf_2d.detach().float())
                gxa_a, xf_a, e_ga_max, has_ga = _align_outer_pair_2e(
                    g_xa_r_s, e_gy_r + e_gam, iz_gy_r | iz_gam, xf_r_s, e_xf_r, iz_xf_r
                )
                if dev.type == "cuda":
                    ga_s = _cuda_tc_outer_f32(gxa_a, xf_a)
                else:
                    ga_s = gxa_a.T @ xf_a
                ga_s = torch.where(has_ga, ga_s, torch.zeros_like(ga_s))
                if self._acc_grad_a_exp is None:
                    self._acc_grad_a_exp = torch.zeros((), dtype=torch.int32, device=dev)
                _accumulate_scaled_2e(self._acc_grad_a_t, self._acc_grad_a_exp, ga_s, e_ga_max)

            if self._acc_grad_gamma is not None and ys_2d is not None and ys_2d.numel() > 0:
                ys_r_s, e_ys_r, iz_ys_r = _scale_rows_2e(ys_2d.detach().float())
                dots_gam_s = (gy_r_s * ys_r_s).sum(dim=-1)
                sum_gam_s, e_gam_sum = _combine_row_dots_2e(
                    dots_gam_s, (e_gy_r + e_ys_r).squeeze(-1), (iz_gy_r | iz_ys_r).squeeze(-1)
                )
                if self._acc_grad_gamma_exp is None:
                    self._acc_grad_gamma_exp = torch.zeros((), dtype=torch.int32, device=dev)
                _accumulate_scaled_2e(
                    self._acc_grad_gamma,
                    self._acc_grad_gamma_exp,
                    (sum_gam_s * scale_s_u).reshape_as(self._acc_grad_gamma),
                    e_gam_sum,
                )

            e_comb = torch.where(
                iz_tau,
                torch.where(iz_gam, torch.zeros_like(e_tau), e_gam),
                torch.where(iz_gam, e_tau, torch.maximum(e_tau, e_gam)),
            )
            t_rot = torch.where(iz_tau, torch.zeros_like(gx_rot_s), _scale_by_pow2_2step(gx_rot_s, e_tau - e_comb))
            t_scar = torch.where(iz_gam, torch.zeros_like(gx_scar_s), _scale_by_pow2_2step(gx_scar_s, e_gam - e_comb))
            grad_x = _scale_by_pow2_3step(t_rot + t_scar, e_gy_r + e_comb)
            return torch.where(iz_gy_r | (iz_tau & iz_gam), torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x)

        grad_x = _scale_by_pow2_3step(gx_rot_s, e_gy_r + e_tau)
        return torch.where(iz_gy_r | iz_tau, torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x)

    @torch.no_grad()
    def accumulate_analytic_bwd(
        self,
        gy_2d: torch.Tensor,
        xf_2d: torch.Tensor,
        x_rot_2d: torch.Tensor,
        xa_2d: Optional[torch.Tensor],
        ys_2d: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Zero-autograd `BF16` Tensor-Core backward accumulating deferred weight grads & returning `grad_xf_2d`."""
        if gy_2d.numel() == 0 or self.out_features == 0 or self.in_features == 0:
            return gy_2d.new_zeros((gy_2d.shape[0], self.in_features))
        dev = gy_2d.device
        if self._frozen_packed is not None:
            pk = self._frozen_packed
            c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
            tau_pk_t, gam_pk_t = pk.resolved_scalar_tensors(dev)
            tau_t = self.tau_base.detach().float() if self.tau_base is not None else tau_pk_t
            fast_ba_b: Optional[Tuple[torch.Tensor, torch.Tensor]] = getattr(self, "_fast_plasticity_ba", None)
            if dev.type == "mps":
                if _MSL_SUPPORTED and gy_2d.dtype in _MSL_FLOAT_DTYPES and self.in_features % 64 == 0:
                    fmax_x = torch.finfo(gy_2d.dtype).max
                    gy_r_s, e_gy_r, iz_gy_r = _scale_rows_2e(gy_2d.detach().float())
                    tau_s, e_tau, iz_tau = _scale_global_2e(tau_t)
                    has_scar: bool = (
                        self.scar_rank > 0
                        and a_pk.numel() > 0
                        and (pk._gamma_dev_override is not None or abs(pk._gamma_scar_host) > 0.0)
                    )
                    ap_arg = fast_ba_b[1] if (fast_ba_b is not None and fast_ba_b[0].numel() > 0) else None
                    bp_arg = fast_ba_b[0] if (fast_ba_b is not None and fast_ba_b[0].numel() > 0) else None
                    if has_scar:
                        gam_s, e_gam, iz_gam = _scale_global_2e(gam_pk_t)
                        grad_x = msl_e8_fwht64_ternary_vernier_bwd_x(
                            gy_r_s,
                            c_u8,
                            a_pk,
                            b_pk,
                            torch.where(iz_tau, torch.zeros_like(tau_s), tau_s),
                            torch.where(iz_gam, torch.zeros_like(gam_s), gam_s),
                            ap_f16=ap_arg,
                            bp_f16=bp_arg,
                            e_tau=torch.where(iz_tau, e_gam, e_tau),
                            e_gam=torch.where(iz_gam, e_tau, e_gam),
                            e_x=e_gy_r,
                            lut_e8=self.lut_e8,
                        )
                        return torch.where(iz_gy_r | (iz_tau & iz_gam), torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x).to(gy_2d.dtype)
                    grad_x = msl_e8_fwht64_ternary_vernier_bwd_x(
                        gy_r_s,
                        c_u8,
                        None,
                        None,
                        tau_s,
                        0.0,
                        ap_f16=ap_arg,
                        bp_f16=bp_arg,
                        e_tau=e_tau,
                        e_x=e_gy_r,
                        lut_e8=self.lut_e8,
                    )
                    return torch.where(iz_gy_r | iz_tau, torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x).to(gy_2d.dtype)

            inv_sqrt_i = 1.0 / math.sqrt(float(self.in_features))
            fmax_x = torch.finfo(gy_2d.dtype).max
            gy_r_s, e_gy_r, iz_gy_r = _scale_rows_2e(gy_2d.detach().float())
            tau_s, e_tau, iz_tau = _scale_global_2e(tau_t)
            if dev.type == "cuda":
                w_rot_tc = pk.resolved_w_rot_bf16(dev, self.lut_e8)
                grad_xr_s = _cuda_tc_gemm_f32(gy_r_s, w_rot_tc, a_is_2e_scaled=True, b_is_bounded=True) * (
                    tau_s * inv_sqrt_i
                )
            else:
                w_q_rot = self.lut_e8.to(dev)[c_u8.long()].reshape(self.out_features, self.in_features)
                grad_xr_s = (gy_r_s @ w_q_rot) * (tau_s * inv_sqrt_i)
            gx_base_s = fwht64_rademacher(grad_xr_s, self.signs.to(dev), inverse=True)
            if fast_ba_b is not None and fast_ba_b[0].numel() > 0:
                bp_f, ap_f = fast_ba_b[0].to(dev).float(), fast_ba_b[1].to(dev).float()
                gx_base_s = gx_base_s + tau_s * ((gy_r_s @ bp_f) @ ap_f)
            if self.scar_rank > 0 and a_pk.numel() > 0 and (pk._gamma_dev_override is not None or abs(pk._gamma_scar_host) > 0.0):
                at, bt = pk.resolved_ab_f32(dev)
                scale_s_u = 1.0 / math.sqrt(float(self.in_features * max(1, self.scar_rank)))
                gam_s, e_gam, iz_gam = _scale_global_2e(gam_pk_t)
                gx_scar_s = ((gy_r_s @ bt) @ at) * (gam_s * scale_s_u)
                e_comb = torch.where(
                    iz_tau,
                    torch.where(iz_gam, torch.zeros_like(e_tau), e_gam),
                    torch.where(iz_gam, e_tau, torch.maximum(e_tau, e_gam)),
                )
                t_base = torch.where(iz_tau, torch.zeros_like(gx_base_s), _scale_by_pow2_2step(gx_base_s, e_tau - e_comb))
                t_scar = torch.where(iz_gam, torch.zeros_like(gx_scar_s), _scale_by_pow2_2step(gx_scar_s, e_gam - e_comb))
                grad_x = _scale_by_pow2_3step(t_base + t_scar, e_gy_r + e_comb)
                return torch.where(iz_gy_r | (iz_tau & iz_gam), torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x)
            grad_x = _scale_by_pow2_3step(gx_base_s, e_gy_r + e_tau)
            return torch.where(iz_gy_r | iz_tau, torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x)

        frozen_shared = self._resolve_frozen_crystal(dev) if dev.type == "mps" else None
        if (
            frozen_shared is not None
            and _MSL_SUPPORTED
            and gy_2d.dtype in _MSL_FLOAT_DTYPES
            and self.in_features % 64 == 0
        ):
            pk_s, tau_s_val = frozen_shared
            c_u8, _, _ = pk_s.resolved_tensors(dev)
            fmax_x = torch.finfo(gy_2d.dtype).max
            gy_r_s, e_gy_r, iz_gy_r = _scale_rows_2e(gy_2d.detach().float())
            tau_s, e_tau, iz_tau = _scale_global_2e(tau_s_val)
            gx_base = msl_e8_fwht64_ternary_vernier_bwd_x(
                gy_r_s,
                c_u8,
                None,
                None,
                torch.where(iz_tau, torch.zeros_like(tau_s), tau_s),
                0.0,
                e_tau=e_tau,
                e_x=e_gy_r,
                lut_e8=self.lut_e8,
            )
            gx_base = torch.where(iz_gy_r | iz_tau, torch.zeros_like(gx_base), gx_base)
            has_scar_sh = (
                self.scar_rank > 0
                and self.a_scar is not None
                and self.b_scar is not None
                and self.gamma_scar is not None
            )
            if has_scar_sh:
                assert self.a_scar is not None and self.b_scar is not None and self.gamma_scar is not None
                if self._cached_a_t is not None and self._cached_b_t is not None:
                    a_t, b_t = self._cached_a_t, self._cached_b_t
                else:
                    a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
                    b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
                gam_val = self.gamma_scar.detach().float()
                scale_s_u = 1.0 / math.sqrt(float(self.in_features * max(1, self.scar_rank)))
                gam_s, e_gam, iz_gam = _scale_global_2e(gam_val)
                sc_s_scaled = gam_s * scale_s_u
                g_xa_r_s = (gy_r_s @ b_t) * sc_s_scaled
                gx_scar_s = g_xa_r_s @ a_t
                if self._acc_grad_b_t is not None and xa_2d is not None and xa_2d.numel() > 0:
                    xa_r_s, e_xa_r, iz_xa_r = _scale_rows_2e(xa_2d.detach().float())
                    gy_b, xa_b, e_gb_max, has_gb = _align_outer_pair_2e(gy_r_s, e_gy_r, iz_gy_r, xa_r_s, e_xa_r, iz_xa_r)
                    gb_s = (gy_b.T @ xa_b) * sc_s_scaled
                    gb_s = torch.where(has_gb & (~iz_gam), gb_s, torch.zeros_like(gb_s))
                    if self._acc_grad_b_exp is None:
                        self._acc_grad_b_exp = torch.zeros((), dtype=torch.int32, device=dev)
                    _accumulate_scaled_2e(self._acc_grad_b_t, self._acc_grad_b_exp, gb_s, e_gb_max + e_gam)
                if self._acc_grad_a_t is not None and xf_2d.numel() > 0:
                    xf_r_s, e_xf_r, iz_xf_r = _scale_rows_2e(xf_2d.detach().float())
                    gxa_a, xf_a, e_ga_max, has_ga = _align_outer_pair_2e(
                        g_xa_r_s, e_gy_r + e_gam, iz_gy_r | iz_gam, xf_r_s, e_xf_r, iz_xf_r
                    )
                    ga_s = gxa_a.T @ xf_a
                    ga_s = torch.where(has_ga, ga_s, torch.zeros_like(ga_s))
                    if self._acc_grad_a_exp is None:
                        self._acc_grad_a_exp = torch.zeros((), dtype=torch.int32, device=dev)
                    _accumulate_scaled_2e(self._acc_grad_a_t, self._acc_grad_a_exp, ga_s, e_ga_max)
                if self._acc_grad_gamma is not None and ys_2d is not None and ys_2d.numel() > 0:
                    ys_r_s, e_ys_r, iz_ys_r = _scale_rows_2e(ys_2d.detach().float())
                    dots_gam_s = (gy_r_s * ys_r_s).sum(dim=-1)
                    sum_gam_s, e_gam_sum = _combine_row_dots_2e(
                        dots_gam_s, (e_gy_r + e_ys_r).squeeze(-1), (iz_gy_r | iz_ys_r).squeeze(-1)
                    )
                    if self._acc_grad_gamma_exp is None:
                        self._acc_grad_gamma_exp = torch.zeros((), dtype=torch.int32, device=dev)
                    _accumulate_scaled_2e(
                        self._acc_grad_gamma,
                        self._acc_grad_gamma_exp,
                        (sum_gam_s * scale_s_u).reshape_as(self._acc_grad_gamma),
                        e_gam_sum,
                    )
                gx_scar = _scale_by_pow2_3step(gx_scar_s, e_gy_r + e_gam)
                gx_scar = torch.where(iz_gy_r | iz_gam, torch.zeros_like(gx_scar), gx_scar)
                gx_tot = torch.where(iz_tau, gx_scar, torch.where(iz_gam, gx_base, gx_base + gx_scar))
                return gx_tot.clamp(-fmax_x, fmax_x).to(gy_2d.dtype)
            return gx_base.clamp(-fmax_x, fmax_x).to(gy_2d.dtype)

        w_q_rot, w_q_rot_bf16, tau_ref = self._active_crystal()
        has_scar = (
            self.scar_rank > 0
            and self.a_scar is not None
            and self.b_scar is not None
            and self.gamma_scar is not None
        )
        if has_scar:
            if self._cached_a_t is not None and self._cached_b_t is not None:
                a_t, b_t = self._cached_a_t, self._cached_b_t
            else:
                assert self.a_scar is not None and self.b_scar is not None
                a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
                b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
        else:
            a_t, b_t = None, None
        gam_val = self.gamma_scar.detach().float() if has_scar and self.gamma_scar is not None else gy_2d.new_zeros(())
        return self._analytic_bwd_core(
            gy_2d=gy_2d,
            xf_2d=xf_2d,
            x_rot_2d=x_rot_2d,
            xa_2d=xa_2d,
            ys_2d=ys_2d,
            w_q_rot=w_q_rot,
            w_q_rot_bf16=w_q_rot_bf16,
            tau_val=tau_ref,
            a_t=a_t,
            b_t=b_t,
            gam_val=gam_val,
            x_dtype=gy_2d.dtype,
        )

    @torch.no_grad()
    def finalize_deferred_grad_pass(self) -> dict[int, torch.Tensor]:
        """Analytic closed-form inverse-FWHT + tangent projection onto `weight_sphere` (`0` autograd tape!)."""
        self._defer_grad_active = False
        out_grads: dict[int, torch.Tensor] = {}
        src: Optional[E8SphericalLinear] = getattr(self, "_shared_crystal_source", None)
        if self._frozen_packed is not None or (self.weight_sphere is None and src is None):
            return out_grads

        if (
            self._acc_grad_w_rot is not None
            and self.weight_sphere is not None
            and self.weight_sphere.requires_grad
            and self.tau_base is not None
        ):
            # Note: `(tau_base / sqrt_i) * sqrt_i === tau_base`!
            tau_val = self.tau_base.detach().float()
            tau_s, e_tau, iz_tau = _scale_global_2e(tau_val)
            g_wu_s = fwht64_rademacher(self._acc_grad_w_rot, self.signs, inverse=True) * tau_s
            w_exp = (
                self._acc_grad_w_exp
                if self._acc_grad_w_exp is not None
                else torch.zeros((), dtype=torch.int32, device=tau_val.device)
            )
            gw_out = _riemannian_sphere_tangent_pullback_2e(g_wu_s, self.weight_sphere, g_exp=w_exp + e_tau)
            out_grads[id(self.weight_sphere)] = torch.where(iz_tau, torch.zeros_like(gw_out), gw_out)

        if self._acc_grad_tau is not None and self.tau_base is not None and self.tau_base.requires_grad:
            tau_exp = (
                self._acc_grad_tau_exp
                if self._acc_grad_tau_exp is not None
                else torch.zeros((), dtype=torch.int32, device=self._acc_grad_tau.device)
            )
            fmax_tau = torch.finfo(self.tau_base.dtype).max
            out_grads[id(self.tau_base)] = (
                _scale_by_pow2_3step(self._acc_grad_tau, tau_exp).clamp(-fmax_tau, fmax_tau).to(self.tau_base.dtype)
            )
        if self._acc_grad_a_t is not None and self.a_scar is not None and self.a_scar.requires_grad:
            a_exp = (
                self._acc_grad_a_exp
                if self._acc_grad_a_exp is not None
                else torch.zeros((), dtype=torch.int32, device=self._acc_grad_a_t.device)
            )
            out_grads[id(self.a_scar)] = rational_c1_ternary_riemannian_pullback(
                self._acc_grad_a_t, self.a_scar, g_exp=a_exp
            )
        if self._acc_grad_b_t is not None and self.b_scar is not None and self.b_scar.requires_grad:
            b_exp = (
                self._acc_grad_b_exp
                if self._acc_grad_b_exp is not None
                else torch.zeros((), dtype=torch.int32, device=self._acc_grad_b_t.device)
            )
            out_grads[id(self.b_scar)] = rational_c1_ternary_riemannian_pullback(
                self._acc_grad_b_t, self.b_scar, g_exp=b_exp
            )
        if self._acc_grad_gamma is not None and self.gamma_scar is not None and self.gamma_scar.requires_grad:
            gam_exp = (
                self._acc_grad_gamma_exp
                if self._acc_grad_gamma_exp is not None
                else torch.zeros((), dtype=torch.int32, device=self._acc_grad_gamma.device)
            )
            fmax_gam = torch.finfo(self.gamma_scar.dtype).max
            out_grads[id(self.gamma_scar)] = (
                _scale_by_pow2_3step(self._acc_grad_gamma, gam_exp)
                .clamp(-fmax_gam, fmax_gam)
                .to(self.gamma_scar.dtype)
            )

        self._acc_grad_w_rot = None
        self._acc_grad_tau = None
        self._acc_grad_a_t = None
        self._acc_grad_b_t = None
        self._acc_grad_gamma = None
        self._acc_grad_w_exp = None
        self._acc_grad_tau_exp = None
        self._acc_grad_a_exp = None
        self._acc_grad_b_exp = None
        self._acc_grad_gamma_exp = None
        return out_grads

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._frozen_packed is not None:
            fast_ba: Optional[Tuple[torch.Tensor, torch.Tensor]] = getattr(self, "_fast_plasticity_ba", None)
            if x.device.type == "mps":
                if _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES and self.in_features % 64 == 0 and self.out_features > 0:
                    pk = self._frozen_packed
                    c_t, a_t_pk, b_t_pk = pk.resolved_tensors(x.device)
                    tau_pk_t, gam_pk_t = pk.resolved_scalar_tensors(x.device)
                    tau_t = self.tau_base.detach().float() if self.tau_base is not None else tau_pk_t
                    has_scar: bool = (
                        pk.scar_rank > 0
                        and a_t_pk.numel() > 0
                        and (abs(pk._gamma_scar_host) > 0.0 or pk._gamma_dev_override is not None)
                    )
                    ap_arg = fast_ba[1] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
                    bp_arg = fast_ba[0] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
                    y_msl, _ = msl_e8_fwht64_ternary_vernier_fwd(
                        x,
                        c_t,
                        a_t_pk if has_scar else None,
                        b_t_pk if has_scar else None,
                        tau_t,
                        gam_pk_t if has_scar else 0.0,
                        ap_f16=ap_arg,
                        bp_f16=bp_arg,
                        lut_e8=self.lut_e8,
                    )
                    return y_msl
            y_pk = self._frozen_packed.forward(x, self.lut_e8, self.signs, use_c_accel=True)
            if fast_ba is not None:
                dev_x = x.device
                xf_p = x.float()
                bp_f, ap_f = fast_ba[0].to(dev_x).float(), fast_ba[1].to(dev_x).float()
                tau_t = (
                    self.tau_base.detach().float()
                    if self.tau_base is not None
                    else self._frozen_packed.resolved_scalar_tensors(dev_x)[0]
                )
                y_pk = y_pk + (tau_t * ((xf_p @ ap_f.T) @ bp_f.T)).to(y_pk.dtype)
            return y_pk

        if self.out_features == 0:
            return x[..., :0].reshape(*x.shape[:-1], 0)
        if self.in_features == 0:
            return x.new_zeros((*x.shape[:-1], self.out_features))

        if x.device.type == "mps":
            frozen_shared = self._resolve_frozen_crystal(x.device)
            if frozen_shared is not None and _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES and self.in_features % 64 == 0:
                pk_s, tau_s = frozen_shared
                c_u8, _, _ = pk_s.resolved_tensors(x.device)
                y_msl, _ = msl_e8_fwht64_ternary_vernier_fwd(
                    x, c_u8, None, None, tau_s, 0.0, lut_e8=self.lut_e8
                )
                if (
                    self.scar_rank > 0
                    and self.a_scar is not None
                    and self.b_scar is not None
                    and self.gamma_scar is not None
                ):
                    dev = x.device
                    ng_key = (
                        self.a_scar._version,
                        self.b_scar._version,
                        self.a_scar.data_ptr(),
                        self.b_scar.data_ptr(),
                        self.scar_rank,
                        dev.type,
                        dev.index,
                    )
                    if (
                        self._cached_nograd_key != ng_key
                        or self._cached_a_t is None
                        or self._cached_b_t is None
                        or self._cached_a_t.device != dev
                    ):
                        self._cached_a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
                        self._cached_b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
                        self._cached_nograd_key = ng_key
                    xf = x.float()
                    scale_s = self.gamma_scar.detach() / math.sqrt(float(self.in_features * self.scar_rank))
                    y_msl = (y_msl.float() + ((xf @ self._cached_a_t.T) @ self._cached_b_t.T) * scale_s).to(x.dtype)
                return y_msl

        xf = x.float()
        sqrt_i = math.sqrt(float(self.in_features))
        inv_sqrt_i = 1.0 / sqrt_i
        w_q_rot, w_q_rot_bf16, tau_ref = self._active_crystal()
        dev = w_q_rot.device

        x_rot = fwht64_rademacher(xf, self.signs, inverse=False)

        tau_det = tau_ref.detach()
        if dev.type == "cuda" and w_q_rot_bf16 is not None:
            y = _cuda_tc_gemm_f32(x_rot, w_q_rot_bf16.T, a_is_2e_scaled=False, b_is_bounded=True) * (tau_det * inv_sqrt_i)
        else:
            y = (x_rot @ w_q_rot.T) * (tau_det * inv_sqrt_i)

        if self.scar_rank > 0 and self.a_scar is not None and self.b_scar is not None and self.gamma_scar is not None:
            ng_key = (
                self.a_scar._version,
                self.b_scar._version,
                self.a_scar.data_ptr(),
                self.b_scar.data_ptr(),
                self.scar_rank,
                dev.type,
                dev.index,
            )
            if (
                self._cached_nograd_key != ng_key
                or self._cached_a_t is None
                or self._cached_b_t is None
                or self._cached_a_t.device != dev
            ):
                self._cached_a_t, _ = quantize_ternary_pure(self.a_scar.detach().float())
                self._cached_b_t, _ = quantize_ternary_pure(self.b_scar.detach().float())
                self._cached_nograd_key = ng_key
            a_t = self._cached_a_t
            b_t = self._cached_b_t
            scale_s = self.gamma_scar.detach() / math.sqrt(float(self.in_features * self.scar_rank))
            y = y + ((xf @ a_t.T) @ b_t.T) * scale_s

        return y.to(x.dtype)

    @torch.no_grad()
    def freeze_to_packed(self) -> PackedE8TernaryMatrix:
        """Frees dense FP32 QAT weights and switches to `1.000 bpw` `scar_codec` execution on current device."""
        pk = self.to_packed(device=self.signs.device)
        self.load_frozen_packed(pk)
        return pk

    @torch.no_grad()
    def load_frozen_packed(self, pk: PackedE8TernaryMatrix) -> None:
        """Installs a pre-packed `1.000 bpw` E8 + 2-bit Ternary matrix and releases FP32 master parameters."""
        object.__setattr__(self, "_shared_crystal_source", None)
        if pk._mmap_views is None and self.signs.device.type in ("cuda", "mps"):
            pk.resolved_tensors(self.signs.device)
            pk.resolved_scalar_tensors(self.signs.device)
        self._frozen_packed = pk
        self.register_parameter("weight_sphere", None)
        self.register_parameter("tau_base", None)
        self.register_parameter("a_scar", None)
        self.register_parameter("b_scar", None)
        self.register_parameter("gamma_scar", None)

    @torch.no_grad()
    def to_packed(self, device: Optional[torch.device | str] = None) -> PackedE8TernaryMatrix:
        target_dev = torch.device("cpu") if device is None else torch.device(device)
        if self._frozen_packed is not None:
            fast_ba: Optional[Tuple[torch.Tensor, torch.Tensor]] = getattr(self, "_fast_plasticity_ba", None)
            if fast_ba is not None and fast_ba[0].numel() > 0 and float(fast_ba[0].abs().max().item()) > 0.0:
                upd_ref = getattr(self, "_fast_plasticity_updater_ref", None)
                upd = upd_ref() if upd_ref is not None else None
                if upd is not None:
                    upd.flush_fast_plasticity_(final_export=True)
                else:
                    raise RuntimeError("Call trainer.flush_fast_plasticity_() before exporting packed E8 container.")
            pk = self._frozen_packed
            if pk._mmap_views is None:
                c_t, a_t, b_t = pk.resolved_tensors(target_dev)
                if target_dev.type == "cpu":
                    if self.tau_base is not None:
                        tau_val = float(self.tau_base.detach().item())
                    elif pk._tau_dev_override is not None:
                        tau_val = float(pk._tau_dev_override.detach().item())
                    else:
                        tau_val = float(pk._tau_base_host)
                    gam_val = (
                        float(pk._gamma_dev_override.detach().item())
                        if pk._gamma_dev_override is not None
                        else float(pk._gamma_scar_host)
                    )
                    out_pk = PackedE8TernaryMatrix(
                        out_features=pk.out_features,
                        in_features=pk.in_features,
                        scar_rank=pk.scar_rank,
                        codes_u8=c_t.detach().clone(),
                        a_tern_packed=a_t.detach().clone(),
                        b_tern_packed=b_t.detach().clone(),
                        tau_base=tau_val,
                        gamma_scar=gam_val,
                    )
                else:
                    tau_pk_t, gam_pk_t = pk.resolved_scalar_tensors(target_dev)
                    out_pk = PackedE8TernaryMatrix(
                        out_features=pk.out_features,
                        in_features=pk.in_features,
                        scar_rank=pk.scar_rank,
                        codes_u8=c_t.detach().clone(),
                        a_tern_packed=a_t.detach().clone(),
                        b_tern_packed=b_t.detach().clone(),
                        tau_base=float(pk._tau_base_host),
                        gamma_scar=float(pk._gamma_scar_host),
                    )
                    out_pk._tau_dev_override = (
                        self.tau_base.detach().to(target_dev, dtype=torch.float32).reshape(())
                        if self.tau_base is not None
                        else tau_pk_t.detach().clone()
                    )
                    out_pk._gamma_dev_override = gam_pk_t.detach().clone()
                return out_pk
            return pk
        tau_dev_override: Optional[torch.Tensor] = None
        gam_dev_override: Optional[torch.Tensor] = None
        shared_src: Optional[E8SphericalLinear] = getattr(self, "_shared_crystal_source", None)
        if self.weight_sphere is None and shared_src is not None:
            while getattr(shared_src, "_shared_crystal_source", None) is not None:
                shared_src = getattr(shared_src, "_shared_crystal_source")
            if shared_src._frozen_packed is not None:
                pk_s = shared_src._frozen_packed
                c_u8, _, _ = pk_s.resolved_tensors(self.signs.device)
                codes = c_u8.detach().clone().to(torch.uint8)
                if target_dev.type == "cpu":
                    tau_val = (
                        float(shared_src.tau_base.detach().item())
                        if shared_src.tau_base is not None
                        else float(pk_s.tau_base)
                    )
                else:
                    tau_val = float(pk_s._tau_base_host)
                    tau_dev_override = (
                        shared_src.tau_base.detach().to(target_dev, dtype=torch.float32).reshape(())
                        if shared_src.tau_base is not None
                        else pk_s.resolved_scalar_tensors(target_dev)[0].detach().clone()
                    )
            elif shared_src.weight_sphere is not None and shared_src.tau_base is not None:
                pk_s = shared_src.to_packed(device=target_dev)
                codes = pk_s.codes_u8.detach().clone().to(torch.uint8)
                if target_dev.type == "cpu":
                    tau_val = float(pk_s.tau_base)
                else:
                    tau_val = float(pk_s._tau_base_host)
                    tau_dev_override = pk_s.resolved_scalar_tensors(target_dev)[0].detach().clone()
            else:
                raise RuntimeError("Shared crystal source has neither weight_sphere nor _frozen_packed.")
        elif self.weight_sphere is not None and self.tau_base is not None:
            w_unit = project_rows_to_unit_sphere(self.weight_sphere.float())
            sqrt_i = math.sqrt(float(self.in_features))
            w_rot = fwht64_rademacher(w_unit, self.signs, inverse=False) * sqrt_i
            codes = self._assign_e8_codes(w_rot).to(torch.uint8)
            if target_dev.type == "cpu":
                tau_val = float(self.tau_base.item())
            else:
                tau_val = 1.0
                tau_dev_override = self.tau_base.detach().to(target_dev, dtype=torch.float32).reshape(()).clone()
        else:
            raise RuntimeError("E8SphericalLinear has neither weight_sphere, _frozen_packed, nor _shared_crystal_source.")

        if self.scar_rank > 0 and self.a_scar is not None and self.b_scar is not None and self.gamma_scar is not None:
            _, a_i8 = quantize_ternary_ste(self.a_scar.float())
            _, b_i8 = quantize_ternary_ste(self.b_scar.float())
            a_pk = pack_ternary_2bit(a_i8)
            b_pk = pack_ternary_2bit(b_i8)
            if target_dev.type == "cpu":
                g_val = float(self.gamma_scar.item())
            else:
                g_val = 0.0
                gam_dev_override = self.gamma_scar.detach().to(target_dev, dtype=torch.float32).reshape(()).clone()
        else:
            a_pk = torch.zeros((0, self.in_features // 4), dtype=torch.uint8, device=codes.device)
            b_pk = torch.zeros((self.out_features, 0), dtype=torch.uint8, device=codes.device)
            g_val = 0.0

        out_pk = PackedE8TernaryMatrix(
            out_features=self.out_features,
            in_features=self.in_features,
            scar_rank=self.scar_rank,
            codes_u8=codes.to(target_dev),
            a_tern_packed=a_pk.to(target_dev),
            b_tern_packed=b_pk.to(target_dev),
            tau_base=tau_val,
            gamma_scar=g_val,
        )
        if tau_dev_override is not None:
            out_pk._tau_dev_override = tau_dev_override
        if gam_dev_override is not None:
            out_pk._gamma_dev_override = gam_dev_override
        return out_pk

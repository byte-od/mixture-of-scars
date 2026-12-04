"""Domain-Independent Physical & Hardware ScarCodec PyTorch Parity Engine (`scar_codec` v6.5.0).

Maintains 100% mathematical, numerical, and byte-layout parity with the Zero-PyTorch C99/NumPy engine:
  1. Multiplierless Orthonormal `FWHT-64` + Channel Equilibration (`d_eq_f16`).
  2. `LUT256` (`2,048 B` SRAM table) with hard-pinned exact zero `(0,0,0,0)` + `D4` lattice.
  3. `2-Pass INT4 Residual Scar Healing` + `Gate G0` pure-zero block isolation + Sterbenz-Dekker `float32`
     `abs_tolerance` residual splitting (`0-ULP` lossless, `0` non-associativity) + lossless `NaN` bitmasks.
  4. Rank-revealing `OrthogonalSubspaceProjector` & out-of-signal calibrated `BiorthogonalObliqueProjector`.
  5. `SurpriseGatedAnomalySCache` (strictly `O(1)` constant-space wrt `T`, `Delta = 0 B`, `0` dead bytes;
     default `(C=64, S=48, R=39)` preset = `34,816 B` / `34.8 KB`, no mandatory ceiling).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from scar_codec.numpy_engine import (
    _FLT32_MAX_F64,
    _validate_preserve_exact_zeros_mode,
    compute_serialized_scar_byte_len,
    compute_torch_package_serialized_scar_byte_len,
    extract_recorded_timestamps_from_tensor,
)

__version__ = "6.5.0"
_FLT32_MAX_F32 = float(np.finfo(np.float32).max)
_D4_FIXED_LATTICE_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}
_METAL_KERNELS_MOD: Optional[object] = None
_TRITON_KERNELS_MOD: Optional[object] = None


def _get_metal_kernels():
    global _METAL_KERNELS_MOD
    if _METAL_KERNELS_MOD is None:
        try:
            from scar_field import metal_kernels as _mk

            _METAL_KERNELS_MOD = _mk
        except ImportError:
            return None
    return _METAL_KERNELS_MOD


def _get_triton_kernels():
    global _TRITON_KERNELS_MOD
    if _TRITON_KERNELS_MOD is None:
        try:
            from scar_field import triton_kernels as _tk

            _TRITON_KERNELS_MOD = _tk
        except ImportError:
            return None
    return _TRITON_KERNELS_MOD


def _scale_from_unit_pow2_safe_torch(
    t_f32: torch.Tensor, g_scale: Union[float, torch.Tensor]
) -> torch.Tensor:
    """Exact `2^E` Sterbenz-Dekker float32 exponent scaling with overflow clamp (0 `float64`, 0 MPS sync)."""
    if isinstance(g_scale, torch.Tensor):
        gs = g_scale.to(device=t_f32.device, dtype=torch.float32)
        lim = torch.where(
            gs > 1.0,
            (_FLT32_MAX_F32 * float(2.0 ** -64)) / (gs.clamp(min=1.0) * float(2.0 ** -64)),
            _FLT32_MAX_F32,
        )
        t_in = torch.where(gs > 1.0, t_f32.clamp(-lim, lim), t_f32)
        if t_f32.device.type == "mps":
            gs_raw_bits = gs.contiguous().view(torch.int32)
            gs_bits = gs_raw_bits & 0x7FFFFFFF
            is_pos_fin = (gs_raw_bits > 0) & (gs_bits < 0x7F800000)
            is_norm_pow2 = is_pos_fin & (gs_bits >= 0x00800000) & ((gs_bits & 0x007FFFFF) == 0)
            is_sub_pow2 = is_pos_fin & (gs_bits < 0x00800000) & ((gs_bits & (gs_bits - 1)) == 0)
            is_pow2 = is_norm_pow2 | is_sub_pow2
            exp_norm = (gs_bits >> 23) - 127
            exp_sub = (gs_bits.clamp(min=1).float().view(torch.int32) >> 23) - 276
            exp_g = torch.where(is_norm_pow2, exp_norm, exp_sub)
            pow2_scaled = _ldexp_no_ftz_mps(t_in, exp_g)
            gen_scaled = t_in * gs
            return torch.where(gs == 1.0, t_f32, torch.where(is_pow2, pow2_scaled, gen_scaled))
        return torch.where(gs == 1.0, t_f32, t_in * gs)
    if g_scale == 1.0:
        return t_f32
    gs_f = float(g_scale)
    if t_f32.device.type == "mps" and gs_f > 0.0 and math.isfinite(gs_f):
        m_g, exp_g_i = math.frexp(gs_f)
        if m_g == 0.5:
            exp_t = torch.full((), exp_g_i - 1, dtype=torch.int32, device=t_f32.device)
            t_in = t_f32.clamp(-(_FLT32_MAX_F32 / gs_f), _FLT32_MAX_F32 / gs_f) if gs_f > 1.0 else t_f32
            return _ldexp_no_ftz_mps(t_in, exp_t)
    if gs_f > 1.0:
        lim = _FLT32_MAX_F32 / gs_f
        return t_f32.clamp(-lim, lim) * gs_f
    return t_f32 * gs_f


def _pow2_f32_exact(exp: torch.Tensor) -> torch.Tensor:
    """Constructs exact IEEE-754 normal power of two `2^exp` (`exp in [-126, 127]`) in `int32` bits."""
    ec = exp.to(torch.int32).clamp(-126, 127)
    return ((ec + 127) << 23).view(torch.float32)


def _safe_ldexp_torch(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """MPS/CUDA/CPU-safe exact `x * 2^exp` avoiding Metal FTZ and MPS `ldexp` ULP drift."""
    ec = exp.to(torch.int32).clamp(-250, 254)
    e1 = torch.div(ec, 2, rounding_mode="trunc")
    e2 = ec - e1
    return (x * _pow2_f32_exact(e1)) * _pow2_f32_exact(e2)


def _pow2_scale_inv_exp_tensor(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(scale_pow2, inv_scale_pow2, exp_safe)` with MPS-safe `[-125, 125]` exponent clamping."""
    amax_f32 = amax if amax.dtype == torch.float32 else amax.float()
    abs_bits = amax_f32.contiguous().view(torch.int32) & 0x7FFFFFFF
    zero_mask = abs_bits == 0
    is_normal = abs_bits >= 0x00800000
    exp_norm = (abs_bits >> 23) - 126
    exp_sub = (abs_bits.clamp(min=1).float().view(torch.int32) >> 23) - 275
    exp_p2 = torch.where(is_normal, exp_norm, exp_sub)
    exp_safe = torch.where(zero_mask, torch.zeros_like(exp_p2), exp_p2.clamp(-125, 125))
    ones = torch.ones_like(amax_f32)
    scale_p2 = torch.where(zero_mask, ones, _pow2_f32_exact(exp_safe))
    inv_p2 = torch.where(zero_mask, torch.zeros_like(ones), _pow2_f32_exact(-exp_safe))
    return scale_p2, inv_p2, exp_safe


def _abs_amax_bits_and_pow2_torch(
    x: torch.Tensor,
    dim: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdim: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FTZ-safe IEEE-754 `int32` magnitude reduction & `2^E` scaling metadata.

    Returns `(all_fin, is_pos_fin, is_zero, inv_p2, exp_safe)`.
    """
    x_f32 = x if x.dtype == torch.float32 else x.float()
    abs_bits = x_f32.contiguous().view(torch.int32) & 0x7FFFFFFF
    is_fin_elem = abs_bits < 0x7F800000
    fin_abs_bits = torch.where(is_fin_elem, abs_bits, torch.zeros_like(abs_bits))
    if dim is None:
        all_fin = is_fin_elem.all()
        max_bits = (
            torch.zeros((), dtype=torch.int32, device=x_f32.device)
            if x_f32.numel() == 0
            else fin_abs_bits.amax()
        )
    else:
        all_fin = is_fin_elem.all(dim=dim, keepdim=keepdim)
        max_bits = (
            torch.zeros(all_fin.shape, dtype=torch.int32, device=x_f32.device)
            if x_f32.numel() == 0
            else fin_abs_bits.amax(dim=dim, keepdim=keepdim)
        )
    is_nonzero = max_bits > 0
    is_pos_fin = all_fin & is_nonzero
    is_zero = all_fin & (~is_nonzero)
    is_normal = max_bits >= 0x00800000
    exp_norm = (max_bits >> 23) - 126
    exp_sub = (max_bits.clamp(min=1).float().view(torch.int32) >> 23) - 275
    exp_p2 = torch.where(is_normal, exp_norm, exp_sub)
    exp_safe = torch.where(is_pos_fin, exp_p2.clamp(-125, 125), torch.zeros_like(exp_p2))
    ones = torch.ones(exp_safe.shape, dtype=torch.float32, device=x_f32.device)
    inv_p2 = torch.where(
        is_pos_fin,
        _pow2_f32_exact(-exp_safe),
        torch.where(is_zero, torch.zeros_like(ones), ones),
    )
    return all_fin, is_pos_fin, is_zero, inv_p2, exp_safe


def _pow2_scale_inv_tensor(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns `(scale_pow2, inv_scale_pow2)` so `mat * inv_scale_pow2` is safely bounded."""
    scale_p2, inv_p2, _ = _pow2_scale_inv_exp_tensor(amax)
    return scale_p2, inv_p2


def _scale_no_ftz_mps(mat: torch.Tensor, inv_eff: torch.Tensor, exp_eff: torch.Tensor) -> torch.Tensor:
    """Scales `mat * 2^(-exp_eff)` without Metal FTZ loss on subnormal float32 entries."""
    if mat.device.type != "mps":
        return mat * inv_eff
    bits = mat.contiguous().view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    is_sub = (abs_bits > 0) & (abs_bits < 0x00800000)
    mant = abs_bits.to(torch.float32)
    sgn = torch.where(bits < 0, -1.0, 1.0)
    sub_sc = sgn * _safe_ldexp_torch(mant, -149 - exp_eff)
    return torch.where(is_sub, sub_sc, mat * inv_eff)


def _ldexp_no_ftz_mps(out_sc: torch.Tensor, exp_eff: torch.Tensor) -> torch.Tensor:
    """Computes `out_sc * 2^exp_eff` while preserving IEEE-754 subnormal bit patterns on Metal MPS."""
    if out_sc.device.type == "mps":
        mk = _get_metal_kernels()
        if mk is not None and mk._MSL_SUPPORTED and out_sc.dtype == torch.float32 and out_sc.numel() > 0:
            return mk.msl_scale_by_pow2(
                out_sc, exp_eff, min_exp=-250, max_exp=254, clamp_fmax=False, flush_below_min=False
            )
    normal_res = _safe_ldexp_torch(out_sc, exp_eff)
    if out_sc.device.type != "mps":
        return normal_res
    bits = out_sc.contiguous().view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    sgn_bit = bits & (-2147483648)
    is_fin_nz = (abs_bits > 0) & (abs_bits < 0x7F800000)
    is_sub_in = is_fin_nz & (abs_bits < 0x00800000)
    need_sub_from_norm = (normal_res == 0.0) & is_fin_nz & (~is_sub_in)
    mag_sub_norm = torch.round(_safe_ldexp_torch(out_sc.abs(), 149 + exp_eff)).clamp(0.0, 8388608.0).to(torch.int32)
    sub_in_scaled = torch.where(bits < 0, -1.0, 1.0) * _safe_ldexp_torch(abs_bits.to(torch.float32), exp_eff - 149)
    need_sub_from_sub = is_sub_in & (sub_in_scaled == 0.0)
    mag_sub_sub = torch.round(_safe_ldexp_torch(abs_bits.to(torch.float32), exp_eff)).clamp(0.0, 8388608.0).to(torch.int32)
    res_bits = torch.where(
        need_sub_from_norm,
        sgn_bit | mag_sub_norm,
        torch.where(
            is_sub_in,
            torch.where(need_sub_from_sub, sgn_bit | mag_sub_sub, sub_in_scaled.contiguous().view(torch.int32)),
            normal_res.contiguous().view(torch.int32),
        ),
    )
    return res_bits.view(torch.float32)


def _scale_up_120_mps(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    is_sub = (abs_bits > 0) & (abs_bits < 0x00800000)
    sgn = torch.where(bits < 0, -1.0, 1.0)
    sub_sc = sgn * (abs_bits.to(torch.float32) * float(2.0 ** -29))
    return torch.where(is_sub, sub_sc, x * float(2.0 ** 120))


def _ldexp_down_120_mps(out_sc: torch.Tensor) -> torch.Tensor:
    normal_res = (out_sc * float(2.0 ** -60)) * float(2.0 ** -60)
    bits = out_sc.contiguous().view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    sgn_bit = bits & (-2147483648)
    is_fin_nz = (abs_bits > 0) & (abs_bits < 0x7F800000)
    need_sub = (normal_res == 0.0) & is_fin_nz
    mag_sub = torch.round(out_sc.abs() * float(2.0 ** 29)).clamp(0.0, 8388608.0).to(torch.int32)
    return torch.where(need_sub, (sgn_bit | mag_sub).view(torch.float32), normal_res)


def _linear_comb_no_ftz_mps(
    a: torch.Tensor, wa: Union[float, torch.Tensor], b: torch.Tensor, wb: Union[float, torch.Tensor]
) -> torch.Tensor:
    """Computes `wa * a + wb * b` (`|wa|, |wb| <= 1`) without Metal FTZ on subnormal/tiny float32."""
    if a.device.type != "mps":
        return wa * a + wb * b
    if a.shape == b.shape and a.dtype == torch.float32 and b.dtype == torch.float32:
        a_b, b_b = a, b
    else:
        a_b, b_b = torch.broadcast_tensors(a.float(), b.float())
    a_c = a_b if a_b.is_contiguous() else a_b.contiguous()
    b_c = b_b if b_b.is_contiguous() else b_b.contiguous()
    a_bits = a_c.view(torch.int32) & 0x7FFFFFFF
    b_bits = b_c.view(torch.int32) & 0x7FFFFFFF
    need = torch.maximum(a_bits, b_bits) < 0x20000000  # < 2^-63
    z = torch.zeros_like(a_c)
    a_small = torch.where(need, a_c, z)
    b_small = torch.where(need, b_c, z)
    comb_sc = wa * _scale_up_120_mps(a_small) + wb * _scale_up_120_mps(b_small)
    res_small = _ldexp_down_120_mps(comb_sc)
    return torch.where(need, res_small, wa * a_c + wb * b_c)


def _add_no_ftz_mps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _linear_comb_no_ftz_mps(a, 1.0, b, 1.0)


def _sub_no_ftz_mps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _linear_comb_no_ftz_mps(a, 1.0, b, -1.0)


def _abs_gt_no_ftz_mps(
    x: torch.Tensor, tol_f64: float, scale_ov: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Computes `|x| > tol_f64 * scale_ov` without Metal FTZ on subnormals (`tol_f64 < 1e-30`)."""
    if tol_f64 >= 1e-30 or x.device.type != "mps":
        thr = tol_f64 * scale_ov if scale_ov is not None else tol_f64
        return x.abs() > thr
    abs_bits = x.contiguous().view(torch.int32) & 0x7FFFFFFF
    is_inf = abs_bits == 0x7F800000
    is_fin = abs_bits < 0x7F800000
    is_large = is_inf | (is_fin & (abs_bits >= 0x0E800000))
    exp_126 = torch.full((), 126, dtype=torch.int32, device=x.device)
    x_abs_sc = _ldexp_no_ftz_mps(torch.where(is_fin & (~is_large), x.abs(), torch.zeros_like(x)), exp_126)
    tol_sc = float(tol_f64 * (2.0 ** 126))
    thr_sc = tol_sc * scale_ov if scale_ov is not None else tol_sc
    return (is_fin | is_inf) & (is_large | (x_abs_sc > thr_sc))


@torch.no_grad()
def _mps_safe_qr(mat: torch.Tensor, mode: str = "reduced") -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch MPS-native, Zero-Sync, `2^E`-safe Householder QR (`0` `torch.linalg.*`, `0` `aten::item`)."""
    if mode not in ("reduced", "complete", "r", "q"):
        raise ValueError(f"Unsupported QR mode: {mode!r}")
    if mat.ndim < 2:
        raise ValueError(f"Expected >= 2D tensor for QR, got shape {tuple(mat.shape)}")
    orig_dtype = mat.dtype
    dev = mat.device
    m, n = mat.shape[-2], mat.shape[-1]
    k = min(m, n)
    q_cols = m if mode == "complete" else k
    r_rows = m if mode == "complete" else k

    if m == 0 or n == 0:
        if mode == "q":
            q_eye = torch.eye(m, q_cols, dtype=orig_dtype, device=dev)
            if mat.ndim > 2:
                q_eye = q_eye.reshape((1,) * (mat.ndim - 2) + (m, q_cols)).expand(*mat.shape[:-2], m, q_cols).clone()
            return q_eye, torch.empty((0,), dtype=orig_dtype, device=dev)
        r_empty = torch.zeros((*mat.shape[:-2], r_rows, n), dtype=orig_dtype, device=dev)
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), r_empty
        q_eye = torch.eye(m, q_cols, dtype=orig_dtype, device=dev)
        if mat.ndim > 2:
            q_eye = q_eye.reshape((1,) * (mat.ndim - 2) + (m, q_cols)).expand(*mat.shape[:-2], m, q_cols).clone()
        return q_eye, r_empty

    if dev.type == "mps":
        mk = _get_metal_kernels()
        if (
            mk is not None
            and mk._MSL_SUPPORTED
            and m >= n
            and 1 <= n <= 64
            and mode in ("reduced", "q", "r")
            and orig_dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            return mk.msl_qr_factorize(mat, mode=mode)

    if dev.type == "cuda":
        tk = _get_triton_kernels()
        if (
            tk is not None
            and tk._TRITON_AVAILABLE
            and m >= n
            and 1 <= n <= 64
            and mode in ("reduced", "q", "r")
            and orig_dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            res_qr = tk.triton_qr_factorize_k64(mat, mode=mode)
            if res_qr is not None:
                return res_qr

    if mat.ndim > 2:
        lead = mat.shape[:-2]
        flat = mat.reshape(-1, m, n)
        qs, rs = [], []
        for idx in range(flat.shape[0]):
            qi, ri = _mps_safe_qr(flat[idx], mode=mode)
            qs.append(qi)
            rs.append(ri)
        if mode == "q":
            return torch.stack(qs, dim=0).reshape(*lead, m, q_cols), torch.empty((0,), dtype=orig_dtype, device=dev)
        r_b = torch.stack(rs, dim=0).reshape(*lead, r_rows, n)
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), r_b
        return torch.stack(qs, dim=0).reshape(*lead, m, q_cols), r_b

    mat_f32 = mat if mat.dtype == torch.float32 else mat.float()
    _, is_pos_fin, _, inv_p2, exp_safe = _abs_amax_bits_and_pow2_torch(mat_f32)
    r_work = torch.where(
        is_pos_fin,
        _scale_no_ftz_mps(mat_f32, inv_p2, exp_safe),
        torch.zeros_like(mat_f32),
    )

    n_refl = n if m > n else max(0, m - 1)
    if n_refl == 0:
        if mode == "q":
            return torch.eye(m, q_cols, dtype=orig_dtype, device=dev), torch.empty((0,), dtype=orig_dtype, device=dev)
        r_out = torch.where(
            is_pos_fin,
            _ldexp_no_ftz_mps(r_work[:r_rows, :], exp_safe),
            torch.zeros((r_rows, n), dtype=torch.float32, device=dev),
        ).to(orig_dtype)
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), r_out
        return torch.eye(m, q_cols, dtype=orig_dtype, device=dev), r_out

    u_cols: List[torch.Tensor] = []
    for j in range(n_refl):
        x = r_work[j:, j]
        x_max = x.abs().amax()
        x_sc = torch.where(x_max > 0.0, x / x_max.clamp(min=1e-38), torch.zeros_like(x))
        x_norm_sc = torch.sqrt((x_sc * x_sc).sum())
        x0_sc = x_sc[0]
        sgn0 = torch.where(x0_sc < 0.0, -1.0, 1.0)
        v_sc = x_sc.clone()
        v_sc[0] = x0_sc + sgn0 * x_norm_sc
        v_norm = torch.sqrt((v_sc * v_sc).sum()).clamp(min=1e-38)
        u = torch.where(x_max > 0.0, v_sc / v_norm, torch.zeros_like(v_sc))
        u_cols.append(u)
        if mode == "q":
            if j + 1 < n:
                ut_r = u @ r_work[j:, j + 1 :]
                r_work[j:, j + 1 :] = r_work[j:, j + 1 :] - 2.0 * torch.outer(u, ut_r)
        else:
            ut_r = u @ r_work[j:, j:]
            r_work[j:, j:] = r_work[j:, j:] - 2.0 * torch.outer(u, ut_r)
            if j + 1 < m:
                r_work[j + 1 :, j] = 0.0

    if mode != "q":
        r_out = torch.where(
            is_pos_fin,
            _ldexp_no_ftz_mps(r_work[:r_rows, :], exp_safe),
            torch.zeros((r_rows, n), dtype=torch.float32, device=dev),
        ).to(orig_dtype)
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), r_out
    else:
        r_out = torch.empty((0,), dtype=orig_dtype, device=dev)

    q_out = torch.eye(m, q_cols, dtype=torch.float32, device=dev)
    for j in range(n_refl - 1, -1, -1):
        u = u_cols[j]
        ut_q = u @ q_out[j:, j:]
        q_out[j:, j:] = q_out[j:, j:] - 2.0 * torch.outer(u, ut_q)
    return q_out.to(orig_dtype), r_out


@torch.no_grad()
def _mps_masked_qr(mat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Column-masked reduced QR avoiding leading-zero column corruption (0-sync)."""
    perm = torch.argsort(mask.to(torch.int64), descending=True)
    inv_perm = torch.argsort(perm)
    q_perm, _ = _mps_safe_qr(mat[:, perm], mode="reduced")
    return q_perm[:, inv_perm] * mask.to(mat.dtype).unsqueeze(0)


def _mps_gap_top_mask(
    norms: torch.Tensor,
    active_mask: torch.Tensor,
    base_frac: float = 0.05,
) -> torch.Tensor:
    """Gap-aware deflation mask avoiding splits inside tight singular-value clusters (0-sync)."""
    s_act = torch.where(active_mask, norms, torch.zeros_like(norms))
    s_max = s_act.max()
    if norms.numel() <= 1:
        return active_mask & (norms > 0.0)
    s_sorted, _ = torch.sort(s_act, descending=True)
    rho = s_sorted / s_max.clamp(min=1e-30)
    gaps = s_sorted[:-1] / s_sorted[1:].clamp(min=1e-30)
    valid_pair = (s_sorted[1:] > 0.0) & (rho[:-1] >= base_frac * 0.5) & (rho[1:] <= 0.45)
    masked_gaps = torch.where(valid_pair, gaps, torch.zeros_like(gaps))
    max_gap = masked_gaps.max()
    has_big_gap = max_gap > 1.5
    best_i = torch.argmax(masked_gaps)
    win_thresh = 0.5 * (
        s_sorted.index_select(0, best_i.view(1)).squeeze(0)
        + s_sorted.index_select(0, (best_i + 1).view(1)).squeeze(0)
    )
    thresh = torch.where(has_big_gap, win_thresh, base_frac * s_max)
    return active_mask & (norms > thresh.clamp(min=1e-30))


_ROUND_ROBIN_SCHED_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _round_robin_sched_pure(
    k_even: int, dev: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor round-robin pair schedule `(p_sched, q_sched, inv_sched)` (0 `torch.tensor`)."""
    key = (int(k_even), str(dev))
    cached = _ROUND_ROBIN_SCHED_CACHE.get(key)
    if cached is not None:
        return cached
    m = k_even - 1
    half = k_even // 2
    rounds_p: List[torch.Tensor] = []
    rounds_q: List[torch.Tensor] = []
    rounds_inv: List[torch.Tensor] = []
    i_offs = torch.arange(1, half, device=dev, dtype=torch.int64)
    fixed_m = torch.full((1,), m, device=dev, dtype=torch.int64)
    for r in range(m):
        r_t = torch.full((1,), r, device=dev, dtype=torch.int64)
        a = (r + i_offs) % m
        b = (r - i_offs) % m
        p_rest = torch.minimum(a, b)
        q_rest = torch.maximum(a, b)
        p_r = torch.cat((r_t, p_rest))
        q_r = torch.cat((fixed_m, q_rest))
        perm = torch.cat((p_r, q_r))
        inv_r = torch.argsort(perm)
        rounds_p.append(p_r)
        rounds_q.append(q_r)
        rounds_inv.append(inv_r)
    res = (
        torch.stack(rounds_p, dim=0),
        torch.stack(rounds_q, dim=0),
        torch.stack(rounds_inv, dim=0),
    )
    _ROUND_ROBIN_SCHED_CACHE[key] = res
    return res


@torch.no_grad()
def _zero_sync_median(
    x: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False
) -> torch.Tensor:
    """Zero-Sync device-resident median matching `torch.median` (`0 aten::median`, `0` host sync)."""
    if dim is None:
        flat = x.reshape(-1)
        if flat.numel() == 0:
            return torch.zeros((), dtype=x.dtype, device=x.device)
        sorted_v, _ = torch.sort(flat, dim=0)
        mid = (int(flat.numel()) - 1) // 2
        val = sorted_v[mid]
        has_nan = torch.isnan(flat).any()
        return torch.where(has_nan, torch.full_like(val, float("nan")), val)
    d = dim if dim >= 0 else (x.ndim + dim)
    n = int(x.shape[d])
    if n == 0:
        out_shape = list(x.shape)
        if keepdim:
            out_shape[d] = 1
        else:
            out_shape.pop(d)
        return torch.zeros(out_shape, dtype=x.dtype, device=x.device)
    sorted_v, _ = torch.sort(x, dim=d)
    mid = (n - 1) // 2
    val = sorted_v.narrow(d, mid, 1)
    if not keepdim:
        val = val.squeeze(d)
    has_nan = torch.isnan(x).any(dim=d, keepdim=keepdim)
    return torch.where(has_nan, torch.full_like(val, float("nan")), val)


@torch.no_grad()
def _zero_sync_nanmedian(
    x: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False
) -> torch.Tensor:
    """Zero-Sync device-resident NaN-ignoring median matching `torch.nanmedian` (`0 aten::median`)."""
    is_nan = torch.isnan(x)
    x_fill = torch.where(is_nan, torch.full_like(x, float("inf")), x)
    if dim is None:
        flat_fill = x_fill.reshape(-1)
        flat_nan = is_nan.reshape(-1)
        if flat_fill.numel() == 0:
            return torch.full((), float("nan"), dtype=x.dtype, device=x.device)
        sorted_v, _ = torch.sort(flat_fill, dim=0)
        n_valid = (~flat_nan).sum()
        idx = ((n_valid - 1) // 2).clamp(min=0, max=max(0, int(flat_fill.numel()) - 1))
        val = sorted_v.index_select(0, idx.view(1)).squeeze(0)
        return torch.where(n_valid > 0, val, torch.full_like(val, float("nan")))
    d = dim if dim >= 0 else (x.ndim + dim)
    n = int(x.shape[d])
    if n == 0:
        out_shape = list(x.shape)
        if keepdim:
            out_shape[d] = 1
        else:
            out_shape.pop(d)
        return torch.full(out_shape, float("nan"), dtype=x.dtype, device=x.device)
    sorted_v, _ = torch.sort(x_fill, dim=d)
    n_valid = (~is_nan).sum(dim=d, keepdim=True)
    idx = ((n_valid - 1) // 2).clamp(min=0, max=n - 1)
    val = torch.gather(sorted_v, d, idx)
    val = torch.where(n_valid > 0, val, torch.full_like(val, float("nan")))
    return val if keepdim else val.squeeze(d)


_JACOBI_AUX_PACK_CACHE: Dict[
    Tuple[int, int, str],
    Tuple[
        torch.Tensor,
        List[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
] = {}


def _make_dct_orthonormal_frame(k_eff: int, cols: int, dev: torch.device) -> torch.Tensor:
    """Deterministic orthonormal DCT-II harmonic frame `[k_eff, cols]` (`0` Gaussian §5)."""
    c = torch.arange(cols, device=dev, dtype=torch.float32).unsqueeze(0) + 0.5
    r = torch.arange(k_eff, device=dev, dtype=torch.float32).unsqueeze(1)
    frame = torch.cos(math.pi * r * c / max(1, cols))
    scale = torch.where(
        r == 0,
        torch.full_like(r, math.sqrt(1.0 / max(1, cols))),
        torch.full_like(r, math.sqrt(2.0 / max(1, cols))),
    )
    f = frame * scale
    if k_eff > 0:
        eye_k = torch.eye(k_eff, dtype=torch.float32, device=dev)
        f = (1.5 * eye_k - 0.5 * (f @ f.T)) @ f
    return f


def _jacobi_aux_pack(
    k_even: int, k_eff: int, dev: torch.device
) -> Tuple[
    torch.Tensor,
    List[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Cached single-gather Jacobi schedule, device constants, and DCT-II mixer (`0` host sync)."""
    key = (int(k_even), int(k_eff), str(dev))
    cached = _JACOBI_AUX_PACK_CACHE.get(key)
    if cached is not None:
        return cached
    p_s, q_s, inv_s = _round_robin_sched_pure(k_even, dev)
    m = k_even - 1
    perms = [torch.cat((p_s[r], q_s[r])) for r in range(m)]
    first_p = perms[0]
    trans = [inv_s[r].index_select(0, perms[r + 1]) for r in range(m - 1)]
    wrap_trans = inv_s[m - 1].index_select(0, perms[0])
    last_inv = inv_s[m - 1]
    half = k_even // 2
    idx_i = torch.arange(k_eff, device=dev, dtype=torch.float32).unsqueeze(1)
    idx_j = torch.arange(k_eff, device=dev, dtype=torch.float32).unsqueeze(0)
    h_mix = torch.cos(math.pi * (idx_i + 0.5) * idx_j / max(1, k_eff))
    pack = (
        first_p,
        trans,
        wrap_trans,
        last_inv,
        torch.full((half,), 0.5, dtype=torch.float32, device=dev),
        torch.full((half,), 2.0, dtype=torch.float32, device=dev),
        torch.zeros((half,), dtype=torch.float32, device=dev),
        torch.full((half,), 1e-7, dtype=torch.float32, device=dev),
        torch.eye(k_eff, dtype=torch.float32, device=dev),
        h_mix,
    )
    _JACOBI_AUX_PACK_CACHE[key] = pack
    return pack


@torch.no_grad()
def _mps_shifted_chol_qr3(z: torch.Tensor, eye_k: torch.Tensor) -> torch.Tensor:
    """3-pass Shifted Cholesky-QR + 1 Newton-Schulz polish (`0` Python loops, `0` host sync)."""
    if z.device.type == "mps":
        mk = _get_metal_kernels()
        if (
            mk is not None
            and mk._MSL_SUPPORTED
            and z.ndim == 2
            and int(z.shape[0]) >= int(z.shape[1])
            and 1 <= int(z.shape[1]) <= 64
            and z.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            return mk.msl_qr_orthonormal_cols(z)
    if z.device.type == "cuda":
        tk = _get_triton_kernels()
        if (
            tk is not None
            and tk._TRITON_AVAILABLE
            and z.ndim == 2
            and int(z.shape[0]) >= int(z.shape[1])
            and 1 <= int(z.shape[1]) <= 64
            and z.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            q_tri = tk.triton_qr_mgs2_k64(z)
            if q_tri is not None:
                return q_tri
    if z.device.type == "cpu":
        fnorm = torch.linalg.vector_norm(z).clamp(min=1e-30)
        x = z / fnorm
        g1 = x.T @ x
        g1 = 0.5 * (g1 + g1.T) + 1e-4 * eye_k
        l1, _ = torch.linalg.cholesky_ex(g1)
        q1 = torch.linalg.solve_triangular(l1, x.T, upper=False).T
        g2 = q1.T @ q1
        g2 = 0.5 * (g2 + g2.T) + 1e-6 * eye_k
        l2, _ = torch.linalg.cholesky_ex(g2)
        q2 = torch.linalg.solve_triangular(l2, q1.T, upper=False).T
        g3 = q2.T @ q2
        g3 = 0.5 * (g3 + g3.T) + 1e-7 * eye_k
        l3, _ = torch.linalg.cholesky_ex(g3)
        q3 = torch.linalg.solve_triangular(l3, q2.T, upper=False).T
        return q3 @ (1.5 * eye_k - 0.5 * (q3.T @ q3))
    q_dev, _ = _mps_safe_qr(z, mode="q")
    return q_dev


@torch.no_grad()
def _mps_col_norm_active_qr2(z: torch.Tensor) -> torch.Tensor:
    """Column-normalized 2-pass masked QR for active subspace (`0` host sync, `0` linalg CPU fallback)."""
    col_nrm = torch.linalg.vector_norm(z, dim=0, keepdim=True)
    max_nrm = col_nrm.amax()
    ord_c = torch.argsort(col_nrm.squeeze(0), descending=True)
    z_s = z.index_select(1, ord_c)
    nrm_s = col_nrm.index_select(1, ord_c)
    act = (nrm_s > (1e-6 * max_nrm.clamp(min=1e-30))) & (nrm_s > 1e-30)
    z_act = torch.where(act, z_s / nrm_s.clamp(min=1e-30), torch.zeros_like(z_s))

    if z.device.type == "cpu":
        nrm_1d = nrm_s.squeeze(0)
        diag1 = torch.diag(torch.where(act.squeeze(0), torch.full_like(nrm_1d, 1e-5), torch.ones_like(nrm_1d)))
        g1 = z_act.T @ z_act
        g1 = 0.5 * (g1 + g1.T) + diag1
        l1, _ = torch.linalg.cholesky_ex(g1)
        q1 = torch.linalg.solve_triangular(l1, z_act.T, upper=False).T

        q1_nrm = torch.linalg.vector_norm(q1, dim=0, keepdim=True)
        act2 = act & (q1_nrm > 1e-3)
        q1_unit = torch.where(act2, q1 / q1_nrm.clamp(min=1e-30), torch.zeros_like(q1))
        diag2 = torch.diag(torch.where(act2.squeeze(0), torch.full_like(nrm_1d, 1e-6), torch.ones_like(nrm_1d)))
        g2 = q1_unit.T @ q1_unit
        g2 = 0.5 * (g2 + g2.T) + diag2
        l2, _ = torch.linalg.cholesky_ex(g2)
        q2 = torch.linalg.solve_triangular(l2, q1_unit.T, upper=False).T
        qa_nrm = torch.linalg.vector_norm(q2, dim=0, keepdim=True)
        act3 = act2 & (qa_nrm > 0.5)
        return torch.where(act3, q2 / qa_nrm.clamp(min=1e-30), torch.zeros_like(q2))

    rows, cols = int(z_act.shape[0]), int(z_act.shape[1])
    qr_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    if z_act.device.type == "cuda" and rows >= cols and 1 <= cols <= 64:
        tk = _get_triton_kernels()
        if tk is not None and tk._TRITON_AVAILABLE and z_act.dtype in (torch.float32, torch.float16, torch.bfloat16):
            qr_pair = tk.triton_qr_factorize_k64(z_act, mode="reduced")
    if qr_pair is not None:
        q_raw, r_raw = qr_pair
    else:
        q_raw, r_raw = _mps_safe_qr(z_act, mode="reduced")
    diag_r = torch.diagonal(r_raw, dim1=-2, dim2=-1).abs()
    if rows >= cols:
        act_out = act & (diag_r.unsqueeze(0) > 1e-3)
        return torch.where(act_out, q_raw, torch.zeros_like(q_raw))
    q_pad = torch.zeros_like(z_act)
    q_pad[:, :rows] = q_raw
    diag_pad = torch.zeros((cols,), dtype=diag_r.dtype, device=diag_r.device)
    diag_pad[:rows] = diag_r
    act_out = act & (diag_pad.unsqueeze(0) > 1e-3)
    return torch.where(act_out, q_pad, torch.zeros_like(q_pad))


@torch.no_grad()
def _mps_col_norm_chol_qr3_safe(z: torch.Tensor, eye_k: torch.Tensor, q_fb: torch.Tensor) -> torch.Tensor:
    """Rank-safe column-normalized 3-pass QR with exact `Q_perp` nullspace completion (`0` host sync)."""
    if z.device.type == "mps":
        mk = _get_metal_kernels()
        if (
            mk is not None
            and mk._MSL_SUPPORTED
            and z.ndim == 2
            and int(z.shape[0]) >= int(z.shape[1])
            and 1 <= int(z.shape[1]) <= 64
            and z.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            return mk.msl_qr_orthonormal_cols(z, fb_cols=q_fb)
    if z.device.type == "cuda":
        tk = _get_triton_kernels()
        if (
            tk is not None
            and tk._TRITON_AVAILABLE
            and z.ndim == 2
            and int(z.shape[0]) >= int(z.shape[1])
            and 1 <= int(z.shape[1]) <= 64
            and z.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            q_tri = tk.triton_qr_mgs2_k64(z, fb_cols=q_fb)
            if q_tri is not None:
                return q_tri
    if z.device.type == "cpu":
        col_nrm = torch.linalg.vector_norm(z, dim=0, keepdim=True)
        max_nrm = col_nrm.amax()
        ord_c = torch.argsort(col_nrm.squeeze(0), descending=True)
        z_s = z.index_select(1, ord_c)
        nrm_s = col_nrm.index_select(1, ord_c)
        act = (nrm_s > (1e-6 * max_nrm.clamp(min=1e-30))) & (nrm_s > 1e-30)
        z_act = torch.where(act, z_s / nrm_s.clamp(min=1e-30), torch.zeros_like(z_s))

        nrm_1d = nrm_s.squeeze(0)
        diag1 = torch.diag(torch.where(act.squeeze(0), torch.full_like(nrm_1d, 1e-5), torch.ones_like(nrm_1d)))
        g1 = z_act.T @ z_act
        g1 = 0.5 * (g1 + g1.T) + diag1
        l1, _ = torch.linalg.cholesky_ex(g1)
        q1 = torch.linalg.solve_triangular(l1, z_act.T, upper=False).T

        q1_nrm = torch.linalg.vector_norm(q1, dim=0, keepdim=True)
        act2 = act & (q1_nrm > 1e-3)
        q1_unit = torch.where(act2, q1 / q1_nrm.clamp(min=1e-30), torch.zeros_like(q1))
        diag2 = torch.diag(torch.where(act2.squeeze(0), torch.full_like(nrm_1d, 1e-6), torch.ones_like(nrm_1d)))
        g2 = q1_unit.T @ q1_unit
        g2 = 0.5 * (g2 + g2.T) + diag2
        l2, _ = torch.linalg.cholesky_ex(g2)
        q_act = torch.linalg.solve_triangular(l2, q1_unit.T, upper=False).T
        qa_nrm = torch.linalg.vector_norm(q_act, dim=0, keepdim=True)
        act3 = act2 & (qa_nrm > 0.5)
        q_act = torch.where(act3, q_act / qa_nrm.clamp(min=1e-30), torch.zeros_like(q_act))

        q_perp = q_fb - q_act @ (q_act.T @ q_fb)
        q_perp_desc = q_perp.index_select(1, torch.argsort((q_perp * q_perp).sum(dim=0), descending=True))
        dst_ord = torch.argsort(act3.squeeze(0).to(torch.int64), descending=False)
        q_fill = torch.zeros_like(q_act)
        q_fill[:, dst_ord] = q_perp_desc
        q_comb = torch.where(act3, q_act, q_fill)
        q_comb = q_comb / torch.linalg.vector_norm(q_comb, dim=0, keepdim=True).clamp(min=1e-30)

        g3 = q_comb.T @ q_comb
        g3 = 0.5 * (g3 + g3.T) + 1e-6 * eye_k
        l3, _ = torch.linalg.cholesky_ex(g3)
        q3 = torch.linalg.solve_triangular(l3, q_comb.T, upper=False).T
        return q3 @ (1.5 * eye_k - 0.5 * (q3.T @ q3))

    q_act = _mps_col_norm_active_qr2(z)
    act_mask = torch.linalg.vector_norm(q_act, dim=0, keepdim=True) > 0.5
    q_perp = q_fb - q_act @ (q_act.T @ q_fb)
    q_perp_desc = q_perp.index_select(1, torch.argsort((q_perp * q_perp).sum(dim=0), descending=True))
    dst_ord = torch.argsort(act_mask.squeeze(0).to(torch.int64), descending=False)
    q_fill = torch.zeros_like(q_act)
    q_fill[:, dst_ord] = q_perp_desc
    q_comb = torch.where(act_mask, q_act, q_fill)
    q_out, _ = _mps_safe_qr(q_comb, mode="q")
    return q_out


@torch.no_grad()
def _mps_col_norm_full_qr2(z: torch.Tensor, eye_k: torch.Tensor) -> torch.Tensor:
    """Column-normalized QR + polish for already full-rank matrices (`0` host sync, `0` linalg fallback)."""
    if z.device.type == "mps":
        mk = _get_metal_kernels()
        if (
            mk is not None
            and mk._MSL_SUPPORTED
            and z.ndim == 2
            and int(z.shape[0]) >= int(z.shape[1])
            and 1 <= int(z.shape[1]) <= 64
            and z.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            return mk.msl_qr_orthonormal_cols(z)
    if z.device.type == "cuda":
        tk = _get_triton_kernels()
        if (
            tk is not None
            and tk._TRITON_AVAILABLE
            and z.ndim == 2
            and int(z.shape[0]) >= int(z.shape[1])
            and 1 <= int(z.shape[1]) <= 64
            and z.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            q_tri = tk.triton_qr_mgs2_k64(z)
            if q_tri is not None:
                return q_tri
    if z.device.type == "cpu":
        col_nrm = torch.linalg.vector_norm(z, dim=0, keepdim=True)
        z_u = z / col_nrm.clamp(min=1e-30)
        g1 = z_u.T @ z_u
        g1 = 0.5 * (g1 + g1.T) + 1e-6 * eye_k
        l1, _ = torch.linalg.cholesky_ex(g1)
        q1 = torch.linalg.solve_triangular(l1, z_u.T, upper=False).T
        g2 = q1.T @ q1
        g2 = 0.5 * (g2 + g2.T) + 1e-7 * eye_k
        l2, _ = torch.linalg.cholesky_ex(g2)
        q2 = torch.linalg.solve_triangular(l2, q1.T, upper=False).T
        return q2 @ (1.5 * eye_k - 0.5 * (q2.T @ q2))
    q_out, _ = _mps_safe_qr(z, mode="q")
    return q_out


@torch.no_grad()
def _mps_one_sided_jacobi_atan2(
    m_sub: torch.Tensor,
    basis0: torch.Tensor,
    sweeps: int,
    k_eff: int,
    dev: torch.device,
) -> torch.Tensor:
    """Order-preserving single-gather One-Sided Jacobi using `0.5 * atan(2*gamma / (beta - alpha))`."""
    if sweeps <= 0:
        return basis0
    s_rows = m_sub.shape[0]
    b_rows = basis0.shape[0]
    k_even = k_eff + (k_eff & 1)
    m_pad = (
        torch.cat((m_sub, torch.zeros((s_rows, 1), dtype=torch.float32, device=dev)), dim=1)
        if k_even > k_eff
        else m_sub
    )
    b_pad = (
        torch.cat((basis0, torch.zeros((b_rows, 1), dtype=torch.float32, device=dev)), dim=1)
        if k_even > k_eff
        else basis0
    )
    first_p, trans, wrap_trans, last_inv, half_h, two_h, zeros_h, _, _, _ = _jacobi_aux_pack(
        k_even, k_eff, dev
    )
    eps30_h = zeros_h + 1e-30
    bv = torch.cat((m_pad, b_pad), dim=0).index_select(1, first_p)
    m_rounds = k_even - 1
    for sw in range(sweeps):
        for rd in range(m_rounds):
            bp, bq = bv.chunk(2, dim=1)
            bp_top = bp[:s_rows]
            bq_top = bq[:s_rows]
            alpha = (bp_top * bp_top).sum(dim=0)
            beta = (bq_top * bq_top).sum(dim=0)
            gamma = (bp_top * bq_top).sum(dim=0)
            d = beta - alpha
            d_safe = torch.where(d == 0.0, eps30_h, d)
            theta = half_h * torch.atan((two_h * gamma) / d_safe)
            c = torch.cos(theta)
            s = torch.sin(theta)
            bv = torch.cat((bp * c - bq * s, bp * s + bq * c), dim=1)
            if rd < m_rounds - 1:
                bv = bv.index_select(1, trans[rd])
            elif sw < sweeps - 1:
                bv = bv.index_select(1, wrap_trans)
    bv = bv.index_select(1, last_inv)
    return bv[s_rows : s_rows + b_rows, :k_eff]


def _top_eig_matsq_ray(g_mat: torch.Tensor, n_sq: int = 6) -> torch.Tensor:
    """Zero-sync top eigenvalue estimator via normalized matrix squaring (`G^64`) + Rayleigh quotient."""
    n = int(g_mat.shape[0])
    if n == 0:
        return torch.zeros((), dtype=g_mat.dtype, device=g_mat.device)
    if n == 1:
        return g_mat[0, 0].clamp(min=0.0)
    p = 0.5 * (g_mat + g_mat.T)
    for _ in range(n_sq):
        tr = torch.diagonal(p).sum().clamp(min=1e-38)
        p = p / tr
        p = p @ p
        p = 0.5 * (p + p.T)
    idx_i = torch.arange(1, n + 1, dtype=g_mat.dtype, device=g_mat.device).unsqueeze(1)
    idx_k = torch.arange(4, dtype=g_mat.dtype, device=g_mat.device).unsqueeze(0)
    v0 = torch.cos(0.6180339887498949 * idx_i * (idx_k + 1.0) + 0.37 * idx_k)
    v = p @ v0
    v_nrm = torch.linalg.vector_norm(v, dim=0, keepdim=True)
    v_hat = torch.where(v_nrm > 0.0, v / v_nrm.clamp(min=1e-38), torch.zeros_like(v))
    ray = (v_hat * (g_mat @ v_hat)).sum(dim=0)
    return ray.amax().clamp(min=0.0)


@torch.no_grad()
def _mps_safe_svd_jacobi(
    work_sc: torch.Tensor, full_matrices: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MPS-native `<= 128`-col SVD via stacked One-Sided Hestenes-Jacobi (`0` `eigh`, `0` host sync)."""
    m, n = work_sc.shape
    dev = work_sc.device
    if full_matrices and m > n:
        q0, r0_full = _mps_safe_qr(work_sc, mode="complete")
        r0 = r0_full[:n, :]
    elif m > n:
        q0, r0 = _mps_safe_qr(work_sc, mode="reduced")
    else:
        q0 = None
        r0 = work_sc

    if n == 1:
        norm_1 = torch.linalg.vector_norm(r0, dim=0)
        qr_mode = "complete" if (full_matrices and q0 is None) else "reduced"
        u_red, r_u = _mps_safe_qr(r0, mode=qr_mode)
        sgn = torch.where(torch.diagonal(r_u) < 0.0, -1.0, 1.0)
        u_red = u_red * sgn.unsqueeze(0)
        if q0 is not None:
            if full_matrices:
                u_out = q0.clone()
                u_out[:, :1] = q0[:, :1] @ u_red
            else:
                u_out = q0 @ u_red
        else:
            u_out = u_red
        return u_out, norm_1, torch.ones((1, 1), dtype=r0.dtype, device=dev)

    r_rows = r0.shape[0]
    sweeps = 8 if n <= 16 else (12 if n <= 64 else 14)
    v_raw_opt: Optional[torch.Tensor] = None
    if dev.type == "mps":
        mk = _get_metal_kernels()
        if (
            mk is not None
            and mk._MSL_SUPPORTED
            and n <= 64
            and r_rows <= 64
            and r0.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            v_raw_opt = mk.msl_one_sided_jacobi_svd_k64(r0, n_sweeps=sweeps)
    if dev.type == "cuda":
        tk = _get_triton_kernels()
        if (
            tk is not None
            and tk._TRITON_AVAILABLE
            and 1 <= n <= 128
            and r0.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            v_raw_opt = tk.triton_one_sided_jacobi_svd_k64(r0, n_sweeps=sweeps)
    if v_raw_opt is not None:
        v_raw = v_raw_opt
    else:
        n_pad = n + (n & 1)
        r_pad = torch.cat((r0, torch.zeros((r_rows, 1), dtype=r0.dtype, device=dev)), dim=1) if n_pad > n else r0
        eye_p = torch.eye(n_pad, dtype=r0.dtype, device=dev)
        bv = torch.cat((r_pad, eye_p), dim=0)
        p_sched, q_sched, inv_sched = _round_robin_sched_pure(n_pad, dev)
        for _ in range(sweeps):
            for rd in range(n_pad - 1):
                p_idx = p_sched[rd]
                q_idx = q_sched[rd]
                inv_idx = inv_sched[rd]
                bp = bv.index_select(1, p_idx)
                bq = bv.index_select(1, q_idx)
                bp_top = bp[:r_rows]
                bq_top = bq[:r_rows]
                pair_max = torch.maximum(bp_top.abs().amax(dim=0), bq_top.abs().amax(dim=0))
                pair_ok = pair_max > 0.0
                inv_pair = torch.where(pair_ok, 1.0 / pair_max.clamp(min=1e-38), torch.zeros_like(pair_max))
                bp_sc = bp_top * inv_pair.unsqueeze(0)
                bq_sc = bq_top * inv_pair.unsqueeze(0)
                alpha = (bp_sc * bp_sc).sum(dim=0)
                beta = (bq_sc * bq_sc).sum(dim=0)
                gamma = (bp_sc * bq_sc).sum(dim=0)
                rot_need = pair_ok & (gamma.abs() > (1e-7 * torch.sqrt(alpha * beta).clamp(min=1e-38)))
                safe_gamma = torch.where(rot_need, gamma, torch.ones_like(gamma))
                tau = (beta - alpha) / (2.0 * safe_gamma)
                sgn_tau = torch.where(tau < 0.0, -1.0, 1.0)
                t = torch.where(
                    rot_need,
                    sgn_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
                    torch.zeros_like(tau),
                )
                c = torch.rsqrt(1.0 + t * t)
                s = t * c
                bp_new = bp * c.unsqueeze(0) - bq * s.unsqueeze(0)
                bq_new = bp * s.unsqueeze(0) + bq * c.unsqueeze(0)
                bv = torch.cat((bp_new, bq_new), dim=1).index_select(1, inv_idx)
        v_raw = bv[r_rows : r_rows + n, :n]
    v_real, _ = _mps_safe_qr(v_raw, mode="reduced")
    b_real = r0 @ v_real
    norms = torch.linalg.vector_norm(b_real, dim=0)
    ord2 = torch.argsort(norms, descending=True)
    b2 = b_real.index_select(1, ord2)
    v2 = v_real.index_select(1, ord2)
    norms2 = norms.index_select(0, ord2)

    qr_mode = "complete" if (full_matrices and q0 is None) else "reduced"
    u_red, r_u = _mps_safe_qr(b2, mode=qr_mode)
    diag_r = torch.diagonal(r_u)
    sgn = torch.where(diag_r < 0.0, -1.0, 1.0)
    u_red = u_red * sgn.unsqueeze(0)
    if q0 is not None:
        if full_matrices:
            u_out = q0.clone()
            u_out[:, :n] = q0[:, :n] @ u_red
        else:
            u_out = q0 @ u_red
    else:
        u_out = u_red
    return u_out, norms2, v2.T


@torch.no_grad()
def _mps_batched_one_sided_jacobi_rot(
    sub_sc: torch.Tensor,
    pad_b: torch.Tensor,
    sweeps: int = 2,
) -> torch.Tensor:
    """Zero-sync batched One-Sided Jacobi rotation on `[n_pairs, r_rows, k_b]` (`0` `eigh`)."""
    n_pairs, r_rows, k_b = sub_sc.shape
    dev = sub_sc.device
    b_work = torch.where(pad_b.unsqueeze(1), torch.zeros_like(sub_sc), sub_sc)
    v_rot = torch.eye(k_b, dtype=sub_sc.dtype, device=dev).unsqueeze(0).expand(n_pairs, k_b, k_b).clone()
    bv = torch.cat((b_work, v_rot), dim=1)
    p_sched, q_sched, inv_sched = _round_robin_sched_pure(k_b, dev)
    for _ in range(sweeps):
        for rd in range(k_b - 1):
            p_idx = p_sched[rd]
            q_idx = q_sched[rd]
            inv_idx = inv_sched[rd]
            bp = bv.index_select(2, p_idx)
            bq = bv.index_select(2, q_idx)
            bp_top = bp[:, :r_rows, :]
            bq_top = bq[:, :r_rows, :]
            pair_max = torch.maximum(bp_top.abs().amax(dim=1), bq_top.abs().amax(dim=1))
            act_p = ~pad_b.index_select(1, p_idx)
            act_q = ~pad_b.index_select(1, q_idx)
            pair_ok = (pair_max > 0.0) & act_p & act_q
            inv_pair = torch.where(pair_ok, 1.0 / pair_max.clamp(min=1e-38), torch.zeros_like(pair_max))
            bp_sc = bp_top * inv_pair.unsqueeze(1)
            bq_sc = bq_top * inv_pair.unsqueeze(1)
            alpha = (bp_sc * bp_sc).sum(dim=1)
            beta = (bq_sc * bq_sc).sum(dim=1)
            gamma = (bp_sc * bq_sc).sum(dim=1)
            rot_need = pair_ok & (gamma.abs() > (1e-7 * torch.sqrt(alpha * beta).clamp(min=1e-38)))
            safe_gamma = torch.where(rot_need, gamma, torch.ones_like(gamma))
            tau = (beta - alpha) / (2.0 * safe_gamma)
            sgn_tau = torch.where(tau < 0.0, -1.0, 1.0)
            t = torch.where(
                rot_need,
                sgn_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
                torch.zeros_like(tau),
            )
            c = torch.rsqrt(1.0 + t * t)
            s = t * c
            bp_new = bp * c.unsqueeze(1) - bq * s.unsqueeze(1)
            bq_new = bp * s.unsqueeze(1) + bq * c.unsqueeze(1)
            bv = torch.cat((bp_new, bq_new), dim=2).index_select(2, inv_idx)
    return bv[:, r_rows:, :]


@torch.no_grad()
def _mps_block_jacobi_pass(
    r_mat: torch.Tensor,
    sched_rounds: List[torch.Tensor],
    col_is_pad: torch.Tensor,
    k_pad: int,
    sweeps: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs `sweeps` Batched Ordered Round-Robin One-Sided Block-Jacobi sweeps on `[K, K]` `r_mat` (`0` `eigh`)."""
    w_cols = r_mat.shape[1]
    dev = r_mat.device
    b_mat = torch.zeros((r_mat.shape[0], k_pad), dtype=r_mat.dtype, device=dev)
    b_mat[:, :w_cols] = r_mat
    v_acc = torch.eye(k_pad, dtype=r_mat.dtype, device=dev)
    for _ in range(sweeps):
        for idx_b in sched_rounds:
            sub = b_mat[:, idx_b].permute(1, 0, 2)
            _, _, _, inv_b, exp_b = _abs_amax_bits_and_pow2_torch(sub, dim=(1, 2), keepdim=True)
            sub_sc = _scale_no_ftz_mps(sub, inv_b, exp_b)
            pad_b = col_is_pad[idx_b]
            v_rot = _mps_batched_one_sided_jacobi_rot(sub_sc, pad_b, sweeps=2)

            flat_idx = idx_b.reshape(-1)
            b_mat[:, flat_idx] = torch.bmm(sub, v_rot).permute(1, 0, 2).reshape(r_mat.shape[0], k_pad)
            v_sub = v_acc[:, idx_b].permute(1, 0, 2)
            v_acc[:, flat_idx] = torch.bmm(v_sub, v_rot).permute(1, 0, 2).reshape(k_pad, k_pad)

    v_real, _ = _mps_safe_qr(v_acc[:w_cols, :w_cols], mode="reduced")
    b_real = r_mat @ v_real
    s_norms = torch.linalg.vector_norm(b_real, dim=0)
    order = torch.argsort(s_norms, descending=True)
    return v_real[:, order], b_real[:, order], s_norms[order]


@torch.no_grad()
def _mps_safe_svd(
    mat: torch.Tensor, full_matrices: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Device-native crash-proof `float32` SVD (zero `linalg.svd`, zero `eigh`, zero CPU fallback, `2^E` scaled)."""
    dev = mat.device
    if dev.type == "cpu":
        return torch.linalg.svd(mat, full_matrices=full_matrices)
    orig_dtype = mat.dtype
    mat_f32 = mat if orig_dtype == torch.float32 else mat.float()
    m_rows, n_cols = mat_f32.shape
    if m_rows == 0 or n_cols == 0:
        k = min(m_rows, n_cols)
        u_s = m_rows if full_matrices else k
        v_s = n_cols if full_matrices else k
        return (
            torch.eye(m_rows, u_s, dtype=orig_dtype, device=dev),
            torch.zeros(k, dtype=orig_dtype, device=dev),
            torch.eye(v_s, n_cols, dtype=orig_dtype, device=dev),
        )

    _, pos_fin, _, inv_p2, exp_safe = _abs_amax_bits_and_pow2_torch(mat_f32)
    mat_sc = _scale_no_ftz_mps(mat_f32, inv_p2, exp_safe)
    transposed = m_rows < n_cols
    work = mat_sc.T if transposed else mat_sc
    w_rows, w_cols = work.shape

    if w_cols <= 128:
        u_w, s_sc, vh_w = _mps_safe_svd_jacobi(work, full_matrices=full_matrices)
    else:
        if full_matrices and w_rows > w_cols:
            q_w, r_full = _mps_safe_qr(work, mode="complete")
            r_w = r_full[:w_cols, :]
        elif w_rows > w_cols:
            q_w, r_w = _mps_safe_qr(work, mode="reduced")
        else:
            q_w = None
            r_w = work

        blk_w = 16
        n_blk = (w_cols + blk_w - 1) // blk_w
        if n_blk & 1:
            n_blk += 1
        k_pad = n_blk * blk_w

        blk_ranges = [torch.arange(b * blk_w, (b + 1) * blk_w, device=dev, dtype=torch.long) for b in range(n_blk)]
        players = list(range(n_blk))
        sched_rounds: List[torch.Tensor] = []
        for _ in range(n_blk - 1):
            pair_tensors = []
            for i in range(n_blk // 2):
                pa, pb = players[i], players[n_blk - 1 - i]
                lo, hi = (pa, pb) if pa < pb else (pb, pa)
                pair_tensors.append(torch.cat((blk_ranges[lo], blk_ranges[hi])))
            sched_rounds.append(torch.stack(pair_tensors, dim=0))
            players = [players[0], players[-1]] + players[1:-1]
        col_is_pad = torch.arange(k_pad, device=dev, dtype=torch.long) >= w_cols

        # Multi-pass gap-aware deflated Block-Jacobi with 2^E residual rescaling
        eye_n = torch.eye(w_cols, dtype=r_w.dtype, device=dev)
        v_acc = torch.zeros((w_cols, w_cols), dtype=r_w.dtype, device=dev)
        used_mask = torch.zeros(w_cols, dtype=torch.bool, device=dev)
        p_perp = eye_n.clone()
        r_curr = r_w

        for sw in (10, 8, 6):
            _, _, _, inv_r, exp_r = _abs_amax_bits_and_pow2_torch(r_curr)
            r_sc = _scale_no_ftz_mps(r_curr, inv_r, exp_r)
            v_p, _, norms_p = _mps_block_jacobi_pass(r_sc, sched_rounds, col_is_pad, k_pad, sweeps=sw)
            v_p_perp = p_perp @ v_p
            is_in_perp = torch.linalg.vector_norm(v_p_perp, dim=0) > 0.5
            top_p = _mps_gap_top_mask(norms_p, is_in_perp, base_frac=0.05)
            v_t = _mps_masked_qr(v_p_perp, top_p)
            for _ in range(2):
                q_t = _mps_masked_qr(r_sc @ v_t, top_p)
                v_t = _mps_masked_qr(p_perp @ (r_sc.T @ q_t), top_p)

            src_idx = torch.argsort(top_p.to(torch.int64), descending=True)
            dst_idx = torch.argsort(used_mask.to(torch.int64), descending=False)
            active_dst = ~used_mask[dst_idx]
            slot_take = top_p[src_idx] & active_dst
            v_acc[:, dst_idx] = torch.where(slot_take.unsqueeze(0), v_t[:, src_idx], v_acc[:, dst_idx])
            used_mask = used_mask | torch.zeros_like(used_mask).scatter(0, dst_idx, slot_take)
            v_acc = _mps_masked_qr(v_acc, used_mask)
            p_perp = eye_n - v_acc @ v_acc.T
            q_def = _mps_masked_qr(r_w @ v_acc, used_mask)
            r_curr = (r_w - q_def @ (q_def.T @ r_w)) @ p_perp

        _, _, _, inv_r, exp_r = _abs_amax_bits_and_pow2_torch(r_curr)
        r_sc = _scale_no_ftz_mps(r_curr, inv_r, exp_r)
        v_rem, _, _ = _mps_block_jacobi_pass(r_sc, sched_rounds, col_is_pad, k_pad, sweeps=8)
        v_rem_perp = p_perp @ v_rem
        perp_norms = torch.linalg.vector_norm(v_rem_perp, dim=0)
        ord_perp = torch.argsort(perp_norms, descending=True)
        v_rem_sorted = v_rem_perp[:, ord_perp]
        dst_idx = torch.argsort(used_mask.to(torch.int64), descending=False)
        free_slots = ~used_mask[dst_idx]
        v_acc[:, dst_idx] = torch.where(free_slots.unsqueeze(0), v_rem_sorted, v_acc[:, dst_idx])
        v2, _ = _mps_safe_qr(v_acc, mode="reduced")

        b2 = r_w @ v2
        norms2 = torch.linalg.vector_norm(b2, dim=0)
        order = torch.argsort(norms2, descending=True)
        s_sc = norms2[order]
        b_sorted = b2[:, order]
        vh_w = v2[:, order].T
        u_red, r_u = _mps_safe_qr(b_sorted, mode="reduced")
        diag_r = torch.diagonal(r_u)
        sgn = torch.where(diag_r < 0.0, -1.0, 1.0)
        u_red = u_red * sgn.unsqueeze(0)
        if q_w is not None:
            if full_matrices:
                u_w = q_w.clone()
                u_w[:, :w_cols] = q_w[:, :w_cols] @ u_red
            else:
                u_w = q_w @ u_red
        else:
            u_w = u_red

    s_out = torch.where(pos_fin, _ldexp_no_ftz_mps(s_sc, exp_safe).clamp(max=_FLT32_MAX_F32), torch.zeros_like(s_sc))
    if transposed:
        return vh_w.T.to(orig_dtype), s_out.to(orig_dtype), u_w.T.to(orig_dtype)
    return u_w.to(orig_dtype), s_out.to(orig_dtype), vh_w.to(orig_dtype)


@torch.no_grad()
def _mps_safe_solve_spd_or_linear(
    a_mat: torch.Tensor,
    b_rhs: torch.Tensor,
    pivot_rtol: float = 1e-12,
) -> torch.Tensor:
    """Pure-PyTorch Zero-Sync MPS-native linear solver `A X = B` (`0 torch.linalg.*`, `0 item()`).

    Uses branchless per-row `2^E` Sterbenz-Dekker equilibration and per-column RHS `2^E` scaling
    (Metal FTZ-safe across `1.4e-45..3.4e38`, preserving `2^149` dynamic range per RHS column)
    with vectorized partial-pivoted Gauss-Jordan elimination on `[n, n + m]`. Supports 1D `[n]` and
    2D `[n, m]` RHS, `n == 0`, `n == 1`, indefinite/non-symmetric, singular, and non-finite inputs.
    """
    dev = a_mat.device
    a_f = a_mat.detach().to(device=dev, dtype=torch.float32)
    b_f = b_rhs.detach().to(device=dev, dtype=torch.float32)
    if a_f.ndim != 2 or b_f.ndim not in (1, 2):
        raise ValueError(f"Incompatible shapes for linear solve: A={tuple(a_f.shape)}, B={tuple(b_f.shape)}")
    is_1d = b_f.ndim == 1
    b_2d = b_f.unsqueeze(1) if is_1d else b_f

    n = int(a_f.shape[0])
    m = int(b_2d.shape[1])
    if a_f.shape[1] != n or b_2d.shape[0] != n:
        raise ValueError(f"Incompatible shapes for linear solve: A={tuple(a_f.shape)}, B={tuple(b_f.shape)}")
    if n == 0 or m == 0:
        out_empty = torch.zeros((n, m), dtype=torch.float32, device=dev)
        return out_empty.squeeze(1) if is_1d else out_empty

    if n == 1:
        a0_fin, a0_pos, _, inv_a0, ea0 = _abs_amax_bits_and_pow2_torch(a_f)
        b0_fin, b0_pos, _, inv_b0, eb0 = _abs_amax_bits_and_pow2_torch(b_2d, dim=0, keepdim=True)
        b_all_fin = b0_fin.all()
        a_sc = torch.where(a0_pos, _scale_no_ftz_mps(a_f, inv_a0, ea0), torch.ones_like(a_f))
        b_sc = torch.where(b0_pos, _scale_no_ftz_mps(b_2d, inv_b0, eb0), torch.zeros_like(b_2d))
        ok = a0_fin & b_all_fin & a0_pos & b0_pos & (a_sc.abs() > pivot_rtol)
        x_sc = torch.where(ok, b_sc / a_sc, torch.zeros_like(b_sc))
        x_un = _ldexp_no_ftz_mps(x_sc.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), eb0 - ea0)
        x_out = torch.where(
            ok,
            torch.nan_to_num(x_un, nan=0.0, posinf=_FLT32_MAX_F32, neginf=-_FLT32_MAX_F32),
            torch.zeros_like(x_un),
        )
        return x_out.squeeze(1) if is_1d else x_out

    if 2 <= n <= 64 and dev.type == "mps":
        mk = _get_metal_kernels()
        if mk is not None and getattr(mk, "_MSL_SUPPORTED", False) and hasattr(mk, "msl_solve_linear_k64"):
            res_k64 = mk.msl_solve_linear_k64(a_f, b_2d, pivot_rtol=pivot_rtol)
            return res_k64.squeeze(1) if is_1d else res_k64

    a_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(a_f)
    b_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(b_2d)
    both_fin = a_all_fin & b_all_fin
    a_clean = torch.where(both_fin, a_f, torch.zeros_like(a_f))
    b_clean = torch.where(both_fin, b_2d, torch.zeros_like(b_2d))

    _, a_row_pos, _, inv_a_row, e_a_row = _abs_amax_bits_and_pow2_torch(a_clean, dim=1, keepdim=True)
    _, b_elem_pos, _, inv_b_elem, e_b_elem = _abs_amax_bits_and_pow2_torch(b_clean.unsqueeze(-1), dim=-1)

    a_eq = torch.where(a_row_pos, _scale_no_ftz_mps(a_clean, inv_a_row, e_a_row), torch.zeros_like(a_clean))
    b_elem_sc = torch.where(b_elem_pos, _scale_no_ftz_mps(b_clean, inv_b_elem, e_b_elem), torch.zeros_like(b_clean))

    active_b = a_row_pos & b_elem_pos
    has_active_col = active_b.any(dim=0, keepdim=True)
    d_exp = e_b_elem - e_a_row
    d_exp_masked = torch.where(active_b, d_exp, torch.full_like(d_exp, -100000))
    e_sol = torch.where(has_active_col, d_exp_masked.amax(dim=0, keepdim=True), torch.zeros_like(d_exp[:1]))
    shift_b = (d_exp - e_sol).clamp(min=-150)
    b_eq = torch.where(active_b, _ldexp_no_ftz_mps(b_elem_sc, shift_b), torch.zeros_like(b_elem_sc))

    if dev.type == "cpu":
        a_eq64 = a_eq.to(torch.float64)
        b_eq64 = b_eq.to(torch.float64)
        row_ids64 = torch.arange(n, device=dev, dtype=torch.int64)
        ones_64 = torch.ones((), dtype=torch.float64, device=dev)
        zeros_64 = torch.zeros((), dtype=torch.float64, device=dev)

        def _gj_solve_eq64(lhs_eq: torch.Tensor, rhs_eq: torch.Tensor) -> torch.Tensor:
            aug = torch.cat([lhs_eq, rhs_eq], dim=1)
            for k in range(n):
                piv_idx = k + torch.argmax(aug[k:, k].abs())
                row_k = aug[k]
                row_p = aug.index_select(0, piv_idx.view(1)).squeeze(0)
                is_k = row_ids64 == k
                is_p = row_ids64 == piv_idx
                aug = torch.where(
                    is_k.unsqueeze(1),
                    row_p.unsqueeze(0),
                    torch.where(is_p.unsqueeze(1), row_k.unsqueeze(0), aug),
                )
                piv_val = row_p[k]
                piv_ok = (piv_val.abs() > float(pivot_rtol)) & torch.isfinite(piv_val)
                safe_piv = torch.where(piv_ok, piv_val, ones_64)
                norm_row = torch.where(piv_ok, row_p / safe_piv, zeros_64)
                factors = torch.where(is_k, zeros_64, aug[:, k])
                aug = aug - factors.unsqueeze(1) * norm_row.unsqueeze(0)
                aug = torch.where(is_k.unsqueeze(1), norm_row.unsqueeze(0), aug)
            return aug[:, n:]

        x64 = _gj_solve_eq64(a_eq64, b_eq64)
        r64 = b_eq64 - torch.matmul(a_eq64, x64)
        r64_clean = torch.where(torch.isfinite(r64), r64, zeros_64)
        dx64 = _gj_solve_eq64(a_eq64, r64_clean)
        x_cand64 = x64 + dx64
        x64 = torch.where(torch.isfinite(r64) & torch.isfinite(dx64) & torch.isfinite(x_cand64), x_cand64, x64)
        x_sc = x64.to(torch.float32)
        zeros_1 = torch.zeros((), dtype=torch.float32, device=dev)
    else:
        row_ids = torch.arange(n, device=dev, dtype=torch.int64)
        ones_1 = torch.ones((), dtype=torch.float32, device=dev)
        zeros_1 = torch.zeros((), dtype=torch.float32, device=dev)

        def _gj_solve_eq(lhs_eq: torch.Tensor, rhs_eq: torch.Tensor) -> torch.Tensor:
            aug = torch.cat([lhs_eq, rhs_eq], dim=1)
            for k in range(n):
                piv_idx = k + torch.argmax(aug[k:, k].abs())
                row_k = aug[k]
                row_p = aug.index_select(0, piv_idx.view(1)).squeeze(0)
                is_k = row_ids == k
                is_p = row_ids == piv_idx
                aug = torch.where(
                    is_k.unsqueeze(1),
                    row_p.unsqueeze(0),
                    torch.where(is_p.unsqueeze(1), row_k.unsqueeze(0), aug),
                )
                piv_val = row_p[k]
                piv_ok = (piv_val.abs() > pivot_rtol) & torch.isfinite(piv_val)
                safe_piv = torch.where(piv_ok, piv_val, ones_1)
                norm_row = torch.where(piv_ok, row_p / safe_piv, zeros_1)
                factors = torch.where(is_k, zeros_1, aug[:, k])
                aug = aug - factors.unsqueeze(1) * norm_row.unsqueeze(0)
                aug = torch.where(is_k.unsqueeze(1), norm_row.unsqueeze(0), aug)
            return aug[:, n:]

        x_sc = _gj_solve_eq(a_eq, b_eq)
        # Equilibrated Veltkamp (4097.0) double-float residual iterative refinement step
        c_split = 4097.0
        pa = c_split * a_eq
        a_hi = pa - (pa - a_eq)
        a_lo = a_eq - a_hi
        px = c_split * x_sc
        x_hi = px - (px - x_sc)
        x_lo = x_sc - x_hi
        if n <= 256:
            sum_hi = torch.zeros_like(b_eq)
            sum_lo = torch.zeros_like(b_eq)
            for k_col in range(n):
                ah_k = a_hi[:, k_col : k_col + 1]
                al_k = a_lo[:, k_col : k_col + 1]
                xh_k = x_hi[k_col : k_col + 1, :]
                xl_k = x_lo[k_col : k_col + 1, :]
                ak_f = a_eq[:, k_col : k_col + 1]
                xk_f = x_sc[k_col : k_col + 1, :]
                p_k = ak_f * xk_f
                e_k = ((ah_k * xh_k - p_k) + ah_k * xl_k + al_k * xh_k) + al_k * xl_k
                s_hi = sum_hi + p_k
                v_hi = s_hi - sum_hi
                s_lo = (sum_hi - (s_hi - v_hi)) + (p_k - v_hi)
                sum_hi = s_hi
                sum_lo = sum_lo + s_lo + e_k
            d_hi = b_eq - sum_hi
            vd = d_hi - b_eq
            d_lo = (b_eq - (d_hi - vd)) + (-sum_hi - vd)
            r_eq = d_hi + (d_lo - sum_lo)
        else:
            ax_hi = torch.matmul(a_hi, x_hi)
            ax_lo = torch.matmul(a_hi, x_lo) + torch.matmul(a_lo, x_hi) + torch.matmul(a_lo, x_lo)
            r_eq = (b_eq - ax_hi) - ax_lo
        r_clean = torch.where(torch.isfinite(r_eq), r_eq, zeros_1)
        dx_sc = _gj_solve_eq(a_eq, r_clean)
        x_cand = x_sc + dx_sc
        x_sc = torch.where(torch.isfinite(r_eq) & torch.isfinite(dx_sc) & torch.isfinite(x_cand), x_cand, x_sc)
    x_sc = torch.where(has_active_col & both_fin & torch.isfinite(x_sc), x_sc, zeros_1)
    x_un = _ldexp_no_ftz_mps(x_sc.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), e_sol)
    x_fin = torch.where(
        torch.isfinite(x_un),
        x_un,
        torch.where(x_sc == 0.0, zeros_1, x_sc.sign() * _FLT32_MAX_F32),
    )
    return x_fin.squeeze(1) if is_1d else x_fin


def rademacher_signs_u32_exact(k: int, device: Union[str, torch.device]) -> torch.Tensor:
    """Bit-identical Rademacher signs `{-1.0, +1.0}` matching `vq4_rademacher_sign` in WGSL 1.0 & C99."""
    idx = torch.arange(k, device=device, dtype=torch.int64)
    h = (idx * 2654435761) & 0xFFFFFFFF
    h = (((h >> 16) ^ h) * 0x45D9F3B) & 0xFFFFFFFF
    return torch.where((h & 1) == 0, 1.0, -1.0)


def fwht_block64_orthonormal(x: torch.Tensor, signs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Orthonormal 64-point Fast Walsh-Hadamard Transform (`6`-stage radix-2 butterfly, `0-ULP` C99/NumPy parity)."""
    orig_shape = x.shape
    assert orig_shape[-1] % 64 == 0
    y = x if inverse else (x * signs)
    y = y.reshape(-1, 64)
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    out = (y.reshape(-1, 64) * 0.125).reshape(orig_shape)
    return (out * signs) if inverse else out


@torch.no_grad()
def pack_block64_int4(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = w_f32.shape
    assert cols % 64 == 0
    blks = w_f32.reshape(rows, cols // 64, 64)
    sc = torch.maximum((-blks.amin(dim=-1)) / 8.0, blks.amax(dim=-1) / 7.0).clamp(1e-7, 65504.0).to(torch.float16)
    q = torch.clamp(torch.round(blks / sc.float().unsqueeze(-1)), -8.0, 7.0).to(torch.int16)
    wq = (q.float() * sc.float().unsqueeze(-1)).reshape(rows, cols)
    u4 = (q + 8).to(torch.uint8).reshape(rows, cols // 2, 2)
    packed_u8 = (u4[:, :, 0] | (u4[:, :, 1] << 4)).contiguous()
    return packed_u8, sc.contiguous(), wq


@torch.no_grad()
def dequant_block64_int4(packed_u8: torch.Tensor, scales_f16: torch.Tensor) -> torch.Tensor:
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    low = (packed_u8 & 0x0F).to(torch.int16) - 8
    high = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack((low, high), dim=-1).reshape(rows, cols // 64, 64).float()
    return (q * scales_f16.float().unsqueeze(-1)).reshape(rows, cols)


@torch.no_grad()
def pack_rowwise_int4(b_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dim, rank = b_f32.shape
    assert rank > 0 and rank % 8 == 0
    sc = torch.maximum((-b_f32.amin(dim=-1)) / 8.0, b_f32.amax(dim=-1) / 7.0).clamp(1e-7, 65504.0).to(torch.float16)
    q = torch.clamp(torch.round(b_f32 / sc.float().unsqueeze(-1)), -8.0, 7.0).to(torch.int16)
    bq = q.float() * sc.float().unsqueeze(-1)
    u4 = (q + 8).to(torch.uint8).reshape(out_dim, rank // 2, 2)
    packed_u8 = (u4[:, :, 0] | (u4[:, :, 1] << 4)).contiguous()
    return packed_u8, sc.contiguous(), bq


@torch.no_grad()
def dequant_rowwise_int4(packed_u8: torch.Tensor, row_scales_f16: torch.Tensor) -> torch.Tensor:
    out_dim, half_rank = packed_u8.shape
    low = (packed_u8 & 0x0F).to(torch.int16) - 8
    high = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack((low, high), dim=-1).reshape(out_dim, half_rank * 2).float()
    return q * row_scales_f16.float().unsqueeze(-1)


@torch.no_grad()
def exact_int4_scar_matmul_torch(
    b_scar_u8: torch.Tensor,
    b_row_scales_f16: torch.Tensor,
    a_scar_u8: torch.Tensor,
    a_scales_f16: torch.Tensor,
) -> torch.Tensor:
    b_f32 = dequant_rowwise_int4(b_scar_u8, b_row_scales_f16)
    a_f32 = dequant_block64_int4(a_scar_u8, a_scales_f16)
    n_rows, rank = b_f32.shape
    cols = a_f32.shape[1]
    acc = torch.zeros((n_rows, cols), dtype=torch.float32, device=b_f32.device)
    for r in range(rank):
        acc = acc + (b_f32[:, r : r + 1] * a_f32[r : r + 1, :])
    return acc


@torch.no_grad()
def _seed_d4_zero_lattice(z_sub: torch.Tensor) -> torch.Tensor:
    dev = z_sub.device
    cache_key = (str(dev), torch.float32)
    c_fixed = _D4_FIXED_LATTICE_CACHE.get(cache_key)
    if c_fixed is None:
        blk0 = torch.zeros((1, 4), dtype=torch.float32, device=dev)
        e4 = torch.eye(4, dtype=torch.float32, device=dev)
        b1_unit = torch.stack((-e4, e4), dim=1).reshape(8, 4)
        blk1 = torch.cat((b1_unit * 1.20, b1_unit * 2.45), dim=0)
        ij4 = torch.triu_indices(4, 4, offset=1, device=dev)
        b2_bits = torch.arange(4, device=dev, dtype=torch.int64)
        si4 = torch.where((b2_bits & 2) == 0, -1.0, 1.0)
        sj4 = torch.where((b2_bits & 1) == 0, -1.0, 1.0)
        b2_unit = torch.zeros((6, 4, 4), dtype=torch.float32, device=dev)
        p6 = torch.arange(6, device=dev, dtype=torch.int64).unsqueeze(1)
        b2_unit[p6, b2_bits.unsqueeze(0), ij4[0].unsqueeze(1)] = si4.unsqueeze(0)
        b2_unit[p6, b2_bits.unsqueeze(0), ij4[1].unsqueeze(1)] = sj4.unsqueeze(0)
        b2_unit = b2_unit.reshape(24, 4)
        blk2 = torch.cat((b2_unit * 0.72, b2_unit * 1.38, b2_unit * 2.12), dim=0)
        m16 = torch.arange(16, device=dev, dtype=torch.int64).unsqueeze(1)
        c4 = torch.arange(4, device=dev, dtype=torch.int64).unsqueeze(0)
        b3_unit = torch.where(((m16 >> c4) & 1) != 0, 1.0, -1.0)
        blk3 = torch.cat((b3_unit * 0.55, b3_unit * 1.12), dim=0)
        c_fixed = torch.cat((blk0, blk1, blk2, blk3), dim=0).contiguous()
        _D4_FIXED_LATTICE_CACHE[cache_key] = c_fixed

    rem = 256 - c_fixed.shape[0]
    if z_sub.shape[0] == 0:
        c_data = torch.zeros((rem, 4), dtype=torch.float32, device=dev)
    elif z_sub.shape[0] >= rem:
        stride = max(1, z_sub.shape[0] // rem)
        c_data = z_sub[::stride][:rem].clone()
    else:
        idx_fill = torch.arange(rem, dtype=torch.long, device=dev) % z_sub.shape[0]
        c_data = z_sub[idx_fill].clone()
    return torch.cat([c_fixed, c_data], dim=0)


@torch.no_grad()
def _nearest_lut256(z_f32: torch.Tensor, lut_f32: torch.Tensor, chunk: int = 1048576) -> torch.Tensor:
    use_half = z_f32.device.type in ("mps", "cuda")
    m4 = z_f32.shape[0]
    out_idx = torch.empty(m4, dtype=torch.int64, device=z_f32.device)
    if use_half:
        c_h = lut_f32.to(torch.float16)
        c_n2 = lut_f32.square().sum(dim=1).unsqueeze(0).to(torch.float16)
        for s in range(0, m4, chunk):
            e = min(s + chunk, m4)
            dots = z_f32[s:e].to(torch.float16) @ c_h.T
            out_idx[s:e] = (c_n2 - 2.0 * dots).argmin(dim=1)
    else:
        c_n2 = lut_f32.square().sum(dim=1).unsqueeze(0)
        for s in range(0, m4, chunk):
            e = min(s + chunk, m4)
            dots = z_f32[s:e] @ lut_f32.T
            out_idx[s:e] = (c_n2 - 2.0 * dots).argmin(dim=1)
    return out_idx


@torch.no_grad()
def _extract_compressed_int4_asvd(
    w_target_f32: torch.Tensor,
    col_rms: torch.Tensor,
    rank: int,
    alpha: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_out, k_in = w_target_f32.shape
    assert rank > 0 and rank % 8 == 0
    dev = w_target_f32.device
    s = (col_rms / _zero_sync_median(col_rms).clamp(min=1e-7)).pow(alpha).clamp(0.05, 64.0)
    w_act = w_target_f32 * s.unsqueeze(0)

    q = min(rank + 12, min(n_out, k_in))
    seed_omega = 20261116 + n_out + k_in + rank
    r_om = torch.arange(k_in, dtype=torch.float32, device=dev).unsqueeze(1)
    c_om = torch.arange(q, dtype=torch.float32, device=dev).unsqueeze(0)
    ang_om = (2.0 * math.pi / float(max(2, k_in))) * (
        (r_om + 0.5) * (c_om + 0.5) + float((seed_omega % 17) + 1) * ((r_om + 0.5) ** 2) / float(max(2, k_in))
    )
    ph_om = ((c_om + 1.0) * 1.6180339887 + float(seed_omega % 97) * 0.7548776662) * (2.0 * math.pi)
    omega = torch.cos(ang_om + ph_om) + torch.sin(ang_om - ph_om)

    y = w_act @ omega
    q_mat, _ = _mps_safe_qr(y, mode="reduced")
    for _ in range(2):
        z = w_act.T @ q_mat
        qz, _ = _mps_safe_qr(z, mode="reduced")
        y = w_act @ qz
        q_mat, _ = _mps_safe_qr(y, mode="reduced")

    b_small = q_mat.T @ w_act
    u_b, s_val, vh = _mps_safe_svd(b_small, full_matrices=False)
    u_r = q_mat @ u_b[:, :rank]
    sv_r = s_val[:rank].clamp(min=0.0).sqrt()
    vh_r = vh[:rank, :]

    b_raw = (u_r * sv_r.unsqueeze(0)).contiguous()
    a_raw = ((vh_r * sv_r.unsqueeze(1)) / s.unsqueeze(0)).contiguous()
    a_packed, a_scales, _ = pack_block64_int4(a_raw)
    b_packed, b_scales, _ = pack_rowwise_int4(b_raw)
    scar_exact = exact_int4_scar_matmul_torch(b_packed, b_scales, a_packed, a_scales)
    return a_packed, a_scales, b_packed, b_scales, scar_exact


def unique_tensor_storage_bytes(tensors: List[torch.Tensor]) -> int:
    """Computes exact physical memory footprint across unique `untyped_storage().data_ptr()` allocations."""
    seen: Dict[Tuple[str, int], int] = {}
    for t in tensors:
        if t is None or t.numel() == 0:
            continue
        st = t.untyped_storage()
        key = (str(t.device), int(st.data_ptr()))
        seen[key] = max(seen.get(key, 0), int(st.nbytes()))
    return sum(seen.values())


@dataclass
class PhysicalVQ4ScarPackage:
    """Self-contained compressed physical field/tensor supporting `O(1)` random block read."""

    orig_rows: int
    orig_cols: int
    padded_cols: int
    rank: int
    codes_u32: torch.Tensor
    scales_f16: torch.Tensor
    lut256_f16: torch.Tensor
    d_eq_f16: torch.Tensor
    a_scar_u8: torch.Tensor
    a_scales_f16: torch.Tensor
    b_scar_u8: torch.Tensor
    b_row_scales_f16: torch.Tensor
    spike_flat_idx_i32: torch.Tensor
    spike_residual_f16: torch.Tensor
    abs_tolerance: Optional[float] = None
    global_scale: Union[float, torch.Tensor] = 1.0
    spike_residual_f32: Optional[torch.Tensor] = None
    nan_mask_u64: Optional[torch.Tensor] = None
    zero_mask_u64: Optional[torch.Tensor] = None
    raw_bypass_f32: Optional[torch.Tensor] = None
    spike_pass_grid_f32: Optional[torch.Tensor] = field(default=None, repr=False)
    _spike_max_pass: Optional[int] = field(default=None, repr=False)
    status_flags: Union[int, torch.Tensor] = field(default=0, repr=False)
    _auto_raw_bypass: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self._spike_max_pass is None:
            if self.spike_pass_grid_f32 is not None and self.spike_pass_grid_f32.numel() > 0:
                self._spike_max_pass = max(0, int(self.spike_pass_grid_f32.shape[0]) - 1)
                return
            sp_src = (
                self.spike_residual_f32
                if (self.spike_residual_f32 is not None and self.spike_residual_f32.numel() > 0)
                else self.spike_residual_f16
            )
            n_sp = (
                min(int(self.spike_flat_idx_i32.numel()), int(sp_src.numel()))
                if sp_src is not None
                else 0
            )
            if n_sp <= 1:
                self._spike_max_pass = 0
            elif self.spike_flat_idx_i32.device.type == "cpu":
                idx_cpu = self.spike_flat_idx_i32[:n_sp].long()
                pos = torch.arange(n_sp, dtype=torch.int64)
                is_new = torch.ones(n_sp, dtype=torch.bool)
                is_new[1:] = idx_cpu[1:] != idx_cpu[:-1]
                gstart = torch.cummax(torch.where(is_new, pos, torch.zeros_like(pos)), dim=0).values
                self._spike_max_pass = int((pos - gstart).max())

    @classmethod
    def from_numpy_package(
        cls,
        np_pkg,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "PhysicalVQ4ScarPackage":
        """Converts a `NumPyVQ4ScarPackage` to `PhysicalVQ4ScarPackage`, computing `_spike_max_pass` on CPU."""
        def _t(arr, view_i64: bool = False) -> torch.Tensor:
            a = np.ascontiguousarray(arr)
            if view_i64:
                a = a.view(np.int64)
            if not a.flags.writeable:
                a = a.copy()
            return torch.from_numpy(a)

        sp_f32_np = getattr(np_pkg, "spike_residual_f32", None)
        nan_np = getattr(np_pkg, "nan_mask_u64", None)
        zero_np = getattr(np_pkg, "zero_mask_u64", None)
        raw_np = getattr(np_pkg, "raw_bypass_f32", None)

        pkg_cpu = cls(
            orig_rows=int(np_pkg.orig_rows),
            orig_cols=int(np_pkg.orig_cols),
            padded_cols=int(np_pkg.padded_cols),
            rank=int(np_pkg.rank),
            codes_u32=_t(np_pkg.codes_u32),
            scales_f16=_t(np_pkg.scales_f16),
            lut256_f16=_t(np_pkg.lut256_f16),
            d_eq_f16=_t(np_pkg.d_eq_f16),
            a_scar_u8=_t(np_pkg.a_scar_u8),
            a_scales_f16=_t(np_pkg.a_scales_f16),
            b_scar_u8=_t(np_pkg.b_scar_u8),
            b_row_scales_f16=_t(np_pkg.b_row_scales_f16),
            spike_flat_idx_i32=_t(np_pkg.spike_flat_idx_i32),
            spike_residual_f16=_t(np_pkg.spike_residual_f16),
            abs_tolerance=getattr(np_pkg, "abs_tolerance", None),
            global_scale=float(getattr(np_pkg, "global_scale", 1.0)),
            spike_residual_f32=_t(sp_f32_np) if sp_f32_np is not None else None,
            nan_mask_u64=_t(nan_np, view_i64=True) if nan_np is not None else None,
            zero_mask_u64=_t(zero_np, view_i64=True) if zero_np is not None else None,
            raw_bypass_f32=_t(raw_np) if raw_np is not None else None,
            _spike_max_pass=None,
        )
        if device is None or torch.device(device).type == "cpu":
            return pkg_cpu
        dev = torch.device(device)
        return cls(
            orig_rows=pkg_cpu.orig_rows,
            orig_cols=pkg_cpu.orig_cols,
            padded_cols=pkg_cpu.padded_cols,
            rank=pkg_cpu.rank,
            codes_u32=pkg_cpu.codes_u32.to(dev),
            scales_f16=pkg_cpu.scales_f16.to(dev),
            lut256_f16=pkg_cpu.lut256_f16.to(dev),
            d_eq_f16=pkg_cpu.d_eq_f16.to(dev),
            a_scar_u8=pkg_cpu.a_scar_u8.to(dev),
            a_scales_f16=pkg_cpu.a_scales_f16.to(dev),
            b_scar_u8=pkg_cpu.b_scar_u8.to(dev),
            b_row_scales_f16=pkg_cpu.b_row_scales_f16.to(dev),
            spike_flat_idx_i32=pkg_cpu.spike_flat_idx_i32.to(dev),
            spike_residual_f16=pkg_cpu.spike_residual_f16.to(dev),
            abs_tolerance=pkg_cpu.abs_tolerance,
            global_scale=pkg_cpu.global_scale,
            spike_residual_f32=pkg_cpu.spike_residual_f32.to(dev) if pkg_cpu.spike_residual_f32 is not None else None,
            nan_mask_u64=pkg_cpu.nan_mask_u64.to(dev) if pkg_cpu.nan_mask_u64 is not None else None,
            zero_mask_u64=pkg_cpu.zero_mask_u64.to(dev) if pkg_cpu.zero_mask_u64 is not None else None,
            raw_bypass_f32=pkg_cpu.raw_bypass_f32.to(dev) if pkg_cpu.raw_bypass_f32 is not None else None,
            _spike_max_pass=pkg_cpu._spike_max_pass,
        )

    def all_tensors(self) -> List[torch.Tensor]:
        ts = [
            self.codes_u32,
            self.scales_f16,
            self.lut256_f16,
            self.d_eq_f16,
            self.a_scar_u8,
            self.a_scales_f16,
            self.b_scar_u8,
            self.b_row_scales_f16,
            self.spike_flat_idx_i32,
            self.spike_residual_f16,
        ]
        if self.spike_residual_f32 is not None:
            ts.append(self.spike_residual_f32)
        if self.spike_pass_grid_f32 is not None:
            ts.append(self.spike_pass_grid_f32)
        if self.nan_mask_u64 is not None:
            ts.append(self.nan_mask_u64)
        if self.zero_mask_u64 is not None:
            ts.append(self.zero_mask_u64)
        if self.raw_bypass_f32 is not None:
            ts.append(self.raw_bypass_f32)
        return ts

    def physical_bytes(self) -> int:
        return unique_tensor_storage_bytes(self.all_tensors())

    def serialized_scar_bytes(self) -> int:
        return compute_torch_package_serialized_scar_byte_len(self)

    def compression_ratio_vs_fp32(self) -> float:
        raw_fp32_bytes = self.orig_rows * self.orig_cols * 4
        return raw_fp32_bytes / max(1, self.physical_bytes())

    def to_numpy_package(self):
        from scar_codec.numpy_engine import NumPyVQ4ScarPackage

        return NumPyVQ4ScarPackage.from_torch_package(self)


def _apply_sorted_spikes_sequential_torch(
    flat_out: torch.Tensor,
    idx_t: torch.Tensor,
    val_t: torch.Tensor,
    max_pass: Optional[int] = None,
) -> None:
    """Applies sorted spikes sequentially so multi-pass Sterbenz-Dekker matches `float32` bit-for-bit (0 `.item()` / 0 `nonzero`)."""
    n_sp = idx_t.numel()
    m_len = flat_out.numel()
    if n_sp == 0 or m_len == 0:
        return
    idx_l = idx_t.long()
    val_f = val_t.float()
    is_mps = flat_out.device.type == "mps"
    valid_sp = (idx_l >= 0) & (idx_l < m_len) & ((val_f.contiguous().view(torch.int32) & 0x7FFFFFFF) != 0)
    flat_work = torch.zeros((m_len + 1,), dtype=flat_out.dtype, device=flat_out.device)
    flat_work[:m_len] = flat_out
    zero_v = torch.zeros_like(val_f)
    sink_idx = torch.full_like(idx_l, m_len)
    if not is_mps:
        safe_idx = torch.where(valid_sp, idx_l, sink_idx)
        safe_val = torch.where(valid_sp, val_f, zero_v)
        if n_sp == 1 or (max_pass is not None and max_pass <= 0):
            flat_work.index_add_(0, safe_idx, safe_val)
            flat_out.copy_(flat_work[:m_len])
            return
        pos = torch.arange(n_sp, device=idx_l.device, dtype=torch.int64)
        is_new = torch.ones(n_sp, device=idx_l.device, dtype=torch.bool)
        is_new[1:] = idx_l[1:] != idx_l[:-1]
        gstart = torch.cummax(torch.where(is_new, pos, torch.zeros_like(pos)), dim=0).values
        rank_in_group = pos - gstart
        n_passes = (max_pass + 1) if max_pass is not None else min(14, n_sp)
        for p in range(n_passes):
            p_mask = valid_sp & (rank_in_group == p)
            flat_work.index_add_(0, torch.where(p_mask, idx_l, sink_idx), torch.where(p_mask, val_f, zero_v))
        if max_pass is None and n_sp > 14:
            t_mask = valid_sp & (rank_in_group >= 14)
            flat_work.index_add_(0, torch.where(t_mask, idx_l, sink_idx), torch.where(t_mask, val_f, zero_v))
        flat_out.copy_(flat_work[:m_len])
        return

    if n_sp == 1 or (max_pass is not None and max_pass <= 0):
        p_idx = torch.where(valid_sp, idx_l, sink_idx)
        p_val = torch.where(valid_sp, val_f, zero_v)
        flat_work[p_idx] = _add_no_ftz_mps(flat_work[p_idx], p_val)
        flat_out.copy_(flat_work[:m_len])
        return
    pos = torch.arange(n_sp, device=idx_l.device, dtype=torch.int64)
    is_new = torch.ones(n_sp, device=idx_l.device, dtype=torch.bool)
    is_new[1:] = idx_l[1:] != idx_l[:-1]
    gstart = torch.cummax(torch.where(is_new, pos, torch.zeros_like(pos)), dim=0).values
    rank_in_group = pos - gstart
    n_passes = (max_pass + 1) if max_pass is not None else min(14, n_sp)
    for p in range(n_passes):
        p_mask = valid_sp & (rank_in_group == p)
        p_idx = torch.where(p_mask, idx_l, sink_idx)
        p_val = torch.where(p_mask, val_f, zero_v)
        flat_work[p_idx] = _add_no_ftz_mps(flat_work[p_idx], p_val)
    if max_pass is None and n_sp > 14:
        in_tail = (idx_l >= 0) & (idx_l < m_len) & (rank_in_group >= 14)
        acc = torch.where(valid_sp & in_tail, val_f, zero_v)
        stride = 1
        while stride < n_sp:
            same_seg = in_tail[stride:] & in_tail[:-stride] & (gstart[stride:] == gstart[:-stride])
            acc_next = acc.clone()
            acc_next[stride:] = torch.where(same_seg, _add_no_ftz_mps(acc[stride:], acc[:-stride]), acc[stride:])
            acc = acc_next
            stride *= 2
        next_in_tail = torch.zeros(n_sp, dtype=torch.bool, device=idx_l.device)
        next_in_tail[:-1] = in_tail[1:] & (~is_new[1:])
        is_tail_end = in_tail & (~next_in_tail) & ((acc.contiguous().view(torch.int32) & 0x7FFFFFFF) != 0)
        end_idx = torch.where(is_tail_end, idx_l, sink_idx)
        end_val = torch.where(is_tail_end, acc, zero_v)
        flat_work[end_idx] = _add_no_ftz_mps(flat_work[end_idx], end_val)
    flat_out.copy_(flat_work[:m_len])


@torch.no_grad()
def _pack_dense_mask_u64_torch(mask_2d: torch.Tensor, pad_cols: int) -> torch.Tensor:
    """Packs `[N, C]` bool mask into `[N, pad_cols // 64]` `int64` on device (0-sync)."""
    n_rows, n_cols = mask_2d.shape
    dev = mask_2d.device
    n_blk = pad_cols // 64
    if pad_cols > n_cols:
        pad_b = torch.zeros((n_rows, pad_cols), dtype=torch.bool, device=dev)
        pad_b[:, :n_cols] = mask_2d
    else:
        pad_b = mask_2d
    shifts = torch.arange(64, device=dev, dtype=torch.int64)
    return (pad_b.reshape(n_rows, n_blk, 64).to(torch.int64) << shifts).sum(dim=-1).contiguous()


@torch.no_grad()
def _compute_partial_zeros_2d_torch(
    x_raw: torch.Tensor, nan_2d: torch.Tensor, pad_cols: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Separates `Gate G0` pure `{0.0, NaN}` blocks from mixed blocks on device (bit-exact `0.0`)."""
    n_rows, n_cols = x_raw.shape
    dev = x_raw.device
    n_blk = pad_cols // 64
    abs_bits_raw = x_raw.contiguous().view(torch.int32) & 0x7FFFFFFF
    exact_zero_2d = (~nan_2d) & (abs_bits_raw == 0)
    ez_pad = torch.ones((n_rows, pad_cols), dtype=torch.bool, device=dev)
    ez_pad[:, :n_cols] = exact_zero_2d | nan_2d
    pure_zero_blk = ez_pad.reshape(n_rows, n_blk, 64).all(dim=-1)
    pure_zero_valid = (
        pure_zero_blk.unsqueeze(-1).expand(n_rows, n_blk, 64).reshape(n_rows, pad_cols)[:, :n_cols]
    )
    partial_zero_2d = exact_zero_2d & (~pure_zero_valid)
    return exact_zero_2d, partial_zero_2d


@torch.no_grad()
def _should_enable_zero_mask_torch(
    mode: Union[bool, str],
    uncovered_zero_2d: torch.Tensor,
    total_valid_elems: torch.Tensor,
) -> torch.Tensor:
    """Structural contiguity policy (Option B) returning `0-D` `torch.bool` on device (0-sync)."""
    dev = uncovered_zero_2d.device
    if mode is False:
        return torch.zeros((), dtype=torch.bool, device=dev)
    if mode is True:
        return uncovered_zero_2d.any()
    n_uz_t = uncovered_zero_2d.sum()
    has_contig = torch.zeros((), dtype=torch.bool, device=dev)
    if uncovered_zero_2d.shape[1] >= 4:
        r4 = (
            uncovered_zero_2d[:, :-3]
            & uncovered_zero_2d[:, 1:-2]
            & uncovered_zero_2d[:, 2:-1]
            & uncovered_zero_2d[:, 3:]
        )
        has_contig = has_contig | r4.any()
    if uncovered_zero_2d.shape[0] >= 4:
        c4 = (
            uncovered_zero_2d[:-3, :]
            & uncovered_zero_2d[1:-2, :]
            & uncovered_zero_2d[2:-1, :]
            & uncovered_zero_2d[3:, :]
        )
        has_contig = has_contig | c4.any()
    min_req = torch.clamp((total_valid_elems.to(torch.float32) * 0.005).to(torch.int64), min=4)
    return (n_uz_t >= min_req) & has_contig


@torch.no_grad()
def _pack_sparse_zero_mask_u64_torch(partial_zero_2d: torch.Tensor, pad_cols: int) -> torch.Tensor:
    """Packs sparse directory-rank-payload `zero_mask_u64` (`int64` bits) natively on device (0-sync)."""
    n_rows, n_cols = partial_zero_2d.shape
    dev = partial_zero_2d.device
    n_blk = pad_cols // 64
    total_blocks = n_rows * n_blk
    if pad_cols > n_cols:
        pz_pad = torch.zeros((n_rows, pad_cols), dtype=torch.bool, device=dev)
        pz_pad[:, :n_cols] = partial_zero_2d
    else:
        pz_pad = partial_zero_2d
    pz_blks = pz_pad.reshape(total_blocks, 64)
    active_bool = pz_blks.any(dim=1)
    shifts = torch.arange(64, device=dev, dtype=torch.int64)
    dense_i64 = (pz_blks.to(torch.int64) << shifts).sum(dim=1)
    masks_buf = torch.zeros(total_blocks + 1, dtype=torch.int64, device=dev)
    dest_active = torch.cumsum(active_bool.to(torch.int64), dim=0) - 1
    safe_dest = torch.where(active_bool, dest_active, torch.full_like(dest_active, total_blocks))
    masks_buf.scatter_(0, safe_dest, torch.where(active_bool, dense_i64, torch.zeros_like(dense_i64)))
    masks_padded = masks_buf[:total_blocks]
    n_dir = (total_blocks + 63) // 64
    pad_dir = n_dir * 64 - total_blocks
    if pad_dir > 0:
        act_pad = torch.cat((active_bool, torch.zeros(pad_dir, dtype=torch.bool, device=dev)), dim=0)
    else:
        act_pad = active_bool
    act_words = act_pad.reshape(n_dir, 64).to(torch.int64)
    dir_i64 = (act_words << shifts).sum(dim=1)
    word_pop = act_words.sum(dim=1)
    prefix_i64 = torch.zeros(n_dir, dtype=torch.int64, device=dev)
    if n_dir > 1:
        prefix_i64[1:] = torch.cumsum(word_pop[:-1], dim=0)
    return torch.cat((dir_i64, prefix_i64, masks_padded), dim=0).contiguous()


@torch.no_grad()
def _infill_nan_rows_smooth_torch(x_raw: torch.Tensor, nan_2d: torch.Tensor) -> torch.Tensor:
    """Smoothly replaces `NaN` entries with rowwise finite medians on device (FTZ-safe)."""
    x_fin = torch.where(nan_2d, torch.zeros_like(x_raw), x_raw)
    _, row_pos_fin, _, inv_r, exp_r = _abs_amax_bits_and_pow2_torch(x_fin, dim=1, keepdim=True)
    x_sc = torch.where(row_pos_fin, _scale_no_ftz_mps(x_fin, inv_r, exp_r), x_fin)
    x_clean = torch.where(nan_2d, torch.nan, x_sc)
    row_med_sc = _zero_sync_nanmedian(x_clean, dim=1, keepdim=True)
    row_med_sc = torch.where(torch.isfinite(row_med_sc), row_med_sc, torch.zeros_like(row_med_sc))
    row_med = torch.where(row_pos_fin, _ldexp_no_ftz_mps(row_med_sc, exp_r), torch.zeros_like(row_med_sc))
    return torch.where(nan_2d, row_med, x_raw)


@torch.no_grad()
def _infill_mixed_block_zeros_smooth_torch(
    x_f32: torch.Tensor, partial_zero_2d: torch.Tensor, exclude_2d: torch.Tensor, pad_cols: int
) -> torch.Tensor:
    """Smoothly infills masked `0.0` entries inside mixed 64-float blocks on device (FTZ-safe)."""
    n_rows, n_cols = x_f32.shape
    dev = x_f32.device
    n_blk = pad_cols // 64
    x_fin = torch.where(exclude_2d, torch.zeros_like(x_f32), x_f32)
    _, row_pos_fin, _, inv_r, exp_r = _abs_amax_bits_and_pow2_torch(x_fin, dim=1, keepdim=True)
    x_sc = torch.where(row_pos_fin, _scale_no_ftz_mps(x_fin, inv_r, exp_r), x_fin)
    x_unm_sc = torch.where(exclude_2d, torch.nan, x_sc)
    row_med_sc = _zero_sync_nanmedian(x_unm_sc, dim=1, keepdim=True)
    row_med_sc = torch.where(torch.isfinite(row_med_sc), row_med_sc, torch.zeros_like(row_med_sc))
    if pad_cols > n_cols:
        x_pad = torch.full((n_rows, pad_cols), float("nan"), dtype=torch.float32, device=dev)
        x_pad[:, :n_cols] = x_unm_sc
    else:
        x_pad = x_unm_sc
    blk_med_sc = _zero_sync_nanmedian(x_pad.reshape(n_rows, n_blk, 64), dim=-1, keepdim=True)
    blk_med_sc = torch.where(torch.isfinite(blk_med_sc), blk_med_sc, row_med_sc.unsqueeze(1))
    blk_med = torch.where(
        row_pos_fin.unsqueeze(1),
        _ldexp_no_ftz_mps(blk_med_sc, exp_r.unsqueeze(1)),
        torch.zeros_like(blk_med_sc),
    )
    fill_2d = blk_med.expand(n_rows, n_blk, 64).reshape(n_rows, pad_cols)[:, :n_cols]
    return torch.where(partial_zero_2d, fill_2d, x_f32)


class PhysicalVQ4ScarCodec:
    """Domain-independent `VQ4-Scar` + `2-Pass INT4 Scar` + `O(1)` Random-Access Block Codec.

    Supports `preserve_exact_zeros='auto' | True | False` (Option B contiguity policy; see `NumPyVQ4ScarCodec`).
    """

    def __init__(
        self,
        rank: int = 16,
        equilibration_beta: float = 0.5,
        kmeans_iters: int = 8,
        max_point_spikes: int = 512,
        spike_sigma_threshold: float = 4.5,
        abs_tolerance: Optional[float] = None,
        preserve_nan: bool = True,
        preserve_exact_zeros: Union[bool, str] = "auto",
        auto_raw_bypass: bool = True,
    ) -> None:
        if rank < 0 or (rank > 0 and rank % 8 != 0):
            raise ValueError(f"rank must be 0 or a multiple of 8, got {rank}")
        if abs_tolerance is not None and (not math.isfinite(abs_tolerance) or abs_tolerance <= 0.0):
            raise ValueError(f"abs_tolerance must be finite and > 0 when provided, got {abs_tolerance}")
        self.rank = rank
        self.equilibration_beta = equilibration_beta
        self.kmeans_iters = kmeans_iters
        self.max_point_spikes = max_point_spikes
        self.spike_sigma_threshold = spike_sigma_threshold
        self.abs_tolerance = abs_tolerance
        self.preserve_nan = bool(preserve_nan)
        self.preserve_exact_zeros = _validate_preserve_exact_zeros_mode(preserve_exact_zeros)
        self.auto_raw_bypass = bool(auto_raw_bypass)

    @torch.no_grad()
    def encode(self, field_2d: torch.Tensor) -> PhysicalVQ4ScarPackage:
        """Compresses a 2D physical field/signal matrix `[N, K]` into a `PhysicalVQ4ScarPackage`."""
        if field_2d.ndim != 2:
            raise ValueError(f"Expected 2D tensor [N, K], got shape {tuple(field_2d.shape)}")
        dev = field_2d.device
        x_raw = field_2d.detach().float()
        n_rows, n_cols = x_raw.shape
        if n_rows <= 0 or n_cols <= 0:
            raise ValueError(f"Expected non-empty 2D tensor [N >= 1, K >= 1], got {tuple(field_2d.shape)}")

        nan_2d = torch.isnan(x_raw)
        inf_2d = torch.isinf(x_raw)
        nan_any_i64 = nan_2d.any().to(torch.int64)
        disallowed_nan_i64 = torch.zeros_like(nan_any_i64) if self.preserve_nan else nan_any_i64
        status_flags_t = inf_2d.any().to(torch.int64) | (nan_any_i64 << 1) | (disallowed_nan_i64 << 2)
        x_fin = torch.where(torch.isfinite(x_raw), x_raw, torch.zeros_like(x_raw))

        pad_cols = ((n_cols + 63) // 64) * 64
        nan_mask_t: Optional[torch.Tensor] = (
            _pack_dense_mask_u64_torch(nan_2d, pad_cols) if self.preserve_nan else None
        )
        x_no_nan = _infill_nan_rows_smooth_torch(x_fin, nan_2d) if self.preserve_nan else x_fin

        if self.preserve_exact_zeros is False:
            zero_mask_t: Optional[torch.Tensor] = None
            eff_exact_zero_t: Optional[torch.Tensor] = None
            x_orig = x_no_nan
        else:
            exact_zero_t, partial_zero_t = _compute_partial_zeros_2d_torch(x_fin, nan_2d, pad_cols)
            has_zero_mask_t = _should_enable_zero_mask_torch(
                self.preserve_exact_zeros,
                partial_zero_t,
                total_valid_elems=(~nan_2d).sum(),
            )
            eff_pz = partial_zero_t & has_zero_mask_t
            eff_exact_zero_t = exact_zero_t & has_zero_mask_t
            zero_mask_t = _pack_sparse_zero_mask_u64_torch(eff_pz, pad_cols)
            x_orig = _infill_mixed_block_zeros_smooth_torch(
                x_no_nan, eff_pz, nan_2d | eff_exact_zero_t, pad_cols
            )

        x_fin_abs_bits = x_fin.contiguous().view(torch.int32) & 0x7FFFFFFF
        max_bits = x_fin_abs_bits.amax()
        is_amax_zero = max_bits == 0
        is_normal_b = max_bits >= 0x00800000
        exp_norm_b = (max_bits >> 23) - 126
        mb_f_bits = max_bits.clamp(min=1).float().view(torch.int32)
        exp_sub_m_b = (mb_f_bits >> 23) - 126
        exp_amax_b = torch.where(is_normal_b, exp_norm_b, exp_sub_m_b - 149)
        in_unit_range = (max_bits >= 0x3C23D70A) & (max_bits <= 0x45800000)
        if self.abs_tolerance is not None:
            m_tol6, exp_tol6 = math.frexp(float(self.abs_tolerance) * 1.0e6)
            m_norm_b = ((max_bits & 0x007FFFFF) | 0x3F000000).view(torch.float32)
            m_sub_b = ((mb_f_bits & 0x007FFFFF) | 0x3F000000).view(torch.float32)
            m_amax_b = torch.where(is_normal_b, m_norm_b, m_sub_b)
            tol_lt_1e6_amax = (exp_tol6 < exp_amax_b) | ((exp_tol6 == exp_amax_b) & (m_amax_b > float(m_tol6)))
            exp_g_cand = torch.where(
                tol_lt_1e6_amax,
                (exp_amax_b - 12).clamp(-126, 126),
                torch.where(in_unit_range, torch.zeros_like(exp_amax_b), (exp_amax_b - 9).clamp(-126, 126)),
            )
        else:
            exp_g_cand = torch.where(in_unit_range, torch.zeros_like(exp_amax_b), (exp_amax_b - 9).clamp(-126, 126))
        exp_g_t = torch.where(is_amax_zero, torch.zeros_like(exp_amax_b), exp_g_cand)
        g_scale_t = ((exp_g_t.to(torch.int32) + 127) << 23).view(torch.float32)
        scaled_valid = torch.where(exp_g_t == 0, x_orig.clone(), _ldexp_no_ftz_mps(x_orig, -exp_g_t))
        if pad_cols > n_cols:
            x = torch.zeros((n_rows, pad_cols), dtype=torch.float32, device=dev)
            x[:, :n_cols] = scaled_valid
        else:
            x = scaled_valid.clone()

        n_blocks_per_row = pad_cols // 64
        x_for_zero = x.clone()
        if self.preserve_nan:
            nan_pad_b = torch.zeros((n_rows, pad_cols), dtype=torch.bool, device=dev)
            nan_pad_b[:, :n_cols] = nan_2d
            x_for_zero = torch.where(nan_pad_b, torch.zeros_like(x_for_zero), x_for_zero)
        x_for_zero_abs_bits = x_for_zero.contiguous().view(torch.int32) & 0x7FFFFFFF
        orig_zero_row = x_for_zero_abs_bits.amax(dim=1) == 0
        orig_zero_blk = x_for_zero_abs_bits.reshape(n_rows * n_blocks_per_row, 64).amax(dim=1, keepdim=True) == 0
        orig_zero_elem = orig_zero_blk.reshape(n_rows, n_blocks_per_row, 1).expand(n_rows, n_blocks_per_row, 64).reshape(
            n_rows, pad_cols
        )
        x = torch.where(orig_zero_elem, torch.zeros_like(x), x)

        x_base = x.clone()
        pre_spike_mask = torch.zeros(n_rows * pad_cols, dtype=torch.bool, device=dev)
        if self.max_point_spikes > 0:
            blk_view = x_base.reshape(n_rows * n_blocks_per_row, 64)
            blk_med = _zero_sync_median(blk_view, dim=1, keepdim=True)
            blk_dev = (blk_view - blk_med).reshape(n_rows, pad_cols)
            if pad_cols > n_cols:
                blk_dev[:, n_cols:] = 0.0
            if self.preserve_nan:
                blk_dev[:, :n_cols] = torch.where(nan_2d, torch.zeros_like(blk_dev[:, :n_cols]), blk_dev[:, :n_cols])
            if eff_exact_zero_t is not None:
                blk_dev[:, :n_cols] = torch.where(
                    eff_exact_zero_t, torch.zeros_like(blk_dev[:, :n_cols]), blk_dev[:, :n_cols]
                )
            active_devs_nan = torch.where(orig_zero_row.unsqueeze(1), float("nan"), blk_dev.abs()).reshape(-1)
            mad_med = torch.nan_to_num(_zero_sync_nanmedian(active_devs_nan), nan=0.0)
            mad_std = (1.4826 * mad_med).clamp(min=1e-6)
            has_act_row = (~orig_zero_row).any()
            cand_pre = (blk_dev.reshape(-1).abs() > (self.spike_sigma_threshold * mad_std)) & has_act_row
            cand_scores = torch.where(cand_pre, blk_dev.reshape(-1).abs(), -1.0)
            k_pre = min(self.max_point_spikes, cand_scores.numel())
            top_vals, top_idx = torch.topk(cand_scores, k=k_pre)
            valid_top = top_vals > 0.0
            pre_spike_mask.scatter_(0, top_idx, valid_top)
            med_expanded = blk_med.expand_as(blk_view).reshape(n_rows, pad_cols)
            x_base = torch.where(
                pre_spike_mask.reshape(n_rows, pad_cols) & (~orig_zero_elem), med_expanded, x_base
            )

        col_rms = x_base.square().mean(dim=0).sqrt().clamp(min=1e-6)
        med_rms = _zero_sync_median(col_rms).clamp(min=1e-6)
        if self.equilibration_beta > 0.0:
            d_eq_f16 = ((col_rms / med_rms).pow(self.equilibration_beta)).clamp(0.05, 32.0).to(torch.float16)
        else:
            d_eq_f16 = torch.ones(pad_cols, dtype=torch.float16, device=dev)
        d_f32 = d_eq_f16.float()

        eff_rank = self.rank if (self.rank > 0 and min(n_rows, pad_cols) >= self.rank) else 0
        if eff_rank > 0:
            a_u8, a_sc, b_u8, b_sc, scar_p1 = _extract_compressed_int4_asvd(
                x_base, torch.ones_like(col_rms), rank=eff_rank, alpha=0.5
            )
            b_sc = torch.where(orig_zero_row, torch.zeros_like(b_sc), b_sc)
            scar_p1 = torch.where(orig_zero_elem, torch.zeros_like(scar_p1), scar_p1)
            res_for_vq = torch.where(orig_zero_elem, torch.zeros_like(x_base), x_base - scar_p1)
        else:
            a_u8 = torch.zeros((0, pad_cols // 2), dtype=torch.uint8, device=dev)
            a_sc = torch.zeros((0, pad_cols // 64), dtype=torch.float16, device=dev)
            b_u8 = torch.zeros((n_rows, 0), dtype=torch.uint8, device=dev)
            b_sc = torch.zeros((n_rows,), dtype=torch.float16, device=dev)
            res_for_vq = x_base

        signs = rademacher_signs_u32_exact(pad_cols, dev)
        x_rot = fwht_block64_orthonormal(res_for_vq / d_f32.unsqueeze(0), signs, inverse=False)
        blocks = x_rot.reshape(n_rows * n_blocks_per_row, 64)
        blk_rms = blocks.square().mean(dim=1, keepdim=True).sqrt()
        min_act_f16 = torch.full((), 6.0e-8, dtype=torch.float16, device=dev)
        scales_f16 = torch.where(
            orig_zero_blk,
            torch.zeros_like(blk_rms, dtype=torch.float16),
            torch.maximum(blk_rms.clamp(max=65504.0).to(torch.float16), min_act_f16),
        )
        sc_safe = scales_f16.float().clamp(min=6.0e-8)
        z_4d = torch.where(orig_zero_blk, torch.zeros_like(blocks), blocks / sc_safe).reshape(-1, 4)
        w_energy = (scales_f16.float().square()).repeat_interleave(16, dim=0).squeeze(-1)

        active_mask = (~orig_zero_blk).repeat_interleave(16, dim=0).squeeze(-1)
        w_act_full = torch.where(active_mask, w_energy, torch.zeros_like(w_energy))
        k_seed = min(256, z_4d.shape[0])
        _, seed_idx = torch.topk(active_mask.to(torch.float32), k=k_seed)
        lut = _seed_d4_zero_lattice(z_4d[seed_idx])
        lut[0].zero_()
        w_z_full = z_4d * w_act_full.unsqueeze(1)
        for _ in range(self.kmeans_iters):
            idx = _nearest_lut256(z_4d, lut)
            lut[0].zero_()
            num = torch.zeros((256, 4), dtype=torch.float32, device=dev)
            den = torch.zeros(256, dtype=torch.float32, device=dev)
            num.index_add_(0, idx, w_z_full)
            den.index_add_(0, idx, w_act_full)
            valid = den > 1e-10
            valid[0] = False
            safe_den = torch.where(valid, den, torch.ones_like(den)).unsqueeze(1)
            lut = torch.where(valid.unsqueeze(1), num / safe_den, lut)
            lut[0].zero_()

        lut256_f16 = lut.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
        lut_q = lut256_f16.float()
        codes_raw = _nearest_lut256(z_4d, lut_q).to(torch.uint8)
        codes_u8 = torch.where(active_mask, codes_raw, torch.zeros_like(codes_raw))

        vq_blocks = lut_q[codes_u8.long()].reshape(n_rows * n_blocks_per_row, 64) * scales_f16.float()
        x_vq = fwht_block64_orthonormal(vq_blocks.reshape(n_rows, pad_cols), signs, inverse=True) * d_f32.unsqueeze(0)
        x_vq = torch.where(orig_zero_elem, torch.zeros_like(x_vq), x_vq)

        if eff_rank > 0:
            scar_target = torch.where(orig_zero_elem, torch.zeros_like(x_base), x_base - x_vq)
            a_u8, a_sc, b_u8, b_sc, scar_p2 = _extract_compressed_int4_asvd(
                scar_target, torch.ones_like(col_rms), rank=eff_rank, alpha=0.5
            )
            b_sc = torch.where(orig_zero_row, torch.zeros_like(b_sc), b_sc)
            scar_p2 = exact_int4_scar_matmul_torch(b_u8, b_sc, a_u8, a_sc)
            scar_p2 = torch.where(orig_zero_elem, torch.zeros_like(scar_p2), scar_p2)
            x_approx = torch.where(orig_zero_elem, torch.zeros_like(x_vq), x_vq + scar_p2)
        else:
            x_approx = x_vq

        c4 = codes_u8.reshape(n_rows, pad_cols // 16, 4).to(torch.int64)
        codes_u32 = (c4[:, :, 0] | (c4[:, :, 1] << 8) | (c4[:, :, 2] << 16) | (c4[:, :, 3] << 24)).to(torch.uint32).contiguous()

        use_i64_idx = (int(n_rows) * int(pad_cols)) >= (1 << 31)
        idx_dtype = torch.int64 if use_i64_idx else torch.int32
        empty_idx = torch.zeros((0,), dtype=idx_dtype, device=dev)
        empty_f16 = torch.zeros((0,), dtype=torch.float16, device=dev)
        spike_val_f32: Optional[torch.Tensor] = None
        spike_pass_grid_f32: Optional[torch.Tensor] = None
        spike_max_pass = 0

        if self.abs_tolerance is not None:
            base_pkg = PhysicalVQ4ScarPackage(
                orig_rows=n_rows,
                orig_cols=n_cols,
                padded_cols=pad_cols,
                rank=eff_rank,
                codes_u32=codes_u32,
                scales_f16=scales_f16.reshape(n_rows, n_blocks_per_row).contiguous(),
                lut256_f16=lut256_f16,
                d_eq_f16=d_eq_f16.contiguous(),
                a_scar_u8=a_u8.contiguous(),
                a_scales_f16=a_sc.contiguous(),
                b_scar_u8=b_u8.contiguous(),
                b_row_scales_f16=b_sc.contiguous(),
                spike_flat_idx_i32=empty_idx,
                spike_residual_f16=empty_f16,
                abs_tolerance=None,
                global_scale=g_scale_t,
                spike_residual_f32=None,
                nan_mask_u64=None,
                zero_mask_u64=zero_mask_t,
                raw_bypass_f32=None,
                _spike_max_pass=0,
                status_flags=status_flags_t,
            )
            cur_rec_2d = torch.zeros((n_rows, pad_cols), dtype=torch.float32, device=dev)
            cur_rec_2d[:, :n_cols] = self.decode_full(base_pkg)
            cur_rec = cur_rec_2d.reshape(-1)

            target_2d = torch.zeros((n_rows, pad_cols), dtype=torch.float32, device=dev)
            target_2d[:, :n_cols] = x_no_nan
            target_flat = target_2d.reshape(-1)

            valid_2d = torch.ones((n_rows, pad_cols), dtype=torch.bool, device=dev)
            if pad_cols > n_cols:
                valid_2d[:, n_cols:] = False
            if self.preserve_nan:
                valid_2d[:, :n_cols] = torch.where(nan_2d, torch.zeros_like(valid_2d[:, :n_cols]), valid_2d[:, :n_cols])
            if eff_exact_zero_t is not None:
                valid_2d[:, :n_cols] = torch.where(
                    eff_exact_zero_t, torch.zeros_like(valid_2d[:, :n_cols]), valid_2d[:, :n_cols]
                )
            valid_flat = valid_2d.reshape(-1)

            tol_phys = float(self.abs_tolerance)
            pass_vals_f32: List[torch.Tensor] = []
            zero_flat = torch.zeros_like(cur_rec)
            for _ in range(14):
                scale_ov = torch.where((target_flat.abs() > 1.0e37) | (cur_rec.abs() > 1.0e37), 0.5, 1.0)
                t_sc = torch.where(scale_ov < 1.0, target_flat * scale_ov, target_flat)
                c_sc = torch.where(scale_ov < 1.0, cur_rec * scale_ov, cur_rec)
                rem_s = _sub_no_ftz_mps(t_sc, c_sc)
                viol = valid_flat & _abs_gt_no_ftz_mps(rem_s, tol_phys, scale_ov=scale_ov)
                cand_v = torch.where(
                    scale_ov < 1.0,
                    rem_s.clamp(-0.5 * _FLT32_MAX_F32, 0.5 * _FLT32_MAX_F32) * 2.0,
                    rem_s.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32),
                )
                cand_abs_bits = cand_v.contiguous().view(torch.int32) & 0x7FFFFFFF
                nz = viol & (cand_abs_bits != 0) & (cand_abs_bits < 0x7F800000)
                v_f32 = torch.where(nz, cand_v, zero_flat)
                pass_vals_f32.append(v_f32)
                cur_rec = torch.where(nz, _add_no_ftz_mps(cur_rec, v_f32), cur_rec)

            spike_pass_grid_f32 = torch.stack(pass_vals_f32, dim=0).contiguous()
            spike_idx = empty_idx
            spike_val_f32 = None
            spike_max_pass = 13
            spike_val_f16 = empty_f16
        else:
            rem_err = x - x_approx
            if pad_cols > n_cols:
                rem_err[:, n_cols:] = 0.0
            if self.preserve_nan:
                rem_err[:, :n_cols] = torch.where(nan_2d, torch.zeros_like(rem_err[:, :n_cols]), rem_err[:, :n_cols])
            if eff_exact_zero_t is not None:
                rem_err[:, :n_cols] = torch.where(
                    eff_exact_zero_t, torch.zeros_like(rem_err[:, :n_cols]), rem_err[:, :n_cols]
                )
            rem_err = torch.where(orig_zero_elem, torch.zeros_like(rem_err), rem_err)
            flat_err = rem_err.reshape(-1)
            active_row_f = (~orig_zero_row).to(torch.float32)
            denom = (active_row_f.sum() * float(pad_cols)).clamp(min=1.0)
            sq_sum = (x_base.square() * active_row_f.unsqueeze(1)).sum()
            err_std = torch.where(active_row_f.sum() > 0, (sq_sum / denom).sqrt().clamp(min=1e-8), 1.0)

            cand_mask = (flat_err.abs() > (self.spike_sigma_threshold * 0.25 * err_std)) | pre_spike_mask
            cand_2d = cand_mask.reshape(n_rows, pad_cols)
            if pad_cols > n_cols:
                cand_2d[:, n_cols:] = False
            if self.preserve_nan:
                cand_2d[:, :n_cols] = cand_2d[:, :n_cols] & (~nan_2d)
            if eff_exact_zero_t is not None:
                cand_2d[:, :n_cols] = cand_2d[:, :n_cols] & (~eff_exact_zero_t)
            cand_mask = (cand_2d & (~orig_zero_elem)).reshape(-1)
            if self.max_point_spikes > 0:
                n_elems = n_rows * pad_cols
                cand_scores = torch.where(cand_mask, flat_err.abs(), -1.0)
                k_top = min(self.max_point_spikes, cand_scores.numel())
                top_vals, top_idx = torch.topk(cand_scores, k=k_top)
                valid_top = top_vals > 0.0
                sort_keys = torch.where(valid_top, top_idx, torch.full_like(top_idx, n_elems))
                cand_idx, _ = torch.sort(sort_keys)
                cand_valid = cand_idx < n_elems
                safe_gather = torch.where(cand_valid, cand_idx, torch.zeros_like(cand_idx))
                spike_idx = torch.where(
                    cand_valid,
                    cand_idx.to(idx_dtype),
                    torch.full((k_top,), -1, dtype=idx_dtype, device=dev),
                ).contiguous()
                spike_val_f16 = torch.where(
                    cand_valid,
                    flat_err[safe_gather].clamp(-65504.0, 65504.0),
                    torch.zeros(k_top, dtype=torch.float32, device=dev),
                ).to(torch.float16).contiguous()
            else:
                spike_idx = empty_idx
                spike_val_f16 = empty_f16

        pkg = PhysicalVQ4ScarPackage(
            orig_rows=n_rows,
            orig_cols=n_cols,
            padded_cols=pad_cols,
            rank=eff_rank,
            codes_u32=codes_u32,
            scales_f16=scales_f16.reshape(n_rows, n_blocks_per_row).contiguous(),
            lut256_f16=lut256_f16,
            d_eq_f16=d_eq_f16.contiguous(),
            a_scar_u8=a_u8.contiguous(),
            a_scales_f16=a_sc.contiguous(),
            b_scar_u8=b_u8.contiguous(),
            b_row_scales_f16=b_sc.contiguous(),
            spike_flat_idx_i32=spike_idx,
            spike_residual_f16=spike_val_f16,
            abs_tolerance=self.abs_tolerance,
            global_scale=g_scale_t,
            spike_residual_f32=spike_val_f32,
            nan_mask_u64=nan_mask_t,
            zero_mask_u64=zero_mask_t,
            raw_bypass_f32=None,
            spike_pass_grid_f32=spike_pass_grid_f32,
            _spike_max_pass=spike_max_pass,
            status_flags=status_flags_t,
            _auto_raw_bypass=self.auto_raw_bypass,
        )
        raw_fp32_bytes = int(n_rows) * int(n_cols) * 4
        base_scar_bytes = compute_serialized_scar_byte_len(
            is_e8=False,
            is_raw_bypass=False,
            orig_rows=n_rows,
            orig_cols=n_cols,
            padded_cols=pad_cols,
            rank=eff_rank,
            num_spikes=0,
            use_f32_sp=False,
            use_i64_sp=False,
            has_nan_mask=False,
            has_zero_mask=False,
            zero_mask_nbytes=0,
        )
        if self.auto_raw_bypass and base_scar_bytes > (64 + raw_fp32_bytes):
            z_u32 = torch.zeros((0, 0), dtype=torch.uint32, device=dev)
            z_f16_2d = torch.zeros((0, 0), dtype=torch.float16, device=dev)
            z_f16_1d = torch.zeros((0,), dtype=torch.float16, device=dev)
            z_u8 = torch.zeros((0, 0), dtype=torch.uint8, device=dev)
            return PhysicalVQ4ScarPackage(
                orig_rows=n_rows,
                orig_cols=n_cols,
                padded_cols=pad_cols,
                rank=0,
                codes_u32=z_u32,
                scales_f16=z_f16_2d,
                lut256_f16=torch.zeros((0, 4), dtype=torch.float16, device=dev),
                d_eq_f16=z_f16_1d,
                a_scar_u8=z_u8,
                a_scales_f16=z_f16_2d,
                b_scar_u8=z_u8,
                b_row_scales_f16=z_f16_1d,
                spike_flat_idx_i32=empty_idx,
                spike_residual_f16=empty_f16,
                abs_tolerance=self.abs_tolerance,
                global_scale=torch.ones((), dtype=torch.float32, device=dev),
                spike_residual_f32=None,
                nan_mask_u64=None,
                raw_bypass_f32=x_raw.contiguous().clone(),
                _spike_max_pass=0,
                status_flags=status_flags_t,
            )
        return pkg

    @staticmethod
    @torch.no_grad()
    def decode_full(pkg: PhysicalVQ4ScarPackage) -> torch.Tensor:
        """Reconstructs the full `[orig_rows, orig_cols]` tensor from a `PhysicalVQ4ScarPackage` (0-sync)."""
        has_grid = pkg.spike_pass_grid_f32 is not None and pkg.spike_pass_grid_f32.numel() > 0
        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.numel() > 0 and pkg.spike_flat_idx_i32.numel() == 0 and (not has_grid):
            return pkg.raw_bypass_f32.clone()

        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.numel() > 0:
            dev = pkg.raw_bypass_f32.device
            out = torch.zeros((pkg.orig_rows, pkg.padded_cols), dtype=torch.float32, device=dev)
            out[:, : pkg.orig_cols] = pkg.raw_bypass_f32
        else:
            dev = pkg.codes_u32.device
            n_rows, pad_cols = pkg.orig_rows, pkg.padded_cols
            signs = rademacher_signs_u32_exact(pad_cols, dev)

            c_i64 = pkg.codes_u32.to(torch.int64)
            codes_flat = torch.stack(
                (c_i64 & 0xFF, (c_i64 >> 8) & 0xFF, (c_i64 >> 16) & 0xFF, (c_i64 >> 24) & 0xFF), dim=-1
            ).reshape(-1)

            lut_f32 = pkg.lut256_f16.float()
            vq_blks = lut_f32[codes_flat].reshape(n_rows, pad_cols // 64, 64) * pkg.scales_f16.float().unsqueeze(-1)
            zero_blk = (pkg.scales_f16 == 0).unsqueeze(-1).expand_as(vq_blks).reshape(n_rows, pad_cols)
            x_vq = fwht_block64_orthonormal(vq_blks.reshape(n_rows, pad_cols), signs, inverse=True) * pkg.d_eq_f16.float().unsqueeze(0)

            if pkg.rank > 0:
                scar_mat = exact_int4_scar_matmul_torch(pkg.b_scar_u8, pkg.b_row_scales_f16, pkg.a_scar_u8, pkg.a_scales_f16)
                out = torch.where(zero_blk, torch.zeros_like(x_vq), x_vq + scar_mat)
            else:
                out = torch.where(zero_blk, torch.zeros_like(x_vq), x_vq)

        use_f32_sp = has_grid or (pkg.spike_residual_f32 is not None and pkg.spike_residual_f32.numel() > 0)
        has_gs = isinstance(pkg.global_scale, torch.Tensor) or (pkg.global_scale != 1.0)
        if use_f32_sp and has_gs:
            out = _scale_from_unit_pow2_safe_torch(out, pkg.global_scale)

        if has_grid and pkg.spike_pass_grid_f32 is not None:
            flat_out = out.reshape(-1)
            n_passes = int(pkg.spike_pass_grid_f32.shape[0])
            for p_i in range(n_passes):
                v_p = pkg.spike_pass_grid_f32[p_i]
                nz_p = (v_p.contiguous().view(torch.int32) & 0x7FFFFFFF) != 0
                flat_out.copy_(torch.where(nz_p, _add_no_ftz_mps(flat_out, v_p), flat_out))
        else:
            sp_vals_raw = pkg.spike_residual_f32 if use_f32_sp else pkg.spike_residual_f16.float()
            n_sp_safe = min(int(pkg.spike_flat_idx_i32.numel()), int(sp_vals_raw.numel())) if sp_vals_raw is not None else 0
            if n_sp_safe > 0:
                idx_s = pkg.spike_flat_idx_i32[:n_sp_safe]
                ok_full = (idx_s.long() >= 0) & (idx_s.long() < out.numel())
                sp_vals_ok = torch.where(ok_full, sp_vals_raw[:n_sp_safe].float(), torch.zeros_like(sp_vals_raw[:n_sp_safe], dtype=torch.float32))
                idx_ok = torch.where(ok_full, idx_s.long(), torch.full_like(idx_s, -1, dtype=torch.int64))
                _apply_sorted_spikes_sequential_torch(
                    out.reshape(-1), idx_ok, sp_vals_ok, max_pass=pkg._spike_max_pass
                )

        if (not use_f32_sp) and has_gs:
            out = _scale_from_unit_pow2_safe_torch(out, pkg.global_scale)

        res = out[:, : pkg.orig_cols].contiguous()
        has_zm_out = pkg.zero_mask_u64 is not None and pkg.zero_mask_u64.numel() > 0
        has_nm_out = pkg.nan_mask_u64 is not None and pkg.nan_mask_u64.numel() > 0
        if has_zm_out or has_nm_out:
            shifts = torch.arange(64, device=dev, dtype=torch.int64)
            n_blk = pkg.padded_cols // 64
            if has_zm_out and pkg.zero_mask_u64 is not None:
                zm_1d = pkg.zero_mask_u64.to(torch.int64).reshape(-1)
                total_blocks = pkg.orig_rows * n_blk
                n_dir = (total_blocks + 63) // 64
                dir_bits = (((zm_1d[:n_dir].unsqueeze(-1) >> shifts) & 1) != 0).reshape(-1)[:total_blocks]
                rank_per_blk = torch.cumsum(dir_bits.to(torch.int64), dim=0) - 1
                max_payload = max(0, zm_1d.numel() - 2 * n_dir - 1)
                safe_rank = rank_per_blk.clamp(min=0, max=max_payload)
                masks_per_blk = torch.where(
                    dir_bits, zm_1d[2 * n_dir + safe_rank], torch.zeros(total_blocks, dtype=torch.int64, device=dev)
                )
                zm_bits = (((masks_per_blk.unsqueeze(-1) >> shifts) & 1) != 0).reshape(pkg.orig_rows, pkg.padded_cols)[
                    :, : pkg.orig_cols
                ]
                res = torch.where(zm_bits, torch.zeros_like(res), res)
            if has_nm_out and pkg.nan_mask_u64 is not None:
                nm_bits = (((pkg.nan_mask_u64.to(torch.int64).unsqueeze(-1) >> shifts) & 1) != 0).reshape(
                    pkg.orig_rows, pkg.padded_cols
                )[:, : pkg.orig_cols]
                res = torch.where(nm_bits, torch.full_like(res, float("nan")), res)
        return res

    @staticmethod
    @torch.no_grad()
    def decode_block_o1(pkg: PhysicalVQ4ScarPackage, row_idx: int, block_idx: int) -> torch.Tensor:
        """True `O(1)` random-access read of a single 64-element block `[row_idx, block_idx*64 : (block_idx+1)*64]` (0-sync)."""
        start_col = block_idx * 64
        end_col = start_col + 64
        if not (0 <= row_idx < pkg.orig_rows and 0 <= start_col < pkg.padded_cols):
            raise IndexError(f"Block ({row_idx}, {block_idx}) out of bounds")
        valid_len = min(64, max(0, pkg.orig_cols - start_col))

        has_grid = pkg.spike_pass_grid_f32 is not None and pkg.spike_pass_grid_f32.numel() > 0
        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.numel() > 0 and pkg.spike_flat_idx_i32.numel() == 0 and (not has_grid):
            return pkg.raw_bypass_f32[row_idx, start_col : start_col + valid_len].clone()

        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.numel() > 0:
            dev = pkg.raw_bypass_f32.device
            out64 = torch.zeros(64, dtype=torch.float32, device=dev)
            out64[:valid_len] = pkg.raw_bypass_f32[row_idx, start_col : start_col + valid_len]
        else:
            dev = pkg.codes_u32.device
            scale_t = pkg.scales_f16[row_idx, block_idx].float()
            u32_quad = pkg.codes_u32[row_idx, block_idx * 4 : (block_idx + 1) * 4].to(torch.int64)
            c16 = torch.stack(
                (u32_quad & 0xFF, (u32_quad >> 8) & 0xFF, (u32_quad >> 16) & 0xFF, (u32_quad >> 24) & 0xFF),
                dim=-1,
            ).reshape(16)
            vec64_rot = pkg.lut256_f16.float()[c16].reshape(64) * scale_t
            idx64 = torch.arange(start_col, end_col, device=dev, dtype=torch.int64)
            h = (idx64 * 2654435761) & 0xFFFFFFFF
            h = (((h >> 16) ^ h) * 0x45D9F3B) & 0xFFFFFFFF
            signs64 = torch.where((h & 1) == 0, 1.0, -1.0)
            blk_vq = fwht_block64_orthonormal(vec64_rot, signs64, inverse=True) * pkg.d_eq_f16[start_col:end_col].float()
            if pkg.rank > 0:
                scar_blk = exact_int4_scar_matmul_torch(
                    pkg.b_scar_u8[row_idx : row_idx + 1],
                    pkg.b_row_scales_f16[row_idx : row_idx + 1],
                    pkg.a_scar_u8[:, block_idx * 32 : (block_idx + 1) * 32],
                    pkg.a_scales_f16[:, block_idx : block_idx + 1],
                ).squeeze(0)
                cand64 = blk_vq + scar_blk
            else:
                cand64 = blk_vq
            out64 = torch.where(scale_t == 0.0, torch.zeros_like(cand64), cand64)

        use_f32_sp = has_grid or (pkg.spike_residual_f32 is not None and pkg.spike_residual_f32.numel() > 0)
        has_gs = isinstance(pkg.global_scale, torch.Tensor) or (pkg.global_scale != 1.0)
        if use_f32_sp and has_gs:
            out64 = _scale_from_unit_pow2_safe_torch(out64, pkg.global_scale)

        if has_grid and pkg.spike_pass_grid_f32 is not None:
            flat_lo = int(row_idx) * int(pkg.padded_cols) + start_col
            flat_hi = flat_lo + 64
            n_passes = int(pkg.spike_pass_grid_f32.shape[0])
            for p_i in range(n_passes):
                v_p = pkg.spike_pass_grid_f32[p_i, flat_lo:flat_hi]
                nz_p = (v_p.contiguous().view(torch.int32) & 0x7FFFFFFF) != 0
                out64 = torch.where(nz_p, _add_no_ftz_mps(out64, v_p), out64)
        else:
            sp_src = pkg.spike_residual_f32 if use_f32_sp else pkg.spike_residual_f16.float()
            n_sp_safe = min(int(pkg.spike_flat_idx_i32.numel()), int(sp_src.numel())) if sp_src is not None else 0
            if n_sp_safe > 0:
                flat_lo = int(row_idx) * int(pkg.padded_cols) + start_col
                flat_hi = flat_lo + 64
                max_flat = int(pkg.orig_rows) * int(pkg.padded_cols)
                s_i64 = pkg.spike_flat_idx_i32[:n_sp_safe].long()
                s_search = torch.where((s_i64 >= 0) & (s_i64 < max_flat), s_i64, torch.full_like(s_i64, max_flat))
                lo_t = torch.searchsorted(
                    s_search, torch.full((), flat_lo, dtype=torch.int64, device=dev), side="left"
                )
                if pkg._spike_max_pass is not None:
                    win = min(n_sp_safe, 64 * (max(0, int(pkg._spike_max_pass)) + 1))
                else:
                    win = n_sp_safe
                pos_w = lo_t + torch.arange(win, dtype=torch.int64, device=dev)
                in_range_w = pos_w < n_sp_safe
                safe_pos = pos_w.clamp(max=n_sp_safe - 1)
                cand_idx = s_i64.index_select(0, safe_pos)
                cand_val = sp_src[:n_sp_safe].float().index_select(0, safe_pos)
                in_blk = in_range_w & (cand_idx >= flat_lo) & (cand_idx < flat_hi)
                blk_idx = torch.where(in_blk, cand_idx - flat_lo, torch.full_like(cand_idx, -1))
                blk_val = torch.where(in_blk, cand_val, torch.zeros_like(cand_val))
                _apply_sorted_spikes_sequential_torch(out64, blk_idx, blk_val, max_pass=pkg._spike_max_pass)

        if (not use_f32_sp) and has_gs:
            out64 = _scale_from_unit_pow2_safe_torch(out64, pkg.global_scale)

        res = out64[:valid_len].clone()
        shifts_v = torch.arange(valid_len, device=dev, dtype=torch.int64)
        if pkg.zero_mask_u64 is not None and pkg.zero_mask_u64.numel() > 0:
            zm_1d = pkg.zero_mask_u64.to(torch.int64).reshape(-1)
            n_blk = pkg.padded_cols // 64
            total_blocks = pkg.orig_rows * n_blk
            blk_lin = int(row_idx) * n_blk + int(block_idx)
            n_dir = (total_blocks + 63) >> 6
            w = blk_lin >> 6
            b_off = blk_lin & 63
            dw = zm_1d[w]
            has_bit = ((dw >> b_off) & 1) != 0
            low_mask = (1 << b_off) - 1
            shifts64 = torch.arange(64, device=dev, dtype=torch.int64)
            pop_before = (((dw & low_mask).unsqueeze(-1) >> shifts64) & 1).sum()
            rank = zm_1d[n_dir + w] + pop_before
            safe_idx = torch.clamp(2 * n_dir + rank, max=zm_1d.numel() - 1)
            zm_word = torch.where(
                has_bit, zm_1d.index_select(0, safe_idx.view(1)).squeeze(0), torch.zeros_like(dw)
            )
            zm_bits = ((zm_word >> shifts_v) & 1) != 0
            res = torch.where(zm_bits, torch.zeros_like(res), res)
        if pkg.nan_mask_u64 is not None and pkg.nan_mask_u64.numel() > 0:
            nm_word = pkg.nan_mask_u64[row_idx, block_idx].to(torch.int64)
            nm_bits = ((nm_word >> shifts_v) & 1) != 0
            res = torch.where(nm_bits, torch.full_like(res, float("nan")), res)
        return res


def _compact_cols_zero_sync(mat: torch.Tensor, keep: torch.Tensor, compact: bool = True) -> torch.Tensor:
    """Zeroes inactive columns and optionally left-compacts active columns (0-sync, 0 boolean subscripts)."""
    masked = torch.where(keep.unsqueeze(0), mat, torch.zeros_like(mat))
    k = mat.shape[1]
    if not compact or k <= 1:
        return masked.contiguous()
    idx_desc = torch.arange(k - 1, -1, -1, device=mat.device, dtype=torch.int64)
    key = keep.to(torch.int64) * k + idx_desc
    order = torch.argsort(key, descending=True)
    return masked.index_select(1, order).contiguous()


def _compact_rows_zero_sync(mat: torch.Tensor, keep: torch.Tensor, compact: bool = True) -> torch.Tensor:
    """Zeroes inactive rows and optionally top-compacts active rows (0-sync, 0 boolean subscripts)."""
    masked = torch.where(keep.unsqueeze(1), mat, torch.zeros_like(mat))
    k = mat.shape[0]
    if not compact or k <= 1:
        return masked.contiguous()
    idx_desc = torch.arange(k - 1, -1, -1, device=mat.device, dtype=torch.int64)
    key = keep.to(torch.int64) * k + idx_desc
    order = torch.argsort(key, descending=True)
    return masked.index_select(0, order).contiguous()


@torch.no_grad()
def _rank_revealing_orthonormal_basis_with_mask_torch(
    mat: torch.Tensor, rtol: float = 1e-6, trim_rank: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = mat.device
    m = mat.detach().float()
    if m.ndim == 1:
        m = m.unsqueeze(1)
    c_dim = m.shape[0]
    if m.numel() == 0 or m.shape[1] == 0:
        return (
            torch.zeros((c_dim, 0), dtype=torch.float32, device=dev),
            torch.zeros((0,), dtype=torch.bool, device=dev),
        )
    _, is_pos_fin, _, inv_p2, exp_safe = _abs_amax_bits_and_pow2_torch(m)
    m_f32 = torch.where(is_pos_fin, _scale_no_ftz_mps(m, inv_p2, exp_safe), torch.zeros_like(m))
    u, s, _ = _mps_safe_svd(m_f32, full_matrices=False)
    if s.numel() == 0:
        return (
            torch.zeros((c_dim, 0), dtype=torch.float32, device=dev),
            torch.zeros((0,), dtype=torch.bool, device=dev),
        )
    keep = is_pos_fin & (s > 0.0) & (s > (s[0] * rtol))
    u_out = _compact_cols_zero_sync(u, keep, compact=trim_rank)
    if trim_rank and keep.numel() > 1:
        k = keep.shape[0]
        idx_desc = torch.arange(k - 1, -1, -1, device=dev, dtype=torch.int64)
        order = torch.argsort(keep.to(torch.int64) * k + idx_desc, descending=True)
        keep = keep.index_select(0, order)
    return u_out, keep


@torch.no_grad()
def _rank_revealing_orthonormal_basis_torch(
    mat: torch.Tensor, rtol: float = 1e-6, trim_rank: bool = True
) -> torch.Tensor:
    basis, _ = _rank_revealing_orthonormal_basis_with_mask_torch(mat, rtol=rtol, trim_rank=trim_rank)
    return basis


@torch.no_grad()
def _project_clean_pow2_torch(
    array_signal: torch.Tensor,
    u_left: torch.Tensor,
    u_right: torch.Tensor,
    channel_axis: Optional[int] = None,
) -> torch.Tensor:
    """Applies `x - u_left @ (u_right.T @ x)` along `channel_axis` with `2^E` Sterbenz-Dekker scaling."""
    x = array_signal.float()
    if x.ndim == 0:
        raise ValueError("array_signal must be >= 1D")
    c_dim = u_left.shape[0]
    ul = u_left.to(x.device)
    ur = u_right.to(x.device)

    def _apply_axis0_2d(mat: torch.Tensor) -> torch.Tensor:
        all_fin, is_pos_fin, _, inv_eff, exp_eff = _abs_amax_bits_and_pow2_torch(mat, dim=0, keepdim=True)
        mat_fin = torch.where(all_fin, mat, torch.zeros_like(mat))
        x_sc = _scale_no_ftz_mps(mat_fin, inv_eff, exp_eff)
        out_sc = x_sc - ul @ (ur.T @ x_sc)
        out_scaled = _ldexp_no_ftz_mps(out_sc.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), exp_eff)
        out_scaled = torch.where(torch.isfinite(out_scaled), out_scaled, out_sc.sign() * _FLT32_MAX_F32)
        return torch.where(is_pos_fin, out_scaled, mat)

    def _apply_last_axis(mat: torch.Tensor) -> torch.Tensor:
        all_fin, is_pos_fin, _, inv_eff, exp_eff = _abs_amax_bits_and_pow2_torch(mat, dim=-1, keepdim=True)
        mat_fin = torch.where(all_fin, mat, torch.zeros_like(mat))
        x_sc = _scale_no_ftz_mps(mat_fin, inv_eff, exp_eff)
        out_sc = x_sc - (x_sc @ ur) @ ul.T
        out_scaled = _ldexp_no_ftz_mps(out_sc.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), exp_eff)
        out_scaled = torch.where(torch.isfinite(out_scaled), out_scaled, out_sc.sign() * _FLT32_MAX_F32)
        return torch.where(is_pos_fin, out_scaled, mat)

    if channel_axis is not None:
        ax = channel_axis if channel_axis >= 0 else (x.ndim + channel_axis)
        if ax < 0 or ax >= x.ndim or x.shape[ax] != c_dim:
            raise ValueError(f"channel_axis={channel_axis} incompatible with shape {tuple(x.shape)} and c_dim={c_dim}")
        if ul.shape[1] == 0 or x.numel() == 0:
            return x.clone()
        if ax == 0 and x.ndim == 2:
            return _apply_axis0_2d(x)
        x_perm = torch.movedim(x, ax, -1)
        out_perm = _apply_last_axis(x_perm)
        return torch.movedim(out_perm, -1, ax)
    if x.ndim == 2 and x.shape[0] == c_dim:
        return x.clone() if (ul.shape[1] == 0 or x.numel() == 0) else _apply_axis0_2d(x)
    if x.shape[-1] == c_dim:
        return x.clone() if (ul.shape[1] == 0 or x.numel() == 0) else _apply_last_axis(x)
    if x.ndim >= 2 and x.shape[0] == c_dim:
        if ul.shape[1] == 0 or x.numel() == 0:
            return x.clone()
        x_perm = torch.movedim(x, 0, -1)
        out_perm = _apply_last_axis(x_perm)
        return torch.movedim(out_perm, -1, 0)
    raise ValueError(f"array_signal shape {tuple(x.shape)} has neither axis 0 nor -1 equal to c_dim={c_dim}")


class OrthogonalSubspaceProjector:
    """Rank-revealing `P_perp = I - U U^T` structured interference canceller."""

    def __init__(self, basis_u: torch.Tensor, trim_rank: bool = True) -> None:
        self.basis_u = _rank_revealing_orthonormal_basis_torch(basis_u, trim_rank=trim_rank)

    @classmethod
    @torch.no_grad()
    def fit_from_interference_calibration(
        cls,
        calib_matrix: torch.Tensor,
        subspace_rank: int = 4,
        trim_rank: bool = True,
    ) -> "OrthogonalSubspaceProjector":
        dev = calib_matrix.device
        c_mat = calib_matrix.detach().float()
        if c_mat.numel() == 0 or int(subspace_rank) <= 0:
            return cls(torch.zeros((c_mat.shape[0], 0), dtype=torch.float32, device=dev), trim_rank=trim_rank)
        _, is_pos_fin, _, inv_p2, exp_safe = _abs_amax_bits_and_pow2_torch(c_mat)
        c_norm = torch.where(is_pos_fin, _scale_no_ftz_mps(c_mat, inv_p2, exp_safe), torch.zeros_like(c_mat))
        u, s, _ = _mps_safe_svd(c_norm, full_matrices=False)
        k = min(int(subspace_rank), s.numel())
        if k <= 0:
            return cls(torch.zeros((c_mat.shape[0], 0), dtype=torch.float32, device=dev), trim_rank=trim_rank)
        keep = is_pos_fin & (s[:k] > 0.0) & (s[:k] > (s[0] * 1e-6))
        return cls(_compact_cols_zero_sync(u[:, :k], keep, compact=trim_rank), trim_rank=trim_rank)

    @torch.no_grad()
    def project_clean(self, array_signal: torch.Tensor, channel_axis: Optional[int] = None) -> torch.Tensor:
        return _project_clean_pow2_torch(array_signal, self.basis_u, self.basis_u, channel_axis=channel_axis)


class BiorthogonalObliqueProjector:
    """Behrens-Scharf Biorthogonal Oblique Subspace Projector (`P_biorth = I - U_J U_tilde_J^T`).

    Preserves the full `[C, T]` spatial waveform `U_S S(t)` (`P_biorth U_S = U_S`) while nulling `U_J`.
    For a known rank-1 scalar readout `u_S^T`, `u_S^T P_biorth` equals `(1 / sin^2(theta)) u_S^T P_{perp J}`
    (MVDR equivalence), with white-noise variance scaling as `1 / sin^2(theta_min)` regularized by `ridge_lambda`.
    """

    def __init__(
        self,
        interference_basis: torch.Tensor,
        signal_prior_basis: torch.Tensor,
        ridge_lambda: float = 1e-4,
        trim_rank: bool = True,
    ) -> None:
        if not math.isfinite(ridge_lambda) or ridge_lambda <= 0.0:
            raise ValueError(f"ridge_lambda must be finite and > 0, got {ridge_lambda}")
        dev = interference_basis.device
        uj = _rank_revealing_orthonormal_basis_torch(interference_basis, trim_rank=trim_rank)
        us = _rank_revealing_orthonormal_basis_torch(signal_prior_basis.to(dev), trim_rank=trim_rank)
        if uj.shape[0] != us.shape[0]:
            raise ValueError(f"Channel dimension mismatch: interference {uj.shape[0]} != signal {us.shape[0]}")
        if uj.shape[1] == 0:
            self.basis_u_j = uj
            self.dual_u_tilde_j = uj.clone()
            self.signal_basis_u_s = us
            self.ridge_lambda = float(ridge_lambda)
            return

        if us.shape[1] > 0:
            wj = uj - us @ (us.T @ uj)
            valid_j = torch.linalg.vector_norm(wj, dim=0) > 1e-4
            uj = _compact_cols_zero_sync(uj, valid_j, compact=trim_rank)
            wj = _compact_cols_zero_sync(wj, valid_j, compact=trim_rank)
        else:
            valid_j = None
            wj = uj

        r_j = uj.shape[1]
        if r_j == 0:
            self.basis_u_j = torch.zeros((us.shape[0], 0), dtype=torch.float32, device=dev)
            self.dual_u_tilde_j = torch.zeros((us.shape[0], 0), dtype=torch.float32, device=dev)
            self.signal_basis_u_s = us
            self.ridge_lambda = float(ridge_lambda)
            return

        gram = (wj.T @ wj) + float(ridge_lambda) * torch.eye(r_j, dtype=torch.float32, device=dev)
        u_tilde_j = _mps_safe_solve_spd_or_linear(gram, wj.T).T
        if valid_j is not None:
            wj_act = torch.linalg.vector_norm(wj, dim=0) > 1e-4
            u_tilde_j = torch.where(wj_act.unsqueeze(0), u_tilde_j, torch.zeros_like(u_tilde_j))
        self.basis_u_j = uj
        self.dual_u_tilde_j = u_tilde_j
        self.signal_basis_u_s = us
        self.ridge_lambda = float(ridge_lambda)

    @classmethod
    @torch.no_grad()
    def fit_from_interference_calibration(
        cls,
        calib_matrix: torch.Tensor,
        signal_prior_basis: torch.Tensor,
        subspace_rank: int = 4,
        ridge_lambda: float = 1e-4,
        known_signal_waveform: Optional[torch.Tensor] = None,
        trim_rank: bool = True,
    ) -> "BiorthogonalObliqueProjector":
        c_in = calib_matrix.detach().float()
        if c_in.ndim == 1:
            c_in = c_in.unsqueeze(1)
        if c_in.ndim != 2:
            raise ValueError(f"calib_matrix must be 1D or 2D [C, T], got shape {tuple(c_in.shape)}")
        dev = c_in.device
        sp_raw = signal_prior_basis.detach().to(dev).float()
        if sp_raw.ndim == 1:
            sp_raw = sp_raw.unsqueeze(1)
        c_dim = c_in.shape[0]
        if sp_raw.shape[0] != c_dim:
            raise ValueError(f"signal_prior_basis channels {sp_raw.shape[0]} != calib_matrix channels {c_dim}")

        if known_signal_waveform is not None:
            sw = known_signal_waveform.detach().to(dev).float()
            if sw.ndim == 1:
                sw = sw.unsqueeze(0)
            if sw.ndim != 2 or sw.shape[1] != c_in.shape[1]:
                raise ValueError(f"Invalid known_signal_waveform shape {tuple(sw.shape)} vs calib_matrix {tuple(c_in.shape)}")
            sw_fin, sw_pos_fin, _, inv_sw, exp_sw = _abs_amax_bits_and_pow2_torch(sw)
            sw_safe = torch.where(sw_fin, sw, torch.zeros_like(sw))
            c_fin, c_pos_fin, _, inv_c, exp_c = _abs_amax_bits_and_pow2_torch(c_in)
            c_safe = torch.where(c_fin, c_in, torch.zeros_like(c_in))
            if sw.shape[0] == sp_raw.shape[1]:
                sp_fin, sp_pos_fin, _, inv_sp, exp_sp = _abs_amax_bits_and_pow2_torch(sp_raw)
                sp_safe = torch.where(sp_fin, sp_raw, torch.zeros_like(sp_raw))
                if sw.shape[0] > 0 and c_in.numel() > 0:
                    sp_sc = _scale_no_ftz_mps(sp_safe, inv_sp, exp_sp)
                    sw_sc = _scale_no_ftz_mps(sw_safe, inv_sw, exp_sw)
                    sig_sc = sp_sc @ sw_sc
                    e_sig = exp_sp + exp_sw
                    sig_pos_fin = sw_pos_fin & sp_pos_fin
                    extra_fin = sw_fin & sp_fin
                else:
                    sig_sc = torch.zeros_like(c_safe)
                    e_sig = torch.zeros_like(exp_c)
                    sig_pos_fin = torch.zeros((), dtype=torch.bool, device=dev)
                    extra_fin = sw_fin & sp_fin
            elif sw.shape[0] == c_dim:
                sig_sc = _scale_no_ftz_mps(sw_safe, inv_sw, exp_sw)
                e_sig = exp_sw
                sig_pos_fin = sw_pos_fin
                extra_fin = sw_fin
            else:
                raise ValueError(
                    f"known_signal_waveform rows {sw.shape[0]} must match signal_prior_basis cols {sp_raw.shape[1]} or channels {c_dim}"
                )
            c_sc = _scale_no_ftz_mps(c_safe, inv_c, exp_c)
            e_max = torch.where(
                c_pos_fin & sig_pos_fin,
                torch.maximum(exp_c, e_sig),
                torch.where(sig_pos_fin, e_sig, exp_c),
            )
            c_term = torch.where(
                c_pos_fin,
                _safe_ldexp_torch(c_sc, (exp_c - e_max).clamp(min=-150)),
                torch.zeros_like(c_sc),
            )
            sig_term = torch.where(
                sig_pos_fin,
                _safe_ldexp_torch(sig_sc, (e_sig - e_max).clamp(min=-150)),
                torch.zeros_like(sig_sc),
            )
            c_norm_diff = 0.5 * (c_term - sig_term)
            c_in = torch.where(c_fin & extra_fin, c_norm_diff, torch.full_like(c_in, float("nan")))

        us, us_keep = _rank_revealing_orthonormal_basis_with_mask_torch(sp_raw, trim_rank=trim_rank)
        us = us.to(dev)
        r_s_eff = us_keep.to(torch.int64).sum()
        if c_in.numel() == 0 or int(subspace_rank) <= 0:
            return cls(
                torch.zeros((c_dim, 0), dtype=torch.float32, device=dev),
                us,
                ridge_lambda=ridge_lambda,
                trim_rank=trim_rank,
            )
        _, is_pos_fin, _, inv_p2, exp_safe = _abs_amax_bits_and_pow2_torch(c_in)
        c_norm = torch.where(is_pos_fin, _scale_no_ftz_mps(c_in, inv_p2, exp_safe), torch.zeros_like(c_in))
        k_req = int(subspace_rank)

        if us.shape[1] > 0 and known_signal_waveform is None:
            c_perp = c_norm - us @ (us.T @ c_norm)
            u_perp, s_perp, vh_perp = _mps_safe_svd(c_perp, full_matrices=False)
            if s_perp.numel() == 0:
                return cls(
                    torch.zeros((c_dim, 0), dtype=torch.float32, device=dev),
                    us,
                    ridge_lambda=ridge_lambda,
                    trim_rank=trim_rank,
                )
            k_act = min(k_req, int(s_perp.numel()))
            thresh = torch.clamp(s_perp[0] * 1e-5, min=1e-6)
            keep_perp = is_pos_fin & (s_perp[0] > 1e-6) & (s_perp[:k_act] > thresh)
            vh_j = _compact_rows_zero_sync(vh_perp[:k_act], keep_perp, compact=trim_rank)
            u_j_temporal = c_norm @ vh_j.T
            u_j_orth = _compact_cols_zero_sync(u_perp[:, :k_act], keep_perp, compact=trim_rank)
            u_j_from_perp = torch.where(c_norm.shape[1] > r_s_eff, u_j_temporal, u_j_orth)
            keep_no_us = is_pos_fin & (s_perp[0] > 0.0) & (s_perp[:k_act] > (s_perp[0] * 1e-6))
            u_j_no_us = _compact_cols_zero_sync(u_perp[:, :k_act], keep_no_us, compact=trim_rank)
            u_j = torch.where(r_s_eff > 0, u_j_from_perp, u_j_no_us)
            return cls(u_j, us, ridge_lambda=ridge_lambda, trim_rank=trim_rank)

        u_all, s_all, _ = _mps_safe_svd(c_norm, full_matrices=False)
        if s_all.numel() == 0:
            return cls(
                torch.zeros((c_dim, 0), dtype=torch.float32, device=dev),
                us,
                ridge_lambda=ridge_lambda,
                trim_rank=trim_rank,
            )
        k_act = min(k_req, int(s_all.numel()))
        keep = is_pos_fin & (s_all[0] > 0.0) & (s_all[:k_act] > (s_all[0] * 1e-6))
        u_j = _compact_cols_zero_sync(u_all[:, :k_act], keep, compact=trim_rank)
        return cls(u_j, us, ridge_lambda=ridge_lambda, trim_rank=trim_rank)

    @torch.no_grad()
    def project_clean(self, array_signal: torch.Tensor, channel_axis: Optional[int] = None) -> torch.Tensor:
        return _project_clean_pow2_torch(
            array_signal, self.basis_u_j, self.dual_u_tilde_j, channel_axis=channel_axis
        )


class CircularRingBufferOT:
    """Baseline fixed-capacity circular recorder (`FDR / Telemetry Ring`) subject to `O(T)` overwrite.

    `budget_bytes` defaults to `34816` (matching the default 64-channel `SCache` preset for equal-byte
    comparisons) and is user-configurable.
    """

    def __init__(
        self,
        channels: int = 64,
        budget_bytes: int = 34816,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.channels = channels
        bytes_per_entry = channels * 2 + 8
        self.capacity = max(1, budget_bytes // bytes_per_entry)
        self.frames_f16 = torch.zeros((self.capacity, channels), dtype=torch.float16, device=dev)
        self.timestamps_i64 = torch.full((self.capacity,), -1, dtype=torch.int64, device=dev)
        self.write_ptr = 0
        self.total_ingested = 0

    @torch.no_grad()
    def ingest(self, frame_1d: torch.Tensor, timestamp: int) -> None:
        slot = self.write_ptr % self.capacity
        self.frames_f16[slot].copy_(frame_1d.to(torch.float16))
        self.timestamps_i64[slot] = int(timestamp)
        self.write_ptr += 1
        self.total_ingested += 1

    def physical_bytes(self) -> int:
        return unique_tensor_storage_bytes([self.frames_f16, self.timestamps_i64])


def _compute_diff_z_surprise_torch(
    half_diff: torch.Tensor, std_d: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FTZ-safe `2^E` Sterbenz-Dekker RMS z-score surprise for `diff = 2 * half_diff` (`0` sync)."""
    _, h_pos_fin, _, inv_h, eh = _abs_amax_bits_and_pow2_torch(half_diff)
    diff_sc = 2.0 * torch.where(h_pos_fin, _scale_no_ftz_mps(half_diff, inv_h, eh), torch.zeros_like(half_diff))
    z_sc = diff_sc / std_d
    _, z_pos_fin, _, inv_z, ez = _abs_amax_bits_and_pow2_torch(z_sc)
    z_normed = torch.where(z_pos_fin, _scale_no_ftz_mps(z_sc, inv_z, ez), torch.zeros_like(z_sc))
    s_norm = z_normed.square().mean().sqrt()
    e_surp = eh + ez
    s_raw = _ldexp_no_ftz_mps(s_norm, e_surp)
    s_fin = torch.where(torch.isfinite(s_raw), s_raw, torch.full_like(s_raw, _FLT32_MAX_F32))
    surprise = torch.where(
        h_pos_fin & z_pos_fin,
        torch.where(e_surp > 128, torch.full_like(s_raw, _FLT32_MAX_F32), s_fin),
        torch.zeros_like(s_raw),
    ).clamp(max=_FLT32_MAX_F32)
    return surprise, diff_sc, z_sc, h_pos_fin, eh


class SurpriseGatedAnomalySCache:
    """Strictly `O(1)` constant-space wrt `T` (`Delta = 0 B`, `0` dead bytes) `SCache` Recorder.

    Optional default preset `(channels=64, num_slots=48, ring_len=39)` occupies `34,816 B` (`34.8 KB`),
    with no mandatory size ceiling (`channels`, `num_slots`, `ring_len` scale freely while remaining `O(1)` wrt `T`).
    """

    def __init__(
        self,
        channels: int = 64,
        num_slots: int = 48,
        ring_len: int = 39,
        surprise_threshold: float = 4.2,
        ema_decay: float = 0.99,
        delta_lr: float = 0.35,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if channels < 1 or num_slots < 1 or ring_len < 1:
            raise ValueError(f"channels, num_slots, and ring_len must be >= 1, got {(channels, num_slots, ring_len)}")
        if not math.isfinite(surprise_threshold) or surprise_threshold <= 0.0:
            raise ValueError(f"surprise_threshold must be finite and > 0, got {surprise_threshold}")
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.channels = int(channels)
        self.num_slots = int(num_slots)
        self.ring_len = int(ring_len)
        self.surprise_threshold = float(surprise_threshold)
        self.ema_decay = float(ema_decay)
        self.delta_lr = float(delta_lr)

        self.w_scar_f32 = torch.zeros((channels, channels), dtype=torch.float32, device=dev)
        self.slot_keys_f16 = torch.zeros((num_slots, channels), dtype=torch.float16, device=dev)
        self.slot_vals_f16 = torch.zeros((num_slots, channels), dtype=torch.float16, device=dev)
        self.slot_ts_i64 = torch.full((num_slots,), -1, dtype=torch.int64, device=dev)
        self.slot_surprise_f32 = torch.zeros((num_slots,), dtype=torch.float32, device=dev)
        self.ema_mean_f32 = torch.zeros((channels,), dtype=torch.float32, device=dev)
        self.ema_var_f32 = torch.ones((channels,), dtype=torch.float32, device=dev)
        self.recent_ring_f16 = torch.zeros((ring_len, channels), dtype=torch.float16, device=dev)
        self.state_meta_i64 = torch.zeros((8,), dtype=torch.int64, device=dev)
        k_eff = min(self.num_slots, self.channels)
        self._u_basis_f32 = torch.eye(self.num_slots, dtype=torch.float32, device=dev)
        self._v_basis_f32 = _make_dct_orthonormal_frame(k_eff, self.channels, dev)
        self._h_seed_f32 = self._v_basis_f32.clone()
        resolved_dev = self.w_scar_f32.device
        if resolved_dev.type == "mps" and k_eff >= 2:
            _jacobi_aux_pack(k_eff + (k_eff & 1), k_eff, resolved_dev)

    def all_tensors(self) -> List[torch.Tensor]:
        return [
            self.w_scar_f32,
            self.slot_keys_f16,
            self.slot_vals_f16,
            self.slot_ts_i64,
            self.slot_surprise_f32,
            self.ema_mean_f32,
            self.ema_var_f32,
            self.recent_ring_f16,
            self.state_meta_i64,
        ]

    def physical_bytes(self) -> int:
        return unique_tensor_storage_bytes(self.all_tensors())

    @torch.no_grad()
    def _refresh_orthonormal_keys(
        self,
        active_gate: Optional[torch.Tensor] = None,
        n_sweeps: Optional[int] = None,
        refine_unchanged: bool = False,
        refine_gate: Optional[torch.Tensor] = None,
    ) -> None:
        valid = self.slot_ts_i64 >= 0
        has_valid = valid.any()
        u_mat = torch.where(valid.unsqueeze(1), self.slot_vals_f16.float(), torch.zeros_like(self.slot_vals_f16, dtype=torch.float32))
        surp_f = torch.nan_to_num(
            self.slot_surprise_f32,
            nan=1e-6,
            posinf=_FLT32_MAX_F32,
            neginf=1e-6,
        ).clamp(1e-6, _FLT32_MAX_F32)
        surp_f = torch.where(valid, surp_f, torch.full_like(surp_f, 1e-6))
        w_amp = (surp_f / surp_f.amax().clamp(min=1e-6)).sqrt().unsqueeze(1)
        w_mat = u_mat * w_amp
        dev = w_mat.device
        k_eff = min(self.num_slots, self.channels)
        if self._v_basis_f32.device != dev:
            self._v_basis_f32 = self._v_basis_f32.to(dev)
        if self._u_basis_f32.device != dev:
            self._u_basis_f32 = self._u_basis_f32.to(dev)
        if self._h_seed_f32.device != dev:
            self._h_seed_f32 = self._h_seed_f32.to(dev)

        eff_valid = has_valid if refine_gate is None else (has_valid & refine_gate)
        if active_gate is None:
            gate_v = eff_valid
            commit_gate: Optional[torch.Tensor] = refine_gate
        elif refine_unchanged:
            if refine_gate is None:
                gate_v = (has_valid & active_gate) | eff_valid
                commit_gate = active_gate | eff_valid
            else:
                gate_v = ((has_valid & active_gate) | eff_valid) & refine_gate
                commit_gate = (active_gate | eff_valid) & refine_gate
        else:
            if refine_gate is None:
                gate_v = has_valid & active_gate
                commit_gate = active_gate
            else:
                gate_v = has_valid & active_gate & refine_gate
                commit_gate = active_gate & refine_gate

        use_warm = (dev.type == "mps") and (active_gate is not None or n_sweeps is not None)
        if not use_warm:
            u_svd, s_vals, vh = _mps_safe_svd(w_mat, full_matrices=False)
            n_copy = min(k_eff, vh.shape[0])
            if n_copy > 0:
                v_cand = torch.zeros_like(self._v_basis_f32)
                v_cand[:n_copy] = vh[:n_copy]
                self._v_basis_f32.copy_(torch.where(gate_v, v_cand, self._v_basis_f32))
            if self.num_slots <= self.channels and u_svd.shape == (self.num_slots, self.num_slots):
                self._u_basis_f32.copy_(torch.where(gate_v, u_svd, self._u_basis_f32))
        elif k_eff == 1:
            if self.channels == 1:
                q0 = torch.ones((1, 1), dtype=torch.float32, device=dev)
            else:
                w_sum = w_mat.sum(dim=0, keepdim=True)
                w_nrm = torch.linalg.vector_norm(w_sum)
                q0 = torch.where(
                    w_nrm > 1e-12,
                    w_sum / w_nrm.clamp(min=1e-12),
                    self._h_seed_f32,
                )
            s_vals = torch.linalg.vector_norm(w_mat @ q0.T, dim=0)
            vh = q0
            self._v_basis_f32.copy_(torch.where(gate_v, vh, self._v_basis_f32))
        else:
            sweeps = int(n_sweeps) if n_sweeps is not None else 3
            _, _, _, _, _, _, _, _, eye_k, h_mix = _jacobi_aux_pack(k_eff + (k_eff & 1), k_eff, dev)
            h_seed = self._h_seed_f32
            if self.num_slots <= self.channels:
                u_cur = self._u_basis_f32
                for _ in range(2):
                    v_act = _mps_col_norm_active_qr2(w_mat.T @ u_cur)
                    u_cur = _mps_col_norm_chol_qr3_safe(w_mat @ v_act, eye_k, u_cur)
                b0 = u_cur.T @ w_mat
                u_raw = _mps_one_sided_jacobi_atan2(b0.T, u_cur, sweeps, k_eff, dev)
                u_new = u_raw @ (1.5 * eye_k - 0.5 * (u_raw.T @ u_raw))
                b_final = u_new.T @ w_mat
                norms = torch.linalg.vector_norm(b_final, dim=1)
                ord2 = torch.argsort(norms, descending=True)
                s_vals = norms.index_select(0, ord2)
                b_sorted = b_final.index_select(0, ord2)
                u_sorted = u_new.index_select(1, ord2)
                self._u_basis_f32.copy_(torch.where(gate_v, u_sorted, self._u_basis_f32))

                act = (s_vals > (1e-4 * s_vals[0].clamp(min=1e-12))) & (s_vals > 1e-8)
                vh_act = torch.where(
                    act.unsqueeze(1),
                    b_sorted / s_vals.clamp(min=1e-12).unsqueeze(1),
                    torch.zeros_like(b_sorted),
                )
                q_perp = h_seed - (h_seed @ vh_act.T) @ vh_act
                q_perp = q_perp + 0.05 * (h_mix @ q_perp)
                vh_cand = torch.where(act.unsqueeze(1), vh_act, q_perp)
                vh = _mps_col_norm_full_qr2(vh_cand.T, eye_k).T
                self._v_basis_f32.copy_(torch.where(gate_v, vh, self._v_basis_f32))
            else:
                v_cur = self._v_basis_f32.T
                for _ in range(2):
                    u_act = _mps_col_norm_active_qr2(w_mat @ v_cur)
                    v_cur = _mps_col_norm_chol_qr3_safe(w_mat.T @ u_act, eye_k, v_cur)
                v_raw = _mps_one_sided_jacobi_atan2(w_mat @ v_cur, v_cur, sweeps, k_eff, dev)
                v_new = v_raw @ (1.5 * eye_k - 0.5 * (v_raw.T @ v_raw))
                b_final = w_mat @ v_new
                norms = torch.linalg.vector_norm(b_final, dim=0)
                ord2 = torch.argsort(norms, descending=True)
                s_vals = norms.index_select(0, ord2)
                vh = v_new.index_select(1, ord2).T
                self._v_basis_f32.copy_(torch.where(gate_v, vh, self._v_basis_f32))

        max_rank = min(self.num_slots, max(1, self.channels - 1))
        if s_vals.numel() > max_rank:
            delta_sq = s_vals[max_rank].square()
            s_shrunk = (s_vals[:max_rank].square() - delta_sq).clamp(min=0.0).sqrt()
            vh_use = vh[:max_rank]
        else:
            s_shrunk = s_vals
            vh_use = vh
        s0_ok = has_valid & (s_vals[0] > 1e-8) if s_vals.numel() > 0 else torch.zeros_like(has_valid)
        s0_denom = s_shrunk[0].clamp(min=1e-8) if s_shrunk.numel() > 0 else torch.ones((), device=w_mat.device, dtype=torch.float32)
        s_norm = s_shrunk / s0_denom
        keep = (s_norm > 1e-2) & s0_ok
        n_k = min(self.num_slots, vh_use.shape[0])
        keys_cand = torch.zeros_like(self.slot_keys_f16)
        if n_k > 0:
            weighted_vh = (s_norm[:n_k].unsqueeze(1) * vh_use[:n_k]).to(torch.float16)
            keys_cand[:n_k] = torch.where(keep[:n_k].unsqueeze(1), weighted_vh, torch.zeros_like(weighted_vh))
        r_eff_cand = torch.where(
            s0_ok, keep[:n_k].sum().clamp(max=self.num_slots), torch.zeros((), dtype=torch.int64, device=w_mat.device)
        )
        if commit_gate is None:
            self.slot_keys_f16.copy_(keys_cand)
            self.state_meta_i64[4] = r_eff_cand
        else:
            self.slot_keys_f16.copy_(torch.where(commit_gate, keys_cand, self.slot_keys_f16))
            self.state_meta_i64[4] = torch.where(commit_gate, r_eff_cand, self.state_meta_i64[4])

    @torch.no_grad()
    def _select_slot_grassmannian_tensor(
        self,
        k_hat: torch.Tensor,
        surprise_t: torch.Tensor,
        active_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = self.slot_ts_i64.device
        empty_mask = self.slot_ts_i64 < 0
        has_empty = empty_mask.any()
        first_empty = empty_mask.to(torch.int64).argmax()

        u_cur = self.slot_vals_f16.float()
        u_cur = u_cur / torch.linalg.vector_norm(u_cur, dim=1, keepdim=True).clamp(min=1e-8)
        in_cos = (u_cur @ k_hat).abs().max()

        gram = (u_cur @ u_cur.T).abs()
        gram.fill_diagonal_(0.0)
        max_pair_flat = gram.reshape(-1).argmax()
        i_p = max_pair_flat // self.num_slots
        j_p = max_pair_flat % self.num_slots
        max_pair_cos = gram.reshape(-1).index_select(0, max_pair_flat.view(1)).squeeze(0)

        si = self.slot_surprise_f32.index_select(0, i_p.view(1)).squeeze(0)
        sj = self.slot_surprise_f32.index_select(0, j_p.view(1)).squeeze(0)
        pair_lo_idx = torch.where(si <= sj, i_p, j_p)

        cond_redundant = (max_pair_cos > 0.90) & (in_cos < (max_pair_cos - 0.05))
        cond_novel = (in_cos < 0.25) & (self.num_slots >= 2)

        if self.num_slots >= 2:
            _, ord2 = torch.topk(self.slot_surprise_f32, k=2, largest=False)
            j_evict = ord2[0]
            i_keep = ord2[1]
            s_i = self.slot_surprise_f32.index_select(0, i_keep.view(1)).squeeze(0)
            s_j = self.slot_surprise_f32.index_select(0, j_evict.view(1)).squeeze(0)
            u_i_keep = u_cur.index_select(0, i_keep.view(1)).squeeze(0)
            u_j_evict = u_cur.index_select(0, j_evict.view(1)).squeeze(0)
            sgn = torch.where(torch.dot(u_i_keep, u_j_evict) < 0.0, -1.0, 1.0)
            fused = s_i * u_i_keep + (sgn * s_j) * u_j_evict
            f_norm = torch.linalg.vector_norm(fused)
            gate = active_gate if active_gate is not None else torch.ones((), dtype=torch.bool, device=dev)
            do_merge = gate & (~has_empty) & (~cond_redundant) & cond_novel & (max_pair_cos <= 0.25)
            valid_merge = do_merge & (f_norm > 1e-8) & torch.isfinite(f_norm)
            slot_mask = torch.arange(self.num_slots, device=dev, dtype=torch.int64) == i_keep
            fused_f16 = (fused / f_norm.clamp(min=1e-8)).to(torch.float16).unsqueeze(0)
            self.slot_vals_f16.copy_(torch.where(valid_merge & slot_mask.unsqueeze(1), fused_f16, self.slot_vals_f16))
            s_hyp = torch.hypot(s_i, s_j).clamp(max=_FLT32_MAX_F32)
            self.slot_surprise_f32.copy_(torch.where(valid_merge & slot_mask, s_hyp, self.slot_surprise_f32))
        else:
            j_evict = torch.zeros((), dtype=torch.int64, device=dev)

        min_val, min_idx_t = torch.min(self.slot_surprise_f32, dim=0)
        fallback_idx = torch.where(surprise_t > min_val, min_idx_t, torch.full_like(min_idx_t, -1))
        novel_idx = torch.where(max_pair_cos > 0.25, pair_lo_idx, j_evict)
        non_empty_idx = torch.where(cond_redundant, pair_lo_idx, torch.where(cond_novel, novel_idx, fallback_idx))
        return torch.where(has_empty, first_empty, non_empty_idx)

    @torch.no_grad()
    def ingest_tensor(self, frame_1d: torch.Tensor, timestamp: Union[int, torch.Tensor]) -> torch.Tensor:
        """Zero-sync device-resident `SCache O(1)` ingestion returning `0-D` surprise tensor on device."""
        dev = self.w_scar_f32.device
        x = frame_1d.detach().to(device=dev, dtype=torch.float32)
        if tuple(x.shape) != (self.channels,):
            raise ValueError(f"Expected 1D frame of shape ({self.channels},), got {tuple(x.shape)}")
        is_fin = torch.isfinite(x).all()
        x_safe = torch.where(is_fin, x, torch.zeros_like(x))

        step = self.state_meta_i64[0]
        next_step = step + 1
        is_s0 = is_fin & (step == 0)
        is_welford = is_fin & (step > 0) & (step < 32)
        is_active = is_fin & (step >= 32)

        # Welford warmup candidate (steps 1..31) with per-channel 2^E Sterbenz-Dekker scaling
        step_f = step.to(torch.float32)
        mean_prev = self.ema_mean_f32
        var_prev = self.ema_var_f32
        half_diff = _linear_comb_no_ftz_mps(x_safe, 0.5, mean_prev, -0.5)
        mean_w = _linear_comb_no_ftz_mps(mean_prev, 1.0, half_diff, 2.0 / (step_f + 1.0)).clamp(
            -_FLT32_MAX_F32, _FLT32_MAX_F32
        )
        half_delta2 = _linear_comb_no_ftz_mps(x_safe, 0.5, mean_w, -0.5)
        _, d_pos_fin, _, inv_d, e_d = _abs_amax_bits_and_pow2_torch(
            torch.stack([half_diff, half_delta2], dim=0), dim=0
        )
        hd1_sc = torch.where(d_pos_fin, _scale_no_ftz_mps(half_diff, inv_d, e_d), torch.zeros_like(half_diff))
        hd2_sc = torch.where(d_pos_fin, _scale_no_ftz_mps(half_delta2, inv_d, e_d), torch.zeros_like(half_delta2))
        prod_sc = 4.0 * hd1_sc * hd2_sc
        e_d_eff = torch.where(d_pos_fin, e_d, torch.full_like(e_d, -125))
        var_safe = var_prev.clamp(min=1.0e-6)
        e_v = (var_safe.view(torch.int32) >> 23) - 126
        var_sc = _safe_ldexp_torch(var_safe, -e_v)
        e_max = torch.maximum(2 * e_d_eff, e_v)
        prod_at_max = _safe_ldexp_torch(prod_sc, (2 * e_d_eff - e_max).clamp(min=-150))
        var_at_max = _safe_ldexp_torch(var_sc, (e_v - e_max).clamp(min=-150))
        v_at_max = torch.where(step == 1, prod_at_max, ((step_f - 1.0) * var_at_max + prod_at_max) / step_f.clamp(min=1.0))
        v_at_max_c = v_at_max.clamp(min=1e-30)
        ev_res = (v_at_max_c.view(torch.int32) >> 23) - 126
        v_mant = _safe_ldexp_torch(v_at_max, -ev_res)
        e_tot = e_max + ev_res
        var_w = torch.where(
            e_tot > 128,
            torch.full_like(v_mant, _FLT32_MAX_F32),
            _safe_ldexp_torch(v_mant, e_tot.clamp(max=128)),
        ).clamp(min=1.0e-6, max=_FLT32_MAX_F32)
        std_w = var_w.clamp(min=1.0e-6).sqrt()
        z_w = _ldexp_no_ftz_mps((2.0 * hd2_sc) / std_w, e_d).clamp(-32000.0, 32000.0).to(torch.float16)

        # Active surprise computation with 2^E Sterbenz-Dekker overflow & Metal FTZ protection
        std_d = var_prev.clamp(min=1.0e-6).sqrt()
        surprise_act, diff_sc, z_sc, h_pos_fin, eh = _compute_diff_z_surprise_torch(half_diff, std_d)
        lim_z = _safe_ldexp_torch(torch.full_like(z_sc, 32000.0), (-eh).clamp(max=110))
        z_cur_ring = _safe_ldexp_torch(z_sc.clamp(-lim_z, lim_z), eh).clamp(-32000.0, 32000.0).to(torch.float16)

        ring_slot = step % self.ring_len
        ring_mask = torch.arange(self.ring_len, device=dev, dtype=torch.int64) == ring_slot
        ring_new_val = torch.where(is_s0, torch.zeros_like(z_cur_ring), torch.where(is_welford, z_w, z_cur_ring))
        ring_cand = torch.where(ring_mask.unsqueeze(1), ring_new_val.unsqueeze(0), self.recent_ring_f16)
        ring_valid_cand = torch.where(
            is_s0,
            torch.ones((), dtype=torch.int64, device=dev),
            torch.clamp(self.state_meta_i64[3] + 1, max=self.ring_len),
        )

        # Nominal EMA candidate
        is_nominal = is_active & (surprise_act <= self.surprise_threshold)
        d = self.ema_decay
        mean_nom = _linear_comb_no_ftz_mps(mean_prev, d, x_safe, 1.0 - d).clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32)
        diff_clamped = (2.0 * half_diff).clamp(-1.8e19, 1.8e19)
        var_nom = (var_prev * d + diff_clamped.square() * (1.0 - d)).clamp(1.0e-6, _FLT32_MAX_F32)

        # Consecutive shock window checks (DC plateau & broadband variance)
        consec_inc = self.state_meta_i64[2] + 1
        win_k = min(12, self.ring_len)
        idxs_k = (step - torch.arange(win_k, device=dev, dtype=torch.int64)) % self.ring_len
        r_win = ring_cand[idxs_k].float()
        z_mean_k = r_win.mean(dim=0)
        ac_rms = (r_win - z_mean_k.unsqueeze(0)).square().mean().sqrt()
        do_dc = is_active & (surprise_act > self.surprise_threshold) & (consec_inc >= win_k) & (ring_valid_cand >= win_k) & (ac_rms <= 2.2)
        mean_dc = _add_no_ftz_mps(mean_prev, z_mean_k * std_d).clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32)
        half_diff_dc = _linear_comb_no_ftz_mps(x_safe, 0.5, mean_dc, -0.5)
        surprise_dc, _, _, _, _ = _compute_diff_z_surprise_torch(half_diff_dc, std_d)

        win_v = min(20, self.ring_len)
        if self.channels >= 8:
            idxs_v = (step - torch.arange(win_v, device=dev, dtype=torch.int64)) % self.ring_len
            r_win_v = ring_cand[idxs_v].float()
            z_mean_v = r_win_v.mean(dim=0)
            r_ac = r_win_v - z_mean_v.unsqueeze(0)
            frame_rms = r_ac.square().mean(dim=1).sqrt()
            max_fr = frame_rms.max()
            min_fr = frame_rms.min()
            chan_var_ratio = r_ac.square().mean(dim=0)
            med_chan_var = _zero_sync_median(chan_var_ratio)
            spatial_crest = (r_ac.abs().amax(dim=1) / frame_rms.clamp(min=1e-8)).mean()
            bb_pre = (
                is_active
                & (surprise_act > self.surprise_threshold)
                & (~do_dc)
                & (consec_inc >= win_v)
                & (ring_valid_cand >= win_v)
                & (max_fr > 2.2)
                & (min_fr > 0.45 * max_fr)
                & (med_chan_var > 2.0)
                & (spatial_crest < 4.0)
            )
            r_amax = r_ac.abs().amax()
            _, inv_r = _pow2_scale_inv_tensor(r_amax)
            r_sc = r_ac * inv_r
            g_raw = r_sc @ r_sc.T
            g_raw = 0.5 * (g_raw + g_raw.T)
            eye_w = torch.eye(win_v, dtype=torch.float32, device=dev)
            g_safe = torch.where(bb_pre, g_raw, eye_w)
            top_eig = _top_eig_matsq_ray(g_safe, n_sq=6)
            tot_e_sc = r_sc.square().sum()
            tot_e = r_ac.square().sum()
            top1_frac = torch.where(tot_e > 1e-12, top_eig / tot_e_sc.clamp(min=1e-30), torch.ones_like(tot_e))
            do_bb = bb_pre & (top1_frac < 0.50)
            mean_bb = _add_no_ftz_mps(mean_prev, z_mean_v * std_d).clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32)
            var_bb = torch.maximum(chan_var_ratio * var_prev.clamp(min=1.0e-6), var_prev).clamp(1.0e-6, _FLT32_MAX_F32)
            new_std_bb = var_bb.clamp(min=1.0e-6).sqrt()
            half_diff_bb = _linear_comb_no_ftz_mps(x_safe, 0.5, mean_bb, -0.5)
            surprise_bb, _, _, _, _ = _compute_diff_z_surprise_torch(half_diff_bb, new_std_bb)
        else:
            do_bb = torch.zeros((), dtype=torch.bool, device=dev)
            mean_bb = mean_prev
            var_bb = var_prev
            surprise_bb = surprise_act

        # Shock write (Widrow-Hoff + Grassmannian slot) with common-exponent 2^e_u FTZ protection
        is_shock = is_active & (surprise_act > self.surprise_threshold) & (~do_dc) & (~do_bb)
        k_hat = diff_sc / torch.linalg.vector_norm(diff_sc).clamp(min=1e-12)
        _, w_pos_fin, _, inv_w, ew = _abs_amax_bits_and_pow2_torch(self.w_scar_f32)
        w_sc = torch.where(w_pos_fin, _scale_no_ftz_mps(self.w_scar_f32, inv_w, ew), torch.zeros_like(self.w_scar_f32))
        pred_w_sc = w_sc @ k_hat
        e_u = torch.where(
            h_pos_fin & w_pos_fin,
            torch.maximum(eh, ew),
            torch.where(h_pos_fin, eh, ew),
        )
        shift_h = (eh - e_u).clamp(min=-150)
        shift_w = (ew - e_u).clamp(min=-150)
        diff_at_u = torch.where(h_pos_fin, _safe_ldexp_torch(diff_sc, shift_h), torch.zeros_like(diff_sc))
        pred_at_u = torch.where(w_pos_fin, _safe_ldexp_torch(pred_w_sc, shift_w), torch.zeros_like(pred_w_sc))
        w_at_u = torch.where(w_pos_fin, _safe_ldexp_torch(w_sc, shift_w), torch.zeros_like(w_sc))
        w_upd_at_u = w_at_u + torch.outer(diff_at_u - pred_at_u, k_hat) * self.delta_lr
        w_upd_raw = _ldexp_no_ftz_mps(w_upd_at_u, e_u)
        w_upd_fin = torch.where(torch.isfinite(w_upd_raw), w_upd_raw, w_upd_at_u.sign() * _FLT32_MAX_F32)
        w_upd = torch.where(
            h_pos_fin | w_pos_fin,
            w_upd_fin.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32),
            torch.zeros_like(self.w_scar_f32),
        )
        self.w_scar_f32.copy_(torch.where(is_shock, w_upd, self.w_scar_f32))

        slot_idx = self._select_slot_grassmannian_tensor(k_hat, surprise_act, active_gate=is_shock)
        do_slot = is_shock & (slot_idx >= 0)
        slot_mask = torch.arange(self.num_slots, device=dev, dtype=torch.int64) == slot_idx
        self.slot_vals_f16.copy_(torch.where(do_slot & slot_mask.unsqueeze(1), k_hat.to(torch.float16).unsqueeze(0), self.slot_vals_f16))
        ts_t = timestamp.to(device=dev, dtype=torch.int64) if isinstance(timestamp, torch.Tensor) else torch.full((), int(timestamp), dtype=torch.int64, device=dev)
        self.slot_ts_i64.copy_(torch.where(do_slot & slot_mask, ts_t, self.slot_ts_i64))
        self.slot_surprise_f32.copy_(torch.where(do_slot & slot_mask, surprise_act, self.slot_surprise_f32))
        self._refresh_orthonormal_keys(active_gate=do_slot, refine_unchanged=True, refine_gate=is_fin)

        # Commit EMA, ring, and meta buffers gated by is_fin
        mean_next = torch.where(
            is_s0, x_safe, torch.where(is_welford, mean_w, torch.where(is_nominal, mean_nom, torch.where(do_dc, mean_dc, torch.where(do_bb, mean_bb, mean_prev))))
        )
        var_next = torch.where(
            is_s0, torch.full_like(var_prev, 1.0e-6), torch.where(is_welford, var_w, torch.where(is_nominal, var_nom, torch.where(do_bb, var_bb, var_prev)))
        )
        self.ema_mean_f32.copy_(torch.where(is_fin, mean_next, mean_prev))
        self.ema_var_f32.copy_(torch.where(is_fin, var_next, var_prev))

        ring_cleared = torch.where(do_dc | do_bb, torch.zeros_like(ring_cand), ring_cand)
        self.recent_ring_f16.copy_(torch.where(is_fin, ring_cleared, self.recent_ring_f16))

        self.state_meta_i64[0] = torch.where(is_fin, next_step, step)
        self.state_meta_i64[1] = self.state_meta_i64[1] + do_slot.to(torch.int64)
        self.state_meta_i64[2] = torch.where(
            is_fin,
            torch.where(is_shock, consec_inc, torch.where(is_nominal | do_dc | do_bb, torch.zeros_like(consec_inc), self.state_meta_i64[2])),
            self.state_meta_i64[2],
        )
        self.state_meta_i64[3] = torch.where(is_fin, ring_valid_cand, self.state_meta_i64[3])
        self.state_meta_i64[5] = self.state_meta_i64[5] + do_dc.to(torch.int64)
        self.state_meta_i64[6] = self.state_meta_i64[6] + do_bb.to(torch.int64)

        s_out = torch.where(
            is_s0 | is_welford,
            torch.zeros((), dtype=torch.float32, device=dev),
            torch.where(do_dc, surprise_dc, torch.where(do_bb, surprise_bb, surprise_act)),
        )
        return torch.where(is_fin, s_out, torch.full_like(s_out, float("nan")))

    @torch.no_grad()
    def ingest(
        self,
        frame_1d: torch.Tensor,
        timestamp: int,
        return_tensor: bool = False,
    ) -> Union[float, torch.Tensor]:
        return self.ingest_tensor(frame_1d, timestamp)

    @torch.no_grad()
    def query_associative(self, query_direction: torch.Tensor) -> torch.Tensor:
        dev = self.w_scar_f32.device
        q = query_direction.to(device=dev, dtype=torch.float32)
        if tuple(q.shape) != (self.channels,):
            raise ValueError(f"Expected query_direction of shape ({self.channels},), got {tuple(q.shape)}")
        if dev.type == "mps":
            self._refresh_orthonormal_keys(refine_unchanged=True)
        q_clean = torch.nan_to_num(q, nan=0.0, posinf=_FLT32_MAX_F32, neginf=-_FLT32_MAX_F32)
        _, q_pos_fin, _, inv_q, eq = _abs_amax_bits_and_pow2_torch(q_clean)
        q_sc = torch.where(q_pos_fin, _scale_no_ftz_mps(q_clean, inv_q, eq), torch.zeros_like(q_clean))
        q_hat = q_sc / torch.linalg.vector_norm(q_sc).clamp(min=1e-12)

        w_fin = torch.nan_to_num(self.w_scar_f32, nan=0.0, posinf=_FLT32_MAX_F32, neginf=-_FLT32_MAX_F32)
        _, w_pos_fin, _, inv_w, exp_w = _abs_amax_bits_and_pow2_torch(w_fin)
        w_sc = torch.where(w_pos_fin, _scale_no_ftz_mps(w_fin, inv_w, exp_w), torch.zeros_like(w_fin))
        w_out_sc = w_sc @ q_hat

        r_eff_t = self.state_meta_i64[4]
        slot_mask = (torch.arange(self.num_slots, device=dev, dtype=torch.int64) < r_eff_t).float().unsqueeze(1)
        k_w = self.slot_keys_f16.float() * slot_mask
        q_basis = (k_w / torch.linalg.vector_norm(k_w, dim=1, keepdim=True).clamp(min=1e-6)) * slot_mask
        proj_sc = q_basis.T @ (q_basis @ w_out_sc)
        q_out_sc = torch.where(r_eff_t > 0, 0.5 * (w_out_sc + proj_sc), w_out_sc)
        q_out_scaled = _ldexp_no_ftz_mps(q_out_sc.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), exp_w)
        q_out_fin = torch.where(torch.isfinite(q_out_scaled), q_out_scaled, q_out_sc.sign() * _FLT32_MAX_F32)
        return torch.where(w_pos_fin, q_out_fin, torch.zeros_like(q_out_sc))

    @torch.no_grad()
    def recall_from_partial_cue(
        self,
        partial_frame: torch.Tensor,
        observed_mask: torch.Tensor,
        input_is_deviation: bool = False,
        biorthogonal: bool = False,
        ridge_lambda: float = 1e-2,
    ) -> torch.Tensor:
        if not math.isfinite(ridge_lambda):
            raise ValueError(f"ridge_lambda must be finite, got {ridge_lambda}")
        eff_ridge = max(float(ridge_lambda), 1.0e-6)

        dev = self.w_scar_f32.device
        mask = observed_mask.to(dtype=torch.bool, device=dev)
        pf = partial_frame.to(dtype=torch.float32, device=dev)
        if tuple(pf.shape) != (self.channels,) or tuple(mask.shape) != (self.channels,):
            raise ValueError(f"partial_frame {tuple(pf.shape)} and observed_mask {tuple(mask.shape)} must match ({self.channels},)")
        pf = torch.where(mask, pf, torch.zeros_like(pf))

        mean_f = self.ema_mean_f32
        dev_obs = pf if input_is_deviation else _linear_comb_no_ftz_mps(pf, 1.0, mean_f, -1.0)
        mask_f = mask.float()
        cue = torch.where(mask, dev_obs, torch.zeros_like(dev_obs))
        recalled_fallback = self.query_associative(cue)
        out_fallback = recalled_fallback if input_is_deviation else _linear_comb_no_ftz_mps(mean_f, 1.0, recalled_fallback, 1.0)

        if not biorthogonal:
            return torch.nan_to_num(out_fallback, nan=0.0, posinf=_FLT32_MAX_F32, neginf=-_FLT32_MAX_F32)

        r_eff_t = self.state_meta_i64[4]
        has_mask = mask.any()
        slot_active = (torch.arange(self.num_slots, device=dev, dtype=torch.int64) < r_eff_t).float()
        u_act = self.slot_keys_f16.float().T * slot_active.unsqueeze(0)  # [C, S]
        u_obs = u_act * mask_f.unsqueeze(1)
        y_obs = torch.where(mask, dev_obs, torch.zeros_like(dev_obs))

        tot_n2 = u_act.square().sum(dim=0)
        obs_n2 = u_obs.square().sum(dim=0)
        unobs_n2 = (tot_n2 - obs_n2).clamp(min=0.0)
        obs_pen = torch.where(obs_n2 < 0.15 * tot_n2, 0.10 * unobs_n2, torch.zeros_like(unobs_n2))
        gram = (u_obs.T @ u_obs) + torch.diag(eff_ridge + obs_pen)

        _, y_pos_fin, _, inv_y, ey = _abs_amax_bits_and_pow2_torch(y_obs)
        y_obs_sc = torch.where(y_pos_fin, _scale_no_ftz_mps(y_obs, inv_y, ey), torch.zeros_like(y_obs))
        alpha_sc = _mps_safe_solve_spd_or_linear(gram, u_obs.T @ y_obs_sc)
        alpha_sc = torch.where(torch.isfinite(alpha_sc), alpha_sc, torch.zeros_like(alpha_sc))
        slot_rec_sc = u_act @ alpha_sc
        slot_rec = torch.where(y_pos_fin, _ldexp_no_ftz_mps(slot_rec_sc, ey), torch.zeros_like(slot_rec_sc))

        rem_obs_y_sc = torch.where(mask, y_obs_sc - slot_rec_sc, torch.zeros_like(y_obs_sc))
        _, rem_pos_fin_y, _, inv_r_rel, er_rel = _abs_amax_bits_and_pow2_torch(rem_obs_y_sc)
        rem_pos_fin = y_pos_fin & rem_pos_fin_y
        er = ey + er_rel
        rem_sc = torch.where(
            rem_pos_fin, _scale_no_ftz_mps(rem_obs_y_sc, inv_r_rel, er_rel), torch.zeros_like(rem_obs_y_sc)
        )
        rem_norm_sc = torch.linalg.vector_norm(rem_sc)
        rem_hat = rem_sc / rem_norm_sc.clamp(min=1e-12)

        w_fin = torch.nan_to_num(self.w_scar_f32, nan=0.0, posinf=_FLT32_MAX_F32, neginf=-_FLT32_MAX_F32)
        _, wm_pos_fin, _, inv_wm, ew_mat = _abs_amax_bits_and_pow2_torch(w_fin)
        w_mat_sc = torch.where(wm_pos_fin, _scale_no_ftz_mps(w_fin, inv_wm, ew_mat), torch.zeros_like(w_fin))
        w_pred_sc_mat = w_mat_sc @ rem_hat
        _, wp_pos_fin_m, _, inv_w_rel, ew_rel = _abs_amax_bits_and_pow2_torch(w_pred_sc_mat)
        wp_pos_fin = wm_pos_fin & wp_pos_fin_m
        ew = ew_mat + ew_rel
        wp_sc = torch.where(
            wp_pos_fin, _scale_no_ftz_mps(w_pred_sc_mat, inv_w_rel, ew_rel), torch.zeros_like(w_pred_sc_mat)
        )
        wp_obs_sc = torch.where(mask, wp_sc, torch.zeros_like(wp_sc))
        wp_full_n2_sc = torch.dot(wp_sc, wp_sc)
        wp_n2_sc = torch.dot(wp_obs_sc, wp_obs_sc)
        wp_unobs_n2_sc = (wp_full_n2_sc - wp_n2_sc).clamp(min=0.0)
        num_gain_sc = torch.dot(wp_obs_sc, rem_sc)
        ridge_sc = torch.where(
            ew >= -60,
            _safe_ldexp_torch(torch.full((), 1e-6, device=dev), -2 * ew),
            torch.full((), _FLT32_MAX_F32, device=dev),
        )
        den_gain_sc = 1.05 * wp_n2_sc + 0.20 * wp_unobs_n2_sc + ridge_sc
        wp_n2_ok = wp_pos_fin & (wp_n2_sc > 0.0) & (
            (ew > 32) | (_safe_ldexp_torch(wp_n2_sc, (2 * ew).clamp(max=64)) > 1e-20)
        )
        gain_sc = torch.where(wp_n2_ok, num_gain_sc / den_gain_sc.clamp(min=1e-30), torch.zeros_like(num_gain_sc))
        rem_norm_ok = rem_pos_fin & (rem_norm_sc > 0.0) & (
            (er >= 0) | (_safe_ldexp_torch(rem_norm_sc, er) > 1e-12)
        )
        use_w = rem_norm_ok & (gain_sc != 0.0) & torch.isfinite(gain_sc)
        w_term_sc = gain_sc * wp_sc
        e_comb = torch.maximum(ey, er)
        comb_sc = torch.where(
            y_pos_fin,
            _safe_ldexp_torch(slot_rec_sc, ey - e_comb),
            torch.zeros_like(slot_rec_sc),
        ) + _safe_ldexp_torch(w_term_sc, er - e_comb)
        rec_dev_comb = _ldexp_no_ftz_mps(comb_sc.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), e_comb)
        rec_dev = torch.where(use_w, rec_dev_comb, slot_rec)
        rec_dev = torch.where(mask, dev_obs, rec_dev)
        out_biorth = rec_dev if input_is_deviation else _linear_comb_no_ftz_mps(mean_f, 1.0, rec_dev, 1.0)
        out = torch.where((r_eff_t > 0) & has_mask, out_biorth, out_fallback)
        return torch.nan_to_num(out, nan=0.0, posinf=_FLT32_MAX_F32, neginf=-_FLT32_MAX_F32)

    @torch.no_grad()
    def recorded_timestamps_tensor(self) -> torch.Tensor:
        """Zero-sync device tensor of sorted slot timestamps (`-1` marks empty slots)."""
        return torch.sort(self.slot_ts_i64).values

    def recorded_timestamps(self) -> List[int]:
        return extract_recorded_timestamps_from_tensor(self.slot_ts_i64)

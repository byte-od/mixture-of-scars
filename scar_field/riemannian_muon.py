"""Riemannian Tangent-Space Muon Optimizer (`Newton-Schulz` on `S^{I-1}`, Zero `AdamW`).

Eliminates `AdamW`'s Euclidean per-coordinate second-moment tensor `v_t` (`50%` lower optimizer
memory footprint!) by projecting 2D matrix gradients onto each unit row's tangent space
`T_w S^{I-1}`, applying 5 quintic Newton-Schulz orthogonalization steps, and retracting cleanly
back onto the unit hypersphere `||w_o||_2 == 1.000000`.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict, Iterable, List

import torch

from scar_field.e8_lattice import (
    E8SphericalLinear,
    _cuda_tc_bmm_f32,
    _cuda_tc_gemm_f32,
    _pow2_exp_f32,
    _pow2_row_scales_2e,
    _scale_by_pow2_2step,
    project_rows_to_unit_sphere,
)
from scar_field.triton_kernels import riemannian_muon_2d_step_triton


def _prep_2d_scaled_gb(
    gf: torch.Tensor,
    bf: torch.Tensor,
    e_buf: torch.Tensor,
    p_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scales `(g, buf)` by a shared power of 2 to prevent `FLT_MAX` overflow and subnormal underflow."""
    if gf.numel() == 0 or bf.numel() == 0:
        return gf.clone(), bf.clone(), e_buf
    gf = torch.where(torch.isfinite(gf), gf, 0.0)
    bf = torch.where(torch.isfinite(bf), bf, 0.0)
    amax_g = gf.abs().amax()
    amax_b = bf.abs().amax()
    e_g, is_zg = _pow2_exp_f32(amax_g)
    e_b_rel, is_zb = _pow2_exp_f32(amax_b)
    e_b = e_b_rel + e_buf
    e_target = torch.where(
        is_zg,
        torch.where(is_zb, torch.zeros_like(e_g), e_b),
        torch.where(is_zb, e_g, torch.maximum(e_g, e_b)),
    )
    lim = 8 if p_dtype == torch.float16 else 50
    in_norm = (e_target >= -lim) & (e_target <= lim)
    e_new = torch.where(in_norm, torch.zeros_like(e_target), e_target)
    g_s = torch.where(is_zg, torch.zeros_like(gf), _scale_by_pow2_2step(gf, -e_new))
    b_s = torch.where(is_zb, torch.zeros_like(bf), _scale_by_pow2_2step(bf, e_buf - e_new))
    return g_s, b_s, e_new


def _newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Fast 5-step quintic Newton-Schulz semi-orthogonalization (CUDA `BF16` + Zero-Alloc Ping-Pong `addmm`)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    xf = g.float()
    transposed = xf.shape[0] > xf.shape[1]
    if transposed:
        xf = xf.T.contiguous()
    else:
        xf = xf.contiguous()
    xf = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
    if xf.numel() > 0:
        amax = xf.detach().abs().amax()
        s1, s2, is_z = _pow2_row_scales_2e(amax)
        xf_s = (xf * s1) * s2
        norm_s = torch.linalg.matrix_norm(xf_s, ord="fro").clamp(min=eps)
        xf = torch.where(is_z, torch.zeros_like(xf_s), xf_s / norm_s)
    if g.device.type == "cuda" and xf.numel() >= 16384:
        for _ in range(steps):
            xx_t = _cuda_tc_gemm_f32(xf, xf.T, a_is_2e_scaled=True, b_is_bounded=True)
            xx_t2 = _cuda_tc_gemm_f32(xx_t, xx_t, a_is_2e_scaled=True, b_is_bounded=True)
            b_mat = b * xx_t + c * xx_t2
            xf = a * xf + _cuda_tc_gemm_f32(b_mat, xf, a_is_2e_scaled=True, b_is_bounded=True)
        x_out = xf.T.contiguous().to(g.dtype) if transposed else xf.to(g.dtype)
        return x_out
    if g.device.type == "mps" and xf.numel() >= 16384:
        # Apple Silicon Metal FP16 Matrix-Engine Newton-Schulz
        xh = xf.half()
        xh_alt = torch.empty_like(xh)
        for _ in range(steps):
            xx_t = xh @ xh.T
            b_mat = b * xx_t + c * (xx_t @ xx_t)
            xh_alt.copy_(a * xh + b_mat @ xh)
            xh, xh_alt = xh_alt, xh
        return xh.T.to(g.dtype) if transposed else xh.to(g.dtype)
    xf_alt = torch.empty_like(xf)
    for _ in range(steps):
        xx_t = xf @ xf.T
        b_mat = torch.addmm(xx_t, xx_t, xx_t, beta=b, alpha=c)
        torch.addmm(xf, b_mat, xf, beta=a, alpha=1.0, out=xf_alt)
        xf, xf_alt = xf_alt, xf
    if transposed:
        return xf.T.contiguous().to(g.dtype)
    return xf.to(g.dtype)


def _newton_schulz_batched(g_batch: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched `[B, M, N]` Tensor-Core quintic Newton-Schulz semi-orthogonalization across same-shape matrices."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    xf = g_batch.float()
    transposed = xf.shape[1] > xf.shape[2]
    if transposed:
        xf = xf.transpose(1, 2).contiguous()
    else:
        xf = xf.contiguous()
    xf = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
    if xf.numel() > 0:
        amax = xf.detach().abs().amax(dim=(-2, -1), keepdim=True)
        s1, s2, is_z = _pow2_row_scales_2e(amax)
        xf_s = (xf * s1) * s2
        norms_s = torch.linalg.matrix_norm(xf_s, ord="fro", dim=(-2, -1), keepdim=True).clamp(min=eps)
        xf = torch.where(is_z, torch.zeros_like(xf_s), xf_s / norms_s)
    if g_batch.device.type == "cuda" and xf.shape[1] * xf.shape[2] >= 4096:
        for _ in range(steps):
            xx_t = _cuda_tc_bmm_f32(xf, xf.transpose(1, 2), a_is_2e_scaled=True, b_is_bounded=True)
            xx_t2 = _cuda_tc_bmm_f32(xx_t, xx_t, a_is_2e_scaled=True, b_is_bounded=True)
            b_mat = b * xx_t + c * xx_t2
            xf = a * xf + _cuda_tc_bmm_f32(b_mat, xf, a_is_2e_scaled=True, b_is_bounded=True)
        out = xf.transpose(1, 2).contiguous() if transposed else xf
        return out.to(g_batch.dtype)
    for _ in range(steps):
        xx_t = torch.bmm(xf, xf.transpose(1, 2))
        b_mat = b * xx_t + c * torch.bmm(xx_t, xx_t)
        xf = a * xf + torch.bmm(b_mat, xf)
    out_f = xf.transpose(1, 2).contiguous() if transposed else xf
    return out_f.to(g_batch.dtype)


class RiemannianMuon:
    """Single-buffer Riemannian Orthogonalized Momentum optimizer for `ScarField v7.0`."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.5e-2,
        scalar_lr: float = 5e-3,
        momentum: float = 0.92,
        ns_steps: int = 5,
    ) -> None:
        self.defaults: Dict[str, Any] = dict(lr=lr, scalar_lr=scalar_lr, momentum=momentum, ns_steps=ns_steps)
        self.state: Dict[Any, Dict[str, Any]] = defaultdict(dict)
        self.param_groups: List[Dict[str, Any]] = [{"params": list(params), **self.defaults}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        if closure is not None:
            raise RuntimeError("RiemannianMuon runs strictly Post-Backprop (`torch.no_grad()`); closures are unsupported.")
        loss = None

        for group in self.param_groups:
            lr: float = group["lr"]
            scalar_lr: float = group["scalar_lr"]
            mom: float = group["momentum"]
            ns_steps: int = group["ns_steps"]

            batched_2d_buckets: dict[tuple, list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]]] = {}

            for p in group["params"]:
                if p.grad is None or p.numel() == 0:
                    continue
                g = p.grad.detach()
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                buf: torch.Tensor = st["momentum_buffer"]

                if p.ndim == 2 and p.shape[1] >= 4:
                    if riemannian_muon_2d_step_triton(p, g, buf, lr=lr, mom=mom, ns_steps=ns_steps):
                        continue
                    key = (p.device, p.dtype, p.shape)
                    batched_2d_buckets.setdefault(key, []).append((p, g, buf))
                else:
                    # 1D / scalar parameters: 2^E-scaled EMA-RMS Nesterov update (prevents SignSGD jump & overflow!)
                    e_buf = st.get("momentum_exp")
                    if e_buf is None:
                        e_buf = torch.zeros((), dtype=torch.int32, device=p.device)
                    g_s, b_s, e_new = _prep_2d_scaled_gb(g.float(), buf.float(), e_buf, p.dtype)
                    b_new = mom * b_s + g_s
                    u_s = g_s + mom * b_new
                    buf.copy_(b_new.to(buf.dtype))
                    st["momentum_exp"] = e_new
                    if p.numel() == 1:
                        g_sq_s = torch.mean(u_s * u_s)
                        e_gsq_loc, is_z_gsq = _pow2_exp_f32(g_sq_s.abs())
                        e_gsq_tot = 2 * e_new + e_gsq_loc
                        g_sq_norm = _scale_by_pow2_2step(g_sq_s, -e_gsq_loc)
                        if "scalar_rms_sq" not in st:
                            in_norm_sq = is_z_gsq | ((e_gsq_tot >= -50) & (e_gsq_tot <= 50))
                            e_rms_new = torch.where(in_norm_sq, torch.zeros_like(e_gsq_tot), e_gsq_tot)
                            rms_sq_new = torch.where(
                                e_rms_new == 0,
                                _scale_by_pow2_2step(g_sq_s, 2 * e_new).clamp(min=1e-10),
                                g_sq_norm,
                            )
                            st["scalar_rms_sq"] = rms_sq_new.detach().clone()
                            st["scalar_rms_exp"] = e_rms_new.detach().clone()
                        else:
                            rms_sq_old = st["scalar_rms_sq"].float()
                            e_rms_old = st.get("scalar_rms_exp")
                            if e_rms_old is None:
                                e_rms_old = torch.zeros((), dtype=torch.int32, device=p.device)
                            e_old_loc, is_z_old = _pow2_exp_f32(rms_sq_old.abs())
                            e_old_tot = e_old_loc + e_rms_old
                            e_sq_target = torch.where(
                                is_z_gsq,
                                torch.where(is_z_old, torch.zeros_like(e_old_tot), e_old_tot),
                                torch.where(is_z_old, e_gsq_tot, torch.maximum(e_old_tot, e_gsq_tot)),
                            )
                            in_norm_sq = (e_sq_target >= -50) & (e_sq_target <= 50)
                            e_rms_new = torch.where(in_norm_sq, torch.zeros_like(e_sq_target), e_sq_target)
                            old_al = torch.where(
                                is_z_old,
                                torch.zeros_like(rms_sq_old),
                                _scale_by_pow2_2step(rms_sq_old, e_rms_old - e_rms_new),
                            )
                            gsq_al = torch.where(
                                is_z_gsq,
                                torch.zeros_like(g_sq_s),
                                _scale_by_pow2_2step(g_sq_s, 2 * e_new - e_rms_new),
                            )
                            rms_sq_new = 0.95 * old_al + 0.05 * gsq_al
                            rms_sq_new = torch.where(e_rms_new == 0, rms_sq_new.clamp(min=1e-10), rms_sq_new)
                            st["scalar_rms_sq"] = rms_sq_new.detach().clone()
                            st["scalar_rms_exp"] = e_rms_new.detach().clone()

                        rms_sq_cur = st["scalar_rms_sq"]
                        e_rms_cur = st["scalar_rms_exp"]
                        e_half = torch.div(e_rms_cur, 2, rounding_mode="floor")
                        rem = e_rms_cur - 2 * e_half
                        rms_mant = torch.sqrt(torch.where(rem == 1, 2.0 * rms_sq_cur, rms_sq_cur).clamp(min=0.0))
                        tiny_rms = e_half < -16
                        rms_true_tiny = _scale_by_pow2_2step(rms_mant, e_half).clamp(min=1e-5) + 2e-4
                        step_tiny = _scale_by_pow2_2step(u_s, e_new) / rms_true_tiny
                        rms_floor = torch.where(
                            e_half == 0,
                            rms_mant.clamp(min=1e-5),
                            torch.maximum(rms_mant, _scale_by_pow2_2step(u_s.new_full((), 1e-5), -e_half)),
                        )
                        denom_half = rms_floor + _scale_by_pow2_2step(u_s.new_full((), 2e-4), -e_half)
                        step_norm = _scale_by_pow2_2step(u_s, e_new - e_half) / denom_half
                        step_val = torch.where(tiny_rms, step_tiny, step_norm)
                        p.add_(step_val.to(p.dtype), alpha=-scalar_lr)
                    else:
                        amax_1d = u_s.detach().abs().amax()
                        s1_1d, s2_1d, is_z_1d = _pow2_row_scales_2e(amax_1d)
                        us_s = (u_s * s1_1d) * s2_1d
                        rms_s = torch.sqrt(torch.mean(us_s * us_s).clamp(min=1e-12))
                        step_dir = torch.where(is_z_1d, torch.zeros_like(us_s), us_s / rms_s)
                        p.add_(step_dir.to(p.dtype), alpha=-scalar_lr)

            for items in batched_2d_buckets.values():
                if len(items) == 1:
                    p, g, buf = items[0]
                    st = self.state[p]
                    e_buf = st.get("momentum_exp")
                    if e_buf is None:
                        e_buf = torch.zeros((), dtype=torch.int32, device=p.device)
                    w_u = project_rows_to_unit_sphere(p.float())
                    g_s, b_s, e_new = _prep_2d_scaled_gb(g.float(), buf.float(), e_buf, p.dtype)
                    g_perp = g_s - (g_s * w_u).sum(dim=-1, keepdim=True) * w_u
                    b_new = mom * b_s + g_perp
                    b_new = b_new - (b_new * w_u).sum(dim=-1, keepdim=True) * w_u
                    look = g_perp + mom * b_new
                    u_orth = _newton_schulz_orthogonalize(look, steps=ns_steps)
                    u_orth = u_orth - (u_orth * w_u).sum(dim=-1, keepdim=True) * w_u
                    u_orth = project_rows_to_unit_sphere(u_orth, eps=1e-8)
                    w_u.add_(u_orth, alpha=-lr)
                    buf.copy_(b_new.to(buf.dtype))
                    st["momentum_exp"] = e_new
                    p.copy_(project_rows_to_unit_sphere(w_u).to(p.dtype))
                else:
                    p_stack = torch.stack([it[0].float() for it in items], dim=0)
                    g_s_list: list[torch.Tensor] = []
                    b_s_list: list[torch.Tensor] = []
                    e_new_list: list[torch.Tensor] = []
                    for p, g, buf in items:
                        st = self.state[p]
                        e_buf = st.get("momentum_exp")
                        if e_buf is None:
                            e_buf = torch.zeros((), dtype=torch.int32, device=p.device)
                        g_s, b_s, e_new = _prep_2d_scaled_gb(g.float(), buf.float(), e_buf, p.dtype)
                        g_s_list.append(g_s)
                        b_s_list.append(b_s)
                        e_new_list.append(e_new)
                    g_stack = torch.stack(g_s_list, dim=0)
                    b_stack = torch.stack(b_s_list, dim=0)
                    w_u = project_rows_to_unit_sphere(p_stack)
                    g_perp = g_stack - (g_stack * w_u).sum(dim=-1, keepdim=True) * w_u
                    b_new = mom * b_stack + g_perp
                    b_new = b_new - (b_new * w_u).sum(dim=-1, keepdim=True) * w_u
                    look = g_perp + mom * b_new
                    u_orth = _newton_schulz_batched(look, steps=ns_steps)
                    u_orth = u_orth - (u_orth * w_u).sum(dim=-1, keepdim=True) * w_u
                    u_orth = project_rows_to_unit_sphere(u_orth, eps=1e-8)
                    p_next = project_rows_to_unit_sphere(w_u - lr * u_orth)
                    for idx_i, (p, _, buf) in enumerate(items):
                        buf.copy_(b_new[idx_i].to(buf.dtype))
                        self.state[p]["momentum_exp"] = e_new_list[idx_i]
                        p.copy_(p_next[idx_i].to(p.dtype))

        return loss


@torch.no_grad()
def heal_all_e8_scars(module: torch.nn.Module) -> int:
    """Triggers closed-form `SVD/RRR` ternary scar healing across all `E8SphericalLinear` layers."""
    count = 0
    for m in module.modules():
        if isinstance(m, E8SphericalLinear):
            if getattr(m, "_shared_crystal_source", None) is not None:
                continue
            if m.weight_sphere is None:
                if m._frozen_packed is not None:
                    upd_ref = getattr(m, "_fast_plasticity_updater_ref", None)
                    upd = upd_ref() if upd_ref is not None else None
                    if upd is not None and hasattr(upd, "heal_ternary_scars_only_"):
                        m.heal_residual_scars_svd()
                        count += 1
                continue
            m.heal_residual_scars_svd()
            count += 1
    return count

"""Reversible Cayley-Woodbury geodesic flow with conditional Top-K C^1 ternary MoS inside generator."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from scar_field.metal_kernels import (
    msl_cayley_adjoint_halfstep,
    msl_cayley_woodbury_step,
    msl_scale_by_pow2,
)
from scar_lean.harmonic import (
    LeanE8TernaryLinear,
    build_harmonic_unit_frame,
    get_scalar_tensor,
    pow2_exp_f32,
    pow2_row_scales_2e,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    rational_c1_ternary_riemannian_pullback,
    scale_by_pow2_2step,
    scale_by_pow2_3step,
    scale_rows_2e,
    unit_rows_bwd_2e,
    unit_rows_with_2e_cache,
)
from scar_lean.scache import c1_spherical_cap_resonance


@torch.no_grad()
def _skew_cayley_inv_pure(m_mat: torch.Tensor, eye_2r: torch.Tensor, n_steps: int = 12) -> torch.Tensor:
    """Pure matmul cubic Halley inverse of `M in R^{2r x 2r}` (`X_0 = M^T / ||M||_F^2`, 0 `torch.linalg`)."""
    frob2 = (m_mat * m_mat).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    x_inv = m_mat.transpose(-2, -1) / frob2
    for _ in range(int(n_steps)):
        r_m = eye_2r - torch.matmul(m_mat, x_inv)
        x_inv = torch.matmul(x_inv, eye_2r + torch.matmul(r_m, eye_2r + r_m))
    return x_inv


@torch.no_grad()
def _apply_step_mask_where(
    out: torch.Tensor, x_orig: torch.Tensor, step_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if step_mask is None:
        return out
    m_b = step_mask != 0
    if m_b.ndim > out.ndim and m_b.shape[-1] == 1:
        m_b = m_b.squeeze(-1)
    if m_b.ndim == 1 and out.ndim >= 2 and m_b.numel() == out[..., 0].numel():
        m_b = m_b.reshape(*out.shape[:-1], 1)
    else:
        while m_b.ndim < out.ndim:
            m_b = m_b.unsqueeze(-1)
    return torch.where(m_b, out, x_orig)


@torch.no_grad()
def cayley_woodbury_step(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: float | torch.Tensor,
    step_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact rank-`2r` Cayley transform `(I - (dt/2) Omega)(I + (dt/2) Omega)^{-1} x` (`r <= 8`)."""
    r = int(u.shape[-1])
    if r == 0 or x.numel() == 0:
        return x.clone()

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
    elif x.device.type == "cuda" and 1 <= r <= 16:
        u_tri = u.expand(*x.shape, r) if u.shape[:-1] != x.shape else u
        v_tri = v.expand(*x.shape, r) if v.shape[:-1] != x.shape else v
        dt_arg = dt if isinstance(dt, torch.Tensor) else get_scalar_tensor(x.device, float(dt))
        res_tri = msl_cayley_woodbury_step(x, u_tri, v_tri, dt_arg, step_mask=step_mask)
        if res_tri is not None:
            return res_tri.to(x.dtype)

    orig_dtype = x.dtype
    xf = x.float()
    uf = u.float()
    vf = v.float()
    two_r = 2 * r
    eye_2r = torch.eye(two_r, dtype=torch.float32, device=xf.device)
    if uf.shape[:-1] != vf.shape[:-1]:
        uf, vf = torch.broadcast_tensors(uf, vf)
    uv = torch.cat((uf, vf), dim=-1)

    if isinstance(dt, torch.Tensor):
        alpha = 0.5 * dt.float()
        if alpha.ndim > 0:
            while alpha.ndim < xf.ndim:
                alpha = alpha.unsqueeze(-1)
        alpha_m = alpha.unsqueeze(-1) if alpha.ndim > 0 else alpha
    else:
        alpha = 0.5 * dt
        alpha_m = alpha

    g_gram = torch.matmul(uv.transpose(-2, -1), uv)
    g_neg = torch.cat((g_gram[..., :r], -g_gram[..., r:]), dim=-1)
    qt_p = torch.cat((g_neg[..., r:, :], g_neg[..., :r, :]), dim=-2)
    m_mat = eye_2r + alpha_m * qt_p

    fmax_c = float(torch.finfo(torch.float32).max)
    xf_clean = torch.nan_to_num(xf, nan=0.0, posinf=fmax_c, neginf=-fmax_c)
    amax_x = xf_clean.detach().abs().amax(dim=-1, keepdim=True)
    need_sx = amax_x > 1e15
    sx1, sx2, iz_x = pow2_row_scales_2e(amax_x)
    sx1 = torch.where(need_sx, sx1, torch.ones_like(sx1))
    sx2 = torch.where(need_sx, sx2, torch.ones_like(sx2))
    xf_s = torch.where(iz_x, torch.zeros_like(xf_clean), (xf_clean * sx1) * sx2)

    uvt_x = torch.matmul(uv.transpose(-2, -1), xf_s.unsqueeze(-1))
    qt_x = torch.cat((uvt_x[..., r:, :], uvt_x[..., :r, :]), dim=-2)
    m_inv = _skew_cayley_inv_pure(m_mat, eye_2r, n_steps=12)
    w_vec = torch.matmul(m_inv, qt_x)
    w_p = torch.cat((w_vec[..., :r, :], -w_vec[..., r:, :]), dim=-2)
    pw = torch.matmul(uv, w_p).squeeze(-1)

    out_s = xf_s - (2.0 * alpha) * pw
    out_unsc = torch.where(iz_x, torch.zeros_like(out_s), (out_s / sx1) / sx2)
    out = torch.nan_to_num(out_unsc, nan=0.0, posinf=fmax_c, neginf=-fmax_c).to(orig_dtype)
    return _apply_step_mask_where(out, torch.nan_to_num(x, nan=0.0, posinf=fmax_c, neginf=-fmax_c), step_mask)


@torch.no_grad()
def invert_and_cayley_adjoint_halfstep(
    y_cur: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt_sub: float | torch.Tensor,
    grad_y: torch.Tensor,
    eye_2r: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank-2 Symplectic Cayley reversal + exact midpoint adjoint (`0` `torch.linalg`, `0` host syncs)."""
    r = int(u.shape[-1])
    if r == 0 or y_cur.numel() == 0:
        return y_cur.clone(), grad_y.clone(), u.new_zeros(u.shape), v.new_zeros(v.shape)

    fmax_c = float(torch.finfo(torch.float32).max)
    if y_cur.device.type == "mps" and 1 <= r <= 8:
        yf_clean = torch.nan_to_num(y_cur.float(), nan=0.0, posinf=fmax_c, neginf=-fmax_c)
        y_s_m, e_y_m, iz_y_m = scale_rows_2e(yf_clean)
        gy_raw_m = grad_y.float()
        gy_clean = torch.where(torch.isfinite(gy_raw_m), gy_raw_m, torch.zeros_like(gy_raw_m))
        gy_s_m, e_g_m, iz_g_m = scale_rows_2e(gy_clean)
        res_msl = msl_cayley_adjoint_halfstep(y_s_m, u, v, dt_sub, gy_s_m)
        if res_msl is not None:
            xp_s_m, gx_s, gu_s, gv_s = res_msl
            xp_f = msl_scale_by_pow2(xp_s_m.float(), e_y_m, min_exp=-250, max_exp=250, clamp_fmax=True)
            gx_f = msl_scale_by_pow2(gx_s.float(), e_g_m, min_exp=-250, max_exp=250, clamp_fmax=True)
            e_uv_m = (e_y_m + e_g_m).unsqueeze(-1)
            gu_f = msl_scale_by_pow2(gu_s.float(), e_uv_m, min_exp=-375, max_exp=375, clamp_fmax=True)
            gv_f = msl_scale_by_pow2(gv_s.float(), e_uv_m, min_exp=-375, max_exp=375, clamp_fmax=True)
            if y_cur.dtype == torch.float32:
                xp_out = torch.where(iz_y_m, torch.zeros_like(xp_f), xp_f)
            else:
                fmax_y_m = float(torch.finfo(y_cur.dtype).max)
                xp_out = torch.where(iz_y_m, torch.zeros_like(xp_f), xp_f).clamp(-fmax_y_m, fmax_y_m).to(y_cur.dtype)
            if grad_y.dtype == torch.float32:
                gx_out = torch.where(iz_g_m, torch.zeros_like(gx_f), gx_f)
            else:
                fmax_gx = float(torch.finfo(grad_y.dtype).max)
                gx_out = torch.where(iz_g_m, torch.zeros_like(gx_f), gx_f).clamp(-fmax_gx, fmax_gx).to(grad_y.dtype)
            iz_uv = (iz_y_m | iz_g_m).unsqueeze(-1)
            gu_out = torch.where(iz_uv, torch.zeros_like(gu_f), gu_f)
            gv_out = torch.where(iz_uv, torch.zeros_like(gv_f), gv_f)
            return xp_out, gx_out, gu_out, gv_out

    yf = torch.nan_to_num(y_cur.float(), nan=0.0, posinf=fmax_c, neginf=-fmax_c)
    uf = torch.nan_to_num(u.float(), nan=0.0, posinf=fmax_c, neginf=-fmax_c)
    vf = torch.nan_to_num(v.float(), nan=0.0, posinf=fmax_c, neginf=-fmax_c)
    gy_raw_f = grad_y.float()
    gyf = torch.where(torch.isfinite(gy_raw_f), gy_raw_f, torch.zeros_like(gy_raw_f))
    uv = torch.cat((uf, vf), dim=-1)

    if isinstance(dt_sub, torch.Tensor):
        alpha: Union[float, torch.Tensor] = 0.5 * dt_sub.float()
        if alpha.ndim > 0:
            while alpha.ndim < yf.ndim:
                alpha = alpha.unsqueeze(-1)
        alpha_m: Union[float, torch.Tensor] = alpha.unsqueeze(-1) if alpha.ndim > 0 else alpha
    else:
        alpha = 0.5 * dt_sub
        alpha_m = alpha

    g_gram = torch.matmul(uv.transpose(-2, -1), uv)
    g_neg = torch.cat((g_gram[..., :r], -g_gram[..., r:]), dim=-1)
    qt_p = torch.cat((g_neg[..., r:, :], g_neg[..., :r, :]), dim=-2)

    m_rev = eye_2r - alpha_m * qt_p
    m_rev_inv = _skew_cayley_inv_pure(m_rev, eye_2r, n_steps=12)

    amax_y = yf.abs().amax(dim=-1, keepdim=True)
    e_y_raw, is_zy = pow2_exp_f32(amax_y)
    need_y = (amax_y > 1e12) | ((amax_y > 0.0) & (amax_y < 1e-12))
    e_y = torch.where(need_y, e_y_raw, torch.zeros_like(e_y_raw))
    y_s = torch.where(is_zy, torch.zeros_like(yf), scale_by_pow2_2step(yf, -e_y))

    amax_g = gyf.abs().amax(dim=-1, keepdim=True)
    e_g_raw, is_zg = pow2_exp_f32(amax_g)
    need_g = (amax_g > 1e12) | ((amax_g > 0.0) & (amax_g < 1e-12))
    e_g = torch.where(need_g, e_g_raw, torch.zeros_like(e_g_raw))
    gy_s = torch.where(is_zg, torch.zeros_like(gyf), scale_by_pow2_2step(gyf, -e_g))

    y_gy = torch.stack((y_s, gy_s), dim=-1)
    uvt_both = torch.matmul(uv.transpose(-2, -1), y_gy)
    rhs_both = torch.cat((uvt_both[..., r:, :], uvt_both[..., :r, :]), dim=-2)
    sol_both = torch.matmul(m_rev_inv, rhs_both)

    w_fwd = sol_both[..., :, 0:1]
    mid_z = (-2.0 * alpha_m) * sol_both[..., :, 1:2]
    w_p = torch.cat((w_fwd[..., :r, :], -w_fwd[..., r:, :]), dim=-2)
    z_q = torch.cat((-mid_z[..., :r, :], mid_z[..., r:, :]), dim=-2)

    wz_cat = torch.cat((w_p, z_q), dim=-1)
    uv_wz = torch.matmul(uv, wz_cat)
    x_prev_s = y_s + (2.0 * alpha) * uv_wz[..., :, 0]
    grad_x_s = gy_s + uv_wz[..., :, 1]

    mid_s = 0.5 * (x_prev_s + y_s)
    sum_g_s = gy_s + grad_x_s
    lhs_2 = torch.stack(((-alpha) * sum_g_s, mid_s), dim=-1)
    rhs_2 = wz_cat.transpose(-2, -1)
    grad_uv_s = torch.matmul(lhs_2, rhs_2)

    fmax_y = float(torch.finfo(y_cur.dtype).max)
    fmax_x = float(torch.finfo(grad_y.dtype).max)
    fmax_uv = float(torch.finfo(torch.float32).max)
    x_prev_raw = torch.where(is_zy, torch.zeros_like(x_prev_s), scale_by_pow2_2step(x_prev_s, e_y))
    x_prev = torch.nan_to_num(x_prev_raw, nan=0.0, posinf=fmax_y, neginf=-fmax_y).clamp(-fmax_y, fmax_y)
    grad_x_raw = torch.where(is_zg, torch.zeros_like(grad_x_s), scale_by_pow2_2step(grad_x_s, e_g))
    grad_x = torch.nan_to_num(grad_x_raw, nan=0.0, posinf=fmax_x, neginf=-fmax_x).clamp(-fmax_x, fmax_x)
    is_zuv = (is_zy | is_zg).unsqueeze(-1)
    e_uv = (e_y + e_g).unsqueeze(-1)
    grad_uv_raw = torch.where(is_zuv, torch.zeros_like(grad_uv_s), scale_by_pow2_3step(grad_uv_s, e_uv))
    grad_uv = torch.nan_to_num(grad_uv_raw, nan=0.0, posinf=fmax_uv, neginf=-fmax_uv).clamp(-fmax_uv, fmax_uv)
    return x_prev.to(y_cur.dtype), grad_x.to(grad_y.dtype), grad_uv[..., :r], grad_uv[..., r:]


@torch.no_grad()
def squash_uv_norm_2e(
    u: torch.Tensor, v: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Squashes Lie-algebra plane factors `(u, v) [N, D, r]` so `||u_j||^2 + ||v_j||^2 < 1`."""
    uf = u.float()
    vf = v.float()
    nrm2 = (uf * uf + vf * vf).sum(dim=-2, keepdim=True)
    inv_r = torch.rsqrt(1.0 + nrm2)
    us = uf * inv_r
    vs = vf * inv_r
    return us, vs, (us, vs, inv_r)


@torch.no_grad()
def squash_uv_norm_bwd_2e(
    g_us: torch.Tensor,
    g_vs: torch.Tensor,
    uv_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact pullback of `squash_uv_norm_2e`."""
    us, vs, inv_r = uv_cache
    dot = (g_us * us + g_vs * vs).sum(dim=-2, keepdim=True)
    g_u = (g_us - dot * us) * inv_r
    g_v = (g_vs - dot * vs) * inv_r
    return g_u, g_v


@torch.no_grad()
def rational_c1_horizon_amp(
    top_g: torch.Tensor, beta: float = 0.25
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rational C^1 amplitude `g_+ / (beta + g_+) * I_{g > 0}`."""
    tg_pos = top_g.clamp(min=0.0)
    act_m = (top_g > 0.0).float()
    denom = float(beta) + tg_pos
    amp = (tg_pos / denom) * act_m
    return amp, denom, act_m


class LeanConditionalMoSGenerator(nn.Module):
    """Conditional Lie-algebra generator combining `base_e8` (`1.000 bpw`) + `Top-K` `C^1` ternary `MoS`."""

    def __init__(
        self,
        cond_dim: int,
        target_dim: int,
        bus_dim: int,
        base_rank: int = 4,
        num_experts: int = 4,
        top_k_experts: int = 1,
        expert_scar_rank: int = 4,
        e8_scar_rank: int = 4,
        phase_seed: int = 503,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cond_dim: int = int(cond_dim)
        self.target_dim: int = int(target_dim)
        self.bus_dim: int = int(bus_dim)
        self.base_rank: int = int(base_rank)
        self.num_experts: int = int(num_experts)
        self.top_k_experts: int = min(int(top_k_experts), self.num_experts)
        self.expert_scar_rank: int = int(expert_scar_rank)
        self.total_rank: int = self.base_rank + self.top_k_experts * self.expert_scar_rank

        raw_in_dim = self.cond_dim + self.bus_dim + 4
        self.padded_in_dim: int = ((raw_in_dim + 63) // 64) * 64
        self.base_e8 = LeanE8TernaryLinear(
            in_features=self.padded_in_dim,
            out_features=2 * self.target_dim * self.base_rank,
            scar_rank=int(e8_scar_rank),
            phase_seed=int(phase_seed),
            init_tau=1.0,
            init_gamma=0.25,
            device=dev,
        )

        # Conditional Top-K C^1 ternary MoS experts (stacked [E, ...])
        e_cnt = self.num_experts
        r_e = self.expert_scar_rank
        d_in_mos = self.cond_dim + self.bus_dim

        self.expert_poles = nn.Parameter(
            build_harmonic_unit_frame(e_cnt, self.cond_dim, phase_seed=int(phase_seed) + 11, device=dev),
            requires_grad=False,
        )
        self.expert_kappa = nn.Parameter(
            torch.full((e_cnt,), -0.05, dtype=torch.float32, device=dev),
            requires_grad=False,
        )
        u_raw = build_harmonic_unit_frame(
            e_cnt * r_e, self.target_dim, phase_seed=int(phase_seed) + 29, device=dev
        ).reshape(e_cnt, r_e, self.target_dim).contiguous()
        a_raw = build_harmonic_unit_frame(
            e_cnt * r_e, d_in_mos, phase_seed=int(phase_seed) + 43, device=dev
        ).reshape(e_cnt, r_e, d_in_mos).contiguous()
        b_raw = build_harmonic_unit_frame(
            e_cnt * r_e, self.target_dim, phase_seed=int(phase_seed) + 61, device=dev
        ).reshape(e_cnt, r_e, self.target_dim).contiguous()

        self.expert_u_raw = nn.Parameter(u_raw, requires_grad=False)
        self.expert_a_raw = nn.Parameter(a_raw, requires_grad=False)
        self.expert_b_raw = nn.Parameter(b_raw, requires_grad=False)
        self.expert_gamma = nn.Parameter(
            torch.full((e_cnt,), 0.35, dtype=torch.float32, device=dev),
            requires_grad=False,
        )

    @torch.no_grad()
    def _quantize_expert_ternary(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_q, _ = quantize_ternary_pure(self.expert_u_raw.detach().float())
        a_q, _ = quantize_ternary_pure(self.expert_a_raw.detach().float())
        b_q, _ = quantize_ternary_pure(self.expert_b_raw.detach().float())
        return u_q.contiguous(), a_q.contiguous(), b_q.contiguous()

    @torch.no_grad()
    def forward_cached(
        self,
        h_cond_2d: torch.Tensor,
        bus_ctx_2d: torch.Tensor,
        tau_val: float,
        target_slice: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Generates `(u_all, v_all, cache)` conditioned solely on invariant `(h_cond_2d, bus_ctx_2d)`."""
        n_tok = int(h_cond_2d.shape[0])
        dev = h_cond_2d.device
        t_dim = self.target_dim if target_slice is None else int(target_slice)

        # Harmonic pseudo-time encoding (Zero-Gaussian)
        ang1 = float(tau_val) * math.pi
        ang2 = 2.0 * ang1
        t_feat = torch.stack(
            (
                get_scalar_tensor(dev, math.cos(ang1)),
                get_scalar_tensor(dev, math.sin(ang1)),
                get_scalar_tensor(dev, math.cos(ang2)),
                get_scalar_tensor(dev, math.sin(ang2)),
            )
        ).unsqueeze(0).expand(n_tok, 4)

        raw = torch.cat((h_cond_2d.float(), bus_ctx_2d.float(), t_feat), dim=-1)
        pad_len = self.padded_in_dim - int(raw.shape[-1])
        if pad_len > 0:
            raw = torch.cat((raw, raw.new_zeros((n_tok, pad_len))), dim=-1)
        raw_u, raw_2e = unit_rows_with_2e_cache(raw)

        # Branch A: Universal E8 + C^1 ternary base drift
        y_e8, x_rot, xa, ys = self.base_e8.forward_cached(raw_u)
        uv_base_full = y_e8.float().reshape(n_tok, 2, self.target_dim, self.base_rank)
        u_base_raw = uv_base_full[:, 0, :t_dim, :]
        v_base_raw = uv_base_full[:, 1, :t_dim, :]
        u_base, v_base, base_uv_cache = squash_uv_norm_2e(u_base_raw, v_base_raw)

        # Branch B: Conditional Top-K C^1 ternary MoS
        hc_u, hc_2e = unit_rows_with_2e_cache(h_cond_2d.float())
        poles_u = project_rows_to_unit_sphere(self.expert_poles.detach().float())
        kap = self.expert_kappa.detach().float().clamp(-0.20, 0.92)
        cos_e = torch.matmul(hc_u, poles_u.T)  # [N, E]
        gates = c1_spherical_cap_resonance(cos_e, kap.unsqueeze(0))  # [N, E]

        gam_f = self.expert_gamma.detach().float()
        eff = gates * gam_f.abs().unsqueeze(0)
        k_act = self.top_k_experts
        top_eff, top_idx = torch.topk(eff, k=k_act, dim=-1)  # [N, K]
        top_g = torch.gather(gates, dim=-1, index=top_idx)   # [N, K]
        amp, denom_amp, act_m = rational_c1_horizon_amp(top_g, beta=0.25)

        joint_raw = torch.cat((h_cond_2d.float(), bus_ctx_2d.float()), dim=-1)
        joint_u, joint_2e = unit_rows_with_2e_cache(joint_raw)

        u_q, a_q, b_q = self._quantize_expert_ternary()
        r_e = self.expert_scar_rank
        d_in_mos = self.cond_dim + self.bus_dim
        scale_u = 1.0 / math.sqrt(float(t_dim))
        scale_c = 1.0 / math.sqrt(float(d_in_mos * r_e))

        a_sel = a_q[top_idx]                                  # [N, K, r_e, D_in]
        u_sel = u_q[top_idx][..., :t_dim]                     # [N, K, r_e, t_dim]
        b_sel = b_q[top_idx][..., :t_dim]                     # [N, K, r_e, t_dim]
        gam_sel = gam_f[top_idx]                              # [N, K]

        dot_a = torch.einsum("ni,nkri->nkr", joint_u, a_sel)  # [N, K, r_e]
        coef = dot_a * (amp * gam_sel * scale_c).unsqueeze(-1)

        u_mos_raw = (u_sel * scale_u).permute(0, 3, 1, 2).reshape(n_tok, t_dim, k_act * r_e)
        v_mos_raw = (b_sel * coef.unsqueeze(-1)).permute(0, 3, 1, 2).reshape(n_tok, t_dim, k_act * r_e)
        u_mos, v_mos, mos_uv_cache = squash_uv_norm_2e(u_mos_raw, v_mos_raw)

        u_all = torch.cat((u_base, u_mos), dim=-1)
        v_all = torch.cat((v_base, v_mos), dim=-1)

        cache: Dict[str, object] = {
            "target_slice": t_dim,
            "raw_u": raw_u,
            "raw_2e": raw_2e,
            "x_rot": x_rot,
            "xa": xa,
            "ys": ys,
            "base_uv_cache": base_uv_cache,
            "mos_uv_cache": mos_uv_cache,
            "hc_u": hc_u,
            "hc_2e": hc_2e,
            "poles_u": poles_u,
            "cos_e": cos_e,
            "kap": kap,
            "top_idx": top_idx,
            "top_g": top_g,
            "amp": amp,
            "denom_amp": denom_amp,
            "act_m": act_m,
            "joint_u": joint_u,
            "joint_2e": joint_2e,
            "u_q": u_q,
            "a_q": a_q,
            "b_q": b_q,
            "u_sel": u_sel,
            "a_sel": a_sel,
            "b_sel": b_sel,
            "dot_a": dot_a,
            "coef": coef,
            "gam_sel": gam_sel,
        }
        return u_all, v_all, cache

    @torch.no_grad()
    def analytic_bwd(
        self,
        gu_all: torch.Tensor,
        gv_all: torch.Tensor,
        cache: Dict[str, object],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Exact closed-form adjoint wrt `(h_cond_2d, bus_ctx_2d)` and `base_e8` + `MoS` parameters."""
        r_base = self.base_rank
        r_mos = self.top_k_experts * self.expert_scar_rank
        t_dim = int(cache["target_slice"])  # type: ignore[arg-type]
        n_tok = int(gu_all.shape[0])

        gu_base_s, gv_base_s = gu_all[..., :r_base], gv_all[..., :r_base]
        gu_mos_s, gv_mos_s = gu_all[..., r_base : r_base + r_mos], gv_all[..., r_base : r_base + r_mos]

        # Pull back Branch A (base_e8)
        gu_base, gv_base = squash_uv_norm_bwd_2e(gu_base_s, gv_base_s, cache["base_uv_cache"])  # type: ignore[arg-type]
        if t_dim < self.target_dim:
            pad_z = gu_base.new_zeros((n_tok, self.target_dim - t_dim, r_base))
            gu_full = torch.cat((gu_base, pad_z), dim=1)
            gv_full = torch.cat((gv_base, pad_z), dim=1)
        else:
            gu_full, gv_full = gu_base, gv_base
        dy_e8 = torch.stack((gu_full, gv_full), dim=1).reshape(n_tok, 2 * self.target_dim * r_base)

        g_raw_u, base_e8_grads = self.base_e8.analytic_bwd(
            dy_e8,
            cache["raw_u"],  # type: ignore[arg-type]
            cache["x_rot"],  # type: ignore[arg-type]
            cache["xa"],     # type: ignore[arg-type]
            cache["ys"],     # type: ignore[arg-type]
        )
        g_raw = unit_rows_bwd_2e(g_raw_u, cache["raw_u"], cache["raw_2e"])  # type: ignore[arg-type]
        gh_from_base = g_raw[:, : self.cond_dim]
        gbc_from_base = g_raw[:, self.cond_dim : self.cond_dim + self.bus_dim]

        # Pull back Branch B (Conditional Top-K C^1 Ternary MoS)
        gu_mos, gv_mos = squash_uv_norm_bwd_2e(gu_mos_s, gv_mos_s, cache["mos_uv_cache"])  # type: ignore[arg-type]
        k_act = self.top_k_experts
        r_e = self.expert_scar_rank
        gu_k = gu_mos.reshape(n_tok, t_dim, k_act, r_e).permute(0, 2, 3, 1)  # [N, K, r_e, t_dim]
        gv_k = gv_mos.reshape(n_tok, t_dim, k_act, r_e).permute(0, 2, 3, 1)

        scale_u = 1.0 / math.sqrt(float(t_dim))
        scale_c = 1.0 / math.sqrt(float((self.cond_dim + self.bus_dim) * r_e))

        u_sel = cache["u_sel"]        # type: ignore[assignment]
        a_sel = cache["a_sel"]        # type: ignore[assignment]
        b_sel = cache["b_sel"]        # type: ignore[assignment]
        dot_a = cache["dot_a"]        # type: ignore[assignment]
        coef = cache["coef"]          # type: ignore[assignment]
        amp = cache["amp"]            # type: ignore[assignment]
        denom_amp = cache["denom_amp"]  # type: ignore[assignment]
        act_m = cache["act_m"]        # type: ignore[assignment]
        gam_sel = cache["gam_sel"]    # type: ignore[assignment]
        top_idx = cache["top_idx"]    # type: ignore[assignment]
        joint_u = cache["joint_u"]    # type: ignore[assignment]

        g_usel = gu_k * scale_u                                        # [N, K, r_e, t_dim]
        g_bsel = gv_k * coef.unsqueeze(-1)                             # [N, K, r_e, t_dim]
        g_coef = (gv_k * b_sel).sum(dim=-1)                            # [N, K, r_e]

        g_dota = g_coef * (amp * gam_sel * scale_c).unsqueeze(-1)      # [N, K, r_e]
        g_amp = ((g_coef * dot_a).sum(dim=-1)) * gam_sel * scale_c     # [N, K]
        g_gam_sel = ((g_coef * dot_a).sum(dim=-1)) * amp * scale_c     # [N, K]

        g_asel = g_dota.unsqueeze(-1) * joint_u.unsqueeze(1).unsqueeze(2)  # [N, K, r_e, D_in]
        g_joint_u = torch.einsum("nkr,nkri->ni", g_dota, a_sel)
        g_joint = unit_rows_bwd_2e(g_joint_u, joint_u, cache["joint_2e"])  # type: ignore[arg-type]
        gh_from_mos_in = g_joint[:, : self.cond_dim]
        gbc_from_mos = g_joint[:, self.cond_dim :]

        # Scatter active Top-K gradients into [E, ...] buffers
        e_cnt = self.num_experts
        g_u_q = torch.zeros_like(self.expert_u_raw.float())
        g_a_q = torch.zeros_like(self.expert_a_raw.float())
        g_b_q = torch.zeros_like(self.expert_b_raw.float())
        g_gam = torch.zeros_like(self.expert_gamma.float())

        flat_idx = top_idx.reshape(-1)
        if t_dim < self.target_dim:
            pad_e = g_usel.new_zeros((n_tok, k_act, r_e, self.target_dim - t_dim))
            g_usel_f = torch.cat((g_usel, pad_e), dim=-1)
            g_bsel_f = torch.cat((g_bsel, pad_e), dim=-1)
        else:
            g_usel_f, g_bsel_f = g_usel, g_bsel
        g_u_q.index_add_(0, flat_idx, g_usel_f.reshape(-1, r_e, self.target_dim))
        g_b_q.index_add_(0, flat_idx, g_bsel_f.reshape(-1, r_e, self.target_dim))
        g_a_q.index_add_(0, flat_idx, g_asel.reshape(-1, r_e, self.cond_dim + self.bus_dim))
        g_gam.index_add_(0, flat_idx, g_gam_sel.reshape(-1))

        # C^1 horizon amplitude & spherical cap gate pullback
        damp_dg = (0.25 / (denom_amp * denom_amp).clamp(min=1e-12)) * act_m
        g_top_g = g_amp * damp_dg  # [N, K]
        g_gates = torch.zeros((n_tok, e_cnt), dtype=torch.float32, device=gu_all.device)
        g_gates.scatter_add_(1, top_idx, g_top_g)

        cos_e = cache["cos_e"]    # type: ignore[assignment]
        kap = cache["kap"]        # type: ignore[assignment]
        poles_u = cache["poles_u"]  # type: ignore[assignment]
        hc_u = cache["hc_u"]      # type: ignore[assignment]

        delta = (cos_e - kap.unsqueeze(0)).clamp(min=0.0)
        w_b = 1.0 - kap.unsqueeze(0)
        w_c = w_b.clamp(min=0.08)
        w2 = w_c * w_c
        den = (w2 + delta * delta).clamp(min=1e-12)
        active_cap = (cos_e > kap.unsqueeze(0)).float()
        dg_dcos = (2.0 * delta * w2 / (den * den)) * active_cap
        dw_dkap = torch.where(w_b > 0.08, -1.0, 0.0)
        dg_dkap = (2.0 * delta * w_c * (-w_c - delta * dw_dkap) / (den * den)) * active_cap

        g_cos_e = g_gates * dg_dcos
        g_kap = (g_gates * dg_dkap).sum(dim=0)
        g_hc_u = torch.matmul(g_cos_e, poles_u)
        g_poles = torch.matmul(g_cos_e.T, hc_u)
        gh_from_gate = unit_rows_bwd_2e(g_hc_u, hc_u, cache["hc_2e"])  # type: ignore[arg-type]

        # C^1 rational ternary Riemannian pullback (Zero-STE)
        g_u_raw = rational_c1_ternary_riemannian_pullback(g_u_q, self.expert_u_raw.detach().float())
        g_a_raw = rational_c1_ternary_riemannian_pullback(g_a_q, self.expert_a_raw.detach().float())
        g_b_raw = rational_c1_ternary_riemannian_pullback(g_b_q, self.expert_b_raw.detach().float())

        gh_total = gh_from_base + gh_from_mos_in + gh_from_gate
        gbc_total = gbc_from_base + gbc_from_mos

        return gh_total, gbc_total, {
            "base_e8_grads": base_e8_grads,
            "g_poles": g_poles,
            "g_kap": g_kap,
            "g_u_raw": g_u_raw,
            "g_a_raw": g_a_raw,
            "g_b_raw": g_b_raw,
            "g_gam": g_gam,
        }


class LeanMoSCayleyFlow(nn.Module):
    """Symplectic reversible Cayley-Woodbury flow with conditional Top-K MoS inside the generator.

    Supports both:
      - Pair mode (`forward_pair` / `invert_and_local_credit`) for `(h_form, h_world)` engine coupling
      - Single-tensor 2D/3D mode (`forward(x)` / `invert(y)`) via exact channel-split symplectic pairing
    """

    def __init__(
        self,
        dim: int = 64,
        d_world: Optional[int] = None,
        d_bus: Optional[int] = None,
        base_rank: int = 4,
        num_experts: int = 4,
        top_k_experts: int = 1,
        expert_scar_rank: int = 4,
        e8_scar_rank: int = 4,
        dt: float = 0.5,
        num_steps: int = 2,
        phase_seed_offset: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if dim < 2 or dim % 2 != 0:
            raise ValueError(f"dim must be even and >= 2, got {dim}")
        dev = torch.device(device)
        self.d_form: int = int(dim)
        self.d_world: int = int(d_world) if d_world is not None else int(dim)
        self.d_bus: int = int(d_bus) if d_bus is not None else int(dim)
        self.dt: float = float(dt)
        self.num_steps: int = max(1, int(num_steps))

        self.gen_form = LeanConditionalMoSGenerator(
            cond_dim=self.d_world,
            target_dim=self.d_form,
            bus_dim=self.d_bus,
            base_rank=base_rank,
            num_experts=num_experts,
            top_k_experts=top_k_experts,
            expert_scar_rank=expert_scar_rank,
            e8_scar_rank=e8_scar_rank,
            phase_seed=503 + int(phase_seed_offset),
            device=dev,
        )
        self.gen_world = LeanConditionalMoSGenerator(
            cond_dim=self.d_form,
            target_dim=self.d_world,
            bus_dim=self.d_bus,
            base_rank=base_rank,
            num_experts=num_experts,
            top_k_experts=top_k_experts,
            expert_scar_rank=expert_scar_rank,
            e8_scar_rank=e8_scar_rank,
            phase_seed=617 + int(phase_seed_offset),
            device=dev,
        )
        self.total_rank: int = self.gen_form.total_rank
        self.register_buffer("eye_2r", torch.eye(2 * self.total_rank, dtype=torch.float32, device=dev))

    @torch.no_grad()
    def forward_pair(
        self,
        hf: torch.Tensor,
        hw: torch.Tensor,
        bus_ctx: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward symplectic integration on `(hf, hw)` preserving exact unit-sphere norms."""
        if hf.numel() == 0:
            return hf.clone(), hw.clone()
        orig_dt = hf.dtype
        lead = hf.shape[:-1]
        n_tok = int(hf.numel() // self.d_form)
        hf_cur = hf.float().reshape(n_tok, self.d_form)
        hw_cur = hw.float().reshape(n_tok, self.d_world)
        bc_2d = (
            bus_ctx.float().reshape(n_tok, self.d_bus)
            if bus_ctx is not None
            else hf_cur.new_zeros((n_tok, self.d_bus))
        )

        n_st = self.num_steps if num_steps is None else max(1, int(num_steps))
        dt_sub = self.dt / float(n_st)
        sm_flat = (
            (step_mask.reshape(1, 1).expand(n_tok, 1) if step_mask.numel() == 1 else step_mask.reshape(n_tok, -1))
            if step_mask is not None
            else None
        )

        for k in range(n_st):
            tau_k = (float(k) + 0.5) / float(n_st)
            act_k = (sm_flat[:, min(k, sm_flat.shape[1] - 1)] > 0) if sm_flat is not None else None

            uf, vf, _ = self.gen_form.forward_cached(hw_cur, bc_2d, tau_k)
            hf_cur = cayley_woodbury_step(hf_cur, uf, vf, dt_sub, step_mask=act_k)

            uw, vw, _ = self.gen_world.forward_cached(hf_cur, bc_2d, tau_k)
            hw_cur = cayley_woodbury_step(hw_cur, uw, vw, dt_sub, step_mask=act_k)

        return hf_cur.reshape(*lead, self.d_form).to(orig_dt), hw_cur.reshape(*lead, self.d_world).to(orig_dt)

    @torch.no_grad()
    def invert_and_local_credit(
        self,
        hf_cur: torch.Tensor,
        hw_cur: torch.Tensor,
        ghf: torch.Tensor,
        ghw: torch.Tensor,
        bus_ctx: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> Dict[str, object]:
        """Exact O(1)-activation Symplectic reversal + analytical adjoint wrt inputs & generator factors."""
        lead = hf_cur.shape[:-1]
        n_tok = int(hf_cur.numel() // self.d_form)
        if n_tok == 0:
            return {
                "hf_in": hf_cur.clone(),
                "hw_in": hw_cur.clone(),
                "ghf_in": ghf.clone(),
                "ghw_in": ghw.clone(),
                "grad_bus": hf_cur.new_zeros((*lead, self.d_bus)),
                "gen_form_grads": None,
                "gen_world_grads": None,
            }

        hf_c = hf_cur.float().reshape(n_tok, self.d_form)
        hw_c = hw_cur.float().reshape(n_tok, self.d_world)
        ghf_c = ghf.float().reshape(n_tok, self.d_form)
        ghw_c = ghw.float().reshape(n_tok, self.d_world)
        bc_2d = (
            bus_ctx.float().reshape(n_tok, self.d_bus)
            if bus_ctx is not None
            else hf_c.new_zeros((n_tok, self.d_bus))
        )
        g_bc = torch.zeros_like(bc_2d)

        n_st = self.num_steps if num_steps is None else max(1, int(num_steps))
        dt_sub = self.dt / float(n_st)
        sm_flat = (
            (step_mask.reshape(1, 1).expand(n_tok, 1) if step_mask.numel() == 1 else step_mask.reshape(n_tok, -1))
            if step_mask is not None
            else None
        )
        eye_2r = self.eye_2r.float()

        acc_w: Optional[Dict[str, object]] = None
        acc_f: Optional[Dict[str, object]] = None

        def _accum_gen_grads(
            dst: Optional[Dict[str, object]], src: Dict[str, object]
        ) -> Dict[str, object]:
            if dst is None:
                return src
            for key in ("g_poles", "g_kap", "g_u_raw", "g_a_raw", "g_b_raw", "g_gam"):
                dst[key] = dst[key] + src[key]  # type: ignore[operator]
            de8 = dst["base_e8_grads"]  # type: ignore[assignment]
            se8 = src["base_e8_grads"]  # type: ignore[assignment]
            for ek in ("grad_w_rot", "grad_tau", "grad_a_t", "grad_b_t", "grad_gamma"):
                if de8[ek] is not None and se8[ek] is not None:  # type: ignore[index]
                    de8[ek] = de8[ek] + se8[ek]  # type: ignore[index]
            return dst

        for k in range(n_st - 1, -1, -1):
            tau_k = (float(k) + 0.5) / float(n_st)
            act_k = (sm_flat[:, min(k, sm_flat.shape[1] - 1)] > 0).float() if sm_flat is not None else None
            dt_k: Union[float, torch.Tensor] = (act_k * dt_sub) if act_k is not None else dt_sub

            uw, vw, cache_w = self.gen_world.forward_cached(hf_c, bc_2d, tau_k)
            hw_prev, ghw_prev, gu_w, gv_w = invert_and_cayley_adjoint_halfstep(
                hw_c, uw, vw, dt_k, ghw_c, eye_2r
            )
            ghf_from_w, gbc_w, g_world_k = self.gen_world.analytic_bwd(gu_w, gv_w, cache_w)
            ghf_mid = ghf_c + ghf_from_w
            g_bc = g_bc + gbc_w
            acc_w = _accum_gen_grads(acc_w, g_world_k)

            uf, vf, cache_f = self.gen_form.forward_cached(hw_prev, bc_2d, tau_k)
            hf_prev, ghf_prev, gu_f, gv_f = invert_and_cayley_adjoint_halfstep(
                hf_c, uf, vf, dt_k, ghf_mid, eye_2r
            )
            ghw_from_f, gbc_f, g_form_k = self.gen_form.analytic_bwd(gu_f, gv_f, cache_f)
            ghw_c = ghw_prev + ghw_from_f
            hf_c = hf_prev
            hw_c = hw_prev
            ghf_c = ghf_prev
            g_bc = g_bc + gbc_f
            acc_f = _accum_gen_grads(acc_f, g_form_k)

        return {
            "hf_in": hf_c.reshape(*lead, self.d_form).to(hf_cur.dtype),
            "hw_in": hw_c.reshape(*lead, self.d_world).to(hw_cur.dtype),
            "ghf_in": ghf_c.reshape(*lead, self.d_form).to(ghf.dtype),
            "ghw_in": ghw_c.reshape(*lead, self.d_world).to(ghw.dtype),
            "grad_bus": g_bc.reshape(*lead, self.d_bus).to(hf_cur.dtype),
            "gen_form_grads": acc_f,
            "gen_world_grads": acc_w,
        }

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        bus_ctx: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-tensor reversible 2D/3D forward via exact channel-split symplectic pairing."""
        if x.numel() == 0:
            return x.clone()
        orig_dt = x.dtype
        lead = x.shape[:-1]
        half = self.d_form // 2
        n_tok = int(x.numel() // self.d_form)
        xf = x.float().reshape(n_tok, self.d_form)
        xa = xf[:, :half]
        xb = xf[:, half:]
        bc_2d = (
            bus_ctx.float().reshape(n_tok, self.d_bus)
            if bus_ctx is not None
            else xf.new_zeros((n_tok, self.d_bus))
        )
        dt_sub = self.dt / float(self.num_steps)
        pad_b = self.d_world - half
        pad_a = self.d_form - half
        sm_flat = (
            (step_mask.reshape(1, 1).expand(n_tok, 1) if step_mask.numel() == 1 else step_mask.reshape(n_tok, -1))
            if step_mask is not None
            else None
        )

        for k in range(self.num_steps):
            tau_k = (float(k) + 0.5) / float(self.num_steps)
            act_k = (sm_flat[:, min(k, sm_flat.shape[1] - 1)] > 0) if sm_flat is not None else None
            cond_b = torch.cat((xb, xb.new_zeros((n_tok, pad_b))), dim=-1) if pad_b > 0 else xb
            ua, va, _ = self.gen_form.forward_cached(cond_b, bc_2d, tau_k, target_slice=half)
            xa = cayley_woodbury_step(xa, ua, va, dt_sub, step_mask=act_k)

            cond_a = torch.cat((xa, xa.new_zeros((n_tok, pad_a))), dim=-1) if pad_a > 0 else xa
            ub, vb, _ = self.gen_world.forward_cached(cond_a, bc_2d, tau_k, target_slice=half)
            xb = cayley_woodbury_step(xb, ub, vb, dt_sub, step_mask=act_k)

        return torch.cat((xa, xb), dim=-1).reshape(*lead, self.d_form).to(orig_dt)

    @torch.no_grad()
    def invert(
        self,
        y: torch.Tensor,
        bus_ctx: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact closed-form 1x `-dt` inverse of `forward(x)` (`< 1e-5` error)."""
        if y.numel() == 0:
            return y.clone()
        orig_dt = y.dtype
        lead = y.shape[:-1]
        half = self.d_form // 2
        n_tok = int(y.numel() // self.d_form)
        yf = y.float().reshape(n_tok, self.d_form)
        xa = yf[:, :half]
        xb = yf[:, half:]
        bc_2d = (
            bus_ctx.float().reshape(n_tok, self.d_bus)
            if bus_ctx is not None
            else yf.new_zeros((n_tok, self.d_bus))
        )
        dt_sub = self.dt / float(self.num_steps)
        pad_b = self.d_world - half
        pad_a = self.d_form - half
        sm_flat = (
            (step_mask.reshape(1, 1).expand(n_tok, 1) if step_mask.numel() == 1 else step_mask.reshape(n_tok, -1))
            if step_mask is not None
            else None
        )

        for k in range(self.num_steps - 1, -1, -1):
            tau_k = (float(k) + 0.5) / float(self.num_steps)
            act_k = (sm_flat[:, min(k, sm_flat.shape[1] - 1)] > 0) if sm_flat is not None else None
            cond_a = torch.cat((xa, xa.new_zeros((n_tok, pad_a))), dim=-1) if pad_a > 0 else xa
            ub, vb, _ = self.gen_world.forward_cached(cond_a, bc_2d, tau_k, target_slice=half)
            xb = cayley_woodbury_step(xb, ub, vb, -dt_sub, step_mask=act_k)

            cond_b = torch.cat((xb, xb.new_zeros((n_tok, pad_b))), dim=-1) if pad_b > 0 else xb
            ua, va, _ = self.gen_form.forward_cached(cond_b, bc_2d, tau_k, target_slice=half)
            xa = cayley_woodbury_step(xa, ua, va, -dt_sub, step_mask=act_k)

        return torch.cat((xa, xb), dim=-1).reshape(*lead, self.d_form).to(orig_dt)

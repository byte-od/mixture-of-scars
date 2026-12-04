"""Strictly O(1)-in-T SCache associative memory bus with Chunkwise WY scan and Reverse WY adjoint."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from scar_field.metal_kernels import msl_block_unit_tril_inv
from scar_lean.harmonic import (
    LeanE8TernaryLinear,
    pow2_row_scales_2e,
    project_rows_to_unit_sphere,
    scale_by_pow2_2step,
    unit_rows_bwd_2e,
    unit_rows_with_2e_cache,
)

Cache2E = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class LeanSCacheState:
    """Strictly O(1)-space SCache state (delta_bytes == 0 across sequence length T)."""

    w_fast: torch.Tensor        # [B, G, d_sub, d_key] float32
    k_prev: torch.Tensor        # [B, d_key] float32
    has_prev_key: torch.Tensor  # [B] bool
    proper_time: torch.Tensor   # [B] float32
    recent_bytes: torch.Tensor  # [B, recent_buf_cap] uint8
    recent_len: torch.Tensor    # [B] int64

    @property
    def total_state_bytes(self) -> int:
        """Exact physical byte footprint on device (computed purely from metadata, 0 host syncs)."""
        return (
            int(self.w_fast.numel()) * int(self.w_fast.element_size())
            + int(self.k_prev.numel()) * int(self.k_prev.element_size())
            + int(self.has_prev_key.numel()) * int(self.has_prev_key.element_size())
            + int(self.proper_time.numel()) * int(self.proper_time.element_size())
            + int(self.recent_bytes.numel()) * int(self.recent_bytes.element_size())
            + int(self.recent_len.numel()) * int(self.recent_len.element_size())
        )


@torch.no_grad()
def c1_spherical_cap_resonance(cos_sim: torch.Tensor, kappa: float | torch.Tensor) -> torch.Tensor:
    """C^1 rational spherical-cap activation returning exact 0.0 for cos_sim <= kappa."""
    delta = (cos_sim - kappa).clamp(min=0.0)
    w = 1.0 - kappa
    if isinstance(w, torch.Tensor):
        w = w.clamp(min=0.08)
    else:
        w = max(0.08, w)
    w2 = w * w
    d2 = delta * delta
    return torch.where(cos_sim > kappa, d2 / (w2 + d2).clamp(min=1e-30), torch.zeros_like(cos_sim))


@torch.no_grad()
def unit_tril_inv_pow2(l_strict: torch.Tensor) -> torch.Tensor:
    """Exact (I + l_strict)^{-1} for strictly lower-triangular l_strict (n <= 64, 0 torch.linalg calls)."""
    n = int(l_strict.shape[-1])
    if n == 0 or l_strict.numel() == 0:
        return l_strict.clone()
    if n == 1:
        return torch.ones_like(l_strict)
    if l_strict.device.type == "mps":
        return msl_block_unit_tril_inv(l_strict)
    elif l_strict.device.type == "cuda":
        return msl_block_unit_tril_inv(l_strict)
    else:
        eye_n = torch.eye(n, dtype=l_strict.dtype, device=l_strict.device)
        t = eye_n.expand_as(l_strict).clone()
        p = -l_strict
        steps = int(math.ceil(math.log2(float(max(2, n)))))
        for _ in range(steps):
            t = t + torch.matmul(p, t)
            p = torch.matmul(p, p)
        return t


@torch.no_grad()
def zero_preserving_saturate_2e(
    b_raw: torch.Tensor,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-preserving 2^E-safe saturation `b_raw / sqrt(1 + ||b_raw||^2)`."""
    if b_raw.numel() == 0:
        return b_raw.clone(), (b_raw, torch.ones_like(b_raw[..., :1]), torch.zeros_like(b_raw[..., :1]))
    xf = b_raw.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    is_zero = amax <= 0.0
    ref_max = torch.maximum(amax, amax.new_full(amax.shape, 1.0))
    s1, s2, _ = pow2_row_scales_2e(ref_max)
    need_hi = ref_max > 1e15

    xf_std = torch.where(need_hi, torch.zeros_like(xf), xf)
    r_std = torch.sqrt((xf_std * xf_std).sum(dim=-1, keepdim=True) + 1.0)
    inv_r_std = 1.0 / r_std
    b_std = xf_std * inv_r_std

    xs = (xf * s1) * s2
    tau_s = (1.0 * s1) * s2
    r_s = torch.sqrt((xs * xs).sum(dim=-1, keepdim=True) + tau_s * tau_s).clamp(min=1e-12)
    b_hi = xs / r_s
    inv_r_hi = ((1.0 / r_s) * s1) * s2

    b_out = torch.where(is_zero, torch.zeros_like(xf), torch.where(need_hi, b_hi, b_std)).clamp(-1.0, 1.0)
    inv_r = torch.where(need_hi, inv_r_hi, inv_r_std)
    return b_out.to(b_raw.dtype), (b_out, inv_r, is_zero)


@torch.no_grad()
def zero_preserving_saturate_bwd_2e(
    g_bus: torch.Tensor,
    sat_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Exact pullback of `y = x / sqrt(1 + ||x||^2)`: `dy/dx = (I - y y^T) / r`."""
    b_out, inv_r, is_zero = sat_cache
    gf = g_bus.float()
    dot_gb = (gf * b_out).sum(dim=-1, keepdim=True)
    g_raw = (gf - dot_gb * b_out) * inv_r
    g_raw = torch.where(is_zero, gf, g_raw)
    return g_raw.to(g_bus.dtype)


@torch.no_grad()
def apply_relativistic_proper_time_phase(
    h_form: torch.Tensor,
    prop_t: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Optional planar SO(2) proper-time rotation on `h_form` (OFF by default per M1 D1)."""
    if h_form.numel() == 0:
        return h_form.clone()
    d = int(h_form.shape[-1])
    half = d // 2
    angles = prop_t.unsqueeze(-1).float() * inv_freq.reshape(1, 1, half).float()
    c = torch.cos(angles)
    s = torch.sin(angles)
    hf = h_form.float()
    x0 = hf[..., :half]
    x1 = hf[..., half:]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.cat((y0, y1), dim=-1).to(h_form.dtype)


@torch.no_grad()
def chunkwise_wy_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    w0: Optional[torch.Tensor] = None,
    chunk_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parallel Chunkwise WY Widrow-Hoff scan for fixed-size `W_fast [B, G, d_sub, d_key]` (float32)."""
    bsz, seq_len, d_k = k.shape
    _, _, num_g, d_sub = v.shape
    dev = k.device
    w_cur = torch.zeros(bsz, num_g, d_sub, d_k, dtype=torch.float32, device=dev) if w0 is None else w0.float().clone()
    if seq_len == 0:
        return torch.zeros(bsz, 0, num_g, d_sub, dtype=torch.float32, device=dev), w_cur

    qf = q.float()
    kf = k.float()
    vf = v.float()
    bf = beta.float()
    eff_c = min(64, max(1, int(chunk_size)))
    outputs: List[torch.Tensor] = []

    for start in range(0, seq_len, eff_c):
        end = min(seq_len, start + eff_c)
        clen = end - start
        qc = qf[:, start:end, :]
        kc = kf[:, start:end, :]
        vc_g = vf[:, start:end, :, :].permute(0, 2, 1, 3)
        bc_g = bf[:, start:end, :].permute(0, 2, 1)

        tril_strict = torch.tril(torch.ones(clen, clen, dtype=torch.bool, device=dev), diagonal=-1)
        kk_lower = torch.where(tril_strict, torch.matmul(kc, kc.transpose(-2, -1)), 0.0)
        qk_lower = torch.where(tril_strict, torch.matmul(qc, kc.transpose(-2, -1)), 0.0)

        l_mat = bc_g.unsqueeze(-1) * kk_lower.unsqueeze(1)
        kw0 = torch.matmul(kc.unsqueeze(1), w_cur.transpose(-2, -1))
        rhs = bc_g.unsqueeze(-1) * (vc_g - kw0)
        m_inv = unit_tril_inv_pow2(l_mat)
        u_g = torch.matmul(m_inv, rhs)

        qw0 = torch.matmul(qc.unsqueeze(1), w_cur.transpose(-2, -1))
        o_g = qw0 + torch.matmul(qk_lower.unsqueeze(1), u_g)
        outputs.append(o_g.permute(0, 2, 1, 3))
        w_cur = w_cur + torch.matmul(u_g.transpose(-2, -1), kc.unsqueeze(1))

    readout = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
    return readout, w_cur


@torch.no_grad()
def _slice_2e_cache(c: Cache2E, s0: int, s1: int, t0: int, t1: int) -> Cache2E:
    return (c[0][s0:s1, t0:t1], c[1][s0:s1, t0:t1], c[2][s0:s1, t0:t1], c[3][s0:s1, t0:t1])


@torch.no_grad()
def reverse_chunkwise_wy_adjoint(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    k_raw: torch.Tensor,
    v_unit: torch.Tensor,
    raw_g: torch.Tensor,
    shock_open: torch.Tensor,
    beta: torch.Tensor,
    g_kal_g: torch.Tensor,
    dy_qkv: torch.Tensor,
    w0_init: Optional[torch.Tensor] = None,
    wy_chunk_size: int = 16,
    q_2e: Optional[Cache2E] = None,
    k_2e: Optional[Cache2E] = None,
    kmix_2e: Optional[Cache2E] = None,
    v_2e: Optional[Cache2E] = None,
    k_bind: Optional[torch.Tensor] = None,
    beta_bind: Optional[torch.Tensor] = None,
    has_prev_key: Optional[torch.Tensor] = None,
) -> None:
    """Exact 2-level sqrt(N_chunks)-checkpointed Reverse Chunkwise WY Adjoint written into `dy_qkv`."""
    bt, seq_len, dk = q.shape
    g_cnt = int(g_kal_g.shape[2])
    d_sub = int(g_kal_g.shape[3])
    db = g_cnt * d_sub
    if seq_len == 0 or bt == 0 or db == 0:
        return
    dev = q.device
    v_g = v_unit.reshape(bt, seq_len, g_cnt, d_sub)

    if k_bind is None or beta_bind is None:
        k_zero = torch.zeros(bt, dk, dtype=torch.float32, device=dev)
        b_zero = torch.zeros(bt, g_cnt, dtype=torch.float32, device=dev)
        if seq_len > 1:
            k_eff = torch.cat((k_zero.unsqueeze(1), k_ctx[:, :-1, :]), dim=1)
            b_eff = torch.cat((b_zero.unsqueeze(1), beta[:, 1:, :]), dim=1)
        else:
            k_eff = k_zero.unsqueeze(1)
            b_eff = b_zero.unsqueeze(1)
        prev_mask = torch.zeros(bt, dtype=torch.bool, device=dev)
    else:
        k_eff = k_bind
        b_eff = beta_bind
        prev_mask = (
            has_prev_key
            if has_prev_key is not None
            else torch.zeros(bt, dtype=torch.bool, device=dev)
        )

    n_rev_steps = seq_len
    eff_c = min(64, max(1, int(wy_chunk_size)))
    while eff_c > 1 and (4 * max(g_cnt, 1) * eff_c * eff_c > 2_097_152 or 4 * eff_c * max(dk, db) > 4_194_304):
        eff_c //= 2

    n_chunks = (n_rev_steps + eff_c - 1) // eff_c
    super_cnt = max(1, math.isqrt(n_chunks))
    chunks_per_super = (n_chunks + super_cnt - 1) // super_cnt

    def _chunk_fwd(
        w_in: torch.Tensor,
        kf_c: torch.Tensor,
        vf_g: torch.Tensor,
        bf_g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kk_lower = torch.tril(torch.bmm(kf_c, kf_c.transpose(-2, -1)), diagonal=-1)
        kw0 = torch.matmul(kf_c.unsqueeze(1), w_in.transpose(-2, -1))
        l_fwd = bf_g.unsqueeze(-1) * kk_lower.unsqueeze(1)
        m_inv = unit_tril_inv_pow2(l_fwd)
        u_fwd = torch.matmul(m_inv, bf_g.unsqueeze(-1) * (vf_g - kw0))
        e_fwd = vf_g - kw0 - torch.matmul(kk_lower.unsqueeze(1), u_fwd)
        w_next = w_in + torch.matmul(u_fwd.transpose(-2, -1), kf_c.unsqueeze(1))
        return u_fwd, e_fwd, w_next

    w_cur = torch.zeros(bt, g_cnt, d_sub, dk, dtype=torch.float32, device=dev) if w0_init is None else w0_init.float().clone()
    super_ckpts: List[torch.Tensor] = []
    for c_idx in range(n_chunks):
        if c_idx % chunks_per_super == 0:
            super_ckpts.append(w_cur.clone())
        start = c_idx * eff_c
        end = min(n_rev_steps, start + eff_c)
        kf_c = k_eff[:, start:end]
        vf_g = v_g[:, start:end].permute(0, 2, 1, 3)
        bf_g = b_eff[:, start:end].permute(0, 2, 1)
        _, _, w_cur = _chunk_fwd(w_cur, kf_c, vf_g, bf_g)
    del w_cur

    m_adj = torch.zeros(bt, g_cnt, d_sub, dk, dtype=torch.float32, device=dev)
    for sc_idx in range(len(super_ckpts) - 1, -1, -1):
        w_sc = super_ckpts.pop()
        c_start = sc_idx * chunks_per_super
        c_end = min(n_chunks, c_start + chunks_per_super)
        local_w_ckpts: List[torch.Tensor] = []
        w_tmp = w_sc
        for c_idx in range(c_start, c_end):
            local_w_ckpts.append(w_tmp)
            start = c_idx * eff_c
            end = min(n_rev_steps, start + eff_c)
            if c_idx + 1 < c_end:
                kf_c = k_eff[:, start:end]
                vf_g = v_g[:, start:end].permute(0, 2, 1, 3)
                bf_g = b_eff[:, start:end].permute(0, 2, 1)
                _, _, w_tmp = _chunk_fwd(w_tmp, kf_c, vf_g, bf_g)
        del w_tmp

        for c_idx in range(c_end - 1, c_start - 1, -1):
            w0_chk = local_w_ckpts.pop()
            start = c_idx * eff_c
            end = min(n_rev_steps, start + eff_c)
            clen = end - start

            qf_c = q[:, start:end]
            kf_c = k_eff[:, start:end]
            vf_g = v_g[:, start:end].permute(0, 2, 1, 3)
            bf_g = b_eff[:, start:end].permute(0, 2, 1)
            gf_g = g_kal_g[:, start:end].permute(0, 2, 1, 3)

            u_fwd, e_fwd, _ = _chunk_fwd(w0_chk, kf_c, vf_g, bf_g)

            g_rev = gf_g.flip(2)
            q_rev = qf_c.flip(1)
            k_rev = kf_c.flip(1)
            b_rev = bf_g.flip(2)
            kq_lower_rev = torch.tril(torch.bmm(k_rev, q_rev.transpose(-2, -1)), diagonal=-1)
            kk_lower_rev = torch.tril(torch.bmm(k_rev, k_rev.transpose(-2, -1)), diagonal=-1)
            k_min = torch.matmul(k_rev.unsqueeze(1), m_adj.transpose(-2, -1))
            p_rev = k_min + torch.matmul(kq_lower_rev.unsqueeze(1), g_rev)
            l_rev = b_rev.unsqueeze(-1) * kk_lower_rev.unsqueeze(1)
            m_rev_inv = unit_tril_inv_pow2(l_rev)
            u_bwd_rev = torch.matmul(m_rev_inv, b_rev.unsqueeze(-1) * p_rev)
            p_fwd = (p_rev - torch.matmul(kk_lower_rev.unsqueeze(1), u_bwd_rev)).flip(2)
            u_bwd = u_bwd_rev.flip(2)

            dv_c = u_bwd
            db_c = (p_fwd * e_fwd).sum(dim=-1)

            w0_flat = w0_chk.reshape(bt, db, dk)
            m_in_flat = m_adj.reshape(bt, db, dk)
            gf_flat = gf_g.permute(0, 2, 1, 3).reshape(bt, clen, db)
            u_fwd_flat = u_fwd.permute(0, 2, 1, 3).reshape(bt, clen, db)
            u_bwd_flat = u_bwd.permute(0, 2, 1, 3).reshape(bt, clen, db)

            dq_c = torch.bmm(gf_flat, w0_flat) + torch.bmm(
                torch.tril(torch.bmm(gf_flat, u_fwd_flat.transpose(-2, -1)), diagonal=-1), kf_c
            )
            ub_uf = torch.bmm(u_bwd_flat, u_fwd_flat.transpose(-2, -1))
            uf_ub = ub_uf.transpose(-2, -1)
            dk_c = (
                torch.bmm(u_fwd_flat, m_in_flat)
                - torch.bmm(u_bwd_flat, w0_flat)
                + torch.bmm(torch.triu(torch.bmm(u_fwd_flat, gf_flat.transpose(-2, -1)), diagonal=1), qf_c)
                - torch.bmm(torch.triu(uf_ub, diagonal=1) + torch.tril(ub_uf, diagonal=-1), kf_c)
            )

            m_adj = (
                m_adj
                + torch.matmul(gf_g.transpose(-2, -1), qf_c.unsqueeze(1))
                - torch.matmul(u_bwd.transpose(-2, -1), kf_c.unsqueeze(1))
            )

            dv_seq = dv_c.permute(0, 2, 1, 3).reshape(bt, clen, db)
            v_seq = v_unit[:, start:end]
            if v_2e is not None:
                dv_tan = unit_rows_bwd_2e(dv_seq, v_seq, _slice_2e_cache(v_2e, 0, bt, start, end))
            else:
                dv_tan = dv_seq - (dv_seq * v_seq).sum(dim=-1, keepdim=True) * v_seq
            dy_qkv[:, start:end, 2 * dk : 2 * dk + db].add_(dv_tan)

            d_beta_seq = db_c.permute(0, 2, 1)
            if start == 0:
                d_beta_seq = d_beta_seq.clone()
                d_beta_seq[:, 0, :] = d_beta_seq[:, 0, :] * prev_mask.float().unsqueeze(-1)
            b_seq = b_eff[:, start:end]
            active_b = ((b_seq > 0.0) & (b_seq < 0.98)).float()
            d_cg = d_beta_seq * shock_open[:, start:end] * active_b
            rg_seq = raw_g[:, start:end]
            dy_qkv[:, start:end, 2 * dk + db :].add_(
                d_cg * 0.35 * torch.pow(1.0 + rg_seq * rg_seq, -1.5)
            )

            if q_2e is not None:
                dq_tan = unit_rows_bwd_2e(dq_c, qf_c, _slice_2e_cache(q_2e, 0, bt, start, end))
            else:
                dq_tan = dq_c - (dq_c * qf_c).sum(dim=-1, keepdim=True) * qf_c
            dy_qkv[:, start:end, :dk].add_(dq_tan)

            k_off = 1 if start == 0 else 0
            if clen > k_off:
                dst_s = start + k_off - 1
                dst_e = end - 1
                dk_ctx = dk_c[:, k_off:]
                kf_ctx_seq = k_ctx[:, dst_s:dst_e]
                q_kseq = q[:, dst_s:dst_e]
                kr_seq = k_raw[:, dst_s:dst_e]
                if kmix_2e is not None:
                    dk_mix = unit_rows_bwd_2e(dk_ctx, kf_ctx_seq, _slice_2e_cache(kmix_2e, 0, bt, dst_s, dst_e))
                else:
                    dk_mix = dk_ctx - (dk_ctx * kf_ctx_seq).sum(dim=-1, keepdim=True) * kf_ctx_seq
                if q_2e is not None:
                    dq_from_k = unit_rows_bwd_2e(0.65 * dk_mix, q_kseq, _slice_2e_cache(q_2e, 0, bt, dst_s, dst_e))
                else:
                    dq_from_k = 0.65 * (dk_mix - (dk_mix * q_kseq).sum(dim=-1, keepdim=True) * q_kseq)
                dy_qkv[:, dst_s:dst_e, :dk].add_(dq_from_k)
                if k_2e is not None:
                    dk_raw_tan = unit_rows_bwd_2e(0.35 * dk_mix, kr_seq, _slice_2e_cache(k_2e, 0, bt, dst_s, dst_e))
                else:
                    dk_raw_tan = 0.35 * (dk_mix - (dk_mix * kr_seq).sum(dim=-1, keepdim=True) * kr_seq)
                dy_qkv[:, dst_s:dst_e, dk : 2 * dk].add_(dk_raw_tan)


class LeanSCacheBus(nn.Module):
    """Unified O(1) SCache associative bus (Chunkwise WY + zero-preserving saturation + 0 recompute)."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        d_bus: int,
        d_key: int,
        num_heads: int = 4,
        wy_chunk_size: int = 16,
        e8_scar_rank: int = 4,
        shock_write_theta: float = 0.14,
        enable_proper_time_phase: bool = False,
        proper_time_theta_base: float = 1000.0,
        recent_buf_cap: int = 16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.d_form: int = int(d_form)
        self.d_world: int = int(d_world)
        self.d_bus: int = int(d_bus)
        self.d_key: int = int(d_key)
        self.num_heads: int = int(num_heads)
        self.d_sub: int = self.d_bus // self.num_heads
        self.wy_chunk_size: int = int(wy_chunk_size)
        self.shock_write_theta: float = float(shock_write_theta)
        self.enable_proper_time_phase: bool = bool(enable_proper_time_phase)
        self.recent_buf_cap: int = int(recent_buf_cap)

        qkv_out = 2 * self.d_key + self.d_bus + self.num_heads
        self.qkv_e8 = LeanE8TernaryLinear(
            in_features=self.d_form + self.d_world,
            out_features=qkv_out,
            scar_rank=int(e8_scar_rank),
            phase_seed=313,
            init_tau=1.0,
            init_gamma=0.25,
            device=dev,
        )

        half_f = self.d_form // 2
        idx_f = torch.arange(half_f, device=dev, dtype=torch.float32)
        inv_freq = torch.pow(float(proper_time_theta_base), -idx_f / float(max(1, half_f)))
        self.register_buffer("inv_freq", inv_freq)

    @torch.no_grad()
    def init_state(
        self, batch_size: int = 1, device: Optional[torch.device | str] = None
    ) -> LeanSCacheState:
        dev = torch.device(device) if device is not None else self.inv_freq.device
        bsz = max(0, int(batch_size))
        return LeanSCacheState(
            w_fast=torch.zeros(bsz, self.num_heads, self.d_sub, self.d_key, dtype=torch.float32, device=dev),
            k_prev=torch.zeros(bsz, self.d_key, dtype=torch.float32, device=dev),
            has_prev_key=torch.zeros(bsz, dtype=torch.bool, device=dev),
            proper_time=torch.zeros(bsz, dtype=torch.float32, device=dev),
            recent_bytes=torch.zeros(bsz, self.recent_buf_cap, dtype=torch.uint8, device=dev),
            recent_len=torch.zeros(bsz, dtype=torch.int64, device=dev),
        )

    @torch.no_grad()
    def forward_sequence(
        self,
        hf: torch.Tensor,
        hw: torch.Tensor,
        surprise: torch.Tensor,
        state: Optional[LeanSCacheState] = None,
        cache_for_bwd: bool = False,
    ) -> Tuple[torch.Tensor, LeanSCacheState, torch.Tensor, Optional[Dict[str, object]]]:
        """Runs O(1) SCache forward scan returning `(bus_ctx, new_state, prop_t, bwd_cache)`."""
        bsz, seq_len, _ = hf.shape
        dev = hf.device
        st = self.init_state(bsz, dev) if state is None else state
        if seq_len == 0 or bsz == 0:
            new_st = LeanSCacheState(
                w_fast=st.w_fast.float().clone(),
                k_prev=st.k_prev.float().clone(),
                has_prev_key=st.has_prev_key.clone(),
                proper_time=st.proper_time.float().clone(),
                recent_bytes=st.recent_bytes.clone(),
                recent_len=st.recent_len.clone(),
            )
            return hf.new_zeros((bsz, seq_len, self.d_bus)), new_st, hf.new_zeros((bsz, seq_len)), None

        ds = 0.02 + 0.98 * surprise.float().clamp(0.0, 1.0)
        prop_t = st.proper_time.float().unsqueeze(-1) + torch.cumsum(ds, dim=-1)

        joint_raw = torch.cat((hf.float(), hw.float()), dim=-1)
        joint_u, joint_2e = unit_rows_with_2e_cache(joint_raw)
        joint_2d = joint_u.reshape(bsz * seq_len, self.d_form + self.d_world)
        proj_2d, x_rot, xa, ys = self.qkv_e8.forward_cached(joint_2d)
        dk = self.d_key
        db = self.d_bus
        g_cnt = self.num_heads
        proj = proj_2d.float().reshape(bsz, seq_len, 2 * dk + db + g_cnt)

        q, q_2e = unit_rows_with_2e_cache(proj[..., :dk])
        k_raw, k_2e = unit_rows_with_2e_cache(proj[..., dk : 2 * dk])
        k_ctx, kmix_2e = unit_rows_with_2e_cache(0.65 * q + 0.35 * k_raw)
        v_unit, v_2e = unit_rows_with_2e_cache(proj[..., 2 * dk : 2 * dk + db])
        v = v_unit.reshape(bsz, seq_len, g_cnt, self.d_sub)

        raw_g = proj[..., 2 * dk + db :]
        chan_gate = 0.65 + 0.35 * (raw_g * torch.rsqrt(1.0 + raw_g * raw_g))
        shock_open = (2.0 * c1_spherical_cap_resonance(surprise.float().unsqueeze(-1), self.shock_write_theta)).clamp(
            0.0, 1.0
        )
        beta = (shock_open * chan_gate).clamp(0.0, 0.98)

        k_first = torch.where(st.has_prev_key.unsqueeze(-1), st.k_prev.float(), torch.zeros_like(st.k_prev.float()))
        b_first = torch.where(st.has_prev_key.unsqueeze(-1), beta[:, 0, :], torch.zeros_like(beta[:, 0, :]))
        if seq_len > 1:
            k_bind = torch.cat((k_first.unsqueeze(1), k_ctx[:, :-1, :]), dim=1)
            beta_bind = torch.cat((b_first.unsqueeze(1), beta[:, 1:, :]), dim=1)
        else:
            k_bind = k_first.unsqueeze(1)
            beta_bind = b_first.unsqueeze(1)

        kalman_out, w_final = chunkwise_wy_forward(
            q,
            k_bind,
            v,
            beta_bind,
            w0=st.w_fast.float(),
            chunk_size=self.wy_chunk_size,
        )
        b_raw = (1.0 / math.sqrt(float(max(1, g_cnt)))) * kalman_out.reshape(bsz, seq_len, db)
        bus_ctx, sat_cache = zero_preserving_saturate_2e(b_raw)

        new_st = LeanSCacheState(
            w_fast=w_final.float().contiguous(),
            k_prev=k_ctx[:, -1, :].float().contiguous(),
            has_prev_key=torch.ones(bsz, dtype=torch.bool, device=dev),
            proper_time=prop_t[:, -1].float().contiguous(),
            recent_bytes=st.recent_bytes.clone(),
            recent_len=st.recent_len.clone(),
        )

        bwd_cache: Optional[Dict[str, object]] = None
        if cache_for_bwd:
            bwd_cache = {
                "joint_2d": joint_2d,
                "joint_u": joint_u,
                "joint_2e": joint_2e,
                "x_rot": x_rot,
                "xa": xa,
                "ys": ys,
                "q": q,
                "k_ctx": k_ctx,
                "k_raw": k_raw,
                "v_unit": v_unit,
                "raw_g": raw_g,
                "shock_open": shock_open,
                "beta": beta,
                "q_2e": q_2e,
                "k_2e": k_2e,
                "kmix_2e": kmix_2e,
                "v_2e": v_2e,
                "sat_cache": sat_cache,
                "w0_init": st.w_fast.float(),
                "k_bind": k_bind,
                "beta_bind": beta_bind,
                "has_prev_key": st.has_prev_key,
            }
        return bus_ctx.to(hf.dtype), new_st, prop_t, bwd_cache

    @torch.no_grad()
    def analytic_bwd(
        self,
        grad_bus: torch.Tensor,
        bwd_cache: Dict[str, object],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Exact zero-recompute adjoint returning `(ghf_bus, ghw_bus, qkv_grads)`."""
        sat_cache = bwd_cache["sat_cache"]  # type: ignore[assignment]
        q = bwd_cache["q"]  # type: ignore[assignment]
        k_ctx = bwd_cache["k_ctx"]  # type: ignore[assignment]
        k_raw = bwd_cache["k_raw"]  # type: ignore[assignment]
        v_unit = bwd_cache["v_unit"]  # type: ignore[assignment]
        raw_g = bwd_cache["raw_g"]  # type: ignore[assignment]
        shock_open = bwd_cache["shock_open"]  # type: ignore[assignment]
        beta = bwd_cache["beta"]  # type: ignore[assignment]
        q_2e = bwd_cache["q_2e"]  # type: ignore[assignment]
        k_2e = bwd_cache["k_2e"]  # type: ignore[assignment]
        kmix_2e = bwd_cache["kmix_2e"]  # type: ignore[assignment]
        v_2e = bwd_cache["v_2e"]  # type: ignore[assignment]
        w0_init = bwd_cache["w0_init"]  # type: ignore[assignment]

        bsz, seq_len, _ = q.shape
        dk = self.d_key
        db = self.d_bus
        g_cnt = self.num_heads

        g_braw = zero_preserving_saturate_bwd_2e(grad_bus.float(), sat_cache)  # type: ignore[arg-type]
        g_kal_g = ((1.0 / math.sqrt(float(max(1, g_cnt)))) * g_braw).reshape(bsz, seq_len, g_cnt, self.d_sub)

        dy_qkv = torch.zeros(bsz, seq_len, 2 * dk + db + g_cnt, dtype=torch.float32, device=q.device)
        reverse_chunkwise_wy_adjoint(
            q=q,  # type: ignore[arg-type]
            k_ctx=k_ctx,  # type: ignore[arg-type]
            k_raw=k_raw,  # type: ignore[arg-type]
            v_unit=v_unit,  # type: ignore[arg-type]
            raw_g=raw_g,  # type: ignore[arg-type]
            shock_open=shock_open,  # type: ignore[arg-type]
            beta=beta,  # type: ignore[arg-type]
            g_kal_g=g_kal_g,
            dy_qkv=dy_qkv,
            w0_init=w0_init,  # type: ignore[arg-type]
            wy_chunk_size=self.wy_chunk_size,
            q_2e=q_2e,  # type: ignore[arg-type]
            k_2e=k_2e,  # type: ignore[arg-type]
            kmix_2e=kmix_2e,  # type: ignore[arg-type]
            v_2e=v_2e,  # type: ignore[arg-type]
            k_bind=bwd_cache.get("k_bind"),  # type: ignore[arg-type]
            beta_bind=bwd_cache.get("beta_bind"),  # type: ignore[arg-type]
            has_prev_key=bwd_cache.get("has_prev_key"),  # type: ignore[arg-type]
        )

        joint_2d = bwd_cache["joint_2d"]  # type: ignore[assignment]
        joint_u = bwd_cache["joint_u"]  # type: ignore[assignment]
        joint_2e = bwd_cache["joint_2e"]  # type: ignore[assignment]
        x_rot = bwd_cache["x_rot"]  # type: ignore[assignment]
        xa = bwd_cache["xa"]  # type: ignore[assignment]
        ys = bwd_cache["ys"]  # type: ignore[assignment]

        g_joint_u_2d, qkv_grads = self.qkv_e8.analytic_bwd(
            dy_qkv.reshape(bsz * seq_len, -1),
            joint_2d,  # type: ignore[arg-type]
            x_rot,  # type: ignore[arg-type]
            xa,  # type: ignore[arg-type]
            ys,  # type: ignore[arg-type]
        )
        g_joint_raw = unit_rows_bwd_2e(
            g_joint_u_2d.reshape(bsz, seq_len, self.d_form + self.d_world),
            joint_u,  # type: ignore[arg-type]
            joint_2e,  # type: ignore[arg-type]
        )
        ghf_bus = g_joint_raw[..., : self.d_form].to(grad_bus.dtype)
        ghw_bus = g_joint_raw[..., self.d_form :].to(grad_bus.dtype)
        return ghf_bus, ghw_bus, qkv_grads

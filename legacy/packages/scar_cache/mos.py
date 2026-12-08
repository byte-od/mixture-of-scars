"""Mixture of Scars (MoS): Post-Backprop `@torch.no_grad()` Dynamic Scar Routing & Compression.

Substitui camadas densas independentes por uma arquitetura de dois níveis em `@torch.no_grad()`
sem `nn.Linear`, sem `nn.Parameter` e sem tape de autograd:
  1. Base Universal Compartilhada (`W_base`): Buffer harmônico determinístico compartilhável
     entre múltiplas camadas ou blocos.
  2. Especialistas em Cicatriz (`ScarExpert`): Micro-especialistas associativos de baixo rank
     (`A`, `B`, `z_target`) ativados por roteamento competitivo Top-K e gating direcional de
     manifold `max(0, cos(x, z_target))`.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple, Union
import torch
import torch.nn as nn

from scar_cache.core import (
    _bmm_k_multiband,
    _combine_pow2_terms_no_ftz,
    _elem_pow2_split_f32,
    _matmul_k_multiband,
    _router_logits_pow2,
    _safe_linear_pow2,
    _sum_pow2_no_ftz_raw,
    _tsallis15_spherical_cap_no_ftz,
    _unit_vec_pow2_f32,
)
from scar_codec.core import (
    _abs_amax_bits_and_pow2_torch,
    _add_no_ftz_mps,
    _ldexp_no_ftz_mps,
    _mps_safe_qr,
    _scale_no_ftz_mps,
)

_FLT32_MAX_F32 = float(torch.finfo(torch.float32).max)


@torch.no_grad()
def _harmonic_frame_init(
    rows: int,
    cols: int,
    seed: int = 131071,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    """Deterministic zero-Gaussian orthonormal harmonic frame `[rows, cols]`."""
    dt = dtype or torch.float32
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if rows <= 0 or cols <= 0:
        return torch.zeros((max(0, rows), max(0, cols)), device=dev, dtype=dt)

    phi_g = (1.0 + math.sqrt(5.0)) * 0.5
    c_i = torch.arange(cols, dtype=torch.float32, device=dev).unsqueeze(0)
    dn = float(max(2, cols))
    chunks: List[torch.Tensor] = []
    for k_blk in range((rows + cols - 1) // cols):
        r_cnt = min(cols, rows - k_blk * cols)
        s_k = int(seed) * 31 + k_blk + 1
        r_i = torch.arange(r_cnt, dtype=torch.float32, device=dev).unsqueeze(1)
        m_ch = float((s_k * 7 + 1) % max(3, cols - 1)) + 0.3819660113 * float((s_k * 13 + 3) % 17 + 1)
        ang = (2.0 * math.pi / dn) * ((r_i + 0.5) * (c_i + 0.5) + m_ch * ((c_i + 0.5) ** 2) / dn)
        ph = ((r_i + 1.0) * phi_g + float(s_k) * 0.7548776662) * (2.0 * math.pi)
        w_r = torch.cos(ang + ph) + torch.sin(ang - ph)
        q_r, r_mat = _mps_safe_qr(w_r.T, mode="reduced")
        d_sgn = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
        chunks.append((q_r * d_sgn.unsqueeze(0)).T.contiguous())
    out = torch.cat(chunks, dim=0)
    nrm = out.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    out = (out / nrm) / math.sqrt(float(cols))
    return out.to(dtype=dt) if dt != torch.float32 else out


@torch.no_grad()
def _scar_expert_pow2_fwd(
    x: torch.Tensor,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    z_t: torch.Tensor,
    has_scars: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Post-backprop `@torch.no_grad()` `2^E`-scaled `ScarExpert` forward projection."""
    x_f32 = x if x.dtype == torch.float32 else x.float()
    a_f32 = a_mat if a_mat.dtype == torch.float32 else a_mat.float()
    b_f32 = b_mat if b_mat.dtype == torch.float32 else b_mat.float()
    z_f32 = z_t if z_t.dtype == torch.float32 else z_t.float()
    in_f = a_f32.shape[0]
    out_f = b_f32.shape[1]
    N = x_f32.shape[:-1].numel()

    if N == 0 or in_f == 0 or out_f == 0:
        return torch.zeros((*x.shape[:-1], out_f), device=x.device, dtype=torch.float32)

    x_flat = x_f32.reshape(N, in_f)
    scale_f = float(scale)
    m_s, e_s = math.frexp(scale_f) if scale_f != 0.0 else (0.0, 0)
    _, x_pos, _, _, _ = _abs_amax_bits_and_pow2_torch(x_flat, dim=-1, keepdim=True)
    a_all_fin, a_pos, _, _, _ = _abs_amax_bits_and_pow2_torch(a_f32, dim=None, keepdim=False)
    b_all_fin, b_pos, _, _, _ = _abs_amax_bits_and_pow2_torch(b_f32, dim=None, keepdim=False)

    ux_m, ux_e, ux_ok, _, _, valid_x = _unit_vec_pow2_f32(x_flat, dim=-1)
    uz_m, uz_e, uz_ok, _, _, valid_z = _unit_vec_pow2_f32(z_f32, dim=-1)

    cos_m, cos_e, cos_ok = _matmul_k_multiband(
        ux_m,
        ux_e,
        ux_ok,
        uz_m.unsqueeze(-1),
        b_exp=uz_e.unsqueeze(-1),
        b_ok=uz_ok.unsqueeze(-1),
        n_bands_a=6,
        n_bands_b=6,
    )
    has_sc = has_scars.reshape(1, 1)
    gt_m = torch.where(
        has_sc,
        torch.where(cos_ok & (cos_m > 0.0), cos_m, torch.zeros_like(cos_m)),
        torch.full_like(cos_m, 0.5),
    )
    gt_e = torch.where(has_sc, cos_e, torch.ones_like(cos_e))
    gt_ok = torch.where(
        has_sc,
        valid_x & valid_z.reshape(1, 1) & cos_ok & (cos_m > 0.0),
        torch.ones_like(cos_ok),
    )

    xa_m, xa_e, xa_ok = _matmul_k_multiband(
        x_flat, None, x_pos & a_pos, a_f32, b_ok=a_all_fin, n_bands_a=6, n_bands_b=6
    )
    de_m, de_e, de_ok = _matmul_k_multiband(
        xa_m,
        xa_e,
        xa_ok & b_pos & (m_s != 0.0),
        b_f32,
        post_exp=e_s,
        scale_post=m_s,
        b_ok=b_all_fin,
        n_bands_a=12,
        n_bands_b=6,
    )
    out_m = de_m * gt_m
    out_e = de_e + gt_e
    out_ok = de_ok & gt_ok & (m_s != 0.0)
    out_f32 = torch.where(out_ok, _ldexp_no_ftz_mps(out_m, out_e), torch.zeros_like(out_m))
    out_f32 = torch.where(has_sc, out_f32.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), out_f32)
    return out_f32.reshape(*x.shape[:-1], out_f)


@torch.no_grad()
def _hetero_combine_chunk(
    hb_c: torch.Tensor,
    exp_c: torch.Tensor,
    tl_c: torch.Tensor,
    ti_c: torch.Tensor,
    fin_c: torch.Tensor,
    E: int,
) -> torch.Tensor:
    cn = hb_c.shape[0]
    w_topk = _tsallis15_spherical_cap_no_ftz(tl_c, dim=-1)
    _, wtk_pos, _, inv_wtk, exp_wtk = _abs_amax_bits_and_pow2_torch(
        w_topk.unsqueeze(-1), dim=-1, keepdim=False
    )
    m_wtk = torch.where(wtk_pos, _scale_no_ftz_mps(w_topk, inv_wtk, exp_wtk), torch.zeros_like(w_topk))
    exp_ew = torch.full((cn, E), -10000, device=hb_c.device, dtype=torch.int32).scatter_reduce_(
        1,
        ti_c,
        torch.where(wtk_pos, exp_wtk, torch.full_like(exp_wtk, -10000)),
        reduce="amax",
        include_self=True,
    )
    m_wtk_al = torch.where(
        wtk_pos,
        _ldexp_no_ftz_mps(m_wtk, (exp_wtk - torch.gather(exp_ew, 1, ti_c)).clamp(min=-150)),
        torch.zeros_like(m_wtk),
    )
    m_ew = torch.zeros((cn, E), device=hb_c.device, dtype=torch.float32).scatter_add_(1, ti_c, m_wtk_al)
    ew_pos = (exp_ew > -9000) & ((m_ew.contiguous().view(torch.int32) & 0x7FFFFFFF) > 0)

    hb_all_fin = torch.isfinite(hb_c).all(dim=-1, keepdim=True)
    hb_m, hb_e, hb_eok, _ = _elem_pow2_split_f32(hb_c)
    hb_ok = hb_all_fin & hb_eok

    e_elem_m, e_elem_e, e_elem_ok, _ = _elem_pow2_split_f32(exp_c)
    e_scaled_m = e_elem_m * m_ew.unsqueeze(-1)
    e_tot_ned = e_elem_e + exp_ew.unsqueeze(-1)
    e_active_ned = e_elem_ok & ew_pos.unsqueeze(-1)
    d_m, d_e, d_ok = _sum_pow2_no_ftz_raw(
        e_scaled_m,
        dim=1,
        exp_offset=e_tot_ned,
        ok_mask=e_active_ned,
        n_bands=max(1, min(E, 12)),
        band_width=50,
    )
    return torch.where(
        fin_c,
        _combine_pow2_terms_no_ftz([(hb_m, hb_e, hb_ok), (d_m, d_e, d_ok)], hb_c),
        torch.zeros_like(hb_c),
    )


@torch.no_grad()
def _hetero_combine_pow2_fwd(
    h_base: torch.Tensor,
    exp_all: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_indices: torch.Tensor,
    x_all_fin: torch.Tensor,
) -> torch.Tensor:
    """Post-backprop `@torch.no_grad()` `2^E`-scaled heterogeneous MoS combiner."""
    N, E, out_f = exp_all.shape
    top_k = topk_logits.shape[-1]
    if N == 0 or E == 0:
        return torch.zeros_like(h_base)

    N_chunk = max(1, 32768 // max(1, E * out_f))
    is_chunked = N > N_chunk
    hb_flat = h_base.reshape(N, out_f)
    tl_flat = topk_logits.reshape(N, top_k)
    ti_flat = topk_indices.reshape(N, top_k)
    fin_flat = x_all_fin.reshape(N, 1)

    if not is_chunked:
        return _hetero_combine_chunk(hb_flat, exp_all, tl_flat, ti_flat, fin_flat, E).reshape_as(h_base)

    out_flat = torch.empty((N, out_f), device=hb_flat.device, dtype=torch.float32)
    for s in range(0, N, N_chunk):
        e = min(N, s + N_chunk)
        out_flat.narrow(0, s, e - s).copy_(
            _hetero_combine_chunk(
                hb_flat.narrow(0, s, e - s),
                exp_all.narrow(0, s, e - s),
                tl_flat.narrow(0, s, e - s),
                ti_flat.narrow(0, s, e - s),
                fin_flat.narrow(0, s, e - s),
                E,
            )
        )
    return out_flat.reshape_as(h_base)


@torch.no_grad()
def _mos_vectorized_routed_chunk(
    x_c: torch.Tensor,
    w_base_f32: torch.Tensor,
    w_r_f32: torch.Tensor,
    A_flat: torch.Tensor,
    B_all: torch.Tensor,
    sc_all: torch.Tensor,
    wr_all_fin: torch.Tensor,
    wr_pos: torch.Tensor,
    exp_wr: torch.Tensor,
    wb_all_fin: torch.Tensor,
    wb_pos: torch.Tensor,
    a_cols_ok: torch.Tensor,
    b_all_fin: torch.Tensor,
    b_pos: torch.Tensor,
    uz_m: torch.Tensor,
    uz_e: torch.Tensor,
    uz_ok: torch.Tensor,
    valid_z: torch.Tensor,
    m_s_e: torch.Tensor,
    e_s_e: torch.Tensor,
    s_pos_mask: torch.Tensor,
    scale_r: float,
    E: int,
    rank: int,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cn = x_c.shape[0]
    x_all_fin, x_pos, _, _, exp_x = _abs_amax_bits_and_pow2_torch(x_c, dim=-1, keepdim=True)

    sc_m, sc_e, sc_ok = _matmul_k_multiband(
        x_c, None, x_pos & wr_pos, w_r_f32.t(), scale_post=scale_r, b_ok=wr_all_fin, n_bands_a=6, n_bands_b=6
    )
    scores_raw = torch.where(sc_ok, _ldexp_no_ftz_mps(sc_m, sc_e), torch.zeros_like(sc_m))
    scores_fin = torch.isfinite(scores_raw).all(dim=-1, keepdim=True) & x_all_fin & wr_all_fin
    scores_sc_fb = torch.where(sc_ok, _ldexp_no_ftz_mps(sc_m, sc_e - exp_x - exp_wr), torch.zeros_like(sc_m))
    scores_hi = (scores_sc_fb - scores_sc_fb.amax(dim=-1, keepdim=True)) * 1.0e4
    router_logits = torch.where(
        x_all_fin & wr_all_fin,
        torch.where(scores_fin, scores_raw, scores_hi),
        torch.zeros_like(scores_raw),
    )
    topk_logits, ti_c = torch.topk(router_logits, k=top_k, dim=-1)
    w_topk = _tsallis15_spherical_cap_no_ftz(topk_logits, dim=-1)

    m_wtk, exp_wtk, wtk_pos, _ = _elem_pow2_split_f32(w_topk)
    m_ew_ne = torch.zeros((cn, E), device=x_c.device, dtype=torch.float32).scatter_(1, ti_c, m_wtk)
    exp_ew_ne = torch.zeros((cn, E), device=x_c.device, dtype=torch.int32).scatter_(1, ti_c, exp_wtk)
    ew_pos_ne = torch.zeros((cn, E), device=x_c.device, dtype=torch.bool).scatter_(1, ti_c, wtk_pos)

    ux_m, ux_e, ux_ok, _, _, valid_x = _unit_vec_pow2_f32(x_c, dim=-1)
    cos_m, cos_e, cos_ok = _matmul_k_multiband(
        ux_m, ux_e, ux_ok, uz_m.t(), b_exp=uz_e.t(), b_ok=uz_ok.t(), n_bands_a=6, n_bands_b=6
    )
    gt_m = torch.where(
        sc_all.unsqueeze(0),
        torch.where(cos_ok & (cos_m > 0.0), cos_m, torch.zeros_like(cos_m)),
        torch.full_like(cos_m, 0.5),
    )
    gt_e = torch.where(sc_all.unsqueeze(0), cos_e, torch.ones_like(cos_e))
    gt_ok = torch.where(
        sc_all.unsqueeze(0),
        valid_x & valid_z.t() & cos_ok & (cos_m > 0.0),
        torch.ones_like(cos_ok),
    )
    m_eg = m_ew_ne * gt_m
    exp_eg = exp_ew_ne + gt_e
    eg_pos = ew_pos_ne & gt_ok

    ha_flat_m, ha_flat_e, ha_flat_ok = _matmul_k_multiband(
        x_c, None, x_pos, A_flat, b_ok=a_cols_ok, n_bands_a=6, n_bands_b=6
    )
    ha_m = ha_flat_m.reshape(cn, E, rank).transpose(0, 1)
    ha_e = ha_flat_e.reshape(cn, E, rank).transpose(0, 1)
    ha_ok = ha_flat_ok.reshape(cn, E, rank).transpose(0, 1)

    de_m_en, de_e_en, de_ok_en = _bmm_k_multiband(
        ha_m,
        ha_e,
        ha_ok & b_pos.reshape(E, 1, 1),
        B_all,
        b_ok=b_all_fin.reshape(E, 1, 1),
        n_bands_a=10,
        n_bands_b=6,
    )
    de_m_ne = de_m_en.transpose(0, 1)
    de_e_ne = de_e_en.transpose(0, 1)
    de_ok_ne = de_ok_en.transpose(0, 1)

    base_m, base_e, base_ok = _matmul_k_multiband(
        x_c, None, x_pos & wb_pos, w_base_f32.t(), b_ok=wb_all_fin, n_bands_a=6, n_bands_b=6
    )
    d_m, d_e, d_ok = _sum_pow2_no_ftz_raw(
        de_m_ne * m_s_e * m_eg.unsqueeze(-1),
        dim=1,
        exp_offset=de_e_ne + e_s_e.unsqueeze(-1) + exp_eg.unsqueeze(-1),
        ok_mask=de_ok_ne & s_pos_mask.unsqueeze(-1) & eg_pos.unsqueeze(-1),
        n_bands=max(1, min(E, 40)),
        band_width=50,
    )
    out_c = _combine_pow2_terms_no_ftz([(base_m, base_e, base_ok), (d_m, d_e, d_ok)], base_m)
    return out_c, w_topk, ti_c


@torch.no_grad()
def _mos_vectorized_routed_pow2_fwd(
    x_f32: torch.Tensor,
    w_base_f32: torch.Tensor,
    w_r_f32: torch.Tensor,
    A_all: torch.Tensor,
    B_all: torch.Tensor,
    z_all: torch.Tensor,
    sc_all: torch.Tensor,
    scale_all: Union[float, torch.Tensor],
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-edge fused `@torch.no_grad()` `2^E`-scaled MoS (router + topk + base + ScarExperts + cosine gate)."""
    E, in_f, rank = A_all.shape
    out_f = B_all.shape[2]
    N = x_f32.shape[:-1].numel()
    if N == 0 or E == 0 or in_f == 0:
        if N > 0 and E > 0 and top_k > 0:
            ti_empty = (
                torch.arange(top_k, device=x_f32.device, dtype=torch.long)
                .view(*([1] * (x_f32.ndim - 1)), top_k)
                .expand(*x_f32.shape[:-1], top_k)
                .contiguous()
            )
            rw_empty = torch.full(
                (*x_f32.shape[:-1], top_k),
                1.0 / float(top_k),
                device=x_f32.device,
                dtype=torch.float32,
            )
        else:
            ti_empty = torch.zeros((*x_f32.shape[:-1], top_k), device=x_f32.device, dtype=torch.long)
            rw_empty = torch.zeros((*x_f32.shape[:-1], top_k), device=x_f32.device, dtype=torch.float32)
        return (
            torch.zeros((*x_f32.shape[:-1], out_f), device=x_f32.device, dtype=torch.float32),
            rw_empty,
            ti_empty,
        )

    N_chunk = max(1, 262144 // max(1, E * max(in_f, out_f, rank)))
    is_chunked = N > N_chunk

    x_flat = x_f32.reshape(N, in_f)
    scale_r = 1.0 / math.sqrt(in_f)

    wr_all_fin, wr_pos, _, _, exp_wr = _abs_amax_bits_and_pow2_torch(w_r_f32, dim=None, keepdim=False)
    wb_all_fin, wb_pos, _, _, _ = _abs_amax_bits_and_pow2_torch(w_base_f32, dim=None, keepdim=False)
    a_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(A_all, dim=(1, 2), keepdim=True)
    b_all_fin, b_pos, _, _, _ = _abs_amax_bits_and_pow2_torch(B_all, dim=(1, 2), keepdim=True)
    A_flat = A_all.transpose(0, 1).reshape(in_f, E * rank)
    a_cols_ok = a_all_fin.reshape(E, 1).expand(E, rank).reshape(1, E * rank)
    uz_m, uz_e, uz_ok, _, _, valid_z = _unit_vec_pow2_f32(z_all, dim=-1)

    if isinstance(scale_all, torch.Tensor):
        s_vec = scale_all.reshape(E, 1).float()
        s_m_raw, s_e_raw, s_ok_nz, s_nf = _elem_pow2_split_f32(s_vec)
        m_s_e = s_m_raw.reshape(1, E, 1)
        e_s_e = s_e_raw.reshape(1, E)
        s_pos_mask = (s_ok_nz & (~s_nf)).reshape(1, E)
    else:
        scale_f = float(scale_all)
        m_s, e_s = math.frexp(scale_f) if scale_f != 0.0 else (0.0, 0)
        m_s_e = torch.full((1, E, 1), m_s, device=x_f32.device, dtype=torch.float32)
        e_s_e = torch.full((1, E), e_s, device=x_f32.device, dtype=torch.int32)
        s_pos_mask = torch.full((1, E), m_s != 0.0, device=x_f32.device, dtype=torch.bool)

    if not is_chunked:
        out_c, w_topk, ti_flat = _mos_vectorized_routed_chunk(
            x_flat, w_base_f32, w_r_f32, A_flat, B_all, sc_all,
            wr_all_fin, wr_pos, exp_wr, wb_all_fin, wb_pos, a_cols_ok,
            b_all_fin, b_pos, uz_m, uz_e, uz_ok, valid_z, m_s_e, e_s_e, s_pos_mask,
            scale_r, E, rank, top_k,
        )
        return (
            out_c.reshape(*x_f32.shape[:-1], out_f),
            w_topk.reshape(*x_f32.shape[:-1], top_k),
            ti_flat.reshape(*x_f32.shape[:-1], top_k),
        )

    out_flat = torch.empty((N, out_f), device=x_f32.device, dtype=torch.float32)
    rw_flat = torch.empty((N, top_k), device=x_f32.device, dtype=torch.float32)
    ti_flat = torch.empty((N, top_k), device=x_f32.device, dtype=torch.long)
    for s in range(0, N, N_chunk):
        e = min(N, s + N_chunk)
        oc, wc, tc = _mos_vectorized_routed_chunk(
            x_flat.narrow(0, s, e - s), w_base_f32, w_r_f32, A_flat, B_all, sc_all,
            wr_all_fin, wr_pos, exp_wr, wb_all_fin, wb_pos, a_cols_ok,
            b_all_fin, b_pos, uz_m, uz_e, uz_ok, valid_z, m_s_e, e_s_e, s_pos_mask,
            scale_r, E, rank, top_k,
        )
        out_flat.narrow(0, s, e - s).copy_(oc)
        rw_flat.narrow(0, s, e - s).copy_(wc)
        ti_flat.narrow(0, s, e - s).copy_(tc)
    return (
        out_flat.reshape(*x_f32.shape[:-1], out_f),
        rw_flat.reshape(*x_f32.shape[:-1], top_k),
        ti_flat.reshape(*x_f32.shape[:-1], top_k),
    )


class ScarExpert(nn.Module):
    """Micro-especialista de Cicatriz de baixo rank em `@torch.no_grad()` (buffer-backed, zero Gaussians)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        scale: float = 0.20,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.scale = float(scale)

        dt = dtype or torch.float32
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.register_buffer("A", torch.empty((self.in_features, self.rank), device=dev, dtype=dt))
        self.register_buffer("B", torch.empty((self.rank, self.out_features), device=dev, dtype=dt))
        self.register_buffer("z_target", torch.zeros(self.in_features, device=dev, dtype=dt))
        self.register_buffer("scars_count", torch.zeros(1, dtype=torch.long, device=dev))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.A.numel() > 0:
            seed_a = 179424673 + self.in_features * 37 + self.rank * 13
            frame_t = _harmonic_frame_init(
                self.rank, self.in_features, seed=seed_a, device=self.A.device, dtype=self.A.dtype
            ).T.contiguous()
            self.A.copy_(frame_t)
        if self.B.numel() > 0:
            self.B.zero_()
        self.z_target.zero_()
        self.scars_count.zero_()

    @property
    def memory_bytes(self) -> int:
        param_bytes = (self.A.numel() + self.B.numel()) * self.A.element_size()
        buffer_bytes = self.z_target.numel() * self.z_target.element_size()
        return int(param_bytes + buffer_bytes)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        target_dtype = self.A.dtype
        x_in = x.to(target_dtype) if x.dtype != target_dtype else x
        has_scars = self.scars_count > 0
        out_f32 = _scar_expert_pow2_fwd(x_in, self.A, self.B, self.z_target, has_scars, self.scale)
        return out_f32 if orig_dtype == torch.float32 else out_f32.to(dtype=orig_dtype)

    @torch.no_grad()
    def calibrate_direction(self, x_centroid: torch.Tensor) -> None:
        if x_centroid.numel() == 0:
            return
        x_f32 = x_centroid.float().reshape(-1, self.in_features)
        x_all_fin = torch.isfinite(x_f32).all()
        s_m, s_e, s_ok = _sum_pow2_no_ftz_raw(
            x_f32, dim=0, keepdim=False, n_bands=max(1, min(x_f32.shape[0], 6)), band_width=50
        )
        u_m, u_e, u_ok, _, _, valid = _unit_vec_pow2_f32(
            s_m,
            dim=-1,
            exp_offset=s_e,
            ok_mask=s_ok & x_all_fin,
            n_bands=max(1, min(self.in_features, 12)),
        )
        norm_c = torch.where(
            valid & u_ok, _ldexp_no_ftz_mps(u_m, u_e), torch.zeros_like(u_m)
        ).to(dtype=self.z_target.dtype)
        self.z_target.copy_(torch.where(x_all_fin, norm_c, self.z_target))
        self.scars_count.add_(x_all_fin.to(dtype=torch.long))


class MixtureOfScarsGate(nn.Module):
    """Roteamento e gating puro Mixture of Scars (MoS) em `@torch.no_grad()` sem `nn.Linear`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int = 8,
        top_k: int = 2,
        rank: int = 8,
        bias: bool = True,
        shared_base: Optional[Union[torch.Tensor, nn.Module]] = None,
        scale: float = 0.20,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_experts = int(num_experts)
        self.top_k = max(0, min(int(top_k), self.num_experts))
        self.rank = int(rank)
        self.scale = float(scale)

        if shared_base is not None:
            self._shares_base = True
            if isinstance(shared_base, torch.Tensor):
                w_ref = shared_base
                b_ref = None
            else:
                if hasattr(shared_base, "W_base"):
                    w_ref = shared_base.W_base
                elif hasattr(shared_base, "weight"):
                    w_ref = shared_base.weight
                else:
                    raise AttributeError(
                        f"shared_base of type {type(shared_base).__name__} must expose 'W_base' or 'weight'"
                    )
                if hasattr(shared_base, "b_base"):
                    b_ref = shared_base.b_base
                elif hasattr(shared_base, "bias"):
                    b_ref = shared_base.bias
                else:
                    b_ref = None
            self.register_buffer("W_base", w_ref, persistent=False)
            self.register_buffer("b_base", b_ref if b_ref is not None else None, persistent=False)
            dt = w_ref.dtype
            dev = w_ref.device
        else:
            self._shares_base = False
            dt = dtype or torch.float32
            dev = torch.device(device) if device is not None else torch.device("cpu")
            w_init = _harmonic_frame_init(
                self.out_features, self.in_features, seed=104729, device=dev, dtype=dt
            )
            self.register_buffer("W_base", w_init)
            if bias:
                self.register_buffer("b_base", torch.zeros(self.out_features, device=dev, dtype=dt))
            else:
                self.register_buffer("b_base", None)

        r_init = _harmonic_frame_init(
            self.num_experts, self.in_features, seed=131071, device=dev, dtype=dt
        )
        self.register_buffer("W_router", r_init)

        self.experts = nn.ModuleList(
            [
                ScarExpert(
                    in_features=self.in_features,
                    out_features=self.out_features,
                    rank=self.rank,
                    scale=self.scale,
                    device=dev,
                    dtype=dt,
                )
                for _ in range(self.num_experts)
            ]
        )

    @property
    def base_bytes(self) -> int:
        if self._shares_base:
            return 0
        w_bytes = self.W_base.numel() * self.W_base.element_size()
        b_bytes = self.b_base.numel() * self.b_base.element_size() if self.b_base is not None else 0
        return int(w_bytes + b_bytes)

    @property
    def scars_bytes(self) -> int:
        router_bytes = self.W_router.numel() * self.W_router.element_size()
        return router_bytes + sum(e.memory_bytes for e in self.experts)

    @property
    def total_bytes(self) -> int:
        return self.base_bytes + self.scars_bytes

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, return_routing: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        orig_dtype = x.dtype
        target_dtype = self.W_router.dtype
        x_in = x.to(target_dtype) if x.dtype != target_dtype else x

        x_f32 = x_in if x_in.dtype == torch.float32 else x_in.float()
        w_base_f32 = self.W_base if self.W_base.dtype == torch.float32 else self.W_base.float()
        if self.num_experts == 0 or len(self.experts) == 0:
            b_f32 = (
                (self.b_base if self.b_base.dtype == torch.float32 else self.b_base.float())
                if self.b_base is not None
                else None
            )
            out_f32 = _safe_linear_pow2(x_f32, w_base_f32, b_f32)
            out = out_f32 if orig_dtype == torch.float32 else out_f32.to(orig_dtype)
            if return_routing:
                empty_shape = (*x_in.shape[:-1], 0)
                routing_weights = torch.zeros(empty_shape, device=x.device, dtype=target_dtype)
                topk_indices = torch.zeros(empty_shape, device=x.device, dtype=torch.long)
                return out, routing_weights, topk_indices
            return out

        w_r_f32 = self.W_router if self.W_router.dtype == torch.float32 else self.W_router.float()
        rank0 = self.experts[0].rank if len(self.experts) > 0 and type(self.experts[0]) is ScarExpert else self.rank
        if len(self.experts) > 0 and all(type(e) is ScarExpert and e.rank == rank0 for e in self.experts):
            A_all = torch.stack(
                [e.A if e.A.dtype == torch.float32 else e.A.float() for e in self.experts], dim=0
            )
            B_all = torch.stack(
                [e.B if e.B.dtype == torch.float32 else e.B.float() for e in self.experts], dim=0
            )
            z_all = torch.stack(
                [e.z_target if e.z_target.dtype == torch.float32 else e.z_target.float() for e in self.experts], dim=0
            )
            sc_all = torch.stack([e.scars_count.squeeze(0) > 0 for e in self.experts], dim=0)
            if all(e.scale == self.scale for e in self.experts):
                scale_arg: Union[float, torch.Tensor] = self.scale
            else:
                scale_arg = torch.stack(
                    [e.A.new_full((), float(e.scale), dtype=torch.float32) for e in self.experts], dim=0
                )
            out_f32, routing_weights_f32, topk_indices = _mos_vectorized_routed_pow2_fwd(
                x_f32, w_base_f32, w_r_f32, A_all, B_all, z_all, sc_all, scale_arg, self.top_k
            )
            if return_routing:
                routing_weights = (
                    routing_weights_f32 if target_dtype == torch.float32 else routing_weights_f32.to(dtype=target_dtype)
                )
            if self.b_base is not None:
                b_f32 = self.b_base if self.b_base.dtype == torch.float32 else self.b_base.float()
                out_f32 = _add_no_ftz_mps(out_f32, b_f32)
            out = out_f32 if orig_dtype == torch.float32 else out_f32.to(orig_dtype)
        else:
            router_logits = _router_logits_pow2(x_f32, w_r_f32, 1.0 / math.sqrt(max(1, self.in_features)))
            topk_logits, topk_indices = torch.topk(router_logits, k=self.top_k, dim=-1)
            if return_routing:
                routing_weights_f32 = _tsallis15_spherical_cap_no_ftz(topk_logits, dim=-1)
                routing_weights = (
                    routing_weights_f32 if target_dtype == torch.float32 else routing_weights_f32.to(dtype=target_dtype)
                )

            x_all_fin = torch.isfinite(x_f32).all(dim=-1, keepdim=True)
            h_base = _safe_linear_pow2(x_f32, w_base_f32, None)

            N_in = x_f32.shape[:-1].numel()
            exp_list: List[torch.Tensor] = []
            for expert in self.experts:
                x_e_flat = x_f32.reshape(N_in, self.in_features)
                if type(expert) is ScarExpert:
                    exp_out_f32 = expert(x_e_flat)
                else:
                    exp_in = x_e_flat if target_dtype == torch.float32 else x_e_flat.to(dtype=target_dtype)
                    exp_out = expert(exp_in)
                    exp_out_f32 = exp_out if exp_out.dtype == torch.float32 else exp_out.float()
                exp_list.append(exp_out_f32)

            exp_all = torch.stack(exp_list, dim=1)
            out_f32 = _hetero_combine_pow2_fwd(h_base, exp_all, topk_logits, topk_indices, x_all_fin)
            if self.b_base is not None:
                b_f32 = self.b_base if self.b_base.dtype == torch.float32 else self.b_base.float()
                out_f32 = _add_no_ftz_mps(out_f32, b_f32)
            out = out_f32 if orig_dtype == torch.float32 else out_f32.to(orig_dtype)

        if return_routing:
            return out, routing_weights, topk_indices
        return out


__all__ = [
    "MixtureOfScarsGate",
    "ScarExpert",
]

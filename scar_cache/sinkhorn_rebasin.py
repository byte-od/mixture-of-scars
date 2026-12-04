"""Sinkhorn Monomial–Procrustes Re-Basin & Whitened Subspace SVD (`v2.5.0` Post-Backprop Zero-Sync).

Standalone HF-free, Zero-Sync, `@torch.no_grad()` Post-Backprop implementation:
  1. **Signed Block-64 INT4 Packing / Dequantization & Recursive Byte Audit.**
  2. **Deterministic Harmonic Subspace SVD (`fast_subspace_svd`) & Activation Whitener (`build_activation_whitener`,
     `compute_whitened_asvd_scar`):** 100% GPU/MPS device-resident via `_mps_safe_qr` and `_mps_safe_svd` (0 Gaussians,
     0 `.cpu()`, 0 `.item()`).
  3. **Entropic Log-Sinkhorn Optimal Transport & Exact Bijection Projection (`sinkhorn_knopp_log_bistochastic`,
     `project_sinkhorn_bijection`):** 100% device-resident Zero-Sync bijection onto `S_N` (0 `.cpu()`, 0 `.tolist()`,
     0 `.item()`, 0 `scipy`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from scar_codec.core import _mps_safe_qr, _mps_safe_svd, _zero_sync_median


# ==============================================================================
# 1. Exact Signed Block-64 INT4 Packing / Dequantization & Recursive Byte Audit
# ==============================================================================


@torch.no_grad()
def pack_signed_int4_nibbles(q_int8: torch.Tensor) -> torch.Tensor:
    """Packs integer codes in `[-8, +7]` of shape `[N_blocks, 64]` into `[N_blocks, 32]` `uint8`."""
    if q_int8.ndim != 2 or q_int8.shape[1] != 64:
        raise ValueError(f"Expected [N_blocks, 64] int tensor, got {tuple(q_int8.shape)}")
    shifted = (q_int8.to(torch.int16).clamp(-8, 7) + 8).to(torch.uint8)
    low = shifted[:, 0::2] & 0x0F
    high = (shifted[:, 1::2] & 0x0F) << 4
    return (low | high).contiguous()


@torch.no_grad()
def dequantize_signed_int4_block64(
    packed_uint8: torch.Tensor,
    scales_fp16: torch.Tensor,
    out_shape: Tuple[int, int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpacks `[N_blocks, 32]` `uint8` + signed `[N_blocks, 1]` `FP16` scales into `out_shape`."""
    dev = packed_uint8.device
    p = packed_uint8
    s = scales_fp16.to(device=dev, dtype=dtype)
    low = (p & 0x0F).to(torch.int16) - 8
    high = ((p >> 4) & 0x0F).to(torch.int16) - 8
    unp = torch.empty((p.shape[0], 64), dtype=dtype, device=dev)
    unp[:, 0::2] = low.to(dtype)
    unp[:, 1::2] = high.to(dtype)
    return (unp * s).reshape(out_shape)


@torch.no_grad()
def quantize_principal_shared_block64_int4(
    w_a_whitened: torch.Tensor,
    w_b_aligned_whitened: torch.Tensor,
    clip_candidates: Sequence[float] = (1.0, 0.85, 0.72),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesizes ONE shared `[N_blk, 32]` `uint8` `Block-64 INT4` base + two signed `FP16` scales on device."""
    if w_a_whitened.shape != w_b_aligned_whitened.shape:
        raise ValueError(f"Shape mismatch: {tuple(w_a_whitened.shape)} vs {tuple(w_b_aligned_whitened.shape)}")
    out_f, in_f = w_a_whitened.shape
    if in_f % 64 != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by 64 for Block-64 INT4.")

    dev = w_a_whitened.device
    n_blk = out_f * (in_f // 64)
    b0_all = w_a_whitened.detach().float().contiguous().reshape(n_blk, 64)
    b1_all = w_b_aligned_whitened.detach().float().to(dev).contiguous().reshape(n_blk, 64)

    packed_out = torch.empty((n_blk, 32), dtype=torch.uint8, device=dev)
    s0_out = torch.empty((n_blk, 1), dtype=torch.float16, device=dev)
    s1_out = torch.empty((n_blk, 1), dtype=torch.float16, device=dev)
    chunk_blocks = 262_144

    for c0 in range(0, n_blk, chunk_blocks):
        c1 = min(c0 + chunk_blocks, n_blk)
        b0 = b0_all[c0:c1]
        b1 = b1_all[c0:c1]

        n00 = (b0 * b0).sum(dim=-1, keepdim=True)
        n11 = (b1 * b1).sum(dim=-1, keepdim=True)
        n01 = (b0 * b1).sum(dim=-1, keepdim=True)
        diff = n00 - n11
        disc = torch.sqrt(diff * diff + 4.0 * n01 * n01 + 1e-12)
        v0 = diff + disc
        v1 = 2.0 * n01
        use_b1 = (n01.abs() < 1e-8) & (n11 > n00)
        v0 = torch.where(use_b1, torch.zeros_like(v0), v0)
        v1 = torch.where(use_b1, torch.ones_like(v1), v1)
        vn = torch.sqrt(v0 * v0 + v1 * v1 + 1e-12)
        proto = (v0 / vn) * b0 + (v1 / vn) * b1

        amax = proto.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        best_err: Optional[torch.Tensor] = None
        best_q: Optional[torch.Tensor] = None
        best_s0: Optional[torch.Tensor] = None
        best_s1: Optional[torch.Tensor] = None

        for clip in clip_candidates:
            sc_p = (amax * float(clip)) / 7.5
            q_sh = proto.div(sc_p).round().clamp(-8, 7)
            qq = (q_sh * q_sh).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            s0 = ((b0 * q_sh).sum(dim=-1, keepdim=True) / qq).to(torch.float16)
            s1 = ((b1 * q_sh).sum(dim=-1, keepdim=True) / qq).to(torch.float16)
            err = (b0 - q_sh * s0.float()).pow(2).sum(dim=-1) + (b1 - q_sh * s1.float()).pow(2).sum(dim=-1)
            if best_err is None:
                best_err, best_q, best_s0, best_s1 = err, q_sh, s0, s1
            else:
                mask = (err < best_err).unsqueeze(-1)
                best_err = torch.minimum(best_err, err)
                best_q = torch.where(mask, q_sh, best_q)  # type: ignore[arg-type]
                best_s0 = torch.where(mask, s0, best_s0)  # type: ignore[arg-type]
                best_s1 = torch.where(mask, s1, best_s1)  # type: ignore[arg-type]

        assert best_q is not None and best_s0 is not None and best_s1 is not None
        packed_out[c0:c1] = pack_signed_int4_nibbles(best_q.to(torch.int8))
        s0_out[c0:c1] = best_s0
        s1_out[c0:c1] = best_s1

    return packed_out, s0_out, s1_out


def audit_unique_module_bytes(module: nn.Module) -> int:
    """Counts exact unique physical storage bytes across all parameters and buffers (`Zero Facades`)."""
    seen_ptrs: set[int] = set()
    total_bytes = 0
    for t in list(module.parameters()) + list(module.buffers()):
        if t is None or t.numel() == 0:
            continue
        st = t.untyped_storage()
        ptr = int(st.data_ptr())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_bytes += int(st.nbytes())
    return total_bytes


# ==============================================================================
# 2. Device-Resident Subspace SVD & Activation Whitener (`0` Gaussians, `0` Sync)
# ==============================================================================


@torch.no_grad()
def _build_harmonic_sketch_matrix(
    rows: int,
    cols: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic zero-Gaussian harmonic sketch matrix `[rows, cols]` on `device`."""
    if rows <= 0 or cols <= 0:
        return torch.zeros((max(0, rows), max(0, cols)), device=device, dtype=dtype)
    phi_g = (1.0 + math.sqrt(5.0)) * 0.5
    r_i = torch.arange(rows, dtype=torch.float32, device=device).unsqueeze(1)
    c_i = torch.arange(cols, dtype=torch.float32, device=device).unsqueeze(0)
    dn = float(max(2, cols))
    seed = 42 + rows * 7 + cols
    m_ch = float((seed * 7 + 1) % max(3, cols - 1)) + 0.3819660113 * float((seed * 13 + 3) % 17 + 1)
    ang = (2.0 * math.pi / dn) * ((r_i + 0.5) * (c_i + 0.5) + m_ch * ((c_i + 0.5) ** 2) / dn)
    ph = ((r_i + 1.0) * phi_g + float(seed) * 0.7548776662) * (2.0 * math.pi)
    mat = (torch.cos(ang + ph) + torch.sin(ang - ph)) / math.sqrt(float(rows))
    return mat.to(dtype=dtype) if dtype != torch.float32 else mat


@dataclass(frozen=True)
class ActivationWhitener:
    """Factored empirical input covariance $(\\mathbf{X}^\\top \\mathbf{X}/N + \\lambda \\mathbf{I})^{1/2}$."""

    s_diag: torch.Tensor
    eig_s: torch.Tensor
    eig_vh: torch.Tensor
    damp_rel: float


@torch.no_grad()
def build_activation_whitener(
    activations_2d: torch.Tensor,
    damp_rel: float = 0.05,
    median_floor_ratio: float = 0.10,
) -> ActivationWhitener:
    """Precomputes device-resident thin-SVD whitener via `_mps_safe_svd` (0 host syncs)."""
    x = activations_2d.detach().float()
    n_tok = max(int(x.shape[0]), 1)
    s_raw = x.pow(2).mean(dim=0).clamp(min=1e-10).sqrt()
    s_floor = (float(median_floor_ratio) * _zero_sync_median(s_raw)).clamp(min=1e-4)
    s_diag = torch.maximum(s_raw, s_floor)
    x_norm = (x / s_diag.unsqueeze(0)) / (n_tok**0.5)
    _, sx, vhx = _mps_safe_svd(x_norm, full_matrices=False)
    return ActivationWhitener(
        s_diag=s_diag.contiguous(),
        eig_s=sx.contiguous(),
        eig_vh=vhx.contiguous(),
        damp_rel=float(damp_rel),
    )


@torch.no_grad()
def fast_subspace_svd(
    matrix: torch.Tensor,
    rank: int,
    oversample: int = 20,
    n_power_iters: int = 2,
    compute_device: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Device-resident deterministic harmonic subspace SVD via `_mps_safe_qr` & `_mps_safe_svd`."""
    m_rows, n_cols = matrix.shape
    dev = torch.device(compute_device) if compute_device is not None else matrix.device
    r_eff = min(int(rank), m_rows, n_cols)
    if r_eff <= 0:
        return (
            torch.empty((m_rows, 0), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
            torch.empty((0, n_cols), dtype=torch.float32, device=dev),
        )

    mat_d = matrix.detach().to(device=dev, dtype=torch.float32)
    q = min(r_eff + int(oversample), m_rows, n_cols)
    if min(m_rows, n_cols) <= 256 or q >= min(m_rows, n_cols):
        u, sv, vh = _mps_safe_svd(mat_d, full_matrices=False)
        return u[:, :r_eff].contiguous(), sv[:r_eff].contiguous(), vh[:r_eff, :].contiguous()

    transposed = m_rows > n_cols
    work = mat_d.T if transposed else mat_d
    omega = _build_harmonic_sketch_matrix(work.shape[1], q, device=dev, dtype=torch.float32)
    y = work @ omega
    q_basis, _ = _mps_safe_qr(y, mode="reduced")
    for _ in range(max(int(n_power_iters), 0)):
        z = work.T @ q_basis
        qz, _ = _mps_safe_qr(z, mode="reduced")
        y = work @ qz
        q_basis, _ = _mps_safe_qr(y, mode="reduced")

    b_small = q_basis.T @ work
    ub, sv, vhb = _mps_safe_svd(b_small, full_matrices=False)
    u_work = q_basis @ ub
    if transposed:
        u_out = vhb[:r_eff, :].T.contiguous()
        vh_out = u_work[:, :r_eff].T.contiguous()
    else:
        u_out = u_work[:, :r_eff].contiguous()
        vh_out = vhb[:r_eff, :].contiguous()
    return u_out, sv[:r_eff].contiguous(), vh_out


@torch.no_grad()
def compute_whitened_asvd_scar(
    residual_weight: torch.Tensor,
    whitener: Optional[ActivationWhitener] = None,
    act_rms: Optional[torch.Tensor] = None,
    rank: int = 64,
    compute_device: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes `B_scar` (`[d_out, r]`) and `A_scar` (`[r, d_in]`) on device (`0` CPU syncs)."""
    d_out, d_in = residual_weight.shape
    dev = torch.device(compute_device) if compute_device is not None else residual_weight.device
    r_eff = min(int(rank), d_out, d_in)
    if r_eff <= 0:
        return (
            torch.empty((d_out, 0), dtype=torch.float32, device=dev),
            torch.empty((0, d_in), dtype=torch.float32, device=dev),
        )

    w_dev = residual_weight.detach().to(device=dev, dtype=torch.float32)
    if whitener is not None and whitener.eig_s.numel() > 0:
        s_diag = whitener.s_diag.to(device=dev, dtype=torch.float32)
        sx = whitener.eig_s.to(device=dev, dtype=torch.float32)
        vhx = whitener.eig_vh.to(device=dev, dtype=torch.float32)
        damp = max(float(whitener.damp_rel), 1e-8)
        en = w_dev * s_diag.unsqueeze(0)
        scale_sp = torch.sqrt(sx * sx + damp)
        scale_orth = damp**0.5
        ev = en @ vhx.T
        el = scale_orth * en + (ev * (scale_sp - scale_orth).unsqueeze(0)) @ vhx
        u, sv, vh = fast_subspace_svd(el, rank=r_eff, compute_device=str(dev))
        sqrt_sv = torch.sqrt(sv.clamp(min=0.0))
        b_scar = u * sqrt_sv.unsqueeze(0)
        a_tilde = sqrt_sv.unsqueeze(1) * vh
        inv_sp = 1.0 / scale_sp
        inv_orth = 1.0 / scale_orth
        av = a_tilde @ vhx.T
        a_norm = inv_orth * a_tilde + (av * (inv_sp - inv_orth).unsqueeze(0)) @ vhx
        a_scar = a_norm / s_diag.unsqueeze(0)
        return b_scar.contiguous(), a_scar.contiguous()

    if whitener is not None:
        s_vec = whitener.s_diag.to(device=dev, dtype=torch.float32)
    elif act_rms is not None:
        s_vec = act_rms.detach().to(device=dev, dtype=torch.float32).clamp(min=1e-4)
        s_floor = (0.10 * _zero_sync_median(s_vec)).clamp(min=1e-4)
        s_vec = torch.maximum(s_vec, s_floor)
    else:
        s_vec = torch.ones((d_in,), dtype=torch.float32, device=dev)

    scaled = w_dev * s_vec.unsqueeze(0)
    u, sv, vh = fast_subspace_svd(scaled, rank=r_eff, compute_device=str(dev))
    sqrt_sv = torch.sqrt(sv.clamp(min=0.0))
    b_scar = u * sqrt_sv.unsqueeze(0)
    a_scar = (sqrt_sv.unsqueeze(1) * vh) / s_vec.unsqueeze(0)
    return b_scar.contiguous(), a_scar.contiguous()


# ==============================================================================
# 3. Entropic Log-Sinkhorn Optimal Transport & Exact Zero-Sync Bijection
# ==============================================================================


@torch.no_grad()
def sinkhorn_knopp_log_bistochastic(
    affinity: torch.Tensor,
    temperature: float = 0.2,
    iters: int = 10,
) -> torch.Tensor:
    """Log-domain entropic Sinkhorn-Knopp bistochastic normalization in pure PyTorch (0-sync)."""
    aff_f = affinity.float()
    if aff_f.numel() == 0:
        return aff_f
    max_abs = aff_f.abs().amax().clamp(min=1.0)
    aff_scaled = aff_f / max_abs
    std_scaled = aff_scaled.std() if aff_f.numel() > 1 else torch.zeros((), dtype=torch.float32, device=aff_f.device)
    scale_scaled = (std_scaled * max(float(temperature), 1e-4)).clamp(min=1e-6 / max_abs)
    log_p = aff_scaled / scale_scaled
    for _ in range(max(int(iters), 1)):
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=0, keepdim=True)
    return log_p


@torch.no_grad()
def project_sinkhorn_bijection(
    affinity: torch.Tensor,
    sinkhorn_iters: int = 10,
    temperature: float = 0.2,
    topk_candidates: int = 32,
    refine_swaps: bool = True,
    compute_device: Optional[str] = None,
) -> torch.Tensor:
    """Projects an `[N, N]` affinity matrix onto an exact permutation `pi in S_N` on device (0 host syncs)."""
    n = int(affinity.shape[0])
    if affinity.shape != (n, n):
        raise ValueError(f"Affinity must be square [N, N], got {tuple(affinity.shape)}")

    target_dev = torch.device(compute_device) if compute_device is not None else affinity.device
    if n == 0:
        return torch.empty((0,), dtype=torch.long, device=target_dev)
    if n == 1:
        return torch.zeros((1,), dtype=torch.long, device=target_dev)

    aff_dev = affinity.detach().to(device=target_dev, dtype=torch.float32)
    log_p = sinkhorn_knopp_log_bistochastic(aff_dev, temperature=temperature, iters=sinkhorn_iters)

    k = min(int(topk_candidates), n)
    top_vals, _ = log_p.topk(min(2, k), dim=1)
    margin = top_vals[:, 0] - (top_vals[:, 1] if top_vals.shape[1] > 1 else 0.0)
    row_order = torch.argsort(margin, descending=True)

    log_p_ordered = log_p.index_select(0, row_order)
    col_ids = torch.arange(n, dtype=torch.long, device=target_dev)
    used_col = torch.zeros((n,), dtype=torch.bool, device=target_dev)
    neg_inf = torch.full((n,), -1.0e30, dtype=torch.float32, device=target_dev)
    perm_ord_list = []

    for step_idx in range(n):
        scores_r = torch.where(used_col, neg_inf, log_p_ordered[step_idx])
        c = torch.argmax(scores_r)
        perm_ord_list.append(c)
        used_col = used_col | (col_ids == c)

    perm = torch.empty((n,), dtype=torch.long, device=target_dev)
    perm.scatter_(0, row_order, torch.stack(perm_ord_list))

    if refine_swaps and k >= 1:
        pref_cols = torch.argmax(log_p, dim=1)
        inv_perm = torch.argsort(perm)
        for i in range(n):
            i_t = col_ids[i]
            c_pref = pref_cols[i]
            c_cur = perm[i]
            j = inv_perm.gather(0, c_pref.unsqueeze(0)).squeeze(0)
            perm_j_old = perm.gather(0, j.unsqueeze(0)).squeeze(0)
            inv_c_pref_old = inv_perm.gather(0, c_pref.unsqueeze(0)).squeeze(0)
            inv_c_cur_old = inv_perm.gather(0, c_cur.unsqueeze(0)).squeeze(0)
            aff_i_cpref = aff_dev[i].gather(0, c_pref.unsqueeze(0)).squeeze(0)
            aff_i_ccur = aff_dev[i].gather(0, c_cur.unsqueeze(0)).squeeze(0)
            aff_j_row = aff_dev.gather(0, j.view(1, 1).expand(1, n)).squeeze(0)
            aff_j_ccur = aff_j_row.gather(0, c_cur.unsqueeze(0)).squeeze(0)
            aff_j_cpref = aff_j_row.gather(0, c_pref.unsqueeze(0)).squeeze(0)
            gain = aff_i_cpref + aff_j_ccur - aff_i_ccur - aff_j_cpref
            do_swap = (c_pref != c_cur) & (gain > 1e-6)
            perm = torch.where(col_ids == i_t, torch.where(do_swap, c_pref, c_cur), perm)
            perm = torch.where(col_ids == j, torch.where(do_swap, c_cur, perm_j_old), perm)
            inv_perm = torch.where(col_ids == c_pref, torch.where(do_swap, i_t, inv_c_pref_old), inv_perm)
            inv_perm = torch.where(col_ids == c_cur, torch.where(do_swap, j, inv_c_cur_old), inv_perm)

    return perm


__all__ = [
    "ActivationWhitener",
    "audit_unique_module_bytes",
    "build_activation_whitener",
    "compute_whitened_asvd_scar",
    "dequantize_signed_int4_block64",
    "fast_subspace_svd",
    "pack_signed_int4_nibbles",
    "project_sinkhorn_bijection",
    "quantize_principal_shared_block64_int4",
    "sinkhorn_knopp_log_bistochastic",
]

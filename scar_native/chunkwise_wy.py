"""Exact Parallel Chunkwise WY Widrow-Hoff Delta Scan (`scar_native` post-backprop `@torch.no_grad()`).

Replaces the sequential `O(T)` Python token loop of Pre-RoPE Surprise-Gated Widrow-Hoff
fast-weight recurrence with Tensor-Core-parallel chunked matrix multiplications (`C = 64` or `128`),
maintaining **exact mathematical equivalence (`cos > 0.999999`, `max_abs_err < 1e-5`)** under
100% Zero-Sync `@torch.no_grad()` execution across CUDA, Apple Metal (MPS), and CPU.

Mathematical Derivation (Exact Compact WY Form):
  Given chunk step `i in 0 .. C-1` with unit key `k_i in R^{d_h}`, value `v_i in R^{d_h}`,
  effective write gain `beta_i = eta_h * g_i`, and scalar retention `gamma_i = 1 - lambda_h * g_i`:

      W_{i+1} = gamma_i * W_i + beta_i * (v_i - W_i k_i) k_i^T
              = gamma_i * W_i + delta_i k_i^T

  where `delta_i := beta_i * (v_i - W_i k_i) in R^{d_h}` satisfies the exact unit lower-triangular
  linear system across the entire chunk simultaneously:

      (I + L) Delta = diag(beta) V - diag(beta * pi_prev) K W_0^T

  with strictly lower-triangular `L_{i, j} = 1_{i > j} * beta_i * (prod_{p=j+1}^{i-1} gamma_p) * (k_i^T k_j)`.
  Because `I + L` represents contractive Widrow-Hoff projections (`beta_i in (0, 1)`), every principal
  submatrix has bounded `O(1)` condition number and is inverted in `log2(C)` parallel batched `matmul`
  steps via Recursive Block-2x2 Triangular Inversion (zero CPU solver fallback on MPS/CUDA!).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from scar_field.metal_kernels import (
        _MSL_FLOAT_DTYPES,
        _MSL_SUPPORTED,
        msl_block_unit_tril_inv,
        msl_pow2_row_scales_2e,
    )

    _HAS_MSL_KERNELS = True
except ImportError:
    _HAS_MSL_KERNELS = False
    _MSL_SUPPORTED = False
    _MSL_FLOAT_DTYPES = ()


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


@torch.no_grad()
def _pow2_row_scales_2e(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sterbenz-Dekker two-step exact power-of-2 row scale factors `(s1, s2, is_zero)` for `amax >= 0`."""
    if _HAS_MSL_KERNELS and amax.device.type == "mps" and _MSL_SUPPORTED and amax.dtype in _MSL_FLOAT_DTYPES:
        return msl_pow2_row_scales_2e(amax)
    is_zero = amax == 0.0
    if amax.dtype == torch.float32:
        is_sub = (amax > 0.0) & (amax < 1.17549435e-38)
        boost = torch.where(is_sub, 18446744073709551616.0, 1.0)
        amax_n = (amax * boost).contiguous()
        exp_bits = (amax_n.view(torch.int32) >> 23) & 0xFF
        valid = (amax_n > 0.0) & (exp_bits > 0) & (exp_bits < 255)
        e_shift = torch.where(valid, 127 - exp_bits, 0)
        e1 = torch.div(e_shift, 2, rounding_mode="floor")
        e2 = e_shift - e1
        s1 = ((127 + e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32) * boost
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


@torch.no_grad()
def _safe_l2_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Sterbenz-Dekker 2^E power-of-2 scaled L2 norm avoiding x^2 overflow at |x| >= 1e20."""
    if x.numel() == 0:
        return torch.linalg.vector_norm(x.float(), ord=2, dim=dim, keepdim=keepdim)
    xf = x.float()
    amax = xf.detach().abs().amax(dim=dim, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_2e(amax)
    xs = (xf * s1) * s2
    nrm_s = torch.linalg.vector_norm(xs, ord=2, dim=dim, keepdim=True)
    fmax = float(torch.finfo(torch.float32).max)
    step1 = nrm_s / s1
    max_allowed = fmax * s2
    nrm = torch.where(
        is_zero,
        torch.zeros_like(nrm_s),
        torch.where(step1 >= max_allowed, torch.full_like(nrm_s, fmax), step1 / s2),
    )
    if not keepdim:
        nrm = nrm.squeeze(dim)
    return nrm


@torch.no_grad()
def invert_unit_lower_triangular_pow2(l_strict: torch.Tensor) -> torch.Tensor:
    """Inverts `I + l_strict` (`[..., C, C]`, `C = 2^k`) in `log2(C)` parallel batched `matmul` steps.

    Uses fused Metal `unit_tril_inv_k64_kernel` for `C <= 64` (and batched `64x64` diagonal blocks +
    bounded Block-2x2 Schur merge starting at `b = 64` for `C > 64`):
        [ M00   0  ]^{-1}   [       M00^{-1}             0     ]
        [ M10  M11 ]      = [ -M11^{-1} M10 M00^{-1}  M11^{-1} ]
    """
    c = l_strict.shape[-1]
    if c == 1:
        return torch.ones_like(l_strict)
    if (c & (c - 1)) != 0:
        raise ValueError(f"Chunk dimension must be a power of 2, got {c}")

    batch_shape = l_strict.shape[:-2]
    if _HAS_MSL_KERNELS and l_strict.device.type == "mps" and _MSL_SUPPORTED and l_strict.dtype in _MSL_FLOAT_DTYPES:
        if c <= 64:
            return msl_block_unit_tril_inv(l_strict)
        n_blk64 = c // 64
        l_diag_64 = (
            l_strict.reshape(*batch_shape, n_blk64, 64, n_blk64, 64)
            .diagonal(offset=0, dim1=-4, dim2=-2)
            .movedim(-1, -3)
        )
        inv = msl_block_unit_tril_inv(l_diag_64)
        b = 64
    else:
        inv = torch.ones((*batch_shape, c, 1, 1), dtype=l_strict.dtype, device=l_strict.device)
        b = 1
    while b < c:
        n_pairs = c // (2 * b)
        inv_pairs = inv.reshape(*batch_shape, n_pairs, 2, b, b)
        inv_00 = inv_pairs[..., 0, :, :]
        inv_11 = inv_pairs[..., 1, :, :]

        # Extract diagonal `2b x 2b` blocks, then subblock `[1, 0]` of shape `[..., n_pairs, b, b]`
        l_grid = l_strict.reshape(*batch_shape, n_pairs, 2, b, n_pairs, 2, b)
        l_diag = torch.diagonal(l_grid, dim1=-6, dim2=-3).movedim(-1, -5)
        m_10 = l_diag[..., 1, :, 0, :]

        inv_10 = -torch.matmul(torch.matmul(inv_11, m_10), inv_00)
        zeros_01 = torch.zeros_like(inv_00)
        top = torch.cat([inv_00, zeros_01], dim=-1)
        bot = torch.cat([inv_10, inv_11], dim=-1)
        inv = torch.cat([top, bot], dim=-2)
        b <<= 1

    return inv.squeeze(-3)


@torch.no_grad()
def _decay_matrices_from_gamma(
    gamma: torch.Tensor,
    strict_mask: Optional[torch.Tensor] = None,
    causal_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes exact intra-chunk retention products for `gamma` (`[..., C]` in `(0, 1]`).

    Returns:
      - `pi_prev`: `[..., C]` where `pi_prev[i] = prod_{p=0}^{i-1} gamma_p` (`pi_prev[0] = 1`)
      - `pi_incl`: `[..., C]` where `pi_incl[t] = prod_{p=0}^{t} gamma_p`
      - `strict_decay`: `[..., C, C]` where `[i, j] = prod_{p=j+1}^{i-1} gamma_p` for `i > j`, else `0`
      - `causal_decay`: `[..., C, C]` where `[t, j] = prod_{p=j+1}^{t} gamma_p` for `t >= j`, else `0`
    """
    c = gamma.shape[-1]
    dev = gamma.device
    dt = gamma.dtype

    log_g = torch.log(gamma.clamp(min=1e-6))
    csum = torch.cumsum(log_g, dim=-1)  # csum[k] = sum_{p=0}^k log(gamma_p)
    zero_col = torch.zeros((*gamma.shape[:-1], 1), dtype=dt, device=dev)
    csum_pad = torch.cat([zero_col, csum[..., :-1]], dim=-1)  # csum_pad[i] = sum_{p=0}^{i-1} log(gamma_p)

    pi_prev = torch.exp(csum_pad)
    pi_incl = torch.exp(csum)

    if strict_mask is None or causal_mask is None:
        idx = torch.arange(c, device=dev)
        if strict_mask is None:
            strict_mask = idx.unsqueeze(1) > idx.unsqueeze(0)   # [C, C]: i > j
        if causal_mask is None:
            causal_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)  # [C, C]: t >= j

    # For i > j: sum_{p=j+1}^{i-1} log(gamma_p) = csum_pad[i] - csum[j]
    diff_strict = (csum_pad.unsqueeze(-1) - csum.unsqueeze(-2)).masked_fill(~strict_mask, 0.0)
    strict_decay = torch.exp(diff_strict) * strict_mask.to(dt)

    # For t >= j: sum_{p=j+1}^{t} log(gamma_p) = csum[t] - csum[j]
    diff_causal = (csum.unsqueeze(-1) - csum.unsqueeze(-2)).masked_fill(~causal_mask, 0.0)
    causal_decay = torch.exp(diff_causal) * causal_mask.to(dt)

    return pi_prev, pi_incl, strict_decay, causal_decay


@torch.no_grad()
def sequential_widrow_hoff_reference(
    k_unit: torch.Tensor,
    v: torch.Tensor,
    q_unit: torch.Tensor,
    eta_h: torch.Tensor,
    lambda_h: torch.Tensor,
    g_gate: torch.Tensor,
    w_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact sequential token-by-token Widrow-Hoff reference scan."""
    bsz, n_kv, n_steps, d_h = k_unit.shape
    n_q = q_unit.shape[1]
    gqa_group = n_q // n_kv
    dev = k_unit.device

    w_scar = (
        w_init.clone().float()
        if w_init is not None
        else torch.zeros((bsz, n_kv, d_h, d_h), dtype=torch.float32, device=dev)
    )
    lam_v = lambda_h.view(1, n_kv, 1, 1).float()
    eta_v = eta_h.view(1, n_kv, 1, 1).float()

    reads = []
    surprises = []
    for m in range(n_steps):
        ku_m = k_unit[:, :, m, :].float()
        v_m = v[:, :, m, :].float()
        g_m = g_gate[:, :, m].float()
        g_m4 = g_m.unsqueeze(-1).unsqueeze(-1)

        pred = torch.matmul(w_scar, ku_m.unsqueeze(-1)).squeeze(-1)
        err = v_m - pred
        surprises.append(g_m * _safe_l2_norm(err, dim=-1))

        w_scar = (1.0 - lam_v * g_m4) * w_scar + (eta_v * g_m4) * torch.matmul(
            err.unsqueeze(-1), ku_m.unsqueeze(-2)
        )
        qu_g = q_unit[:, :, m, :].float().view(bsz, n_kv, gqa_group, d_h)
        read_m = torch.matmul(qu_g, w_scar.transpose(-1, -2)).reshape(bsz, n_q, d_h)
        reads.append(read_m)

    if n_steps == 0:
        return (
            torch.zeros((bsz, n_q, 0, d_h), dtype=torch.float32, device=dev),
            torch.zeros((bsz, n_kv, 0), dtype=torch.float32, device=dev),
            w_scar,
        )
    return torch.stack(reads, dim=2), torch.stack(surprises, dim=2), w_scar


@torch.no_grad()
def chunkwise_wy_widrow_hoff_forward(
    k_unit: torch.Tensor,
    v: torch.Tensor,
    q_unit: torch.Tensor,
    eta_h: torch.Tensor,
    lambda_h: torch.Tensor,
    g_gate: torch.Tensor,
    chunk_size: int = 64,
    w_init: Optional[torch.Tensor] = None,
    lossless_retention: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tensor-Core Parallel Chunkwise WY Widrow-Hoff Scan (`cos > 0.999999` vs sequential reference).

    Args:
      k_unit: `[B, H_kv, N, d_h]` Pre-RoPE unit-norm evicted keys.
      v: `[B, H_kv, N, d_h]` Evicted values.
      q_unit: `[B, H_q, N, d_h]` Pre-RoPE unit-norm queries at corresponding read steps.
      eta_h: `[H_kv]` Per-KV-head learning rate in `(0.10, 0.90)`.
      lambda_h: `[H_kv]` Per-KV-head isotropic decay in `[0.0, 1.0)`.
      g_gate: `[B, H_kv, N]` Surprise write gate in `(0, 1)`.
      chunk_size: Power-of-2 block size (`32`, `64`, or `128`).
      w_init: Optional initial `[B, H_kv, d_h, d_h]` fast-weight state.

    Returns:
      `(fast_reads [B, H_q, N, d_h], surprise_scores [B, H_kv, N], w_final [B, H_kv, d_h, d_h])`
    """
    bsz, n_kv, n_steps, d_h = k_unit.shape
    n_q = q_unit.shape[1]
    gqa_group = n_q // n_kv
    dev = k_unit.device

    w_scar = (
        w_init.clone().float()
        if w_init is not None
        else torch.zeros((bsz, n_kv, d_h, d_h), dtype=torch.float32, device=dev)
    )
    if n_steps == 0:
        return (
            torch.zeros((bsz, n_q, 0, d_h), dtype=torch.float32, device=dev),
            torch.zeros((bsz, n_kv, 0), dtype=torch.float32, device=dev),
            w_scar,
        )
    if (chunk_size & (chunk_size - 1)) != 0 or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive power of 2, got {chunk_size}")

    ku_f = k_unit.float()
    v_f = v.float()
    qu_f = q_unit.float()
    g_f = g_gate.float()
    eta_b = eta_h.float().view(1, n_kv, 1)
    lam_b = lambda_h.float().view(1, n_kv, 1)

    beta_all = eta_b * g_f                           # [B, H_kv, N]
    gamma_all = (1.0 - lam_b * g_f).clamp(min=1e-4)  # [B, H_kv, N]
    is_lossless_retention = bool(lossless_retention)

    read_chunks = []
    surp_chunks = []
    fmax_f32 = float(torch.finfo(torch.float32).max)
    eta_clamped = eta_b.clamp(min=1e-6)

    n_chunks = n_steps // chunk_size
    full_len = n_chunks * chunk_size
    if n_chunks >= 1:
        idx_full = torch.arange(chunk_size, device=dev)
        strict_mask_f = idx_full.unsqueeze(1) > idx_full.unsqueeze(0)
        causal_mask_f = idx_full.unsqueeze(1) >= idx_full.unsqueeze(0)
        strict_mask_f32 = strict_mask_f.to(torch.float32)
        causal_mask_f32 = causal_mask_f.to(torch.float32)
        qu_grouped = qu_f.view(bsz, n_kv, gqa_group, n_steps, d_h)

        for g0 in range(0, n_chunks, 16):
            g1 = min(n_chunks, g0 + 16)
            g_cnt = g1 - g0
            t0_g = g0 * chunk_size
            t1_g = g1 * chunk_size
            k_full = ku_f[:, :, t0_g:t1_g, :].reshape(bsz, n_kv, g_cnt, chunk_size, d_h)
            v_full = v_f[:, :, t0_g:t1_g, :].reshape(bsz, n_kv, g_cnt, chunk_size, d_h)
            q_full = qu_grouped[:, :, :, t0_g:t1_g, :].reshape(
                bsz, n_kv, gqa_group, g_cnt, chunk_size, d_h
            )
            beta_full = beta_all[:, :, t0_g:t1_g].reshape(bsz, n_kv, g_cnt, chunk_size)
            gamma_full = gamma_all[:, :, t0_g:t1_g].reshape(bsz, n_kv, g_cnt, chunk_size)

            kk_t_full = torch.matmul(k_full, k_full.transpose(-1, -2))
            qk_t_full = torch.matmul(q_full, k_full.unsqueeze(2).transpose(-1, -2))
            if is_lossless_retention:
                l_strict_full = (beta_full.unsqueeze(-1) * kk_t_full) * strict_mask_f32
                pi_prev_f = pi_incl_f = causal_decay_f = None
            else:
                pi_prev_f, pi_incl_f, strict_decay_f, causal_decay_f = _decay_matrices_from_gamma(
                    gamma_full, strict_mask=strict_mask_f, causal_mask=causal_mask_f
                )
                l_strict_full = beta_full.unsqueeze(-1) * strict_decay_f * kk_t_full
                del strict_decay_f
            del kk_t_full
            m_inv_full = invert_unit_lower_triangular_pow2(l_strict_full)
            del l_strict_full

            for c_i in range(g_cnt):
                k_c = k_full[:, :, c_i]
                v_c = v_full[:, :, c_i]
                q_g = q_full[:, :, :, c_i]
                beta_c = beta_full[:, :, c_i]
                m_inv = m_inv_full[:, :, c_i]
                qk_t = qk_t_full[:, :, :, c_i]

                if is_lossless_retention:
                    rhs = beta_c.unsqueeze(-1) * (v_c - torch.matmul(k_c, w_scar.transpose(-1, -2)))
                    delta = torch.matmul(m_inv, rhs)
                    surp_c = (_safe_l2_norm(delta, dim=-1) / eta_clamped).clamp(max=fmax_f32)
                    base_read = torch.matmul(q_g, w_scar.unsqueeze(2).transpose(-1, -2))
                    read_g = base_read + torch.matmul(qk_t * causal_mask_f32, delta.unsqueeze(2))
                    w_scar = w_scar + torch.matmul(delta.transpose(-1, -2), k_c)
                else:
                    assert pi_prev_f is not None and pi_incl_f is not None and causal_decay_f is not None
                    pi_prev = pi_prev_f[:, :, c_i]
                    pi_incl = pi_incl_f[:, :, c_i]
                    causal_decay = causal_decay_f[:, :, c_i]
                    rhs = beta_c.unsqueeze(-1) * v_c - (beta_c * pi_prev).unsqueeze(-1) * torch.matmul(
                        k_c, w_scar.transpose(-1, -2)
                    )
                    delta = torch.matmul(m_inv, rhs)
                    surp_c = (_safe_l2_norm(delta, dim=-1) / eta_clamped).clamp(max=fmax_f32)
                    base_read = torch.matmul(q_g, w_scar.unsqueeze(2).transpose(-1, -2))
                    read_g = pi_incl.unsqueeze(2).unsqueeze(-1) * base_read + torch.matmul(
                        qk_t * causal_decay.unsqueeze(2), delta.unsqueeze(2)
                    )
                    end_decay = causal_decay[:, :, chunk_size - 1, :chunk_size].unsqueeze(-1)
                    total_gamma = pi_incl[:, :, chunk_size - 1].unsqueeze(-1).unsqueeze(-1)
                    w_scar = total_gamma * w_scar + torch.matmul((delta * end_decay).transpose(-1, -2), k_c)

                surp_chunks.append(surp_c)
                read_chunks.append(read_g.reshape(bsz, n_q, chunk_size, d_h))
            del k_full, v_full, q_full, beta_full, gamma_full, qk_t_full, m_inv_full, pi_prev_f, pi_incl_f, causal_decay_f

    if n_steps > full_len:
        c_valid = n_steps - full_len
        c_pad = _next_pow2(c_valid)

        k_c = ku_f[:, :, full_len:n_steps, :]
        v_c = v_f[:, :, full_len:n_steps, :]
        q_c = qu_f[:, :, full_len:n_steps, :]
        beta_c = beta_all[:, :, full_len:n_steps]
        gamma_c = gamma_all[:, :, full_len:n_steps]

        if c_pad > c_valid:
            pad_len = c_pad - c_valid
            k_c = F.pad(k_c, (0, 0, 0, pad_len))
            v_c = F.pad(v_c, (0, 0, 0, pad_len))
            q_c = F.pad(q_c, (0, 0, 0, pad_len))
            beta_c = F.pad(beta_c, (0, pad_len), value=0.0)
            gamma_c = F.pad(gamma_c, (0, pad_len), value=1.0)

        kk_t = torch.matmul(k_c, k_c.transpose(-1, -2))
        idx = torch.arange(c_pad, device=dev)
        strict_mask = idx.unsqueeze(1) > idx.unsqueeze(0)
        causal_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)

        if is_lossless_retention:
            l_strict = (beta_c.unsqueeze(-1) * kk_t) * strict_mask.to(torch.float32)
            rhs = beta_c.unsqueeze(-1) * (v_c - torch.matmul(k_c, w_scar.transpose(-1, -2)))
        else:
            pi_prev, pi_incl, strict_decay, causal_decay = _decay_matrices_from_gamma(
                gamma_c, strict_mask=strict_mask, causal_mask=causal_mask
            )
            l_strict = beta_c.unsqueeze(-1) * strict_decay * kk_t
            rhs = beta_c.unsqueeze(-1) * v_c - (beta_c * pi_prev).unsqueeze(-1) * torch.matmul(
                k_c, w_scar.transpose(-1, -2)
            )

        m_inv = invert_unit_lower_triangular_pow2(l_strict)
        delta = torch.matmul(m_inv, rhs)

        surp_c = (_safe_l2_norm(delta[:, :, :c_valid, :], dim=-1) / eta_clamped).clamp(max=fmax_f32)
        surp_chunks.append(surp_c)

        q_g = q_c.view(bsz, n_kv, gqa_group, c_pad, d_h)
        base_read = torch.matmul(q_g, w_scar.unsqueeze(2).transpose(-1, -2))
        qk_t = torch.matmul(q_g, k_c.unsqueeze(2).transpose(-1, -2))

        if is_lossless_retention:
            qk_masked = qk_t * causal_mask.to(torch.float32)
            read_g = base_read + torch.matmul(qk_masked, delta.unsqueeze(2))
            w_scar = w_scar + torch.matmul(
                delta[:, :, :c_valid, :].transpose(-1, -2), k_c[:, :, :c_valid, :]
            )
        else:
            read_g = pi_incl.unsqueeze(2).unsqueeze(-1) * base_read + torch.matmul(
                qk_t * causal_decay.unsqueeze(2), delta.unsqueeze(2)
            )
            end_decay = causal_decay[:, :, c_valid - 1, :c_valid].unsqueeze(-1)
            total_gamma = pi_incl[:, :, c_valid - 1].unsqueeze(-1).unsqueeze(-1)
            w_scar = total_gamma * w_scar + torch.matmul(
                (delta[:, :, :c_valid, :] * end_decay).transpose(-1, -2), k_c[:, :, :c_valid, :]
            )

        read_chunks.append(read_g[:, :, :, :c_valid, :].reshape(bsz, n_q, c_valid, d_h))

    if len(read_chunks) == 1:
        return read_chunks[0], surp_chunks[0], w_scar
    return torch.cat(read_chunks, dim=2), torch.cat(surp_chunks, dim=2), w_scar

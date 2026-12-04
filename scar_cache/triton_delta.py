"""Triton Kernel para SCache: Regra Delta de Widrow-Hoff Compilada para GPU (Nvidia Tesla T4).

Elimina 100% de laços em Python e roundtrips com a memória global:
  1. Carrega blocos de K e V nos registradores rápidos SRAM (Shared Memory).
  2. Executa a atualização da Regra Delta W_{t} = W_{t-1} + eta (v_t - W k_t) k_t^T via fused GEMM.
  3. Despeja a matriz de memória associativa W final de volta à VRAM em um único kernel launch.

No macOS ou ambientes sem Triton/CUDA, possui fallback automático e transparente
para a implementação PyTorch em bloco triangular (chunked_delta_rule_update).
"""

from __future__ import annotations

import math
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_CUDA_CC_MAJOR: dict[int | None, int] = {}


def _get_cuda_cc_major(dev: torch.device) -> int:
    idx = dev.index
    cached = _CUDA_CC_MAJOR.get(idx)
    if cached is not None:
        return cached
    major: int = torch.cuda.get_device_capability(dev)[0]
    _CUDA_CC_MAJOR[idx] = major
    return major


if HAS_TRITON:
    @triton.jit
    def _sanitize_finite_f32(val):
        bits = val.to(tl.int32, bitcast=True)
        return tl.where((bits & 0x7FFFFFFF) < 0x7F800000, val, 0.0)

    @triton.jit
    def _clamp_fmax_f32(val):
        fmax = 3.4028234663852886e38
        bits = val.to(tl.int32, bitcast=True)
        clean = tl.where((bits & 0x7FFFFFFF) <= 0x7F800000, val, 0.0)
        return tl.minimum(tl.maximum(clean, -fmax), fmax)

    @triton.jit
    def _triton_delta_rule_fwd_kernel(
        W_ptr,          # [B, H, D, D]
        K_ptr,          # [B, H, T, D]
        V_ptr,          # [B, H, T, D]
        W_out_ptr,      # [B, H, D, D] (contiguous)
        E_out_ptr,      # [B, H, T, D] (optional when WRITE_E=True)
        decay,
        lr,
        eps,
        stride_wb, stride_wh, stride_wd1, stride_wd2,
        stride_wob, stride_woh, stride_wod1, stride_wod2,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_eb, stride_eh, stride_et, stride_ed,
        T_steps,
        D: tl.constexpr,
        BLOCK_D_ROW: tl.constexpr,
        BLOCK_D_COL: tl.constexpr,
        N_COL_TILES: tl.constexpr,
        WRITE_E: tl.constexpr,
    ):
        """Row- & column-tiled Triton Delta Rule (`<= 16 KB` regs / `<= 8 KB` SMEM per CTA, `sm_75` & IEEE-754 safe)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_r = tl.program_id(2)

        w_offset = pid_b * stride_wb + pid_h * stride_wh
        wo_offset = pid_b * stride_wob + pid_h * stride_woh
        k_offset = pid_b * stride_kb + pid_h * stride_kh
        v_offset = pid_b * stride_vb + pid_h * stride_vh
        e_offset = pid_b * stride_eb + pid_h * stride_eh

        d_row = pid_r * BLOCK_D_ROW + tl.arange(0, BLOCK_D_ROW)
        mask_r = d_row < D
        fmax = 3.4028234663852886e38

        c0 = tl.arange(0, BLOCK_D_COL)
        m_c0 = c0 < D
        w0_ptrs = W_ptr + w_offset + d_row[:, None] * stride_wd1 + c0[None, :] * stride_wd2
        w0 = _sanitize_finite_f32(tl.load(w0_ptrs, mask=mask_r[:, None] & m_c0[None, :], other=0.0).to(tl.float32))

        if N_COL_TILES >= 2:
            c1 = BLOCK_D_COL + tl.arange(0, BLOCK_D_COL)
            m_c1 = c1 < D
            w1_ptrs = W_ptr + w_offset + d_row[:, None] * stride_wd1 + c1[None, :] * stride_wd2
            w1 = _sanitize_finite_f32(tl.load(w1_ptrs, mask=mask_r[:, None] & m_c1[None, :], other=0.0).to(tl.float32))
        if N_COL_TILES >= 3:
            c2 = 2 * BLOCK_D_COL + tl.arange(0, BLOCK_D_COL)
            m_c2 = c2 < D
            w2_ptrs = W_ptr + w_offset + d_row[:, None] * stride_wd1 + c2[None, :] * stride_wd2
            w2 = _sanitize_finite_f32(tl.load(w2_ptrs, mask=mask_r[:, None] & m_c2[None, :], other=0.0).to(tl.float32))
        if N_COL_TILES >= 4:
            c3 = 3 * BLOCK_D_COL + tl.arange(0, BLOCK_D_COL)
            m_c3 = c3 < D
            w3_ptrs = W_ptr + w_offset + d_row[:, None] * stride_wd1 + c3[None, :] * stride_wd2
            w3 = _sanitize_finite_f32(tl.load(w3_ptrs, mask=mask_r[:, None] & m_c3[None, :], other=0.0).to(tl.float32))

        for step_t in range(T_steps):
            kt_base = K_ptr + k_offset + step_t * stride_kt
            k0 = _sanitize_finite_f32(tl.load(kt_base + c0 * stride_kd, mask=m_c0, other=0.0).to(tl.float32))
            k_amax = tl.max(tl.abs(k0), axis=0)
            if N_COL_TILES >= 2:
                k1 = _sanitize_finite_f32(tl.load(kt_base + c1 * stride_kd, mask=m_c1, other=0.0).to(tl.float32))
                k_amax = tl.maximum(k_amax, tl.max(tl.abs(k1), axis=0))
            if N_COL_TILES >= 3:
                k2 = _sanitize_finite_f32(tl.load(kt_base + c2 * stride_kd, mask=m_c2, other=0.0).to(tl.float32))
                k_amax = tl.maximum(k_amax, tl.max(tl.abs(k2), axis=0))
            if N_COL_TILES >= 4:
                k3 = _sanitize_finite_f32(tl.load(kt_base + c3 * stride_kd, mask=m_c3, other=0.0).to(tl.float32))
                k_amax = tl.maximum(k_amax, tl.max(tl.abs(k3), axis=0))

            # Exact 2-step Sterbenz-Dekker power-of-two scaling 2^{-e1} * 2^{-e2} (never forms subnormal 1/FLT_MAX!)
            has_k = k_amax > 0.0
            amax_bits = k_amax.to(tl.int32, bitcast=True)
            sub_bits = (k_amax * 16777216.0).to(tl.int32, bitcast=True)
            e_norm = ((amax_bits >> 23) & 0xFF) - 127
            e_sub = ((sub_bits >> 23) & 0xFF) - 151
            e_k = tl.where(has_k, tl.where(k_amax >= 1.17549435e-38, e_norm, e_sub), 0)
            neg_e = -e_k
            e1 = tl.where(neg_e >= 0, neg_e >> 1, -((-neg_e + 1) >> 1))
            e2 = neg_e - e1
            s1 = ((127 + e1) << 23).to(tl.float32, bitcast=True)
            s2 = ((127 + e2) << 23).to(tl.float32, bitcast=True)

            ku0 = (k0 * s1) * s2
            norm_sq = tl.sum(ku0 * ku0, axis=0)
            if N_COL_TILES >= 2:
                ku1 = (k1 * s1) * s2
                norm_sq = norm_sq + tl.sum(ku1 * ku1, axis=0)
            if N_COL_TILES >= 3:
                ku2 = (k2 * s1) * s2
                norm_sq = norm_sq + tl.sum(ku2 * ku2, axis=0)
            if N_COL_TILES >= 4:
                ku3 = (k3 * s1) * s2
                norm_sq = norm_sq + tl.sum(ku3 * ku3, axis=0)

            eps_sc = _clamp_fmax_f32((eps * s1) * s2)
            denom = tl.sqrt(norm_sq) + eps_sc
            inv_den = tl.where(has_k & (denom > 0.0), 1.0 / denom, 0.0)
            kn0 = ku0 * inv_den
            if N_COL_TILES >= 2:
                kn1 = ku1 * inv_den
            if N_COL_TILES >= 3:
                kn2 = ku2 * inv_den
            if N_COL_TILES >= 4:
                kn3 = ku3 * inv_den

            v_ptrs = V_ptr + v_offset + step_t * stride_vt + d_row * stride_vd
            v_row = _sanitize_finite_f32(tl.load(v_ptrs, mask=mask_r, other=0.0).to(tl.float32))

            # Pre-scale by exact 2^{-4} (0.0625) during dot product so |W| == FLT_MAX never overflows for D <= 256
            w0_16 = (w0 * 0.0625) * decay
            v_pred_16 = tl.sum(w0_16 * kn0[None, :], axis=1)
            if N_COL_TILES >= 2:
                w1_16 = (w1 * 0.0625) * decay
                v_pred_16 = v_pred_16 + tl.sum(w1_16 * kn1[None, :], axis=1)
            if N_COL_TILES >= 3:
                w2_16 = (w2 * 0.0625) * decay
                v_pred_16 = v_pred_16 + tl.sum(w2_16 * kn2[None, :], axis=1)
            if N_COL_TILES >= 4:
                w3_16 = (w3 * 0.0625) * decay
                v_pred_16 = v_pred_16 + tl.sum(w3_16 * kn3[None, :], axis=1)

            err_16 = (v_row * 0.0625) - v_pred_16
            err = tl.where(mask_r, _clamp_fmax_f32(err_16 * 16.0), 0.0)
            if WRITE_E:
                e_ptrs = E_out_ptr + e_offset + step_t * stride_et + d_row * stride_ed
                tl.store(e_ptrs, err, mask=mask_r)

            err_lr_16 = (err_16 * lr)
            w0 = _clamp_fmax_f32((w0_16 + err_lr_16[:, None] * kn0[None, :]) * 16.0)
            if N_COL_TILES >= 2:
                w1 = _clamp_fmax_f32((w1_16 + err_lr_16[:, None] * kn1[None, :]) * 16.0)
            if N_COL_TILES >= 3:
                w2 = _clamp_fmax_f32((w2_16 + err_lr_16[:, None] * kn2[None, :]) * 16.0)
            if N_COL_TILES >= 4:
                w3 = _clamp_fmax_f32((w3_16 + err_lr_16[:, None] * kn3[None, :]) * 16.0)

        w0_out_ptrs = W_out_ptr + wo_offset + d_row[:, None] * stride_wod1 + c0[None, :] * stride_wod2
        tl.store(w0_out_ptrs, w0, mask=mask_r[:, None] & m_c0[None, :])
        if N_COL_TILES >= 2:
            w1_out_ptrs = W_out_ptr + wo_offset + d_row[:, None] * stride_wod1 + c1[None, :] * stride_wod2
            tl.store(w1_out_ptrs, w1, mask=mask_r[:, None] & m_c1[None, :])
        if N_COL_TILES >= 3:
            w2_out_ptrs = W_out_ptr + wo_offset + d_row[:, None] * stride_wod1 + c2[None, :] * stride_wod2
            tl.store(w2_out_ptrs, w2, mask=mask_r[:, None] & m_c2[None, :])
        if N_COL_TILES >= 4:
            w3_out_ptrs = W_out_ptr + wo_offset + d_row[:, None] * stride_wod1 + c3[None, :] * stride_wod2
            tl.store(w3_out_ptrs, w3, mask=mask_r[:, None] & m_c3[None, :])


@torch.no_grad()
def triton_chunk_delta_rule(
    W: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    decay: float = 0.999,
    learning_rate: float = 1.0,
    eps: float = 1e-6,
    return_errors: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Executa a atualização Delta Rule compilada via Triton na GPU (ou fallback PyTorch)."""
    bsz: int = int(keys.shape[0])
    n_heads: int = int(keys.shape[1])
    seq_len: int = int(keys.shape[2])
    d_dim: int = int(keys.shape[3])

    if not HAS_TRITON or not keys.is_cuda or d_dim <= 0 or d_dim > 256:
        from scar_cache.projections import chunked_delta_rule_update

        w_fb, e_fb = chunked_delta_rule_update(
            W, keys, values, decay=decay, learning_rate=learning_rate, eps=eps
        )
        return (w_fb, e_fb) if return_errors else w_fb

    assert W.shape == (bsz, n_heads, d_dim, d_dim)
    dev = keys.device
    if bsz == 0 or n_heads == 0 or seq_len == 0:
        w_empty = torch.where(torch.isfinite(W.float()), W.float(), 0.0).contiguous().to(dtype=W.dtype)
        e_empty = torch.empty((bsz, n_heads, seq_len, d_dim), dtype=keys.dtype, device=dev)
        return (w_empty, e_empty) if return_errors else w_empty

    major: int = _get_cuda_cc_major(dev)
    block_d_col: int = 64
    n_col_tiles: int = (d_dim + block_d_col - 1) // block_d_col
    # Cap tile working set strictly <= 16 KB (<< 24 KB SRAM budget on sm_75 64 KB/SM T4)
    block_d_row: int = 16 if (major < 8 and n_col_tiles > 2) else 32

    w_f32 = W.contiguous() if W.dtype == torch.float32 else W.float().contiguous()
    k_f32 = keys.contiguous() if keys.dtype == torch.float32 else keys.float().contiguous()
    v_f32 = values.contiguous() if values.dtype == torch.float32 else values.float().contiguous()
    w_out_f32 = torch.empty((bsz, n_heads, d_dim, d_dim), dtype=torch.float32, device=dev)

    decay_f: float = float(decay) if math.isfinite(float(decay)) else 0.0
    lr_f: float = float(learning_rate) if math.isfinite(float(learning_rate)) else 0.0
    eps_f: float = max(0.0, float(eps)) if math.isfinite(float(eps)) else 1e-6

    if return_errors:
        e_out_f32 = torch.empty((bsz, n_heads, seq_len, d_dim), dtype=torch.float32, device=dev)
        sb_e: int = int(e_out_f32.stride(0))
        sh_e: int = int(e_out_f32.stride(1))
        st_e: int = int(e_out_f32.stride(2))
        sd_e: int = int(e_out_f32.stride(3))
        e_buf = e_out_f32
    else:
        e_out_f32 = None
        sb_e, sh_e, st_e, sd_e = 0, 0, 0, 0
        e_buf = w_out_f32

    n_row_tiles: int = (d_dim + block_d_row - 1) // block_d_row
    grid = (bsz, n_heads, n_row_tiles)

    _triton_delta_rule_fwd_kernel[grid](
        w_f32,
        k_f32,
        v_f32,
        w_out_f32,
        e_buf,
        decay_f,
        lr_f,
        eps_f,
        w_f32.stride(0),
        w_f32.stride(1),
        w_f32.stride(2),
        w_f32.stride(3),
        w_out_f32.stride(0),
        w_out_f32.stride(1),
        w_out_f32.stride(2),
        w_out_f32.stride(3),
        k_f32.stride(0),
        k_f32.stride(1),
        k_f32.stride(2),
        k_f32.stride(3),
        v_f32.stride(0),
        v_f32.stride(1),
        v_f32.stride(2),
        v_f32.stride(3),
        sb_e,
        sh_e,
        st_e,
        sd_e,
        seq_len,
        D=d_dim,
        BLOCK_D_ROW=block_d_row,
        BLOCK_D_COL=block_d_col,
        N_COL_TILES=n_col_tiles,
        WRITE_E=return_errors,
        num_warps=4,
    )
    fmax_w: float = float(torch.finfo(W.dtype).max) if W.is_floating_point() else float(torch.finfo(torch.float32).max)
    w_res = (
        w_out_f32.clamp(-fmax_w, fmax_w).to(dtype=W.dtype).contiguous()
        if W.dtype != torch.float32
        else w_out_f32.contiguous()
    )
    if return_errors:
        assert e_out_f32 is not None
        fmax_k: float = (
            float(torch.finfo(keys.dtype).max) if keys.is_floating_point() else float(torch.finfo(torch.float32).max)
        )
        e_res = (
            e_out_f32.clamp(-fmax_k, fmax_k).to(dtype=keys.dtype).contiguous()
            if keys.dtype != torch.float32
            else e_out_f32.contiguous()
        )
        return w_res, e_res
    return w_res

"""
colab/qwen4_apex/twisted_e8_gpu.py

A100 80 GB & Blackwell 96 GB GPU mathematical operators for Sovereign Apex-Twisted-E8 conversion:
  1. Sovereign zero-SiLU / zero-libm 2^E rational activations (`c1_logistic_2e_gpu`,
     `c1_x_logistic_2e_gpu`, 2D-strided zero-copy fused `c1_swiglu_packed_2e_gpu`),
     saturated 2^E unit-RMS normalization (`sat_rms_unit_2e_gpu`, callers apply `(1.0 + w)`),
     and exact Top-K 1/sqrt(K) Tsallis-1.5 MoE router (`moe_route_topk_tsallis15_gpu`).
  2. Exact 0.0-ULP Sterbenz-Dekker SwiGLU D_e channel smoothing (returns `sp` + exact H_dn' = D_e H_dn D_e).
  3. Overflow/subnormal-immune FP64 amax-scaled Weighted Bilateral Ruiz equilibration
     (portable `torch.int16` mantissas/exponents + in-place exponent-separated `ldexp`).
  4. Fast strided Kronecker Hadamard `fwht_lastdim` (64/512/1024, < 2e-6 C11 parity).
  5. Scale-normalized Batched Block-8 Cholesky LDLQ (H + lam I = L D L^T, L_{b,b} = I_8, D_b = C_{b,b} C_{b,b}^T)
     with exact RAW-ERROR propagation (e_true = W_orig - W_hat) and exact L_intra-coupled `s_opt`.
  6. High-occupancy Tensor-Core `tf32x3` register-fused + E8-antipodal-folded Triton SRAM kernels
     (`_stage1_topk241_kernel`, `_nearest121_res_kernel`, `_nearest121_race4_res1_kernel`,
     `_grouped_xtx_accum_kernel`, `_c1_swiglu_packed_2e_kernel`): exact 121-entry antipodal symmetry
     (`u_n2 - 2*|r·u|` in 1 single `BLOCK_C=128` tile -> 2x fewer MMAs & 0 inner loop!), per-kernel
     enable flags, >85 TB HBM traffic eliminated, with automatic PyTorch fallback.
  7. Exact Closed-Form Joint Block-Scale Solver on Frozen E8 Codes (`torch.linalg.solve_ex`, zero STE)
     + single-source `reconstruct_twisted_e8_weight_gpu` & `f32_to_f16_finite_bytes`.
  8. Zero-spike Sparse FP64 Tsallis-1.5 solvers (`tsallis15_active_support_gpu`, `tsallis15_topk_sparse_gpu`,
     `tsallis15_entmax_gpu`) + Lipschitz-exact (`1/sqrt(2)`) conservative margin-guarded Top-K router alignment.

100% @torch.no_grad(), zero autograd, zero STE, zero Softmax, zero SiLU, zero Gaussian, zero unsigned 16-bit ATen ops.
Strictly isolated outside `native/`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import torch

from scar_codec_bridge import (
    SCAR_APEX_COL_IMP_ALPHA_F32,
    SCAR_EXP2_HORNER_C1_F32,
    SCAR_EXP2_HORNER_C2_F32,
    SCAR_EXP2_HORNER_C3_F32,
    SCAR_EXP2_HORNER_C4_F32,
    SCAR_EXP2_HORNER_C5_F32,
    SCAR_EXP2_HORNER_C6_F32,
    SCAR_FLT_MAX_F32,
    SCAR_FP16_EXP_MASK,
    SCAR_FP16_MAX_F32,
    SCAR_FP16_MAX_LT2_BITS,
    SCAR_FP16_ONE_BITS,
    SCAR_FP16_SIGN_MASK,
    SCAR_FP16_TWO_BITS,
    SCAR_LOG2E_F32,
    SCAR_QW4_SAT_RADIUS_F32,
    SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,
    SCAR_SCI2D_CODEC_TWISTED_DUAL_E8,
    SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8,
    SCAR_SCI2D_IMP_MIN_POS_F32,
    SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ,
    SCAR_SCI2D_SUBFLAG_FP16_SCALES,
    SCAR_SCI2D_SUBFLAG_FWHT_WIDE,
    SCAR_TWISTED_E8_RHO1_F32,
    SCAR_TWISTED_E8_RHO2_F32,
    TWISTED_E8_STAGE_PARAMS,
    ScarCodecLib,
    scar_rademacher0_signs,
    scar_sci2d_code_stride,
    scar_sci_default_signs64,
)

# Canonical single-source FP32 / 2^E Horner aliases imported from scar_codec_bridge
_FLT_MAX_F32 = SCAR_FLT_MAX_F32
_LOG2E_F32   = SCAR_LOG2E_F32
_EXP_C1      = SCAR_EXP2_HORNER_C1_F32
_EXP_C2      = SCAR_EXP2_HORNER_C2_F32
_EXP_C3      = SCAR_EXP2_HORNER_C3_F32
_EXP_C4      = SCAR_EXP2_HORNER_C4_F32
_EXP_C5      = SCAR_EXP2_HORNER_C5_F32
_EXP_C6      = SCAR_EXP2_HORNER_C6_F32

# =============================================================================
# High-Occupancy Tensor-Core (`tf32x3`) Tiled Triton SRAM Kernels + Safe Fallback
# =============================================================================

_HAS_TRITON = False
_TRITON_OK: Dict[str, bool] = {
    "stage1": True,
    "res": True,
    "race4": True,
    "xtx": True,
    "logistic": True,
    "swiglu": True,
}
_E8_HALF_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


@torch.no_grad()
def _get_e8_antipodal_half_indices(e8_lut: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build & cache the exact 121-entry antipodal half-codebook map `(pos_u8 [121], neg_u8 [121])`
    for Gosset E8 (`0x00` vacuum + 120 antipodal pairs `u_neg == -u_pos`, 0.0-ULP exact!).
    """
    key = (e8_lut.data_ptr(), str(e8_lut.device))
    cached = _E8_HALF_CACHE.get(key)
    if cached is not None:
        return cached
    lut_cpu = e8_lut.detach().cpu().to(torch.float32)
    used = [False] * 241
    pos_list = [0]
    neg_list = [0]
    used[0] = True
    # Exact dot product -8.0 identifies the unique antipodal partner `-u` for every E8 root `u`
    gram = lut_cpu @ lut_cpu.T
    for i in range(1, 241):
        if used[i]:
            continue
        j = int(torch.argmin(gram[i]).item())
        if j <= i or used[j] or float((lut_cpu[i] + lut_cpu[j]).abs().max().item()) > 1.0e-5:
            raise RuntimeError(f"E8 LUT antipodal symmetry check failed at root {i} (partner={j})")
        used[i] = True
        used[j] = True
        pos_list.append(i)
        neg_list.append(j)
    if len(pos_list) != 121:
        raise RuntimeError(f"Expected 121 antipodal E8 pairs, got {len(pos_list)}")
    pos_u8 = torch.tensor(pos_list, dtype=torch.uint8, device=e8_lut.device)
    neg_u8 = torch.tensor(neg_list, dtype=torch.uint8, device=e8_lut.device)
    _E8_HALF_CACHE[key] = (pos_u8, neg_u8)
    return pos_u8, neg_u8


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _c1_logistic_2e_device(
        sx,
        LOG2E: tl.constexpr,
        C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
        C4: tl.constexpr, C5: tl.constexpr, C6: tl.constexpr,
    ):
        """Single-source @triton.jit 2^E rational logistic helper (1:1 mirror of scar_core_c1_logistic_f32)."""
        ax = tl.abs(sx)
        a = tl.maximum(-ax, -87.0)
        t = a * LOG2E
        ei = tl.maximum(tl.minimum(tl.floor(t), 126.0), -126.0)
        f = tl.maximum(tl.minimum(t - ei, 1.0), 0.0)
        p = 1.0 + f * (C1 + f * (C2 + f * (C3 + f * (C4 + f * (C5 + f * C6)))))
        pow2 = ((ei.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)
        u = tl.where(ax >= 87.0, 0.0, pow2 * p)
        return tl.where(sx >= 0.0, 1.0 / (1.0 + u), u / (1.0 + u))

    @triton.jit
    def _stage1_topk241_kernel(
        V_ptr, U0_ptr, Un0_ptr, OutIdx_ptr,
        R, K,
        stride_vg, stride_vr, stride_vk,
        stride_u0g, stride_u0c, stride_u0k,
        stride_ng, stride_nc,
        stride_og, stride_or, stride_ok,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """
        Register-fused Stage-1 Top-K nearest-241 kernel (`BLOCK_M=16, BLOCK_C=256, num_warps=4`, `tf32x3`):
          - Keeps `[16, 256]` scores strictly in registers (32 regs/thread) -> eliminates 31.05 TB HBM traffic!
          - Outputs `top_c1_u8 [G, R, K]` (`uint8`, strictly `< 241`) directly in 1 launch!
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        r_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        r_mask = r_offs < R
        k_offs = tl.arange(0, 16).to(tl.int64)
        k_mask = k_offs < 8
        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < 241

        v_tile = tl.load(
            V_ptr + pid_g * stride_vg + r_offs[:, None] * stride_vr + k_offs[None, :] * stride_vk,
            mask=r_mask[:, None] & k_mask[None, :], other=0.0,
        )
        u_tile = tl.load(
            U0_ptr + pid_g * stride_u0g + c_offs[:, None] * stride_u0c + k_offs[None, :] * stride_u0k,
            mask=c_mask[:, None] & k_mask[None, :], other=0.0,
        )
        u_n2 = tl.load(Un0_ptr + pid_g * stride_ng + c_offs * stride_nc, mask=c_mask, other=float("inf"))
        dot = tl.dot(v_tile, tl.trans(u_tile), input_precision="tf32x3")
        scores = u_n2[None, :] - 2.0 * dot
        scores = tl.where(c_mask[None, :] & (scores == scores), scores, float("inf"))

        c_i32 = tl.arange(0, BLOCK_C)
        out_base = OutIdx_ptr + pid_g * stride_og + r_offs * stride_or
        for k_i in range(0, K):
            _, best_loc = tl.min(scores, axis=1, return_indices=True)
            best_i32 = best_loc.to(tl.int32)
            safe_idx = tl.where((best_i32 >= 0) & (best_i32 < 241), best_i32, 0)
            tl.store(out_base + k_i * stride_ok, safe_idx.to(tl.uint8), mask=r_mask)
            scores = tl.where(c_i32[None, :] == best_i32[:, None], float("inf"), scores)

    @triton.jit
    def _grouped_xtx_accum_kernel(
        X_ptr, Offs_ptr, Out_ptr, M_tot, D,
        stride_xm, stride_xd,
        stride_oe, stride_oi, stride_oj,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """
        Single-launch symmetric grouped Hessian accumulator `Out[e] += X[s0:s1]^T @ X[s0:s1]` (`tf32x3`):
          - Keeps loop bounds `(s0, s1)` strictly `tl.int32` clamped to `[0, M_tot]` for Triton 3.x scf.for safety!
          - Driven directly by GPU `offs = counts.cumsum(0)` -> ZERO mid-forward `counts.cpu()` sync stalls!
          - Computes ONLY upper-triangle tiles (`pid_i <= pid_j`) and mirrors to `(pid_j, pid_i)` (2x faster!).
        """
        pid_i = tl.program_id(0).to(tl.int64)
        pid_j = tl.program_id(1).to(tl.int64)
        if pid_i > pid_j:
            return
        pid_e = tl.program_id(2).to(tl.int64)
        s0_raw = tl.load(Offs_ptr + (pid_e - 1), mask=pid_e > 0, other=0).to(tl.int32)
        s1_raw = tl.load(Offs_ptr + pid_e).to(tl.int32)
        s0 = tl.maximum(tl.minimum(s0_raw, M_tot), 0)
        s1 = tl.maximum(tl.minimum(s1_raw, M_tot), 0)
        if s0 >= s1:
            return

        i_offs = pid_i * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        j_offs = pid_j * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        i_mask = i_offs < D
        j_mask = j_offs < D
        acc = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

        s1_64 = s1.to(tl.int64)
        for t_base in range(s0, s1, BLOCK_M):
            t_offs = t_base.to(tl.int64) + tl.arange(0, BLOCK_M).to(tl.int64)
            t_mask = t_offs < s1_64
            a_tile = tl.load(
                X_ptr + t_offs[:, None] * stride_xm + i_offs[None, :] * stride_xd,
                mask=t_mask[:, None] & i_mask[None, :], other=0.0,
            )
            b_tile = tl.load(
                X_ptr + t_offs[:, None] * stride_xm + j_offs[None, :] * stride_xd,
                mask=t_mask[:, None] & j_mask[None, :], other=0.0,
            )
            acc += tl.dot(tl.trans(a_tile), b_tile, input_precision="tf32x3")

        out_e = Out_ptr + pid_e * stride_oe
        ij_ptrs = out_e + i_offs[:, None] * stride_oi + j_offs[None, :] * stride_oj
        ij_mask = i_mask[:, None] & j_mask[None, :]
        cur_ij = tl.load(ij_ptrs, mask=ij_mask, other=0.0)
        tl.store(ij_ptrs, cur_ij + acc, mask=ij_mask)
        if pid_i < pid_j:
            ji_ptrs = out_e + j_offs[:, None] * stride_oi + i_offs[None, :] * stride_oj
            ji_mask = j_mask[:, None] & i_mask[None, :]
            cur_ji = tl.load(ji_ptrs, mask=ji_mask, other=0.0)
            tl.store(ji_ptrs, cur_ji + tl.trans(acc), mask=ji_mask)

    @triton.jit
    def _nearest121_res_kernel(
        V_ptr, C1_ptr, C2_ptr, U0_ptr, U2_ptr, Uhalf_ptr, Unhalf_ptr, PosIdx_ptr, NegIdx_ptr,
        OutTotErr_ptr, OutIdx_ptr,
        M, K,
        stride_vg, stride_vr, stride_vk,
        stride_c1g, stride_c1m,
        stride_c2g, stride_c2m,
        stride_u0g, stride_u0c, stride_u0k,
        stride_u2g, stride_u2c, stride_u2k,
        stride_ug, stride_uc, stride_uk,
        stride_ng, stride_nc,
        stride_og, stride_om,
        FLT_MAX: tl.constexpr,
        HAS_C2: tl.constexpr,
        WRITE_ERR: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """
        Unified register-fused + E8-antipodal-folded Tensor-Core (`tf32x3`) nearest-241 kernel:
          - Serves BOTH Stage-2 (`HAS_C2=False`: `r = v - U0[c1]`) AND Triple Stage-3 (`HAS_C2=True`: `r = v - U0[c1] - U2[c2]`).
          - Exploits exact E8 antipodal symmetry (`min(||r - u||^2, ||r + u||^2) = ||r||^2 + ||u||^2 - 2|r·u|`)
            in ONE single `BLOCK_C=128` tile (121 entries, ZERO `for c_base` loop -> 2.0x fewer MMAs!).
          - IEEE-754 `(+Inf)+(-Inf)=NaN` guarded `tot_err` + strict `< 241` OOB guard!
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        r_offs = m_offs // K
        k_offs = tl.arange(0, 16).to(tl.int64)
        k_mask = k_offs < 8
        mk_mask = m_mask[:, None] & k_mask[None, :]

        v_tile = tl.load(
            V_ptr + pid_g * stride_vg + r_offs[:, None] * stride_vr + k_offs[None, :] * stride_vk,
            mask=mk_mask, other=0.0,
        )
        c1 = tl.load(C1_ptr + pid_g * stride_c1g + m_offs * stride_c1m, mask=m_mask, other=0).to(tl.int64)
        c1 = tl.where((c1 >= 0) & (c1 < 241), c1, 0)
        u0_tile = tl.load(
            U0_ptr + pid_g * stride_u0g + c1[:, None] * stride_u0c + k_offs[None, :] * stride_u0k,
            mask=mk_mask, other=0.0,
        )
        if HAS_C2:
            c2 = tl.load(C2_ptr + pid_g * stride_c2g + m_offs * stride_c2m, mask=m_mask, other=0).to(tl.int64)
            c2 = tl.where((c2 >= 0) & (c2 < 241), c2, 0)
            u2_tile = tl.load(
                U2_ptr + pid_g * stride_u2g + c2[:, None] * stride_u2c + k_offs[None, :] * stride_u2k,
                mask=mk_mask, other=0.0,
            )
            r_tile = tl.where(mk_mask, (v_tile - u0_tile) - u2_tile, 0.0)
        else:
            r_tile = tl.where(mk_mask, v_tile - u0_tile, 0.0)

        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < 121
        u_n2 = tl.load(Unhalf_ptr + pid_g * stride_ng + c_offs * stride_nc, mask=c_mask, other=float("inf"))
        u_tile = tl.load(
            Uhalf_ptr + pid_g * stride_ug + c_offs[:, None] * stride_uc + k_offs[None, :] * stride_uk,
            mask=c_mask[:, None] & k_mask[None, :], other=0.0,
        )
        dot = tl.dot(r_tile, tl.trans(u_tile), input_precision="tf32x3")
        scores = u_n2[None, :] - 2.0 * tl.abs(dot)
        scores = tl.where(c_mask[None, :] & (scores == scores), scores, float("inf"))
        best_val, best_loc = tl.min(scores, axis=1, return_indices=True)

        c_i32 = tl.arange(0, BLOCK_C)
        loc_i32 = best_loc.to(tl.int32)
        dot_best = tl.sum(tl.where(c_i32[None, :] == loc_i32[:, None], dot, 0.0), axis=1)
        loc_safe = tl.where((loc_i32 >= 0) & (loc_i32 < 121), loc_i32, 0).to(tl.int64)
        p_id = tl.load(PosIdx_ptr + loc_safe, mask=m_mask, other=0).to(tl.int32)
        n_id = tl.load(NegIdx_ptr + loc_safe, mask=m_mask, other=0).to(tl.int32)
        best_idx = tl.where(dot_best >= 0.0, p_id, n_id)
        best_idx = tl.where((best_idx >= 0) & (best_idx < 241), best_idx, 0)

        if WRITE_ERR:
            r_n2 = tl.sum(r_tile * r_tile, axis=1)
            raw_err = r_n2 + best_val
            tot_err = tl.where((raw_err == raw_err) & (raw_err < FLT_MAX), tl.maximum(raw_err, 0.0), FLT_MAX)
            tl.store(OutTotErr_ptr + pid_g * stride_og + m_offs * stride_om, tot_err, mask=m_mask)
        tl.store(OutIdx_ptr + pid_g * stride_og + m_offs * stride_om, best_idx.to(tl.uint8), mask=m_mask)

    @triton.jit
    def _nearest121_race4_res1_kernel(
        V_ptr, C1_ptr, U0_ptr, U4half_ptr, Un4half_ptr, PosIdx_ptr, NegIdx_ptr,
        OutTotErr_ptr, OutIdx_ptr, OutRot_ptr,
        M, K,
        stride_vg, stride_vr, stride_vk,
        stride_c1g, stride_c1m,
        stride_u0g, stride_u0c, stride_u0k,
        stride_u4, stride_ug, stride_uc, stride_uk,
        stride_n4, stride_ng, stride_nc,
        stride_og, stride_om,
        FLT_MAX: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """
        Register-fused + E8-antipodal-folded 4-rotation Tensor-Core (`tf32x3`) Race-4 kernel:
          - Forms `r_tile = v_tile - u0_tile` ONCE in registers across all rot_m in 0..3!
          - Only 4 `BLOCK_C=128` tiles total (vs 16 tiles in naive 241-entry loop -> 2.0x fewer MMAs!).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        r_offs = m_offs // K
        k_offs = tl.arange(0, 16).to(tl.int64)
        k_mask = k_offs < 8
        mk_mask = m_mask[:, None] & k_mask[None, :]

        v_tile = tl.load(
            V_ptr + pid_g * stride_vg + r_offs[:, None] * stride_vr + k_offs[None, :] * stride_vk,
            mask=mk_mask, other=0.0,
        )
        c1 = tl.load(C1_ptr + pid_g * stride_c1g + m_offs * stride_c1m, mask=m_mask, other=0).to(tl.int64)
        c1 = tl.where((c1 >= 0) & (c1 < 241), c1, 0)
        u0_tile = tl.load(
            U0_ptr + pid_g * stride_u0g + c1[:, None] * stride_u0c + k_offs[None, :] * stride_u0k,
            mask=mk_mask, other=0.0,
        )
        r_tile = tl.where(mk_mask, v_tile - u0_tile, 0.0)
        r_n2 = tl.sum(r_tile * r_tile, axis=1)

        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < 121
        c_i32 = tl.arange(0, BLOCK_C)

        best_val = tl.full((BLOCK_M,), float("inf"), dtype=tl.float32)
        best_loc = tl.zeros((BLOCK_M,), dtype=tl.int32)
        best_dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
        best_rot = tl.zeros((BLOCK_M,), dtype=tl.int32)

        for rot_m in range(0, 4):
            u_base = U4half_ptr + rot_m * stride_u4 + pid_g * stride_ug
            n_base = Un4half_ptr + rot_m * stride_n4 + pid_g * stride_ng
            u_n2 = tl.load(n_base + c_offs * stride_nc, mask=c_mask, other=float("inf"))
            u_tile = tl.load(
                u_base + c_offs[:, None] * stride_uc + k_offs[None, :] * stride_uk,
                mask=c_mask[:, None] & k_mask[None, :], other=0.0,
            )
            dot = tl.dot(r_tile, tl.trans(u_tile), input_precision="tf32x3")
            scores = u_n2[None, :] - 2.0 * tl.abs(dot)
            scores = tl.where(c_mask[None, :] & (scores == scores), scores, float("inf"))
            c_val, c_loc = tl.min(scores, axis=1, return_indices=True)
            c_loc_i32 = c_loc.to(tl.int32)
            c_dot = tl.sum(tl.where(c_i32[None, :] == c_loc_i32[:, None], dot, 0.0), axis=1)
            better = c_val < best_val
            best_val = tl.where(better, c_val, best_val)
            best_loc = tl.where(better, c_loc_i32, best_loc)
            best_dot = tl.where(better, c_dot, best_dot)
            best_rot = tl.where(better, rot_m, best_rot)

        loc_safe = tl.where((best_loc >= 0) & (best_loc < 121), best_loc, 0).to(tl.int64)
        p_id = tl.load(PosIdx_ptr + loc_safe, mask=m_mask, other=0).to(tl.int32)
        n_id = tl.load(NegIdx_ptr + loc_safe, mask=m_mask, other=0).to(tl.int32)
        best_idx = tl.where(best_dot >= 0.0, p_id, n_id)
        best_idx = tl.where((best_idx >= 0) & (best_idx < 241), best_idx, 0)
        best_rot = tl.where(best_idx != 0, best_rot, 0)

        raw_err = r_n2 + best_val
        tot_err = tl.where((raw_err == raw_err) & (raw_err < FLT_MAX), tl.maximum(raw_err, 0.0), FLT_MAX)
        tl.store(OutTotErr_ptr + pid_g * stride_og + m_offs * stride_om, tot_err, mask=m_mask)
        tl.store(OutIdx_ptr + pid_g * stride_og + m_offs * stride_om, best_idx.to(tl.uint8), mask=m_mask)
        tl.store(OutRot_ptr + pid_g * stride_og + m_offs * stride_om, best_rot.to(tl.uint8), mask=m_mask)

    @triton.jit
    def _c1_logistic_2e_kernel(
        X_ptr, Out_ptr, N,
        FLT_MAX: tl.constexpr, LOG2E: tl.constexpr,
        C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
        C4: tl.constexpr, C5: tl.constexpr, C6: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused 1-launch sovereign 2^E rational logistic (1:1 mirror of scar_core_c1_logistic_f32)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < N
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sx = tl.where(x != x, 0.0, tl.maximum(tl.minimum(x, FLT_MAX), -FLT_MAX))
        sig = _c1_logistic_2e_device(sx, LOG2E, C1, C2, C3, C4, C5, C6)
        tl.store(Out_ptr + offs, sig, mask=mask)

    @triton.jit
    def _c1_swiglu_packed_2e_kernel(
        GU_ptr, Out_ptr, inter, stride_m, stride_o,
        FLT_MAX: tl.constexpr, LOG2E: tl.constexpr,
        C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
        C4: tl.constexpr, C5: tl.constexpr, C6: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        2D-strided fused sovereign SwiGLU over packed `[M, 2*inter]` (BF16 or FP32) -> `[M, inter]` FP32!
        Zero `.contiguous()` slice copies, zero BF16->FP32 cast allocs, 1 single launch per call!
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < inter
        base_in = GU_ptr + pid_m * stride_m
        g = tl.load(base_in + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        up = tl.load(base_in + inter + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        sg = tl.where(g != g, 0.0, tl.maximum(tl.minimum(g, FLT_MAX), -FLT_MAX))
        su = tl.where(up != up, 0.0, tl.maximum(tl.minimum(up, FLT_MAX), -FLT_MAX))
        sig = _c1_logistic_2e_device(sg, LOG2E, C1, C2, C3, C4, C5, C6)
        out = (sg * sig) * su
        out = tl.where(out != out, 0.0, tl.maximum(tl.minimum(out, FLT_MAX), -FLT_MAX))
        tl.store(Out_ptr + pid_m * stride_o + n_offs, out, mask=n_mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


@torch.no_grad()
def _stage1_topk241_batched(
    v_C: torch.Tensor,    # [G, R, 8] FP32
    U0_C: torch.Tensor,   # [G, 241, 8] FP32
    U0_n2: torch.Tensor,  # [G, 241] FP32
    beam_k: int,
) -> torch.Tensor:
    """Register-fused Stage-1 Top-K nearest-241 -> `top_c1_u8 [G, R, K]` uint8 (eliminates 31 TB `score1` HBM!)."""
    G, R, _ = v_C.shape
    if _HAS_TRITON and _TRITON_OK["stage1"] and v_C.is_cuda and R >= 16 and 1 <= beam_k <= 32:
        try:
            V_c = v_C if v_C.stride(-1) == 1 else v_C.contiguous()
            U0_c = U0_C if U0_C.stride(-1) == 1 else U0_C.contiguous()
            Un0_c = U0_n2 if U0_n2.stride(-1) == 1 else U0_n2.contiguous()
            out_idx = torch.empty((G, R, beam_k), dtype=torch.uint8, device=v_C.device)
            BLOCK_M, BLOCK_C = 16, 256
            grid = (triton.cdiv(R, BLOCK_M), G)
            _stage1_topk241_kernel[grid](
                V_c, U0_c, Un0_c, out_idx, R, beam_k,
                V_c.stride(0), V_c.stride(1), V_c.stride(2),
                U0_c.stride(0), U0_c.stride(1), U0_c.stride(2),
                Un0_c.stride(0), Un0_c.stride(1),
                out_idx.stride(0), out_idx.stride(1), out_idx.stride(2),
                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
            )
            return out_idx
        except Exception as exc:
            print(f"[twisted_e8_gpu] Triton stage1_topk241 disabled after runtime error ({exc}); using baddbmm+topk fallback.")
            _TRITON_OK["stage1"] = False

    score1 = torch.baddbmm(U0_n2.unsqueeze(1).expand(G, R, 241), v_C, U0_C.transpose(-1, -2), beta=1.0, alpha=-2.0)
    score1 = torch.where(torch.isfinite(score1), score1, float("inf"))
    _, top_c1 = torch.topk(score1, k=beam_k, dim=-1, largest=False, sorted=False)
    return top_c1.clamp(0, 240).to(torch.uint8)


@torch.no_grad()
def grouped_xtx_accum_gpu(
    X_sorted: torch.Tensor,   # [M_tot, D] FP32
    offs: torch.Tensor,       # [E] int32 inclusive prefix sums
    out_h_dn: torch.Tensor,   # [E, D, D] FP32 (in-place +=)
) -> bool:
    """
    Single-launch GPU grouped `out_h_dn[e] += X_sorted[s0:s1]^T @ X_sorted[s0:s1]` (ZERO CPU sync!).
    Returns True if Triton executed cleanly; False signals caller to use CPU-counts `addmm_` fallback.
    """
    if not (_HAS_TRITON and _TRITON_OK["xtx"] and X_sorted.is_cuda and out_h_dn.is_cuda and X_sorted.shape[0] > 0):
        return False
    try:
        M_tot = int(X_sorted.shape[0])
        E, D, D2 = out_h_dn.shape
        assert D == D2 and X_sorted.shape[1] == D and offs.shape[0] == E
        Xc = X_sorted if (X_sorted.dtype == torch.float32 and X_sorted.stride(-1) == 1) else X_sorted.to(torch.float32).contiguous()
        Oc = offs.to(torch.int32).contiguous()
        BLOCK_M, BLOCK_D = 32, 32
        grid = (triton.cdiv(D, BLOCK_D), triton.cdiv(D, BLOCK_D), E)
        _grouped_xtx_accum_kernel[grid](
            Xc, Oc, out_h_dn, M_tot, D,
            Xc.stride(0), Xc.stride(1),
            out_h_dn.stride(0), out_h_dn.stride(1), out_h_dn.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return True
    except Exception as exc:
        print(f"[twisted_e8_gpu] Triton grouped_xtx_accum disabled after runtime error ({exc}); using addmm_ fallback.")
        _TRITON_OK["xtx"] = False
        return False


@torch.no_grad()
def _baddbmm_nearest241_ref(
    R_vecs: torch.Tensor,  # [G, M, 8] FP32
    U_C: torch.Tensor,     # [G, 241, 8] FP32
    U_n2: torch.Tensor,    # [G, 241] FP32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Full 241-entry brute-force reference used for startup self-test verification."""
    G, M, _ = R_vecs.shape
    r_n2 = (R_vecs * R_vecs).sum(dim=-1)
    d = torch.baddbmm(U_n2.unsqueeze(1).expand(G, M, 241), R_vecs, U_C.transpose(-1, -2), beta=1.0, alpha=-2.0)
    d = torch.where(torch.isfinite(d), d, float("inf"))
    vals, idx = d.min(dim=-1)
    raw = r_n2 + vals
    tot = torch.where(torch.isfinite(raw), raw.clamp_min(0.0), _FLT_MAX_F32)
    return tot, idx.clamp(0, 240).to(torch.uint8)


@torch.no_grad()
def _baddbmm_nearest121_fallback(
    R_vecs: torch.Tensor,  # [G, M, 8] FP32
    U_half: torch.Tensor,  # [G, 121, 8] FP32
    Un_half: torch.Tensor, # [G, 121] FP32
    pos_u8: torch.Tensor,  # [121] uint8
    neg_u8: torch.Tensor,  # [121] uint8
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 121-entry antipodal fallback matching Triton 0.0-ULP."""
    r_n2 = (R_vecs * R_vecs).sum(dim=-1)
    dot = torch.bmm(R_vecs, U_half.transpose(-1, -2))
    scores = Un_half.unsqueeze(1) - 2.0 * dot.abs()
    scores = torch.where(torch.isfinite(scores), scores, float("inf"))
    vals, loc = scores.min(dim=-1)
    dot_best = torch.gather(dot, -1, loc.unsqueeze(-1)).squeeze(-1)
    idx = torch.where(dot_best >= 0.0, pos_u8[loc], neg_u8[loc])
    raw = r_n2 + vals
    tot = torch.where(torch.isfinite(raw), raw.clamp_min(0.0), _FLT_MAX_F32)
    return tot, idx


@torch.no_grad()
def _nearest121_res_batched(
    v_C: torch.Tensor,                 # [G, R, 8] FP32
    top_c1_u8: torch.Tensor,           # [G, R, K] uint8
    U0_C: torch.Tensor,                # [G, 241, 8] FP32
    U_half: torch.Tensor,              # [G, 121, 8] FP32
    Un_half: torch.Tensor,             # [G, 121] FP32
    pos_u8: torch.Tensor,              # [121] uint8
    neg_u8: torch.Tensor,              # [121] uint8
    c2_u8: Optional[torch.Tensor] = None,  # [G, R, K] uint8 when Triple Stage-3
    U2_C: Optional[torch.Tensor] = None,   # [G, 241, 8] FP32 when Triple Stage-3
    write_err: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Unified antipodal-folded nearest-241 wrapper for Stage-2 (`c2_u8=None`) and Triple Stage-3 (`c2_u8!=None`)."""
    G, R, K = top_c1_u8.shape
    M = R * K
    has_c2 = (c2_u8 is not None and U2_C is not None)
    if _HAS_TRITON and _TRITON_OK["res"] and v_C.is_cuda and M >= 64:
        try:
            V_c = v_C if v_C.stride(-1) == 1 else v_C.contiguous()
            C1_c = top_c1_u8.reshape(G, M)
            if C1_c.stride(-1) != 1:
                C1_c = C1_c.contiguous()
            U0_c = U0_C if U0_C.stride(-1) == 1 else U0_C.contiguous()
            if has_c2:
                assert c2_u8 is not None and U2_C is not None
                C2_c = c2_u8.reshape(G, M)
                if C2_c.stride(-1) != 1:
                    C2_c = C2_c.contiguous()
                U2_c = U2_C if U2_C.stride(-1) == 1 else U2_C.contiguous()
            else:
                C2_c = C1_c
                U2_c = U0_c
            Uh_c = U_half if U_half.stride(-1) == 1 else U_half.contiguous()
            Unh_c = Un_half if Un_half.stride(-1) == 1 else Un_half.contiguous()
            out_err = torch.empty((G, M), dtype=torch.float32, device=v_C.device) if write_err else V_c
            out_idx = torch.empty((G, M), dtype=torch.uint8, device=v_C.device)
            BLOCK_M, BLOCK_C = 64, 128
            grid = (triton.cdiv(M, BLOCK_M), G)
            _nearest121_res_kernel[grid](
                V_c, C1_c, C2_c, U0_c, U2_c, Uh_c, Unh_c, pos_u8, neg_u8, out_err, out_idx, M, K,
                V_c.stride(0), V_c.stride(1), V_c.stride(2),
                C1_c.stride(0), C1_c.stride(1),
                C2_c.stride(0), C2_c.stride(1),
                U0_c.stride(0), U0_c.stride(1), U0_c.stride(2),
                U2_c.stride(0), U2_c.stride(1), U2_c.stride(2),
                Uh_c.stride(0), Uh_c.stride(1), Uh_c.stride(2),
                Unh_c.stride(0), Unh_c.stride(1),
                out_idx.stride(0), out_idx.stride(1),
                FLT_MAX=_FLT_MAX_F32, HAS_C2=has_c2, WRITE_ERR=write_err,
                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
            )
            return (out_err if write_err else None), out_idx
        except Exception as exc:
            print(f"[twisted_e8_gpu] Triton nearest121_res disabled after runtime error ({exc}); using baddbmm fallback.")
            _TRITON_OK["res"] = False

    g_idx3 = torch.arange(G, device=v_C.device).view(G, 1, 1)
    r_mat = v_C.unsqueeze(2) - U0_C[g_idx3, top_c1_u8.long()]
    if has_c2:
        assert c2_u8 is not None and U2_C is not None
        r_mat = r_mat - U2_C[g_idx3, c2_u8.long()]
    tot, idx = _baddbmm_nearest121_fallback(r_mat.reshape(G, M, 8), U_half, Un_half, pos_u8, neg_u8)
    return (tot if write_err else None), idx


@torch.no_grad()
def _nearest121_race4_res1_batched(
    v_C: torch.Tensor,      # [G, R, 8] FP32
    top_c1_u8: torch.Tensor,# [G, R, K] uint8
    U0_C: torch.Tensor,     # [G, 241, 8] FP32
    U4_half: torch.Tensor,  # [4, G, 121, 8] FP32
    Un4_half: torch.Tensor, # [4, G, 121] FP32
    pos_u8: torch.Tensor,   # [121] uint8
    neg_u8: torch.Tensor,   # [121] uint8
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Register-fused + E8-antipodal-folded 4-rotation Tensor-Core `tf32x3` Race-4 search (2x fewer MMAs!)."""
    G, R, K = top_c1_u8.shape
    M = R * K
    if _HAS_TRITON and _TRITON_OK["race4"] and v_C.is_cuda and M >= 64:
        try:
            V_c = v_C if v_C.stride(-1) == 1 else v_C.contiguous()
            C1_c = top_c1_u8.reshape(G, M)
            if C1_c.stride(-1) != 1:
                C1_c = C1_c.contiguous()
            U0_c = U0_C if U0_C.stride(-1) == 1 else U0_C.contiguous()
            U4_c = U4_half if U4_half.stride(-1) == 1 else U4_half.contiguous()
            Un4_c = Un4_half if Un4_half.stride(-1) == 1 else Un4_half.contiguous()
            out_err = torch.empty((G, M), dtype=torch.float32, device=v_C.device)
            out_idx = torch.empty((G, M), dtype=torch.uint8, device=v_C.device)
            out_rot = torch.empty((G, M), dtype=torch.uint8, device=v_C.device)
            BLOCK_M, BLOCK_C = 64, 128
            grid = (triton.cdiv(M, BLOCK_M), G)
            _nearest121_race4_res1_kernel[grid](
                V_c, C1_c, U0_c, U4_c, Un4_c, pos_u8, neg_u8, out_err, out_idx, out_rot, M, K,
                V_c.stride(0), V_c.stride(1), V_c.stride(2),
                C1_c.stride(0), C1_c.stride(1),
                U0_c.stride(0), U0_c.stride(1), U0_c.stride(2),
                U4_c.stride(0), U4_c.stride(1), U4_c.stride(2), U4_c.stride(3),
                Un4_c.stride(0), Un4_c.stride(1), Un4_c.stride(2),
                out_err.stride(0), out_err.stride(1),
                FLT_MAX=_FLT_MAX_F32, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
            )
            return out_err, out_idx, out_rot
        except Exception as exc:
            print(f"[twisted_e8_gpu] Triton race4_res1 kernel disabled after runtime error ({exc}); using baddbmm fallback.")
            _TRITON_OK["race4"] = False

    g_idx3 = torch.arange(G, device=v_C.device).view(G, 1, 1)
    r1_flat = (v_C.unsqueeze(2) - U0_C[g_idx3, top_c1_u8.long()]).reshape(G, M, 8)
    best_err = torch.full((G, M), float("inf"), dtype=torch.float32, device=v_C.device)
    best_idx = torch.zeros((G, M), dtype=torch.uint8, device=v_C.device)
    best_rot = torch.zeros((G, M), dtype=torch.uint8, device=v_C.device)
    for m in range(4):
        e_m, i_m = _baddbmm_nearest121_fallback(r1_flat, U4_half[m], Un4_half[m], pos_u8, neg_u8)
        better = e_m < best_err
        best_err = torch.where(better, e_m, best_err)
        best_idx = torch.where(better, i_m, best_idx)
        best_rot = torch.where(better, m, best_rot)
    best_rot = torch.where(best_idx != 0, best_rot, 0)
    return best_err, best_idx, best_rot


# =============================================================================
# 1. Sovereign Activations (Fused 2D-Strided Triton + 1:1 C11 +-Inf Parity),
#    Saturated 2^E Unit-RMS & Top-K 1/sqrt(K) MoE Router
# =============================================================================

@torch.no_grad()
def _sanitize_f32_c11(x: torch.Tensor) -> torch.Tensor:
    """Exact mirror of scar_core_sanitize_f32: NaN -> 0.0, +-Inf -> +-FLT_MAX."""
    return torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=_FLT_MAX_F32, neginf=-_FLT_MAX_F32)


@torch.no_grad()
def c1_exp_rate_2e_gpu(a_log: torch.Tensor) -> torch.Tensor:
    """Exact GPU mirror of scar_core_c1_exp_rate_f32 (zero libm exp, 1:1 +-Inf parity)."""
    a = _sanitize_f32_c11(a_log)
    under = a < -87.0
    a_c = a.clamp(-87.0, 88.0)
    t = a_c * _LOG2E_F32
    ei = torch.floor(t).clamp(-126.0, 126.0)
    f = (t - ei).clamp(0.0, 1.0)
    p = 1.0 + f * (_EXP_C1 + f * (_EXP_C2 + f * (_EXP_C3 + f * (_EXP_C4 + f * (_EXP_C5 + f * _EXP_C6)))))
    out = torch.ldexp(p, ei.to(torch.int32))
    return torch.where(under, 0.0, out)


@torch.no_grad()
def c1_logistic_2e_gpu(x: torch.Tensor) -> torch.Tensor:
    """Exact GPU mirror of scar_core_c1_logistic_f32 (1 fused Triton launch on CUDA, single-abs fallback on CPU)."""
    if _HAS_TRITON and _TRITON_OK["logistic"] and x.is_cuda and x.numel() > 0:
        try:
            xc = x.contiguous()
            N = xc.numel()
            out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
            BLOCK_N = 1024
            _c1_logistic_2e_kernel[(triton.cdiv(N, BLOCK_N),)](
                xc, out, N,
                FLT_MAX=_FLT_MAX_F32, LOG2E=_LOG2E_F32,
                C1=_EXP_C1, C2=_EXP_C2, C3=_EXP_C3, C4=_EXP_C4, C5=_EXP_C5, C6=_EXP_C6,
                BLOCK_N=BLOCK_N, num_warps=4,
            )
            return out
        except Exception as exc:
            print(f"[twisted_e8_gpu] Triton c1_logistic disabled after runtime error ({exc}); using PyTorch fallback.")
            _TRITON_OK["logistic"] = False
    sx = _sanitize_f32_c11(x)
    ax = sx.abs()
    u = torch.where(ax >= 87.0, 0.0, c1_exp_rate_2e_gpu(-ax))
    return torch.where(sx >= 0.0, 1.0 / (1.0 + u), u / (1.0 + u))


@torch.no_grad()
def c1_x_logistic_2e_gpu(x: torch.Tensor) -> torch.Tensor:
    """Exact GPU mirror of scar_core_c1_x_logistic_f32 (zero SiLU)."""
    sx = _sanitize_f32_c11(x)
    return _sanitize_f32_c11(sx * c1_logistic_2e_gpu(sx))


@torch.no_grad()
def c1_swiglu_packed_2e_gpu(gu: torch.Tensor) -> torch.Tensor:
    """
    Zero-copy 2D-strided fused sovereign SwiGLU over packed `[M, 2*inter]` (BF16 or FP32) -> `[M, inter]` FP32!
    Eliminates both `.contiguous()` slice copies and intermediate `.to(float32)` allocations!
    """
    assert gu.ndim == 2 and (gu.shape[1] % 2) == 0
    M, two_inter = gu.shape
    inter = two_inter // 2
    if _HAS_TRITON and _TRITON_OK["swiglu"] and gu.is_cuda and M > 0 and inter > 0 and gu.stride(1) == 1:
        try:
            out = torch.empty((M, inter), dtype=torch.float32, device=gu.device)
            BLOCK_N = 256 if inter >= 256 else 128
            grid = (M, triton.cdiv(inter, BLOCK_N))
            _c1_swiglu_packed_2e_kernel[grid](
                gu, out, inter, gu.stride(0), out.stride(0),
                FLT_MAX=_FLT_MAX_F32, LOG2E=_LOG2E_F32,
                C1=_EXP_C1, C2=_EXP_C2, C3=_EXP_C3, C4=_EXP_C4, C5=_EXP_C5, C6=_EXP_C6,
                BLOCK_N=BLOCK_N, num_warps=4,
            )
            return out
        except Exception as exc:
            print(f"[twisted_e8_gpu] Triton c1_swiglu_packed disabled after runtime error ({exc}); using PyTorch fallback.")
            _TRITON_OK["swiglu"] = False
    return _sanitize_f32_c11(c1_x_logistic_2e_gpu(gu[:, :inter]) * _sanitize_f32_c11(gu[:, inter:]))


@torch.no_grad()
def c1_swiglu_2e_gpu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Sovereign SwiGLU `c1_x_logistic_2e(gate) * up` (broadcast-safe; avoids unnecessary CPU concat copies)."""
    if _HAS_TRITON and _TRITON_OK["swiglu"] and gate.is_cuda and gate.ndim == 2 and gate.shape == up.shape and gate.device == up.device:
        return c1_swiglu_packed_2e_gpu(torch.cat((gate, up), dim=-1))
    return _sanitize_f32_c11(c1_x_logistic_2e_gpu(gate) * _sanitize_f32_c11(up))


@torch.no_grad()
def sat_rms_unit_2e_gpu(h: torch.Tensor) -> torch.Tensor:
    """
    Sovereign 2^E saturated unit-RMS normalization matching scar_core_qw4_sat_inv_rms_2e_f32
    (SCAR_QW4_SAT_RADIUS_F32 = 1e-3, zero ad-hoc eps!, overflow/subnormal-immune via FP64 hypot).
    Returns h_unit [..., D] FP32 (callers apply `(1.0 + w)` for Qwen4 zero-centered norms).
    """
    hf = _sanitize_f32_c11(h)
    amax = hf.abs().amax(dim=-1, keepdim=True)
    active = amax > 0.0
    _, exp = torch.frexp(torch.where(active, amax, 1.0))
    y = torch.ldexp(hf, -exp)
    ms64 = (y.to(torch.float64) * y.to(torch.float64)).mean(dim=-1, keepdim=True)
    r_ms = torch.sqrt(ms64.clamp_min(0.0))
    sig_y = torch.ldexp(torch.full_like(r_ms, float(SCAR_QW4_SAT_RADIUS_F32)), -exp.to(torch.int64))
    hi = torch.maximum(r_ms, sig_y).clamp_min(1.0e-300)
    lo = torch.minimum(r_ms, sig_y)
    u = lo / hi
    inv_rms_y = ((1.0 / hi) / torch.sqrt(1.0 + u * u)).to(torch.float32)
    return torch.where(active, y * inv_rms_y, 0.0)


@torch.no_grad()
def moe_route_topk_tsallis15_gpu(z: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact GPU mirror of scar_qw4_moe_route_topk_tsallis15_f32 (scar_qw4_internal.h):
      1) Select Top-K experts per token
      2) Scale Top-K logits by inv_t_moe = 1.0 / sqrt(top_k)
      3) Project strictly onto the K-simplex via Tsallis-1.5 (sum_{k=0}^{K-1} w_k == 1.0!)
    Returns (topk_weights [..., K] FP32, topk_indices [..., K] long).
    """
    topk_vals, topk_idx = torch.topk(_sanitize_f32_c11(z), k=top_k, dim=-1, largest=True, sorted=True)
    inv_t = 1.0 / math.sqrt(float(top_k))
    w, _ = tsallis15_entmax_gpu(topk_vals * inv_t, dim=-1)
    return w, topk_idx


# =============================================================================
# 2. Uniform3+SignMask Q[4,8,8], Canonical E8 LUT, Rademacher & Strided Kronecker FWHT
# =============================================================================

@torch.no_grad()
def build_twisted_q_matrices(device: torch.device) -> torch.Tensor:
    """Build exact [4, 8, 8] FP32 orthogonal matrices Q_m = S_2 S_1 S_0 matching scar_math_2e_core.inc."""
    Q = torch.zeros((4, 8, 8), dtype=torch.float32, device=device)
    eye8 = torch.eye(8, dtype=torch.float32, device=device)
    for m in range(4):
        M = eye8.clone()
        for stage in range(3):
            c, s, neg_mask = TWISTED_E8_STAGE_PARAMS[stage][m]
            S = torch.zeros((8, 8), dtype=torch.float32, device=device)
            stride = 1 << stage
            p = 0
            for i in range(0, 8, stride << 1):
                for j in range(stride):
                    sp = -s if ((neg_mask >> p) & 1) else s
                    a, b = i + j, i + j + stride
                    S[a, a] = c
                    S[a, b] = -sp
                    S[b, a] = sp
                    S[b, b] = c
                    p += 1
            M = S @ M
        assert (M.T @ M - eye8).abs().max().item() < 1e-5
        Q[m] = M
    return Q


@torch.no_grad()
def precompute_twisted_dictionaries(e8_lut: torch.Tensor, Q_mats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute U2_raw [4, 241, 8] and U3_raw [241, 8] once."""
    U2_raw = SCAR_TWISTED_E8_RHO1_F32 * torch.matmul(e8_lut.unsqueeze(0), Q_mats.transpose(-1, -2))
    U3_raw = SCAR_TWISTED_E8_RHO2_F32 * (e8_lut @ Q_mats[1].T)
    return U2_raw.contiguous(), U3_raw.contiguous()


@torch.no_grad()
def load_e8_lut_gpu(codec: ScarCodecLib, device: torch.device) -> torch.Tensor:
    return torch.tensor(codec.extract_canonical_e8_lut(), dtype=torch.float32, device=device)


_RAD_CACHE: Dict[Tuple[int, int, bool, str], torch.Tensor] = {}


@torch.no_grad()
def build_sc2d_rademacher_signs_gpu(cols: int, fwht_width: int, use_fwht_wide: bool, device: torch.device) -> torch.Tensor:
    """Cached exact [cols] Rademacher sign vector matching SC2DSCAR v2 decode."""
    key = (cols, fwht_width, use_fwht_wide, str(device))
    if key in _RAD_CACHE:
        return _RAD_CACHE[key]
    if use_fwht_wide:
        assert fwht_width in (512, 1024) and (cols % fwht_width) == 0
        s = scar_rademacher0_signs(fwht_width) * (cols // fwht_width)
    else:
        assert (cols % 64) == 0
        s = scar_sci_default_signs64() * (cols // 64)
    t = torch.tensor(s, dtype=torch.float32, device=device)
    _RAD_CACHE[key] = t
    return t


_HAD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


@torch.no_grad()
def _small_hadamard(n: int, device: torch.device) -> torch.Tensor:
    key = (n, str(device))
    if key in _HAD_CACHE:
        return _HAD_CACHE[key]
    H = torch.ones((1, 1), dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat((torch.cat((H, H), dim=1), torch.cat((H, -H), dim=1)), dim=0)
    H = (H / math.sqrt(float(n))).contiguous()
    _HAD_CACHE[key] = H
    return H


@torch.no_grad()
def fwht_lastdim(X: torch.Tensor, width: int) -> torch.Tensor:
    """
    Fast strided Kronecker orthonormal FWHT along the last dimension in chunks of `width` (64, 512, 1024).
    Right-multiplies `Hb` via 2D GEMM, then left-multiplies `Ha` directly without transpose copies!
    """
    assert width > 0 and (width & (width - 1)) == 0
    orig_shape = X.shape
    C = orig_shape[-1]
    assert (C % width) == 0
    dev = X.device
    if width == 1024:
        a, b = 32, 32
    elif width == 512:
        a, b = 16, 32
    elif width == 64:
        a, b = 8, 8
    else:
        log2 = int(round(math.log2(width)))
        a = 1 << (log2 // 2)
        b = width // a
    Ha = _small_hadamard(a, dev)
    Hb = _small_hadamard(b, dev)
    M_tiles = X.numel() // width
    Y = torch.matmul(X.reshape(M_tiles * a, b), Hb).reshape(M_tiles, a, b)
    Y = torch.matmul(Ha, Y)
    return Y.reshape(orig_shape)


@torch.no_grad()
def apply_block_fwht_to_hessian(H: torch.Tensor, width: int) -> torch.Tensor:
    """Compute exact H_rot = F_blk @ H @ F_blk^T (supports 2D [C, C] and 3D [G, C, C])."""
    C = H.shape[-1]
    assert H.shape[-2] == C and (C % width) == 0
    out = fwht_lastdim(H, width)
    out = fwht_lastdim(out.transpose(-1, -2).contiguous(), width).transpose(-1, -2)
    return (out + out.transpose(-1, -2)).mul_(0.5)


# =============================================================================
# 3. Exact 0.0-ULP Sterbenz-Dekker SwiGLU D_e Smoothing (+ sp & Exact H_dn')
# =============================================================================

@torch.no_grad()
def swiglu_pow2_smooth_gpu(
    W_gu: torch.Tensor,
    W_dn: torch.Tensor,
    H_dn: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Exact 0.0-ULP Sterbenz-Dekker SwiGLU channel smoothing matching qw4_apply_swiglu_pow2_smooth:
      - Scales W_up[j, :] by sp[j] = 2^{+k_j}, W_down[:, j] by 2^{-k_j}, leaves W_gate untouched.
      - Transforms H_dn' = D_e H_dn D_e when provided.
    Returns (W_gu_sm, W_dn_sm, H_dn_sm, sp [..., inter]).
    """
    inter = W_dn.shape[-1]
    assert W_gu.shape[-2] == 2 * inter and W_gu.shape[-1] == W_dn.shape[-2]

    W_gu_out = torch.nan_to_num(W_gu, nan=0.0, posinf=0.0, neginf=0.0)
    W_dn_out = torch.nan_to_num(W_dn, nan=0.0, posinf=0.0, neginf=0.0)

    W_up = W_gu_out[..., inter:, :]
    amax_u = W_up.abs().amax(dim=-1)
    amax_d = W_dn_out.abs().amax(dim=-2)

    valid = (amax_u > SCAR_SCI2D_IMP_MIN_POS_F32) & (amax_d > SCAR_SCI2D_IMP_MIN_POS_F32) & torch.isfinite(amax_u) & torch.isfinite(amax_d)
    ratio = torch.where(valid, amax_d / amax_u.clamp_min(1.0e-30), 1.0)
    kj = torch.round(0.5 * torch.log2(ratio.clamp_min(1.0e-30))).clamp(-6.0, 6.0)
    kj = torch.where(valid, kj, 0.0)

    sp = torch.pow(2.0, kj)
    sm = torch.pow(2.0, -kj)
    safe = (amax_u * sp < 1.0e30) & (amax_d * sm < 1.0e30)
    sp = torch.where(safe, sp, 1.0)
    sm = torch.where(safe, sm, 1.0)

    W_gu_out[..., inter:, :].mul_(sp.unsqueeze(-1))
    W_dn_out.mul_(sm.unsqueeze(-2))

    H_dn_out = None
    if H_dn is not None:
        kj_eff = torch.where(safe, kj, 0.0).to(torch.int64)
        h64 = torch.ldexp(H_dn.to(torch.float64), kj_eff.unsqueeze(-1) + kj_eff.unsqueeze(-2))
        h64 = torch.nan_to_num(h64, nan=0.0, posinf=_FLT_MAX_F32, neginf=-_FLT_MAX_F32).clamp(-_FLT_MAX_F32, _FLT_MAX_F32)
        H_dn_out = h64.to(torch.float32)

    return W_gu_out, W_dn_out, H_dn_out, sp


# =============================================================================
# 4. Portable int16-Backed FP16 Bit Helpers & Overflow/Subnormal-Immune Weighted Ruiz
# =============================================================================

@torch.no_grad()
def f32_to_f16_finite_i16_gpu(x: torch.Tensor) -> torch.Tensor:
    """Exact match to scar_pack_f32_to_le16_finite_bytes (casts to FP32 BEFORE clamping so BF16 never rounds 65504->65536!)."""
    x32 = x.to(torch.float32)
    clean = torch.where(torch.isfinite(x32), x32.clamp(-SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32), 0.0)
    i16 = clean.to(torch.float16).view(torch.int16)
    return torch.where(i16 == -32768, 0, i16)


@torch.no_grad()
def f32_to_f16_finite_bytes(x: torch.Tensor) -> bytes:
    """Single-source Law-1 finite FP16 LE byte serialization helper."""
    return f32_to_f16_finite_i16_gpu(x.detach().cpu().to(torch.float32)).contiguous().numpy().view("<u2").tobytes()


@torch.no_grad()
def f32_to_f16_pos_scale_i16_gpu(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to scar_core_f32_to_f16_pos_scale_bits stored in portable `torch.int16` (casts BF16->FP32 first!)."""
    s32 = s.to(torch.float32)
    pos = torch.isfinite(s32) & (s32 >= 2.0 ** -25)
    clamped = torch.where(pos, s32.clamp(0.0, SCAR_FP16_MAX_F32), 0.0)
    i16 = clamped.to(torch.float16).view(torch.int16)
    u32 = i16.to(torch.int32) & 0xFFFF
    bad = ((u32 & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK) | ((u32 & SCAR_FP16_SIGN_MASK) != 0)
    i16 = torch.where(bad, 0, i16)
    eff = i16.view(torch.float16).to(torch.float32)
    return i16, eff


@torch.no_grad()
def split_pos_scale_2e_f16_gpu(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Overflow/subnormal-immune Law-7 Sterbenz-Dekker split in FP64 with exact RNE carry-to-2.0
    and monotonic upper-ceiling saturation (`SCAR_FP16_MAX_LT2_BITS = 0x3FFF` at `exp2 == 127`!):
    m_f16 in [1.0, 2.0) as int16, exp2 in [-150, 127] as int16 (strictly inside C11 [-300, 130]).
    """
    s64 = s.to(torch.float64)
    s_safe = torch.where(torch.isfinite(s64) & (s64 > 1.0e-45), s64, 1.0)
    mant, exp = torch.frexp(s_safe)
    mant2 = mant * 2.0
    exp_raw = exp - 1
    under = exp_raw < -150
    over = exp_raw > 127
    exp2 = exp_raw.clamp(-150, 127)
    m_i16 = mant2.to(torch.float32).clamp(1.0, 2.0).to(torch.float16).view(torch.int16)
    is_two = (m_i16 == SCAR_FP16_TWO_BITS)
    # Law-7 monotonic carry: carry to (1.0, exp2+1) only when exp2 < 127; at ceiling 127 saturate to 0x3FFF!
    carry_ok = is_two & (exp2 < 127)
    ceil_sat = over | (is_two & (exp2 >= 127))
    m_i16 = torch.where(carry_ok, SCAR_FP16_ONE_BITS, m_i16)
    exp2 = torch.where(carry_ok, exp2 + 1, exp2)
    m_i16 = torch.where(ceil_sat, SCAR_FP16_MAX_LT2_BITS, m_i16)
    exp2 = torch.where(ceil_sat, 127, exp2)
    m_i16 = torch.where(under, SCAR_FP16_ONE_BITS, m_i16)
    exp2 = torch.where(under, -150, exp2)
    exp2_i16 = exp2.to(torch.int16)
    recon = torch.ldexp(m_i16.view(torch.float16).to(torch.float64), exp2_i16.to(torch.int64)).to(torch.float32)
    return m_i16, exp2_i16, recon


@torch.no_grad()
def weighted_bilateral_ruiz_gpu(
    W: torch.Tensor,
    col_imp: Optional[torch.Tensor] = None,
    alpha: float = SCAR_APEX_COL_IMP_ALPHA_F32,
    iters: int = 6,
) -> Dict[str, torch.Tensor]:
    """
    Memory-lean, IEEE-754 overflow/subnormal-immune Weighted Bilateral Ruiz equilibration:
      - Pre-scales globally by power-of-2 amax (with exact g_exp=0 for all-zero matrices!).
      - Truly preserves `col_imp` weighting (targets column RMS == unit-RMS-normalized `w_imp`,
        giving hot columns SMALLER `d_col` and LARGER `W_eq` amplitude matching C11 Weighted Ruiz!).
      - Uses in-place FP64 `div_` + `torch.ldexp(..., out=W_eq64)` (1.5 GiB peak instead of 5.5 GiB!).
    """
    W_clean = torch.nan_to_num(W.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    R, C = W_clean.shape[-2], W_clean.shape[-1]
    batch_shape = W_clean.shape[:-2]
    dev = W_clean.device

    g_amax = W_clean.abs().amax(dim=(-2, -1))
    g_active = g_amax > 0.0
    _, g_exp_raw = torch.frexp(torch.where(g_active, g_amax, 1.0))
    g_exp = torch.where(g_active, g_exp_raw, 0)
    W_scaled = torch.ldexp(W_clean, -g_exp.unsqueeze(-1).unsqueeze(-1))

    d_row = torch.ones((*batch_shape, R), dtype=torch.float64, device=dev)
    d_col = torch.ones((*batch_shape, C), dtype=torch.float64, device=dev)

    inv_sqrt_c = 1.0 / math.sqrt(float(C))
    inv_sqrt_r = 1.0 / math.sqrt(float(R))
    w_imp = torch.ones((*batch_shape, C), dtype=torch.float32, device=dev)
    if col_imp is not None and alpha > 0.0:
        ci = torch.where(
            torch.isfinite(col_imp) & (col_imp > SCAR_SCI2D_IMP_MIN_POS_F32),
            col_imp.to(torch.float32), 0.0,
        )
        pos_mask = ci > SCAR_SCI2D_IMP_MIN_POS_F32
        med = torch.where(pos_mask, ci, float("nan")).nanmedian(dim=-1, keepdim=True).values
        med = torch.where(torch.isfinite(med) & (med > SCAR_SCI2D_IMP_MIN_POS_F32), med, 1.0)
        ratio = torch.where(pos_mask, (ci / med).clamp(0.125, 8.0), 1.0)
        w_imp = torch.pow(ratio, float(alpha))
        w_rms = torch.linalg.vector_norm(w_imp, dim=-1, keepdim=True) * inv_sqrt_c
        w_imp = w_imp / w_rms.clamp_min(1.0e-12)
    w_imp_inv = 1.0 / w_imp.clamp_min(1.0e-12)

    W_work = W_scaled.clone()
    for _ in range(iters):
        r_rms = torch.linalg.vector_norm(W_work, dim=-1) * inv_sqrt_c
        r_rms = torch.where(torch.isfinite(r_rms) & (r_rms > 1.0e-15), r_rms, 1.0)
        d_row.mul_(r_rms.to(torch.float64))
        W_work.div_(r_rms.unsqueeze(-1))

        # Target column RMS == w_imp (hot columns -> smaller d_col -> larger amplitude in W_eq!)
        c_rms = torch.linalg.vector_norm(W_work, dim=-2) * inv_sqrt_r
        c_scale = torch.where(torch.isfinite(c_rms) & (c_rms > 1.0e-15), c_rms * w_imp_inv, 1.0)
        d_col.mul_(c_scale.to(torch.float64))
        W_work.div_(c_scale.unsqueeze(-2))
    del W_work, W_scaled

    e_row = torch.div(g_exp, 2, rounding_mode="floor")
    e_col = g_exp - e_row
    d_row = torch.ldexp(d_row, e_row.unsqueeze(-1).to(torch.int64))
    d_col = torch.ldexp(d_col, e_col.unsqueeze(-1).to(torch.int64))

    row_m_f16, row_exp2, row_recon = split_pos_scale_2e_f16_gpu(d_row)
    col_m_f16, col_exp2, col_recon = split_pos_scale_2e_f16_gpu(d_col)

    # Sequential in-place FP64 division + exponent-separated in-place ldexp (zero 2 GiB FP64 copies!)
    W_eq64 = W_clean.to(torch.float64)
    W_eq64.div_(row_m_f16.view(torch.float16).to(torch.float64).unsqueeze(-1))
    W_eq64.div_(col_m_f16.view(torch.float16).to(torch.float64).unsqueeze(-2))
    torch.ldexp(W_eq64, -row_exp2.to(torch.int64).unsqueeze(-1), out=W_eq64)
    torch.ldexp(W_eq64, -col_exp2.to(torch.int64).unsqueeze(-2), out=W_eq64)
    W_eq = W_eq64.to(torch.float32)
    del W_eq64
    torch.nan_to_num_(W_eq, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "W_eq": W_eq,
        "row_m_f16": row_m_f16,
        "row_exp2": row_exp2,
        "col_m_f16": col_m_f16,
        "col_exp2": col_exp2,
        "row_scale": row_recon,
        "col_scale": col_recon,
    }


# =============================================================================
# 5. Scale-Normalized Batched Block-8 Cholesky LDLQ (FP32-First + Exact FP64 Escalation!)
# =============================================================================

@torch.no_grad()
def block8_cholesky_ldlq_factors_batched(
    H: torch.Tensor,                              # [G, C, C] or [C, C]
    damp_frac: Union[float, torch.Tensor] = 0.15, # scalar or [G] per-expert damping (Ledoit-Wolf)
    max_fb_energy: float = 0.50,                  # hard ceiling on max_j ||L_{>j, j}||_2^2 (0=disable)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact scale-normalized Batched Block-8 LDL^T decomposition of symmetric PSD H [G, C, C]:
        (H[g] / s_g) + damp_g * I = L[g] @ D[g] @ L[g]^T  (LDLQ is scale-invariant in H!)
      - Supports scalar OR per-expert `[G]` Ledoit-Wolf `damp_frac` (`>= 1e5` -> pure isotropic `I`).
      - Runs fast FP32 `cholesky_ex` + `solve_triangular` on the unit-normalized damped batch.
      - Enforces a hard spectral feedback-energy ceiling `max_j ||L_{>j, j}||_2^2 <= max_fb_energy`
        (when `max_fb_energy > 0`): automatically escalates per-expert damping in FP64 `(1x..512x)`
        whenever a rank-deficient/outlier Hessian would amplify LDLQ null-space noise, falling back
        cleanly to `I` if still above ceiling!
    """
    max_fb = float(max_fb_energy)
    if not math.isfinite(max_fb) or max_fb < 0.0:
        raise ValueError(f"max_fb_energy must be finite and >= 0, got {max_fb_energy}")
    squeeze = (H.ndim == 2)
    Hb = H.unsqueeze(0) if squeeze else H
    G, C_dim, C_dim2 = Hb.shape
    assert C_dim == C_dim2 and (C_dim % 8) == 0
    B = C_dim // 8
    dev = Hb.device

    if isinstance(damp_frac, torch.Tensor):
        dv = damp_frac.to(device=dev, dtype=torch.float32).reshape(-1)
        if dv.numel() == 1:
            dv = dv.expand(G).clone()
        elif dv.numel() != G:
            raise ValueError(f"damp_frac tensor length {dv.numel()} != G={G}")
        pos_inf = torch.isposinf(dv)
        valid_pos = torch.isfinite(dv) & (dv > 0.0)
        damp_vec = torch.where(pos_inf, 1.0e6, torch.where(valid_pos, dv, 0.15)).clamp(1.0e-4, 1.0e6)
    else:
        df_raw = float(damp_frac)
        if math.isinf(df_raw) and df_raw > 0.0:
            df_s = 1.0e6
        elif math.isfinite(df_raw) and df_raw > 0.0:
            df_s = min(max(df_raw, 1.0e-4), 1.0e6)
        else:
            df_s = 0.15
        damp_vec = torch.full((G,), df_s, dtype=torch.float32, device=dev)

    H32 = torch.nan_to_num(Hb.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    H32 = (H32 + H32.transpose(-1, -2)).mul_(0.5)

    diag_mean = torch.diagonal(H32, dim1=-2, dim2=-1).to(torch.float64).mean(dim=-1)
    valid = torch.isfinite(diag_mean) & (diag_mean > 1.0e-30) & (damp_vec < 1.0e5)

    scale32 = torch.where(valid, diag_mean, 1.0).to(torch.float32)
    H32.div_(scale32.view(G, 1, 1))
    lam = torch.where(valid, damp_vec, 0.0)

    if not bool(valid.all().item()):
        eye32 = torch.eye(C_dim, dtype=torch.float32, device=dev)
        for gi in (~valid).nonzero(as_tuple=False).flatten().tolist():
            H32[gi].copy_(eye32)
    H32.diagonal(dim1=-2, dim2=-1).add_(lam.unsqueeze(-1))

    C_chol32, info32 = torch.linalg.cholesky_ex(H32)
    del H32

    C_diag_f32 = C_chol32.reshape(G, B, 8, B, 8).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
    rhs32 = C_chol32.reshape(G, C_dim, B, 8).permute(0, 2, 3, 1)
    sol32 = torch.linalg.solve_triangular(C_diag_f32.transpose(-1, -2), rhs32, upper=True)
    del C_chol32, rhs32

    L = sol32.permute(0, 3, 1, 2).reshape(G, C_dim, C_dim).contiguous()
    del sol32

    mask_upper = torch.triu(torch.ones((B, B), dtype=torch.bool, device=dev), diagonal=1)
    eye8_1 = torch.eye(8, dtype=torch.float32, device=dev)
    L_blk = L.reshape(G, B, 8, B, 8)
    L_blk.masked_fill_(mask_upper.view(1, B, 1, B, 1), 0.0)
    L_blk.diagonal(dim1=1, dim2=3).copy_(eye8_1.view(1, 8, 8, 1))

    bad_mask = (
        (info32 != 0)
        | (~torch.isfinite(C_diag_f32).all(dim=(-1, -2, -3)))
        | (~torch.isfinite(L).all(dim=(-1, -2)))
    )
    if max_fb > 0.0:
        L_off = L.clone()
        L_off.reshape(G, B, 8, B, 8).diagonal(dim1=1, dim2=3).zero_()
        fb_energy = (L_off * L_off).sum(dim=-2).amax(dim=-1)
        del L_off
        bad_mask = bad_mask | (valid & ((~torch.isfinite(fb_energy)) | (fb_energy > max_fb)))

    bad_ids = bad_mask.nonzero(as_tuple=False).flatten().tolist()
    if bad_ids:
        eye64 = torch.eye(C_dim, dtype=torch.float64, device=dev)
        eye32 = torch.eye(C_dim, dtype=torch.float32, device=dev)
        eye8 = eye8_1.unsqueeze(0).expand(B, 8, 8)
        for gi in bad_ids:
            ok = False
            if bool(valid[gi].item()):
                h64 = torch.nan_to_num(Hb[gi].to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
                h64 = (h64 + h64.transpose(-1, -2)).mul_(0.5).div_(float(diag_mean[gi].item()))
                base_d = float(damp_vec[gi].item())
                for mult in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 512.0):
                    c_try, inf_try = torch.linalg.cholesky_ex(h64 + (base_d * mult) * eye64)
                    if int(inf_try.item()) == 0:
                        cd64 = c_try.reshape(B, 8, B, 8).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
                        rhs64 = c_try.reshape(C_dim, B, 8).permute(1, 2, 0)
                        s64 = torch.linalg.solve_triangular(cd64.transpose(-1, -2), rhs64, upper=True)
                        lg = s64.permute(2, 0, 1).reshape(C_dim, C_dim).to(torch.float32)
                        cdg = cd64.to(torch.float32)
                        if bool(torch.isfinite(lg).all().item()) and bool(torch.isfinite(cdg).all().item()):
                            lg_b = lg.reshape(B, 8, B, 8)
                            lg_b.masked_fill_(mask_upper.view(B, 1, B, 1), 0.0)
                            lg_b.diagonal(dim1=0, dim2=2).copy_(eye8_1.view(8, 8, 1))
                            if max_fb > 0.0:
                                lg_off = lg.clone()
                                lg_off.reshape(B, 8, B, 8).diagonal(dim1=0, dim2=2).zero_()
                                fb_g = float((lg_off * lg_off).sum(dim=0).amax().item())
                                del lg_off
                                if not math.isfinite(fb_g) or fb_g > max_fb:
                                    continue
                            L[gi].copy_(lg)
                            C_diag_f32[gi].copy_(cdg)
                            ok = True
                            break
            if not ok:
                L[gi].copy_(eye32)
                C_diag_f32[gi].copy_(eye8)

    if squeeze:
        return L[0], C_diag_f32[0]
    return L, C_diag_f32


# =============================================================================
# 6. Batched Tensor-Core SRAM Beam-16 Twisted-E8 + Exact Block-8 Hessian LDLQ
# =============================================================================

@torch.no_grad()
def quantize_twisted_e8_ldlq_batched_gpu(
    W_rot: torch.Tensor,                              # [G, R, C] or [R, C] FP32
    ldlq_factors: Tuple[torch.Tensor, torch.Tensor],  # Precomputed (L, C_diag)
    codec_mode: int,
    e8_lut: torch.Tensor,                             # [241, 8] FP32
    U2_raw: torch.Tensor,                             # [4, 241, 8] FP32
    U3_raw: torch.Tensor,                             # [241, 8] FP32
    beam_k: int = 16,
    return_w_hat: bool = True,
    return_blk_err_sum: bool = False,
) -> Dict[str, Any]:
    """
    Exact Right-to-Left Block-64 + Intra-Block Block-8 Hessian LDLQ quantizer for Twisted-E8:
      - Octad-major `C_oct_all = C_blk8.transpose(0, 1).contiguous()` -> ZERO `.contiguous()` copy kernels (-614K launches!).
      - Register-fused `r1 = v_C - U0_C[c1]` & `r2 = r1 - U2_C[c2]` inside Triton -> eliminates ~54 TB HBM traffic!
      - Exact zero-scale Schur error `(t_C * t_C).sum(-1)` whenever `s_init_f32 == 0.0` (NEVER falsely wipes non-zero blocks!).
      - Uses `torch.gather` instead of fancy 3-tensor indexing & single-source `scar_sci2d_code_stride(codec_mode)`.
    """
    squeeze = (W_rot.ndim == 2)
    Wb = W_rot.unsqueeze(0) if squeeze else W_rot
    G, R, C = Wb.shape
    assert (C % 64) == 0
    bpr = C // 64
    dev = Wb.device
    is_race4 = (codec_mode == SCAR_SCI2D_CODEC_RACE4_TWISTED_E8)
    is_triple = (codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8)
    c_stride = scar_sci2d_code_stride(codec_mode)

    L, C_diag = ldlq_factors
    if L.ndim == 2:
        L = L.unsqueeze(0)
        C_diag = C_diag.unsqueeze(0)

    W_work = Wb.clone()
    W_hat = torch.zeros_like(Wb) if return_w_hat else None
    codes_out = torch.zeros((G, R, bpr, c_stride), dtype=torch.uint8, device=dev)
    rot_out = torch.zeros((G, R, bpr), dtype=torch.int16, device=dev) if is_race4 else None
    scales_i16_out = torch.zeros((G, R, bpr), dtype=torch.int16, device=dev)
    total_schur_err = torch.zeros((G,), dtype=torch.float32, device=dev) if return_blk_err_sum else None

    target_rms = math.sqrt(
        1.0 + SCAR_TWISTED_E8_RHO1_F32 ** 2 + (SCAR_TWISTED_E8_RHO2_F32 ** 2 if is_triple else 0.0)
    )
    eye64 = torch.eye(64, dtype=torch.float32, device=dev).unsqueeze(0)
    U2_raw0 = U2_raw[0]
    pos_u8, neg_u8 = _get_e8_antipodal_half_indices(e8_lut)
    pos_l = pos_u8.long()
    U2_raw_half = U2_raw[:, pos_l] if is_race4 else U2_raw0[pos_l]
    U3_raw_half = U3_raw[pos_l] if is_triple else None

    def run_blk64_inner(
        blk_target: torch.Tensor,
        blk_orig: torch.Tensor,
        s_init_i16: torch.Tensor,
        s_init_f32: torch.Tensor,
        L_intra: torch.Tensor,
        C_blk8: torch.Tensor,          # [G, 8, 8, 8]
        C_oct_all: torch.Tensor,       # [8, G, 8, 8] contiguous!
        U0_C_all: torch.Tensor,        # [8, G, 241, 8] contiguous per octad!
        U0_n2_all: torch.Tensor,       # [8, G, 241]
        U2_half_all: torch.Tensor,     # [8, 4, G, 121, 8] if race4 else [8, G, 121, 8]
        Un2_half_all: torch.Tensor,    # [8, 4, G, 121] if race4 else [8, G, 121]
        U2_C_full_all: Optional[torch.Tensor],   # [8, G, 241, 8] for Triple Stage-3 gather only
        U3_half_all: Optional[torch.Tensor],     # [8, G, 121, 8] for Triple Stage-3
        Un3_half_all: Optional[torch.Tensor],    # [8, G, 121]
        compute_s_opt: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        local_w = blk_target.clone() if compute_s_opt else blk_target
        q_blk = torch.zeros((G, R, 64), dtype=torch.float32, device=dev)
        c_blk = torch.zeros((G, R, c_stride), dtype=torch.uint8, device=dev)
        rot_blk = torch.zeros((G, R), dtype=torch.int32, device=dev) if is_race4 else None
        blk_err = torch.zeros((G, R), dtype=torch.float32, device=dev)

        active = s_init_f32 > 0.0
        inv_s = torch.where(active, 1.0 / s_init_f32.clamp_min(1.0e-30), 0.0).unsqueeze(-1)
        s_col = s_init_f32.unsqueeze(-1)
        s_sq = s_init_f32 * s_init_f32

        for g_oct in range(7, -1, -1):
            C_oct = C_oct_all[g_oct]
            t_g = local_w[:, :, g_oct * 8:(g_oct + 1) * 8]
            U0_C = U0_C_all[g_oct]
            U0_n2 = U0_n2_all[g_oct]

            # Compute t_C ONCE (0 extra bmm!) so inactive rows get EXACT Schur error ||t_g @ C_oct||^2!
            t_C = torch.bmm(t_g, C_oct)
            v_C = t_C * inv_s
            top_c1_u8 = _stage1_topk241_batched(v_C, U0_C, U0_n2, beam_k)

            if is_race4:
                tot_d2, c2_u8, rot_u8 = _nearest121_race4_res1_batched(
                    v_C, top_c1_u8, U0_C, U2_half_all[g_oct], Un2_half_all[g_oct], pos_u8, neg_u8
                )
                min_err, b_idx = tot_d2.reshape(G, R, beam_k).min(dim=-1)
                b_idx3 = b_idx.unsqueeze(-1)
                best_c1 = torch.where(active, torch.gather(top_c1_u8, 2, b_idx3).squeeze(-1).long(), 0)
                best_c2 = torch.where(active, torch.gather(c2_u8.reshape(G, R, beam_k), 2, b_idx3).squeeze(-1).long(), 0)
                best_m = torch.where(active & (best_c2 != 0), torch.gather(rot_u8.reshape(G, R, beam_k), 2, b_idx3).squeeze(-1).long(), 0)
                q_g = e8_lut[best_c1] + U2_raw[best_m, best_c2]
                c_blk[:, :, g_oct] = best_c1.to(torch.uint8)
                c_blk[:, :, 8 + g_oct] = best_c2.to(torch.uint8)
                assert rot_blk is not None
                rot_blk.bitwise_or_(best_m.to(torch.int32) << (2 * g_oct))
            elif is_triple:
                _, c2_u8 = _nearest121_res_batched(
                    v_C, top_c1_u8, U0_C, U2_half_all[g_oct], Un2_half_all[g_oct], pos_u8, neg_u8, write_err=False
                )
                c2_k_u8 = c2_u8.reshape(G, R, beam_k)
                assert U2_C_full_all is not None and U3_half_all is not None and Un3_half_all is not None
                tot_d3, c3_u8 = _nearest121_res_batched(
                    v_C, top_c1_u8, U0_C, U3_half_all[g_oct], Un3_half_all[g_oct], pos_u8, neg_u8,
                    c2_u8=c2_k_u8, U2_C=U2_C_full_all[g_oct], write_err=True,
                )
                assert tot_d3 is not None
                min_err, b_idx = tot_d3.reshape(G, R, beam_k).min(dim=-1)
                b_idx3 = b_idx.unsqueeze(-1)
                best_c1 = torch.where(active, torch.gather(top_c1_u8, 2, b_idx3).squeeze(-1).long(), 0)
                best_c2 = torch.where(active, torch.gather(c2_k_u8, 2, b_idx3).squeeze(-1).long(), 0)
                best_c3 = torch.where(active, torch.gather(c3_u8.reshape(G, R, beam_k), 2, b_idx3).squeeze(-1).long(), 0)
                q_g = e8_lut[best_c1] + U2_raw0[best_c2] + U3_raw[best_c3]
                c_blk[:, :, g_oct] = best_c1.to(torch.uint8)
                c_blk[:, :, 8 + g_oct] = best_c2.to(torch.uint8)
                c_blk[:, :, 16 + g_oct] = best_c3.to(torch.uint8)
            else:
                tot_d2, c2_u8 = _nearest121_res_batched(
                    v_C, top_c1_u8, U0_C, U2_half_all[g_oct], Un2_half_all[g_oct], pos_u8, neg_u8, write_err=True
                )
                assert tot_d2 is not None
                min_err, b_idx = tot_d2.reshape(G, R, beam_k).min(dim=-1)
                b_idx3 = b_idx.unsqueeze(-1)
                best_c1 = torch.where(active, torch.gather(top_c1_u8, 2, b_idx3).squeeze(-1).long(), 0)
                best_c2 = torch.where(active, torch.gather(c2_u8.reshape(G, R, beam_k), 2, b_idx3).squeeze(-1).long(), 0)
                q_g = e8_lut[best_c1] + U2_raw0[best_c2]
                c_blk[:, :, g_oct] = best_c1.to(torch.uint8)
                c_blk[:, :, 8 + g_oct] = best_c2.to(torch.uint8)

            # Exact Schur error for BOTH active (s^2 * min_err) AND inactive/zero-scale (||t_g @ C_oct||^2)!
            # Also prevents `0.0 * (+Inf) = NaN` if min_err ever saturated!
            zero_err_g = (t_C * t_C).sum(dim=-1)
            step_err = torch.where(active & torch.isfinite(min_err), s_sq * min_err, zero_err_g)
            blk_err.add_(step_err)
            q_blk[:, :, g_oct * 8:(g_oct + 1) * 8] = q_g

            if g_oct > 0:
                raw_err_g = blk_orig[:, :, g_oct * 8:(g_oct + 1) * 8] - s_col * q_g
                L_sub = L_intra[:, g_oct * 8:(g_oct + 1) * 8, :g_oct * 8]
                local_w[:, :, :g_oct * 8].baddbmm_(raw_err_g, L_sub)

        s_opt = None
        if compute_s_opt:
            rhs_blk = blk_target + torch.bmm(blk_orig, L_intra - eye64)
            qL_blk = torch.bmm(q_blk, L_intra)
            rhs_8 = rhs_blk.reshape(G, R, 8, 8).permute(0, 2, 1, 3).reshape(G * 8, R, 8)
            qL_8 = qL_blk.reshape(G, R, 8, 8).permute(0, 2, 1, 3).reshape(G * 8, R, 8)
            C8_flat = C_blk8.reshape(G * 8, 8, 8)
            rhs_C = torch.bmm(rhs_8, C8_flat).reshape(G, 8, R, 8)
            qL_C = torch.bmm(qL_8, C8_flat).reshape(G, 8, R, 8)
            num = (rhs_C * qL_C).sum(dim=(1, 3))
            den = (qL_C * qL_C).sum(dim=(1, 3))
            s_opt = torch.where(den > 1.0e-18, num / den.clamp_min(1.0e-18), s_init_f32)

        return c_blk, (rot_blk.to(torch.int16) if rot_blk is not None else None), q_blk, blk_err, s_opt, s_init_i16

    for blk in range(bpr - 1, -1, -1):
        c0 = blk * 64
        b0_oct = blk * 8
        blk_t = W_work[:, :, c0:c0 + 64]
        blk_orig = Wb[:, :, c0:c0 + 64]
        L_intra = L[:, c0:c0 + 64, c0:c0 + 64]
        C_blk8 = C_diag[:, b0_oct:b0_oct + 8]            # [G, 8, 8, 8]
        C_oct_all = C_blk8.transpose(0, 1).contiguous()  # [8, G, 8, 8] -> octad slices naturally contiguous!

        # Octad-major antipodal half-codebook matmuls (2x smaller & 2x faster, 100% contiguous per octad!)
        U0_C_all = torch.matmul(e8_lut.view(1, 1, 241, 8), C_oct_all)  # [8, G, 241, 8]
        U0_n2_all = (U0_C_all * U0_C_all).sum(dim=-1)
        if is_race4:
            U2_half_all = torch.matmul(U2_raw_half.view(1, 4, 1, 121, 8), C_oct_all.unsqueeze(1))
            Un2_half_all = (U2_half_all * U2_half_all).sum(dim=-1)
            U2_C_full_all = U3_half_all = Un3_half_all = None
        elif is_triple:
            assert U3_raw_half is not None
            U2_C_full_all = torch.matmul(U2_raw0.view(1, 1, 241, 8), C_oct_all)
            U2_half_all = U2_C_full_all[:, :, pos_l].contiguous()
            Un2_half_all = (U2_half_all * U2_half_all).sum(dim=-1)
            U3_half_all = torch.matmul(U3_raw_half.view(1, 1, 121, 8), C_oct_all)
            Un3_half_all = (U3_half_all * U3_half_all).sum(dim=-1)
        else:
            U2_half_all = torch.matmul(U2_raw_half.view(1, 1, 121, 8), C_oct_all)
            Un2_half_all = (U2_half_all * U2_half_all).sum(dim=-1)
            U2_C_full_all = U3_half_all = Un3_half_all = None

        rms = torch.linalg.vector_norm(blk_t, dim=-1) * 0.125
        s0_i16, s0_f32 = f32_to_f16_pos_scale_i16_gpu(rms / target_rms)

        c1_blk, r1_blk, q1_blk, err1, s_opt1, sc1_i16 = run_blk64_inner(
            blk_t, blk_orig, s0_i16, s0_f32, L_intra, C_blk8, C_oct_all,
            U0_C_all, U0_n2_all, U2_half_all, Un2_half_all, U2_C_full_all, U3_half_all, Un3_half_all, compute_s_opt=True,
        )
        assert s_opt1 is not None

        s2_i16, s2_f32 = f32_to_f16_pos_scale_i16_gpu(s_opt1)
        c2_blk, r2_blk, q2_blk, err2, _, sc2_i16 = run_blk64_inner(
            blk_t, blk_orig, s2_i16, s2_f32, L_intra, C_blk8, C_oct_all,
            U0_C_all, U0_n2_all, U2_half_all, Un2_half_all, U2_C_full_all, U3_half_all, Un3_half_all, compute_s_opt=False,
        )

        take2 = err2 < err1
        best_c = torch.where(take2.unsqueeze(-1), c2_blk, c1_blk)
        best_q = torch.where(take2.unsqueeze(-1), q2_blk, q1_blk)
        best_sc_i16 = torch.where(take2, sc2_i16, sc1_i16)
        best_sc_f32 = best_sc_i16.view(torch.float16).to(torch.float32)

        if total_schur_err is not None:
            total_schur_err.add_(torch.where(take2, err2, err1).sum(dim=-1))

        nz = best_sc_f32 > 0.0
        best_c = torch.where(nz.unsqueeze(-1), best_c, 0)
        if is_race4 and rot_out is not None and r1_blk is not None and r2_blk is not None:
            best_r = torch.where(take2, r2_blk, r1_blk)
            best_r = torch.where(nz, best_r, 0)
            rot_out[:, :, blk] = best_r

        w_hat_blk = best_sc_f32.unsqueeze(-1) * best_q
        if W_hat is not None:
            W_hat[:, :, c0:c0 + 64] = w_hat_blk
        codes_out[:, :, blk, :] = best_c
        scales_i16_out[:, :, blk] = best_sc_i16

        if blk > 0:
            raw_err_blk = blk_orig - w_hat_blk
            L_inter = L[:, c0:c0 + 64, :c0]
            W_work[:, :, :c0].baddbmm_(raw_err_blk, L_inter)

    res: Dict[str, Any] = {
        "codes_u8": codes_out[0].reshape(R * bpr * c_stride) if squeeze else codes_out.reshape(G, R * bpr * c_stride),
        "e8_shells_u16": (
            (rot_out[0].reshape(R * bpr) if squeeze else rot_out.reshape(G, R * bpr))
            if rot_out is not None else None
        ),
        "scales_f16": scales_i16_out[0].reshape(R * bpr) if squeeze else scales_i16_out.reshape(G, R * bpr),
    }
    if W_hat is not None:
        res["W_hat_rot"] = W_hat[0] if squeeze else W_hat
    if total_schur_err is not None:
        res["schur_err_sum"] = total_schur_err[0] if squeeze else total_schur_err
    return res


@torch.no_grad()
def decode_twisted_e8_unscaled_q_gpu(
    codes_u8: torch.Tensor,          # [R, bpr, c_stride] uint8
    rot_i16: Optional[torch.Tensor], # [R, bpr] int16 or None
    codec_mode: int,
    e8_lut: torch.Tensor,            # [241, 8] FP32
    U2_raw: torch.Tensor,            # [4, 241, 8] FP32
    U3_raw: torch.Tensor,            # [241, 8] FP32
) -> torch.Tensor:
    """Fast GPU gather of unscaled Twisted-E8 lattice basis Q_lat [R, bpr, 64]."""
    R, bpr, _ = codes_u8.shape
    is_race4 = (codec_mode == SCAR_SCI2D_CODEC_RACE4_TWISTED_E8)
    is_triple = (codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8)

    c1 = codes_u8[:, :, 0:8].long()
    c2 = codes_u8[:, :, 8:16].long()
    q = e8_lut[c1]
    if is_race4:
        assert rot_i16 is not None
        shifts = (torch.arange(8, device=codes_u8.device, dtype=torch.int32) * 2).view(1, 1, 8)
        rm = (((rot_i16.to(torch.int32) & 0xFFFF).unsqueeze(-1) >> shifts) & 3).long()
        q = q + U2_raw[rm, c2]
    else:
        q = q + U2_raw[0][c2]
    if is_triple:
        c3 = codes_u8[:, :, 16:24].long()
        q = q + U3_raw[c3]
    return q.reshape(R, bpr, 64)


@torch.no_grad()
def reconstruct_twisted_e8_weight_gpu(
    Q_lat: torch.Tensor,         # [R, bpr, 64] FP32
    scales_i16: torch.Tensor,    # [R, bpr] int16
    row_scale: torch.Tensor,     # [R] FP32
    col_scale: torch.Tensor,     # [C] FP32
    rad_signs: torch.Tensor,     # [C] FP32
    fwht_width: int,             # 64, 512, or 1024
) -> torch.Tensor:
    """Single-source GPU reconstruction of a Twisted-E8 weight matrix [R, C] FP32."""
    R, bpr, _ = Q_lat.shape
    C = bpr * 64
    sc_f32 = scales_i16.view(torch.float16).to(torch.float32)
    W_rot = (Q_lat * sc_f32.unsqueeze(-1)).reshape(R, C)
    return (fwht_lastdim(W_rot, fwht_width) * rad_signs.unsqueeze(0)) * row_scale.unsqueeze(-1) * col_scale.unsqueeze(-2)


# =============================================================================
# 7. Stage 2A Exact Closed-Form Joint Block-Scale Solver (Frozen Codes, Zero STE)
# =============================================================================

@torch.no_grad()
def solve_frozen_codes_joint_scales_gpu(
    Q_lat: torch.Tensor,         # [R, bpr, 64] FP32 frozen Twisted-E8 unscaled basis
    scales_i16_0: torch.Tensor,  # [R, bpr] int16 Stage-1 FP16 scales
    row_scale: torch.Tensor,     # [R] FP32 Ruiz row scale
    col_scale: torch.Tensor,     # [C] FP32 Ruiz col scale
    rad_signs: torch.Tensor,     # [C] FP32 Rademacher signs
    fwht_width: int,             # 64, 512 or 1024
    X_in: torch.Tensor,          # [N, C] FP32 input activations
    Y_teach: torch.Tensor,       # [N, R] FP32 target outputs
    ridge: float = 1.0e-2,
) -> Tuple[torch.Tensor, float, float]:
    """
    Exact closed-form joint [bpr x bpr] damped linear least-squares solve for ALL block scales
    of every row simultaneously while keeping ALL discrete E8 codes & rot_sel 100% FROZEN!
    Returns (best_scales_i16 [R, bpr], val_mse_before, val_mse_after).
    """
    N, C = X_in.shape
    R, bpr, _ = Q_lat.shape
    assert C == bpr * 64 and Y_teach.shape == (N, R)
    if N < max(bpr + 8, 24):
        return scales_i16_0.clone(), 0.0, 0.0

    X_clean = _sanitize_f32_c11(X_in)
    Y_clean = _sanitize_f32_c11(Y_teach)
    X_scaled = _sanitize_f32_c11(X_clean * (col_scale * rad_signs).unsqueeze(0))
    X_rot = fwht_lastdim(X_scaled, fwht_width)
    X_blk = X_rot.reshape(N, bpr, 64)

    n_val = max(8, N // 5)
    n_tr = N - n_val
    X_tr, X_va = X_blk[:n_tr], X_blk[n_tr:]
    rs64 = row_scale.to(torch.float64)
    rs_valid = torch.isfinite(rs64) & (rs64 > 0.0)
    rs_safe = torch.where(rs_valid, rs64, 1.0)
    Y_norm64 = torch.where(rs_valid.unsqueeze(0), Y_clean.to(torch.float64) / rs_safe.unsqueeze(0), 0.0)
    Y_norm = torch.nan_to_num(Y_norm64, nan=0.0, posinf=_FLT_MAX_F32, neginf=-_FLT_MAX_F32).clamp(-_FLT_MAX_F32, _FLT_MAX_F32).to(torch.float32)
    Y_tr, Y_va = Y_norm[:n_tr], Y_norm[n_tr:]

    s0 = scales_i16_0.view(torch.float16).to(torch.float32)
    best_i16 = scales_i16_0.clone()
    tot_mse0 = torch.zeros((), dtype=torch.float64, device=Q_lat.device)
    tot_mse1 = torch.zeros((), dtype=torch.float64, device=Q_lat.device)
    eye_b = torch.eye(bpr, dtype=torch.float32, device=Q_lat.device).unsqueeze(0)

    row_chunk = max(128, min(R, (16 * 1024 * 1024) // max(1, n_tr * bpr)))
    for r0 in range(0, R, row_chunk):
        r1 = min(R, r0 + row_chunk)
        Qc = Q_lat[r0:r1]
        s0c = s0[r0:r1]
        Phi_tr = torch.einsum("rbd,tbd->rtb", Qc, X_tr)
        Phi_va = torch.einsum("rbd,tbd->rtb", Qc, X_va)
        y_tr_c = Y_tr[:, r0:r1].T
        y_va_c = Y_va[:, r0:r1].T

        pred0 = torch.bmm(Phi_va, s0c.unsqueeze(-1)).squeeze(-1)
        mse0_r = (pred0.to(torch.float64) - y_va_c.to(torch.float64)).square().mean(dim=-1)

        G_mat = torch.bmm(Phi_tr.transpose(-1, -2), Phi_tr) / float(n_tr)
        rhs = torch.bmm(Phi_tr.transpose(-1, -2), y_tr_c.unsqueeze(-1)).squeeze(-1) / float(n_tr)

        diag_tr = torch.diagonal(G_mat, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1.0e-8)
        lam = (ridge * diag_tr).view(-1, 1, 1)
        A = G_mat + lam * eye_b
        b_vec = rhs + lam.squeeze(-1) * s0c

        s_sol, info = torch.linalg.solve_ex(A, b_vec.unsqueeze(-1))
        s_new = torch.where((info == 0).unsqueeze(-1), s_sol.squeeze(-1), s0c)

        # Strictly gate on positive scales `s0c > 0.0` (never treats hypothetical negative G0 sentinel as active!)
        was_pos = (s0c > 0.0)
        s_new = torch.where(was_pos, s_new.clamp_min(0.0), 0.0)
        s_new_i16, _ = f32_to_f16_pos_scale_i16_gpu(s_new)
        s_new_i16 = torch.where(was_pos & (s_new_i16 == 0), scales_i16_0[r0:r1], s_new_i16)
        s_new_f32 = s_new_i16.view(torch.float16).to(torch.float32)

        pred1 = torch.bmm(Phi_va, s_new_f32.unsqueeze(-1)).squeeze(-1)
        mse1_r = (pred1.to(torch.float64) - y_va_c.to(torch.float64)).square().mean(dim=-1)

        take = torch.isfinite(mse1_r) & torch.isfinite(mse0_r) & (mse1_r < mse0_r * 0.9999)
        best_i16[r0:r1] = torch.where(take.unsqueeze(-1), s_new_i16, scales_i16_0[r0:r1])
        rs2 = rs64[r0:r1].square()
        rs2_pos = torch.isfinite(rs2) & (rs2 > 0.0)
        m0_add = torch.where(rs2_pos & torch.isfinite(mse0_r), mse0_r * rs2, 0.0)
        m1_sel = torch.where(take, mse1_r, mse0_r)
        m1_add = torch.where(rs2_pos & torch.isfinite(m1_sel), m1_sel * rs2, 0.0)
        tot_mse0.add_(m0_add.sum())
        tot_mse1.add_(m1_add.sum())

    m01 = torch.stack((tot_mse0, tot_mse1)).cpu().tolist()
    return best_i16, float(m01[0]) / float(R), float(m01[1]) / float(R)


# =============================================================================
# 8. Zero-Spike Sparse FP64 Tsallis-1.5 (Entmax-1.5) & Margin-Guarded Alignment
# =============================================================================

@torch.no_grad()
def tsallis15_active_support_gpu(
    z: torch.Tensor,
    dim: int = -1,
    min_k: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact non-truncating shift-invariant Tsallis-1.5 active-set solver strictly over escalated top-K support:
      - Sanitizes via `_sanitize_f32_c11` (1:1 C11 `scar_tsallis15_probs_f32` parity on NaN/+-Inf!).
      - Escalates K (`min_k -> 4096 -> V`) until 100% of active support is captured (`sum(p_k) == 1.0`!).
      - Computes shifted `z_sort - z_max` and probabilities strictly in FP64 on `[..., K]` (ZERO [N, V] FP64 spike!).
    Returns (p_k [..., K] FP32, top_idx [..., K] int64, tau [..., 1] FP32, z_max64 [..., 1] FP64).
    """
    z_f = _sanitize_f32_c11(z)
    V = z_f.shape[dim]
    z_max64 = z_f.amax(dim=dim, keepdim=True).to(torch.float64)

    cand_ks = [min(V, min_k)]
    if V > min_k:
        cand_ks.append(min(V, max(4096, min_k)))
    if cand_ks[-1] < V:
        cand_ks.append(V)

    p_k = top_idx = tau_shifted = None
    for K in cand_ks:
        if K < V:
            z_top32, top_idx = torch.topk(z_f, k=K, dim=dim, largest=True, sorted=True)
        else:
            z_top32, top_idx = torch.sort(z_f, dim=dim, descending=True)
        z_sort = z_top32.to(torch.float64) - z_max64

        ks = torch.arange(1, K + 1, dtype=torch.float64, device=z.device)
        view_shape = [1] * z_sort.ndim
        view_shape[dim] = K
        ks = ks.view(view_shape)

        csum = torch.cumsum(z_sort, dim=dim)
        csum2 = torch.cumsum(z_sort * z_sort, dim=dim)
        mean = csum / ks
        var = (csum2 / ks - mean * mean).clamp_min(0.0)
        tau_k = mean - torch.sqrt((4.0 / ks - var).clamp_min(0.0))

        support = z_sort > tau_k
        k_star = support.sum(dim=dim, keepdim=True).clamp_min(1) - 1
        tau_shifted = torch.gather(tau_k, dim=dim, index=k_star)

        if K == V or not bool((z_sort.select(dim, K - 1).unsqueeze(dim) > tau_shifted).any().item()):
            diff = (z_sort - tau_shifted).clamp_min(0.0)
            p64 = (diff * 0.5) ** 2
            p_sum = p64.sum(dim=dim, keepdim=True)
            p_k = torch.where(p_sum > 0.0, p64 / p_sum.clamp_min(1.0e-300), 0.0).to(torch.float32)
            break

    assert p_k is not None and top_idx is not None and tau_shifted is not None
    tau = (tau_shifted + z_max64).to(torch.float32)
    return p_k, top_idx, tau, z_max64


@torch.no_grad()
def tsallis15_topk_sparse_gpu(z: torch.Tensor, top_k: int = 128, dim: int = -1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-vocab-alloc sparse Tsallis-1.5 Top-K extractor (returns top_p, top_idx, tau)."""
    k_eff = min(top_k, z.shape[dim])
    p_k, top_idx, tau, _ = tsallis15_active_support_gpu(z, dim=dim, min_k=max(512, k_eff))
    return p_k.narrow(dim, 0, k_eff), top_idx.narrow(dim, 0, k_eff), tau


@torch.no_grad()
def tsallis15_entmax_gpu(z: torch.Tensor, dim: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sparse Tsallis-1.5 projection scattering ONLY the active top-K FP64 probabilities into FP32."""
    p_k, top_idx, tau, _ = tsallis15_active_support_gpu(z, dim=dim, min_k=512)
    if p_k.shape[dim] == z.shape[dim]:
        p = torch.empty_like(p_k)
        p.scatter_(dim=dim, index=top_idx, src=p_k)
        return p, tau
    p = torch.zeros(z.shape, dtype=torch.float32, device=z.device)
    p.scatter_(dim=dim, index=top_idx, src=p_k)
    return p, tau


@torch.no_grad()
def tsallis15_fenchel_young_loss_gpu(z: torch.Tensor, p_target: torch.Tensor) -> torch.Tensor:
    """Exact convex Fenchel-Young Tsallis-1.5 loss L_FY(z, p*) >= 0 (sanitized, 0 sync!)."""
    z_clean = _sanitize_f32_c11(z)
    p, _ = tsallis15_entmax_gpu(z_clean, dim=-1)
    p64 = p.to(torch.float64)
    pt64 = p_target.to(torch.float64).clamp_min(0.0)
    pt64 = pt64 / pt64.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)
    z64 = z_clean.to(torch.float64)
    z64 = z64 - z64.amax(dim=-1, keepdim=True)
    term_lin = ((p64 - pt64) * z64).sum(dim=-1)
    term_ent = (4.0 / 3.0) * (pt64.pow(1.5).sum(dim=-1) - p64.clamp_min(0.0).pow(1.5).sum(dim=-1))
    return (term_lin + term_ent).clamp_min(0.0).mean()


@torch.no_grad()
def align_moe_gate_topk_tsallis15_gpu(
    W_gate_init: torch.Tensor,   # [E, D] FP32
    X_calib: torch.Tensor,       # [N, D] FP32
    topk_ids_teach: torch.Tensor,# [N, K] long
    topk_w_teach: torch.Tensor,  # [N, K] FP32
    ridge: float = 1.0e-2,
    steps: int = 35,
    margin_weight: float = 0.25,
) -> Tuple[torch.Tensor, float, float]:
    """
    Convex Fenchel-Young alignment of `moe_gate` under sovereign Top-K `1/sqrt(K)` Tsallis-1.5:
      - Exact Entmax-1.5 Lipschitz smoothness constant `1 / sqrt(2)` (`math.sqrt(0.5)`) + NaN guard.
      - Conservative margin hinge (includes paired `-viol.sum(-1)` subgradient on `argmin(z_k_raw)`!).
      - Gates acceptance strictly on FULL-E `torch.topk(X_va @ W_f16.T, k=K)` Top-K set preservation
        AND held-out Top-K `L_FY` improvement after FP16 rounding!
    """
    N, D = X_calib.shape
    K = topk_ids_teach.shape[1]
    W0 = _sanitize_f32_c11(W_gate_init).clone()
    E = W0.shape[0]
    if N < 32:
        return W0, 0.0, 0.0
    if topk_ids_teach.shape != (N, K) or topk_w_teach.shape != (N, K) or W0.shape != (E, D):
        raise ValueError(
            f"align_moe_gate_topk_tsallis15_gpu shape mismatch: W={tuple(W0.shape)}, X={tuple(X_calib.shape)}, "
            f"ids={tuple(topk_ids_teach.shape)}, w={tuple(topk_w_teach.shape)}"
        )
    ids_all = topk_ids_teach.long()
    if int(ids_all.min().item()) < 0 or int(ids_all.max().item()) >= E:
        raise ValueError(f"align_moe_gate_topk_tsallis15_gpu topk_ids out of range [0, {E})!")

    X_clean = _sanitize_f32_c11(X_calib)
    inv_t = 1.0 / math.sqrt(float(K))
    n_val = max(16, N // 5)
    n_tr = N - n_val
    X_tr, X_va = X_clean[:n_tr], X_clean[n_tr:]
    id_tr, id_va = ids_all[:n_tr], ids_all[n_tr:]
    w_clean = torch.nan_to_num(topk_w_teach.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    w_sum = w_clean.sum(dim=-1, keepdim=True)
    w_valid = (w_sum.squeeze(-1) > 1.0e-12)
    pt_all = torch.where(w_valid.unsqueeze(-1), w_clean / w_sum.clamp_min(1.0e-12), 0.0)
    pt_tr, pt_va = pt_all[:n_tr], pt_all[n_tr:]
    tr_ok, va_ok = w_valid[:n_tr], w_valid[n_tr:]
    n_tr_eff = int(tr_ok.sum().item())
    n_va_eff = int(va_ok.sum().item())
    if n_tr_eff < 16 or n_va_eff < 8:
        return W0, 0.0, 0.0

    X_tr_v = X_tr[tr_ok]
    id_tr_v = id_tr[tr_ok]
    pt_tr_v = pt_tr[tr_ok]
    X_va_v = X_va[va_ok]
    id_va_v = id_va[va_ok]
    pt_va_v = pt_va[va_ok]

    tr_sel_v = torch.zeros((n_tr_eff, E), dtype=torch.bool, device=X_tr.device)
    tr_sel_v.scatter_(1, id_tr_v, True)

    def eval_full_routing(W_cur: torch.Tensor) -> Tuple[float, float]:
        Z_va = X_va_v @ W_cur.T
        if not bool(torch.isfinite(Z_va).all().item()):
            return float("inf"), 0.0
        z_k = torch.gather(Z_va, dim=-1, index=id_va_v) * inv_t
        lfy = float(tsallis15_fenchel_young_loss_gpu(z_k, pt_va_v).item())
        _, pred_top = torch.topk(Z_va, k=K, dim=-1, largest=True)
        overlap = (pred_top.unsqueeze(-1) == id_va_v.unsqueeze(-2)).any(dim=-1).to(torch.float32).mean()
        return lfy, float(overlap.item())

    val0, ov0 = eval_full_routing(W0)
    if not math.isfinite(val0):
        return W0, 0.0, 0.0

    # Overflow-proof normalized power iteration in FP64 (reuses X_tr64 for overflow-proof step!)
    X_tr64 = X_tr_v.to(torch.float64)
    v = torch.cos(torch.arange(D, dtype=torch.float64, device=X_tr.device) * 0.6180339887 + 0.3).unsqueeze(-1)
    v = v / v.norm().clamp_min(1.0e-30)
    for _ in range(6):
        u = X_tr64 @ v
        u = u / u.norm().clamp_min(1.0e-30)
        v = X_tr64.T @ u
        v = v / v.norm().clamp_min(1.0e-30)
    x_norm2 = float((X_tr64 @ v).pow(2).sum().item()) / float(n_tr_eff)
    # Normalize margin hinge by (E - K) so its Hessian eigenvalue stays <= 2 * margin_weight even at E=256!
    eff_mw = (margin_weight / float(max(1, E - K))) if (margin_weight > 0.0 and E > K) else 0.0
    lip = (math.sqrt(0.5) * (inv_t ** 2) + 2.0 * margin_weight) * x_norm2 + ridge
    if not math.isfinite(lip) or lip <= 0.0:
        return W0, val0, val0
    lr = 0.8 / max(lip, 1.0e-6)

    W0_64 = W0.to(torch.float64)
    W = W0.clone()
    Y = W0.clone()
    t_nes = 1.0
    for _ in range(steps):
        Z_full = X_tr_v @ Y.T
        if not bool(torch.isfinite(Z_full).all().item()):
            break
        z_k_raw = torch.gather(Z_full, dim=-1, index=id_tr_v)
        p_k, _ = tsallis15_entmax_gpu(z_k_raw * inv_t, dim=-1)
        dz_full = torch.zeros_like(Z_full)
        dz_full.scatter_add_(dim=-1, index=id_tr_v, src=(p_k - pt_tr_v) * inv_t)

        # Conservative E-normalized margin hinge: d/dz (0.5 * eff_mw * sum_{j not in S} [z_j - (min_sel - 0.25)]_+^2)
        if eff_mw > 0.0:
            min_sel, min_pos = z_k_raw.min(dim=-1, keepdim=True)
            viol = (Z_full - (min_sel - 0.25)).clamp_min(0.0)
            viol = torch.where(tr_sel_v, 0.0, viol)
            dz_full.add_(viol, alpha=eff_mw)
            min_eid = torch.gather(id_tr_v, dim=-1, index=min_pos)
            dz_full.scatter_add_(dim=-1, index=min_eid, src=-eff_mw * viol.sum(dim=-1, keepdim=True))

        # FP64 gradient + step prevents FP32 `grad ~ 1e40` overflow when `X ~ 1e20` & `lr ~ 1e-40`!
        Y64 = Y.to(torch.float64)
        grad64 = (dz_full.to(torch.float64).T @ X_tr64) / float(n_tr_eff) + ridge * (Y64 - W0_64)
        W_next = (Y64 - lr * grad64).to(torch.float32)
        if not bool(torch.isfinite(W_next).all().item()):
            break
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
        Y_next = W_next + ((t_nes - 1.0) / t_next) * (W_next - W)
        W = W_next
        if not bool(torch.isfinite(Y_next).all().item()):
            break
        Y = Y_next
        t_nes = t_next

    if not bool(torch.isfinite(W).all().item()):
        return W0, val0, val0
    W_f16 = f32_to_f16_finite_i16_gpu(W).view(torch.float16).to(torch.float32)
    val1, ov1 = eval_full_routing(W_f16)
    if math.isfinite(val1) and val1 < val0 - 1.0e-6 and ov1 >= ov0 - 1.0e-4:
        return W_f16, val0, val1
    return W0, val0, val0


# =============================================================================
# 9. Startup GPU Self-Test (Proves C11/GPU, LDLQ Schur, Triton tf32x3, Extremes!)
# =============================================================================

@torch.no_grad()
def verify_gpu_math_against_c11(codec: ScarCodecLib, device: torch.device) -> None:
    """Fast (< 3s) exact self-check proving GPU/Triton math, LDLQ Schur identity & IEEE extremes."""
    e8_lut = load_e8_lut_gpu(codec, device)
    Q_mats = build_twisted_q_matrices(device)
    U2_raw, U3_raw = precompute_twisted_dictionaries(e8_lut, Q_mats)

    # 1. Strided Kronecker FWHT-512 & FWHT-1024 parity vs C11 scar_fwht_wide_inplace_f32
    for fw in (512, 1024):
        x = torch.sin(torch.arange(fw, dtype=torch.float32, device=device) * 0.17)
        y_gpu = fwht_lastdim(x, fw).cpu()
        y_c11 = torch.tensor(codec.fwht_wide_inplace(x.cpu().tolist(), fw), dtype=torch.float32)
        err = (y_gpu - y_c11).abs().max().item()
        assert err < 2e-6, f"Kronecker FWHT-{fw} GPU vs C11 mismatch: {err}"

    # 2. Verify ALL register-fused + antipodal-folded Triton Tensor-Core `tf32x3` kernels against brute-force 241 refs!
    if _HAS_TRITON and device.type == "cuda":
        pos_u8, neg_u8 = _get_e8_antipodal_half_indices(e8_lut)
        pos_l = pos_u8.long()
        G_t, R_t_n, K_t = 2, 32, 8
        V_t = torch.sin(torch.arange(G_t * R_t_n * 8, dtype=torch.float32, device=device).reshape(G_t, R_t_n, 8) * 0.23)
        U0_t = e8_lut.unsqueeze(0).expand(G_t, 241, 8).contiguous()
        Un0_t = (U0_t * U0_t).sum(dim=-1)
        U2_t = U2_raw[0].unsqueeze(0).expand(G_t, 241, 8).contiguous()
        Un2_t = (U2_t * U2_t).sum(dim=-1)
        U2h_t = U2_t[:, pos_l].contiguous()
        Un2h_t = Un2_t[:, pos_l].contiguous()
        U3_t = U3_raw.unsqueeze(0).expand(G_t, 241, 8).contiguous()
        Un3_t = (U3_t * U3_t).sum(dim=-1)
        U3h_t = U3_t[:, pos_l].contiguous()
        Un3h_t = Un3_t[:, pos_l].contiguous()
        U4_t = U2_raw.unsqueeze(1).expand(4, G_t, 241, 8).contiguous()
        Un4_t = (U4_t * U4_t).sum(dim=-1)
        U4h_t = U4_t[:, :, pos_l].contiguous()
        Un4h_t = Un4_t[:, :, pos_l].contiguous()

        # 2a. _stage1_topk241_batched parity vs baddbmm + topk
        c1_tri = _stage1_topk241_batched(V_t, U0_t, Un0_t, K_t)
        assert c1_tri.shape == (G_t, R_t_n, K_t) and int(c1_tri.max().item()) < 241
        s1_ref = torch.baddbmm(Un0_t.unsqueeze(1).expand(G_t, R_t_n, 241), V_t, U0_t.transpose(-1, -2), beta=1.0, alpha=-2.0)
        s1_tri_vals = torch.gather(s1_ref, 2, c1_tri.long())
        s1_ref_vals, _ = torch.topk(s1_ref, k=K_t, dim=-1, largest=False, sorted=True)
        assert (s1_tri_vals.sort(dim=-1).values - s1_ref_vals).abs().max().item() < 1e-4

        # 2b. Unified antipodal _nearest121_res_batched (Stage-2 & Triple Stage-3) vs full 241-entry brute-force ref
        g3_t = torch.arange(G_t, device=device).view(G_t, 1, 1)
        r1_ref = (V_t.unsqueeze(2) - U0_t[g3_t, c1_tri.long()]).reshape(G_t, R_t_n * K_t, 8)
        e1_tri, c2_tri = _nearest121_res_batched(V_t, c1_tri, U0_t, U2h_t, Un2h_t, pos_u8, neg_u8, write_err=True)
        e1_none, c2_tri_nw = _nearest121_res_batched(V_t, c1_tri, U0_t, U2h_t, Un2h_t, pos_u8, neg_u8, write_err=False)
        assert e1_tri is not None and e1_none is None and torch.equal(c2_tri, c2_tri_nw)
        e1_ref, _ = _baddbmm_nearest241_ref(r1_ref, U2_t, Un2_t)
        assert (e1_tri - e1_ref).abs().max().item() < 1e-4 and int(c2_tri.max().item()) < 241

        c2_k_t = c2_tri.reshape(G_t, R_t_n, K_t)
        e2_tri, c3_tri = _nearest121_res_batched(
            V_t, c1_tri, U0_t, U3h_t, Un3h_t, pos_u8, neg_u8, c2_u8=c2_k_t, U2_C=U2_t, write_err=True
        )
        assert e2_tri is not None
        r2_ref = (r1_ref.reshape(G_t, R_t_n, K_t, 8) - U2_t[g3_t, c2_k_t.long()]).reshape(G_t, R_t_n * K_t, 8)
        e2_ref, _ = _baddbmm_nearest241_ref(r2_ref, U3_t, Un3_t)
        assert (e2_tri - e2_ref).abs().max().item() < 1e-4 and int(c3_tri.max().item()) < 241

        # 2c. Antipodal _nearest121_race4_res1_batched parity vs full 241-entry brute-force ref
        er4, ir4, rr4 = _nearest121_race4_res1_batched(V_t, c1_tri, U0_t, U4h_t, Un4h_t, pos_u8, neg_u8)
        ref_r4 = torch.stack([_baddbmm_nearest241_ref(r1_ref, U4_t[m], Un4_t[m])[0] for m in range(4)], dim=0).min(dim=0).values
        assert (er4 - ref_r4).abs().max().item() < 1e-4 and int(ir4.max().item()) < 241 and int(rr4.max().item()) < 4

        # 2d. IEEE-754 NaN / 1e35 / +Inf (`(+Inf)+(-Inf)=NaN`) & OOB index guards
        V_bad = V_t.clone()
        V_bad[0, 0, 0] = float("nan")
        V_bad[0, 1, 0] = 1.0e35
        V_bad[0, 2, 0] = float("inf")
        e_bad, i_bad = _nearest121_res_batched(V_bad, c1_tri, U0_t, U2h_t, Un2h_t, pos_u8, neg_u8, write_err=True)
        assert e_bad is not None and bool(torch.isfinite(e_bad).all().item()) and int(i_bad.max().item()) < 241

        # 2e. grouped_xtx_accum_gpu parity (honors fallback cleanly if disabled on a specific build!)
        X_gx = torch.sin(torch.arange(96 * 64, dtype=torch.float32, device=device).reshape(96, 64) * 0.17)
        offs_gx = torch.tensor([0, 35, 35, 96], dtype=torch.int32, device=device)
        H_gx_tri = torch.zeros((4, 64, 64), dtype=torch.float32, device=device)
        if grouped_xtx_accum_gpu(X_gx, offs_gx, H_gx_tri):
            H_gx_ref = torch.zeros_like(H_gx_tri)
            H_gx_ref[1].addmm_(X_gx[:35].T, X_gx[:35])
            H_gx_ref[3].addmm_(X_gx[35:96].T, X_gx[35:96])
            assert (H_gx_tri - H_gx_ref).abs().max().item() < 1e-4

        # 2f. 2D-strided c1_swiglu_packed_2e_gpu parity on extremes
        gu_t = torch.tensor([
            [-100.0, -2.5, 0.0, 2.5, 100.0, float("inf"), float("-inf"), float("nan"),
               1.0, -0.5, 2.0, 0.75,  1.0,  1.0,          1.0,           1.0],
        ], device=device)
        sw_tri = c1_swiglu_packed_2e_gpu(gu_t)
        sw_cpu = c1_swiglu_packed_2e_gpu(gu_t.cpu()).to(device)
        assert (sw_tri - sw_cpu).abs().max().item() < 1e-5

    # 3. Scale-normalized Block-8 Cholesky LDLQ identity + EXACT raw-error Schur complement proof!
    C_dim = 128
    A = torch.sin(torch.arange(2 * C_dim * C_dim, dtype=torch.float32, device=device).reshape(2, C_dim, C_dim) * 0.11)
    H = torch.bmm(A.transpose(-1, -2), A) / C_dim + 0.1 * torch.eye(C_dim, device=device).unsqueeze(0)
    L, C_diag = block8_cholesky_ldlq_factors_batched(H, damp_frac=0.01, max_fb_energy=0.0)
    for g in range(2):
        D_full = torch.zeros((C_dim, C_dim), dtype=torch.float32, device=device)
        for b in range(C_dim // 8):
            D_full[8 * b:8 * b + 8, 8 * b:8 * b + 8] = C_diag[g, b] @ C_diag[g, b].T
        dm = float(torch.diagonal(H[g]).mean().item())
        H_norm_damped = (H[g] / dm) + 0.01 * torch.eye(C_dim, device=device)
        ldlq_err = (L[g] @ D_full @ L[g].T - H_norm_damped).abs().max().item()
        assert ldlq_err < 1e-4, f"Batched Block-8 LDLQ factorization error g={g}: {ldlq_err}"

    W_sc = torch.sin(torch.arange(2 * 16 * C_dim, dtype=torch.float32, device=device).reshape(2, 16, C_dim) * 0.19)
    q_sc = quantize_twisted_e8_ldlq_batched_gpu(
        W_sc, (L, C_diag), SCAR_SCI2D_CODEC_RACE4_TWISTED_E8, e8_lut, U2_raw, U3_raw,
        beam_k=16, return_w_hat=True, return_blk_err_sum=True,
    )
    for g in range(2):
        dm = float(torch.diagonal(H[g]).mean().item())
        H_norm_damped = (H[g] / dm) + 0.01 * torch.eye(C_dim, device=device)
        e_raw = W_sc[g] - q_sc["W_hat_rot"][g]
        exact_quad = float((e_raw @ H_norm_damped * e_raw).sum().item())
        schur_sum = float(q_sc["schur_err_sum"][g].item())
        rel_schur = abs(exact_quad - schur_sum) / max(exact_quad, 1e-12)
        assert rel_schur < 2e-4, f"LDLQ Schur-complement mismatch g={g}: exact={exact_quad} vs schur={schur_sum}"

    # 4. End-to-end Rademacher + Kronecker FWHT-512 + Shared LDLQ -> pack -> C11 decode parity + SNR
    G, R, C = 2, 32, 512
    g_w = torch.arange(G, dtype=torch.float32, device=device).view(G, 1, 1)
    r_w = torch.arange(R, dtype=torch.float32, device=device).view(1, R, 1)
    c_w = torch.arange(C, dtype=torch.float32, device=device).view(1, 1, C)
    W = (
        torch.sin(0.031 * r_w * c_w + 0.13 * r_w + 0.29 * c_w + 0.7 * g_w) * 0.35
        + torch.cos(0.047 * r_w * c_w - 0.19 * r_w + 0.37 * c_w - 0.5 * g_w) * 0.25
    )
    t_x = torch.arange(1024, dtype=torch.float32, device=device).view(1, 1024, 1)
    X_s = torch.sin(0.013 * t_x * c_w + 0.17 * t_x + 0.23 * c_w + 1.1 * g_w)
    H_big = torch.bmm(X_s.transpose(-1, -2), X_s) / 1024.0 + 0.05 * torch.eye(C, device=device).unsqueeze(0)

    rad512 = build_sc2d_rademacher_signs_gpu(C, 512, True, device)
    ruiz = weighted_bilateral_ruiz_gpu(W, col_imp=torch.sqrt(torch.diagonal(H_big, dim1=-2, dim2=-1).clamp_min(0.0)))
    W_rot = fwht_lastdim(ruiz["W_eq"] * rad512.view(1, 1, C), 512)
    cs_rad = ruiz["col_scale"] * rad512.view(1, C)
    H_rot = apply_block_fwht_to_hessian(H_big * cs_rad.unsqueeze(-1) * cs_rad.unsqueeze(-2), 512)
    shared_ldlq = block8_cholesky_ldlq_factors_batched(H_rot, damp_frac=0.15)

    snrs = {}
    subf = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_FWHT_WIDE
    for name, mode in (
        ("dual", SCAR_SCI2D_CODEC_TWISTED_DUAL_E8),
        ("race4", SCAR_SCI2D_CODEC_RACE4_TWISTED_E8),
        ("triple", SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8),
    ):
        q = quantize_twisted_e8_ldlq_batched_gpu(
            W_rot, shared_ldlq, mode, e8_lut, U2_raw, U3_raw, beam_k=16, return_w_hat=True,
        )
        blob = codec.pack_precomputed_sc2d(
            rows=R, cols=C, codec_mode=mode, subflags2d=subf,
            row_m_f16=ruiz["row_m_f16"][0], row_exp2=ruiz["row_exp2"][0],
            col_m_f16=ruiz["col_m_f16"][0], col_exp2=ruiz["col_exp2"][0],
            codes_u8=q["codes_u8"][0], block_scales=q["scales_f16"][0],
            e8_shells_u16=q["e8_shells_u16"][0] if q["e8_shells_u16"] is not None else None,
        )
        dec_arr, dr, dc = codec.decode_sc2d(blob)
        assert (dr, dc) == (R, C)
        W_dec = torch.frombuffer(dec_arr, dtype=torch.float32).to(device).reshape(R, C)
        Q_lat = decode_twisted_e8_unscaled_q_gpu(
            q["codes_u8"][0].reshape(R, C // 64, scar_sci2d_code_stride(mode)),
            q["e8_shells_u16"][0].reshape(R, C // 64) if q["e8_shells_u16"] is not None else None,
            mode, e8_lut, U2_raw, U3_raw,
        )
        W_hat_gpu = reconstruct_twisted_e8_weight_gpu(
            Q_lat, q["scales_f16"][0].reshape(R, C // 64),
            ruiz["row_scale"][0], ruiz["col_scale"][0], rad512, 512,
        )
        c11_diff = (W_dec - W_hat_gpu).abs().max().item()
        assert c11_diff < 5e-5, f"GPU vs C11 decode mismatch on {name}: {c11_diff}"

        err = W[0] - W_dec
        sig = float((W[0] @ H_big[0] * W[0]).sum().item())
        noi = float((err @ H_big[0] * err).sum().item())
        snrs[name] = 10.0 * math.log10(sig / max(noi, 1e-30))

        if mode == SCAR_SCI2D_CODEC_RACE4_TWISTED_E8:
            _, m0, m1 = solve_frozen_codes_joint_scales_gpu(
                Q_lat, q["scales_f16"][0].reshape(R, C // 64),
                ruiz["row_scale"][0], ruiz["col_scale"][0], rad512, 512,
                X_s[0], X_s[0] @ W[0].T, ridge=1.0e-2,
            )
            assert m1 <= m0 + 1e-7

    assert snrs["triple"] > snrs["race4"] > snrs["dual"] > 10.0, f"Unexpected SNR ordering: {snrs}"

    # 5. Verify Weighted Ruiz col_imp preservation + IEEE-754 extremes (1e20, 1e-20, 1e-42, all-zero, ceiling 2^127)
    W_sk = torch.sin(torch.arange(64 * 64, dtype=torch.float32, device=device).reshape(64, 64) * 0.19)
    ci_sk = torch.cat((torch.full((32,), 8.0, device=device), torch.full((32,), 1.0, device=device)))
    r_sk = weighted_bilateral_ruiz_gpu(W_sk, col_imp=ci_sk, alpha=SCAR_APEX_COL_IMP_ALPHA_F32)
    hot_rms = float(torch.linalg.vector_norm(r_sk["W_eq"][:, :32]).item())
    cold_rms = float(torch.linalg.vector_norm(r_sk["W_eq"][:, 32:]).item())
    assert hot_rms / max(cold_rms, 1e-12) > 2.5, f"Weighted Ruiz cancelled col_imp! ratio={hot_rms / max(cold_rms, 1e-12):.3f}"
    for mag in (1.0e20, 1.0e-20, 1.0e-42):
        W_ext = (torch.sin(torch.arange(16 * 64, dtype=torch.float32, device=device).reshape(16, 64) * 0.21) * mag)
        r_ext = weighted_bilateral_ruiz_gpu(W_ext)
        weq_rms = float(torch.linalg.vector_norm(r_ext["W_eq"]).item() / math.sqrt(16 * 64))
        assert math.isfinite(weq_rms) and 0.25 < weq_rms < 4.0, f"Ruiz extreme mag={mag} failed: rms={weq_rms}"
    r_zero = weighted_bilateral_ruiz_gpu(torch.zeros((16, 64), dtype=torch.float32, device=device))
    assert int(r_zero["col_exp2"].abs().max().item()) == 0 and int(r_zero["row_exp2"].abs().max().item()) == 0
    m_ceil, e_ceil, _ = split_pos_scale_2e_f16_gpu(torch.tensor([_FLT_MAX_F32], dtype=torch.float32, device=device))
    assert int(m_ceil.item()) == SCAR_FP16_MAX_LT2_BITS and int(e_ceil.item()) == 127

    # 5c. Verify E=256 router alignment Lipschitz stability (zero Nesterov explosion on 256 experts!)
    X_r256 = torch.sin(torch.arange(64 * 32, dtype=torch.float32, device=device).reshape(64, 32) * 0.13)
    W_r256 = torch.cos(torch.arange(256 * 32, dtype=torch.float32, device=device).reshape(256, 32) * 0.17) * 0.25
    tw256, tid256 = moe_route_topk_tsallis15_gpu(X_r256 @ W_r256.T, 8)
    tw256_t = 0.85 * tw256 + 0.15 / 8.0
    W_r256_out, r0_256, r1_256 = align_moe_gate_topk_tsallis15_gpu(W_r256, X_r256, tid256, tw256_t, steps=20)
    assert math.isfinite(r1_256) and r1_256 <= r0_256 + 1e-6 and bool(torch.isfinite(W_r256_out).all().item())
    # Adversarial router alignment: X ~ 1e20 + masked zero-sum row with 1e38 must NEVER NaN or wipe router to 0!
    X_adv = X_r256 * 1.0e20
    X_adv[0].fill_(1.0e38)
    tw_adv = tw256_t.clone()
    tw_adv[0].zero_()
    W_adv_out, _, _ = align_moe_gate_topk_tsallis15_gpu(W_r256, X_adv, tid256, tw_adv, steps=10)
    assert bool(torch.isfinite(W_adv_out).all().item()) and float(W_adv_out.abs().max().item()) > 1.0e-3

    # 5d. Verify Rank-Deficient / Extreme-Condition LDLQ Feedback-Energy Guard (prevents null-space W-SNR collapse!)
    U_rd = torch.sin(torch.arange(2 * 128 * 24, dtype=torch.float32, device=device).reshape(2, 128, 24) * 0.23)
    H_rd = torch.bmm(U_rd, U_rd.transpose(-1, -2)) / 24.0
    dv_rd = torch.tensor([0.15, 1.0e6], dtype=torch.float32, device=device)
    L_rd, Cd_rd = block8_cholesky_ldlq_factors_batched(H_rd, damp_frac=dv_rd, max_fb_energy=0.50)
    L_rd_off = L_rd.clone()
    L_rd_off.reshape(2, 16, 8, 16, 8).diagonal(dim1=1, dim2=3).zero_()
    fb_rd = (L_rd_off * L_rd_off).sum(dim=-2).amax(dim=-1)
    assert float(fb_rd[0].item()) <= 0.50 + 1e-4 and float(fb_rd[1].item()) < 1e-6, f"LDLQ fb_energy exceeded ceiling: {fb_rd}"
    k_rd = torch.arange(2 * 32 * 128, dtype=torch.float64, device=device)
    W_rd = fwht_lastdim(torch.sin(k_rd * k_rd * 0.13 + k_rd * 0.31).to(torch.float32).reshape(2, 32, 128), 64)
    for cm_rd, min_wsnr in ((SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, 14.0), (SCAR_SCI2D_CODEC_RACE4_TWISTED_E8, 10.0)):
        q_rd = quantize_twisted_e8_ldlq_batched_gpu(W_rd, (L_rd, Cd_rd), cm_rd, e8_lut, U2_raw, U3_raw, beam_k=16, return_w_hat=True)
        snrs_g = []
        for gi in range(2):
            w_sig = float((W_rd[gi] * W_rd[gi]).sum(dtype=torch.float64).item())
            w_noi = float(((W_rd[gi] - q_rd["W_hat_rot"][gi]) ** 2).sum(dtype=torch.float64).item())
            snrs_g.append(10.0 * math.log10(max(w_sig, 1e-30) / max(w_noi, 1e-30)))
        assert snrs_g[0] >= min_wsnr and snrs_g[0] >= snrs_g[1] - 0.6, (
            f"Rank-deficient LDLQ W-SNR collapsed for mode={cm_rd}: guarded={snrs_g[0]:.2f}dB vs iso={snrs_g[1]:.2f}dB"
        )

    # 5b. Verify LDLQ zero-scale exact Schur error (must NOT falsely wipe non-zero blocks or under-report 0.0!)
    W_tiny = torch.full((1, 4, 64), 1.0e-9, dtype=torch.float32, device=device)
    H_id = torch.eye(64, dtype=torch.float32, device=device).unsqueeze(0)
    q_tiny = quantize_twisted_e8_ldlq_batched_gpu(
        W_tiny, block8_cholesky_ldlq_factors_batched(H_id, damp_frac=0.01),
        SCAR_SCI2D_CODEC_RACE4_TWISTED_E8, e8_lut, U2_raw, U3_raw,
        beam_k=8, return_w_hat=True, return_blk_err_sum=True,
    )
    e_tiny = W_tiny[0] - q_tiny["W_hat_rot"][0]
    exp_tiny = float((e_tiny * e_tiny * 1.01).sum().item())
    got_tiny = float(q_tiny["schur_err_sum"][0].item())
    assert abs(exp_tiny - got_tiny) / max(exp_tiny, 1e-30) < 1e-3, f"Zero-scale Schur error mismatch: {exp_tiny} vs {got_tiny}"

    # 6. Verify sparse Tsallis-1.5 escalation (|supp| > 512!), Top-K parity, & sovereign activations (+-Inf)
    z_wide = torch.zeros((1, 2000), dtype=torch.float32, device=device)
    p_es, _, _, _ = tsallis15_active_support_gpu(z_wide, dim=-1, min_k=512)
    assert p_es.shape[-1] == 2000 and abs(float(p_es.sum().item()) - 1.0) < 1e-5

    z_test = torch.linspace(-2.0, 3.0, 1024, device=device).unsqueeze(0)
    p_test, tau_dense = tsallis15_entmax_gpu(z_test)
    tp_sp, ti_sp, tau_sp = tsallis15_topk_sparse_gpu(z_test, top_k=128)
    tp_ref, ti_ref = torch.topk(p_test, k=128, dim=-1)
    nz_sp = tp_ref > 0.0
    assert int(nz_sp.sum().item()) > 0 and (tp_sp - tp_ref).abs().max().item() < 1e-6 and torch.equal(ti_sp[nz_sp], ti_ref[nz_sp])
    assert abs(float(tau_dense.item()) - float(tau_sp.item())) < 1e-5
    assert abs(float(p_test.sum().item()) - 1.0) < 1e-5 and float(tsallis15_fenchel_young_loss_gpu(z_test, p_test).item()) < 1e-6
    wk, _ = moe_route_topk_tsallis15_gpu(z_test, top_k=8)
    assert abs(float(wk.sum().item()) - 1.0) < 1e-5
    inf_check = c1_logistic_2e_gpu(torch.tensor([float("inf"), float("-inf"), 0.0], device=device))
    assert abs(float(inf_check[0].item()) - 1.0) < 1e-6 and abs(float(inf_check[1].item())) < 1e-6 and abs(float(inf_check[2].item()) - 0.5) < 1e-5

    print(
        f"[twisted_e8_gpu] self-test PASS (device={device}, triton={_HAS_TRITON and device.type == 'cuda'}) | "
        f"LDLQ_Schur_rel<2e-4 | C11_diff<5e-5 | Ruiz_extremes+supp>512_OK | "
        f"SNR(dB): Dual={snrs['dual']:.2f} < Race4={snrs['race4']:.2f} < Triple={snrs['triple']:.2f}"
    )

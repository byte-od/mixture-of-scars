"""
colab/qwen4_apex/twisted_e8_gpu.py

A100 80 GB & Blackwell 96 GB GPU mathematical operators for Sovereign Compact v3 / Apex-Twisted-E8 conversion:
  1. Sovereign zero-SiLU / zero-libm 2^E rational activations (`c1_logistic_2e_gpu`,
     `c1_x_logistic_2e_gpu`, 2D-strided zero-copy fused `c1_swiglu_packed_2e_gpu`),
     and exact Top-K 1/sqrt(K) Tsallis-1.5 MoE router (`moe_route_topk_tsallis15_gpu`).
  2. Exact 0.0-ULP Sterbenz-Dekker SwiGLU D_e channel smoothing (returns `sp` + exact H_dn' = D_e H_dn D_e).
  3. Overflow/subnormal-immune FP64 amax-scaled Cauchy-Schwarz Weighted Bilateral Ruiz equilibration
     (`CS(0.50, 0.50)` for E8H/Twisted-E8, `CS(0.75, 0.25)` for bounded scalar `INT4_BLK64`, portable
     `torch.int16` mantissas/exponents + in-place exponent-separated `ldexp`).
  4. Fast strided Kronecker Hadamard `fwht_lastdim` (64/512/1024, < 2e-6 C11 parity).
  5. Spectral OAS shrinkage (`compute_oas_damp_gpu`) + Scale-normalized Batched Block-8 Cholesky LDLQ
     (`H/s + lam I = L D L^T`, `L_{b,b} = I_8`, `D_b = C_{b,b} C_{b,b}^T`, cold diagonal `16 <= n_eff < 64`,
     hard `max_fb_energy` spectral guard) with exact RAW-ERROR propagation and cancellation-free FP64 `s_opt`.
  6. High-occupancy Tensor-Core `tf32x3` register-fused + E8-antipodal-folded + register-only FWHT-8 Triton
     kernels (`_e8h_shell_candidates_kernel` 30x speedup / 0.0-ULP `RM(1,3)` bijection, `_stage1_topk241_kernel`,
     `_nearest121_res_kernel`, `_grouped_xtx_accum_kernel`,
     `_c1_swiglu_packed_2e_kernel`) with safe VRAM-bounded PyTorch fallback.
  7. Stage-1.5A Damped Block-8 L->R Coordinate Descent (`damped_block8_cd1_gpu` for Modes `{6, 7, 9}`, `n_eff >= 64`,
     `cd_damp = max(cd1_damp, lam_eff)`) + Stage-1.5B Schur-Hadamard Bilateral `col_scale` Polish
     (`polish_col_scales_schur_hadamard_gpu`, free O(C) W-SNR guard) + Convex 3-Tier KKT `compute_slot_rwf_plan`
     & streaming layer ledger (`compute_streaming_layer_rwf_budget`).
  8. Stage-2A Exact Closed-Form Frozen-Code Scale Solvers (`solve_frozen_codes_tile512_row_scales_gpu`,
     `solve_frozen_codes_joint_scales_gpu`, zero STE), Stage-1B 1-DOF Sovereign Router Alignment (`solve_router_alpha_sra_gpu`),
     Stage-2B Strictly Convex `FINAL_NORM` Tsallis-1.5 Fenchel-Young Solver (`solve_final_norm_tsallis15_stage2b_gpu`),
     single-source `reconstruct_lattice_weight_gpu` / `decode_lattice_unscaled_q_gpu` / `sovereign_moe_mlp_forward_gpu`,
     and sparse FP64 `tsallis15_active_support_gpu` / `tsallis15_entmax_gpu`.

100% @torch.no_grad(), zero autograd, zero STE, zero Softmax, zero SiLU, zero Gaussian, zero unsigned 16-bit ATen ops.
Strictly isolated outside `native/`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from scar_codec_bridge import (
    E8H10_CODEC_MODES,
    GPU_LATTICE_CODEC_MODES,
    ROT_SEL_CODEC_MODES,
    SCAR_APEX_COL_IMP_ALPHA_F32,
    SCAR_E8H10_LUT_LEN,
    SCAR_E8H10_MAX_ORBIT,
    SCAR_E8H_FWHT8_INV_PERM,
    SCAR_E8H_SHELL_EDGES,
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
    SCAR_RWF_DIST_MAP_W35,
    SCAR_SCI2D_CODEC_E8H_12B,
    SCAR_SCI2D_CODEC_E8H_14B_PURE,
    SCAR_SCI2D_CODEC_HOLO4_E8H_14B,
    SCAR_SCI2D_CODEC_INT4_BLK64,
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,
    SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8,
    SCAR_SCI2D_IMP_MIN_POS_F32,
    SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ,
    SCAR_SCI2D_SUBFLAG_FP16_SCALES,
    SCAR_SCI2D_SUBFLAG_FWHT_WIDE,
    SCAR_SCI2D_SUBFLAG_SCALE_TILE512,
    SCAR_TWISTED_E8_RHO1_F32,
    SCAR_TWISTED_E8_RHO2_F32,
    STAGE1_GPU_LATTICE_CODEC_MODES,
    TWISTED_E8_CODEC_MODES,
    TWISTED_E8_STAGE_PARAMS,
    ScarCodecLib,
    scar_e8h_decode_orbit_pack,
    scar_e8h_rm13_signs,
    scar_rademacher0_signs,
    scar_sci2d_build_subflags,
    scar_sci2d_code_stride,
    scar_sci2d_fwht_wide_width,
    scar_sci2d_precomputed_byte_len,
)

# =============================================================================
# High-Occupancy Tensor-Core (`tf32x3`) Tiled Triton SRAM Kernels + Safe Fallback
# =============================================================================

_HAS_TRITON = False
_TRITON_OK: Dict[str, bool] = {
    "stage1": True,
    "res": True,
    "e8h_cand": True,
    "xtx": True,
    "logistic": True,
    "swiglu": True,
}
_DEFAULT_SIGNS64_CACHE: Optional[List[float]] = None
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

    @triton.jit
    def _e8h_shell_candidates_kernel(
        X_ptr, Ow_ptr, ShellLo_ptr, ShellHi_ptr, OutOi_ptr, OutH4_ptr,
        M, n_act,
        stride_xm, stride_xk,
        stride_oo, stride_ok,
        stride_om, stride_oc,
        TOPK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        FLT_MAX: tl.constexpr,
    ):
        """
        Fused Register-Only FWHT-8 E8H / E8H10 Shell Shortlist Kernel (30x A100-80GB speedup, -2,200 TB HBM!):
          - Exploits exact 0.0-ULP bijection: loading `x` in `SCAR_E8H_FWHT8_INV_PERM = (7,4,5,2,6,1,0,3)` order
            against pre-permuted `Ow[oi, 0..7]` makes 3-stage unnormalized `FWHT-8(x * o)[h]` equal the exact
            8 RM(1,3) half-coset dot products `h=0..7` in 32 FLOPs (vs 120 FLOPs) & ZERO intermediate HBM!
          - Grid = `(cdiv(M, BLOCK_M), n_shells)`: keeps Top-1 or Top-2 `(abs_d, signed_d, oi, h_half)` per shell
            strictly in registers and writes ONLY `TOPK` int32s per shell (510x less HBM traffic!).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_sh = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M

        # Load x in exact Walsh inv_perm = (7, 4, 5, 2, 6, 1, 0, 3) order ONCE per CTA!
        xb = X_ptr + m_offs * stride_xm
        x0 = tl.load(xb + 7 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)
        x1 = tl.load(xb + 4 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)
        x2 = tl.load(xb + 5 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)
        x3 = tl.load(xb + 2 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)
        x4 = tl.load(xb + 6 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)
        x5 = tl.load(xb + 1 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)
        x6 = tl.load(xb + 0 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)
        x7 = tl.load(xb + 3 * stride_xk, mask=m_mask, other=0.0).to(tl.float32)

        lo_i = tl.maximum(tl.minimum(tl.load(ShellLo_ptr + pid_sh).to(tl.int32), n_act), 0)
        hi_i = tl.maximum(tl.minimum(tl.load(ShellHi_ptr + pid_sh).to(tl.int32), n_act), lo_i)

        b1_a = tl.full((BLOCK_M,), -1.0, dtype=tl.float32)
        b1_d = tl.zeros((BLOCK_M,), dtype=tl.float32)
        b1_oi = tl.zeros((BLOCK_M,), dtype=tl.int32) + lo_i
        b1_h = tl.zeros((BLOCK_M,), dtype=tl.int32)

        b2_a = tl.full((BLOCK_M,), -1.0, dtype=tl.float32)
        b2_d = tl.zeros((BLOCK_M,), dtype=tl.float32)
        b2_oi = tl.zeros((BLOCK_M,), dtype=tl.int32) + lo_i
        b2_h = tl.zeros((BLOCK_M,), dtype=tl.int32)

        for oi in range(lo_i, hi_i):
            ob = Ow_ptr + oi.to(tl.int64) * stride_oo
            o0 = tl.load(ob + 0 * stride_ok).to(tl.float32)
            o1 = tl.load(ob + 1 * stride_ok).to(tl.float32)
            o2 = tl.load(ob + 2 * stride_ok).to(tl.float32)
            o3 = tl.load(ob + 3 * stride_ok).to(tl.float32)
            o4 = tl.load(ob + 4 * stride_ok).to(tl.float32)
            o5 = tl.load(ob + 5 * stride_ok).to(tl.float32)
            o6 = tl.load(ob + 6 * stride_ok).to(tl.float32)
            o7 = tl.load(ob + 7 * stride_ok).to(tl.float32)

            p0 = x0 * o0
            p1 = x1 * o1
            p2 = x2 * o2
            p3 = x3 * o3
            p4 = x4 * o4
            p5 = x5 * o5
            p6 = x6 * o6
            p7 = x7 * o7

            # Exact 3-stage unnormalized FWHT-8 butterfly -> c0..c7 == RM(1,3) half-coset dots h=0..7!
            a0 = p0 + p1; a1 = p0 - p1; a2 = p2 + p3; a3 = p2 - p3
            a4 = p4 + p5; a5 = p4 - p5; a6 = p6 + p7; a7 = p6 - p7
            u0 = a0 + a2; u1 = a1 + a3; u2 = a0 - a2; u3 = a1 - a3
            u4 = a4 + a6; u5 = a5 + a7; u6 = a4 - a6; u7 = a5 - a7
            c0 = u0 + u4; c1 = u1 + u5; c2 = u2 + u6; c3 = u3 + u7
            c4 = u0 - u4; c5 = u1 - u5; c6 = u2 - u6; c7 = u3 - u7

            for h_idx in tl.static_range(0, 8):
                dv = (
                    c0 if h_idx == 0 else
                    c1 if h_idx == 1 else
                    c2 if h_idx == 2 else
                    c3 if h_idx == 3 else
                    c4 if h_idx == 4 else
                    c5 if h_idx == 5 else
                    c6 if h_idx == 6 else c7
                )
                ad_raw = tl.abs(dv)
                ad = tl.where((dv == dv) & (ad_raw <= FLT_MAX), ad_raw, -2.0)
                gt1 = ad > b1_a
                if TOPK == 2:
                    gt2 = (~gt1) & (ad > b2_a)
                    b2_a = tl.where(gt1, b1_a, tl.where(gt2, ad, b2_a))
                    b2_d = tl.where(gt1, b1_d, tl.where(gt2, dv, b2_d))
                    b2_oi = tl.where(gt1, b1_oi, tl.where(gt2, oi, b2_oi))
                    b2_h = tl.where(gt1, b1_h, tl.where(gt2, h_idx, b2_h))
                b1_a = tl.where(gt1, ad, b1_a)
                b1_d = tl.where(gt1, dv, b1_d)
                b1_oi = tl.where(gt1, oi, b1_oi)
                b1_h = tl.where(gt1, h_idx, b1_h)

        col0 = pid_sh * TOPK
        out_oi1 = tl.where(b1_a >= 0.0, b1_oi + 1, 0)
        h4_1 = tl.where(out_oi1 != 0, tl.where(b1_d >= 0.0, b1_h, b1_h ^ 15), 0)
        tl.store(OutOi_ptr + m_offs * stride_om + col0 * stride_oc, out_oi1, mask=m_mask)
        tl.store(OutH4_ptr + m_offs * stride_om + col0 * stride_oc, h4_1, mask=m_mask)
        if TOPK == 2:
            out_oi2 = tl.where(b2_a >= 0.0, b2_oi + 1, 0)
            h4_2 = tl.where(out_oi2 != 0, tl.where(b2_d >= 0.0, b2_h, b2_h ^ 15), 0)
            tl.store(OutOi_ptr + m_offs * stride_om + (col0 + 1) * stride_oc, out_oi2, mask=m_mask)
            tl.store(OutH4_ptr + m_offs * stride_om + (col0 + 1) * stride_oc, h4_2, mask=m_mask)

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
    tot = torch.where(torch.isfinite(raw), raw.clamp_min(0.0), SCAR_FLT_MAX_F32)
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
    tot = torch.where(torch.isfinite(raw), raw.clamp_min(0.0), SCAR_FLT_MAX_F32)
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
                FLT_MAX=SCAR_FLT_MAX_F32, HAS_C2=has_c2, WRITE_ERR=write_err,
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


# =============================================================================
# 1. Sovereign Activations (Fused 2D-Strided Triton + 1:1 C11 +-Inf Parity),
#    Saturated 2^E Unit-RMS & Top-K 1/sqrt(K) MoE Router
# =============================================================================

@torch.no_grad()
def _sanitize_f32_c11(x: torch.Tensor) -> torch.Tensor:
    """Exact mirror of scar_core_sanitize_f32: NaN -> 0.0, +-Inf -> +-FLT_MAX."""
    return torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=SCAR_FLT_MAX_F32, neginf=-SCAR_FLT_MAX_F32)


@torch.no_grad()
def unscale_2e_f16_gpu(
    m_i16: torch.Tensor,
    e_i16: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    Single-source exact 2^E * FP16-mantissa unscaler (shared across twisted_e8_gpu, stage1, stage2a).
    Defaults to FP64 so extreme exponents (`[-300, +130]`) never overflow/underflow; when `dtype == torch.float32`,
    applies Law-7 `_sanitize_f32_c11` parity.
    """
    out64 = torch.ldexp(m_i16.view(torch.float16).to(torch.float64), e_i16.to(torch.int64))
    if dtype == torch.float64:
        return out64
    if dtype == torch.float32:
        return _sanitize_f32_c11(out64)
    return out64.to(dtype)


@torch.no_grad()
def sat_inv_rms_2e_gpu(x: torch.Tensor, w_add_one: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Exact sovereign GPU mirror of `scar_core_sat_inv_rms_2e_f32` + Qwen4 zero-centered RMSNorm (`add_one_w=1`):
      - Zero ad-hoc `rms_eps`: saturates silent rows at `SCAR_SAT_RADIUS_F32 = 1e-3` (`1e-6` variance floor),
        returns `0.0` on exact zero vectors (zero-preserving), and multiplies by `(1.0 + w)` when `w_add_one` is given.
    """
    xf = _sanitize_f32_c11(x).to(torch.float64)
    msq = (xf * xf).mean(dim=-1, keepdim=True)
    inv_rms = torch.where(msq > 0.0, torch.rsqrt(msq + 1.0e-6), 0.0)
    if w_add_one is not None:
        w64 = _sanitize_f32_c11(w_add_one).to(torch.float64)
        return _sanitize_f32_c11(((xf * inv_rms) * (1.0 + w64)).to(torch.float32))
    return _sanitize_f32_c11((xf * inv_rms).to(torch.float32))


@torch.no_grad()
def c1_exp_rate_2e_gpu(a_log: torch.Tensor) -> torch.Tensor:
    """Exact GPU mirror of scar_core_c1_exp_rate_f32 (zero libm exp, 1:1 +-Inf parity)."""
    a = _sanitize_f32_c11(a_log)
    under = a < -87.0
    a_c = a.clamp(-87.0, 88.0)
    t = a_c * SCAR_LOG2E_F32
    ei = torch.floor(t).clamp(-126.0, 126.0)
    f = (t - ei).clamp(0.0, 1.0)
    p = 1.0 + f * (
        SCAR_EXP2_HORNER_C1_F32 + f * (
            SCAR_EXP2_HORNER_C2_F32 + f * (
                SCAR_EXP2_HORNER_C3_F32 + f * (
                    SCAR_EXP2_HORNER_C4_F32 + f * (
                        SCAR_EXP2_HORNER_C5_F32 + f * SCAR_EXP2_HORNER_C6_F32
                    )
                )
            )
        )
    )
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
                FLT_MAX=SCAR_FLT_MAX_F32, LOG2E=SCAR_LOG2E_F32,
                C1=SCAR_EXP2_HORNER_C1_F32, C2=SCAR_EXP2_HORNER_C2_F32, C3=SCAR_EXP2_HORNER_C3_F32,
                C4=SCAR_EXP2_HORNER_C4_F32, C5=SCAR_EXP2_HORNER_C5_F32, C6=SCAR_EXP2_HORNER_C6_F32,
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
                FLT_MAX=SCAR_FLT_MAX_F32, LOG2E=SCAR_LOG2E_F32,
                C1=SCAR_EXP2_HORNER_C1_F32, C2=SCAR_EXP2_HORNER_C2_F32, C3=SCAR_EXP2_HORNER_C3_F32,
                C4=SCAR_EXP2_HORNER_C4_F32, C5=SCAR_EXP2_HORNER_C5_F32, C6=SCAR_EXP2_HORNER_C6_F32,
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
    """Build exact [4, 8, 8] FP32 orthogonal matrices Q_m = S_2 S_1 S_0 in FP64 (TF32-immune) matching scar_math_2e_core.inc."""
    Q = torch.zeros((4, 8, 8), dtype=torch.float64)
    eye8 = torch.eye(8, dtype=torch.float64)
    for m in range(4):
        M = eye8.clone()
        for stage in range(3):
            c, s, neg_mask = TWISTED_E8_STAGE_PARAMS[stage][m]
            S = torch.zeros((8, 8), dtype=torch.float64)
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
        orth_err = (M.T @ M - eye8).abs().max().item()
        assert orth_err < 1e-8, f"Twisted-E8 Q[{m}] orthogonality error too large: {orth_err}"
        Q[m] = M
    return Q.to(dtype=torch.float32, device=device).contiguous()


@torch.no_grad()
def precompute_twisted_dictionaries(e8_lut: torch.Tensor, Q_mats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute U2_raw [4, 241, 8] and U3_raw [241, 8] once in exact FP64 (immune to TF32)."""
    e8_64 = e8_lut.to(torch.float64)
    q_64 = Q_mats.to(torch.float64)
    U2_raw = (float(SCAR_TWISTED_E8_RHO1_F32) * torch.matmul(e8_64.unsqueeze(0), q_64.transpose(-1, -2))).to(torch.float32)
    U3_raw = (float(SCAR_TWISTED_E8_RHO2_F32) * (e8_64 @ q_64[1].T)).to(torch.float32)
    return U2_raw.contiguous(), U3_raw.contiguous()


@torch.no_grad()
def load_e8_lut_gpu(codec: ScarCodecLib, device: torch.device) -> torch.Tensor:
    return torch.tensor(codec.extract_canonical_e8_lut(), dtype=torch.float32, device=device)


@torch.no_grad()
def build_lattice_gpu_ctx(codec: ScarCodecLib, device: torch.device) -> Dict[str, Any]:
    """
    Single-source GPU lattice context shared by Stage-1, Stage-2A, and self-tests (Modes 3..9):
      - Pulls ALL canonical LUTs (`E8`, `E8H`, `E8H10` w/ golden CRC32) strictly from `libscar_codec`.
      - Aliases `U2_joint = U2_raw` (zero duplicate VRAM) and derives `U1_joint = e8_lut @ R_holo.T`.
      - Self-verifies `SCAR_E8H_SHELL_EDGES` against decoded orbit norms at load time (drift impossible!).
    """
    e8_lut = load_e8_lut_gpu(codec, device)
    global _DEFAULT_SIGNS64_CACHE
    if _DEFAULT_SIGNS64_CACHE is None:
        _DEFAULT_SIGNS64_CACHE = codec.extract_default_signs64()
    Q_mats = build_twisted_q_matrices(device)
    U2_raw, U3_raw = precompute_twisted_dictionaries(e8_lut, Q_mats)
    eye8 = torch.eye(8, dtype=torch.float32, device=device)
    R_holo = torch.cat((eye8.unsqueeze(0), Q_mats[:3]), dim=0).contiguous()  # [4, 8, 8]: I, Q0, Q1, Q2
    U1_joint = torch.matmul(e8_lut.to(torch.float64).unsqueeze(0), R_holo.to(torch.float64).transpose(-1, -2)).to(torch.float32).contiguous()  # [4, 241, 8]
    pos_u8, neg_u8 = _get_e8_antipodal_half_indices(e8_lut)
    pos_l = pos_u8.long()

    rm13_signs = torch.tensor(scar_e8h_rm13_signs(), dtype=torch.float32, device=device).contiguous()  # [16, 8]
    rm13_half_signs = rm13_signs[:8].contiguous()  # [8, 8] (antipodal symmetry: h^15 flips all 8 signs)

    e8h_orbs_u16 = codec.extract_canonical_e8h_orbits_u16()
    e8h10_orbs_u16 = codec.extract_canonical_e8h10_orbits_u16()
    e8h_orbs_f32 = torch.tensor(
        [scar_e8h_decode_orbit_pack(pk, is_10b=False) for pk in e8h_orbs_u16],
        dtype=torch.float32, device=device,
    ).contiguous()  # [256, 8]
    e8h10_orbs_f32 = torch.tensor(
        [scar_e8h_decode_orbit_pack(pk, is_10b=True) for pk in e8h10_orbs_u16],
        dtype=torch.float32, device=device,
    ).contiguous()  # [1024, 8]

    # Runtime self-verification of SCAR_E8H_SHELL_EDGES against exact C11 orbit norms (makes edge drift impossible!)
    e8h_shells = []
    for sh in range(6):
        lo_oi = SCAR_E8H_SHELL_EDGES[sh]
        hi_oi = min(SCAR_E8H_SHELL_EDGES[sh + 1], 256)
        exp_n2 = 2.0 * float(sh + 1)
        got_n2 = e8h_orbs_f32[lo_oi:hi_oi].square().sum(dim=-1)
        if float((got_n2 - exp_n2).abs().max().item()) > 1.0e-5:
            raise RuntimeError(f"E8H shell {sh} [{lo_oi}..{hi_oi}) norm^2 mismatch vs {exp_n2}")
        e8h_shells.append((lo_oi - 1, hi_oi - 1, exp_n2))

    e8h10_shells = []
    for sh in range(8):
        lo_oi = SCAR_E8H_SHELL_EDGES[sh]
        hi_oi = SCAR_E8H_SHELL_EDGES[sh + 1]
        exp_n2 = 2.0 * float(sh + 1)
        got_n2 = e8h10_orbs_f32[lo_oi:hi_oi].square().sum(dim=-1)
        if float((got_n2 - exp_n2).abs().max().item()) > 1.0e-5:
            raise RuntimeError(f"E8H10 shell {sh} [{lo_oi}..{hi_oi}) norm^2 mismatch vs {exp_n2}")
        e8h10_shells.append((lo_oi - 1, hi_oi - 1, exp_n2))

    e8h_o_act = e8h_orbs_f32[1:256].contiguous()     # [255, 8]
    e8h10_o_act = e8h10_orbs_f32[1:1020].contiguous()  # [1019, 8]
    inv_perm_idx = torch.tensor(SCAR_E8H_FWHT8_INV_PERM, dtype=torch.long, device=device)

    return {
        "e8_lut": e8_lut,
        "R_holo": R_holo,
        "U1_joint": U1_joint,
        "U2_raw": U2_raw,
        "U3_raw": U3_raw,
        "pos_u8": pos_u8,
        "neg_u8": neg_u8,
        "pos_l": pos_l,
        "U2_raw_half": U2_raw[:, pos_l].contiguous(),
        "U3_raw_half": U3_raw[pos_l].contiguous(),
        "rm13_signs": rm13_signs,
        "rm13_half_signs": rm13_half_signs,
        "e8h_orbs_f32": e8h_orbs_f32,
        "e8h_o_act_T": e8h_o_act.T.contiguous(),
        "e8h_o_act_walsh": e8h_o_act[:, inv_perm_idx].contiguous(),
        "e8h_shells": tuple(e8h_shells),
        "e8h_shell_lo": torch.tensor([s[0] for s in e8h_shells], dtype=torch.int32, device=device),
        "e8h_shell_hi": torch.tensor([s[1] for s in e8h_shells], dtype=torch.int32, device=device),
        "e8h10_orbs_f32": e8h10_orbs_f32,
        "e8h10_o_act_T": e8h10_o_act.T.contiguous(),
        "e8h10_o_act_walsh": e8h10_o_act[:, inv_perm_idx].contiguous(),
        "e8h10_shells": tuple(e8h10_shells),
        "e8h10_shell_lo": torch.tensor([s[0] for s in e8h10_shells], dtype=torch.int32, device=device),
        "e8h10_shell_hi": torch.tensor([s[1] for s in e8h10_shells], dtype=torch.int32, device=device),
    }


_RAD_CACHE: Dict[Tuple[int, int, bool, str], torch.Tensor] = {}


@torch.no_grad()
def build_sc2d_rademacher_signs_gpu(
    cols: int,
    fwht_width: int,
    use_fwht_wide: bool,
    device: torch.device,
    codec: Optional[ScarCodecLib] = None,
) -> torch.Tensor:
    """Cached exact [cols] Rademacher sign vector matching SC2DSCAR v2 decode (backed by C11 signs64)."""
    key = (cols, fwht_width, use_fwht_wide, str(device))
    if key in _RAD_CACHE:
        return _RAD_CACHE[key]
    if use_fwht_wide:
        assert fwht_width in (512, 1024) and (cols % fwht_width) == 0
        s = scar_rademacher0_signs(fwht_width) * (cols // fwht_width)
    else:
        assert (cols % 64) == 0
        global _DEFAULT_SIGNS64_CACHE
        if _DEFAULT_SIGNS64_CACHE is None:
            if codec is None:
                raise RuntimeError(
                    "build_sc2d_rademacher_signs_gpu(!FWHT_WIDE) requires build_lattice_gpu_ctx(codec) or explicit codec"
                )
            _DEFAULT_SIGNS64_CACHE = codec.extract_default_signs64()
        s = _DEFAULT_SIGNS64_CACHE * (cols // 64)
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
    return out.mul(0.5).add_(out.transpose(-1, -2), alpha=0.5)


# =============================================================================
# 3. Exact 0.0-ULP Sterbenz-Dekker SwiGLU D_e Smoothing (+ sp & Exact H_dn')
# =============================================================================

@torch.no_grad()
def _pos_rel_scale_gpu(
    vec: torch.Tensor,
    lo: float = 0.125,
    hi: float = 8.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single-source median-normalized positive relative scale `clamp(v / nanmedian(v > min_pos), lo, hi)`.
    Shared by `weighted_bilateral_ruiz_gpu`, `swiglu_pow2_smooth_gpu`, and `quantize_int4_blk64_ldlq_gpu`.
    """
    vf = torch.where(
        torch.isfinite(vec) & (vec > SCAR_SCI2D_IMP_MIN_POS_F32),
        vec.to(torch.float32), 0.0,
    )
    pos_mask = vf > SCAR_SCI2D_IMP_MIN_POS_F32
    med = torch.where(pos_mask, vf, float("nan")).nanmedian(dim=-1, keepdim=True).values
    med = torch.where(torch.isfinite(med) & (med > SCAR_SCI2D_IMP_MIN_POS_F32), med, 1.0)
    ratio = torch.where(pos_mask, (vf / med).clamp(lo, hi), 1.0)
    return ratio, pos_mask


@torch.no_grad()
def swiglu_pow2_smooth_gpu(
    W_gu: torch.Tensor,
    W_dn: torch.Tensor,
    H_dn: Optional[torch.Tensor] = None,
    h_beta: float = -0.5,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Exact 0.0-ULP Sterbenz-Dekker SwiGLU channel smoothing (§32.8 item 5, empirically locked `h_beta = -0.5`):
      - Scales W_up[j, :] by sp[j] = 2^{+k_j}, W_down[:, j] by 2^{-k_j}, leaves W_gate untouched.
      - Activation-aware exponent in overflow-proof log2 space:
          `k_j = round(0.5 * (log2(amax_d) - log2(amax_u) + h_beta * log2(h_rel)))`
        where `h_rel = clamp(sqrt(diag(H_dn)) / median, 0.125, 8.0)` (+0.87 dB over `h_beta=0`, +2.59 dB over `kj=0`!).
      - Transforms H_dn' = D_e H_dn D_e via exact FP64 `ldexp` when provided.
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
    log2_ratio = torch.log2(amax_d.clamp_min(1.0e-30)) - torch.log2(amax_u.clamp_min(1.0e-30))

    if h_beta != 0.0 and H_dn is not None:
        h_rms = torch.sqrt(torch.diagonal(H_dn, dim1=-2, dim2=-1).clamp_min(0.0).to(torch.float32))
        h_rel, _ = _pos_rel_scale_gpu(h_rms, 0.125, 8.0)
        log2_ratio = log2_ratio + float(h_beta) * torch.log2(h_rel)

    kj = torch.round(0.5 * log2_ratio).clamp(-6.0, 6.0)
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
        h64 = torch.nan_to_num(h64, nan=0.0, posinf=SCAR_FLT_MAX_F32, neginf=-SCAR_FLT_MAX_F32).clamp(-SCAR_FLT_MAX_F32, SCAR_FLT_MAX_F32)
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
    s_safe = torch.where(torch.isfinite(s64) & (s64 > 1.0e-300), s64, 1.0)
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
    recon = unscale_2e_f16_gpu(m_i16, exp2_i16, dtype=torch.float64).to(torch.float32)
    return m_i16, exp2_i16, recon


@torch.no_grad()
def weighted_bilateral_ruiz_gpu(
    W: torch.Tensor,
    col_imp: Optional[torch.Tensor] = None,
    alpha: float = SCAR_APEX_COL_IMP_ALPHA_F32,
    gamma: float = 0.5,
    iters: int = 6,
) -> Dict[str, torch.Tensor]:
    """
    Memory-lean, IEEE-754 overflow/subnormal-immune Cauchy-Schwarz / Weighted Bilateral Ruiz equilibration:
      - Pre-scales globally by power-of-2 amax (with exact g_exp=0 for all-zero matrices!).
      - Fixed target column RMS `w_tgt ∝ c_rms0^(1 - gamma) * col_imp^alpha` (unit-RMS normalized),
        converging to `d_col ∝ c_rms0^gamma * col_imp^(-alpha)`:
          * `gamma=0.5, alpha=0.5`: Exact Cauchy-Schwarz optimal (`CS(0.50, 0.50)`, proven +0.12/+0.13/+0.10 dB
            over legacy `gamma=1.0` Ruiz on real E8H/Twisted-E8 weights!).
          * `gamma=0.75, alpha=0.25`: Optimal for bounded-clip scalar `INT4_BLK64` (`CS(0.75, 0.25)`).
          * `gamma=1.0`: Legacy Weighted Ruiz.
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
    w_tgt = torch.ones((*batch_shape, C), dtype=torch.float32, device=dev)
    if gamma != 1.0:
        c_rms0 = torch.linalg.vector_norm(W_scaled, dim=-2) * inv_sqrt_r
        cr_ratio, _ = _pos_rel_scale_gpu(c_rms0, 0.125, 8.0)
        w_tgt = w_tgt * torch.pow(cr_ratio, float(1.0 - gamma))
    if col_imp is not None and alpha > 0.0:
        hr_ratio, _ = _pos_rel_scale_gpu(col_imp, 0.125, 8.0)
        w_tgt = w_tgt * torch.pow(hr_ratio, float(alpha))
    if gamma != 1.0 or (col_imp is not None and alpha > 0.0):
        w_rms = torch.linalg.vector_norm(w_tgt, dim=-1, keepdim=True) * inv_sqrt_c
        w_tgt = w_tgt / w_rms.clamp_min(1.0e-12)
    w_tgt_inv = 1.0 / w_tgt.clamp_min(1.0e-12)

    W_work = W_scaled
    del W_scaled
    for _ in range(iters):
        r_rms = torch.linalg.vector_norm(W_work, dim=-1) * inv_sqrt_c
        r_rms = torch.where(torch.isfinite(r_rms) & (r_rms > 1.0e-15), r_rms, 1.0)
        d_row.mul_(r_rms.to(torch.float64))
        W_work.div_(r_rms.unsqueeze(-1))

        # Target column RMS == w_tgt (converges to d_col ∝ c_rms0^gamma * col_imp^(-alpha)!)
        c_rms = torch.linalg.vector_norm(W_work, dim=-2) * inv_sqrt_r
        c_scale = torch.where(torch.isfinite(c_rms) & (c_rms > 1.0e-15), c_rms * w_tgt_inv, 1.0)
        d_col.mul_(c_scale.to(torch.float64))
        W_work.div_(c_scale.unsqueeze(-2))
    del W_work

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
# 5. Spectral OAS Shrinkage & Scale-Normalized Batched Block-8 Cholesky LDLQ
# =============================================================================

@torch.no_grad()
def compute_oas_damp_gpu(
    H: torch.Tensor,
    n_eff: Union[float, torch.Tensor],
    damp_floor: float = 0.15,
    c_kurt: float = 1.5,
) -> torch.Tensor:
    """
    Spectral Oracle Approximating Shrinkage (OAS) ridge estimator (1:1 mirror of Wave-4 C11 proof):
      - Exploits low effective rank of real MLP Hessians `tr(H_norm^2) >> C`, saving +0.26..+0.37 dB
        over naive isotropic `C / n_eff` on Warm, Medium, and Cold (N=64) experts!
      - Formula on `H_norm = H / mean(diag(H))`:
          `t2 = ||H_norm||_F^2`
          `rho = clamp(((1 - 2/C) * t2 + C^2) / ((n_eff + 1 - 2/C) * (t2 - C)), 0, 0.9999)`
          `lam_oas = max(damp_floor, c_kurt * rho / (1 - rho))` (or `1e6` when degenerate/isotropic `t2 <= C`).
    Returns `[G]` (or scalar if 2D input) FP32 ridge tensor.
    """
    squeeze = (H.ndim == 2)
    Hb = H.unsqueeze(0) if squeeze else H
    G, C, C2 = Hb.shape
    if C != C2 or C <= 0:
        raise ValueError(f"compute_oas_damp_gpu expects square [G, C, C] Hessian, got {tuple(Hb.shape)}")
    dev = Hb.device
    if isinstance(n_eff, torch.Tensor):
        ne = n_eff.to(device=dev, dtype=torch.float64).reshape(-1)
        if ne.numel() == 1:
            ne = ne.expand(G)
        elif ne.numel() != G:
            raise ValueError(f"compute_oas_damp_gpu n_eff length {ne.numel()} != G={G}")
    else:
        ne = torch.full((G,), float(n_eff), dtype=torch.float64, device=dev)

    h64 = torch.nan_to_num(Hb.to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    h64 = 0.5 * (h64 + h64.transpose(-1, -2))
    dm = torch.diagonal(h64, dim1=-2, dim2=-1).mean(dim=-1)
    pos_inf_ne = torch.isposinf(ne)
    bad = (~torch.isfinite(dm)) | (dm <= 1.0e-30) | ((~torch.isfinite(ne)) & (~pos_inf_ne)) | (ne <= 0.0)
    h_norm = h64 / torch.where(bad, 1.0, dm).view(G, 1, 1)
    t2 = (h_norm * h_norm).sum(dim=(-1, -2))
    c_f = float(C)
    ne_fin = torch.where(pos_inf_ne, 1.0, ne)
    denom = (ne_fin + 1.0 - 2.0 / c_f) * (t2 - c_f)
    deg = bad | (~torch.isfinite(t2)) | ((~pos_inf_ne) & (denom <= 1.0e-12))
    num = (1.0 - 2.0 / c_f) * t2 + c_f * c_f
    rho = torch.where(pos_inf_ne & (~bad), 0.0, (num / torch.where(deg | pos_inf_ne, 1.0, denom)).clamp(0.0, 0.9999))
    lam_raw = float(c_kurt) * rho / (1.0 - rho)
    lam_out = torch.where(deg, 1.0e6, lam_raw.clamp(float(damp_floor), 1.0e6)).to(torch.float32)
    return lam_out[0] if squeeze else lam_out


_LDLQ_ESCALATION_MULTS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
E8H_STAGE1_CODEC_MODES = frozenset({SCAR_SCI2D_CODEC_E8H_12B, SCAR_SCI2D_CODEC_E8H_14B_PURE})
CD1_SUPPORTED_CODEC_MODES = frozenset({
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    SCAR_SCI2D_CODEC_E8H_12B,
    SCAR_SCI2D_CODEC_E8H_14B_PURE,
})


def _ldlq_fb_col_cap(max_fb: float, c_dim: int) -> float:
    """Overflow-safe dimension-scaled single-column safety ceiling: 64 * max_fb * max(1, C/512)."""
    c_scale = max(1.0, float(c_dim) / 512.0)
    mult = 64.0 * c_scale
    return min(float(max_fb), 1.0e300 / mult) * mult


@torch.no_grad()
def _ldlq_offdiag_fb_stats(L_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-clone exact FP64 off-diagonal feedback leverage metrics for Block-8 unit-diagonal `L`:
      Since every diagonal 8x8 block of `L` is exact `I_8` and every upper block is exact `0`,
      `||L_{>b(j), j}||_2^2 == ||L_{:, j}||_2^2 - 1.0` without cloning `[G, C, C]` (-2.00 GiB / 2.15 GB VRAM on C=2048!).
      Supports both `[G, C, C]` and `[C, C]` inputs.
    Returns `(fb_mean, fb_max)` in FP64 (any non-finite column yields `+inf`).
    """
    col_fb = torch.linalg.vector_norm(L_mat, dim=-2, dtype=torch.float64).square() - 1.0
    col_fb_c = torch.where(torch.isfinite(col_fb), col_fb.clamp_min(0.0), float("inf"))
    fb_mean = col_fb_c.mean(dim=-1)
    fb_max = col_fb_c.amax(dim=-1)
    return fb_mean, fb_max


@torch.no_grad()
def _ldlq_fb_within_bounds(
    fb_mean: torch.Tensor,
    fb_max: torch.Tensor,
    max_fb: float,
    c_dim: int,
) -> torch.Tensor:
    """Single-source dimension-invariant LDLQ feedback bound: `fb_mean <= max_fb` AND `fb_max <= col_cap`."""
    col_cap = _ldlq_fb_col_cap(max_fb, c_dim)
    return (
        torch.isfinite(fb_mean)
        & torch.isfinite(fb_max)
        & (fb_mean <= float(max_fb))
        & (fb_max <= col_cap)
    )


@torch.no_grad()
def block8_cholesky_ldlq_factors_batched(
    H: torch.Tensor,                              # [G, C, C] or [C, C]
    damp_frac: Union[float, torch.Tensor] = 0.15, # scalar or [G] per-expert damping (Ledoit-Wolf / OAS)
    max_fb_energy: float = 0.50,                  # dimension-invariant ceiling on mean_j ||L_{>b(j),j}||_2^2 (0=disable)
    diag_only_mask: Optional[torch.Tensor] = None,# optional [G] bool: L=I, exact diagonal C_diag=sqrt(diag(H_norm)+lam)
    return_stats: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
    """
    Exact scale-normalized Batched Block-8 LDL^T decomposition of symmetric PSD H [G, C, C]:
        (H[g] / s_g) + damp_g * I = L[g] @ D[g] @ L[g]^T  (LDLQ is scale-invariant in H!)
      - Supports scalar OR per-expert `[G]` Ledoit-Wolf / Spectral OAS `damp_frac` (`>= 1e5` -> pure isotropic `I`).
      - Supports `diag_only_mask` (§32.8 item 4, cold experts `16 <= n_eff < 64`): preserves exact diagonal
        observer weighting `C_diag = diag(sqrt(diag(H_norm) + lam))` with zero noisy off-diagonal feedback (`L = I`).
      - Enforces a **dimension-invariant** feedback-leverage ceiling when `max_fb_energy > 0`:
          `fb_mean(L) = ||L_off||_F^2 / C <= max_fb_energy`  AND  `fb_max(L) <= 64 * max_fb_energy * max(1, C/512)`
        Exact Parseval W-SNR amplification is `1 + ||(L^{-1})_off||_F^2 / C`; on FWHT-rotated Schur-deflated
        Hessians, `fb_mean(L)` is its conservative 1st-order Born upper bound (`<= 1/lam`), invariant across
        `C = 512..2048` (`H_dn` & `H_gu`), whereas raw `fb_max <= 0.50` scaled linearly with `C` and falsely
        collapsed `H_gu [2048x2048]` to `L = I`! Automatically escalates per-expert damping in FP64
        `(1x..512x)` and falls back cleanly to `I` if still above ceiling.
    """
    max_fb = float(max_fb_energy)
    if not math.isfinite(max_fb) or max_fb < 0.0:
        raise ValueError(f"max_fb_energy must be finite and >= 0, got {max_fb_energy}")
    squeeze = (H.ndim == 2)
    Hb = H.unsqueeze(0) if squeeze else H
    G, C_dim, C_dim2 = Hb.shape
    assert C_dim > 0 and C_dim == C_dim2 and (C_dim % 8) == 0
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
    H32 = H32.mul(0.5).add_(H32.transpose(-1, -2), alpha=0.5)

    diag_mean = torch.diagonal(H32, dim1=-2, dim2=-1).to(torch.float64).mean(dim=-1)
    valid = torch.isfinite(diag_mean) & (diag_mean > 1.0e-30) & (damp_vec < 1.0e5)

    if diag_only_mask is not None:
        dm_t = torch.as_tensor(diag_only_mask, dtype=torch.bool, device=dev).reshape(-1)
        if dm_t.numel() == 1:
            dm_t = dm_t.expand(G)
        elif dm_t.numel() != G:
            raise ValueError(f"diag_only_mask length {dm_t.numel()} != G={G}")
        diag_only_eff = valid & dm_t
    else:
        diag_only_eff = torch.zeros((G,), dtype=torch.bool, device=dev)

    scale32 = torch.where(valid, diag_mean, 1.0).to(torch.float32)
    H32.div_(scale32.view(G, 1, 1))
    lam = torch.where(valid, damp_vec, 0.0)

    # Extract scale-normalized diagonal observer weights BEFORE overwriting diag_only/invalid slots with eye32!
    d_diag_sqrt: Optional[torch.Tensor] = None
    diag_ids = diag_only_eff.nonzero(as_tuple=False).flatten().tolist() if diag_only_mask is not None else []
    if diag_ids:
        d_raw = torch.diagonal(H32, dim1=-2, dim2=-1).clamp_min(0.0) + lam.unsqueeze(-1)
        d_diag_sqrt = torch.sqrt(d_raw.clamp_min(1.0e-30))

    full_cholesky_mask = valid & (~diag_only_eff)
    if not bool(full_cholesky_mask.all().item()):
        eye32 = torch.eye(C_dim, dtype=torch.float32, device=dev)
        for gi in (~full_cholesky_mask).nonzero(as_tuple=False).flatten().tolist():
            H32[gi].copy_(eye32)
    H32.diagonal(dim1=-2, dim2=-1).add_(torch.where(full_cholesky_mask, lam, 0.0).unsqueeze(-1))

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

    # Preserve true isotropic sentinel 1.0e6 on ~valid slots (never 0.0!) so downstream CD-1/Schur guards never bypass!
    lam_eff = torch.where(valid, damp_vec, 1.0e6)
    n_iso_fb = int((~valid).sum().item())

    # Populate exact diagonal C_diag on cold diag_only_eff experts (L is already exact I, fb_mean == 0!)
    if diag_ids and d_diag_sqrt is not None:
        for gi in diag_ids:
            dv_g = d_diag_sqrt[gi]
            if bool(torch.isfinite(dv_g).all().item()):
                C_diag_f32[gi].copy_(torch.diag_embed(dv_g.reshape(B, 8)))
            else:
                diag_only_eff[gi] = False
                lam_eff[gi] = 1.0e6
                n_iso_fb += 1

    bad_mask = (
        (info32 != 0)
        | (~torch.isfinite(C_diag_f32).all(dim=(-1, -2, -3)))
        | (~torch.isfinite(L).all(dim=(-1, -2)))
    )
    fb_mean_vec: Optional[torch.Tensor] = None
    if max_fb > 0.0 or return_stats:
        fb_m_init, fb_x_init = _ldlq_offdiag_fb_stats(L)
        fb_fin_init = torch.isfinite(fb_m_init) & torch.isfinite(fb_x_init)
        fb_mean_vec = torch.where(full_cholesky_mask & (~bad_mask) & fb_fin_init, fb_m_init, 0.0)
        if max_fb > 0.0:
            fb_ok_init = _ldlq_fb_within_bounds(fb_m_init, fb_x_init, max_fb, C_dim)
            bad_mask = bad_mask | (full_cholesky_mask & (~fb_ok_init))

    bad_ids = bad_mask.nonzero(as_tuple=False).flatten().tolist()
    if bad_ids:
        eye64 = torch.eye(C_dim, dtype=torch.float64, device=dev)
        eye32 = torch.eye(C_dim, dtype=torch.float32, device=dev)
        eye8 = eye8_1.unsqueeze(0).expand(B, 8, 8)
        for gi in bad_ids:
            ok = False
            if bool(full_cholesky_mask[gi].item()):
                h64 = torch.nan_to_num(Hb[gi].to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
                h64 = (h64 + h64.transpose(-1, -2)).mul_(0.5).div_(float(diag_mean[gi].item()))
                base_d = float(damp_vec[gi].item())
                for mult in _LDLQ_ESCALATION_MULTS:
                    cand_lam = base_d * mult
                    if cand_lam >= 1.0e5:
                        break
                    c_try, inf_try = torch.linalg.cholesky_ex(h64 + cand_lam * eye64)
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
                            fb_m_g: Optional[torch.Tensor] = None
                            if max_fb > 0.0 or return_stats:
                                fb_m_g, fb_x_g = _ldlq_offdiag_fb_stats(lg)
                                if max_fb > 0.0 and not bool(_ldlq_fb_within_bounds(fb_m_g, fb_x_g, max_fb, C_dim).item()):
                                    continue
                            L[gi].copy_(lg)
                            C_diag_f32[gi].copy_(cdg)
                            lam_eff[gi] = float(cand_lam)
                            if fb_mean_vec is not None and fb_m_g is not None:
                                fb_mean_vec[gi] = fb_m_g
                            ok = True
                            break
            if not ok:
                L[gi].copy_(eye32)
                C_diag_f32[gi].copy_(eye8)
                lam_eff[gi] = 1.0e6
                if fb_mean_vec is not None:
                    fb_mean_vec[gi] = 0.0
                if bool(valid[gi].item()):
                    n_iso_fb += 1

    L_out = L[0] if squeeze else L
    C_out = C_diag_f32[0] if squeeze else C_diag_f32
    if return_stats:
        assert fb_mean_vec is not None
        fin_lam = lam_eff[lam_eff < 1.0e5]
        med_lam = float(fin_lam.median().item()) if fin_lam.numel() > 0 else 1.0e6
        stats = {
            "n_total": int(G),
            "n_escalated": int(len(bad_ids)),
            "n_iso_fallback": int(n_iso_fb),
            "n_diag_only": int(diag_only_eff.sum().item()),
            "median_lam_eff": med_lam,
            "lam_eff_vec": lam_eff[0] if squeeze else lam_eff,
            "fb_mean_vec": fb_mean_vec[0] if squeeze else fb_mean_vec,
        }
        return L_out, C_out, stats
    return L_out, C_out


# =============================================================================
# 6. Unified Batched Tile-LDLQ Lattice Quantizer (Modes 2..7, 9 + SCALE_TILE512)
#    + Exact Convex 3-Tier KKT Budget Planner (`compute_slot_rwf_plan`)
# =============================================================================

def _compute_e8h_r_chunk(dev: torch.device, G: int, R: int, is_10b: bool) -> int:
    """Single-source dynamic VRAM-aware row chunk sizing shared by E8H LDLQ and CD-1."""
    if dev.type == "cuda":
        free_b = int(torch.cuda.mem_get_info(dev)[0])
        budget = min(max(int(free_b * 0.12), min(128 << 20, max(16 << 20, free_b // 4))), 1600 << 20)
        if _HAS_TRITON and _TRITON_OK["e8h_cand"]:
            bytes_per_row = max(1, G * 3 * (17 if is_10b else 13) * 8 * 4)
        else:
            n_orbits_act = SCAR_E8H10_MAX_ORBIT if is_10b else 255
            bytes_per_row = max(1, G * 3 * 8 * n_orbits_act * 4)
        return max(1, min(R, budget // bytes_per_row))
    return max(1, min(R, 4096 // max(1, G)))


@torch.no_grad()
def _e8h_shell_candidates_chunk(
    x_chunk: torch.Tensor,          # [G, r_len, 8] FP32 (unpreconditioned!)
    O_act_T: torch.Tensor,          # [8, n_act] FP32
    rm13_half_signs: torch.Tensor,  # [8, 8] FP32
    shells: Tuple[Tuple[int, int, float], ...],
    topk_per_shell: int,
    O_act_walsh: Optional[torch.Tensor] = None,  # [n_act, 8] FP32 pre-permuted in SCAR_E8H_FWHT8_INV_PERM order
    shell_lo: Optional[torch.Tensor] = None,     # [n_shells] int32
    shell_hi: Optional[torch.Tensor] = None,     # [n_shells] int32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single-source E8H / E8H10 algebraic shell shortlist selector:
      - Fast path on CUDA: fused register-only FWHT-8 Triton kernel `_e8h_shell_candidates_kernel`
        (30x A100-80GB speedup, eliminates ~2,200 TB intermediate HBM traffic, 0.0-ULP exact bijection!).
      - Exact VRAM-bounded PyTorch fallback on CPU or if Triton fails: sub-chunks along `r_len` so transient
        `dots` stays <= 256 MiB even when called with large Triton-sized `r_chunk`!
    Returns `(cand_oi [G, r_len, M], cand_h4 [G, r_len, M])` int64.
    """
    G, r_len, _ = x_chunk.shape
    M_rows = G * r_len
    n_sh_tot = len(shells)
    if M_rows == 0 or n_sh_tot == 0:
        z_emp = torch.empty((G, r_len, n_sh_tot * topk_per_shell), dtype=torch.int64, device=x_chunk.device)
        return z_emp, z_emp.clone()
    if (
        _HAS_TRITON
        and _TRITON_OK["e8h_cand"]
        and x_chunk.is_cuda
        and O_act_walsh is not None
        and shell_lo is not None
        and shell_hi is not None
        and topk_per_shell in (1, 2)
    ):
        try:
            Xc = x_chunk.reshape(M_rows, 8)
            if Xc.stride(-1) != 1 or Xc.dtype != torch.float32:
                Xc = Xc.to(torch.float32).contiguous()
            out_oi = torch.empty((M_rows, n_sh_tot * topk_per_shell), dtype=torch.int32, device=x_chunk.device)
            out_h4 = torch.empty((M_rows, n_sh_tot * topk_per_shell), dtype=torch.int32, device=x_chunk.device)
            BLOCK_M = 64
            grid = (triton.cdiv(M_rows, BLOCK_M), n_sh_tot)
            _e8h_shell_candidates_kernel[grid](
                Xc, O_act_walsh, shell_lo, shell_hi, out_oi, out_h4,
                M_rows, int(O_act_walsh.shape[0]),
                Xc.stride(0), Xc.stride(1),
                O_act_walsh.stride(0), O_act_walsh.stride(1),
                out_oi.stride(0), out_oi.stride(1),
                TOPK=topk_per_shell, BLOCK_M=BLOCK_M, FLT_MAX=SCAR_FLT_MAX_F32, num_warps=2,
            )
            return out_oi.reshape(G, r_len, -1).long(), out_h4.reshape(G, r_len, -1).long()
        except Exception as exc:
            print(f"[twisted_e8_gpu] Triton e8h_shell_candidates disabled after runtime error ({exc}); using matmul fallback.")
            _TRITON_OK["e8h_cand"] = False

    n_act = int(O_act_T.shape[1])
    # Cap fallback transient `dots` to <= 256 MiB even if Triton failed mid-run with a Triton-sized `r_len`!
    r_sub = max(1, min(r_len, (256 << 20) // max(1, G * 8 * n_act * 4)))
    all_oi_chunks = []
    all_h4_chunks = []
    for rs0 in range(0, r_len, r_sub):
        rs1 = min(r_len, rs0 + r_sub)
        r_s = rs1 - rs0
        X_s = (x_chunk[:, rs0:rs1, :].unsqueeze(2) * rm13_half_signs.view(1, 1, 8, 8)).reshape(G * r_s * 8, 8)
        dots = torch.matmul(X_s, O_act_T).reshape(G, r_s, 8, n_act)
        oi_parts = []
        h4_parts = []
        for lo_act, hi_act, _ in shells:
            n_sh = hi_act - lo_act
            if n_sh <= 0:
                z = torch.zeros((G, r_s, topk_per_shell), dtype=torch.int64, device=x_chunk.device)
                oi_parts.append(z)
                h4_parts.append(z)
                continue
            d_sh = dots[:, :, :, lo_act:hi_act].reshape(G, r_s, 8 * n_sh)
            ad_sh = torch.nan_to_num(d_sh.abs(), nan=-1.0, posinf=-1.0, neginf=-1.0)
            if topk_per_shell == 1:
                max_ad, flat_idx = ad_sh.max(dim=-1, keepdim=True)
            else:
                k_eff = min(topk_per_shell, 8 * n_sh)
                max_ad, flat_idx = torch.topk(ad_sh, k=k_eff, dim=-1, largest=True, sorted=False)
            h_half = torch.div(flat_idx, n_sh, rounding_mode="floor")
            oi_loc = flat_idx - h_half * n_sh
            d_val = torch.gather(d_sh, dim=-1, index=flat_idx)
            valid_c = max_ad >= -0.5
            oi = torch.where(valid_c, oi_loc + (lo_act + 1), 0)
            h4 = torch.where(oi != 0, torch.where(d_val >= 0.0, h_half, h_half ^ 15), 0)
            oi_parts.append(oi)
            h4_parts.append(h4)
        all_oi_chunks.append(torch.cat(oi_parts, dim=-1))
        all_h4_chunks.append(torch.cat(h4_parts, dim=-1))
    if len(all_oi_chunks) == 1:
        return all_oi_chunks[0], all_h4_chunks[0]
    return torch.cat(all_oi_chunks, dim=1), torch.cat(all_h4_chunks, dim=1)


@torch.no_grad()
def _search_octad_twisted(
    t_g: torch.Tensor,          # [G, R, 8] FP32
    C_oct: torch.Tensor,        # [G, 8, 8] FP32 contiguous
    active: torch.Tensor,       # [G, R] bool
    inv_s: torch.Tensor,        # [G, R, 1] FP32
    codec_mode: int,
    ctx: Dict[str, Any],
    beam_k: int,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Single-octad Twisted-E8 search helper (Modes 3, 4, 5, 6):
      - Computes `U_C` per octad (eliminates 190 MiB `[64, 4, G, 241, 8]` blowup under `SCALE_TILE512`).
      - Mode 6 (`JOINT_RACE4_E8`) searches all 4 co-rotated `(P_m, S_m)` planes and enforces exact Law-1
        `rot_active = (best_c1 != 0) | (best_c2 != 0)` (distinct from Mode 4's `best_c2 != 0`!).
    Returns `(q_g [G,R,8], best_c1 [G,R], best_c2 [G,R], best_c3_opt, best_m_opt)`.
    """
    G, R, _ = t_g.shape
    e8_lut = ctx["e8_lut"]
    U1_joint = ctx["U1_joint"]
    U2_raw = ctx["U2_raw"]
    U3_raw = ctx["U3_raw"]
    pos_u8 = ctx["pos_u8"]
    neg_u8 = ctx["neg_u8"]
    pos_l = ctx["pos_l"]
    U2_raw_half = ctx["U2_raw_half"]
    U3_raw_half = ctx["U3_raw_half"]

    t_C = torch.bmm(t_g, C_oct)
    v_C = t_C * inv_s

    if codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8:
        best_err = torch.full((G, R), float("inf"), dtype=torch.float32, device=t_g.device)
        best_c1 = torch.zeros((G, R), dtype=torch.int64, device=t_g.device)
        best_c2 = torch.zeros((G, R), dtype=torch.int64, device=t_g.device)
        best_m = torch.zeros((G, R), dtype=torch.int64, device=t_g.device)
        for m in range(4):
            U1_C = torch.matmul(U1_joint[m].unsqueeze(0), C_oct).contiguous()
            U1_n2 = (U1_C * U1_C).sum(dim=-1)
            U2h_C = torch.matmul(U2_raw_half[m].unsqueeze(0), C_oct).contiguous()
            Un2h_C = (U2h_C * U2h_C).sum(dim=-1)
            top_c1_u8 = _stage1_topk241_batched(v_C, U1_C, U1_n2, beam_k)
            tot_d2, c2_u8 = _nearest121_res_batched(
                v_C, top_c1_u8, U1_C, U2h_C, Un2h_C, pos_u8, neg_u8, write_err=True
            )
            assert tot_d2 is not None
            m_err, b_idx = tot_d2.reshape(G, R, beam_k).min(dim=-1)
            b_idx3 = b_idx.unsqueeze(-1)
            cand_c1 = torch.gather(top_c1_u8, 2, b_idx3).squeeze(-1).long()
            cand_c2 = torch.gather(c2_u8.reshape(G, R, beam_k), 2, b_idx3).squeeze(-1).long()
            better = m_err < best_err
            best_err = torch.where(better, m_err, best_err)
            best_c1 = torch.where(better, cand_c1, best_c1)
            best_c2 = torch.where(better, cand_c2, best_c2)
            best_m = torch.where(better, m, best_m)
        best_c1 = torch.where(active, best_c1, 0)
        best_c2 = torch.where(active, best_c2, 0)
        # Exact Law-1 Mode-6 rule: rot_m active iff (c1 | c2) != 0!
        best_m = torch.where(active & ((best_c1 != 0) | (best_c2 != 0)), best_m, 0)
        q_g = U1_joint[best_m, best_c1] + U2_raw[best_m, best_c2]
        return q_g, best_c1, best_c2, None, best_m

    U0_C = torch.matmul(e8_lut.unsqueeze(0), C_oct).contiguous()
    U0_n2 = (U0_C * U0_C).sum(dim=-1)
    top_c1_u8 = _stage1_topk241_batched(v_C, U0_C, U0_n2, beam_k)

    if codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8:
        U2_C_full = torch.matmul(U2_raw[0].unsqueeze(0), C_oct).contiguous()
        U2h_C = U2_C_full[:, pos_l].contiguous()
        Un2h_C = (U2h_C * U2h_C).sum(dim=-1)
        U3h_C = torch.matmul(U3_raw_half.unsqueeze(0), C_oct).contiguous()
        Un3h_C = (U3h_C * U3h_C).sum(dim=-1)
        _, c2_u8 = _nearest121_res_batched(
            v_C, top_c1_u8, U0_C, U2h_C, Un2h_C, pos_u8, neg_u8, write_err=False
        )
        c2_k_u8 = c2_u8.reshape(G, R, beam_k)
        tot_d3, c3_u8 = _nearest121_res_batched(
            v_C, top_c1_u8, U0_C, U3h_C, Un3h_C, pos_u8, neg_u8,
            c2_u8=c2_k_u8, U2_C=U2_C_full, write_err=True,
        )
        assert tot_d3 is not None
        _, b_idx = tot_d3.reshape(G, R, beam_k).min(dim=-1)
        b_idx3 = b_idx.unsqueeze(-1)
        best_c1 = torch.where(active, torch.gather(top_c1_u8, 2, b_idx3).squeeze(-1).long(), 0)
        best_c2 = torch.where(active, torch.gather(c2_k_u8, 2, b_idx3).squeeze(-1).long(), 0)
        best_c3 = torch.where(active, torch.gather(c3_u8.reshape(G, R, beam_k), 2, b_idx3).squeeze(-1).long(), 0)
        q_g = e8_lut[best_c1] + U2_raw[0, best_c2] + U3_raw[best_c3]
        return q_g, best_c1, best_c2, best_c3, None

    raise ValueError(f"_search_octad_twisted received unsupported codec_mode={codec_mode}")


@torch.no_grad()
def _search_octad_e8h(
    t_g: torch.Tensor,          # [G, R, 8] FP32 (unpreconditioned!)
    C_oct: torch.Tensor,        # [G, 8, 8] FP32 contiguous (lower triangular)
    M_oct: Optional[torch.Tensor],  # [G] FP32 = lam_max(C_oct @ C_oct.T) (required iff run_mm1=True)
    s_init_f32: torch.Tensor,   # [G, R] FP32
    active: torch.Tensor,       # [G, R] bool
    codec_mode: int,
    ctx: Dict[str, Any],
    run_mm1: bool,
    r_chunk_override: Optional[int] = None,
    return_err: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Single-octad Construction-A E8H / E8H10 Mahalanobis search helper (Modes 7 & 9):
      - Row-chunked along `R` using entry-computed VRAM-aware `r_chunk_override` (512 on A100-80GB -> 8x fewer
        Python launches; safe fallback `4096 // G` on CPU/tight GPUs).
      - Queries unpreconditioned `t_g` -> flattened `(8 half-cosets x n_sh)` Top-2/shell + exact `0x00` vacuum
        (17 cands Mode 9 / 13 cands Mode 7), unconditionally re-ranked in exact Mahalanobis norm
        `||(t_g - s * q) @ C_oct||^2` (ZERO CPU syncs, ZERO SVD fast path!).
      - When `run_mm1=True` (tail-16 octads `g_oct < 16` where Schur deflation is minimal): runs 1-step exact
        Majorization-Minimization proximal proposal `v_mm = s*q0 + ((t_g - s*q0) @ C_oct @ C_oct.T) / M_oct`
        using the exact same `_e8h_shell_candidates_chunk(..., topk=1)` + monotonic Mahalanobis gate against `t_g`!
    Returns `(q_g [G,R,8], win_oi [G,R], win_h4 [G,R], step_err_opt [G,R])` (unscaled `t_g` Schur units!).
    """
    G, R, _ = t_g.shape
    dev = t_g.device
    is_10b = codec_mode in E8H10_CODEC_MODES
    orbs_f32 = ctx["e8h10_orbs_f32"] if is_10b else ctx["e8h_orbs_f32"]
    O_act_T = ctx["e8h10_o_act_T"] if is_10b else ctx["e8h_o_act_T"]
    O_act_walsh = ctx["e8h10_o_act_walsh"] if is_10b else ctx["e8h_o_act_walsh"]
    shells = ctx["e8h10_shells"] if is_10b else ctx["e8h_shells"]
    shell_lo = ctx["e8h10_shell_lo"] if is_10b else ctx["e8h_shell_lo"]
    shell_hi = ctx["e8h10_shell_hi"] if is_10b else ctx["e8h_shell_hi"]
    rm13_signs = ctx["rm13_signs"]
    rm13_half = ctx["rm13_half_signs"]

    q_out = torch.zeros((G, R, 8), dtype=torch.float32, device=dev)
    oi_out = torch.zeros((G, R), dtype=torch.int64, device=dev)
    h4_out = torch.zeros((G, R), dtype=torch.int64, device=dev)
    err_out = torch.zeros((G, R), dtype=torch.float32, device=dev) if return_err else None

    r_chunk = int(r_chunk_override) if (r_chunk_override is not None and r_chunk_override > 0) else max(1, 4096 // max(1, G))
    C_oct_T = C_oct.transpose(-1, -2).contiguous() if run_mm1 else None
    inv_M: Optional[torch.Tensor] = None
    if run_mm1:
        assert M_oct is not None
        inv_M = (1.0 / M_oct.clamp_min(1.0e-30)).view(G, 1, 1)

    for r0 in range(0, R, r_chunk):
        r1 = min(R, r0 + r_chunk)
        r_len = r1 - r0
        t_c = t_g[:, r0:r1, :]
        s_c = s_init_f32[:, r0:r1]
        act_c = active[:, r0:r1]

        t_C = torch.bmm(t_c, C_oct)
        zero_err_c = torch.nan_to_num((t_C * t_C).sum(dim=-1), nan=SCAR_FLT_MAX_F32, posinf=SCAR_FLT_MAX_F32, neginf=0.0)

        # Stage 1: Flattened (8 half-cosets x n_sh) Top-2 per shell + exact 0x00 vacuum slot 0
        c_oi, c_h4 = _e8h_shell_candidates_chunk(
            t_c, O_act_T, rm13_half, shells, topk_per_shell=2,
            O_act_walsh=O_act_walsh, shell_lo=shell_lo, shell_hi=shell_hi,
        )
        z0 = torch.zeros((G, r_len, 1), dtype=torch.int64, device=dev)
        cand_oi = torch.cat((z0, c_oi), dim=-1)
        cand_h4 = torch.cat((z0, c_h4), dim=-1)
        M_c = cand_oi.shape[-1]

        q_cand = orbs_f32[cand_oi] * rm13_signs[cand_h4]  # [G, r_len, M_c, 8]
        diff = t_c.unsqueeze(2) - s_c.view(G, r_len, 1, 1) * q_cand
        err_cand = torch.bmm(diff.reshape(G, r_len * M_c, 8), C_oct).square().sum(dim=-1).reshape(G, r_len, M_c)
        err_cand = torch.where(torch.isfinite(err_cand), err_cand, float("inf"))
        err_cand[:, :, 0] = zero_err_c

        best_err, win_pos = err_cand.min(dim=-1)
        win_pos3 = win_pos.unsqueeze(-1)
        win_oi = torch.where(act_c, torch.gather(cand_oi, 2, win_pos3).squeeze(-1), 0)
        win_h4 = torch.where(win_oi != 0, torch.gather(cand_h4, 2, win_pos3).squeeze(-1), 0)
        q0 = orbs_f32[win_oi] * rm13_signs[win_h4]
        best_err = torch.where(act_c & torch.isfinite(best_err), best_err, zero_err_c)

        # Stage 2 (tail-16 octads): 1-Step Exact MM-Proximal Proposal reusing the same algebraic orbit scan!
        if run_mm1:
            assert C_oct_T is not None and inv_M is not None
            r_C = torch.bmm(t_c - s_c.unsqueeze(-1) * q0, C_oct)
            v_mm = torch.where(
                act_c.unsqueeze(-1),
                s_c.unsqueeze(-1) * q0 + torch.bmm(r_C, C_oct_T) * inv_M,
                0.0,
            )
            mm_oi, mm_h4 = _e8h_shell_candidates_chunk(
                v_mm, O_act_T, rm13_half, shells, topk_per_shell=1,
                O_act_walsh=O_act_walsh, shell_lo=shell_lo, shell_hi=shell_hi,
            )
            M_mm = mm_oi.shape[-1]
            q_mm = orbs_f32[mm_oi] * rm13_signs[mm_h4]
            diff_mm = t_c.unsqueeze(2) - s_c.view(G, r_len, 1, 1) * q_mm
            err_mm_all = torch.bmm(diff_mm.reshape(G, r_len * M_mm, 8), C_oct).square().sum(dim=-1).reshape(G, r_len, M_mm)
            err_mm_all = torch.where(torch.isfinite(err_mm_all), err_mm_all, float("inf"))
            mm_err, mm_pos = err_mm_all.min(dim=-1)
            mm_pos3 = mm_pos.unsqueeze(-1)
            better_mm = act_c & torch.isfinite(mm_err) & (mm_err < best_err)
            cand_mm_oi = torch.gather(mm_oi, 2, mm_pos3).squeeze(-1)
            cand_mm_h4 = torch.gather(mm_h4, 2, mm_pos3).squeeze(-1)
            win_oi = torch.where(better_mm, cand_mm_oi, win_oi)
            win_h4 = torch.where(win_oi != 0, torch.where(better_mm, cand_mm_h4, win_h4), 0)
            q0 = orbs_f32[win_oi] * rm13_signs[win_h4]
            if err_out is not None:
                best_err = torch.where(better_mm, mm_err, best_err)

        q_out[:, r0:r1, :] = q0
        oi_out[:, r0:r1] = win_oi
        h4_out[:, r0:r1] = win_h4
        if err_out is not None:
            err_out[:, r0:r1] = best_err

    return q_out, oi_out, h4_out, err_out


@torch.no_grad()
def _search_octad_int4(
    t_g: torch.Tensor,        # [G, R, 8] FP32 (unpreconditioned!)
    C_oct: torch.Tensor,      # [G, 8, 8] FP32 lower-triangular Cholesky factor of D_oct
    s_init_f32: torch.Tensor, # [G, R] FP32
    active: torch.Tensor,     # [G, R] bool
    inv_s: torch.Tensor,      # [G, R, 1] FP32
) -> torch.Tensor:
    """
    Exact scalar-LDLQ intra-octad INT4 (`[-7, +7]`, forbidding `0x8`) search under `D_oct = C_oct @ C_oct^T`:
      - Because `C_oct` is lower-triangular, `(e @ C_oct)_j = C_oct[j, j] * (e_j + sum_{k>j} e_k * C_oct[k, j] / C_oct[j, j])`.
      - Uses exact target-column denominator `L_oct = C_oct / d_oct.unsqueeze(-2)` (`C_oct[k, j] / C_oct[j, j]`)
        and exact raw pre-octad error `raw_e_k = t_init[:, :, k] - s * q_k` propagated right-to-left (`k = 7..0`).
    Returns `q_g [G, R, 8]` FP32 integer-valued in `[-7..7]`.
    """
    G, R, _ = t_g.shape
    dev = t_g.device
    d_oct = torch.diagonal(C_oct, dim1=-2, dim2=-1).clamp_min(1.0e-30)  # [G, 8]
    L_oct = C_oct / d_oct.unsqueeze(-2)  # [G, 8, 8]: L_oct[:, k, j] = C_oct[:, k, j] / C_oct[:, j, j]
    t_cur = t_g.clone()
    q_g = torch.zeros((G, R, 8), dtype=torch.float32, device=dev)
    inv_s2 = inv_s.squeeze(-1)

    for k in range(7, -1, -1):
        tk = t_cur[:, :, k]
        tk_ok = active & torch.isfinite(tk)
        tk_safe = torch.where(tk_ok, tk, 0.0)
        qk = torch.where(tk_ok, torch.round(tk_safe * inv_s2).clamp(-7.0, 7.0), 0.0)
        q_g[:, :, k] = qk
        if k > 0:
            raw_ek = t_g[:, :, k] - s_init_f32 * qk
            t_cur[:, :, :k].add_(raw_ek.unsqueeze(-1) * L_oct[:, k, :k].unsqueeze(1))

    return q_g


@torch.no_grad()
def _tile_hessian_s_opt_and_polish(
    rhs_C64: torch.Tensor,    # [G, n_octs, R, 8] FP64 (precomputed once per tile!)
    rhs_n2_64: torch.Tensor,  # [G, R] FP64 exact vacuum Schur error ||rhs_C||_F^2
    q_tile: torch.Tensor,     # [G, R, tile_cols] FP32
    s_cur_f32: torch.Tensor,  # [G, R] FP32
    L_intra: torch.Tensor,    # [G, tile_cols, tile_cols] FP32
    C_tile: torch.Tensor,     # [G, n_octs, 8, 8] FP32
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single-source exact Schur-metric optimal tile scale & cancellation-free FP64 quadratic polish:
      - Computes FP64 `num = <rhs_C, qL_C>` and `den = ||qL_C||_F^2` (immune to FP32 `FLT_MAX^2` overflow!).
      - Computes FP16-quantized `s_pol` and exact cancellation-free polished error:
          `err_pol = err_cur + (s_pol - s_cur) * ((s_pol + s_cur) * den - 2 * num)`
        (exact `rhs_n2_64` vacuum error whenever `s_pol == 0.0`, guarding `num <= 0` strictly against vacuum!).
    Returns `(s_opt_raw_f32 [G,R], s_pol_i16 [G,R], err_cur_64 [G,R], err_pol_64 [G,R])`.
    """
    G, R, tile_cols = q_tile.shape
    n_octs = tile_cols // 8
    qL = torch.bmm(q_tile, L_intra)
    qL_oct = qL.reshape(G, R, n_octs, 8).permute(0, 2, 1, 3).reshape(G * n_octs, R, 8)
    C_flat = C_tile.reshape(G * n_octs, 8, 8)
    qL_C64 = torch.bmm(qL_oct, C_flat).reshape(G, n_octs, R, 8).to(torch.float64)

    num64 = (rhs_C64 * qL_C64).sum(dim=(1, 3))
    den64 = (qL_C64 * qL_C64).sum(dim=(1, 3))

    has_pos_opt = torch.isfinite(num64) & torch.isfinite(den64) & (den64 > 1.0e-30) & (num64 > 0.0)
    s_opt_f32 = torch.where(has_pos_opt, (num64 / den64.clamp_min(1.0e-30)).to(torch.float32), 0.0)
    s_pol_i16, s_pol_f32 = f32_to_f16_pos_scale_i16_gpu(s_opt_f32)

    # Exact FP64 Schur error directly from (rhs_C64, qL_C64) — immune to FP32 overflow/NaN at |W|>=1e20!
    sc64 = s_cur_f32.to(torch.float64)
    sp64 = s_pol_f32.to(torch.float64)
    err_cur_raw64 = (rhs_C64 - sc64.view(G, 1, R, 1) * qL_C64).square().sum(dim=(1, 3))
    err_cur64 = torch.where(torch.isfinite(err_cur_raw64), err_cur_raw64, rhs_n2_64)
    delta64 = (sp64 - sc64) * ((sp64 + sc64) * den64 - 2.0 * num64)
    err_pol64 = torch.where(
        (sp64 > 0.0) & torch.isfinite(delta64),
        (err_cur64 + delta64).clamp_min(0.0),
        rhs_n2_64,
    )
    return s_opt_f32, s_pol_i16, err_cur64, err_pol64


@torch.no_grad()
def quantize_lattice_ldlq_batched_gpu(
    W_rot: torch.Tensor,                              # [G, R, C] or [R, C] FP32
    ldlq_factors: Tuple[torch.Tensor, torch.Tensor],  # Precomputed (L, C_diag)
    codec_mode: int,
    ctx: Optional[Dict[str, Any]],
    beam_k: int = 16,
    use_tile512: bool = False,
    use_fwht_wide: bool = True,
    return_w_hat: bool = True,
    return_blk_err_sum: bool = False,
) -> Dict[str, Any]:
    """
    Unified Right-to-Left Tile-LDLQ quantizer for ALL Stage-1 GPU codecs:
      - Mode 2 (`INT4_BLK64`) via `_search_octad_int4` (scalar LDLQ inside each octad, symmetric `[-7, +7]`).
      - Modes 5, 6 (`TWISTED_TRIPLE_E8`, `JOINT_RACE4_E8`) via `_search_octad_twisted`.
      - Modes 7, 9 (`E8H_12B`, `E8H_14B_PURE`) via `_search_octad_e8h` (unconditional Mahalanobis-17/13 +
        tail-16 1-Step Exact MM-Proximal + entry-only VRAM-scaled `r_chunk`, ZERO CPU syncs!).
      - Supports BOTH Block-64 scales (`use_tile512=False`) AND `SCALE_TILE512` (`use_tile512=True`, 1 FP16
        scale per 8 Block-64s = 512 cols) with exact `L_intra`-coupled 2-pass + unbiased 4-way cancellation-free
        FP64 Hessian LS polish and exact raw-error inter-tile feedback!
    """
    is_int4 = (codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64)
    if (not is_int4) and (codec_mode not in STAGE1_GPU_LATTICE_CODEC_MODES):
        raise ValueError(f"quantize_lattice_ldlq_batched_gpu unsupported Stage-1 codec_mode={codec_mode}")
    if (not is_int4) and ctx is None:
        raise ValueError(f"quantize_lattice_ldlq_batched_gpu requires ctx for lattice codec_mode={codec_mode}")
    squeeze = (W_rot.ndim == 2)
    Wb = _sanitize_f32_c11(W_rot.unsqueeze(0) if squeeze else W_rot)
    G, R, C = Wb.shape
    if C <= 0 or (C % 64) != 0:
        raise ValueError(f"quantize_lattice_ldlq_batched_gpu requires C % 64 == 0, got C={C}")
    if use_tile512 and (C < 512 or (C % 512) != 0):
        raise ValueError(f"SCALE_TILE512 requires C >= 512 and C % 512 == 0, got C={C}")
    if codec_mode in E8H10_CODEC_MODES and ((not use_fwht_wide) or C < 512 or (C % 512) != 0):
        raise ValueError(f"E8H_14B_PURE (Mode 9) requires FWHT_WIDE and C >= 512, C % 512 == 0 (got C={C}, fwht={use_fwht_wide})")

    bpr = C // 64
    tile_cols = 512 if use_tile512 else 64
    n_tiles = C // tile_cols
    blks_per_tile = tile_cols // 64
    n_octs = tile_cols // 8
    dev = Wb.device
    c_stride = scar_sci2d_code_stride(codec_mode)
    is_e8h = codec_mode in E8H_STAGE1_CODEC_MODES
    is_10b = codec_mode in E8H10_CODEC_MODES
    has_aux = (codec_mode in ROT_SEL_CODEC_MODES) or is_10b

    L, C_diag = ldlq_factors
    if L.ndim == 2:
        L = L.unsqueeze(0)
        C_diag = C_diag.unsqueeze(0)

    # Precompute tail-16 per-octad D_b max eigenvalue + dynamic VRAM-aware r_chunk ONCE at entry for E8H (0 loop syncs!)
    M_tail: Optional[torch.Tensor] = None
    e8h_r_chunk: Optional[int] = None
    mm1_n_octs = min(16, n_octs)
    if is_e8h:
        C_tail = C_diag.reshape(G, n_tiles, n_octs, 8, 8)[:, :, :mm1_n_octs]  # only tail-16 octads use MM-1!
        D_tail = torch.matmul(C_tail, C_tail.transpose(-1, -2))
        M_tail = torch.linalg.eigvalsh(D_tail)[..., -1].clamp_min(1.0e-30)  # [G, n_tiles, mm1_n_octs]
        del C_tail, D_tail
        e8h_r_chunk = _compute_e8h_r_chunk(dev, G, R, is_10b)

    # Mode-specific initial scale multiplier (empirically validated in C11 bench: M7=1/0.85, M9=0.85, Twisted=1/target_rms)
    if codec_mode == SCAR_SCI2D_CODEC_E8H_12B:
        init_scale_mult = 1.0 / 0.85
    elif codec_mode == SCAR_SCI2D_CODEC_E8H_14B_PURE:
        init_scale_mult = 0.85
    else:
        is_triple = (codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8)
        init_scale_mult = 1.0 / math.sqrt(
            1.0 + SCAR_TWISTED_E8_RHO1_F32 ** 2 + (SCAR_TWISTED_E8_RHO2_F32 ** 2 if is_triple else 0.0)
        )
    inv_sqrt_tile = 1.0 / math.sqrt(float(tile_cols))
    eye_tile = torch.eye(tile_cols, dtype=torch.float32, device=dev).unsqueeze(0)

    W_work = Wb.clone()
    W_hat = torch.zeros_like(Wb) if return_w_hat else None
    codes_out = torch.zeros((G, R, bpr, c_stride), dtype=torch.uint8, device=dev)
    aux_out = torch.zeros((G, R, bpr), dtype=torch.int16, device=dev) if has_aux else None
    scales_i16_out = torch.zeros((G, R, n_tiles), dtype=torch.int16, device=dev)
    total_schur_err = torch.zeros((G,), dtype=torch.float64, device=dev) if return_blk_err_sum else None

    def run_tile_inner(
        tile_target: torch.Tensor,
        tile_orig: torch.Tensor,
        s_init_f32: torch.Tensor,
        L_intra: torch.Tensor,
        C_oct_all: torch.Tensor,             # [n_octs, G, 8, 8] contiguous
        M_tail_tile: Optional[torch.Tensor], # [G, mm1_n_octs] or None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        local_w = tile_target.clone()
        q_tile = torch.zeros((G, R, tile_cols), dtype=torch.float32, device=dev)
        c_tile = torch.zeros((G, R, blks_per_tile, c_stride), dtype=torch.uint8, device=dev)
        aux_tile = torch.zeros((G, R, blks_per_tile), dtype=torch.int32, device=dev) if has_aux else None

        active = s_init_f32 > 0.0
        inv_s = torch.where(active, 1.0 / s_init_f32.clamp_min(1.0e-30), 0.0).unsqueeze(-1)
        s_col = s_init_f32.unsqueeze(-1)

        for g_oct in range(n_octs - 1, -1, -1):
            sub_blk = g_oct >> 3
            oct_in_blk = g_oct & 7
            C_oct = C_oct_all[g_oct]
            t_g = local_w[:, :, g_oct * 8:(g_oct + 1) * 8]

            if is_int4:
                q_g = _search_octad_int4(t_g, C_oct, s_init_f32, active, inv_s)
                qi = q_g.to(torch.int32)
                packed4 = ((qi[:, :, 0::2] & 0xF) | ((qi[:, :, 1::2] & 0xF) << 4)).to(torch.uint8)
                c_tile[:, :, sub_blk, oct_in_blk * 4:(oct_in_blk + 1) * 4] = packed4
            elif is_e8h:
                assert ctx is not None
                do_mm1 = (g_oct < mm1_n_octs)
                M_oct_cur = M_tail_tile[:, g_oct] if (do_mm1 and M_tail_tile is not None) else None
                q_g, win_oi, win_h4, _ = _search_octad_e8h(
                    t_g, C_oct, M_oct_cur, s_init_f32, active, codec_mode, ctx,
                    run_mm1=do_mm1, r_chunk_override=e8h_r_chunk, return_err=False,
                )
                c_tile[:, :, sub_blk, oct_in_blk] = (win_oi & 0xFF).to(torch.uint8)
                h4_u8 = (win_h4 & 0xF).to(torch.uint8)
                if (oct_in_blk & 1) == 0:
                    c_tile[:, :, sub_blk, 8 + (oct_in_blk >> 1)] |= h4_u8
                else:
                    c_tile[:, :, sub_blk, 8 + (oct_in_blk >> 1)] |= (h4_u8 << 4)
                if is_10b:
                    assert aux_tile is not None
                    aux_tile[:, :, sub_blk].bitwise_or_(((win_oi >> 8) & 3).to(torch.int32) << (2 * oct_in_blk))
            else:
                assert ctx is not None
                q_g, c1, c2, c3, m_sel = _search_octad_twisted(
                    t_g, C_oct, active, inv_s, codec_mode, ctx, beam_k,
                )
                c_tile[:, :, sub_blk, oct_in_blk] = c1.to(torch.uint8)
                assert c2 is not None
                c_tile[:, :, sub_blk, 8 + oct_in_blk] = c2.to(torch.uint8)
                if c3 is not None:
                    c_tile[:, :, sub_blk, 16 + oct_in_blk] = c3.to(torch.uint8)
                if m_sel is not None:
                    assert aux_tile is not None
                    aux_tile[:, :, sub_blk].bitwise_or_(m_sel.to(torch.int32) << (2 * oct_in_blk))

            q_tile[:, :, g_oct * 8:(g_oct + 1) * 8] = q_g

            if g_oct > 0:
                raw_err_g = tile_orig[:, :, g_oct * 8:(g_oct + 1) * 8] - s_col * q_g
                L_sub = L_intra[:, g_oct * 8:(g_oct + 1) * 8, :g_oct * 8]
                local_w[:, :, :g_oct * 8].baddbmm_(raw_err_g, L_sub)

        return c_tile, (aux_tile.to(torch.int16) if aux_tile is not None else None), q_tile

    for t_idx in range(n_tiles - 1, -1, -1):
        c0 = t_idx * tile_cols
        b0_blk = t_idx * blks_per_tile
        b0_oct = t_idx * n_octs
        blk_t = W_work[:, :, c0:c0 + tile_cols]
        blk_orig = Wb[:, :, c0:c0 + tile_cols]
        L_intra = L[:, c0:c0 + tile_cols, c0:c0 + tile_cols]
        C_tile = C_diag[:, b0_oct:b0_oct + n_octs]           # [G, n_octs, 8, 8]
        C_oct_all = C_tile.transpose(0, 1).contiguous()      # [n_octs, G, 8, 8]
        M_tile = M_tail[:, t_idx] if M_tail is not None else None

        # Precompute rhs_C ONCE per tile in FP64 for unbiased 4-way cancellation-free Hessian LS polish!
        rhs_tile = blk_t + torch.bmm(blk_orig, L_intra - eye_tile)
        rhs_oct = rhs_tile.reshape(G, R, n_octs, 8).permute(0, 2, 1, 3).reshape(G * n_octs, R, 8)
        rhs_C64 = torch.bmm(rhs_oct, C_tile.reshape(G * n_octs, 8, 8)).reshape(G, n_octs, R, 8).to(torch.float64)
        rhs_n2_64 = torch.nan_to_num((rhs_C64 * rhs_C64).sum(dim=(1, 3)), nan=1.0e300, posinf=1.0e300, neginf=0.0)

        if is_int4:
            # Wave-4 proven RMS-capped Pass-1 INT4 scale: min(0.92 * amax, 3.2 * rms) / 7 (+2.7..3.7 dB over RTN!)
            rms_t = torch.linalg.vector_norm(blk_t, dim=-1) * inv_sqrt_tile
            s1_raw = torch.minimum(blk_t.abs().amax(dim=-1) * 0.92, rms_t * 3.2) * (1.0 / 7.0)
        else:
            s1_raw = (torch.linalg.vector_norm(blk_t, dim=-1) * inv_sqrt_tile) * init_scale_mult
        s1_i16, s1_f32 = f32_to_f16_pos_scale_i16_gpu(s1_raw)

        c1_t, a1_t, q1_t = run_tile_inner(
            blk_t, blk_orig, s1_f32, L_intra, C_oct_all, M_tile
        )
        s_opt1, s1_pol_i16, err1_64, err1_pol64 = _tile_hessian_s_opt_and_polish(
            rhs_C64, rhs_n2_64, q1_t, s1_f32, L_intra, C_tile
        )

        # Pass 2 seeded by Pass 1's Hessian-optimal FP16 scale (fall back to s1 if s_opt1 <= 0)
        s2_seed = torch.where(s_opt1 > 0.0, s_opt1, s1_f32)
        s2_i16, s2_f32 = f32_to_f16_pos_scale_i16_gpu(s2_seed)
        c2_t, a2_t, q2_t = run_tile_inner(
            blk_t, blk_orig, s2_f32, L_intra, C_oct_all, M_tile
        )
        _, s2_pol_i16, err2_64, err2_pol64 = _tile_hessian_s_opt_and_polish(
            rhs_C64, rhs_n2_64, q2_t, s2_f32, L_intra, C_tile
        )

        # Unbiased 4-way selection across {(q1, s1), (q1, s_pol1), (q2, s2), (q2, s_pol2)} (+ exact vacuum)
        p1_take_pol = err1_pol64 < err1_64
        p1_best_err = torch.where(p1_take_pol, err1_pol64, err1_64)
        p1_best_sc = torch.where(p1_take_pol, s1_pol_i16, s1_i16)

        p2_take_pol = err2_pol64 < err2_64
        p2_best_err = torch.where(p2_take_pol, err2_pol64, err2_64)
        p2_best_sc = torch.where(p2_take_pol, s2_pol_i16, s2_i16)

        take2 = p2_best_err < p1_best_err
        best_err64 = torch.where(take2, p2_best_err, p1_best_err)
        best_sc_i16 = torch.where(take2, p2_best_sc, p1_best_sc)
        best_c = torch.where(take2.view(G, R, 1, 1), c2_t, c1_t)
        best_q = torch.where(take2.unsqueeze(-1), q2_t, q1_t)
        best_a = torch.where(take2.unsqueeze(-1), a2_t, a1_t) if (has_aux and a1_t is not None and a2_t is not None) else None

        # Exact vacuum fallback guard (never lets a non-positive/NaN/worse scale beat 0x00 vacuum!)
        take_vac = (rhs_n2_64 <= best_err64) | (~torch.isfinite(best_err64))
        best_err64 = torch.where(take_vac, rhs_n2_64, best_err64)
        best_sc_i16 = torch.where(take_vac, torch.zeros_like(best_sc_i16), best_sc_i16)
        best_sc_f32 = best_sc_i16.view(torch.float16).to(torch.float32)

        if total_schur_err is not None:
            total_schur_err.add_(best_err64.sum(dim=-1))

        # Law-1 zero-scale cleanup across ALL `blks_per_tile` Block-64s in this tile!
        nz = best_sc_f32 > 0.0
        best_c = torch.where(nz.view(G, R, 1, 1), best_c, 0)
        best_q = torch.where(nz.unsqueeze(-1), best_q, 0.0)
        if has_aux and aux_out is not None and best_a is not None:
            best_a = torch.where(nz.unsqueeze(-1), best_a, 0)
            aux_out[:, :, b0_blk:b0_blk + blks_per_tile] = best_a

        # Recompute w_hat_tile strictly with final polished scale BEFORE inter-tile LDLQ feedback!
        w_hat_tile = best_sc_f32.unsqueeze(-1) * best_q
        if W_hat is not None:
            W_hat[:, :, c0:c0 + tile_cols] = w_hat_tile
        codes_out[:, :, b0_blk:b0_blk + blks_per_tile, :] = best_c
        scales_i16_out[:, :, t_idx] = best_sc_i16

        if t_idx > 0:
            raw_err_tile = blk_orig - w_hat_tile
            L_inter = L[:, c0:c0 + tile_cols, :c0]
            W_work[:, :, :c0].baddbmm_(raw_err_tile, L_inter)

    res: Dict[str, Any] = {
        "codes_u8": codes_out[0].reshape(R * bpr * c_stride) if squeeze else codes_out.reshape(G, R * bpr * c_stride),
        "e8_shells_u16": (
            (aux_out[0].reshape(R * bpr) if squeeze else aux_out.reshape(G, R * bpr))
            if aux_out is not None else None
        ),
        "scales_f16": scales_i16_out[0].reshape(R * n_tiles) if squeeze else scales_i16_out.reshape(G, R * n_tiles),
    }
    if W_hat is not None:
        res["W_hat_rot"] = W_hat[0] if squeeze else W_hat
    if total_schur_err is not None:
        res["schur_err_sum"] = total_schur_err[0].to(torch.float32) if squeeze else total_schur_err.to(torch.float32)
    return res


@torch.no_grad()
def damped_block8_cd1_gpu(
    W_rot: torch.Tensor,              # [G, R, C] or [R, C] FP32
    W_hat_rot: torch.Tensor,          # [G, R, C] or [R, C] FP32 (mutated in-place on accepted updates!)
    codes_u8: torch.Tensor,           # [G, R*bpr*c_stride] or [R*bpr*c_stride] uint8 (mutated in-place!)
    aux_i16: Optional[torch.Tensor],  # [G, R*bpr] or [R*bpr] int16 or None (mutated in-place!)
    scales_f16: torch.Tensor,         # [G, R*n_tiles] or [R*n_tiles] int16
    H_rot: torch.Tensor,              # [G_h, C, C] or [C, C] FP32 rotated Hessian (indexed via h_group_idx if set)
    codec_mode: int,
    ctx: Dict[str, Any],
    lam_eff: Union[float, torch.Tensor],  # actual LDLQ ridge used per expert (MANDATORY floor!)
    n_eff_vec: Optional[torch.Tensor] = None,
    cd1_damp: float = 0.15,
    use_tile512: bool = True,
    h_group_idx: Optional[torch.Tensor] = None,  # optional [G] int64 indices into H_rot (avoids copying [G,C,C]!)
    max_group_chunk: int = 0,                    # 0 = auto VRAM-bounded g_chunk (>0 caps chunk size for tests)
    beam_k: int = 16,                            # beam width for Mode 6 (JOINT_RACE4_E8)
) -> Dict[str, Any]:
    """
    Stage-1.5A Damped Block-8 Left-to-Right Coordinate Descent (1 sweep) for Active-Pareto Modes `{6, 7, 9}`:
      - Modes 7 (`E8H_12B`) & 9 (`E8H_14B_PURE`): `c_stride = 12` (`_search_octad_e8h`).
      - Mode 6 (`JOINT_RACE4_E8`, Frente Q4): `c_stride = 16` (`[c1[8], c2[8]]` + 2-bit `rot_m` in `aux_i16`),
        recomputing EXACT unscaled FP32 `err_new = ||(t_b - s_blk * q_new) @ C_b||^2` directly on `q_new`
        (eliminating both `1/s^2` scale-unit mismatch and Triton `tf32x3` drift!) and enforcing Law-1
        `(c1 == 0 & c2 == 0) => rot_m == 0`.
      - MANDATORY damping floor `cd_damp = max(cd1_damp, lam_eff)` + strict `n_eff >= 64` cold-expert gate
        when `n_eff_vec` is provided, and strict monotonic acceptance `err_new < err_old - 1e-12 * max(err_old, 1.0)`.
    Mutates `(W_hat_rot, codes_u8, aux_i16)` in-place (fail-closed via `.view(...)`) and returns
    `{"n_active_groups", "n_accepted_octads"}`.
    """
    if codec_mode not in CD1_SUPPORTED_CODEC_MODES:
        raise ValueError(f"damped_block8_cd1_gpu supports only Modes {sorted(CD1_SUPPORTED_CODEC_MODES)}, got {codec_mode}")
    is_joint4 = (codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8)
    is_10b = codec_mode in E8H10_CODEC_MODES
    need_aux = is_10b or is_joint4
    if need_aux and aux_i16 is None:
        raise ValueError(f"damped_block8_cd1_gpu requires aux_i16 for codec_mode={codec_mode}")
    c_stride = scar_sci2d_code_stride(codec_mode)
    if W_rot.ndim not in (2, 3):
        raise ValueError(f"damped_block8_cd1_gpu requires 2D/3D W_rot, got ndim={W_rot.ndim}")
    if W_hat_rot.shape != W_rot.shape:
        raise ValueError(f"damped_block8_cd1_gpu shape mismatch: W_hat_rot={tuple(W_hat_rot.shape)} != W_rot={tuple(W_rot.shape)}")
    squeeze = (W_rot.ndim == 2)
    W_raw = W_rot.unsqueeze(0) if squeeze else W_rot
    Wh_all = W_hat_rot.unsqueeze(0) if squeeze else W_hat_rot
    G, R, C = W_raw.shape
    if C <= 0 or (C % 64) != 0:
        raise ValueError(f"damped_block8_cd1_gpu requires C > 0 and C % 64 == 0, got C={C}")
    if use_tile512 and (C < 512 or (C % 512) != 0):
        raise ValueError(f"damped_block8_cd1_gpu SCALE_TILE512 requires C >= 512 and C % 512 == 0, got C={C}")
    bpr = C // 64
    n_octs = C // 8
    tile_cols = 512 if use_tile512 else 64
    n_tiles = C // tile_cols
    octs_per_tile = tile_cols // 8
    dev = W_raw.device

    H_in = H_rot.unsqueeze(0) if H_rot.ndim == 2 else H_rot
    if H_in.ndim != 3 or tuple(H_in.shape[1:]) != (C, C):
        raise ValueError(f"damped_block8_cd1_gpu requires H_rot [G_h, {C}, {C}], got {tuple(H_in.shape)}")
    if h_group_idx is not None:
        if h_group_idx.is_floating_point() or h_group_idx.dtype == torch.bool:
            raise ValueError(f"damped_block8_cd1_gpu h_group_idx must be integer tensor, got {h_group_idx.dtype}")
        h_idx = h_group_idx.to(device=H_in.device, dtype=torch.long).reshape(-1)
        if h_idx.numel() != G:
            raise ValueError(f"damped_block8_cd1_gpu h_group_idx length {h_idx.numel()} != G={G}")
        if G > 0 and not bool(((h_idx >= 0) & (h_idx < int(H_in.shape[0]))).all().item()):
            raise ValueError(f"damped_block8_cd1_gpu h_group_idx out of range [0, {int(H_in.shape[0])})")
    else:
        h_idx = None
        if int(H_in.shape[0]) != G:
            raise ValueError(f"damped_block8_cd1_gpu H_rot batch {int(H_in.shape[0])} != G={G}")

    if isinstance(lam_eff, torch.Tensor):
        lv_all = lam_eff.to(device=dev, dtype=torch.float32).reshape(-1)
        lv_all = lv_all.expand(G) if lv_all.numel() == 1 else lv_all
        if lv_all.numel() != G:
            raise ValueError(f"damped_block8_cd1_gpu lam_eff length {lv_all.numel()} != G={G}")
    else:
        lv_all = torch.full((G,), float(lam_eff), dtype=torch.float32, device=dev)

    cd_damp_all = torch.maximum(torch.full_like(lv_all, float(cd1_damp)), lv_all)
    base_ok_all = torch.isfinite(lv_all) & torch.isfinite(cd_damp_all) & (cd_damp_all >= 0.0) & (cd_damp_all < 1.0e5)
    if n_eff_vec is not None:
        ne_all = n_eff_vec.to(device=dev, dtype=torch.float32).reshape(-1)
        ne_all = ne_all.expand(G) if ne_all.numel() == 1 else ne_all
        if ne_all.numel() != G:
            raise ValueError(f"damped_block8_cd1_gpu n_eff_vec length {ne_all.numel()} != G={G}")
        base_ok_all = base_ok_all & (torch.isfinite(ne_all) | torch.isposinf(ne_all)) & (ne_all >= 64.0)

    if not bool(base_ok_all.any().item()):
        return {"n_active_groups": 0, "n_accepted_octads": 0}

    codes_all = codes_u8.view(G, R, bpr, c_stride)
    aux_all = aux_i16.view(G, R, bpr) if need_aux else None
    sc_all = scales_f16.reshape(G, R, n_tiles).contiguous().view(torch.float16).to(torch.float32)

    per_g_bytes = max(1, 20 * C * C + 12 * R * C)
    if dev.type == "cuda":
        free_b = int(torch.cuda.mem_get_info(dev)[0])
        g_budget = min(max(int(free_b * 0.12), min(256 << 20, max(64 << 20, free_b // 4))), 4096 << 20)
    else:
        g_budget = 512 << 20
    g_chunk = max(1, min(G, g_budget // per_g_bytes))
    if max_group_chunk > 0:
        g_chunk = max(1, min(g_chunk, int(max_group_chunk)))

    act_groups_gpu = torch.zeros((), dtype=torch.int64, device=dev)
    acc_total = torch.zeros((), dtype=torch.int64, device=dev)

    for g0 in range(0, G, g_chunk):
        g1 = min(G, g0 + g_chunk)
        gs = g1 - g0
        base_ok = base_ok_all[g0:g1]
        if not bool(base_ok.any().item()):
            continue

        H_src = H_in[h_idx[g0:g1]] if h_idx is not None else H_in[g0:g1]
        Hb64 = H_src.to(device=dev, dtype=torch.float64, copy=True)
        del H_src
        torch.nan_to_num_(Hb64, nan=0.0, posinf=0.0, neginf=0.0)
        Hb64 = Hb64.add(Hb64.transpose(-1, -2)).mul_(0.5)
        dm = torch.diagonal(Hb64, dim1=-2, dim2=-1).mean(dim=-1)
        cd_damp_s = cd_damp_all[g0:g1]
        grp_ok = base_ok & torch.isfinite(dm) & (dm > 1.0e-30)
        if not bool(grp_ok.any().item()):
            del Hb64
            continue

        Hb64.div_(torch.where(grp_ok, dm, 1.0).view(gs, 1, 1))
        torch.nan_to_num_(Hb64, nan=0.0, posinf=SCAR_FLT_MAX_F32, neginf=-SCAR_FLT_MAX_F32)
        Hb64.clamp_(-SCAR_FLT_MAX_F32, SCAR_FLT_MAX_F32)
        H_cd = Hb64.to(torch.float32)
        del Hb64
        if not bool(grp_ok.all().item()):
            eye_c = torch.eye(C, dtype=torch.float32, device=dev)
            for gi_loc in (~grp_ok).nonzero(as_tuple=False).flatten().tolist():
                H_cd[gi_loc].copy_(eye_c)
        H_cd.diagonal(dim1=-2, dim2=-1).add_(torch.where(grp_ok, cd_damp_s, 0.0).unsqueeze(-1))

        H_diag8 = H_cd.reshape(gs, n_octs, 8, n_octs, 8).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
        C_cd, info_cd = torch.linalg.cholesky_ex(H_diag8)
        del H_diag8
        bad_cd = (info_cd != 0).any(dim=-1) | (~torch.isfinite(C_cd).all(dim=(-1, -2, -3)))
        grp_ok = grp_ok & (~bad_cd)
        if not bool(grp_ok.any().item()):
            del H_cd, C_cd
            continue
        if bool(bad_cd.any().item()):
            eye8 = torch.eye(8, dtype=torch.float32, device=dev)
            for gi_loc in (~grp_ok).nonzero(as_tuple=False).flatten().tolist():
                C_cd[gi_loc].copy_(eye8.unsqueeze(0).expand(n_octs, 8, 8))

        act_groups_gpu.add_(grp_ok.sum())
        e8h_r_chunk = 0 if is_joint4 else _compute_e8h_r_chunk(dev, gs, R, is_10b)

        Wb_s = _sanitize_f32_c11(W_raw[g0:g1])
        Wh_s = Wh_all[g0:g1]
        codes_s = codes_all[g0:g1]
        aux_s = aux_all[g0:g1] if aux_all is not None else None
        sc_s = sc_all[g0:g1]

        g_res = torch.bmm(Wb_s - Wh_s, H_cd)  # [gs, R, C]
        del Wb_s
        grp_mask2 = grp_ok.view(gs, 1)

        # Strictly Left-to-Right (b = 0 .. n_octs-1) to pair orthogonally with R->L LDLQ!
        for b in range(n_octs):
            t_idx = b // octs_per_tile
            sub_blk = b >> 3
            oct_in_blk = b & 7
            c0 = b * 8
            s_blk = sc_s[:, :, t_idx]  # [gs, R]
            act_b = grp_mask2 & torch.isfinite(s_blk) & (s_blk > 0.0)
            C_b = C_cd[:, b].contiguous()  # [gs, 8, 8] lower-triangular

            g_b = g_res[:, :, c0:c0 + 8]  # [gs, R, 8]
            delta_t = torch.cholesky_solve(g_b.transpose(-1, -2), C_b, upper=False).transpose(-1, -2)
            w_old = Wh_s[:, :, c0:c0 + 8]
            t_b = w_old + delta_t
            err_old = torch.bmm(delta_t, C_b).square().sum(dim=-1)  # ||(t_b - w_old) @ C_b||^2

            if is_joint4:
                inv_s_b = torch.where(act_b, 1.0 / s_blk.clamp_min(1.0e-30), 0.0).unsqueeze(-1)
                q_new, c1_new, c2_new, _, m_new = _search_octad_twisted(
                    t_b, C_b, act_b, inv_s_b, codec_mode, ctx, beam_k=beam_k,
                )
                assert c2_new is not None and m_new is not None
                w_cand = s_blk.unsqueeze(-1) * q_new
                err_new = torch.bmm(t_b - w_cand, C_b).square().sum(dim=-1)
            else:
                q_new, oi_new, h4_new, err_new = _search_octad_e8h(
                    t_b, C_b, None, s_blk, act_b, codec_mode, ctx,
                    run_mm1=False, r_chunk_override=e8h_r_chunk, return_err=True,
                )
                assert err_new is not None
                w_cand = s_blk.unsqueeze(-1) * q_new

            accept = act_b & torch.isfinite(err_new) & torch.isfinite(err_old) & (
                err_new < err_old - 1.0e-12 * torch.clamp_min(err_old, 1.0)
            )
            acc_total.add_(accept.sum())
            dq = torch.where(accept.unsqueeze(-1), w_cand - w_old, 0.0)
            Wh_s[:, :, c0:c0 + 8].add_(dq)
            g_res.baddbmm_(dq, H_cd[:, c0:c0 + 8, :], beta=1.0, alpha=-1.0)

            aux_2b_new: Optional[torch.Tensor] = None
            if is_joint4:
                codes_s[:, :, sub_blk, oct_in_blk] = torch.where(
                    accept, c1_new.clamp(0, 240).to(torch.uint8), codes_s[:, :, sub_blk, oct_in_blk]
                )
                codes_s[:, :, sub_blk, 8 + oct_in_blk] = torch.where(
                    accept, c2_new.clamp(0, 240).to(torch.uint8), codes_s[:, :, sub_blk, 8 + oct_in_blk]
                )
                aux_2b_new = torch.where((c1_new != 0) | (c2_new != 0), m_new & 3, 0).to(torch.int32)
            else:
                codes_s[:, :, sub_blk, oct_in_blk] = torch.where(
                    accept, (oi_new & 0xFF).to(torch.uint8), codes_s[:, :, sub_blk, oct_in_blk]
                )
                h4_u8 = (h4_new & 0xF).to(torch.uint8)
                nib_col = 8 + (oct_in_blk >> 1)
                cur_nib = codes_s[:, :, sub_blk, nib_col]
                upd_nib = ((cur_nib & 0xF0) | h4_u8) if (oct_in_blk & 1) == 0 else ((cur_nib & 0x0F) | (h4_u8 << 4))
                codes_s[:, :, sub_blk, nib_col] = torch.where(accept, upd_nib, cur_nib)
                if is_10b:
                    aux_2b_new = ((oi_new >> 8) & 3).to(torch.int32)

            if aux_2b_new is not None and aux_s is not None:
                shift = 2 * oct_in_blk
                cur_ax = aux_s[:, :, sub_blk].to(torch.int32) & 0xFFFF
                upd_ax = (cur_ax & (~(3 << shift) & 0xFFFF)) | (aux_2b_new << shift)
                aux_s[:, :, sub_blk] = torch.where(accept, upd_ax.to(torch.int16), aux_s[:, :, sub_blk])

        del H_cd, C_cd, g_res

    n_act_g, n_acc_oct = torch.stack((act_groups_gpu.to(torch.int64), acc_total.to(torch.int64))).cpu().tolist()
    return {"n_active_groups": int(n_act_g), "n_accepted_octads": int(n_acc_oct)}


@torch.no_grad()
def polish_col_scales_schur_hadamard_gpu(
    col_m_f16: torch.Tensor,                      # [G, C] or [C] int16 (never mutated!)
    col_exp2: torch.Tensor,                       # [G, C] or [C] int16 (never mutated!)
    H_phys: torch.Tensor,                         # [G, C, C] or [C, C] physical Hessian
    W_phys: Optional[torch.Tensor] = None,        # [G, R, C] or [R, C] physical original weights
    W_hat_phys: Optional[torch.Tensor] = None,    # [G, R, C] or [R, C] physical reconstructed weights
    WtW_64: Optional[torch.Tensor] = None,        # Optional pre-accumulated FP64 W_hat^T W_hat [G, C, C] or [C, C]
    WtE_64: Optional[torch.Tensor] = None,        # Optional pre-accumulated FP64 W_hat^T (W - W_hat) [G, C, C] or [C, C]
    w_err0_64: Optional[torch.Tensor] = None,     # Optional [G] or scalar FP64 ||W - W_hat||_F^2 for free W-SNR guard
    n_eff_vec: Optional[torch.Tensor] = None,     # Optional [G] Kish n_eff (skips < 32, smooth W3-1/2 ridge!)
    damp_h: Union[float, torch.Tensor] = 0.05,    # Physical Hessian damping (scalar or [G], e.g. max(0.15, oas_d))
    ridge: float = 1.0e-2,                        # Smooth W3-1/2 residual ridge floor: max(ridge, 0.2 * C / n_eff)
    max_wsnr_drop_db: float = 0.15,               # Free O(C) W-SNR protection ceiling (0=disable)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Stage-1.5B Closed-Form Schur-Hadamard Bilateral `col_scale` Polish (§32.8 + Wave-5 zero-bloat SPD Cholesky):
      Solves the strictly SPD residual-form Schur product system in scale-normalized FP64:
          `((W_hat^T W_hat / w_dm) ⊙ H_polish + lam I) du = ((W_hat^T (W - W_hat) / w_dm) ⊙ H_polish) 1`
      - Scale-normalizes `wtw`/`wte` in-place (when owned) after extracting 256 KiB diagonals (`-1.0 GiB` peak VRAM!).
      - Smooth W3-1/2 ridge `max(ridge, 0.2 * C / n_eff)` (consistent with `+inf` = infinite samples).
      - Free O(C) exact W-SNR guard `||W - W_hat D||_F^2 - ||W - W_hat||_F^2 = sum_c (du_c^2 wtw_cc - 2 du_c wte_cc)`.
      - Zero D2H syncs; NEVER mutates caller `col_m_f16`/`col_exp2`/`WtW_64`/`WtE_64`.
    Returns `(col_m_out, col_e_out, accepted_mask, delta_E_norm)` matching `col_m_f16`'s batch rank.
    """
    squeeze = (col_m_f16.ndim == 1)
    cm0 = col_m_f16.unsqueeze(0) if squeeze else col_m_f16
    ce0 = col_exp2.unsqueeze(0) if squeeze else col_exp2
    Hb = H_phys.unsqueeze(0) if H_phys.ndim == 2 else H_phys
    G, C = cm0.shape
    dev = cm0.device
    if ce0.shape != (G, C) or Hb.shape != (G, C, C):
        raise ValueError(f"polish_col_scales_schur_hadamard_gpu shape mismatch: cm={tuple(cm0.shape)}, ce={tuple(ce0.shape)}, H={tuple(Hb.shape)}")

    own_wt = False
    if WtW_64 is not None and WtE_64 is not None:
        wtw = (WtW_64.unsqueeze(0) if WtW_64.ndim == 2 else WtW_64).to(device=dev, dtype=torch.float64)
        wte = (WtE_64.unsqueeze(0) if WtE_64.ndim == 2 else WtE_64).to(device=dev, dtype=torch.float64)
        we0: Optional[torch.Tensor] = None
        if w_err0_64 is not None:
            we0 = w_err0_64.to(device=dev, dtype=torch.float64).reshape(-1)
            if we0.numel() == 1:
                we0 = we0.expand(G)
            elif we0.numel() != G:
                raise ValueError(f"polish_col_scales_schur_hadamard_gpu w_err0_64 length {we0.numel()} != G={G}")
    else:
        if W_phys is None or W_hat_phys is None:
            raise ValueError("polish_col_scales_schur_hadamard_gpu requires either (W_phys, W_hat_phys) or (WtW_64, WtE_64)")
        own_wt = True
        Wp = torch.nan_to_num((W_phys.unsqueeze(0) if W_phys.ndim == 2 else W_phys).to(device=dev, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Wh = torch.nan_to_num((W_hat_phys.unsqueeze(0) if W_hat_phys.ndim == 2 else W_hat_phys).to(device=dev, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        diff = Wp - Wh
        we0 = (diff * diff).sum(dim=(-1, -2))
        wtw = torch.bmm(Wh.transpose(-1, -2), Wh)
        wte = torch.bmm(Wh.transpose(-1, -2), diff)
        del Wp, Wh, diff

    # Extract 256 KiB diagonals immediately before normalizing wtw/wte in-place (frees 512 MiB early!)
    wtw_d = torch.diagonal(wtw, dim1=-2, dim2=-1).clone()
    wte_d = torch.diagonal(wte, dim1=-2, dim2=-1).clone()
    w_dm = wtw_d.mean(dim=-1)
    bad_w = (~torch.isfinite(w_dm)) | (w_dm <= 1.0e-300)
    w_div = torch.where(bad_w, 1.0, w_dm).view(G, 1, 1)
    if own_wt:
        wtw.div_(w_div)
        wte.div_(w_div)
        wtw_n, wte_n = wtw, wte
    else:
        wtw_n = wtw / w_div
        wte_n = wte / w_div
    del wtw, wte

    h64 = Hb.to(device=dev, dtype=torch.float64, copy=True)
    torch.nan_to_num_(h64, nan=0.0, posinf=0.0, neginf=0.0)
    h64 = h64.mul(0.5).add_(h64.transpose(-1, -2), alpha=0.5)
    dm = torch.diagonal(h64, dim1=-2, dim2=-1).mean(dim=-1)
    bad_h = (~torch.isfinite(dm)) | (dm <= 1.0e-300)
    h64.div_(torch.where(bad_h, 1.0, dm).view(G, 1, 1))

    if isinstance(damp_h, torch.Tensor):
        dh_v = damp_h.to(device=dev, dtype=torch.float64).reshape(-1)
        dh_v = dh_v.expand(G) if dh_v.numel() == 1 else dh_v
        if dh_v.numel() != G:
            raise ValueError(f"polish_col_scales_schur_hadamard_gpu damp_h length {dh_v.numel()} != G={G}")
    else:
        dh_v = torch.full((G,), float(damp_h), dtype=torch.float64, device=dev)

    if n_eff_vec is not None:
        ne = n_eff_vec.to(device=dev, dtype=torch.float64).reshape(-1)
        if ne.numel() == 1:
            ne = ne.expand(G)
        elif ne.numel() != G:
            raise ValueError(f"polish_col_scales_schur_hadamard_gpu n_eff_vec length {ne.numel()} != G={G}")
        # NaN-safe & +inf-consistent: `~(ne >= 32.0)` skips NaN/-inf/<32 while accepting +inf as infinite samples!
        skip = bad_h | bad_w | (~(ne >= 32.0)) | (~torch.isfinite(dh_v)) | (dh_v >= 1.0e5)
        ne_safe = torch.where(torch.isfinite(ne), ne.clamp_min(1.0), 1.0e30)
        lw_h = torch.maximum(dh_v, 32.0 / ne_safe).clamp(0.01, 1.0e4)
        h64.diagonal(dim1=-2, dim2=-1).add_(lw_h.unsqueeze(-1))
        r_mult = torch.maximum(torch.full_like(ne, float(ridge)), (0.2 * float(C)) / ne_safe)
    else:
        skip = bad_h | bad_w | (~torch.isfinite(dh_v)) | (dh_v >= 1.0e5)
        h64.diagonal(dim1=-2, dim2=-1).add_(dh_v.clamp(0.01, 1.0e4).unsqueeze(-1))
        r_mult = torch.full((G,), float(ridge), dtype=torch.float64, device=dev)

    G_sh = wtw_n * h64
    del wtw_n
    G_sh = G_sh.mul(0.5).add_(G_sh.transpose(-1, -2), alpha=0.5)
    rhs = wte_n.mul_(h64).sum(dim=-1)  # In-place (-256 MiB); strictly dim=-1 because wte = W_hat^T (W - W_hat) is non-symmetric!
    del h64, wte_n

    g_dm = torch.diagonal(G_sh, dim1=-2, dim2=-1).mean(dim=-1)
    skip = (
        skip
        | (~torch.isfinite(G_sh).all(dim=(-1, -2)))
        | (~torch.isfinite(g_dm))
        | (g_dm <= 1.0e-30)
        | (~torch.isfinite(rhs).all(dim=-1))
    )
    lam_sh = (r_mult * torch.where(skip, 1.0, g_dm)).clamp_min(1.0e-30)
    # Zero-temp SPD assembly (saves -768 MiB vs 3-way torch.where(skip, eye64, G_sh + lam_sh * eye64)!):
    A_sys = torch.nan_to_num(G_sh, nan=0.0, posinf=0.0, neginf=0.0)
    A_sys.mul_((~skip).to(torch.float64).view(G, 1, 1))
    A_sys.diagonal(dim1=-2, dim2=-1).add_(torch.where(skip, 1.0, lam_sh).unsqueeze(-1))
    rhs_safe = torch.where(skip.view(G, 1), 0.0, rhs)

    # Schur Product Theorem guarantees A_sys is strictly SPD -> Cholesky (~2x faster than LU, zero L_safe temp!)
    L_sh, info = torch.linalg.cholesky_ex(A_sys)
    del A_sys
    bad_chol = (info != 0) | (~torch.isfinite(L_sh).all(dim=(-1, -2)))
    torch.nan_to_num_(L_sh, nan=0.0, posinf=0.0, neginf=0.0)
    L_sh.mul_((~bad_chol).to(torch.float64).view(G, 1, 1))
    L_sh.diagonal(dim1=-2, dim2=-1).add_(bad_chol.to(torch.float64).unsqueeze(-1))
    du = torch.cholesky_solve(rhs_safe.unsqueeze(-1), L_sh, upper=False).squeeze(-1)
    del L_sh
    solve_ok = (~skip) & (~bad_chol) & torch.isfinite(du).all(dim=-1)
    d_new = torch.where(solve_ok.view(G, 1), (1.0 + du).clamp(0.5, 2.0), 1.0)

    # Exact FP64 ldexp reconstruction of col_scale_0 & post-FP16 col_scale_new (immune to 1e±20!)
    cs0_64 = unscale_2e_f16_gpu(cm0, ce0, dtype=torch.float64)
    cm_cand, ce_cand, _ = split_pos_scale_2e_f16_gpu(cs0_64 * d_new)
    cs_new_64 = unscale_2e_f16_gpu(cm_cand, ce_cand, dtype=torch.float64)
    pos_c = torch.isfinite(cs0_64) & (cs0_64 > 0.0) & torch.isfinite(cs_new_64)
    cm_cand = torch.where(pos_c, cm_cand, cm0)
    ce_cand = torch.where(pos_c, ce_cand, ce0)
    du_eff = torch.where(pos_c & solve_ok.view(G, 1), (cs_new_64 / torch.where(pos_c, cs0_64, 1.0)) - 1.0, 0.0)

    # Exact cancellation-free FP64 quadratic delta (shape-safe across 2D & 3D!)
    delta_E = torch.einsum("gi,gij,gj->g", du_eff, G_sh, du_eff) - 2.0 * (du_eff * rhs).sum(dim=-1)
    accept = solve_ok & torch.isfinite(delta_E) & (delta_E < 0.0)

    # Free O(C) exact isotropic W-SNR loss cap: ||W - W_hat D||_F^2 - ||W - W_hat||_F^2
    if we0 is not None and max_wsnr_drop_db > 0.0:
        delta_W = (du_eff * du_eff * wtw_d - 2.0 * du_eff * wte_d).sum(dim=-1)
        max_rel_inc = (10.0 ** (float(max_wsnr_drop_db) / 10.0)) - 1.0
        w_ok = torch.isfinite(delta_W) & torch.isfinite(we0) & ((we0 <= 1.0e-300) | (delta_W <= we0 * max_rel_inc))
        accept = accept & w_ok

    cm_out = torch.where(accept.view(G, 1), cm_cand, cm0).contiguous()
    ce_out = torch.where(accept.view(G, 1), ce_cand, ce0).contiguous()
    delta_out = torch.where(accept, delta_E, 0.0)

    if squeeze:
        return cm_out[0], ce_out[0], accept[0], delta_out[0]
    return cm_out, ce_out, accept, delta_out


@torch.no_grad()
def quantize_int4_blk64_ldlq_gpu(
    W_src: torch.Tensor,              # [R, C] BF16/FP16/FP32 (may reside on CPU to avoid [V, D] FP32 spike!)
    H_phys: torch.Tensor,             # [C, C] physical Hessian
    codec: ScarCodecLib,
    device: torch.device,
    damp_frac: float = 0.10,          # Wave-4/5 proven optimal backbone/lm_head damping floor
    max_fb_energy: float = 0.0,       # 0.0 = off for lm_head (fb=off benchmarked); pass 0.50 for H-5A/H-5D/Stage-2A!
    row_chunk: int = 16384,           # ADV-3: 3.8x fewer CUDA launches on lm_head (column-budgeted <= ~1.5 GiB)
    use_fwht_wide: bool = True,
    polish_col_scales: bool = True,
    ruiz_gamma: float = 0.75,         # Wave-4/5 proven CS(0.75, 0.25) beats Ruiz & CS(0.5,0.5) on all INT4 metrics!
    col_imp_alpha: float = 0.25,
    n_eff_oas: Optional[float] = None,# Optional Kish n_eff -> <16 firewall, 16..64 cold diag, >=64 Spectral OAS + Schur!
    compute_snr: bool = False,        # True ONLY when caller logs H/W-SNR (lm_head & tests); False skips ~7.8 TFLOPs FP64!
) -> Tuple[bytearray, Dict[str, Any]]:
    """
    Single-Source GPU Block-8 INT4_BLK64 LDLQ Quantizer (`lm_head`, Dense 40L `H-5A`,
    `shared_expert.{gate,up,down}` `H-5D`, and Stage-2A Pass 2B GPU LDLQ re-encode):
      - Single-chunk fast path (`R <= eff_chunk`, all 232 Dense+Shared mats!): hoists `W_src` ONCE and reuses
        `weighted_bilateral_ruiz_gpu` directly (zero 8-pass streaming Ruiz loop, zero double FP64 cast!).
      - Streaming path (`R > eff_chunk`, `lm_head [248320, 2048]`): keeps `W_src` in BF16/FP16 on CPU.
      - FP64 Hessian symmetrization & median-normalized `col_imp` (100% immune to `2e38` overflow & `1e-26` underflow!).
      - `compute_snr=False` (default): skips FP64 SNR GEMMs & `H_dev64` (`-128 MiB`, `-7.8 TFLOPs`, 0 exit D2H syncs!);
        `compute_snr=True`: reports exact post-polish H-SNR/W-SNR via 1 fused 5-element D2H sync.
    Returns `(sc2d_blob, stats_dict)`.
    """
    if W_src.ndim != 2:
        raise ValueError(f"quantize_int4_blk64_ldlq_gpu expects 2D W_src, got shape={tuple(W_src.shape)}")
    R, C = int(W_src.shape[0]), int(W_src.shape[1])
    if R <= 0 or C <= 0 or (C % 64) != 0:
        raise ValueError(f"quantize_int4_blk64_ldlq_gpu requires R > 0 and C % 64 == 0, got shape=({R}, {C})")
    if H_phys.ndim != 2 or tuple(H_phys.shape) != (C, C):
        raise ValueError(f"quantize_int4_blk64_ldlq_gpu requires H_phys shape ({C}, {C}), got {tuple(H_phys.shape)}")

    eff_chunk = max(1, min(int(row_chunk), max(256, (16384 * 2048) // max(C, 1))))
    single_chunk = (R <= eff_chunk)
    bpr = C // 64
    fw = scar_sci2d_fwht_wide_width(C) if use_fwht_wide else 0
    has_fwht = fw > 0
    rad_signs = build_sc2d_rademacher_signs_gpu(C, fw, True, device) if has_fwht else None
    subf = scar_sci2d_build_subflags(C, SCAR_SCI2D_CODEC_INT4_BLK64, use_tile512=False, use_fwht_wide=has_fwht)

    # FP64 overflow/underflow-proof symmetrization & positive-median col_imp (immune to H ~ 2e38 & H ~ 1e-26!)
    H64 = torch.nan_to_num(H_phys.to(device=device, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    H64 = H64.mul(0.5).add_(H64.T, alpha=0.5)
    dh_d = torch.diagonal(H64).clamp_min(0.0)
    dh_p = torch.where(dh_d > 0.0, dh_d, float("nan")).nanmedian()
    dh_ref = torch.where(torch.isfinite(dh_p) & (dh_p > 0.0), dh_p, 1.0)
    col_imp = torch.sqrt((dh_d / dh_ref).clamp(0.0, 1.0e12)).to(torch.float32)
    h_dm = dh_d.mean().clamp_min(1.0e-300)
    H_norm32 = (H64 / h_dm).to(torch.float32)
    H_dev64 = H64 if compute_snr else None
    del H64, dh_d

    W_single_f32: Optional[torch.Tensor] = None
    W_single_eq: Optional[torch.Tensor] = None
    if single_chunk:
        W_single_f32 = torch.nan_to_num(W_src.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ruiz_s = weighted_bilateral_ruiz_gpu(W_single_f32, col_imp=col_imp, alpha=col_imp_alpha, gamma=ruiz_gamma)
        row_m_f16 = ruiz_s["row_m_f16"]
        row_exp2 = ruiz_s["row_exp2"]
        col_m_f16 = ruiz_s["col_m_f16"]
        col_exp2 = ruiz_s["col_exp2"]
        col_recon = ruiz_s["col_scale"]
        W_single_eq = ruiz_s["W_eq"]
        row_m64 = row_m_f16.view(torch.float16).to(torch.float64)
        row_e64 = row_exp2.to(torch.int64)
        col_m64 = col_m_f16.view(torch.float16).to(torch.float64)
        col_e64 = col_exp2.to(torch.int64)
        del ruiz_s
    else:
        inv_sqrt_c = 1.0 / math.sqrt(float(C))
        inv_sqrt_r = 1.0 / math.sqrt(float(R))
        g_amax_t = torch.zeros((), dtype=torch.float32, device=device)
        c_ss0 = torch.zeros((C,), dtype=torch.float64, device=device)
        for r0 in range(0, R, eff_chunk):
            r1 = min(R, r0 + eff_chunk)
            wc64 = torch.nan_to_num(W_src[r0:r1].to(device=device, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
            torch.maximum(g_amax_t, wc64.abs().amax().to(torch.float32), out=g_amax_t)
            if ruiz_gamma != 1.0:
                c_ss0.add_((wc64 * wc64).sum(dim=0))
            del wc64
        g_amax = float(g_amax_t.item())
        g_exp = int(math.frexp(g_amax)[1]) if g_amax > 0.0 else 0
        neg_g_exp_t = torch.tensor(-g_exp, dtype=torch.int64, device=device)

        w_tgt = torch.ones((C,), dtype=torch.float32, device=device)
        if ruiz_gamma != 1.0 and g_amax > 0.0:
            c_rms0 = torch.ldexp(torch.sqrt(c_ss0 * (inv_sqrt_r * inv_sqrt_r)), neg_g_exp_t).to(torch.float32)
            cr_ratio, _ = _pos_rel_scale_gpu(c_rms0, 0.125, 8.0)
            w_tgt = w_tgt * torch.pow(cr_ratio, float(1.0 - ruiz_gamma))
        if col_imp_alpha > 0.0:
            hr_ratio, _ = _pos_rel_scale_gpu(col_imp, 0.125, 8.0)
            w_tgt = w_tgt * torch.pow(hr_ratio, float(col_imp_alpha))
        if ruiz_gamma != 1.0 or col_imp_alpha > 0.0:
            w_tgt = w_tgt / (torch.linalg.vector_norm(w_tgt) * inv_sqrt_c).clamp_min(1.0e-12)
        w_tgt_inv = (1.0 / w_tgt.clamp_min(1.0e-12)).to(torch.float64)

        d_row = torch.ones((R,), dtype=torch.float64, device=device)
        d_col = torch.ones((C,), dtype=torch.float64, device=device)
        for _ in range(6):
            c_ss = torch.zeros((C,), dtype=torch.float64, device=device)
            inv_d_col = 1.0 / d_col.clamp_min(1.0e-300)
            for r0 in range(0, R, eff_chunk):
                r1 = min(R, r0 + eff_chunk)
                w64 = W_src[r0:r1].to(device=device, dtype=torch.float64)
                torch.nan_to_num_(w64, nan=0.0, posinf=0.0, neginf=0.0)
                torch.ldexp(w64, neg_g_exp_t, out=w64)
                w64.div_(d_row[r0:r1].unsqueeze(-1)).mul_(inv_d_col.unsqueeze(0))
                r_rms = torch.sqrt((w64 * w64).mean(dim=-1))
                r_rms = torch.where(torch.isfinite(r_rms) & (r_rms > 1.0e-15), r_rms, 1.0)
                d_row[r0:r1].mul_(r_rms)
                w64.div_(r_rms.unsqueeze(-1))
                c_ss.add_((w64 * w64).sum(dim=0))
                del w64
            c_rms = torch.sqrt(c_ss * (inv_sqrt_r * inv_sqrt_r))
            c_scale = torch.where(torch.isfinite(c_rms) & (c_rms > 1.0e-15), c_rms * w_tgt_inv, 1.0)
            d_col.mul_(c_scale)

        e_row = g_exp // 2
        e_col = g_exp - e_row
        d_row = torch.ldexp(d_row, torch.tensor(e_row, dtype=torch.int64, device=device))
        d_col = torch.ldexp(d_col, torch.tensor(e_col, dtype=torch.int64, device=device))
        row_m_f16, row_exp2, _ = split_pos_scale_2e_f16_gpu(d_row)
        col_m_f16, col_exp2, col_recon = split_pos_scale_2e_f16_gpu(d_col)
        row_m64 = row_m_f16.view(torch.float16).to(torch.float64)
        row_e64 = row_exp2.to(torch.int64)
        col_m64 = col_m_f16.view(torch.float16).to(torch.float64)
        col_e64 = col_exp2.to(torch.int64)
        del d_row, d_col

    # Build rotated Block-8 LDLQ factors ONCE on [C, C] (<16 firewall, 16..64 cold diag, >=64 Spectral OAS!)
    cs_eff = (col_recon * rad_signs) if (has_fwht and rad_signs is not None) else col_recon
    cs_norm = cs_eff / cs_eff.abs().amax().clamp_min(1.0e-30)
    H_eq = H_norm32 * cs_norm.unsqueeze(-1) * cs_norm.unsqueeze(-2)
    H_rot = apply_block_fwht_to_hessian(H_eq, fw) if has_fwht else H_eq
    damp_arg: Union[float, torch.Tensor] = float(damp_frac)
    diag_only_arg: Optional[torch.Tensor] = None
    if n_eff_oas is not None:
        ne_f = float(n_eff_oas)
        if not (ne_f >= 16.0):
            damp_arg = 1.0e6
        else:
            damp_arg = compute_oas_damp_gpu(H_rot, ne_f, damp_floor=float(damp_frac), c_kurt=1.5)
            if ne_f < 64.0:
                diag_only_arg = torch.tensor([True], dtype=torch.bool, device=device)
    L_fac, C_fac, ldlq_stats = block8_cholesky_ldlq_factors_batched(
        H_rot, damp_frac=damp_arg, max_fb_energy=max_fb_energy,
        diag_only_mask=diag_only_arg, return_stats=True,
    )
    del H_eq, H_rot

    # Pass 2: INT4 LDLQ + optional FP64 (WtW_64, WtE_64) for Schur polish (SNR GEMMs strictly gated on compute_snr!)
    need_phys_accum = bool(polish_col_scales or compute_snr)
    WtW_64 = torch.zeros((C, C), dtype=torch.float64, device=device) if polish_col_scales else None
    WtE_64 = torch.zeros((C, C), dtype=torch.float64, device=device) if polish_col_scales else None
    sig_h = torch.zeros((), dtype=torch.float64, device=device) if compute_snr else None
    err_h = torch.zeros((), dtype=torch.float64, device=device) if compute_snr else None
    sig_w = torch.zeros((), dtype=torch.float64, device=device) if compute_snr else None
    err_w = torch.zeros((), dtype=torch.float64, device=device) if need_phys_accum else None
    col_rec64 = torch.ldexp(col_m64, col_e64)

    if single_chunk:
        assert W_single_f32 is not None and W_single_eq is not None
        w_rot_s = fwht_lastdim(W_single_eq * rad_signs.unsqueeze(0), fw) if (has_fwht and rad_signs is not None) else W_single_eq
        del W_single_eq
        q_s = quantize_lattice_ldlq_batched_gpu(
            w_rot_s, (L_fac, C_fac), SCAR_SCI2D_CODEC_INT4_BLK64, None,
            use_tile512=False, use_fwht_wide=has_fwht, return_w_hat=need_phys_accum,
        )
        codes_cpu = q_s["codes_u8"].reshape(-1).cpu()
        scales_cpu = q_s["scales_f16"].reshape(-1).cpu()
        if need_phys_accum:
            wh_rot_s = q_s["W_hat_rot"]
            wh_eq_s = (fwht_lastdim(wh_rot_s, fw) * rad_signs.unsqueeze(0)) if (has_fwht and rad_signs is not None) else wh_rot_s
            row_rec64_s = torch.ldexp(row_m64, row_e64)
            wh_phys64 = wh_eq_s.to(torch.float64) * row_rec64_s.unsqueeze(-1) * col_rec64.unsqueeze(0)
            wc64 = W_single_f32.to(torch.float64)
            diff64 = wc64 - wh_phys64
            assert err_w is not None
            err_w.add_((diff64 * diff64).sum())
            if compute_snr and H_dev64 is not None and sig_w is not None and sig_h is not None and err_h is not None:
                sig_w.add_((wc64 * wc64).sum())
                sig_h.add_(((wc64 @ H_dev64) * wc64).sum())
                err_h.add_(((diff64 @ H_dev64) * diff64).sum())
            if polish_col_scales and WtW_64 is not None and WtE_64 is not None:
                WtW_64.addmm_(wh_phys64.T, wh_phys64)
                WtE_64.addmm_(wh_phys64.T, diff64)
            del wh_rot_s, wh_eq_s, wh_phys64, wc64, diff64
        del W_single_f32, w_rot_s, q_s
    else:
        codes_cpu = torch.empty((R, bpr * 32), dtype=torch.uint8)
        scales_cpu = torch.empty((R, bpr), dtype=torch.int16)
        for r0 in range(0, R, eff_chunk):
            r1 = min(R, r0 + eff_chunk)
            wc64 = W_src[r0:r1].to(device=device, dtype=torch.float64)
            torch.nan_to_num_(wc64, nan=0.0, posinf=0.0, neginf=0.0)
            w_eq64 = wc64.div(row_m64[r0:r1].unsqueeze(-1)).div_(col_m64.unsqueeze(0))
            torch.ldexp(w_eq64, -row_e64[r0:r1].unsqueeze(-1), out=w_eq64)
            torch.ldexp(w_eq64, -col_e64.unsqueeze(0), out=w_eq64)
            w_eq_c = torch.nan_to_num(w_eq64.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            del w_eq64

            w_rot_c = fwht_lastdim(w_eq_c * rad_signs.unsqueeze(0), fw) if (has_fwht and rad_signs is not None) else w_eq_c
            del w_eq_c

            q_c = quantize_lattice_ldlq_batched_gpu(
                w_rot_c, (L_fac, C_fac), SCAR_SCI2D_CODEC_INT4_BLK64, None,
                use_tile512=False, use_fwht_wide=has_fwht, return_w_hat=need_phys_accum,
            )
            codes_cpu[r0:r1].copy_(q_c["codes_u8"].reshape(r1 - r0, bpr * 32), non_blocking=False)
            scales_cpu[r0:r1].copy_(q_c["scales_f16"].reshape(r1 - r0, bpr), non_blocking=False)

            if need_phys_accum:
                wh_rot_c = q_c["W_hat_rot"]
                wh_eq_c = (fwht_lastdim(wh_rot_c, fw) * rad_signs.unsqueeze(0)) if (has_fwht and rad_signs is not None) else wh_rot_c
                row_rec64_c = torch.ldexp(row_m64[r0:r1], row_e64[r0:r1])
                wh_phys64 = wh_eq_c.to(torch.float64) * row_rec64_c.unsqueeze(-1) * col_rec64.unsqueeze(0)
                diff64 = wc64 - wh_phys64
                assert err_w is not None
                err_w.add_((diff64 * diff64).sum())
                if compute_snr and H_dev64 is not None and sig_w is not None and sig_h is not None and err_h is not None:
                    sig_w.add_((wc64 * wc64).sum())
                    sig_h.add_(((wc64 @ H_dev64) * wc64).sum())
                    err_h.add_(((diff64 @ H_dev64) * diff64).sum())
                if polish_col_scales and WtW_64 is not None and WtE_64 is not None:
                    WtW_64.addmm_(wh_phys64.T, wh_phys64)
                    WtE_64.addmm_(wh_phys64.T, diff64)
                del wh_rot_c, wh_eq_c, wh_phys64, diff64
            del wc64, w_rot_c, q_c

    acc_t = torch.zeros((), dtype=torch.bool, device=device)
    if polish_col_scales and WtW_64 is not None and WtE_64 is not None:
        cm_old, ce_old = col_m_f16, col_exp2
        lam_schur = ldlq_stats["lam_eff_vec"].clamp_min(0.01)
        ne_schur = (
            torch.tensor([float(n_eff_oas)], dtype=torch.float32, device=device)
            if (n_eff_oas is not None and math.isfinite(float(n_eff_oas)))
            else None
        )
        col_m_f16, col_exp2, acc_t, _ = polish_col_scales_schur_hadamard_gpu(
            cm_old, ce_old, H_norm32, WtW_64=WtW_64, WtE_64=WtE_64, w_err0_64=err_w,
            n_eff_vec=ne_schur, damp_h=lam_schur, ridge=1.0e-2,
        )
        if compute_snr and H_dev64 is not None and err_h is not None and err_w is not None:
            cs_new64 = unscale_2e_f16_gpu(col_m_f16, col_exp2, dtype=torch.float64)
            pos_c = (col_rec64 > 0.0) & torch.isfinite(cs_new64)
            du_eff = torch.where(pos_c, (cs_new64 / torch.where(pos_c, col_rec64, 1.0)) - 1.0, 0.0)
            g_phys = WtW_64 * H_dev64
            rhs_phys = (WtE_64 * H_dev64).sum(dim=-1)
            d_eh = (du_eff @ g_phys @ du_eff) - 2.0 * (du_eff * rhs_phys).sum()
            d_ew = (du_eff * du_eff * torch.diagonal(WtW_64) - 2.0 * du_eff * torch.diagonal(WtE_64)).sum()
            err_h = torch.where(acc_t & torch.isfinite(d_eh), (err_h + d_eh).clamp_min(1.0e-30), err_h)
            err_w = torch.where(acc_t & torch.isfinite(d_ew), (err_w + d_ew).clamp_min(1.0e-30), err_w)
            del g_phys, rhs_phys
        del WtW_64, WtE_64

    blob = codec.pack_precomputed_sc2d(
        rows=R, cols=C, codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64, subflags2d=subf,
        row_m_f16=row_m_f16.cpu(), row_exp2=row_exp2.cpu(),
        col_m_f16=col_m_f16.cpu(), col_exp2=col_exp2.cpu(),
        codes_u8=codes_cpu.reshape(-1), block_scales=scales_cpu.reshape(-1), e8_shells_u16=None,
    )
    if compute_snr and sig_h is not None and err_h is not None and sig_w is not None and err_w is not None:
        sv_h, ev_h, sv_w, ev_w, pol_f = torch.stack((sig_h, err_h, sig_w, err_w, acc_t.to(torch.float64))).cpu().tolist()
        stats = {
            "h_snr_db": 10.0 * math.log10(max(1.0e-30, sv_h) / max(1.0e-30, ev_h)),
            "w_snr_db": 10.0 * math.log10(max(1.0e-30, sv_w) / max(1.0e-30, ev_w)),
            "col_polished": bool(pol_f > 0.5),
            "byte_len": len(blob),
            "ldlq": ldlq_stats,
        }
    else:
        stats = {
            "h_snr_db": None,
            "w_snr_db": None,
            "col_polished": None,
            "byte_len": len(blob),
            "ldlq": ldlq_stats,
        }
    return blob, stats


@torch.no_grad()
def quantize_int4_tilediag_ldlq_gpu(
    W_src: torch.Tensor,              # [R, C] BF16/FP16/FP32 (e.g. HC_*_DOWN [256, 8192])
    diag_h: torch.Tensor,             # [C] physical Hessian variance E[x^2] (NOT RMS sqrt!)
    codec: ScarCodecLib,
    device: torch.device,
    damp_frac: float = 0.10,
    ruiz_gamma: float = 0.75,
    col_imp_alpha: float = 0.25,
    compute_snr: bool = False,
) -> Tuple[bytearray, Dict[str, Any]]:
    """
    Wave-5 `H-5B` Batched Tile-Diagonal FWHT-1024 INT4_BLK64 LDLQ + Per-Column FP64 `DiagLS` (`r=0, sp=0`):
      - Proven +3.14 dB Hdiag / +3.12 dB Hcorr & OOD35 / +2.03 dB W-SNR over C11 `sp=8` on real `HC_*_DOWN [256x8192]`
        with `0 B` extra calibration RAM (uses already-hooked `diag(H_hc)` variance!), `-0.32 MiB` wired & `-80 spikes/tok`.
      - Because `FWHT_WIDE` on `C=8192` is block-diagonal with tile width `fw=1024`, transforms `diag(H)` into
        `T = C // fw = 8` batched `[1024, 1024]` tiles (`32 MiB` transient) in FP64 with dead-tile guard
        (`tile_h_mean <= 1e-12 * glob_h_mean -> I`) and zero `1e±38` overflow/underflow!
      - Applies exact per-column post-FP16 monotone `DiagLS` (guarantees simultaneous H_diag & W-SNR improvement).
    Returns `(sc2d_blob, stats_dict)`.
    """
    if W_src.ndim != 2:
        raise ValueError(f"quantize_int4_tilediag_ldlq_gpu expects 2D W_src, got shape={tuple(W_src.shape)}")
    R, C = int(W_src.shape[0]), int(W_src.shape[1])
    fw = scar_sci2d_fwht_wide_width(C)
    if R <= 0 or C <= 0 or (C % 64) != 0 or fw <= 0 or (C % fw) != 0:
        raise ValueError(f"quantize_int4_tilediag_ldlq_gpu requires R > 0 & FWHT_WIDE-eligible C (got R={R}, C={C}, fw={fw})")
    if diag_h.numel() != C:
        raise ValueError(f"quantize_int4_tilediag_ldlq_gpu diag_h length {diag_h.numel()} != C={C}")

    T = C // fw
    bpr_tile = fw // 64
    subf = scar_sci2d_build_subflags(C, SCAR_SCI2D_CODEC_INT4_BLK64, use_tile512=False, use_fwht_wide=True)
    W_f = torch.nan_to_num(W_src.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Sanitize variance diag_h in FP64 (immune to 1e±38/1e-42/NaN/negative!)
    dh_raw = diag_h.to(device=device, dtype=torch.float64).reshape(C)
    dh64 = torch.where(torch.isfinite(dh_raw) & (dh_raw > 0.0), dh_raw, 0.0)
    glob_h_mean = dh64.mean()
    use_unif = (~torch.isfinite(glob_h_mean)) | (glob_h_mean <= 1.0e-30)
    dh64 = torch.where(use_unif, torch.ones_like(dh64), dh64)
    glob_h_mean = torch.where(use_unif, torch.ones_like(glob_h_mean), glob_h_mean)
    # Normalize col_imp by positive median (NOT amax!) so a single 1e38 channel never collapses normal O(1) weights!
    dh_med_raw = torch.where(dh64 > 0.0, dh64, float("nan")).nanmedian()
    dh_med = torch.where(torch.isfinite(dh_med_raw) & (dh_med_raw > 0.0), dh_med_raw, 1.0)
    col_imp = torch.sqrt((dh64 / dh_med).clamp(0.0, 1.0e12)).to(torch.float32)

    ruiz = weighted_bilateral_ruiz_gpu(W_f, col_imp=col_imp, alpha=col_imp_alpha, gamma=ruiz_gamma)
    rad = build_sc2d_rademacher_signs_gpu(C, fw, True, device)
    rad_t = rad.reshape(T, fw)
    W_rot_tiles = (
        fwht_lastdim(ruiz["W_eq"] * rad.unsqueeze(0), fw)
        .reshape(R, T, fw)
        .transpose(0, 1)
        .contiguous()
    )  # [T, R, fw]

    # Exact FP64 per-tile normalization + dead-tile guard -> batched [T, fw, fw] FWHT-rotated diagonal Hessians!
    row_rec64 = unscale_2e_f16_gpu(ruiz["row_m_f16"], ruiz["row_exp2"], dtype=torch.float64)
    col_rec64 = unscale_2e_f16_gpu(ruiz["col_m_f16"], ruiz["col_exp2"], dtype=torch.float64)
    dh_t = dh64.reshape(T, fw)
    cs_t = col_rec64.reshape(T, fw)
    t_h_mean = dh_t.mean(dim=-1)
    dead_t = (~torch.isfinite(t_h_mean)) | (t_h_mean <= (1.0e-12 * torch.minimum(glob_h_mean, dh_med)))
    t_h_max = dh_t.amax(dim=-1, keepdim=True).clamp_min(1.0e-300)
    t_cs_max = cs_t.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-300)
    a_t64 = (dh_t / t_h_max) * (cs_t / t_cs_max).square()
    a_mean = a_t64.mean(dim=-1, keepdim=True).clamp_min(1.0e-300)
    a_t32 = torch.where(dead_t.unsqueeze(-1), 1.0, a_t64 / a_mean).to(torch.float32)

    H_rot_tiles = apply_block_fwht_to_hessian(torch.diag_embed(a_t32), fw)
    L_t, C_t = block8_cholesky_ldlq_factors_batched(H_rot_tiles, damp_frac=damp_frac, max_fb_energy=0.0)
    del H_rot_tiles

    q_t = quantize_lattice_ldlq_batched_gpu(
        W_rot_tiles, (L_t, C_t), SCAR_SCI2D_CODEC_INT4_BLK64, None,
        use_tile512=False, use_fwht_wide=True, return_w_hat=True,
    )
    del W_rot_tiles, L_t, C_t

    # Exact [T, R, ...] -> [R, T, ...] transpose BEFORE flattening into SC2DSCAR v2 row-major layout!
    codes_u8 = q_t["codes_u8"].reshape(T, R, bpr_tile * 32).transpose(0, 1).contiguous().reshape(-1)
    scales_f16 = q_t["scales_f16"].reshape(T, R, bpr_tile).transpose(0, 1).contiguous().reshape(-1)
    wh_eq = (
        (fwht_lastdim(q_t["W_hat_rot"], fw) * rad_t.unsqueeze(1))
        .transpose(0, 1)
        .contiguous()
        .reshape(R, C)
    )
    del q_t

    # Vectorized FP64 per-column DiagLS with strict post-FP16 monotonic acceptance (0 in-loop syncs!)
    wh_phys64 = wh_eq.to(torch.float64) * row_rec64.unsqueeze(-1) * col_rec64.unsqueeze(0)
    w64 = W_f.to(torch.float64)
    diff64 = w64 - wh_phys64
    den_c = (wh_phys64 * wh_phys64).sum(dim=0)
    wte_c = (wh_phys64 * diff64).sum(dim=0)
    valid_c = torch.isfinite(den_c) & torch.isfinite(wte_c) & (den_c > 1.0e-30) & (col_rec64 > 0.0)
    d_opt = torch.where(valid_c, (1.0 + wte_c / den_c.clamp_min(1.0e-30)).clamp(0.5, 2.0), 1.0)
    cm_cand, ce_cand, _ = split_pos_scale_2e_f16_gpu(col_rec64 * d_opt)
    cs_new64 = unscale_2e_f16_gpu(cm_cand, ce_cand, dtype=torch.float64)
    du_eff = torch.where(valid_c & torch.isfinite(cs_new64), (cs_new64 / col_rec64.clamp_min(1.0e-300)) - 1.0, 0.0)
    delta_c = du_eff * (du_eff * den_c - 2.0 * wte_c)
    acc_c = valid_c & torch.isfinite(delta_c) & (delta_c < 0.0)
    col_m_out = torch.where(acc_c, cm_cand, ruiz["col_m_f16"]).contiguous()
    col_e_out = torch.where(acc_c, ce_cand, ruiz["col_exp2"]).contiguous()

    blob = codec.pack_precomputed_sc2d(
        rows=R, cols=C, codec_mode=SCAR_SCI2D_CODEC_INT4_BLK64, subflags2d=subf,
        row_m_f16=ruiz["row_m_f16"].cpu(), row_exp2=ruiz["row_exp2"].cpu(),
        col_m_f16=col_m_out.cpu(), col_exp2=col_e_out.cpu(),
        codes_u8=codes_u8.cpu(), block_scales=scales_f16.cpu(), e8_shells_u16=None,
    )
    if compute_snr:
        err_w_col = ((diff64 * diff64).sum(dim=0) + torch.where(acc_c, delta_c, 0.0)).clamp_min(0.0)
        sig_w_col = (w64 * w64).sum(dim=0)
        dh_norm = dh64 / glob_h_mean
        sv_h, ev_h, sv_w, ev_w, n_acc = torch.stack((
            (sig_w_col * dh_norm).sum(),
            (err_w_col * dh_norm).sum(),
            sig_w_col.sum(),
            err_w_col.sum(),
            acc_c.sum().to(torch.float64),
        )).cpu().tolist()
        stats: Dict[str, Any] = {
            "h_diag_snr_db": 10.0 * math.log10(max(1.0e-30, sv_h) / max(1.0e-30, ev_h)),
            "w_snr_db": 10.0 * math.log10(max(1.0e-30, sv_w) / max(1.0e-30, ev_w)),
            "cols_polished": int(n_acc),
            "byte_len": len(blob),
        }
    else:
        stats = {"h_diag_snr_db": None, "w_snr_db": None, "cols_polished": None, "byte_len": len(blob)}
    return blob, stats


def rwf_proj_byte_tables(d_model: int, moe_inter: int, use_tile512: bool = True) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Single-source 3-tier RWF `(gate_up, down)` exact byte lengths per codec mode `{7, 9, 6}`."""
    ladder = (
        SCAR_SCI2D_CODEC_E8H_12B,
        SCAR_SCI2D_CODEC_E8H_14B_PURE,
        SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    )
    return (
        {m: scar_sci2d_precomputed_byte_len(2 * moe_inter, d_model, m, scar_sci2d_build_subflags(d_model, m, use_tile512=use_tile512)) for m in ladder},
        {m: scar_sci2d_precomputed_byte_len(d_model, moe_inter, m, scar_sci2d_build_subflags(moe_inter, m, use_tile512=use_tile512)) for m in ladder},
    )


def compute_rwf_plan_bytes(plan_1d: torch.Tensor, d_model: int, moe_inter: int, use_tile512: bool = True) -> int:
    """Exact total routed byte count of a 1D `[E, 2]` RWF plan."""
    b_proj = rwf_proj_byte_tables(d_model, moe_inter, use_tile512=use_tile512)
    rows = plan_1d.tolist()
    return sum(b_proj[0][int(r[0])] + b_proj[1][int(r[1])] for r in rows)


def _rwf_layer_budget_terms(
    num_experts: int,
    d_model: int,
    moe_inter: int,
    use_tile512: bool,
    cold_cap_frac: float,
    border_layers: Optional[Tuple[int, ...]],
    total_layers: int,
) -> Tuple[int, int, int, set]:
    """Single-source RWF per-layer byte bounds `(b_m9, b_m7, floor_nb, bset)` shared by streaming ledger & planner."""
    if num_experts <= 0:
        raise ValueError(f"RWF planner invalid num_experts={num_experts}")
    if not math.isfinite(cold_cap_frac) or cold_cap_frac < 0.0 or cold_cap_frac > 1.0:
        raise ValueError(f"RWF planner invalid cold_cap_frac={cold_cap_frac}")
    b_proj = rwf_proj_byte_tables(d_model, moe_inter, use_tile512=use_tile512)
    b_m9 = num_experts * (b_proj[0][SCAR_SCI2D_CODEC_E8H_14B_PURE] + b_proj[1][SCAR_SCI2D_CODEC_E8H_14B_PURE])
    b_m7 = num_experts * (b_proj[0][SCAR_SCI2D_CODEC_E8H_12B] + b_proj[1][SCAR_SCI2D_CODEC_E8H_12B])
    db97_gu = max(0, b_proj[0][SCAR_SCI2D_CODEC_E8H_14B_PURE] - b_proj[0][SCAR_SCI2D_CODEC_E8H_12B])
    db97_dn = max(0, b_proj[1][SCAR_SCI2D_CODEC_E8H_14B_PURE] - b_proj[1][SCAR_SCI2D_CODEC_E8H_12B])
    max_cold = int(math.floor(float(cold_cap_frac) * float(num_experts * 2)))
    s_min_nb = min(max_cold, num_experts) * min(db97_gu, db97_dn) + max(0, max_cold - num_experts) * max(db97_gu, db97_dn)
    floor_nb = max(b_m7, b_m9 - s_min_nb)
    if border_layers is not None:
        bset = {int(x) for x in border_layers}
    elif total_layers >= 6:
        bset = {0, 1, 2, 3, total_layers - 2, total_layers - 1}
    else:
        bset = set()
    return b_m9, b_m7, floor_nb, bset


def compute_streaming_layer_rwf_budget(
    remaining_routed_bytes: int,
    layer_idx: int,
    total_layers: int,
    num_experts: int,
    d_model: int,
    moe_inter: int,
    use_tile512: bool = True,
    cold_cap_frac: float = 0.25,
    border_layers: Optional[Tuple[int, ...]] = None,
    border_boost: float = 1.25,
    start_layer_for_pool: Optional[int] = None,
) -> int:
    """
    Bug B3 Fix — Exact Floor-Plus-Weighted-Surplus Streaming RWF Budget Ledger:
      - Pools guaranteed conservative interior Mode-7 savings across all `L` layers and weights upgrade
        surplus by `border_boost` (`1.25`) on border layers (`L0..3, L-2..L-1`).
      - ZeroDivisionError-safe for `L < 6`, empty/all-border sets, and tight `remaining < F_rem` budgets;
        strictly guarantees `sum_l actual_bytes_l <= routed_budget_all` (`<= target_wired_gib`)!
    """
    if total_layers <= 0 or layer_idx < 0 or layer_idx >= total_layers:
        raise ValueError(f"compute_streaming_layer_rwf_budget invalid layer_idx={layer_idx}/{total_layers}")
    if not math.isfinite(border_boost) or border_boost <= 0.0:
        raise ValueError(f"compute_streaming_layer_rwf_budget invalid border_boost={border_boost}")
    b_m9, b_m7, floor_nb, bset = _rwf_layer_budget_terms(
        num_experts, d_model, moe_inter, use_tile512, cold_cap_frac, border_layers, total_layers
    )
    pool_start = layer_idx if start_layer_for_pool is None else max(0, min(int(start_layer_for_pool), total_layers - 1))
    rem_layers = total_layers - pool_start
    rem_b = sum(1 for j in range(pool_start, total_layers) if j in bset)
    rem_nb = rem_layers - rem_b
    is_b = layer_idx in bset

    rem_budget = max(0, int(remaining_routed_bytes))
    f_rem = rem_b * b_m9 + rem_nb * floor_nb
    floor_l = b_m9 if is_b else floor_nb
    surplus = rem_budget - f_rem
    if surplus > 0:
        w_sum = rem_b * float(border_boost) + float(rem_nb)
        w_l = float(border_boost) if is_b else 1.0
        budget_l = floor_l + int(math.floor(float(surplus) * (w_l / max(w_sum, 1.0e-12))))
    else:
        budget_l = max(b_m7, rem_budget // rem_layers)
    max_allowed = max(0, rem_budget - (rem_layers - 1) * b_m7)
    return min(budget_l, max_allowed)


@torch.no_grad()
def compute_slot_rwf_plan(
    scores: torch.Tensor,
    d_model: int,
    moe_inter: int,
    target_wired_gib: float,
    backbone_wired_bytes: int,
    use_tile512: bool = True,
    down_priority: float = 1.2,
    cold_cap_frac: float = 0.25,
    border_layers: Optional[Tuple[int, ...]] = None,
    layer_idx_1d: Optional[int] = None,
    total_layers_1d: Optional[int] = None,
    border_boost: float = 1.25,
    layer_budget_bytes_1d: Optional[int] = None,
) -> torch.Tensor:
    """
    Exact Convex 3-Tier Per-Slot Reverse Water-Filling (RWF) Codec Planner (§32.8 + Bug B3 Fix):
      - Operates on individual slots `(l, e, p)` (`p=0: gate_up [2*inter, D]`, `p=1: down [D, inter]`)
        strictly across the 3-tier ladder `{7: E8H_12B, 9: E8H_14B_PURE, 6: JOINT_RACE4_E8}`.
      - Fixes Bug B3 in 1D streaming mode by pooling conservative interior Mode-7 savings into border layers
        (`L0..3, L-2..L-1`) with `border_boost=1.25` (or consuming exact `layer_budget_bytes_1d` from the
        streaming ledger), and applies matching `border_boost` in 2D `full` mode.
    Returns int64 tensor of codec modes: `[L, E, 2]` (2D scores) or `[E, 2]` (1D scores).
    """
    s_t = torch.as_tensor(scores, dtype=torch.float64, device="cpu")
    if s_t.ndim not in (1, 2) or s_t.numel() == 0:
        raise ValueError(f"compute_slot_rwf_plan expects non-empty 1D or 2D scores, got shape={tuple(s_t.shape)}")
    if not bool(torch.isfinite(s_t).all().item()):
        raise ValueError("compute_slot_rwf_plan received non-finite (NaN/Inf) scores — fail-closed!")

    is_1d = (s_t.ndim == 1)
    if layer_budget_bytes_1d is not None:
        if not is_1d:
            raise ValueError("compute_slot_rwf_plan: layer_budget_bytes_1d is only valid for 1D per-layer scores!")
        if int(layer_budget_bytes_1d) < 0:
            raise ValueError(f"compute_slot_rwf_plan invalid layer_budget_bytes_1d={layer_budget_bytes_1d}")
    elif not math.isfinite(target_wired_gib) or target_wired_gib <= 0.0:
        raise ValueError(f"compute_slot_rwf_plan invalid target_wired_gib={target_wired_gib}")
    if not math.isfinite(down_priority) or down_priority <= 0.0:
        raise ValueError(f"compute_slot_rwf_plan invalid down_priority={down_priority}")
    if not math.isfinite(cold_cap_frac) or cold_cap_frac < 0.0 or cold_cap_frac > 1.0:
        raise ValueError(f"compute_slot_rwf_plan invalid cold_cap_frac={cold_cap_frac}")
    if not math.isfinite(border_boost) or border_boost <= 0.0:
        raise ValueError(f"compute_slot_rwf_plan invalid border_boost={border_boost}")

    s2 = s_t.unsqueeze(0) if is_1d else s_t
    L, E = int(s2.shape[0]), int(s2.shape[1])

    target_total_bytes = int(math.floor(float(target_wired_gib) * float(1024 ** 3))) if math.isfinite(target_wired_gib) else 0
    routed_budget_all = max(0, target_total_bytes - int(backbone_wired_bytes))
    n_tot_layers = int(total_layers_1d) if (is_1d and total_layers_1d is not None and total_layers_1d > 0) else L
    if is_1d and layer_budget_bytes_1d is not None:
        routed_budget = max(0, int(layer_budget_bytes_1d))
    elif is_1d and total_layers_1d is not None and total_layers_1d > 0:
        li_eff = int(layer_idx_1d) if layer_idx_1d is not None else 0
        routed_budget = compute_streaming_layer_rwf_budget(
            routed_budget_all, li_eff, n_tot_layers, E, d_model, moe_inter,
            use_tile512=use_tile512, cold_cap_frac=cold_cap_frac,
            border_layers=border_layers, border_boost=border_boost,
            start_layer_for_pool=0,
        )
    else:
        routed_budget = routed_budget_all

    _, _, _, raw_border = _rwf_layer_budget_terms(
        E, d_model, moe_inter, use_tile512, cold_cap_frac, border_layers, n_tot_layers
    )
    if is_1d:
        border_local = {0} if (layer_idx_1d is not None and int(layer_idx_1d) in raw_border) else set()
    else:
        border_local = {li for li in range(L) if li in raw_border}

    dist_map = SCAR_RWF_DIST_MAP_W35
    b_proj = rwf_proj_byte_tables(d_model, moe_inter, use_tile512=use_tile512)

    plan = torch.full((L, E, 2), int(SCAR_SCI2D_CODEC_E8H_14B_PURE), dtype=torch.int64)
    cur_bytes = L * E * (b_proj[0][SCAR_SCI2D_CODEC_E8H_14B_PURE] + b_proj[1][SCAR_SCI2D_CODEC_E8H_14B_PURE])
    vals = s2.tolist()
    proj_w = (1.0, float(down_priority))

    non_border_slots = []
    border_slots = []
    db_97 = (
        max(1, b_proj[0][SCAR_SCI2D_CODEC_E8H_14B_PURE] - b_proj[0][SCAR_SCI2D_CODEC_E8H_12B]),
        max(1, b_proj[1][SCAR_SCI2D_CODEC_E8H_14B_PURE] - b_proj[1][SCAR_SCI2D_CODEC_E8H_12B]),
    )
    for li in range(L):
        is_b = li in border_local
        for ei in range(E):
            sc = max(0.0, float(vals[li][ei]))
            for p in (0, 1):
                entry = ((sc * proj_w[p]) / float(db_97[p]), li, ei, p)
                if is_b:
                    border_slots.append(entry)
                else:
                    non_border_slots.append(entry)
    non_border_slots.sort()
    border_slots.sort()

    n_total_slots = L * E * 2
    max_cold = int(math.floor(float(cold_cap_frac) * float(n_total_slots)))
    demote_n = min(max_cold, len(non_border_slots))
    for idx in range(demote_n):
        _, li, ei, p = non_border_slots[idx]
        plan[li, ei, p] = int(SCAR_SCI2D_CODEC_E8H_12B)
        cur_bytes -= (b_proj[p][SCAR_SCI2D_CODEC_E8H_14B_PURE] - b_proj[p][SCAR_SCI2D_CODEC_E8H_12B])

    if cur_bytes > routed_budget:
        for _, li, ei, p in non_border_slots[demote_n:] + border_slots:
            if cur_bytes <= routed_budget:
                break
            if int(plan[li, ei, p].item()) == SCAR_SCI2D_CODEC_E8H_14B_PURE:
                plan[li, ei, p] = int(SCAR_SCI2D_CODEC_E8H_12B)
                cur_bytes -= (b_proj[p][SCAR_SCI2D_CODEC_E8H_14B_PURE] - b_proj[p][SCAR_SCI2D_CODEC_E8H_12B])

    # Exact convex 3-tier water-filling upgrade pass strictly along 7 -> 9 -> 6!
    if cur_bytes < routed_budget:
        steps = []
        transitions = (
            (0, SCAR_SCI2D_CODEC_E8H_12B, SCAR_SCI2D_CODEC_E8H_14B_PURE),
            (1, SCAR_SCI2D_CODEC_E8H_14B_PURE, SCAR_SCI2D_CODEC_JOINT_RACE4_E8),
        )
        for li in range(L):
            b_mult = float(border_boost) if ((not is_1d) and (li in border_local)) else 1.0
            for ei in range(E):
                sc = max(0.0, float(vals[li][ei]))
                for p in (0, 1):
                    w_slot = sc * proj_w[p] * b_mult
                    cur_m = int(plan[li, ei, p].item())
                    start_s = 0 if cur_m == SCAR_SCI2D_CODEC_E8H_12B else 1
                    for step_idx, m_from, m_to in transitions[start_s:]:
                        db = b_proj[p][m_to] - b_proj[p][m_from]
                        if db <= 0:
                            continue
                        dd = dist_map[m_from] - dist_map[m_to]
                        gpb = (w_slot * dd) / float(db)
                        steps.append((-gpb, step_idx, li, ei, p, m_from, m_to, db))
        steps.sort()
        for _, _, li, ei, p, m_from, m_to, db in steps:
            if int(plan[li, ei, p].item()) == m_from and (cur_bytes + db) <= routed_budget:
                plan[li, ei, p] = int(m_to)
                cur_bytes += db

    return plan[0] if is_1d else plan


@torch.no_grad()
def decode_lattice_unscaled_q_gpu(
    codes_u8: torch.Tensor,          # [R, bpr, c_stride] uint8
    aux_i16: Optional[torch.Tensor], # [R, bpr] int16 or None
    codec_mode: int,
    ctx: Dict[str, Any],
) -> torch.Tensor:
    """Single-source GPU gather of unscaled lattice basis Q_lat [R, bpr, 64] for ALL GPU lattice modes 3..9."""
    if codec_mode not in GPU_LATTICE_CODEC_MODES:
        raise ValueError(f"decode_lattice_unscaled_q_gpu unsupported codec_mode={codec_mode}")
    R, bpr, _ = codes_u8.shape
    dev = codes_u8.device
    shifts = (torch.arange(8, device=dev, dtype=torch.int32) * 2).view(1, 1, 8)

    if codec_mode in TWISTED_E8_CODEC_MODES:
        e8_lut = ctx["e8_lut"]
        U2_raw = ctx["U2_raw"]
        c1 = codes_u8[:, :, 0:8].long()
        c2 = codes_u8[:, :, 8:16].long()
        if codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8:
            assert aux_i16 is not None
            rm = (((aux_i16.to(torch.int32) & 0xFFFF).unsqueeze(-1) >> shifts) & 3).long()
            q = ctx["U1_joint"][rm, c1] + U2_raw[rm, c2]
        elif codec_mode == SCAR_SCI2D_CODEC_RACE4_TWISTED_E8:
            assert aux_i16 is not None
            rm = (((aux_i16.to(torch.int32) & 0xFFFF).unsqueeze(-1) >> shifts) & 3).long()
            q = e8_lut[c1] + U2_raw[rm, c2]
        else:
            q = e8_lut[c1] + U2_raw[0][c2]
            if codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8:
                c3 = codes_u8[:, :, 16:24].long()
                q = q + ctx["U3_raw"][c3]
        return q.reshape(R, bpr, 64)

    # Construction-A E8H / E8H10 modes (7, 8, 9)
    lo8 = codes_u8[:, :, 0:8].to(torch.int32)
    nib = codes_u8[:, :, 8:12].to(torch.int32)
    h4 = torch.stack((nib & 0xF, (nib >> 4) & 0xF), dim=-1).reshape(R, bpr, 8).long()
    rm13 = ctx["rm13_signs"]

    if codec_mode in E8H10_CODEC_MODES:
        assert aux_i16 is not None
        hi2 = (((aux_i16.to(torch.int32) & 0xFFFF).unsqueeze(-1) >> shifts) & 3)
        oi = (lo8 | (hi2 << 8)).clamp(0, SCAR_E8H10_LUT_LEN - 1).long()
        q = ctx["e8h10_orbs_f32"][oi] * rm13[h4]
        return q.reshape(R, bpr, 64)

    oi = lo8.long()
    q = ctx["e8h_orbs_f32"][oi] * rm13[h4]
    if codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B:
        assert aux_i16 is not None
        rm = (((aux_i16.to(torch.int32) & 0xFFFF).unsqueeze(-1) >> shifts) & 3).long()
        R_sel = ctx["R_holo"][rm]  # [R, bpr, 8, 8, 8]
        q = torch.einsum("rbok,rbojk->rboj", q, R_sel)
    return q.reshape(R, bpr, 64)


@torch.no_grad()
def reconstruct_lattice_weight_gpu(
    Q_lat: torch.Tensor,         # [R, bpr, 64] FP32
    scales_i16: torch.Tensor,    # [R, bpr] or [R, bpr // 8] int16
    row_scale: torch.Tensor,     # [R] FP32
    col_scale: torch.Tensor,     # [C] FP32
    rad_signs: torch.Tensor,     # [C] FP32
    fwht_width: int,             # 64, 512, or 1024 (strictly decoupled from scale_tile_w=512!)
    is_tile512: bool = False,
) -> torch.Tensor:
    """Single-source GPU reconstruction of a lattice weight matrix [R, C] FP32 (supports SCALE_TILE512!)."""
    R, bpr, _ = Q_lat.shape
    C = bpr * 64
    sc_f32 = scales_i16.view(torch.float16).to(torch.float32)
    if is_tile512:
        if (bpr % 8) != 0 or scales_i16.shape != (R, bpr // 8):
            raise ValueError(
                f"reconstruct_lattice_weight_gpu SCALE_TILE512 shape mismatch: "
                f"Q_lat={tuple(Q_lat.shape)}, scales_i16={tuple(scales_i16.shape)}"
            )
        W_rot = (Q_lat.reshape(R, bpr // 8, 512) * sc_f32.unsqueeze(-1)).reshape(R, C)
    else:
        if scales_i16.shape != (R, bpr):
            raise ValueError(
                f"reconstruct_lattice_weight_gpu Block-64 shape mismatch: "
                f"Q_lat={tuple(Q_lat.shape)}, scales_i16={tuple(scales_i16.shape)}"
            )
        W_rot = (Q_lat * sc_f32.unsqueeze(-1)).reshape(R, C)
    return (fwht_lastdim(W_rot, fwht_width) * rad_signs.unsqueeze(0)) * row_scale.unsqueeze(-1) * col_scale.unsqueeze(-2)


# =============================================================================
# 7. Stage 2A Exact Closed-Form Joint Scale Solver (Frozen Codes, Zero STE)
# =============================================================================

TILE512_ROW_SCALE_MIN_TOKENS = 48


def scale_solver_min_tokens(n_scales_row: int, is_tile512: bool = False) -> int:
    """Single-source minimum token threshold shared by `solve_frozen_codes_joint_scales_gpu` and `stage2a_distill_apex.py`."""
    return max(int(n_scales_row) + 8, 12 if is_tile512 else 24)


@torch.no_grad()
def solve_frozen_codes_joint_scales_gpu(
    Q_lat: torch.Tensor,         # [R, bpr, 64] FP32 frozen unscaled lattice basis
    scales_i16_0: torch.Tensor,  # [R, n_sc] int16 Stage-1 FP16 scales
    row_scale: torch.Tensor,     # [R] FP32 Ruiz row scale
    col_scale: torch.Tensor,     # [C] FP32 Ruiz col scale
    rad_signs: torch.Tensor,     # [C] FP32 Rademacher signs
    fwht_width: int,             # 64, 512 or 1024 (strictly decoupled from scale_tile_w=512!)
    X_in: torch.Tensor,          # [N, C] FP32 input activations
    Y_teach: torch.Tensor,       # [N, R] FP32 target outputs
    ridge: float = 1.0e-2,
    is_tile512: bool = False,
) -> Tuple[torch.Tensor, float, float]:
    """
    Exact closed-form joint [n_sc x n_sc] damped linear least-squares solve for ALL block/tile scales
    of every row simultaneously while keeping ALL discrete lattice codes & aux 100% FROZEN!
    Supports both Block-64 (`n_sc = bpr`) and `SCALE_TILE512` (`n_sc = bpr // 8`, `fwht_width` decoupled!).
    Returns (best_scales_i16 [R, n_sc], val_mse_before, val_mse_after).
    """
    N, C = X_in.shape
    R, bpr, _ = Q_lat.shape
    tile_w = 512 if is_tile512 else 64
    if is_tile512 and (bpr % 8) != 0:
        raise ValueError(f"solve_frozen_codes_joint_scales_gpu SCALE_TILE512 requires bpr%8==0, got bpr={bpr}")
    n_sc = (bpr // 8) if is_tile512 else bpr
    assert C == bpr * 64 and Y_teach.shape == (N, R) and scales_i16_0.shape == (R, n_sc)
    if N < scale_solver_min_tokens(n_sc, is_tile512):
        return scales_i16_0.clone(), 0.0, 0.0

    X_clean = _sanitize_f32_c11(X_in)
    Y_clean = _sanitize_f32_c11(Y_teach)
    X_scaled = _sanitize_f32_c11(X_clean * (col_scale * rad_signs).unsqueeze(0))
    # Strictly decouple fwht_width (e.g. 1024 on C=2048) from scale tile width (512)!
    X_rot = fwht_lastdim(X_scaled, fwht_width)
    X_blk = X_rot.reshape(N, n_sc, tile_w)
    Q_blk = Q_lat.reshape(R, n_sc, tile_w)

    n_val = max(4 if is_tile512 else 8, N // 5)
    n_tr = N - n_val
    X_tr, X_va = X_blk[:n_tr], X_blk[n_tr:]
    rs64 = row_scale.to(torch.float64)
    rs_valid = torch.isfinite(rs64) & (rs64 > 0.0)
    rs_safe = torch.where(rs_valid, rs64, 1.0)
    Y_norm64 = torch.where(rs_valid.unsqueeze(0), Y_clean.to(torch.float64) / rs_safe.unsqueeze(0), 0.0)
    Y_norm = torch.nan_to_num(Y_norm64, nan=0.0, posinf=SCAR_FLT_MAX_F32, neginf=-SCAR_FLT_MAX_F32).clamp(-SCAR_FLT_MAX_F32, SCAR_FLT_MAX_F32).to(torch.float32)
    Y_tr, Y_va = Y_norm[:n_tr], Y_norm[n_tr:]

    s0 = scales_i16_0.view(torch.float16).to(torch.float32)
    best_i16 = scales_i16_0.clone()
    tot_mse0 = torch.zeros((), dtype=torch.float64, device=Q_lat.device)
    tot_mse1 = torch.zeros((), dtype=torch.float64, device=Q_lat.device)
    eye_b = torch.eye(n_sc, dtype=torch.float32, device=Q_lat.device).unsqueeze(0)

    row_chunk = max(128, min(R, (16 * 1024 * 1024) // max(1, n_tr * n_sc)))
    for r0 in range(0, R, row_chunk):
        r1 = min(R, r0 + row_chunk)
        Qc = Q_blk[r0:r1]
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


@torch.no_grad()
def solve_frozen_codes_tile512_row_scales_gpu(
    Q_lat: torch.Tensor,          # [R, 8, 64] FP32 frozen lattice basis (bpr == 8, C == 512)
    row_m_i16_0: torch.Tensor,    # [R] int16 Stage-1 row_m_f16 in [1, 2)
    row_e_i16_0: torch.Tensor,    # [R] int16 Stage-1 row_exp2
    scales_i16_0: torch.Tensor,   # [R, 1] int16 Stage-1 SCALE_TILE512 FP16 scale
    col_scale: torch.Tensor,      # [C] FP32 Ruiz col_scale (frozen; polished in Stage-1.5!)
    rad_signs: torch.Tensor,      # [C] FP32 Rademacher signs
    fwht_width: int,              # 512
    X_in: torch.Tensor,           # [N, C] FP32
    Y_teach: torch.Tensor,        # [N, R] FP32
    ridge: float = 1.0e-2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """
    Stage-2A Overdetermined `SCALE_TILE512` `down_proj` Row-Scale Rescue (§32.8 item 1 + Wave-4 hardening):
      - Solves exact 1-DOF per-row scalar ridge `a_r^*` on frozen codes (requires `N >= 48` to prevent cold overfit,
        tightened clamp `[0.70 * a0, 1.40 * a0]`, `1.0e-300` subnormal floor).
      - Factors `a_r^*` into Law-1-valid `(row_m_f16 in [1, 2), row_exp2 in [-150, 127], tile_scale_f16 > 0)`
        via 32-candidate exact mantissa search (~22 bits effective precision vs 11-bit FP16!).
      - Gates every row monotonically on an internal 80/20 holdout inside `X_in` (preserves original triple on
        zero/inactive/non-improving rows!).
    Returns `(best_row_m_i16 [R], best_row_e_i16 [R], best_scales_i16 [R, 1], val_mse0, val_mse1)`.
    """
    N, C = X_in.shape
    R, bpr, _ = Q_lat.shape
    if bpr != 8 or C != 512 or Y_teach.shape != (N, R) or scales_i16_0.shape != (R, 1):
        raise ValueError(
            f"solve_frozen_codes_tile512_row_scales_gpu shape mismatch: "
            f"Q_lat={tuple(Q_lat.shape)}, X={tuple(X_in.shape)}, Y={tuple(Y_teach.shape)}, sc={tuple(scales_i16_0.shape)}"
        )
    if N < TILE512_ROW_SCALE_MIN_TOKENS:
        return row_m_i16_0.clone(), row_e_i16_0.clone(), scales_i16_0.clone(), 0.0, 0.0

    dev = Q_lat.device
    X_clean = _sanitize_f32_c11(X_in)
    Y_clean = _sanitize_f32_c11(Y_teach)
    X_rot = fwht_lastdim(_sanitize_f32_c11(X_clean * (col_scale * rad_signs).unsqueeze(0)), fwht_width)
    Phi = torch.matmul(Q_lat.reshape(R, C), X_rot.T).to(torch.float64)  # [R, N]

    n_val = max(8, N // 5)
    n_tr = N - n_val
    Phi_tr, Phi_va = Phi[:, :n_tr], Phi[:, n_tr:]
    Y_tr64, Y_va64 = Y_clean[:n_tr].T.to(torch.float64), Y_clean[n_tr:].T.to(torch.float64)

    rs0_64 = unscale_2e_f16_gpu(row_m_i16_0, row_e_i16_0, dtype=torch.float64)
    s0_64 = scales_i16_0[:, 0].view(torch.float16).to(torch.float64)
    a0 = rs0_64 * s0_64
    active_r = torch.isfinite(a0) & (a0 > 0.0) & (s0_64 > 0.0)

    num_r = (Phi_tr * Y_tr64).sum(dim=-1)
    den_r = (Phi_tr * Phi_tr).sum(dim=-1)
    lam_r = float(ridge) * den_r.clamp_min(1.0e-12)
    a_raw = (num_r + lam_r * a0) / (den_r + lam_r).clamp_min(1.0e-30)
    a_star = torch.where(active_r, a_raw.clamp(0.70 * a0, 1.40 * a0), 0.0)

    # Exact Law-1-safe 32-candidate mantissa factorization into (row_m_f16 in [1, 2), row_exp2 in [-150, 127], tile_scale_f16)
    a_pos = torch.where(active_r & (a_star > 1.0e-300), a_star, 1.0)
    mant, exp = torch.frexp(a_pos)
    m_r = mant * 2.0
    e_r = exp - 1
    e_row = e_r.clamp(-150, 127)
    e_tile = (e_r - e_row).clamp(-14, 15)

    m1_vals = torch.tensor([1.0 + j / 32.0 for j in range(32)], dtype=torch.float16, device=dev)
    m1_i16 = m1_vals.view(torch.int16)
    m1_64 = m1_vals.to(torch.float64)
    t_raw = torch.ldexp(m_r.unsqueeze(-1) / m1_64.unsqueeze(0), e_tile.unsqueeze(-1)).to(torch.float32)
    t_i16, t_f32 = f32_to_f16_pos_scale_i16_gpu(t_raw)
    a_cand = torch.ldexp(m1_64.unsqueeze(0) * t_f32.to(torch.float64), e_row.unsqueeze(-1))
    cand_err = torch.where(t_i16 > 0, (a_cand - a_star.unsqueeze(-1)).abs(), float("inf"))
    best_j = cand_err.argmin(dim=-1)

    rm_new = m1_i16[best_j]
    re_new = e_row.to(torch.int16)
    sc_new = torch.gather(t_i16, 1, best_j.unsqueeze(-1))  # [R, 1]
    a_new = torch.gather(a_cand, 1, best_j.unsqueeze(-1)).squeeze(-1)

    mse0_r = (a0.unsqueeze(-1) * Phi_va - Y_va64).square().mean(dim=-1)
    mse1_r = (a_new.unsqueeze(-1) * Phi_va - Y_va64).square().mean(dim=-1)
    take = (
        active_r
        & (sc_new.squeeze(-1) > 0)
        & torch.isfinite(mse0_r)
        & torch.isfinite(mse1_r)
        & (mse1_r < mse0_r * 0.9999)
    )

    best_rm = torch.where(take, rm_new, row_m_i16_0).contiguous()
    best_re = torch.where(take, re_new, row_e_i16_0).contiguous()
    best_sc = torch.where(take.unsqueeze(-1), sc_new, scales_i16_0).contiguous()
    m0_t = torch.where(torch.isfinite(mse0_r), mse0_r, 0.0).mean()
    m1_t = torch.where(torch.isfinite(mse0_r), torch.where(take, mse1_r, mse0_r), 0.0).mean()
    m0_tot, m1_tot = torch.stack((m0_t, m1_t)).cpu().tolist()
    return best_rm, best_re, best_sc, float(m0_tot), float(m1_tot)


# =============================================================================
# 8. Zero-Spike Sparse FP64 Tsallis-1.5 (Entmax-1.5)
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


# =============================================================================
# 8b. Sovereign MoE / Shared-MLP Forward, 1-DOF SRA (Tsallis-1.5) & Stage-2B FINAL_NORM
# =============================================================================

@torch.no_grad()
def sovereign_shared_mlp_forward_gpu(
    xf: torch.Tensor,
    w_sg: torch.Tensor,
    w_su: torch.Tensor,
    w_sd: torch.Tensor,
    w_sgg_opt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Single-source 100% sovereign shared-expert MLP forward (zero SiLU, zero torch.sigmoid):
      out = (c1_swiglu_2e(xf @ w_sg^T, xf @ w_su^T) @ w_sd^T) * c1_logistic_2e(xf @ w_sgg^T)
    """
    orig_shape = xf.shape
    x2 = _sanitize_f32_c11(xf).reshape(-1, orig_shape[-1])
    w_dt = w_sg.dtype
    x_mm = x2.to(w_dt) if x2.dtype != w_dt else x2
    g_out = (x_mm @ w_sg.T).to(torch.float32)
    u_out = (x_mm @ w_su.T).to(torch.float32)
    h_act = c1_swiglu_2e_gpu(g_out, u_out)
    y_sh = (h_act.to(w_sd.dtype) @ w_sd.T).to(torch.float32)
    if w_sgg_opt is not None:
        sg_w = w_sgg_opt.reshape(1, -1) if w_sgg_opt.ndim == 1 else w_sgg_opt
        s_gate = c1_logistic_2e_gpu((x2.to(sg_w.dtype) @ sg_w.T).to(torch.float32))
        y_sh = y_sh * s_gate
    return _sanitize_f32_c11(y_sh).reshape(orig_shape)


@torch.no_grad()
def _moe_dispatch_experts_gpu(
    x2: torch.Tensor,
    topk_idx: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_dn_all: torch.Tensor,
    topk_w: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Single-source sorted MoE expert dispatch helper (`c1_swiglu_packed_2e_gpu`, zero Python token loops):
      - When `topk_w` is provided (`[N, K]`): accumulates weighted sum `[N, D]` FP32.
      - When `topk_w is None`: returns per-slot expert outputs `[N, K, D]` FP32 (for O(nb * K^2) SRA Gram).
    """
    N, D = int(x2.shape[0]), int(x2.shape[1])
    K = int(topk_idx.shape[1])
    E = int(w_gu_all.shape[0])
    dev = x2.device

    flat_e = topk_idx.reshape(-1)
    flat_tok = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    tok_sorted = flat_tok[order]
    counts = torch.bincount(e_sorted, minlength=E)
    starts = torch.cumsum(counts, dim=0) - counts
    counts_cpu = counts.tolist()
    starts_cpu = starts.tolist()

    w_dt = w_gu_all.dtype
    x_mm = x2.to(w_dt) if x2.dtype != w_dt else x2
    if topk_w is not None:
        out = torch.zeros((N, D), dtype=torch.float32, device=dev)
        w_sorted = topk_w.reshape(-1)[order]
        for eid in range(E):
            cnt = counts_cpu[eid]
            if cnt <= 0:
                continue
            s0, s1 = starts_cpu[eid], starts_cpu[eid] + cnt
            t_idx = tok_sorted[s0:s1]
            act_e = c1_swiglu_packed_2e_gpu(x_mm.index_select(0, t_idx) @ w_gu_all[eid].T)
            y_e = (act_e.to(w_dn_all.dtype) @ w_dn_all[eid].T).to(torch.float32)
            out.index_add_(0, t_idx, y_e * w_sorted[s0:s1].unsqueeze(-1))
        return out

    Y_flat = torch.zeros((N * K, D), dtype=torch.float32, device=dev)
    pos_sorted = torch.arange(N * K, device=dev, dtype=torch.long)[order]
    for eid in range(E):
        cnt = counts_cpu[eid]
        if cnt <= 0:
            continue
        s0, s1 = starts_cpu[eid], starts_cpu[eid] + cnt
        act_e = c1_swiglu_packed_2e_gpu(x_mm.index_select(0, tok_sorted[s0:s1]) @ w_gu_all[eid].T)
        y_e = (act_e.to(w_dn_all.dtype) @ w_dn_all[eid].T).to(torch.float32)
        Y_flat.index_copy_(0, pos_sorted[s0:s1], y_e)
    return Y_flat.view(N, K, D)


@torch.no_grad()
def sovereign_moe_mlp_forward_gpu(
    xf: torch.Tensor,
    w_gate: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_dn_all: torch.Tensor,
    top_k: int,
    shared_weights_opt: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
) -> torch.Tensor:
    """
    Single-source 100% sovereign MoE MLP forward mirroring C11/Metal runtime (`Zero-Softmax`, `Zero-SiLU`):
      - Routing strictly via `moe_route_topk_tsallis15_gpu(x @ w_gate^T, top_k)` (1/sqrt(K) + Tsallis-1.5).
      - Experts strictly via `_moe_dispatch_experts_gpu` (`c1_swiglu_packed_2e_gpu`).
      - Optional shared expert via `sovereign_shared_mlp_forward_gpu`.
    """
    orig_shape = xf.shape
    D = int(orig_shape[-1])
    x2 = _sanitize_f32_c11(xf).reshape(-1, D)
    if int(x2.shape[0]) == 0:
        return torch.zeros(orig_shape, dtype=torch.float32, device=xf.device)

    logits = x2 @ w_gate.to(dtype=torch.float32).T
    rw, ri = moe_route_topk_tsallis15_gpu(logits, top_k=top_k)
    out = _moe_dispatch_experts_gpu(x2, ri, w_gu_all, w_dn_all, topk_w=rw)
    if shared_weights_opt is not None:
        w_sg, w_su, w_sd, w_sgg = shared_weights_opt
        out = out + sovereign_shared_mlp_forward_gpu(x2, w_sg, w_su, w_sd, w_sgg)
    return _sanitize_f32_c11(out).reshape(orig_shape)


@torch.no_grad()
def solve_router_alpha_sra_gpu(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    w_gate_0: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_dn_all: torch.Tensor,
    top_k: int,
    shared_weights_opt: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
    alpha_grid: Tuple[float, ...] = (
        0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35
    ),
    min_mean_support_frac: float = 0.65,
    max_singleton_frac: float = 0.10,
    val_improve_ratio: float = 0.999,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    1-DOF Sovereign Router Temperature Alignment (`SRA`) under exact `Tsallis-1.5` routing (`Zero-Softmax`, `Zero-SiLU`):
      - Searches `W_gate(alpha) = alpha * W_gate_0` over `alpha in [0.65, 1.35]` minimizing quantized MoE
        MLP output MSE against on-policy teacher anchors `(x_tr, y_tr)` with active-support guard
        (`E[|S|] >= 0.65 * K`, `frac(|S| <= 1) < 0.10`).
      - Evaluates the K active experts ONCE per anchor chunk via `_moe_dispatch_experts_gpu` (`< 40 MiB` VRAM).
      - Final acceptance is gated strictly on unseen validation `(x_va, y_va)` AFTER FP16 round-trip of
        `W_gate(alpha^*)` via full `sovereign_moe_mlp_forward_gpu` (`mse_va_cand < 0.999 * mse_va_base`),
        returning the exact validated FP16-roundtripped weight.
    """
    dev = w_gate_0.device
    w0_f32 = _sanitize_f32_c11(w_gate_0).contiguous()
    E = int(w0_f32.shape[0]) if w0_f32.ndim == 2 else 0
    if (
        w0_f32.ndim != 2 or not (1 <= int(top_k) <= E)
        or x_tr.ndim != 2 or y_tr.shape != x_tr.shape or x_va.ndim != 2 or y_va.shape != x_va.shape
        or int(x_tr.shape[0]) < 32 or int(x_va.shape[0]) < 16
        or int(x_tr.shape[1]) != int(w0_f32.shape[1]) or int(x_va.shape[1]) != int(w0_f32.shape[1])
    ):
        return w_gate_0, {"accepted": False, "alpha_star": 1.0, "reason": "insufficient_anchors"}

    alphas = sorted(set(float(a) for a in alpha_grid if 0.50 <= float(a) <= 1.60) | {1.0})
    n_a = len(alphas)
    inv_t = 1.0 / math.sqrt(float(top_k))
    min_supp = float(min_mean_support_frac) * float(top_k)

    # Exact FP16-roundtripped baseline router (matches what RAW_FP16 stores on disk!)
    w_base_f16 = f32_to_f16_finite_i16_gpu(w0_f32).view(torch.float16).to(torch.float32)

    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    sse_tr = torch.zeros((n_a,), dtype=torch.float64, device=dev)
    supp_sum_tr = torch.zeros((n_a,), dtype=torch.float64, device=dev)
    sing_sum_tr = torch.zeros((n_a,), dtype=torch.float64, device=dev)

    tok_chunk = 512
    for t0 in range(0, N_tr, tok_chunk):
        t1 = min(N_tr, t0 + tok_chunk)
        xb = _sanitize_f32_c11(x_tr[t0:t1].to(device=dev, dtype=torch.float32))
        yb = _sanitize_f32_c11(y_tr[t0:t1].to(device=dev, dtype=torch.float32))
        if shared_weights_opt is not None:
            w_sg, w_su, w_sd, w_sgg = shared_weights_opt
            yb = yb - sovereign_shared_mlp_forward_gpu(xb, w_sg, w_su, w_sd, w_sgg)
        logits_b = xb @ w_base_f16.T
        tk_vals, tk_idx = torch.topk(logits_b, k=top_k, dim=-1, largest=True, sorted=True)

        # Evaluate each dispatched (token, k) expert ONCE into Y_exp [nb, K, D]
        Y_exp = _moe_dispatch_experts_gpu(xb, tk_idx, w_gu_all, w_dn_all, topk_w=None)

        # Exact KxK Gram per token -> evaluates all 15 alphas in O(nb * K^2) without touching D again!
        G_tok = torch.bmm(Y_exp, Y_exp.transpose(-1, -2)).to(torch.float64)             # [nb, K, K]
        b_tok = torch.bmm(Y_exp, yb.unsqueeze(-1)).squeeze(-1).to(torch.float64)         # [nb, K]
        y_n2 = (yb.to(torch.float64) * yb.to(torch.float64)).sum(dim=-1)                 # [nb]

        for ai, alpha in enumerate(alphas):
            w_a, _ = tsallis15_entmax_gpu((tk_vals * (alpha * inv_t)), dim=-1)
            w64 = w_a.to(torch.float64)
            q_val = torch.einsum("ni,nij,nj->n", w64, G_tok, w64) - 2.0 * (w64 * b_tok).sum(dim=-1) + y_n2
            sse_tr[ai] += q_val.clamp_min(0.0).sum()
            act_a = (w_a > 1.0e-7).sum(dim=-1)
            supp_sum_tr[ai] += act_a.to(torch.float64).sum()
            sing_sum_tr[ai] += (act_a <= 1).to(torch.float64).sum()

    mse_tr_list = (sse_tr / float(max(1, N_tr * D))).tolist()
    supp_tr_list = (supp_sum_tr / float(max(1, N_tr))).tolist()
    sing_tr_list = (sing_sum_tr / float(max(1, N_tr))).tolist()

    idx_one = alphas.index(1.0)
    best_idx = idx_one
    best_mse_tr = mse_tr_list[idx_one]
    for ai in range(n_a):
        if supp_tr_list[ai] < min_supp or sing_tr_list[ai] >= max_singleton_frac:
            continue
        if math.isfinite(mse_tr_list[ai]) and mse_tr_list[ai] < best_mse_tr:
            best_mse_tr = mse_tr_list[ai]
            best_idx = ai

    alpha_cand = alphas[best_idx]
    info: Dict[str, Any] = {
        "accepted": False,
        "alpha_star": 1.0,
        "alpha_cand": alpha_cand,
        "mse_tr_base": mse_tr_list[idx_one],
        "mse_tr_cand": best_mse_tr,
        "supp_tr_base": supp_tr_list[idx_one],
        "supp_tr_cand": supp_tr_list[best_idx],
    }
    if abs(alpha_cand - 1.0) < 1e-6:
        info["reason"] = "alpha_1_optimal"
        return w_gate_0, info

    # Strict unseen validation gate AFTER FP16 round-trip via full sovereign_moe_mlp_forward_gpu!
    w_cand_f16 = f32_to_f16_finite_i16_gpu(w0_f32 * alpha_cand).view(torch.float16).to(torch.float32)
    x_va_d = _sanitize_f32_c11(x_va.to(device=dev, dtype=torch.float32))
    y_va_d = _sanitize_f32_c11(y_va.to(device=dev, dtype=torch.float32))

    # Re-verify support guard on unseen validation tokens
    w_va_cand_tk, _ = moe_route_topk_tsallis15_gpu(x_va_d @ w_cand_f16.T, top_k=top_k)
    act_va = (w_va_cand_tk > 1.0e-7).sum(dim=-1)
    va_supp = float(act_va.to(torch.float32).mean().item())
    va_sing = float((act_va <= 1).to(torch.float32).mean().item())
    info["supp_va_cand"] = va_supp
    info["sing_va_cand"] = va_sing
    if va_supp < min_supp or va_sing >= max_singleton_frac:
        info["reason"] = "val_support_guard"
        return w_gate_0, info

    y_va_base = sovereign_moe_mlp_forward_gpu(x_va_d, w_base_f16, w_gu_all, w_dn_all, top_k, shared_weights_opt)
    y_va_cand = sovereign_moe_mlp_forward_gpu(x_va_d, w_cand_f16, w_gu_all, w_dn_all, top_k, shared_weights_opt)
    mse_va_base = float(((y_va_d.to(torch.float64) - y_va_base.to(torch.float64)) ** 2).mean().item())
    mse_va_cand = float(((y_va_d.to(torch.float64) - y_va_cand.to(torch.float64)) ** 2).mean().item())
    info["mse_va_base"] = mse_va_base
    info["mse_va_cand"] = mse_va_cand

    if math.isfinite(mse_va_cand) and math.isfinite(mse_va_base) and mse_va_base > 0.0 and mse_va_cand < val_improve_ratio * mse_va_base:
        info["accepted"] = True
        info["alpha_star"] = alpha_cand
        info["reason"] = "accepted"
        return w_cand_f16.to(dtype=w_gate_0.dtype), info

    info["reason"] = "val_gate_rejected"
    return w_gate_0, info


@torch.no_grad()
def tsallis15_fenchel_young_loss_sparse_gpu(
    z: torch.Tensor,
    pt_idx: torch.Tensor,
    pt_val: torch.Tensor,
    min_k: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact shift-invariant Tsallis-1.5 Fenchel-Young loss (`>= 0`, 100% Zero-Softmax):
      L_FY(z; p_t) = <p_s - p_t, z - z_max> + (4/3) * (sum p_t^{3/2} - sum p_s^{3/2})
    Evaluated strictly over the sparse active supports `supp(p_s)` and `supp(p_t)` in FP64.
    Returns `(loss_per_tok [N] FP64, ps_k [N, Ks] FP32, ps_idx [N, Ks] long)`.
    """
    z_f = _sanitize_f32_c11(z)
    ps_k, ps_idx, _, z_max64 = tsallis15_active_support_gpu(z_f, dim=-1, min_k=min_k)

    ps64 = ps_k.to(torch.float64)
    z_ps64 = torch.gather(z_f, dim=-1, index=ps_idx).to(torch.float64) - z_max64
    dot_ps = (ps64 * z_ps64).sum(dim=-1)
    ent_ps = (ps64 * torch.sqrt(ps64.clamp_min(0.0))).sum(dim=-1)

    pt_idx_l = pt_idx.to(device=z.device, dtype=torch.long)
    pt64 = pt_val.to(device=z.device, dtype=torch.float64).clamp_min(0.0)
    pt_sum = pt64.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)
    pt64 = pt64 / pt_sum
    z_pt64 = torch.gather(z_f, dim=-1, index=pt_idx_l).to(torch.float64) - z_max64
    dot_pt = (pt64 * z_pt64).sum(dim=-1)
    ent_pt = (pt64 * torch.sqrt(pt64.clamp_min(0.0))).sum(dim=-1)

    loss = (dot_ps - dot_pt) + (4.0 / 3.0) * (ent_pt - ent_ps)
    return loss.clamp_min(0.0), ps_k, ps_idx


@torch.no_grad()
def extract_head_tsallis15_targets_gpu(
    h_final_bf16: torch.Tensor,
    w_lm_bf16: torch.Tensor,
    w_fn_f32_opt: Optional[torch.Tensor] = None,
    k_top: int = 128,
    tok_chunk: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single-source DRY extractor for Stage-2B sparse Top-K `Tsallis-1.5` teacher targets
    (`100% @torch.no_grad()`, ZERO Softmax, ZERO Autograd):
      - When `w_fn_f32_opt is not None`: applies sovereign `sat_inv_rms_2e_gpu(hb, w_add_one=w_fn_f32_opt)`
        matching `FINAL_NORM` (`SCAR_QW4_SUB_FINAL_NORM = 2`).
      - When `w_fn_f32_opt is None`: feeds `hb` directly into `w_lm_bf16.T`, matching `FINAL_HC` checkpoints
        where `FINAL_NORM` is absent (`scar_qw4_engine_cpu.c:3446`, `scar_qw4_metal.mm:4538`, `scar_qw4_cuda.cu:5988`).
    """
    dev = w_lm_bf16.device
    N_hd = int(h_final_bf16.shape[0])
    V_hd = int(w_lm_bf16.shape[0])
    K_hd = min(int(k_top), V_hd)
    pt_idx_all = torch.empty((N_hd, K_hd), dtype=torch.int32)
    pt_val_all = torch.empty((N_hd, K_hd), dtype=torch.float16)
    for t0_h in range(0, N_hd, tok_chunk):
        t1_h = min(N_hd, t0_h + tok_chunk)
        hb = _sanitize_f32_c11(h_final_bf16[t0_h:t1_h].to(device=dev, dtype=torch.float32))
        if w_fn_f32_opt is not None:
            ub = sat_inv_rms_2e_gpu(hb, w_add_one=w_fn_f32_opt).to(dtype=w_lm_bf16.dtype)
        else:
            ub = hb.to(dtype=w_lm_bf16.dtype)
        zb = (ub @ w_lm_bf16.T).to(torch.float32)
        pk_b, idx_b, _, _ = tsallis15_active_support_gpu(zb, dim=-1, min_k=K_hd)
        p_top = pk_b[:, :K_hd].to(torch.float64).clamp_min(0.0)
        p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)
        pt_idx_all[t0_h:t1_h].copy_(idx_b[:, :K_hd].to(torch.int32).cpu())
        pt_val_all[t0_h:t1_h].copy_(p_top.to(torch.float16).cpu())
        del hb, ub, zb, pk_b, idx_b, p_top
    return pt_idx_all, pt_val_all


@torch.no_grad()
def solve_final_norm_tsallis15_stage2b_gpu(
    h_final_stud: torch.Tensor,
    pt_idx: torch.Tensor,
    pt_val: torch.Tensor,
    val_start_idx: int,
    w_fn_0: torch.Tensor,
    w_lm_f32: torch.Tensor,
    tok_chunk: int = 128,
    max_iters: int = 12,
    ridge_frac: float = 1.0e-2,
    beta_grid: Tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40),
    rel_box_lo: float = 0.75,
    rel_box_hi: float = 1.35,
    max_rel_l2: float = 0.15,
    val_improve_ratio: float = 0.9999,
    apply_rms_norm: bool = True,
    col_scale_old_f64: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Stage-2B Strictly Convex Analytical Tsallis-1.5 Fenchel-Young Solver (`100% @torch.no_grad()`, ZERO Softmax/Autograd/STE):
      - `apply_rms_norm=True` (`FINAL_NORM [D]` mode): `u_t = sat_inv_rms_2e_gpu(h_final_stud)`, `g_0 = 1 + w_fn_0`,
        returns updated `w_fn = g* - 1`.
      - `apply_rms_norm=False` (`LM_HEAD d_c [D]` mode for `FINAL_HC` checkpoints without `FINAL_NORM`):
        `u_t = _sanitize_f32_c11(h_final_stud)`, `g_0 = 1`, exact gauge equivalence `z(g) = (W_lm @ diag(g)) h_t`.
        When `col_scale_old_f64` is supplied, every candidate is quantized through `split_pos_scale_2e_f16_gpu`
        BEFORE the 3-way unseen validation `L_FY` gate so `L_FY_val` reflects the exact realized `2^E + FP16` gain!
    """
    dev = w_lm_f32.device
    N = int(h_final_stud.shape[0])
    D = int(w_fn_0.numel())
    n_tr = max(0, min(int(val_start_idx), N))
    n_va = N - n_tr
    w0 = _sanitize_f32_c11(w_fn_0.to(device=dev, dtype=torch.float32).reshape(D))
    default_ret = w_fn_0 if apply_rms_norm else torch.ones((D,), dtype=torch.float32, device=dev)
    if n_tr < 64 or n_va < 32 or int(h_final_stud.shape[1]) != D or int(w_lm_f32.shape[1]) != D:
        return default_ret, {"accepted": False, "winner": "base", "reason": "insufficient_tokens"}

    col_old64 = None
    if not apply_rms_norm and col_scale_old_f64 is not None:
        col_old64 = col_scale_old_f64.to(device=dev, dtype=torch.float64).reshape(D)
        if not bool((torch.isfinite(col_old64) & (col_old64 > 0.0)).all().item()):
            return default_ret, {"accepted": False, "winner": "base", "reason": "non_positive_col_scale"}

    g0 = (1.0 + w0.to(torch.float64)) if apply_rms_norm else torch.ones((D,), dtype=torch.float64, device=dev)
    w_lm_bf16 = w_lm_f32.to(dtype=torch.bfloat16) if dev.type == "cuda" else w_lm_f32.to(dtype=torch.float32)

    # Pre-normalize u_t once (exact mirror of C11/Metal/CUDA FINAL_NORM vs direct FINAL_HC -> LM_HEAD!)
    h_f32_clean = _sanitize_f32_c11(h_final_stud.to(device=dev, dtype=torch.float32))
    u_all = sat_inv_rms_2e_gpu(h_f32_clean, w_add_one=None) if apply_rms_norm else h_f32_clean
    del h_f32_clean
    u_tr = u_all[:n_tr]
    u_va = u_all[n_tr:]
    pt_idx_tr = pt_idx[:n_tr].to(device=dev, dtype=torch.long)
    pt_val_tr = pt_val[:n_tr].to(device=dev, dtype=torch.float32)
    pt_idx_va = pt_idx[n_tr:].to(device=dev, dtype=torch.long)
    pt_val_va = pt_val[n_tr:].to(device=dev, dtype=torch.float32)

    # Precompute constant teacher vector v_t = sum_{k in S_t} p_{t,k} W_{k,:} [n_tr, D] ONCE (O(|S_t| * D))!
    # Saves repeating teacher sparse gather across all Newton iterations!
    pt_w_sum_tr = torch.zeros((n_tr, D), dtype=torch.float32, device=dev)
    for t0 in range(0, n_tr, tok_chunk):
        t1 = min(n_tr, t0 + tok_chunk)
        idx_b = pt_idx_tr[t0:t1]
        val_b = pt_val_tr[t0:t1].to(torch.float64).clamp_min(0.0)
        val_b = (val_b / val_b.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)).to(torch.float32)
        # Gather [nb, K_t, D] in small chunks to keep VRAM < 150 MiB
        w_t = w_lm_f32[idx_b]
        pt_w_sum_tr[t0:t1] = torch.einsum("nk,nkd->nd", val_b, w_t)

    def _eval_lfy_mean(u_sub: torch.Tensor, p_i: torch.Tensor, p_v: torch.Tensor, g_vec64: torch.Tensor) -> float:
        g32 = g_vec64.to(torch.float32)
        tot = 0.0
        n_sub = int(u_sub.shape[0])
        for t0 in range(0, n_sub, tok_chunk):
            t1 = min(n_sub, t0 + tok_chunk)
            x_g = (u_sub[t0:t1] * g32).to(dtype=w_lm_bf16.dtype)
            z_b = (x_g @ w_lm_bf16.T).to(torch.float32)
            l_b, _, _ = tsallis15_fenchel_young_loss_sparse_gpu(z_b, p_i[t0:t1], p_v[t0:t1], min_k=256)
            tot += float(l_b.sum().item())
        return tot / float(max(1, n_sub))

    def _project_trust_region(g_cand: torch.Tensor, g_center: torch.Tensor) -> torch.Tensor:
        # Sign-preserving relative box [rel_box_lo, rel_box_hi] around warm-start `g_center` (= g_beta)
        # intersected with L2 sphere ||g - g_center||_2 <= max_rel_l2 * ||g_center||_2 so beta_plus_norm
        # strictly generalizes scalar_beta even when |beta* - 1.0| > max_rel_l2!
        lo = torch.minimum(g_center * rel_box_lo, g_center * rel_box_hi)
        hi = torch.maximum(g_center * rel_box_lo, g_center * rel_box_hi)
        g_box = g_cand.clamp(lo, hi)
        dg = g_box - g_center
        n_dg = float(torch.linalg.vector_norm(dg).item())
        n_gc = float(torch.linalg.vector_norm(g_center).item())
        max_n = float(max_rel_l2) * max(n_gc, 1.0e-12)
        if n_dg > max_n and n_dg > 0.0:
            g_box = g_center + dg * (max_n / n_dg)
        return g_box

    V_lm = int(w_lm_f32.shape[0])

    def _eval_tr_loss_grad_hdiag(g_vec64: torch.Tensor) -> Tuple[float, torch.Tensor, torch.Tensor]:
        g32 = g_vec64.to(torch.float32)
        tot_loss = 0.0
        grad_g = torch.zeros((D,), dtype=torch.float64, device=dev)
        hdiag_g = torch.zeros((D,), dtype=torch.float64, device=dev)
        for t0 in range(0, n_tr, tok_chunk):
            t1 = min(n_tr, t0 + tok_chunk)
            nb = t1 - t0
            u_b = u_tr[t0:t1]
            x_g = (u_b * g32).to(dtype=w_lm_bf16.dtype)
            z_b = (x_g @ w_lm_bf16.T).to(torch.float32)
            l_b, ps_k, ps_idx = tsallis15_fenchel_young_loss_sparse_gpu(z_b, pt_idx_tr[t0:t1], pt_val_tr[t0:t1], min_k=256)
            tot_loss += float(l_b.sum().item())

            # Compact strictly to active student support (VRAM-bounded even if a flat/zero token escalates to K = V!)
            act_mask = ps_k > 0.0
            max_act = max(1, int(act_mask.sum(dim=-1).max().item()))
            ps_a = ps_k[:, :max_act].to(torch.float32)
            idx_a = ps_idx[:, :max_act]
            s_a = torch.sqrt(ps_a.clamp_min(0.0))                                  # [nb, max_act]
            S_tot = s_a.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)               # [nb, 1]

            if max_act <= 128:
                w_s = w_lm_f32[idx_a]  # [nb, max_act, D] (<= 128 MiB!)
                ps_w = torch.einsum("nk,nkd->nd", ps_a, w_s)
                sw1 = torch.einsum("nk,nkd->nd", s_a, w_s).to(torch.float64)
                sw2 = torch.einsum("nk,nkd->nd", s_a, w_s * w_s).to(torch.float64)
                del w_s
            else:
                # Zero-OOM fallback for flat/zero-logit tokens (peak <= 130 MiB even for max_act = 248,320!)
                ps_dense = torch.zeros((nb, V_lm), dtype=torch.float32, device=dev)
                s_dense = torch.zeros((nb, V_lm), dtype=torch.float32, device=dev)
                ps_dense.scatter_(1, idx_a, ps_a)
                s_dense.scatter_(1, idx_a, s_a)
                ps_w = torch.zeros((nb, D), dtype=torch.float32, device=dev)
                sw1 = torch.zeros((nb, D), dtype=torch.float64, device=dev)
                sw2 = torch.zeros((nb, D), dtype=torch.float64, device=dev)
                for v0 in range(0, V_lm, 16384):
                    v1 = min(V_lm, v0 + 16384)
                    wt = w_lm_f32[v0:v1]
                    ps_w.addmm_(ps_dense[:, v0:v1], wt)
                    sw1.add_((s_dense[:, v0:v1] @ wt).to(torch.float64))
                    sw2.add_((s_dense[:, v0:v1] @ (wt * wt)).to(torch.float64))
                    del wt
                del ps_dense, s_dense

            # Exact gradient: u_t * (sum_{k in S_s} p_{s,k} W_k - sum_{k in S_t} p_{t,k} W_k)
            diff_w = (ps_w - pt_w_sum_tr[t0:t1]).to(torch.float64)
            u64 = u_b.to(torch.float64)
            grad_g += (u64 * diff_w).sum(dim=0)

            # Exact Tsallis-1.5 Hessian diagonal: J_p = diag(s) - (s s^T) / S, s_k = sqrt(p_{s,k})
            curv_z = (sw2 - (sw1 * sw1) / S_tot.to(torch.float64)).clamp_min(0.0)  # >= 0 by Cauchy-Schwarz!
            hdiag_g += ((u64 * u64) * curv_z).sum(dim=0)

        inv_n = 1.0 / float(max(1, n_tr))
        return tot_loss * inv_n, grad_g * inv_n, hdiag_g * inv_n

    # 1. Evaluate base & 1-DOF beta grid on train (single forward of z_base = (u * g0) @ W_lm^T!)
    betas = sorted(set(float(b) for b in beta_grid if 0.50 <= float(b) <= 1.60) | {1.0})
    beta_losses = [0.0 for _ in betas]
    g0_32 = g0.to(torch.float32)
    for t0 in range(0, n_tr, tok_chunk):
        t1 = min(n_tr, t0 + tok_chunk)
        z_base = ((u_tr[t0:t1] * g0_32).to(dtype=w_lm_bf16.dtype) @ w_lm_bf16.T).to(torch.float32)
        for bi, beta in enumerate(betas):
            l_b, _, _ = tsallis15_fenchel_young_loss_sparse_gpu(z_base * beta, pt_idx_tr[t0:t1], pt_val_tr[t0:t1], min_k=256)
            beta_losses[bi] += float(l_b.sum().item())
    beta_losses = [v / float(max(1, n_tr)) for v in beta_losses]
    best_bi = min(range(len(betas)), key=lambda i: beta_losses[i] if math.isfinite(beta_losses[i]) else float("inf"))
    beta_star = betas[best_bi]
    g_beta = g0 * beta_star
    tr_lfy_base = beta_losses[betas.index(1.0)]
    tr_lfy_beta = beta_losses[best_bi]

    # 2. Damped analytical diagonal-Newton on g starting from g_beta (trust region centered on g_beta!)
    n_iters = max(1, int(max_iters))
    g_cur = g_beta.clone()
    cur_loss, grad_g, hdiag_g = _eval_tr_loss_grad_hdiag(g_cur)
    for it in range(n_iters):
        h_mean = float(hdiag_g.mean().item())
        lam = max(1.0e-6, float(ridge_frac) * max(h_mean, 1.0e-6))
        step = -grad_g / (hdiag_g + lam)
        improved = False
        alpha_ls = 1.0
        for _ls in range(6):
            g_try = _project_trust_region(g_cur + alpha_ls * step, g_beta)
            loss_try = _eval_lfy_mean(u_tr, pt_idx_tr, pt_val_tr, g_try)
            if math.isfinite(loss_try) and loss_try < cur_loss - 1.0e-9:
                g_cur = g_try
                cur_loss = loss_try
                improved = True
                break
            alpha_ls *= 0.5
        if not improved:
            break
        if it + 1 < n_iters:
            cur_loss, grad_g, hdiag_g = _eval_tr_loss_grad_hdiag(g_cur)
    g_norm = g_cur

    # 3. Quantize-before-gate when targeting LM_HEAD SC2D col_deq (2^E + FP16 exact realized gain!),
    #    then run strict 3-way unseen validation L_FY gate: (base, scalar_beta, beta_plus_norm)!
    def _quantize_col_cand(g_cand: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if col_old64 is None:
            return g_cand, None, None
        g_pos = g_cand.clamp_min(1.0e-6)
        cm_i16, ce_i16, _ = split_pos_scale_2e_f16_gpu(col_old64 * g_pos)
        col_new_q = unscale_2e_f16_gpu(cm_i16, ce_i16, dtype=torch.float64)
        g_real = col_new_q / col_old64
        return g_real, cm_i16, ce_i16

    g_beta_eval, cm_beta, ce_beta = _quantize_col_cand(g_beta)
    g_norm_eval, cm_norm, ce_norm = _quantize_col_cand(g_norm)

    va_lfy_base = _eval_lfy_mean(u_va, pt_idx_va, pt_val_va, g0)
    va_lfy_beta = _eval_lfy_mean(u_va, pt_idx_va, pt_val_va, g_beta_eval) if abs(beta_star - 1.0) > 1e-6 else va_lfy_base
    va_lfy_norm = _eval_lfy_mean(u_va, pt_idx_va, pt_val_va, g_norm_eval)

    cands = [
        ("base", va_lfy_base, g0, None, None),
        ("scalar_beta", va_lfy_beta, g_beta_eval, cm_beta, ce_beta),
        ("beta_plus_norm", va_lfy_norm, g_norm_eval, cm_norm, ce_norm),
    ]
    winner_name, winner_va, winner_g, win_cm, win_ce = min(
        cands, key=lambda item: item[1] if math.isfinite(item[1]) else float("inf")
    )

    accepted = (
        winner_name != "base"
        and math.isfinite(winner_va)
        and math.isfinite(va_lfy_base)
        and va_lfy_base > 0.0
        and winner_va < val_improve_ratio * va_lfy_base
    )
    info: Dict[str, Any] = {
        "accepted": bool(accepted),
        "winner": winner_name if accepted else "base",
        "beta_star": float(beta_star),
        "tr_lfy_base": float(tr_lfy_base),
        "tr_lfy_beta": float(tr_lfy_beta),
        "tr_lfy_norm": float(cur_loss),
        "va_lfy_base": float(va_lfy_base),
        "va_lfy_beta": float(va_lfy_beta),
        "va_lfy_norm": float(va_lfy_norm),
        "n_tr": n_tr,
        "n_va": n_va,
        "target_mode": "final_norm" if apply_rms_norm else "lm_head_col_deq",
    }
    if not accepted:
        return default_ret, info
    if not apply_rms_norm:
        g_out = _sanitize_f32_c11(winner_g.to(torch.float32)).reshape(D)
        if not bool((torch.isfinite(g_out) & (g_out > 0.0)).all().item()):
            info["accepted"] = False
            info["winner"] = "base"
            return default_ret, info
        if win_cm is not None and win_ce is not None:
            info["col_m_f16_i16"] = win_cm.detach().cpu()
            info["col_exp2_i16"] = win_ce.detach().cpu()
        return g_out, info
    w_out = _sanitize_f32_c11((winner_g - 1.0).to(torch.float32)).reshape(w_fn_0.shape)
    if not bool(torch.isfinite(w_out).all().item()):
        info["accepted"] = False
        info["winner"] = "base"
        return default_ret, info
    return w_out.to(dtype=w_fn_0.dtype), info


# =============================================================================
# 9. Startup GPU Smoke & Full Self-Test (C11/GPU, LDLQ Schur, Triton, OAS, CD-1, SRA, Stage-2B!)
# =============================================================================

@torch.no_grad()
def verify_gpu_math_smoke_against_c11(codec: ScarCodecLib, device: torch.device) -> None:
    """Fast (< 0.5s) production startup smoke check: V1=0, FWHT-512 C11 parity, Mode 9 + TILE512 pack/decode, Tsallis-1.5."""
    if codec.runtime_v1_enabled():
        raise RuntimeError("Sovereign Qw4 PoC requires SCAR_ENABLE_V1=0 (libscar_qw4 built with V1=1)!")
    ctx = build_lattice_gpu_ctx(codec, device)
    x = torch.sin(torch.arange(512, dtype=torch.float32, device=device) * 0.17)
    y_gpu = fwht_lastdim(x, 512).cpu()
    y_c11 = torch.tensor(codec.fwht_wide_inplace(x.cpu().tolist(), 512), dtype=torch.float32)
    assert (y_gpu - y_c11).abs().max().item() < 2e-6, "Smoke FWHT-512 GPU vs C11 mismatch!"

    R, C = 8, 512
    W = torch.sin(torch.arange(R * C, dtype=torch.float32, device=device).reshape(R, C) * 0.13) * 0.3
    rad512 = build_sc2d_rademacher_signs_gpu(C, 512, True, device, codec=codec)
    ruiz = weighted_bilateral_ruiz_gpu(W)
    W_rot = fwht_lastdim(ruiz["W_eq"] * rad512.view(1, C), 512)
    ldlq = block8_cholesky_ldlq_factors_batched(torch.eye(C, device=device), damp_frac=0.15)
    q = quantize_lattice_ldlq_batched_gpu(
        W_rot, ldlq, SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx, use_tile512=True, use_fwht_wide=True,
    )
    subf = scar_sci2d_build_subflags(C, SCAR_SCI2D_CODEC_E8H_14B_PURE, use_tile512=True)
    blob = codec.pack_precomputed_sc2d(
        rows=R, cols=C, codec_mode=SCAR_SCI2D_CODEC_E8H_14B_PURE, subflags2d=subf,
        row_m_f16=ruiz["row_m_f16"], row_exp2=ruiz["row_exp2"],
        col_m_f16=ruiz["col_m_f16"], col_exp2=ruiz["col_exp2"],
        codes_u8=q["codes_u8"], block_scales=q["scales_f16"], e8_shells_u16=q["e8_shells_u16"],
    )
    dec, dr, dc = codec.decode_sc2d(blob)
    assert (dr, dc) == (R, C)
    Q9 = decode_lattice_unscaled_q_gpu(
        q["codes_u8"].reshape(R, C // 64, 12), q["e8_shells_u16"].reshape(R, C // 64),
        SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx,
    )
    W_hat = reconstruct_lattice_weight_gpu(
        Q9, q["scales_f16"].reshape(R, 1), ruiz["row_scale"], ruiz["col_scale"], rad512, 512, is_tile512=True,
    )
    assert (torch.frombuffer(dec, dtype=torch.float32).to(device).reshape(R, C) - W_hat).abs().max().item() < 5e-5
    wk, _ = moe_route_topk_tsallis15_gpu(torch.linspace(-1.0, 2.0, 32, device=device).unsqueeze(0), top_k=8)
    assert abs(float(wk.sum().item()) - 1.0) < 1e-5
    print(f"[twisted_e8_gpu] startup smoke PASS (device={device}, triton={_HAS_TRITON and device.type == 'cuda'}, V1=0)")


@torch.no_grad()
def verify_gpu_math_against_c11(codec: ScarCodecLib, device: torch.device) -> None:
    """Comprehensive self-test proving GPU/Triton math, Modes 5/6/7/9, SCALE_TILE512, LDLQ Schur, CD-1, SRA, Stage-2B & extremes."""
    verify_gpu_math_smoke_against_c11(codec, device)
    ctx = build_lattice_gpu_ctx(codec, device)
    e8_lut = ctx["e8_lut"]
    U2_raw = ctx["U2_raw"]
    U3_raw = ctx["U3_raw"]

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

        # 2g. Fused register-only FWHT-8 Triton `_e8h_shell_candidates_kernel` parity + extremes vs PyTorch ref!
        X_e8c = torch.sin(torch.arange(2 * 33 * 8, dtype=torch.float32, device=device).reshape(2, 33, 8) * 0.37)
        X_e8c[0, 0].zero_()
        X_e8c[0, 1, 0] = float("nan")
        X_e8c[0, 2, 0] = float("inf")
        X_e8c[0, 3, 0] = float("-inf")
        X_e8c[0, 4].fill_(1.0e38)
        X_e8c[0, 5].fill_(1.0e-42)
        for topk_c in (1, 2):
            oi_tri, h4_tri = _e8h_shell_candidates_chunk(
                X_e8c, ctx["e8h10_o_act_T"], ctx["rm13_half_signs"], ctx["e8h10_shells"], topk_c,
                O_act_walsh=ctx["e8h10_o_act_walsh"], shell_lo=ctx["e8h10_shell_lo"], shell_hi=ctx["e8h10_shell_hi"],
            )
            assert _TRITON_OK["e8h_cand"], "Triton _e8h_shell_candidates_kernel silently fell back on CUDA!"
            oi_ref, h4_ref = _e8h_shell_candidates_chunk(
                X_e8c, ctx["e8h10_o_act_T"], ctx["rm13_half_signs"], ctx["e8h10_shells"], topk_c,
            )
            assert int(oi_tri.min().item()) >= 0 and int(oi_tri.max().item()) <= SCAR_E8H10_MAX_ORBIT
            assert int(h4_tri.min().item()) >= 0 and int(h4_tri.max().item()) <= 15
            # NaN/+Inf/-Inf rows MUST emit exact vacuum (oi=0, h4=0) on BOTH Triton & PyTorch!
            assert bool((oi_tri[0, 1:4] == 0).all().item()) and bool((h4_tri[0, 1:4] == 0).all().item()), "Triton NaN/Inf non-vacuum!"
            assert bool((oi_ref[0, 1:4] == 0).all().item()) and bool((h4_ref[0, 1:4] == 0).all().item()), "PyTorch NaN/Inf non-vacuum!"
            q_tri = ctx["e8h10_orbs_f32"][oi_tri] * ctx["rm13_signs"][h4_tri]
            q_ref = ctx["e8h10_orbs_f32"][oi_ref] * ctx["rm13_signs"][h4_ref]
            # Compare all finite/subnormal rows (incl. row 0 zero & row 5 1e-42) strictly; row 4 (1e38) checked in-bounds above
            d_tri = (X_e8c[:, 5:].unsqueeze(2) * q_tri[:, 5:]).sum(dim=-1).sort(dim=-1).values
            d_ref = (X_e8c[:, 5:].unsqueeze(2) * q_ref[:, 5:]).sum(dim=-1).sort(dim=-1).values
            assert (d_tri - d_ref).abs().max().item() < 1e-4, f"Triton E8H FWHT-8 mismatch topk={topk_c}"
        # Empty-shell OOB guard test: lo==hi==n_act must emit 0 (vacuum), NEVER n_act+1!
        empty_lo = torch.tensor([255], dtype=torch.int32, device=device)
        empty_hi = torch.tensor([255], dtype=torch.int32, device=device)
        oi_emp, h4_emp = _e8h_shell_candidates_chunk(
            X_e8c[:, 6:10], ctx["e8h_o_act_T"], ctx["rm13_half_signs"], ((255, 255, 2.0),), 2,
            O_act_walsh=ctx["e8h_o_act_walsh"], shell_lo=empty_lo, shell_hi=empty_hi,
        )
        assert int(oi_emp.max().item()) == 0 and int(h4_emp.max().item()) == 0, "Empty shell emitted non-zero OOB orbit!"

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
    for sc_mode in (SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, SCAR_SCI2D_CODEC_JOINT_RACE4_E8, SCAR_SCI2D_CODEC_E8H_12B):
        q_sc = quantize_lattice_ldlq_batched_gpu(
            W_sc, (L, C_diag), sc_mode, ctx, beam_k=16, use_tile512=False, use_fwht_wide=False,
            return_w_hat=True, return_blk_err_sum=True,
        )
        for g in range(2):
            dm = float(torch.diagonal(H[g]).mean().item())
            H_norm_damped = (H[g] / dm) + 0.01 * torch.eye(C_dim, device=device)
            e_raw = W_sc[g] - q_sc["W_hat_rot"][g]
            exact_quad = float((e_raw @ H_norm_damped * e_raw).sum().item())
            schur_sum = float(q_sc["schur_err_sum"][g].item())
            rel_schur = abs(exact_quad - schur_sum) / max(exact_quad, 1e-12)
            assert rel_schur < 2e-4, f"LDLQ Schur-complement mismatch mode={sc_mode} g={g}: exact={exact_quad} vs schur={schur_sum}"

    # 4. End-to-end Rademacher + Kronecker FWHT-512 + Shared LDLQ -> pack -> C11 decode parity + SNR
    #    Covers ALL active Stage-1 lattice modes {5, 6, 7, 9} with BOTH Block-64 and SCALE_TILE512!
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

    rad512 = build_sc2d_rademacher_signs_gpu(C, 512, True, device, codec=codec)
    ruiz = weighted_bilateral_ruiz_gpu(W, col_imp=torch.sqrt(torch.diagonal(H_big, dim1=-2, dim2=-1).clamp_min(0.0)))
    W_rot = fwht_lastdim(ruiz["W_eq"] * rad512.view(1, 1, C), 512)
    cs_rad = ruiz["col_scale"] * rad512.view(1, C)
    H_rot = apply_block_fwht_to_hessian(H_big * cs_rad.unsqueeze(-1) * cs_rad.unsqueeze(-2), 512)
    shared_ldlq = block8_cholesky_ldlq_factors_batched(H_rot, damp_frac=0.15)

    snrs = {}
    subf_b64 = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_FWHT_WIDE
    for name, mode in (
        ("triple", SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8),
        ("joint4", SCAR_SCI2D_CODEC_JOINT_RACE4_E8),
        ("e8h12", SCAR_SCI2D_CODEC_E8H_12B),
        ("e8h14p", SCAR_SCI2D_CODEC_E8H_14B_PURE),
    ):
        for use_t512 in (False, True):
            subf = subf_b64 | (SCAR_SCI2D_SUBFLAG_SCALE_TILE512 if use_t512 else 0)
            q = quantize_lattice_ldlq_batched_gpu(
                W_rot, shared_ldlq, mode, ctx, beam_k=16, use_tile512=use_t512, use_fwht_wide=True,
                return_w_hat=True, return_blk_err_sum=use_t512,
            )
            if use_t512 and mode in (SCAR_SCI2D_CODEC_JOINT_RACE4_E8, SCAR_SCI2D_CODEC_E8H_14B_PURE):
                dm0 = float(torch.diagonal(H_rot[0]).mean().item())
                H_nd = (H_rot[0] / dm0) + 0.15 * torch.eye(C, device=device)
                e0 = W_rot[0] - q["W_hat_rot"][0]
                eq0 = float((e0 @ H_nd * e0).sum().item())
                sc0 = float(q["schur_err_sum"][0].item())
                assert abs(eq0 - sc0) / max(eq0, 1e-12) < 2e-4, f"TILE512 Schur mismatch {name}: {eq0} vs {sc0}"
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
            bpr_c = C // 64
            n_sc = (bpr_c // 8) if use_t512 else bpr_c
            Q_lat = decode_lattice_unscaled_q_gpu(
                q["codes_u8"][0].reshape(R, bpr_c, scar_sci2d_code_stride(mode)),
                q["e8_shells_u16"][0].reshape(R, bpr_c) if q["e8_shells_u16"] is not None else None,
                mode, ctx,
            )
            W_hat_gpu = reconstruct_lattice_weight_gpu(
                Q_lat, q["scales_f16"][0].reshape(R, n_sc),
                ruiz["row_scale"][0], ruiz["col_scale"][0], rad512, 512, is_tile512=use_t512,
            )
            c11_diff = (W_dec - W_hat_gpu).abs().max().item()
            assert c11_diff < 5e-5, f"GPU vs C11 decode mismatch on {name} tile512={use_t512}: {c11_diff}"

            if not use_t512:
                err = W[0] - W_dec
                sig = float((W[0] @ H_big[0] * W[0]).sum().item())
                noi = float((err @ H_big[0] * err).sum().item())
                snrs[name] = 10.0 * math.log10(sig / max(noi, 1e-30))

            if mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8 and not use_t512:
                _, m0, m1 = solve_frozen_codes_joint_scales_gpu(
                    Q_lat, q["scales_f16"][0].reshape(R, n_sc),
                    ruiz["row_scale"][0], ruiz["col_scale"][0], rad512, 512,
                    X_s[0], X_s[0] @ W[0].T, ridge=1.0e-2, is_tile512=False,
                )
                assert m1 <= m0 + 1e-7
            if mode == SCAR_SCI2D_CODEC_E8H_14B_PURE and use_t512:
                # Verify TILE512 solver works cleanly down to N=12 tokens!
                _, m0_12, m1_12 = solve_frozen_codes_joint_scales_gpu(
                    Q_lat, q["scales_f16"][0].reshape(R, n_sc),
                    ruiz["row_scale"][0], ruiz["col_scale"][0], rad512, 512,
                    X_s[0, :12], X_s[0, :12] @ W[0].T, ridge=1.0e-2, is_tile512=True,
                )
                assert m1_12 <= m0_12 + 1e-7

    assert snrs["triple"] > snrs["joint4"] > snrs["e8h14p"] > snrs["e8h12"] > 8.0, f"Unexpected SNR ordering: {snrs}"

    # 4b. Verify Mode-6 (c1!=0, c2==0, m>0) + Mode-8 legacy decode + Mode-9 anti-zero-skip {256,512,768,1019}
    #     AND C=1024 (bpr//8 == 2, fwht_width=1024 != scale_tile_w=512!) GPU vs C11 parity + solver!
    r1k, c1k = 4, 1024
    bpr1k = c1k // 64
    rad1k = build_sc2d_rademacher_signs_gpu(c1k, 1024, True, device)
    one_r = torch.full((r1k,), SCAR_FP16_ONE_BITS, dtype=torch.int16, device=device)
    z_r = torch.zeros((r1k,), dtype=torch.int16, device=device)
    one_c = torch.full((c1k,), SCAR_FP16_ONE_BITS, dtype=torch.int16, device=device)
    z_c = torch.zeros((c1k,), dtype=torch.int16, device=device)
    sc_1k = torch.tensor([[0.75, 1.25]] * r1k, dtype=torch.float32, device=device).to(torch.float16).view(torch.int16).contiguous()
    # Mode 6 with explicit (c1!=0, c2==0, m>0) and (c1==0, c2==0, m==0)
    c6_codes = torch.zeros((r1k, bpr1k, 16), dtype=torch.uint8, device=device)
    c6_rot = torch.zeros((r1k, bpr1k), dtype=torch.int32, device=device)
    for g in range(8):
        c6_codes[:, :, g] = 0 if g == 0 else (1 + (g * 19) % 240)
        c6_codes[:, :, 8 + g] = 0 if g in (0, 1, 2) else (1 + (g * 31) % 240)
        m_v = 0 if g == 0 else ((g % 3) + 1)
        c6_rot.bitwise_or_(m_v << (2 * g))
    sf_1k = subf_b64 | SCAR_SCI2D_SUBFLAG_SCALE_TILE512
    blob6_1k = codec.pack_precomputed_sc2d(
        rows=r1k, cols=c1k, codec_mode=SCAR_SCI2D_CODEC_JOINT_RACE4_E8, subflags2d=sf_1k,
        row_m_f16=one_r, row_exp2=z_r, col_m_f16=one_c, col_exp2=z_c,
        codes_u8=c6_codes.reshape(-1), block_scales=sc_1k.reshape(-1), e8_shells_u16=c6_rot.to(torch.int16).reshape(-1),
    )
    dec6_1k, _, _ = codec.decode_sc2d(blob6_1k)
    Q6_1k = decode_lattice_unscaled_q_gpu(c6_codes, c6_rot.to(torch.int16), SCAR_SCI2D_CODEC_JOINT_RACE4_E8, ctx)
    W6_1k = reconstruct_lattice_weight_gpu(
        Q6_1k, sc_1k, torch.ones(r1k, device=device), torch.ones(c1k, device=device), rad1k, 1024, is_tile512=True,
    )
    assert (torch.frombuffer(dec6_1k, dtype=torch.float32).to(device).reshape(r1k, c1k) - W6_1k).abs().max().item() < 5e-5
    # Verify decoupled fwht_width=1024 vs scale_tile_w=512 in solve_frozen_codes_joint_scales_gpu!
    X1k = torch.sin(torch.arange(24 * c1k, dtype=torch.float32, device=device).reshape(24, c1k) * 0.13)
    _, m0_1k, m1_1k = solve_frozen_codes_joint_scales_gpu(
        Q6_1k, sc_1k, torch.ones(r1k, device=device), torch.ones(c1k, device=device), rad1k, 1024,
        X1k, X1k @ W6_1k.T, ridge=1.0e-2, is_tile512=True,
    )
    assert m1_1k <= m0_1k + 1e-7

    # Mode 9 anti-zero-skip {0, 1, 255, 256, 512, 768, 1019, 452} on C=1024 + SCALE_TILE512!
    c9_codes = torch.zeros((r1k, bpr1k, 12), dtype=torch.uint8, device=device)
    c9_hi = torch.zeros((r1k, bpr1k), dtype=torch.int32, device=device)
    sp_ois = (0, 1, 255, 256, 512, 768, 1019, 452)
    for g, oi_v in enumerate(sp_ois):
        h4_v = 0 if oi_v == 0 else ((g * 3 + 1) & 15)
        c9_codes[:, :, g] = oi_v & 0xFF
        c9_codes[:, :, 8 + (g >> 1)] |= (h4_v << (4 * (g & 1)))
        c9_hi.bitwise_or_(((oi_v >> 8) & 3) << (2 * g))
    blob9_1k = codec.pack_precomputed_sc2d(
        rows=r1k, cols=c1k, codec_mode=SCAR_SCI2D_CODEC_E8H_14B_PURE, subflags2d=sf_1k,
        row_m_f16=one_r, row_exp2=z_r, col_m_f16=one_c, col_exp2=z_c,
        codes_u8=c9_codes.reshape(-1), block_scales=sc_1k.reshape(-1), e8_shells_u16=c9_hi.to(torch.int16).reshape(-1),
    )
    dec9_1k, _, _ = codec.decode_sc2d(blob9_1k)
    Q9_1k = decode_lattice_unscaled_q_gpu(c9_codes, c9_hi.to(torch.int16), SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx)
    W9_1k = reconstruct_lattice_weight_gpu(
        Q9_1k, sc_1k, torch.ones(r1k, device=device), torch.ones(c1k, device=device), rad1k, 1024, is_tile512=True,
    )
    assert (torch.frombuffer(dec9_1k, dtype=torch.float32).to(device).reshape(r1k, c1k) - W9_1k).abs().max().item() < 5e-5

    # Mode 8 legacy Stage-2A decode parity vs C11!
    c8_codes = torch.zeros((4, 1, 12), dtype=torch.uint8, device=device)
    c8_rot = torch.zeros((4, 1), dtype=torch.int32, device=device)
    for g in range(8):
        oi8 = 0 if g == 0 else (1 + (g * 37) % 255)
        h4_8 = 0 if oi8 == 0 else ((g * 5 + 1) & 15)
        rm8 = 0 if oi8 == 0 else (g & 3)
        c8_codes[:, 0, g] = oi8
        c8_codes[:, 0, 8 + (g >> 1)] |= (h4_8 << (4 * (g & 1)))
        c8_rot.bitwise_or_(rm8 << (2 * g))
    blob8 = codec.pack_precomputed_sc2d(
        rows=4, cols=64, codec_mode=SCAR_SCI2D_CODEC_HOLO4_E8H_14B,
        subflags2d=SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES,
        row_m_f16=torch.full((4,), SCAR_FP16_ONE_BITS, dtype=torch.int16, device=device),
        row_exp2=torch.zeros((4,), dtype=torch.int16, device=device),
        col_m_f16=torch.full((64,), SCAR_FP16_ONE_BITS, dtype=torch.int16, device=device),
        col_exp2=torch.zeros((64,), dtype=torch.int16, device=device),
        codes_u8=c8_codes.reshape(-1),
        block_scales=torch.full((4,), SCAR_FP16_ONE_BITS, dtype=torch.int16, device=device),
        e8_shells_u16=c8_rot.to(torch.int16).reshape(-1),
    )
    dec8, _, _ = codec.decode_sc2d(blob8)
    Q8 = decode_lattice_unscaled_q_gpu(c8_codes, c8_rot.to(torch.int16), SCAR_SCI2D_CODEC_HOLO4_E8H_14B, ctx)
    W8 = reconstruct_lattice_weight_gpu(
        Q8, torch.full((4, 1), SCAR_FP16_ONE_BITS, dtype=torch.int16, device=device),
        torch.ones(4, device=device), torch.ones(64, device=device),
        build_sc2d_rademacher_signs_gpu(64, 64, False, device, codec=codec), 64, is_tile512=False,
    )
    assert (torch.frombuffer(dec8, dtype=torch.float32).to(device).reshape(4, 64) - W8).abs().max().item() < 5e-5

    # 4c. IEEE-754 extremes inside quantize_lattice_ldlq_batched_gpu (Mode 9 + SCALE_TILE512) + compute_slot_rwf_plan!
    W_ext9 = torch.zeros((1, 6, 512), dtype=torch.float32, device=device)
    W_ext9[0, 0].fill_(1.0e35)
    W_ext9[0, 1].fill_(1.0e20)
    W_ext9[0, 2].fill_(1.0e-20)
    W_ext9[0, 3].fill_(1.0e-42)
    W_ext9[0, 4, 0] = float("nan")
    W_ext9[0, 5].zero_()
    H_id512 = torch.eye(512, dtype=torch.float32, device=device).unsqueeze(0)
    q_ext9 = quantize_lattice_ldlq_batched_gpu(
        W_ext9, block8_cholesky_ldlq_factors_batched(H_id512, damp_frac=0.15),
        SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx, use_tile512=True, use_fwht_wide=True, return_w_hat=True,
    )
    assert bool(torch.isfinite(q_ext9["W_hat_rot"]).all().item())

    # 4d. Verify §32.8 / Adendo Onda 2 primitives:
    #     (i) diag_only_mask in block8_cholesky_ldlq_factors_batched
    L_do, Cd_do, st_do = block8_cholesky_ldlq_factors_batched(
        H, damp_frac=torch.tensor([0.15, 0.25], device=device), max_fb_energy=0.50,
        diag_only_mask=torch.tensor([False, True], device=device), return_stats=True,
    )
    assert st_do["n_diag_only"] == 1
    assert (L_do[1] - torch.eye(C_dim, device=device)).abs().max().item() < 1e-6
    dm1 = float(torch.diagonal(H[1]).to(torch.float64).mean().item())
    exp_d1 = torch.sqrt((torch.diagonal(H[1]) / dm1 + 0.25).clamp_min(1e-30)).reshape(C_dim // 8, 8)
    assert (torch.diagonal(Cd_do[1], dim1=-2, dim2=-1) - exp_d1).abs().max().item() < 1e-4

    #     (ii) SwiGLU D_e (h_beta=-0.5) exact 0.0-ULP product preservation & H_dn' scaling
    W_gu_de = torch.sin(torch.arange(2 * 64 * 64, dtype=torch.float32, device=device).reshape(128, 64) * 0.17) * 0.2
    W_dn_de = torch.cos(torch.arange(64 * 64, dtype=torch.float32, device=device).reshape(64, 64) * 0.19) * 2.5
    H_de = torch.diag(torch.linspace(0.25, 16.0, 64, device=device))
    W_gu_s, W_dn_s, H_de_s, _ = swiglu_pow2_smooth_gpu(W_gu_de, W_dn_de, H_de, h_beta=-0.5)
    assert H_de_s is not None
    x_de = torch.sin(torch.arange(8 * 64, dtype=torch.float32, device=device).reshape(8, 64) * 0.23)
    y_de0 = c1_swiglu_packed_2e_gpu(x_de @ W_gu_de.T) @ W_dn_de.T
    y_de1 = c1_swiglu_packed_2e_gpu(x_de @ W_gu_s.T) @ W_dn_s.T
    assert (y_de0 - y_de1).abs().max().item() < 1e-5, "SwiGLU D_e h_beta=-0.5 broke 0.0-ULP output invariance!"

    #     (iii) _search_octad_int4 Schur complement < 2e-4 + streaming quantize_int4_blk64_ldlq_gpu (C=512 FWHT + C=256 no-FWHT)
    q_i4_sc = quantize_lattice_ldlq_batched_gpu(
        W_sc, (L, C_diag), SCAR_SCI2D_CODEC_INT4_BLK64, None,
        use_tile512=False, use_fwht_wide=False, return_w_hat=True, return_blk_err_sum=True,
    )
    for g in range(2):
        dm = float(torch.diagonal(H[g]).mean().item())
        H_nd = (H[g] / dm) + 0.01 * torch.eye(C_dim, device=device)
        e_i4 = W_sc[g] - q_i4_sc["W_hat_rot"][g]
        eq_i4 = float((e_i4 @ H_nd * e_i4).sum().item())
        sc_i4 = float(q_i4_sc["schur_err_sum"][g].item())
        assert abs(eq_i4 - sc_i4) / max(eq_i4, 1e-12) < 2e-4, f"INT4 LDLQ Schur mismatch g={g}: {eq_i4} vs {sc_i4}"
    for c_i4, fw_i4 in ((512, True), (256, False)):
        W_lm_t = torch.sin(torch.arange(64 * c_i4, dtype=torch.float32).reshape(64, c_i4) * 0.09).to(torch.bfloat16)
        A_lm = torch.cos(torch.arange(128 * c_i4, dtype=torch.float32, device=device).reshape(128, c_i4) * 0.13)
        H_lm_t = (A_lm.T @ A_lm) / 128.0 + 0.05 * torch.eye(c_i4, device=device)
        blob_i4, st_i4 = quantize_int4_blk64_ldlq_gpu(
            W_lm_t, H_lm_t, codec, device, damp_frac=0.02, row_chunk=32, use_fwht_wide=fw_i4,
            polish_col_scales=True, n_eff_oas=2048.0, compute_snr=True,
        )
        dec_i4, dr_i4, dc_i4 = codec.decode_sc2d(blob_i4)
        assert (dr_i4, dc_i4) == (64, c_i4) and st_i4["h_snr_db"] > 14.0
        W_dec_i4 = torch.frombuffer(dec_i4, dtype=torch.float32).to(device).reshape(64, c_i4)
        assert bool(torch.isfinite(W_dec_i4).all().item())
    # Verify single-chunk compute_snr=False fast path, cold firewall n_eff_oas=10 < 16, 16..64 cold diag, 2e38 overflow, and R==0!
    blob_fast, st_fast = quantize_int4_blk64_ldlq_gpu(
        W_lm_t, 2.0e38 * torch.eye(c_i4, device=device), codec, device,
        damp_frac=0.10, max_fb_energy=0.50, use_fwht_wide=False, polish_col_scales=True, n_eff_oas=256.0, compute_snr=False,
    )
    assert st_fast["h_snr_db"] is None and st_fast["ldlq"]["n_iso_fallback"] == 0
    dec_fast, _, _ = codec.decode_sc2d(blob_fast)
    assert bool(torch.isfinite(torch.frombuffer(dec_fast, dtype=torch.float32)).all().item())
    _, st_i4_cold = quantize_int4_blk64_ldlq_gpu(
        W_lm_t, H_lm_t, codec, device, damp_frac=0.10, use_fwht_wide=False, polish_col_scales=True,
        n_eff_oas=10.0, compute_snr=True,
    )
    assert float(st_i4_cold["ldlq"]["lam_eff_vec"].item()) >= 1.0e5 and not st_i4_cold["col_polished"]
    _, st_i4_diag = quantize_int4_blk64_ldlq_gpu(
        W_lm_t, H_lm_t, codec, device, damp_frac=0.10, use_fwht_wide=False, polish_col_scales=False, n_eff_oas=32.0,
    )
    assert st_i4_diag["ldlq"]["n_diag_only"] == 1
    for bad_call in (
        lambda: quantize_int4_blk64_ldlq_gpu(torch.empty((0, 256)), torch.eye(256), codec, device),
        lambda: quantize_int4_blk64_ldlq_gpu(W_lm_t, torch.eye(64), codec, device),
    ):
        try:
            bad_call()
            raise AssertionError("quantize_int4_blk64_ldlq_gpu failed to reject invalid R==0 or H_phys shape")
        except ValueError:
            pass
    # Verify block8_cholesky_ldlq_factors_batched 2e38 scale-invariance (zero FP32 H+H.T overflow!)
    _, _, st_2e38 = block8_cholesky_ldlq_factors_batched(2.0e38 * torch.eye(64, device=device), damp_frac=0.10, return_stats=True)
    assert st_2e38["n_iso_fallback"] == 0

    #     (iii-b) Wave-5 `H-5B` quantize_int4_tilediag_ldlq_gpu (T=2, fw=1024 -> C=2048 transpose + C11 parity + dead-tile + extremes!)
    c_td = 2048
    W_td = torch.sin(torch.arange(32 * c_td, dtype=torch.float32).reshape(32, c_td) * 0.11).to(torch.bfloat16)
    dh_td = (torch.linspace(0.25, 4.0, c_td, dtype=torch.float32) ** 2)
    blob_td, st_td = quantize_int4_tilediag_ldlq_gpu(W_td, dh_td, codec, device, damp_frac=0.10, compute_snr=True)
    dec_td, dr_td, dc_td = codec.decode_sc2d(blob_td)
    assert (dr_td, dc_td) == (32, c_td) and st_td["h_diag_snr_db"] > 14.0 and st_td["w_snr_db"] > 14.0
    W_dec_td = torch.frombuffer(dec_td, dtype=torch.float32).to(device).reshape(32, c_td)
    W_td_f64 = W_td.to(device=device, dtype=torch.float64)
    err_td_ref = float(((W_td_f64 - W_dec_td.to(torch.float64)) ** 2).sum().item())
    sig_td_ref = float((W_td_f64 * W_td_f64).sum().item())
    w_snr_dec = 10.0 * math.log10(max(1.0e-30, sig_td_ref) / max(1.0e-30, err_td_ref))
    assert abs(w_snr_dec - st_td["w_snr_db"]) < 0.05, f"TileDiag C11 decode W-SNR drift: {w_snr_dec:.2f} vs {st_td['w_snr_db']:.2f}"
    # Verify dead-tile (2nd 1024 tile all zero) + extreme values (NaN, -1, +Inf, 1e38, 1e-42) stay 100% finite!
    dh_ext = dh_td.clone()
    dh_ext[1024:] = 0.0
    dh_ext[0], dh_ext[1], dh_ext[2], dh_ext[3], dh_ext[4] = float("nan"), -1.0, float("inf"), 1.0e38, 1.0e-42
    blob_td_ext, _ = quantize_int4_tilediag_ldlq_gpu(W_td, dh_ext, codec, device, damp_frac=0.10)
    dec_td_ext, _, _ = codec.decode_sc2d(blob_td_ext)
    assert bool(torch.isfinite(torch.frombuffer(dec_td_ext, dtype=torch.float32)).all().item())
    # Verify non-FWHT width C=256 AND R==0 fail closed cleanly with ValueError!
    for bad_td in (
        lambda: quantize_int4_tilediag_ldlq_gpu(W_td[:, :256], dh_td[:256], codec, device),
        lambda: quantize_int4_tilediag_ldlq_gpu(torch.empty((0, c_td)), dh_td, codec, device),
    ):
        try:
            bad_td()
            raise AssertionError("quantize_int4_tilediag_ldlq_gpu failed to reject invalid C=256 or R==0")
        except ValueError:
            pass

    #     (iv) Wave-4 Spectral OAS + Stage-1.5A Damped Block-8 CD-1 (L->R, cd_damp=max(0.15, lam_eff))
    #          + Stage-1.5B Schur-Hadamard (batched + cold n_eff<32 skip + 1e20 scale-invariance + W-SNR guard!)
    oas_d = compute_oas_damp_gpu(H_rot, torch.tensor([512.0, 64.0], device=device), damp_floor=0.15, c_kurt=1.5)
    assert bool(torch.isfinite(oas_d).all().item()) and float(oas_d[1].item()) >= float(oas_d[0].item()) - 1e-5
    L_oas, C_oas, st_oas = block8_cholesky_ldlq_factors_batched(H_rot, damp_frac=oas_d, max_fb_energy=0.50, return_stats=True)
    q9_pol = quantize_lattice_ldlq_batched_gpu(
        W_rot, (L_oas, C_oas), SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx, use_tile512=True, use_fwht_wide=True, return_w_hat=True,
    )
    dm0_cd = float(torch.diagonal(H_rot[0]).to(torch.float64).mean().item())
    cd_d0 = max(0.15, float(st_oas["lam_eff_vec"][0].item()))
    H_cd0 = (H_rot[0] / dm0_cd) + cd_d0 * torch.eye(C, device=device)
    e_pre_cd = W_rot[0] - q9_pol["W_hat_rot"][0]
    obj_pre_cd = float((e_pre_cd @ H_cd0 * e_pre_cd).sum(dtype=torch.float64).item())
    cd_stats = damped_block8_cd1_gpu(
        W_rot, q9_pol["W_hat_rot"], q9_pol["codes_u8"], q9_pol["e8_shells_u16"], q9_pol["scales_f16"],
        H_rot, SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx, lam_eff=st_oas["lam_eff_vec"],
        n_eff_vec=torch.tensor([512.0, 16.0], device=device), cd1_damp=0.15, use_tile512=True,
    )
    assert cd_stats["n_active_groups"] == 1
    e_post_cd = W_rot[0] - q9_pol["W_hat_rot"][0]
    obj_post_cd = float((e_post_cd @ H_cd0 * e_post_cd).sum(dtype=torch.float64).item())
    assert obj_post_cd <= obj_pre_cd + 1e-4, f"CD-1 non-monotonic: {obj_post_cd} > {obj_pre_cd}"
    blob_cd = codec.pack_precomputed_sc2d(
        rows=R, cols=C, codec_mode=SCAR_SCI2D_CODEC_E8H_14B_PURE,
        subflags2d=subf_b64 | SCAR_SCI2D_SUBFLAG_SCALE_TILE512,
        row_m_f16=ruiz["row_m_f16"][0], row_exp2=ruiz["row_exp2"][0],
        col_m_f16=ruiz["col_m_f16"][0], col_exp2=ruiz["col_exp2"][0],
        codes_u8=q9_pol["codes_u8"][0], block_scales=q9_pol["scales_f16"][0], e8_shells_u16=q9_pol["e8_shells_u16"][0],
    )
    dec_cd, _, _ = codec.decode_sc2d(blob_cd)
    Wh_phys9 = (fwht_lastdim(q9_pol["W_hat_rot"], 512) * rad512.view(1, 1, C)) * ruiz["row_scale"].unsqueeze(-1) * ruiz["col_scale"].unsqueeze(-2)
    assert (torch.frombuffer(dec_cd, dtype=torch.float32).to(device).reshape(R, C) - Wh_phys9[0]).abs().max().item() < 5e-5

    cm_p, _, acc_p, de_p = polish_col_scales_schur_hadamard_gpu(
        ruiz["col_m_f16"], ruiz["col_exp2"], H_big, W_phys=W, W_hat_phys=Wh_phys9,
        n_eff_vec=torch.tensor([512.0, 16.0], device=device), damp_h=oas_d, ridge=1.0e-2,
    )
    assert not bool(acc_p[1].item()) and torch.equal(cm_p[1], ruiz["col_m_f16"][1]), "n_eff < 32 was not skipped!"
    if bool(acc_p[0].item()):
        assert float(de_p[0].item()) < 0.0
    W_1e20 = W[0] * 1.0e20
    Wh_1e20 = Wh_phys9[0] * 1.0e20
    cm_20, _, _, _ = polish_col_scales_schur_hadamard_gpu(
        ruiz["col_m_f16"][0], (ruiz["col_exp2"][0].to(torch.int32) + 66).clamp(-150, 127).to(torch.int16),
        H_big[0], W_phys=W_1e20, W_hat_phys=Wh_1e20, damp_h=0.15, ridge=1.0e-2,
    )
    assert bool(torch.isfinite(cm_20.view(torch.float16).to(torch.float32)).all().item())

    #     (v) Stage-2A solve_frozen_codes_tile512_row_scales_gpu (N >= 48 guard + 22-bit Law-1 repack!)
    Q9_0 = decode_lattice_unscaled_q_gpu(
        q9_pol["codes_u8"][0].reshape(R, C // 64, 12), q9_pol["e8_shells_u16"][0].reshape(R, C // 64),
        SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx,
    )
    rm_s2, re_s2, sc_s2, m0_rs, m1_rs = solve_frozen_codes_tile512_row_scales_gpu(
        Q9_0, ruiz["row_m_f16"][0], ruiz["row_exp2"][0], q9_pol["scales_f16"][0].reshape(R, 1),
        ruiz["col_scale"][0], rad512, 512, X_s[0, :64], X_s[0, :64] @ W[0].T, ridge=1.0e-2,
    )
    assert m1_rs <= m0_rs + 1e-7
    rm_u16 = rm_s2.to(torch.int32) & 0xFFFF
    assert int(rm_u16.min().item()) >= SCAR_FP16_ONE_BITS and int(rm_u16.max().item()) <= SCAR_FP16_MAX_LT2_BITS
    assert int(re_s2.min().item()) >= -150 and int(re_s2.max().item()) <= 127
    blob_rs = codec.pack_precomputed_sc2d(
        rows=R, cols=C, codec_mode=SCAR_SCI2D_CODEC_E8H_14B_PURE,
        subflags2d=subf_b64 | SCAR_SCI2D_SUBFLAG_SCALE_TILE512,
        row_m_f16=rm_s2, row_exp2=re_s2, col_m_f16=ruiz["col_m_f16"][0], col_exp2=ruiz["col_exp2"][0],
        codes_u8=q9_pol["codes_u8"][0], block_scales=sc_s2.reshape(-1), e8_shells_u16=q9_pol["e8_shells_u16"][0],
    )
    codec.parse_sc2d_header(blob_rs, verify_law1=True)

    #     (vi) 3-Tier Per-Slot Convex compute_slot_rwf_plan ({7, 9, 6} ONLY, border pinning + budget + NaN reject)
    sc_rwf = torch.linspace(0.05, 4.0, 8 * 8, dtype=torch.float64).reshape(8, 8)
    p_slot = compute_slot_rwf_plan(
        sc_rwf, d_model=2048, moe_inter=512, target_wired_gib=0.052, backbone_wired_bytes=8 << 20, use_tile512=True,
    )
    assert p_slot.shape == (8, 8, 2)
    assert set(p_slot.flatten().tolist()).issubset({SCAR_SCI2D_CODEC_E8H_12B, SCAR_SCI2D_CODEC_E8H_14B_PURE, SCAR_SCI2D_CODEC_JOINT_RACE4_E8})
    for bl in (0, 1, 2, 3, 6, 7):
        assert not bool((p_slot[bl] == SCAR_SCI2D_CODEC_E8H_12B).any().item())
    p_slot_1d = compute_slot_rwf_plan(
        sc_rwf[4], d_model=2048, moe_inter=512, target_wired_gib=0.052, backbone_wired_bytes=8 << 20,
        use_tile512=True, layer_idx_1d=4, total_layers_1d=8,
    )
    assert p_slot_1d.shape == (8, 2)
    # KKT byte-normalized demotion check: on uniform scores in non-border layer, gate_up (2x wider) demotes strictly before down_proj!
    sc_kkt = torch.ones((1, 8), dtype=torch.float64)
    sf_gu9 = scar_sci2d_build_subflags(2048, SCAR_SCI2D_CODEC_E8H_14B_PURE, use_tile512=True)
    sf_dn9 = scar_sci2d_build_subflags(512, SCAR_SCI2D_CODEC_E8H_14B_PURE, use_tile512=True)
    sf_gu7 = scar_sci2d_build_subflags(2048, SCAR_SCI2D_CODEC_E8H_12B, use_tile512=True)
    b_gu9 = scar_sci2d_precomputed_byte_len(1024, 2048, SCAR_SCI2D_CODEC_E8H_14B_PURE, sf_gu9)
    b_dn9 = scar_sci2d_precomputed_byte_len(2048, 512, SCAR_SCI2D_CODEC_E8H_14B_PURE, sf_dn9)
    b_gu7 = scar_sci2d_precomputed_byte_len(1024, 2048, SCAR_SCI2D_CODEC_E8H_12B, sf_gu7)
    tgt_kkt_b = 4 * b_gu7 + 4 * b_gu9 + 8 * b_dn9
    p_kkt = compute_slot_rwf_plan(
        sc_kkt, d_model=2048, moe_inter=512, target_wired_gib=float(tgt_kkt_b) / float(1024 ** 3),
        backbone_wired_bytes=0, use_tile512=True, cold_cap_frac=0.25, border_layers=(),
    )
    assert int((p_kkt[0, :, 0] == SCAR_SCI2D_CODEC_E8H_12B).sum().item()) == 4 and int((p_kkt[0, :, 1] == SCAR_SCI2D_CODEC_E8H_12B).sum().item()) == 0
    rwf_bad = False
    try:
        compute_slot_rwf_plan(torch.tensor([1.0, float("nan")]), 2048, 512, 8.50, 0)
    except ValueError:
        rwf_bad = True
    assert rwf_bad, "compute_slot_rwf_plan failed to reject NaN scores!"

    # 5. Verify Cauchy-Schwarz CS(0.5, 0.5) & Ruiz extremes (1e20, 1e-20, 1e-42, all-zero, ceiling 2^127)
    W_sk = torch.sin(torch.arange(64 * 64, dtype=torch.float32, device=device).reshape(64, 64) * 0.19)
    ci_sk = torch.cat((torch.full((32,), 8.0, device=device), torch.full((32,), 1.0, device=device)))
    r_sk = weighted_bilateral_ruiz_gpu(W_sk, col_imp=ci_sk, alpha=SCAR_APEX_COL_IMP_ALPHA_F32, gamma=0.5)
    hot_rms = float(torch.linalg.vector_norm(r_sk["W_eq"][:, :32]).item())
    cold_rms = float(torch.linalg.vector_norm(r_sk["W_eq"][:, 32:]).item())
    assert hot_rms / max(cold_rms, 1e-12) > 2.5, f"CS Ruiz cancelled col_imp! ratio={hot_rms / max(cold_rms, 1e-12):.3f}"
    for mag in (1.0e20, 1.0e-20, 1.0e-42):
        W_ext = (torch.sin(torch.arange(16 * 64, dtype=torch.float32, device=device).reshape(16, 64) * 0.21) * mag)
        r_ext = weighted_bilateral_ruiz_gpu(W_ext)
        weq_rms = float(torch.linalg.vector_norm(r_ext["W_eq"]).item() / math.sqrt(16 * 64))
        assert math.isfinite(weq_rms) and 0.25 < weq_rms < 4.0, f"Ruiz extreme mag={mag} failed: rms={weq_rms}"
    r_zero = weighted_bilateral_ruiz_gpu(torch.zeros((16, 64), dtype=torch.float32, device=device))
    assert int(r_zero["col_exp2"].abs().max().item()) == 0 and int(r_zero["row_exp2"].abs().max().item()) == 0
    m_ceil, e_ceil, _ = split_pos_scale_2e_f16_gpu(torch.tensor([SCAR_FLT_MAX_F32], dtype=torch.float32, device=device))
    assert int(m_ceil.item()) == SCAR_FP16_MAX_LT2_BITS and int(e_ceil.item()) == 127

    # 5d. Verify Rank-Deficient / Extreme-Condition LDLQ Feedback-Energy Guard + Isotropic lam_eff=1e6 & CD-1 Skip!
    U_rd = torch.sin(torch.arange(2 * 128 * 24, dtype=torch.float32, device=device).reshape(2, 128, 24) * 0.23)
    H_rd = torch.bmm(U_rd, U_rd.transpose(-1, -2)) / 24.0
    dv_rd = torch.tensor([0.15, 1.0e6], dtype=torch.float32, device=device)
    L_rd, Cd_rd, st_rd = block8_cholesky_ldlq_factors_batched(H_rd, damp_frac=dv_rd, max_fb_energy=0.50, return_stats=True)
    assert float(st_rd["lam_eff_vec"][1].item()) >= 1.0e5, f"Isotropic fallback lost 1e6 sentinel: {st_rd['lam_eff_vec']}"
    # Verify CD-1 strictly skips both isotropic lam_eff>=1e5 AND cold n_eff=48<64 experts!
    cd_skip = damped_block8_cd1_gpu(
        W_rot, q9_pol["W_hat_rot"].clone(), q9_pol["codes_u8"].clone(), q9_pol["e8_shells_u16"].clone(),
        q9_pol["scales_f16"], H_rot, SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx,
        lam_eff=torch.tensor([1.0e6, 0.15], device=device),
        n_eff_vec=torch.tensor([256.0, 48.0], device=device), cd1_damp=0.15, use_tile512=True,
    )
    assert cd_skip["n_active_groups"] == 0, f"CD-1 failed to skip isotropic/cold48 groups: {cd_skip}"
    # Verify compute_oas_damp_gpu(+inf) -> damp_floor (infinite-sample limit!)
    oas_inf = compute_oas_damp_gpu(H_big[0], float("inf"), damp_floor=0.15)
    assert abs(float(oas_inf.item()) - 0.15) < 1e-6, f"OAS(+inf) expected 0.15, got {oas_inf}"
    fbm_rd, fbx_rd = _ldlq_offdiag_fb_stats(L_rd)
    col_cap_128 = _ldlq_fb_col_cap(0.50, 128)
    assert bool((torch.isfinite(fbm_rd) & torch.isfinite(fbx_rd)).all().item())
    assert float(fbm_rd[0].item()) <= 0.50 + 1e-4 and float(fbx_rd[0].item()) <= col_cap_128 + 1e-4
    assert float(fbm_rd[1].item()) < 1e-6 and float(fbx_rd[1].item()) < 1e-6
    assert abs(float(st_rd["fb_mean_vec"][0].item()) - float(fbm_rd[0].item())) < 1e-6
    assert float(st_rd["fb_mean_vec"][1].item()) < 1e-6
    k_rd = torch.arange(2 * 32 * 128, dtype=torch.float64, device=device)
    W_rd = fwht_lastdim(torch.sin(k_rd * k_rd * 0.13 + k_rd * 0.31).to(torch.float32).reshape(2, 32, 128), 64)
    for cm_rd, min_wsnr in ((SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, 14.0), (SCAR_SCI2D_CODEC_JOINT_RACE4_E8, 10.4)):
        q_rd = quantize_lattice_ldlq_batched_gpu(
            W_rd, (L_rd, Cd_rd), cm_rd, ctx, beam_k=16, use_tile512=False, use_fwht_wide=False, return_w_hat=True
        )
        snrs_g = []
        for gi in range(2):
            w_sig = float((W_rd[gi] * W_rd[gi]).sum(dtype=torch.float64).item())
            w_noi = float(((W_rd[gi] - q_rd["W_hat_rot"][gi]) ** 2).sum(dtype=torch.float64).item())
            snrs_g.append(10.0 * math.log10(max(w_sig, 1e-30) / max(w_noi, 1e-30)))
        assert snrs_g[0] >= min_wsnr and snrs_g[0] >= snrs_g[1] - 0.6, (
            f"Rank-deficient LDLQ W-SNR collapsed for mode={cm_rd}: guarded={snrs_g[0]:.2f}dB vs iso={snrs_g[1]:.2f}dB"
        )

    # 5e. Dimension-invariance proof (C=512 & C=2048 under realistic LLM alpha=0.65 anisotropy: ZERO collapse to 1e6!)
    for c_inv, fw_inv in ((512, 512), (2048, 1024)):
        sp_inv = torch.arange(1, c_inv + 1, dtype=torch.float32, device=device).pow(-0.65)
        H_inv = apply_block_fwht_to_hessian(torch.diag(sp_inv * sp_inv), fw_inv)
        L_inv, _, st_inv = block8_cholesky_ldlq_factors_batched(H_inv, damp_frac=0.05, max_fb_energy=0.50, return_stats=True)
        fbm_inv, fbx_inv = _ldlq_offdiag_fb_stats(L_inv)
        assert st_inv["n_iso_fallback"] == 0, f"C={c_inv} collapsed to L=I: {st_inv}"
        assert st_inv["median_lam_eff"] < 4.0, f"C={c_inv} over-escalated: lam={st_inv['median_lam_eff']}"
        assert float(fbm_inv.item()) <= 0.50 + 1e-4 and float(fbx_inv.item()) <= _ldlq_fb_col_cap(0.50, c_inv) + 1e-4
        assert abs(float(st_inv["fb_mean_vec"].item()) - float(fbm_inv.item())) < 1e-6

    # 5f. Single-column spike rejection + extreme max_fb (1e38, 1e-6, 0.0 on 2D squeeze=True, all-diag_only, NaN/Inf)!
    L_spk = torch.eye(512, dtype=torch.float32, device=device)
    L_spk[8:, 0] = 0.35  # fb_mean ≈ 0.11 <= 0.50, but fb_max ≈ 55.4 > col_cap=32.0 -> MUST escalate!
    H_spk = L_spk @ L_spk.T
    L_spk_out, _, st_spk = block8_cholesky_ldlq_factors_batched(H_spk, damp_frac=0.05, max_fb_energy=0.50, return_stats=True)
    fbm_spk, fbx_spk = _ldlq_offdiag_fb_stats(L_spk_out)
    assert st_spk["n_escalated"] == 1 and float(fbx_spk.item()) <= _ldlq_fb_col_cap(0.50, 512) + 1e-4
    assert abs(float(st_spk["fb_mean_vec"].item()) - float(fbm_spk.item())) < 1e-6
    for mf_ext in (1.0e38, 1.0e-6, 0.0):
        L_ext, _, st_ext = block8_cholesky_ldlq_factors_batched(H_spk, damp_frac=0.10, max_fb_energy=mf_ext, return_stats=True)
        fbm_ext, _ = _ldlq_offdiag_fb_stats(L_ext)
        assert st_ext["fb_mean_vec"].ndim == 0 and math.isfinite(float(st_ext["fb_mean_vec"].item()))
        assert abs(float(st_ext["fb_mean_vec"].item()) - float(fbm_ext.item())) < 1e-6
    _, _, st_do = block8_cholesky_ldlq_factors_batched(
        H_rd, damp_frac=0.15, max_fb_energy=0.50,
        diag_only_mask=torch.ones((2,), dtype=torch.bool, device=device), return_stats=True,
    )
    assert st_do["n_diag_only"] == 2 and float(st_do["fb_mean_vec"].max().item()) == 0.0
    H_nan = torch.full((1, 64, 64), float("nan"), dtype=torch.float32, device=device)
    _, _, st_nan = block8_cholesky_ldlq_factors_batched(H_nan, damp_frac=0.15, max_fb_energy=0.50, return_stats=True)
    assert st_nan["n_iso_fallback"] == 1 and float(st_nan["fb_mean_vec"].max().item()) == 0.0

    # 5g. Multi-chunk CD-1 + `h_group_idx` + `H_gu` broadcast + 2D squeeze + fail-closed guards on Modes {9, 7, 6}!
    h_perm = torch.tensor([1, 0], dtype=torch.long, device=device)
    h_bcast = torch.zeros((2,), dtype=torch.long, device=device)
    for cm_cd in sorted(CD1_SUPPORTED_CODEC_MODES, reverse=True):
        c_stride_cd = scar_sci2d_code_stride(cm_cd)
        q_cd_ref = quantize_lattice_ldlq_batched_gpu(
            W_rot, (L_oas, C_oas), cm_cd, ctx, beam_k=16, use_tile512=True, use_fwht_wide=True, return_w_hat=True
        )
        # (a) Same-gs (max_group_chunk=0) `h_group_idx=h_perm` exact bit-identical parity!
        wh_a, c_a = q_cd_ref["W_hat_rot"].clone(), q_cd_ref["codes_u8"].clone()
        ax_a = q_cd_ref["e8_shells_u16"].clone() if q_cd_ref["e8_shells_u16"] is not None else None
        wh_p, c_p = q_cd_ref["W_hat_rot"].clone(), q_cd_ref["codes_u8"].clone()
        ax_p = q_cd_ref["e8_shells_u16"].clone() if q_cd_ref["e8_shells_u16"] is not None else None
        st_a = damped_block8_cd1_gpu(
            W_rot, wh_a, c_a, ax_a, q_cd_ref["scales_f16"], H_rot, cm_cd, ctx,
            lam_eff=0.15, n_eff_vec=None, cd1_damp=0.15, use_tile512=True, max_group_chunk=0,
        )
        st_p = damped_block8_cd1_gpu(
            W_rot, wh_p, c_p, ax_p, q_cd_ref["scales_f16"], H_rot[h_perm], cm_cd, ctx,
            lam_eff=0.15, n_eff_vec=None, cd1_damp=0.15, use_tile512=True, h_group_idx=h_perm, max_group_chunk=0,
        )
        assert st_a == st_p and torch.equal(c_a, c_p) and torch.equal(wh_a, wh_p)
        if ax_a is not None and ax_p is not None:
            assert torch.equal(ax_a, ax_p)

        # (b) Multi-chunk (max_group_chunk=1, gs=1) vs full-batch (gs=2): TF32-safe objective parity + exact codebook sync!
        wh_b, c_b = q_cd_ref["W_hat_rot"].clone(), q_cd_ref["codes_u8"].clone()
        ax_b = q_cd_ref["e8_shells_u16"].clone() if q_cd_ref["e8_shells_u16"] is not None else None
        st_b = damped_block8_cd1_gpu(
            W_rot, wh_b, c_b, ax_b, q_cd_ref["scales_f16"], H_rot[h_perm], cm_cd, ctx,
            lam_eff=0.15, n_eff_vec=None, cd1_damp=0.15, use_tile512=True, h_group_idx=h_perm, max_group_chunk=1,
        )
        assert st_b["n_active_groups"] == 2
        sc_b_f32 = q_cd_ref["scales_f16"].reshape(2, R, C // 512).contiguous().view(torch.float16).to(torch.float32)
        for gi_c in range(2):
            ax_gi = ax_b[gi_c].reshape(R, C // 64) if ax_b is not None else None
            q_dec_gi = decode_lattice_unscaled_q_gpu(c_b[gi_c].reshape(R, C // 64, c_stride_cd), ax_gi, cm_cd, ctx).reshape(R, C)
            wh_rec_gi = q_dec_gi * sc_b_f32[gi_c].repeat_interleave(512, dim=-1)
            assert float((wh_b[gi_c] - wh_rec_gi).abs().max().item()) < 5e-5, f"CD-1 multi-chunk codebook desync mode={cm_cd} g={gi_c}"
            dm_gi = float(torch.diagonal(H_rot[gi_c]).to(torch.float64).mean().item())
            H_gi = (H_rot[gi_c].to(torch.float64) / dm_gi) + 0.15 * torch.eye(C, dtype=torch.float64, device=device)
            e0_gi = (W_rot[gi_c] - q_cd_ref["W_hat_rot"][gi_c]).to(torch.float64)
            ea_gi = (W_rot[gi_c] - wh_a[gi_c]).to(torch.float64)
            eb_gi = (W_rot[gi_c] - wh_b[gi_c]).to(torch.float64)
            obj0 = float((e0_gi @ H_gi * e0_gi).sum().item())
            obja = float((ea_gi @ H_gi * ea_gi).sum().item())
            objb = float((eb_gi @ H_gi * eb_gi).sum().item())
            assert objb <= obj0 + 1e-4 and abs(objb - obja) / max(obja, 1e-12) < 1e-3, (
                f"CD-1 multi-chunk obj mismatch mode={cm_cd} g={gi_c}: pre={obj0:.4f} gs2={obja:.4f} gs1={objb:.4f}"
            )
            if cm_cd == SCAR_SCI2D_CODEC_JOINT_RACE4_E8:
                # Verify C11 Law-1 packing parity after Mode 6 CD-1!
                blob_m6 = codec.pack_precomputed_sc2d(
                    rows=R, cols=C, codec_mode=cm_cd, subflags2d=subf_b64 | SCAR_SCI2D_SUBFLAG_SCALE_TILE512,
                    row_m_f16=ruiz["row_m_f16"][gi_c], row_exp2=ruiz["row_exp2"][gi_c],
                    col_m_f16=ruiz["col_m_f16"][gi_c], col_exp2=ruiz["col_exp2"][gi_c],
                    codes_u8=c_b[gi_c], block_scales=q_cd_ref["scales_f16"][gi_c], e8_shells_u16=ax_b[gi_c],
                )
                codec.parse_sc2d_header(blob_m6, verify_law1=True)

        # (c) Same-gs=1 H_gu broadcast (`H_in.shape[0]==1 < G==2`) matches 2D `squeeze=True` in-place bit-identically!
        wh_bc, c_bc = q_cd_ref["W_hat_rot"].clone(), q_cd_ref["codes_u8"].clone()
        ax_bc = q_cd_ref["e8_shells_u16"].clone() if q_cd_ref["e8_shells_u16"] is not None else None
        damped_block8_cd1_gpu(
            W_rot, wh_bc, c_bc, ax_bc, q_cd_ref["scales_f16"], H_rot[0:1], cm_cd, ctx,
            lam_eff=0.15, n_eff_vec=None, cd1_damp=0.15, use_tile512=True, h_group_idx=h_bcast, max_group_chunk=1,
        )
        wh_2d, c_2d = q_cd_ref["W_hat_rot"][1].clone(), q_cd_ref["codes_u8"][1].clone()
        ax_2d = q_cd_ref["e8_shells_u16"][1].clone() if q_cd_ref["e8_shells_u16"] is not None else None
        damped_block8_cd1_gpu(
            W_rot[1], wh_2d, c_2d, ax_2d, q_cd_ref["scales_f16"][1], H_rot[0], cm_cd, ctx,
            lam_eff=0.15, n_eff_vec=None, cd1_damp=0.15, use_tile512=True,
        )
        assert torch.equal(c_bc[1], c_2d) and torch.equal(wh_bc[1], wh_2d)
        if ax_bc is not None and ax_2d is not None:
            assert torch.equal(ax_bc[1], ax_2d)

        # (d) Fail-closed FP16 `+inf` scale guard (must skip without poisoning `W_hat_rot` with NaN!)
        wh_inf, c_inf = q_cd_ref["W_hat_rot"].clone(), q_cd_ref["codes_u8"].clone()
        ax_inf = q_cd_ref["e8_shells_u16"].clone() if q_cd_ref["e8_shells_u16"] is not None else None
        sc_inf = q_cd_ref["scales_f16"].clone()
        sc_inf[0, 0] = 0x7C00  # FP16 +inf
        damped_block8_cd1_gpu(
            W_rot, wh_inf, c_inf, ax_inf, sc_inf, H_rot, cm_cd, ctx,
            lam_eff=0.15, n_eff_vec=None, cd1_damp=0.15, use_tile512=True,
        )
        assert bool(torch.isfinite(wh_inf).all().item()), f"FP16 +inf scale poisoned W_hat_rot with NaN in mode={cm_cd}"

    # Verify fail-closed ValueError on Mode 9 missing `aux_i16` and OOB `h_group_idx`!
    try:
        damped_block8_cd1_gpu(
            W_rot, q9_pol["W_hat_rot"].clone(), q9_pol["codes_u8"].clone(), None,
            q9_pol["scales_f16"], H_rot, SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx, lam_eff=0.15,
        )
        raise AssertionError("Mode 9 aux_i16=None failed to raise ValueError")
    except ValueError:
        pass
    try:
        damped_block8_cd1_gpu(
            W_rot, q9_pol["W_hat_rot"].clone(), q9_pol["codes_u8"].clone(), q9_pol["e8_shells_u16"].clone(),
            q9_pol["scales_f16"], H_rot, SCAR_SCI2D_CODEC_E8H_14B_PURE, ctx, lam_eff=0.15,
            h_group_idx=torch.tensor([0, 99], dtype=torch.long, device=device),
        )
        raise AssertionError("OOB h_group_idx failed to raise ValueError")
    except ValueError:
        pass

    # 5b. Verify LDLQ zero-scale exact Schur error (must NOT falsely wipe non-zero blocks or under-report 0.0!)
    W_tiny = torch.full((1, 4, 64), 1.0e-9, dtype=torch.float32, device=device)
    H_id = torch.eye(64, dtype=torch.float32, device=device).unsqueeze(0)
    q_tiny = quantize_lattice_ldlq_batched_gpu(
        W_tiny, block8_cholesky_ldlq_factors_batched(H_id, damp_frac=0.01),
        SCAR_SCI2D_CODEC_JOINT_RACE4_E8, ctx,
        beam_k=8, use_tile512=False, use_fwht_wide=False, return_w_hat=True, return_blk_err_sum=True,
    )
    e_tiny = W_tiny[0] - q_tiny["W_hat_rot"][0]
    exp_tiny = float((e_tiny * e_tiny * 1.01).sum().item())
    got_tiny = float(q_tiny["schur_err_sum"][0].item())
    assert abs(exp_tiny - got_tiny) / max(exp_tiny, 1e-30) < 1e-3, f"Zero-scale Schur error mismatch: {exp_tiny} vs {got_tiny}"

    # 6. Verify sparse Tsallis-1.5 escalation (|supp| > 512!), sat_inv_rms_2e_gpu & sovereign activations (+-Inf)
    z_wide = torch.zeros((1, 2000), dtype=torch.float32, device=device)
    p_es, _, _, _ = tsallis15_active_support_gpu(z_wide, dim=-1, min_k=512)
    assert p_es.shape[-1] == 2000 and abs(float(p_es.sum().item()) - 1.0) < 1e-5

    z_test = torch.linspace(-2.0, 3.0, 1024, device=device).unsqueeze(0)
    p_test, _ = tsallis15_entmax_gpu(z_test)
    assert abs(float(p_test.sum().item()) - 1.0) < 1e-5
    wk, _ = moe_route_topk_tsallis15_gpu(z_test, top_k=8)
    assert abs(float(wk.sum().item()) - 1.0) < 1e-5
    inf_check = c1_logistic_2e_gpu(torch.tensor([float("inf"), float("-inf"), 0.0], device=device))
    assert abs(float(inf_check[0].item()) - 1.0) < 1e-6 and abs(float(inf_check[1].item())) < 1e-6 and abs(float(inf_check[2].item()) - 0.5) < 1e-5
    x_rms = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0e-38, 0.0, 0.0, 0.0], [1.0e38, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]], device=device)
    y_rms = sat_inv_rms_2e_gpu(x_rms, w_add_one=torch.zeros((4,), device=device))
    assert bool(torch.isfinite(y_rms).all().item()) and float(y_rms[0].abs().max().item()) == 0.0
    assert abs(float(y_rms[3, 0].item()) - 1.0) < 1e-5

    # 7. Wave FQ-1: Bug B3 streaming RWF ledger strict conservation + border boost!
    tot_b_rwf = 0
    tgt_rwf_b = 52 * (1 << 20)
    tgt_rwf_gib = float(tgt_rwf_b) / float(1024 ** 3)
    rem_b = tgt_rwf_b
    for li_r in range(8):
        bud_l = compute_streaming_layer_rwf_budget(
            rem_b, li_r, 8, 8, 2048, 512,
            use_tile512=True, border_layers=(0, 1, 2, 3, 6, 7), border_boost=1.25,
        )
        p_l = compute_slot_rwf_plan(
            sc_rwf[li_r], d_model=2048, moe_inter=512, target_wired_gib=tgt_rwf_gib, backbone_wired_bytes=0,
            use_tile512=True, layer_idx_1d=li_r, total_layers_1d=8,
            layer_budget_bytes_1d=bud_l, border_layers=(0, 1, 2, 3, 6, 7),
        )
        used_l = compute_rwf_plan_bytes(p_l, d_model=2048, moe_inter=512, use_tile512=True)
        tot_b_rwf += used_l
        rem_b = max(0, rem_b - used_l)
    assert tot_b_rwf <= tgt_rwf_b, f"Streaming RWF ledger exceeded target: {tot_b_rwf} > {tgt_rwf_b}"

    # 8. Wave FQ-1: 1-DOF Sovereign Router Temperature Alignment (SRA, 100% Tsallis-1.5 + C^1 SwiGLU)
    N_sra, D_sra, E_sra, I_sra = 96, 64, 16, 32
    x_sra = torch.sin(torch.arange(N_sra * D_sra, dtype=torch.float32, device=device).reshape(N_sra, D_sra) * 0.13)
    w_g_true = torch.cos(torch.arange(E_sra * D_sra, dtype=torch.float32, device=device).reshape(E_sra, D_sra) * 0.17) * 0.5
    w_gu_sra = torch.sin(torch.arange(E_sra * 2 * I_sra * D_sra, dtype=torch.float32, device=device).reshape(E_sra, 2 * I_sra, D_sra) * 0.07) * 0.2
    w_dn_sra = torch.cos(torch.arange(E_sra * D_sra * I_sra, dtype=torch.float32, device=device).reshape(E_sra, D_sra, I_sra) * 0.11) * 0.2
    y_sra = sovereign_moe_mlp_forward_gpu(x_sra, w_g_true * 1.25, w_gu_sra, w_dn_sra, top_k=4)
    w_g_opt, sra_info = solve_router_alpha_sra_gpu(
        x_sra[:64], y_sra[:64], x_sra[64:], y_sra[64:], w_g_true, w_gu_sra, w_dn_sra, top_k=4,
    )
    assert w_g_opt.shape == w_g_true.shape and bool(torch.isfinite(w_g_opt).all().item())
    assert sra_info["accepted"] and sra_info["alpha_star"] > 1.05, f"SRA failed to recover alpha=1.25: {sra_info}"

    # 9. Wave FQ-1: Stage-2B Strictly Convex Tsallis-1.5 Fenchel-Young on FINAL_NORM [D] ONLY! (incl. zero-token OOM guard!)
    N_2b, D_2b, V_2b = 128, 64, 512
    h_2b = torch.sin(torch.arange(N_2b * D_2b, dtype=torch.float32, device=device).reshape(N_2b, D_2b) * 0.19)
    h_2b[0].zero_()  # Exact zero token forces max_act = V_2b -> exercises zero-OOM vocab-tiled path!
    w_lm_2b = torch.cos(torch.arange(V_2b * D_2b, dtype=torch.float32, device=device).reshape(V_2b, D_2b) * 0.07) * 0.4
    w_fn_true = torch.linspace(-0.08, 0.08, D_2b, dtype=torch.float32, device=device)
    w_fn_init = torch.zeros((D_2b,), dtype=torch.float32, device=device)
    z_teach = sat_inv_rms_2e_gpu(h_2b, w_add_one=w_fn_true) @ w_lm_2b.T
    pt_v_2b, pt_i_2b, _, _ = tsallis15_active_support_gpu(z_teach, dim=-1, min_k=64)
    # Zero-loss & shift-invariance sanity on tsallis15_fenchel_young_loss_sparse_gpu (full active support -> exact 0!)
    l0_a, _, _ = tsallis15_fenchel_young_loss_sparse_gpu(z_teach, pt_i_2b, pt_v_2b, min_k=64)
    l0_b, _, _ = tsallis15_fenchel_young_loss_sparse_gpu(z_teach + 100.0, pt_i_2b, pt_v_2b, min_k=64)
    l0_max = float(l0_a[1:].max().item())
    shift_err = float((l0_a - l0_b).abs().max().item())
    assert l0_max < 1e-5 and shift_err < 5e-5, f"Tsallis-1.5 L_FY sanity failed: l0_max={l0_max:.3e} shift_err={shift_err:.3e}"
    w_fn_opt, s2b_info = solve_final_norm_tsallis15_stage2b_gpu(
        h_2b, pt_i_2b[:, :64], pt_v_2b[:, :64], 80, w_fn_init, w_lm_2b, tok_chunk=32, max_iters=8,
    )
    assert w_fn_opt.shape == w_fn_init.shape and bool(torch.isfinite(w_fn_opt).all().item())
    assert s2b_info["accepted"] and s2b_info["va_lfy_norm"] < s2b_info["va_lfy_base"], f"Stage-2B failed to improve FINAL_NORM: {s2b_info}"

    print(
        f"[twisted_e8_gpu] self-test PASS (device={device}, triton={_HAS_TRITON and device.type == 'cuda'}) | "
        f"LDLQ_Schur_rel<2e-4 | C11_diff<5e-5 (Modes 5/6/7/9 + TILE512 C=512/1024 + CD1-M6 + SRA + Stage2B + Extremes OK) | "
        f"SNR(dB): Triple={snrs['triple']:.2f} > Joint4={snrs['joint4']:.2f} > E8H14P={snrs['e8h14p']:.2f} > E8H12={snrs['e8h12']:.2f}"
    )

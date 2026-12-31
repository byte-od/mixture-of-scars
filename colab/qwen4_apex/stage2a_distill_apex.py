#!/usr/bin/env python3
"""
colab/qwen4_apex/stage2a_distill_apex.py

Colab A100 (40 GB / 80 GB) & G4 (96 GB) Stage-2A Sovereign Post-Backprop Refinement
for Compact v3 (`E8H_12B` / `E8H_14B_PURE` / `JOINT_RACE4` + `SCALE_TILE512`) & Apex `.qw4.scar` containers:

  - ZERO HF BF16 teacher loaded (Peak VRAM < 6 GiB, Peak RAM < 18 GiB -> works on A100 40GB/80GB & G4!)
  - True read-only zero-copy `scar_mmap_open(..., verify_crc=1)` + tracked `memoryview_at` via `Qw4MmapViewCtx`
    AND full C11 Law-1 + CRC32 validation of EVERY inner `SC2DSCAR v2` expert blob & raw tensor before use!
  - 100% @torch.no_grad(), ZERO STE, ZERO Softmax, ZERO SiLU, ZERO code flipping:
      * All discrete lattice codes & aux metadata (`c1/c2/c3`, `oi`, `h4`, `rot_sel`) stay 100% FROZEN!
      * Honors exact disjoint `val_start_idx[l]` from Stage-1 calibration (zero train/val leakage!).
      * Pass 2A (Routed `down_proj`, strongly overdetermined, Wave-5 `QO-5`):
          - Exact `w_e^2`-weighted objective with unit-RMS normalization & Kish `n_eff_2a` cold guard (`+95%` unseen MSE drop).
          - Under `SCALE_TILE512` (`cols == 512`, `n_eff_2a >= 16`): 1-DOF/row exact ridge factored into Law-1-safe
            `(row_m_f16, row_exp2, tile_scale_f16)` (`~22` bits precision, clamp `[0.70, 1.40]`).
          - Under Block-64 (`n_eff_2a >= scale_solver_min_tokens`): closed-form joint `[bpr x bpr]` FP16 scale solve.
      * Pass 2B (`shared_expert.down_proj`, ~3,276 train anchors = 6.4x overdetermined, Wave-5 `H-5D`):
          - FP64 thin-SVD + zero-cancellation GCV ridge absorption of layer routed-expert residuals into
            `shared_expert.down_proj` (with `0.15` Frobenius trust-region cap), auto-detecting Stage-1
            `(scar_rank, int4_scar, num_spikes, fwht_wide)`: re-encodes `r=0, sp=0` Wave-5 checkpoints via
            GPU `quantize_int4_blk64_ldlq_gpu` on train-only `H_sh_tr` + Kish `n_eff_oas` (preserving C11
            `encode_extended_sc2d` for legacy `r=8` checkpoints) and evaluating the REAL C11-decoded blob!
      * 4-Way Unseen Validation Gate across `(Stage-1 verbatim, 2A-only, 2B-only, 2A+2B)` on `tok >= val_start`:
        commits strictly the lowest post-quantization MSE `< 0.9999 * mse_base`, or copies verbatim zero-copy!
  - 100% Law-1 + CRC32 re-sealed and verified via `libscar_codec.so`!

Strictly isolated outside `native/`.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import struct
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import torch

from scar_codec_bridge import (
    DISTILL_ANCHORS_FILE,
    FINAL_HEAD_TSALLIS15_FILE,
    GPU_LATTICE_ALLOWED_SUBFLAGS,
    GPU_LATTICE_CODEC_MODES,
    SCAR_APEX_COL_IMP_ALPHA_F32,
    SCAR_MOE_PROJ_DOWN,
    SCAR_MOE_PROJ_GATE_UP,
    SCAR_MOE_PROJ_SHARED_DOWN,
    SCAR_MOE_PROJ_SHARED_GATE,
    SCAR_MOE_PROJ_SHARED_UP,
    SCAR_QW4_ROOT_LAYER,
    SCAR_QW4_SUB_EMBED_TOKENS,
    SCAR_QW4_SUB_FINAL_NORM,
    SCAR_QW4_SUB_LM_HEAD,
    SCAR_QW4_SUB_MOE_GATE,
    SCAR_QW4_SUB_MOE_SHARED_GATE,
    SCAR_QW4_SUB_MOE_SLAB,
    SCAR_QW4_TKIND_LAYER_MOE_SLAB,
    SCAR_QW4_TKIND_RAW_FP16,
    SCAR_QW4_TKIND_RAW_FP32,
    SCAR_QW4_TKIND_SC2D_BLOB,
    SCAR_SCI2D_CODEC_INT4_BLK64,
    SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ,
    SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16,
    SCAR_SCI2D_SUBFLAG_FP16_SCALES,
    SCAR_SCI2D_SUBFLAG_FWHT_WIDE,
    SCAR_SCI2D_SUBFLAG_INT4_SCAR,
    SCAR_SCI2D_SUBFLAG_RAW_BYPASS,
    SCAR_SCI2D_SUBFLAG_SCALE_TILE512,
    BytesLike,
    Qw4MmapViewCtx,
    Qw4StreamWriterCtx,
    ScarCodecLib,
    ScarMoeExpertEntry,
    ScarMoeSlabHeaderV1,
    assert_forged_qw4_rejected,
    backup_files_to_drive,
    purge_hf_hub_cache,
    scar_sci2d_fwht_wide_width,
    validate_moe_slab_hdr_shapes,
    validate_moe_slab_structure,
    verify_drive_mount,
)
from twisted_e8_gpu import (
    _sanitize_f32_c11,
    build_lattice_gpu_ctx,
    build_sc2d_rademacher_signs_gpu,
    c1_logistic_2e_gpu,
    c1_swiglu_2e_gpu,
    c1_swiglu_packed_2e_gpu,
    decode_lattice_unscaled_q_gpu,
    extract_head_tsallis15_targets_gpu,
    moe_route_topk_tsallis15_gpu,
    quantize_int4_blk64_ldlq_gpu,
    reconstruct_lattice_weight_gpu,
    sat_inv_rms_2e_gpu,
    scale_solver_min_tokens,
    solve_final_norm_tsallis15_stage2b_gpu,
    solve_frozen_codes_joint_scales_gpu,
    solve_frozen_codes_tile512_row_scales_gpu,
    sovereign_shared_mlp_forward_gpu,
    TILE512_ROW_SCALE_MIN_TOKENS,
    tsallis15_active_support_gpu,
    unscale_2e_f16_gpu,
    verify_gpu_math_against_c11,
    verify_gpu_math_smoke_against_c11,
)

_SLAB_HDR_BYTES = ctypes.sizeof(ScarMoeSlabHeaderV1)
_SLAB_ENT_BYTES = ctypes.sizeof(ScarMoeExpertEntry)


@torch.no_grad()
def _from_ro_buffer(buf: Any, dtype: torch.dtype) -> torch.Tensor:
    """Zero-copy read-only buffer view into PyTorch (callers never mutate in-place)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(buf, dtype=dtype)


@torch.no_grad()
def _unpack_sc2d_lattice_fields(
    hdr: Dict[str, Any],
    blob_mv: BytesLike,
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """
    Zero-copy slice unpack of a C11 Law-1-validated GPU-lattice SC2DSCAR v2 blob (Modes 3..9, Block-64 & SCALE_TILE512!):
      - Uses exact `hdr["scales_count"]` (NEVER `nb * 2`, fixing 8x OOB on `SCALE_TILE512`!).
      - Checks Gate-G0 negative FP16 scale sentinels ON CPU BEFORE uploading (0 GPU syncs!).
      - Uploads `[deq_offset : span_end]` in 1 SINGLE H2D copy and retains `row_m_i16`/`row_e_i16` when `is_tile512`.
    Returns `None` if a Gate-G0 sentinel is present (caller falls back to C11 `codec.decode_sc2d`).
    """
    R, C, bpr = int(hdr["rows"]), int(hdr["cols"]), int(hdr["bpr"])
    nb = int(hdr["num_blocks"])
    sc_cnt = int(hdr["scales_count"])
    n_sc_row = sc_cnt // R
    is_tile512 = (int(hdr["subflags2d"]) & SCAR_SCI2D_SUBFLAG_SCALE_TILE512) != 0
    cs = int(hdr["code_stride"])
    deq = int(hdr["deq_offset"])

    sc_off = int(hdr["scales_offset"])
    scales_mv = blob_mv[sc_off:sc_off + sc_cnt * 2]
    scales_cpu = _from_ro_buffer(scales_mv, dtype=torch.int16)
    if bool((scales_cpu < 0).any().item()):
        return None

    row_m_mv = blob_mv[deq:deq + R * 2]
    row_e_mv = blob_mv[deq + R * 2:deq + R * 4]
    col_m_mv = blob_mv[deq + R * 4:deq + R * 4 + C * 2]
    col_e_mv = blob_mv[deq + R * 4 + C * 2:deq + R * 4 + C * 4]
    c_off = int(hdr["codes_offset"])
    codes_mv = blob_mv[c_off:c_off + nb * cs]
    sh_off = int(hdr["shells_offset"])
    rot_mv = blob_mv[sh_off:sh_off + nb * 2] if sh_off > 0 else None

    span_end = max(
        deq + (R + C) * 4,
        c_off + nb * cs,
        (sh_off + nb * 2) if sh_off > 0 else 0,
        sc_off + sc_cnt * 2,
    )
    if c_off >= deq and sc_off >= deq and (sh_off == 0 or sh_off >= deq):
        raw_gpu = _from_ro_buffer(blob_mv[deq:span_end], dtype=torch.uint8).to(device)
        row_m_i16 = raw_gpu[0:R * 2].view(torch.int16).clone()
        row_e_i16 = raw_gpu[R * 2:R * 4].view(torch.int16).clone()
        col_m_i16 = raw_gpu[R * 4:R * 4 + C * 2].view(torch.int16)
        col_e_i16 = raw_gpu[R * 4 + C * 2:R * 4 + C * 4].view(torch.int16)
        codes_u8 = raw_gpu[c_off - deq:c_off - deq + nb * cs].reshape(R, bpr, cs)
        rot_i16 = (
            raw_gpu[sh_off - deq:sh_off - deq + nb * 2].view(torch.int16).reshape(R, bpr)
            if sh_off > 0 else None
        )
        scales_i16 = raw_gpu[sc_off - deq:sc_off - deq + sc_cnt * 2].view(torch.int16).reshape(R, n_sc_row).clone()
    else:
        row_m_i16 = _from_ro_buffer(row_m_mv, dtype=torch.int16).to(device)
        row_e_i16 = _from_ro_buffer(row_e_mv, dtype=torch.int16).to(device)
        col_m_i16 = _from_ro_buffer(col_m_mv, dtype=torch.int16).to(device)
        col_e_i16 = _from_ro_buffer(col_e_mv, dtype=torch.int16).to(device)
        codes_u8 = _from_ro_buffer(codes_mv, dtype=torch.uint8).reshape(R, bpr, cs).to(device)
        rot_i16 = _from_ro_buffer(rot_mv, dtype=torch.int16).reshape(R, bpr).to(device) if rot_mv is not None else None
        scales_i16 = scales_cpu.reshape(R, n_sc_row).to(device)

    row_scale = _sanitize_f32_c11(unscale_2e_f16_gpu(row_m_i16, row_e_i16, dtype=torch.float32))
    col_scale = _sanitize_f32_c11(unscale_2e_f16_gpu(col_m_i16, col_e_i16, dtype=torch.float32))

    return {
        "hdr": hdr,
        "is_tile512": is_tile512,
        "row_m_mv": row_m_mv, "row_e_mv": row_e_mv, "col_m_mv": col_m_mv, "col_e_mv": col_e_mv,
        "codes_mv": codes_mv, "rot_mv": rot_mv,
        "row_m_i16": row_m_i16 if is_tile512 else None,
        "row_e_i16": row_e_i16 if is_tile512 else None,
        "row_scale": row_scale, "col_scale": col_scale,
        "codes_u8": codes_u8, "rot_i16": rot_i16, "scales_i16": scales_i16,
    }


@torch.no_grad()
def _decode_expert_matrix_gpu(
    codec: ScarCodecLib,
    blob_mv: BytesLike,
    hdr: Dict[str, Any],
    ctx: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """
    Decode ANY Law-1-validated expert SC2DSCAR v2 blob onto GPU (Modes 3..9 + Block-64 & SCALE_TILE512!):
      - Fast GPU path strictly gated on: GPU lattice mode (3..9), `scar_rank == 0`, `num_spikes == 0`,
        `(cols % 64) == 0`, `BILATERAL_DEQ | FP16_SCALES` present, NO unsupported subflags,
        valid `FWHT_WIDE` width (if set), and non-G0 (`>= 0`) scales.
      - Safe C11 `codec.decode_sc2d` fallback for everything else so baseline `y_cur_old` NEVER drops experts!
    """
    sf = int(hdr["subflags2d"])
    use_fw = (sf & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0
    fw = scar_sci2d_fwht_wide_width(int(hdr["cols"])) if use_fw else 64
    is_clean_lat = (
        int(hdr["codec_mode"]) in GPU_LATTICE_CODEC_MODES
        and int(hdr["scar_rank"]) == 0
        and int(hdr["num_spikes"]) == 0
        and int(hdr["cols"]) > 0
        and (int(hdr["cols"]) % 64) == 0
        and fw > 0
        and (sf & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) != 0
        and (sf & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0
        and (sf & ~GPU_LATTICE_ALLOWED_SUBFLAGS) == 0
    )
    if not is_clean_lat:
        arr, r, c = codec.decode_sc2d(blob_mv)
        return torch.frombuffer(arr, dtype=torch.float32).to(device).reshape(r, c), None, None, None, 64

    f = _unpack_sc2d_lattice_fields(hdr, blob_mv, device)
    if f is None:
        arr, r, c = codec.decode_sc2d(blob_mv)
        return torch.frombuffer(arr, dtype=torch.float32).to(device).reshape(r, c), None, None, None, 64

    rad = build_sc2d_rademacher_signs_gpu(int(hdr["cols"]), fw, use_fw, device, codec=codec)
    Q_lat = decode_lattice_unscaled_q_gpu(f["codes_u8"], f["rot_i16"], int(hdr["codec_mode"]), ctx)
    W_mat = reconstruct_lattice_weight_gpu(
        Q_lat, f["scales_i16"], f["row_scale"], f["col_scale"], rad, fw, is_tile512=f["is_tile512"]
    )
    f.pop("codes_u8", None)
    f.pop("rot_i16", None)
    return W_mat, f, Q_lat, rad, fw


@torch.no_grad()
def _solve_shared_down_gcv_absorption(
    S_tr: torch.Tensor,          # [n_tr, sh_inter] FP32 (shared SwiGLU * shared_gate_sig)
    Y_res_tr: torch.Tensor,      # [n_tr, D] FP32 residual (y_teach - y_cur) on train split
    W_sd0: torch.Tensor,         # [D, sh_inter] FP32 current Stage-1 shared_expert.down_proj
    max_rel_frob: float = 0.15,  # Strict Frobenius trust-region ceiling ||Delta_W||_F <= 0.15 * ||W_sd0||_F
    svd_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Optional[torch.Tensor]:
    """
    Stage-2A Pass 2B: Strongly Overdetermined FP64 Thin-SVD + Zero-Cancellation GCV Ridge Absorption
    of routed-expert quantization residuals into `shared_expert.down_proj` (`~3,276` train tokens = 6.4x overdetermined!):
      - Exact zero-cancellation perpendicular energy: `R_perp_sq = max(0, ||Y_res||_F^2 - ||U^T Y_res||_F^2)`.
      - Scans 13 log-spaced GCV ridges `lam in [1e-4, 1e+2] * mean(sig^2)` to choose optimal shrinkage automatically.
      - Caps `||Delta_W||_F <= max_rel_frob * ||W_sd0||_F` to protect OOD generalization!
    Returns candidate `W_sd_new [D, sh_inter]` FP32, or `None` if underdetermined / degenerate.
    """
    n_tr, sh_inter = int(S_tr.shape[0]), int(S_tr.shape[1])
    if n_tr < max(sh_inter + 64, 128):
        return None
    Y64 = _sanitize_f32_c11(Y_res_tr).to(torch.float64)
    W0_64 = _sanitize_f32_c11(W_sd0).to(torch.float64)

    if svd_cache is not None:
        U, sig, Vh = svd_cache
    else:
        S64 = _sanitize_f32_c11(S_tr).to(torch.float64)
        U, sig, Vh = torch.linalg.svd(S64, full_matrices=False)
    sig2 = sig * sig
    s2_mean = float(sig2.mean().item())
    if not math.isfinite(s2_mean) or s2_mean <= 1.0e-24:
        return None

    UtY = U.T @ Y64  # [sh_inter, D]
    y_norm2 = float((Y64 * Y64).sum().item())
    uty_row_n2 = (UtY * UtY).sum(dim=-1)  # [sh_inter]
    r_perp_sq = max(0.0, y_norm2 - float(uty_row_n2.sum().item()))

    best_gcv = float("inf")
    best_lam = s2_mean
    for exp10 in (-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
        lam = s2_mean * (10.0 ** exp10)
        denom = sig2 + lam
        shrink = sig2 / denom
        tr_i_h = float(n_tr) - float(shrink.sum().item())
        if tr_i_h <= 1.0:
            continue
        one_m = lam / denom  # cancellation-free exact 1 - sig^2 / (sig^2 + lam)
        rss = r_perp_sq + float((one_m * one_m * uty_row_n2).sum().item())
        gcv = rss / (tr_i_h * tr_i_h)
        if math.isfinite(gcv) and gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam

    if not math.isfinite(best_gcv):
        return None
    coeff = sig / (sig2 + best_lam)  # [sh_inter]
    delta_w64 = (UtY.T * coeff.unsqueeze(0)) @ Vh  # [D, sh_inter]
    if not bool(torch.isfinite(delta_w64).all().item()):
        return None

    w0_n = float(torch.linalg.vector_norm(W0_64).item())
    dw_n = float(torch.linalg.vector_norm(delta_w64).item())
    if dw_n <= 1.0e-12 or w0_n <= 1.0e-12:
        return None
    max_dw = float(max_rel_frob) * w0_n
    if dw_n > max_dw:
        delta_w64.mul_(max_dw / dw_n)

    return _sanitize_f32_c11((W0_64 + delta_w64).to(torch.float32))


@torch.no_grad()
def _reencode_shared_down_matching_stage1(
    codec: ScarCodecLib,
    W_sd_cand: torch.Tensor,
    hdr_sd: Dict[str, Any],
    imp_col: Optional[torch.Tensor],
    H_phys_opt: Optional[torch.Tensor] = None,
    n_eff_oas: Optional[float] = None,
) -> Tuple[bytearray, torch.Tensor]:
    """
    Re-encode candidate `shared_expert.down_proj` matching Stage-1's exact `(codec, fp16_scales, scar_rank,
    int4_scar, spikes, fwht_wide)` & return the REAL C11-decoded weight:
      - Wave-5 `H-5D` (`rank == 0, n_sp == 0`): re-encodes via single-source GPU `quantize_int4_blk64_ldlq_gpu`
        (`CS(0.75, 0.25)`, `max_fb_energy=0.50`, OAS + Schur with exact Kish `n_eff_oas`), preserving the full
        `+7.53 dB` Stage-1 gain while unlocking Pass 2B GCV absorption!
      - Legacy checkpoints (`rank > 0` or `n_sp > 0`): preserves C11 `encode_extended_sc2d` verbatim.
    """
    r_sd, c_sd = int(W_sd_cand.shape[0]), int(W_sd_cand.shape[1])
    cm_sd = int(hdr_sd["codec_mode"])
    if cm_sd != SCAR_SCI2D_CODEC_INT4_BLK64:
        raise ValueError(f"Pass 2B expects INT4_BLK64 shared_expert.down_proj, got codec_mode={cm_sd}")
    sf = int(hdr_sd["subflags2d"])
    rank = int(hdr_sd["scar_rank"])
    use_fp16_sc = 1 if (sf & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0 else 0
    use_i4_scar = 1 if (sf & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0 else 0
    use_fw = 1 if (sf & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0 else 0
    use_bi = 1 if (sf & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) != 0 else 0
    n_sp = int(hdr_sd["num_spikes"])
    if (
        rank == 0 and n_sp == 0 and use_fp16_sc == 1 and use_bi == 1
        and (c_sd % 64) == 0 and H_phys_opt is not None
        and bool((torch.isfinite(H_phys_opt).all() & (torch.diagonal(H_phys_opt).to(torch.float64).mean() > 1.0e-30)).item())
    ):
        blob, _ = quantize_int4_blk64_ldlq_gpu(
            W_sd_cand, H_phys_opt, codec, W_sd_cand.device,
            damp_frac=0.10, max_fb_energy=0.50, use_fwht_wide=bool(use_fw),
            polish_col_scales=True, ruiz_gamma=0.75, col_imp_alpha=0.25, n_eff_oas=n_eff_oas,
        )
    else:
        w_cpu = W_sd_cand.detach().cpu().to(torch.float32).contiguous()
        imp_cpu = imp_col.detach().cpu().to(torch.float32).contiguous() if imp_col is not None else None
        blob = codec.encode_extended_sc2d(
            w_cpu, r_sd, c_sd, cm_sd,
            use_fp16_scales=use_fp16_sc, use_e8_multishell=0, use_fwht_wide=use_fw,
            scar_rank=rank, use_int4_scar=use_i4_scar, num_col_spikes=n_sp,
            col_importance_opt=imp_cpu,
            col_imp_alpha=SCAR_APEX_COL_IMP_ALPHA_F32 if imp_cpu is not None else 0.0,
            coupled_scar_passes=2 if rank > 0 else 1,
        )
    arr_dec, dr, dc = codec.decode_sc2d(blob)
    W_dec = torch.frombuffer(arr_dec, dtype=torch.float32).to(W_sd_cand.device).reshape(dr, dc)
    return blob, W_dec


@torch.no_grad()
def _process_moe_slab_stage2a(
    codec: ScarCodecLib,
    mv: Qw4MmapViewCtx,
    writer: Qw4StreamWriterCtx,
    pack_pool: ThreadPoolExecutor,
    write_pool: ThreadPoolExecutor,
    pending_writes: List[Future],
    td: Any,
    l_idx: int,
    L: int,
    D: int,
    E: int,
    K: int,
    x_anc: torch.Tensor,
    y_anc: torch.Tensor,
    val_start_opt: Optional[int],
    gate_td: Any,
    shared_gate_td: Optional[Any],
    ctx: Dict[str, Any],
    ridge_scales: float,
    enable_shared_absorb: bool,
    device: torch.device,
) -> Tuple[int, int, int, int]:
    """
    Isolated-scope per-layer `LayerMoESlab` Stage-2A refinement:
      - Validates slab header/bounds/duplicate entries via single-source `validate_moe_slab_structure` AND every
        inner `SC2DSCAR v2` blob (all E experts + shared) in parallel on `pack_pool` + checks shapes!
      - Honors exact disjoint `val_start_opt` from Stage-1 calibration (zero train/val leakage!).
      - Pass 2A (Wave-5 `QO-5`): `w_e^2`-weighted refinement of clean GPU-lattice `down_proj` with Kish `n_eff_2a`
        guard (1-DOF row-scale rescue on `SCALE_TILE512` `cols==512, n_eff_2a>=16`; joint `[bpr x bpr]` solve on
        Block-64 `n_eff_2a>=scale_solver_min_tokens`).
      - Pass 2B (Wave-5 `H-5D`): FP64 thin-SVD GCV residual absorption into `shared_expert.down_proj`, re-encoded via
        GPU `quantize_int4_blk64_ldlq_gpu` on train-only `H_sh_tr` (`r=0, sp=0`) or C11 fallback (`r>0`), evaluated
        AFTER real C11 decode!
      - 4-Way Unseen Validation Gate across `(base, 2A-only, 2B-only, 2A+2B)`: commits strictly the lowest held-out
        MLP MSE `< 0.9999 * mse_base`, or copies Stage-1 slab verbatim zero-copy!
    Returns `(did_refine_layer, refined_experts_count, shared_absorbed_flag, lattice_experts_seen)`.
    """
    off = int(td.byte_offset)
    blen = int(td.byte_len)
    sub_id = int(td.sub_id)
    kind = int(td.kind)
    tl = time.perf_counter()

    slab_mv = mv.memoryview_at(off, blen)
    blob_map: Dict[Tuple[int, int], BytesLike] = {}
    exp_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any], torch.Tensor, torch.Tensor, int, int, int, int]] = {}
    hdr_futs: Dict[Tuple[int, int], Any] = {}
    cand_futs: Dict[int, Any] = {}
    b_gu: Optional[BytesLike] = None
    b_dn: Optional[BytesLike] = None
    f_dn: Optional[Dict[str, Any]] = None
    f_dn_e: Optional[Dict[str, Any]] = None
    lat_seen = 0
    try:
        sh, entries_meta, blob_map = validate_moe_slab_structure(codec, slab_mv, l_idx, E)

        xf = _sanitize_f32_c11(x_anc.to(device=device, dtype=torch.float32))
        yf = _sanitize_f32_c11(y_anc.to(device=device, dtype=torch.float32))
        N_anc = int(xf.shape[0])
        if val_start_opt is not None and 32 <= int(val_start_opt) <= N_anc - 16:
            n_tr = int(val_start_opt)
        else:
            n_tr = N_anc - max(32, N_anc // 5)
            print(
                f"  [Stage 2A] WARNING L{l_idx:02d}: val_start_idx={val_start_opt} missing/out-of-range for N={N_anc}; "
                f"falling back to internal 80/20 split (n_tr={n_tr}) — verify Stage-1 calibration split!"
            )

        if int(gate_td.kind) != SCAR_QW4_TKIND_RAW_FP16 or int(gate_td.rows) != E or int(gate_td.cols) != D:
            raise ValueError(f"Layer {l_idx}: unexpected moe_gate shape/kind ({gate_td.rows}x{gate_td.cols}, kind={gate_td.kind})")
        g_mv = mv.memoryview_at(int(gate_td.byte_offset), int(gate_td.byte_len))
        try:
            codec.validate_raw_tensor_bytes(g_mv, E, D, SCAR_QW4_TKIND_RAW_FP16)
            wg = _from_ro_buffer(g_mv, dtype=torch.float16).reshape(E, D).to(device=device, dtype=torch.float32)
        finally:
            g_mv.release()

        topk_w, topk_i = moe_route_topk_tsallis15_gpu(xf @ wg.T, K)
        sum_w2_tok = (topk_w * topk_w).sum(dim=-1).clamp_min(1.0e-6)

        # Parallel C11 Law-1 + CRC32 pre-validation + V1=0 codec-gate enforcement of EVERY SC2DSCAR v2 blob in the slab!
        hdr_futs = {key: pack_pool.submit(codec.parse_sc2d_header, b_mv, True) for key, b_mv in blob_map.items()}
        hdr_map: Dict[Tuple[int, int], Dict[str, Any]] = {key: fut.result() for key, fut in hdr_futs.items()}
        hdr_futs.clear()
        for key, h_ent in hdr_map.items():
            codec.assert_qw4_codec_enabled(int(h_ent["codec_mode"]), f"Layer {l_idx} LayerMoESlab{key}")
        validate_moe_slab_hdr_shapes(hdr_map, l_idx, D, E, has_shared_opt=int(sh.has_shared))

        y_base = torch.zeros_like(yf)
        S_sh_all: Optional[torch.Tensor] = None
        Wd_s0: Optional[torch.Tensor] = None
        sh_imp_col: Optional[torch.Tensor] = None
        sh_g2_tr: float = float(n_tr)
        sh_neff_tr: float = float(n_tr)
        has_shared_trip = (
            (E, SCAR_MOE_PROJ_SHARED_GATE) in blob_map
            and (E, SCAR_MOE_PROJ_SHARED_UP) in blob_map
            and (E, SCAR_MOE_PROJ_SHARED_DOWN) in blob_map
        )
        if has_shared_trip:
            wg_s, r_s, c_s = codec.decode_sc2d(blob_map[(E, SCAR_MOE_PROJ_SHARED_GATE)])
            wu_s, _, _ = codec.decode_sc2d(blob_map[(E, SCAR_MOE_PROJ_SHARED_UP)])
            wd_s, _, _ = codec.decode_sc2d(blob_map[(E, SCAR_MOE_PROJ_SHARED_DOWN)])
            Wg_s = torch.frombuffer(wg_s, dtype=torch.float32).to(device).reshape(r_s, c_s)
            Wu_s = torch.frombuffer(wu_s, dtype=torch.float32).to(device).reshape(r_s, c_s)
            Wd_s0 = torch.frombuffer(wd_s, dtype=torch.float32).to(device).reshape(D, r_s)
            sw_sh = c1_swiglu_2e_gpu(xf @ Wg_s.T, xf @ Wu_s.T)
            if shared_gate_td is not None:
                if int(shared_gate_td.kind) != SCAR_QW4_TKIND_RAW_FP16 or int(shared_gate_td.rows) * int(shared_gate_td.cols) != D:
                    raise ValueError(f"Layer {l_idx}: unexpected shared_expert_gate shape/kind")
                sg_mv = mv.memoryview_at(int(shared_gate_td.byte_offset), int(shared_gate_td.byte_len))
                try:
                    codec.validate_raw_tensor_bytes(sg_mv, int(shared_gate_td.rows), int(shared_gate_td.cols), SCAR_QW4_TKIND_RAW_FP16)
                    w_sg = _from_ro_buffer(sg_mv, dtype=torch.float16).reshape(1, D).to(device=device, dtype=torch.float32)
                finally:
                    sg_mv.release()
                g_sh_all = c1_logistic_2e_gpu(xf @ w_sg.T)
                S_sh_all = sw_sh * g_sh_all
                g2_t = (g_sh_all[:n_tr] * g_sh_all[:n_tr]).to(torch.float64)
                sh_g2_tr, sh_g4_tr = torch.stack((g2_t.sum(), (g2_t * g2_t).sum())).cpu().tolist()
                sh_neff_tr = (
                    (sh_g2_tr * sh_g2_tr) / sh_g4_tr
                    if (math.isfinite(sh_g2_tr) and math.isfinite(sh_g4_tr) and sh_g2_tr > 0.0 and sh_g4_tr > 1.0e-30)
                    else 0.0
                )
            else:
                S_sh_all = sw_sh
                sh_g2_tr = float(n_tr)
                sh_neff_tr = float(n_tr)
            y_base = y_base + (S_sh_all @ Wd_s0.T)

        # Deterministic composite 3-bucket sort (`0=train-valid, 1=train-zero-w, 2=val`) -> ZERO boolean-mask syncs!
        flat_e = topk_i.reshape(-1)
        flat_t = torch.arange(N_anc, device=device).unsqueeze(1).expand(N_anc, K).reshape(-1)
        flat_w = topk_w.reshape(-1)
        bucket = torch.where(flat_t >= n_tr, 2, torch.where(flat_w > 1.0e-6, 0, 1))
        bkey = flat_e * 3 + bucket
        order = torch.argsort(bkey, stable=True)
        sorted_t = flat_t[order]
        sorted_w = flat_w[order]
        bcounts_cpu = torch.bincount(bkey, minlength=E * 3).reshape(E, 3).cpu().tolist()

        # Pass 1: Decode ALL active routed experts into y_cur_old
        y_cur_old = y_base.clone()
        cursor = 0
        for e_id, (n0, n1, n2) in enumerate(bcounts_cpu):
            cnt = n0 + n1 + n2
            if cnt == 0:
                continue
            tok_pos = sorted_t[cursor:cursor + cnt]
            w_e_tok = sorted_w[cursor:cursor + cnt]
            cursor += cnt
            if (e_id, SCAR_MOE_PROJ_GATE_UP) not in blob_map or (e_id, SCAR_MOE_PROJ_DOWN) not in blob_map:
                continue

            b_gu = blob_map[(e_id, SCAR_MOE_PROJ_GATE_UP)]
            b_dn = blob_map[(e_id, SCAR_MOE_PROJ_DOWN)]
            h_gu = hdr_map[(e_id, SCAR_MOE_PROJ_GATE_UP)]
            h_dn = hdr_map[(e_id, SCAR_MOE_PROJ_DOWN)]

            W_gu, _, _, _, _ = _decode_expert_matrix_gpu(codec, b_gu, h_gu, ctx, device)
            W_dn, f_dn, Q_lat, rad_dn, fw_dn = _decode_expert_matrix_gpu(codec, b_dn, h_dn, ctx, device)
            gu_out = xf[tok_pos] @ W_gu.T
            sw = c1_swiglu_packed_2e_gpu(gu_out)
            y_e_old = sw @ W_dn.T
            y_cur_old.index_add_(0, tok_pos, y_e_old * w_e_tok.unsqueeze(-1))
            del W_gu, W_dn, gu_out

            if f_dn is not None and Q_lat is not None and rad_dn is not None:
                lat_seen += 1
                is_t512 = bool(f_dn["is_tile512"])
                c_dn = int(h_dn["cols"])
                if is_t512 and c_dn == 512:
                    min_n0 = TILE512_ROW_SCALE_MIN_TOKENS
                elif is_t512:
                    min_n0 = scale_solver_min_tokens(int(h_dn["bpr"]) // 8, True)
                else:
                    min_n0 = scale_solver_min_tokens(int(h_dn["bpr"]), False)
                if n0 >= min_n0:
                    exp_cache[e_id] = (tok_pos, w_e_tok, sw, y_e_old, f_dn, Q_lat, rad_dn, fw_dn, n0, n0 + n1, n2)
            b_gu = b_dn = f_dn = None

        # Pass 2A: Routed `down_proj` frozen-code refinement (TILE512 1-DOF row-scale OR multi-tile/Block-64 joint solve)
        yf_tr, yf_val = yf[:n_tr], yf[n_tr:]
        y_tr_2a = y_cur_old[:n_tr].clone()
        y_val_2a = y_cur_old[n_tr:].clone()
        mse_base = float(((yf_val - y_cur_old[n_tr:]) ** 2).mean().item())
        accepted_gpu: List[Tuple[int, bool, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]] = []

        for e_id, (tok_pos, w_e_tok, sw, y_e_old, f_dn_e, Q_lat, rad_dn, fw_dn, n0, val_off, n2) in exp_cache.items():
            tp_tr = tok_pos[:n0]
            we_tr = w_e_tok[:n0]
            sw_tr = sw[:n0]
            ye_tr = y_e_old[:n0]

            proj_coeff = (we_tr / sum_w2_tok[tp_tr]).clamp_max(2.0).unsqueeze(-1)
            y_e_tgt = ye_tr + 0.5 * proj_coeff * (yf[tp_tr] - y_cur_old[tp_tr])

            # Wave-5 QO-5: Exact w_e^2-weighted Pass 2A (+95% unseen MSE drop!) with unit-RMS normalization & Kish n_eff_2a guard!
            we_clean = torch.nan_to_num(we_tr, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            w2_tr = (we_clean * we_clean).to(torch.float64)
            w2_s, w4_s = torch.stack((w2_tr.sum(), (w2_tr * w2_tr).sum())).cpu().tolist()
            n_eff_2a = (w2_s * w2_s) / w4_s if (math.isfinite(w2_s) and math.isfinite(w4_s) and w4_s > 1.0e-30) else 0.0
            is_t512 = bool(f_dn_e["is_tile512"])
            is_t512_512 = is_t512 and (int(f_dn_e["hdr"]["cols"]) == 512)
            if is_t512_512:
                if n_eff_2a < 16.0:
                    continue
            else:
                n_sc_e = (int(f_dn_e["hdr"]["bpr"]) // 8) if is_t512 else int(f_dn_e["hdr"]["bpr"])
                if n_eff_2a < float(scale_solver_min_tokens(n_sc_e, is_t512)):
                    continue
            w_norm = we_clean * torch.rsqrt((we_clean * we_clean).mean().clamp_min(1.0e-12))
            sw_tr_w = sw_tr * w_norm.unsqueeze(-1)
            y_e_tgt_w = y_e_tgt * w_norm.unsqueeze(-1)

            if is_t512_512:
                assert f_dn_e["row_m_i16"] is not None and f_dn_e["row_e_i16"] is not None
                rm_new, re_new, sc_new_i16, mse0, mse1 = solve_frozen_codes_tile512_row_scales_gpu(
                    Q_lat, f_dn_e["row_m_i16"], f_dn_e["row_e_i16"], f_dn_e["scales_i16"],
                    f_dn_e["col_scale"], rad_dn, fw_dn, sw_tr_w, y_e_tgt_w, ridge=ridge_scales,
                )
                if mse1 < mse0 * 0.999:
                    rs_new = _sanitize_f32_c11(unscale_2e_f16_gpu(rm_new, re_new, dtype=torch.float32))
                    W_dn_new = reconstruct_lattice_weight_gpu(
                        Q_lat, sc_new_i16, rs_new, f_dn_e["col_scale"], rad_dn, fw_dn, is_tile512=True
                    )
                    y_e_tr_new = sw_tr @ W_dn_new.T
                    y_tr_2a.index_add_(0, tp_tr, (y_e_tr_new - ye_tr) * we_tr.unsqueeze(-1))
                    if n2 > 0:
                        y_e_val_new = sw[val_off:] @ W_dn_new.T
                        y_val_2a.index_add_(
                            0, tok_pos[val_off:] - n_tr,
                            (y_e_val_new - y_e_old[val_off:]) * w_e_tok[val_off:].unsqueeze(-1),
                        )
                        del y_e_val_new
                    del W_dn_new, y_e_tr_new, rs_new
                    accepted_gpu.append((e_id, True, sc_new_i16.reshape(-1), rm_new, re_new, f_dn_e))
            else:
                sc_new_i16, mse0, mse1 = solve_frozen_codes_joint_scales_gpu(
                    Q_lat, f_dn_e["scales_i16"], f_dn_e["row_scale"], f_dn_e["col_scale"],
                    rad_dn, fw_dn, sw_tr_w, y_e_tgt_w, ridge=ridge_scales, is_tile512=is_t512,
                )
                if mse1 < mse0 * 0.999:
                    W_dn_new = reconstruct_lattice_weight_gpu(
                        Q_lat, sc_new_i16, f_dn_e["row_scale"], f_dn_e["col_scale"], rad_dn, fw_dn, is_tile512=is_t512
                    )
                    y_e_tr_new = sw_tr @ W_dn_new.T
                    y_tr_2a.index_add_(0, tp_tr, (y_e_tr_new - ye_tr) * we_tr.unsqueeze(-1))
                    if n2 > 0:
                        y_e_val_new = sw[val_off:] @ W_dn_new.T
                        y_val_2a.index_add_(
                            0, tok_pos[val_off:] - n_tr,
                            (y_e_val_new - y_e_old[val_off:]) * w_e_tok[val_off:].unsqueeze(-1),
                        )
                        del y_e_val_new
                    del W_dn_new, y_e_tr_new
                    accepted_gpu.append((e_id, False, sc_new_i16.reshape(-1), None, None, f_dn_e))

        mse_2a = float(((yf_val - y_val_2a) ** 2).mean().item()) if accepted_gpu else mse_base

        # Pass 2B: Strongly overdetermined FP64 Thin-SVD GCV residual absorption into `shared_expert.down_proj`
        # Computes FP64 thin SVD ONCE per layer and evaluates REAL C11 re-encode across BOTH 2B-only and 2A+2B!
        mse_2b_only = float("inf")
        blob_sd_2b_only: Optional[bytearray] = None
        mse_2a2b = float("inf")
        blob_sd_2a2b: Optional[bytearray] = None
        if enable_shared_absorb and has_shared_trip and S_sh_all is not None and Wd_s0 is not None:
            hdr_sd = hdr_map[(E, SCAR_MOE_PROJ_SHARED_DOWN)]
            S_tr = S_sh_all[:n_tr]
            S_val = S_sh_all[n_tr:]
            sh_inter = int(S_tr.shape[1])
            if int(S_tr.shape[0]) >= max(sh_inter + 64, 128) and int(hdr_sd["codec_mode"]) == SCAR_SCI2D_CODEC_INT4_BLK64:
                svd_cache_2b = torch.linalg.svd(_sanitize_f32_c11(S_tr).to(torch.float64), full_matrices=False)
                # Exact symmetric PSD train-only `H_sh_tr = (S_tr^T S_tr) / sum(g_sh^2)` in FP64 from cached SVD!
                _, sig_2b, Vh_2b = svd_cache_2b
                H_sh_tr = ((Vh_2b.T * ((sig_2b * sig_2b) / max(1.0e-12, sh_g2_tr))) @ Vh_2b).to(torch.float32)
                if int(hdr_sd["scar_rank"]) > 0 or int(hdr_sd["num_spikes"]) > 0:
                    sh_imp_col = torch.sqrt((S_tr * S_tr).mean(dim=0).clamp_min(1.0e-24))
                y_sh_val0 = S_val @ Wd_s0.T

                # Candidate (i): 2B-only (absorbs Stage-1 residual directly!)
                W_cand_b = _solve_shared_down_gcv_absorption(S_tr, yf_tr - y_cur_old[:n_tr], Wd_s0, svd_cache=svd_cache_2b)
                if W_cand_b is not None:
                    blob_sd_2b_only, W_dec_b = _reencode_shared_down_matching_stage1(
                        codec, W_cand_b, hdr_sd, sh_imp_col, H_phys_opt=H_sh_tr, n_eff_oas=sh_neff_tr,
                    )
                    y_val_2b = y_cur_old[n_tr:] + (S_val @ W_dec_b.T - y_sh_val0)
                    mse_2b_only = float(((yf_val - y_val_2b) ** 2).mean().item())
                    del W_cand_b, W_dec_b, y_val_2b

                # Candidate (ii): 2A+2B (absorbs post-2A residual when Pass 2A produced updates!)
                if accepted_gpu:
                    W_cand_ab = _solve_shared_down_gcv_absorption(S_tr, yf_tr - y_tr_2a, Wd_s0, svd_cache=svd_cache_2b)
                    if W_cand_ab is not None:
                        blob_sd_2a2b, W_dec_ab = _reencode_shared_down_matching_stage1(
                            codec, W_cand_ab, hdr_sd, sh_imp_col, H_phys_opt=H_sh_tr, n_eff_oas=sh_neff_tr,
                        )
                        y_val_ab = y_val_2a + (S_val @ W_dec_ab.T - y_sh_val0)
                        mse_2a2b = float(((yf_val - y_val_ab) ** 2).mean().item())
                        del W_cand_ab, W_dec_ab, y_val_ab
                del svd_cache_2b, H_sh_tr

        # Strict 4-Way Unseen Validation Gate: pick global minimum < 0.9999 * mse_base!
        outcomes = [
            (mse_base, "base"),
            (mse_2a if (accepted_gpu and math.isfinite(mse_2a)) else float("inf"), "2A"),
            (mse_2b_only if (blob_sd_2b_only is not None and math.isfinite(mse_2b_only)) else float("inf"), "2B"),
            (mse_2a2b if (accepted_gpu and blob_sd_2a2b is not None and math.isfinite(mse_2a2b)) else float("inf"), "2A+2B"),
        ]
        best_mse, winner = min(outcomes, key=lambda x: x[0])
        if winner != "base" and not (math.isfinite(best_mse) and best_mse < mse_base * 0.9999):
            winner = "base"
            best_mse = mse_base

        for wf in pending_writes:
            wf.result()
        pending_writes.clear()

        if winner != "base":
            use_2a = winner in ("2A", "2A+2B")
            use_2b = winner in ("2B", "2A+2B")
            n_ref = len(accepted_gpu) if use_2a else 0
            if use_2a and accepted_gpu:
                for e_id, upd_row_sc, sc_gpu, rm_gpu, re_gpu, f_acc in accepted_gpu:
                    hdr_dn = f_acc["hdr"]
                    sc_cpu = sc_gpu.cpu()
                    rm_arg = rm_gpu.cpu() if (upd_row_sc and rm_gpu is not None) else f_acc["row_m_mv"]
                    re_arg = re_gpu.cpu() if (upd_row_sc and re_gpu is not None) else f_acc["row_e_mv"]
                    cand_futs[e_id] = pack_pool.submit(
                        codec.pack_precomputed_sc2d,
                        int(hdr_dn["rows"]), int(hdr_dn["cols"]),
                        int(hdr_dn["codec_mode"]), int(hdr_dn["subflags2d"]),
                        rm_arg, re_arg,
                        f_acc["col_m_mv"], f_acc["col_e_mv"],
                        f_acc["codes_mv"], sc_cpu, f_acc["rot_mv"],
                    )
                for e_id, fut in cand_futs.items():
                    blob_map[(e_id, SCAR_MOE_PROJ_DOWN)] = fut.result()
            if use_2b:
                chosen_sd = blob_sd_2a2b if (winner == "2A+2B") else blob_sd_2b_only
                assert chosen_sd is not None
                blob_map[(E, SCAR_MOE_PROJ_SHARED_DOWN)] = chosen_sd

            repacked = [(int(em.expert_id), int(em.proj_kind), blob_map[(int(em.expert_id), int(em.proj_kind))]) for em in entries_meta]
            new_slab = codec.pack_moe_slab(E, int(sh.has_shared), K, repacked, d_model=D, verify_inner=False)
            print(
                f"  [Stage 2A] Layer {l_idx:2d}/{L - 1} ACCEPTED [{winner}] (exp={n_ref}/{len(exp_cache)}, sh={int(use_2b)}) "
                f"in {time.perf_counter() - tl:.1f}s | unseen MLP MSE: {mse_base:.5e} -> {best_mse:.5e}"
            )
            pending_writes.append(write_pool.submit(
                writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols), new_slab, int(td.aux0),
                verify_inner=False,
            ))
            return 1, n_ref, int(use_2b), lat_seen

        print(
            f"  [Stage 2A] Layer {l_idx:2d}/{L - 1} KEPT Stage-1 verbatim "
            f"({time.perf_counter() - tl:.1f}s | unseen MLP MSE: {mse_base:.5e} vs 2A={mse_2a:.5e} 2B={mse_2b_only:.5e})"
        )
        pending_writes.append(write_pool.submit(
            writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
            mv.ptr_at(off, blen), int(td.aux0), blen, verify_inner=False,
        ))
        return 0, 0, 0, lat_seen
    finally:
        for fut in hdr_futs.values():
            if not fut.cancel():
                try:
                    fut.result()
                except Exception:
                    pass
        for fut in cand_futs.values():
            if not fut.cancel():
                try:
                    fut.result()
                except Exception:
                    pass
        hdr_futs.clear()
        cand_futs.clear()
        exp_cache.clear()
        blob_map.clear()
        b_gu = b_dn = f_dn = f_dn_e = None
        slab_mv.release()


@torch.no_grad()
def _recompute_stage2b_teacher_targets_from_hf(
    fh_path: str,
    fh: Dict[str, Any],
    model_id_or_dir: str,
    D: int,
    V: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Recompute Stage-2B `p_teach_idx/val` directly from `h_final_stud` x teacher BF16 `lm_head.weight`
    (NO `sat_inv_rms_2e_gpu`, matching `FINAL_HC` checkpoints without `FINAL_NORM`) in ~4s on GPU,
    loading ONLY that single tensor via lazy `_SafetensorsReader` (zero full-model load, < 1 GiB VRAM),
    then atomically updating `final_head_tsallis15.pt` (`has_final_norm=False`).
    """
    from stage1_convert_apex import _SafetensorsReader, _index_safetensors_weights

    h_stud = fh["h_final_stud"]
    val_start = int(fh.get("val_start_idx", 0))
    if h_stud.ndim != 2 or int(h_stud.shape[1]) != D or val_start <= 0 or val_start >= int(h_stud.shape[0]):
        raise ValueError(f"Stage-2B invalid h_final_stud shape={tuple(h_stud.shape)} val_start={val_start} (D={D})")
    if not bool(torch.isfinite(h_stud.float()).all().item()):
        raise ValueError("Stage-2B h_final_stud contains non-finite values — fail-closed!")

    t_r = time.perf_counter()
    if os.path.isdir(model_id_or_dir):
        model_dir = model_id_or_dir
    else:
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download(
            repo_id=model_id_or_dir,
            allow_patterns=["config.json", "*.safetensors.index.json"],
        )
    import json
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as cf:
        cfg = json.load(cf)
    tcfg = cfg.get("text_config", cfg)
    num_layers = int(tcfg.get("num_hidden_layers", 40))
    num_experts = int(tcfg.get("num_experts", tcfg.get("num_local_experts", 256)))
    tie_emb = bool(tcfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)))

    reader = _SafetensorsReader(model_dir)
    widx = _index_safetensors_weights(reader, num_layers, num_experts, tie_word_embeddings=tie_emb)
    fn_key = next((nm for nm, _, sid in widx["root_items"] if sid == SCAR_QW4_SUB_FINAL_NORM), None)
    if fn_key is not None:
        raise RuntimeError(
            f"Teacher model '{model_id_or_dir}' has FINAL_NORM ('{fn_key}'), contradicting student without FINAL_NORM!"
        )
    lm_key = next(
        (nm for nm, _, sid in widx["root_items"] if sid == SCAR_QW4_SUB_LM_HEAD),
        next((nm for nm, _, sid in widx["root_items"] if sid == SCAR_QW4_SUB_EMBED_TOKENS), None),
    )
    if lm_key is None:
        raise RuntimeError(f"Could not locate lm_head/embed_tokens in '{model_id_or_dir}'")
    shard_rel = reader.weight_map.get(lm_key)
    if shard_rel and not os.path.isfile(os.path.join(model_dir, shard_rel)) and not os.path.isdir(model_id_or_dir):
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=model_id_or_dir, allow_patterns=[shard_rel])
    try:
        w_lm_teach = reader.get_tensor(lm_key).to(device=device, dtype=torch.bfloat16)
    finally:
        if hasattr(reader, "clear_handles"):
            reader.clear_handles()
    if tuple(w_lm_teach.shape) != (V, D):
        raise ValueError(f"Teacher lm_head '{lm_key}' shape={tuple(w_lm_teach.shape)} != ({V}, {D})")
    pt_idx, pt_val = extract_head_tsallis15_targets_gpu(h_stud, w_lm_teach, w_fn_f32_opt=None, k_top=128, tok_chunk=128)
    del w_lm_teach
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fh_new = dict(fh)
    fh_new["p_teach_idx"] = pt_idx
    fh_new["p_teach_val"] = pt_val
    fh_new["has_final_norm"] = False
    tmp_p = f"{fh_path}.tmp.{os.getpid()}"
    try:
        torch.save(fh_new, tmp_p)
        os.replace(tmp_p, fh_path)
    except BaseException:
        if os.path.exists(tmp_p):
            os.unlink(tmp_p)
        raise
    print(
        f"[Stage 2B] Recomputed teacher Top-128 Tsallis-1.5 targets directly from '{lm_key}' (no RMSNorm) "
        f"in {time.perf_counter() - t_r:.1f}s -> updated {fh_path}"
    )
    return fh_new


@torch.no_grad()
def _maybe_run_stage2b_final_norm(
    codec: ScarCodecLib,
    mv: Qw4MmapViewCtx,
    descs: List[Any],
    in_qw4: str,
    cache_dir: str,
    D: int,
    V: int,
    device: torch.device,
    teacher_lm_head_model: str = "",
) -> Tuple[Optional[bytes], Optional[bytearray], Optional[Dict[str, Any]]]:
    """
    Upfront Stage-2B Strictly Convex Tsallis-1.5 Fenchel-Young pass (strictly mutually exclusive):
      - Path A (`FINAL_NORM` present): optimizes `FINAL_NORM [D]` (`8 KiB` `RAW_FP32`) via `sat_inv_rms_2e_gpu`.
      - Path B (`FINAL_NORM` absent, e.g. real `Qwen4-35B-A3B` with `FINAL_HC_NORM`): optimizes `LM_HEAD`'s
        `SC2D_BLOB` bilateral column equilibration `(col_m_f16, col_exp2)` (`0 B` extra, `0` ABI change,
        quantize-before-gate via `split_pos_scale_2e_f16_gpu`, never mutating tied `EMBED_TOKENS`!).
    """
    fh_path = os.path.join(cache_dir, FINAL_HEAD_TSALLIS15_FILE)
    if not os.path.isfile(fh_path):
        print(f"[Stage 2B] {FINAL_HEAD_TSALLIS15_FILE} not found in '{cache_dir}' — skipping Stage-2B.")
        return None, None, None

    t2b = time.perf_counter()
    fh = torch.load(fh_path, map_location="cpu", weights_only=True)
    prim_t = str(fh.get("primary_target", ""))
    in_stem = os.path.basename(in_qw4).lower().replace("-", "_")
    if prim_t and prim_t.lower().replace("-", "_") not in in_stem:
        print(
            f"[Stage 2B] NOTE: head cache primary_target='{prim_t}' differs from input '{os.path.basename(in_qw4)}'; "
            f"unseen 3-way Tsallis-1.5 L_FY gate remains strictly fail-closed!"
        )
    if int(fh.get("d_model", D)) != D or int(fh.get("vocab_size", V)) != V:
        raise ValueError(
            f"Stage-2B head cache dims mismatch: cache=(D={fh.get('d_model')}, V={fh.get('vocab_size')}) vs qw4=(D={D}, V={V})"
        )

    fn_td = next((d for d in descs if int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_FINAL_NORM), None)
    lm_td = next(
        (d for d in descs if int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_LM_HEAD),
        next((d for d in descs if int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_EMBED_TOKENS), None),
    )
    if lm_td is None:
        print("[Stage 2B] Root LM_HEAD/EMBED_TOKENS descriptor absent — skipping Stage-2B.")
        return None, None, None

    has_fn_flag = fh.get("has_final_norm", None)
    if fn_td is not None:
        # Path A: FINAL_NORM [D] RAW_FP32
        if has_fn_flag is False:
            raise ValueError("Stage-2B cache has has_final_norm=False but student has root FINAL_NORM — fail-closed!")
        if int(fn_td.kind) != SCAR_QW4_TKIND_RAW_FP32 or int(fn_td.rows) * int(fn_td.cols) != D:
            raise ValueError(f"Stage-2B unexpected FINAL_NORM descriptor kind={fn_td.kind} shape={fn_td.rows}x{fn_td.cols}")
        fn_mv = mv.memoryview_at(int(fn_td.byte_offset), int(fn_td.byte_len))
        try:
            codec.validate_raw_tensor_bytes(fn_mv, int(fn_td.rows), int(fn_td.cols), SCAR_QW4_TKIND_RAW_FP32)
            w_fn_0 = _from_ro_buffer(fn_mv, dtype=torch.float32).reshape(D).to(device=device, dtype=torch.float32).clone()
        finally:
            fn_mv.release()
        col_old64 = None
        lm_hdr_check = None
    else:
        # Path B: LM_HEAD SC2D_BLOB bilateral col_deq (strictly separate LM_HEAD — NEVER mutate tied EMBED_TOKENS!)
        if int(lm_td.sub_id) != SCAR_QW4_SUB_LM_HEAD or int(lm_td.kind) != SCAR_QW4_TKIND_SC2D_BLOB:
            print("[Stage 2B] Root FINAL_NORM absent and LM_HEAD is tied or non-SC2D — skipping Stage-2B.")
            return None, None, None
        if has_fn_flag is True:
            raise ValueError("Stage-2B cache has has_final_norm=True but student has no root FINAL_NORM — fail-closed!")
        if has_fn_flag is None:
            if teacher_lm_head_model:
                fh = _recompute_stage2b_teacher_targets_from_hf(fh_path, fh, teacher_lm_head_model, D, V, device)
            else:
                print(
                    "[Stage 2B] Legacy head cache lacks 'has_final_norm' flag (was extracted with RMSNorm) while "
                    "student has no FINAL_NORM — skipping Stage-2B fail-closed! Pass --teacher-lm-head-model <hf_id> to recompute in ~4s."
                )
                return None, None, None
        lm_mv_chk = mv.memoryview_at(int(lm_td.byte_offset), int(lm_td.byte_len))
        try:
            lm_hdr_check = codec.parse_sc2d_header(lm_mv_chk, verify_law1=True)
            sf_lm = int(lm_hdr_check["subflags2d"])
            if (
                (sf_lm & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0
                or (sf_lm & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) == 0
                or (int(lm_hdr_check["num_spikes"]) > 0 and (sf_lm & SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16) == 0)
            ):
                print(f"[Stage 2B] LM_HEAD SC2D subflags=0x{sf_lm:x} / spikes={lm_hdr_check['num_spikes']} incompatible with col_deq — skipping.")
                return None, None, None
            deq_off = int(lm_hdr_check["deq_offset"])
            r_lm_h = int(lm_hdr_check["rows"])
            c_lm_h = int(lm_hdr_check["cols"])
            if r_lm_h != V or c_lm_h != D:
                raise ValueError(f"Stage-2B LM_HEAD shape ({r_lm_h}x{c_lm_h}) != ({V}x{D})")
            col_m_off = deq_off + r_lm_h * 4
            cm_old = _from_ro_buffer(lm_mv_chk[col_m_off:col_m_off + c_lm_h * 2], dtype=torch.int16).to(device)
            ce_old = _from_ro_buffer(lm_mv_chk[col_m_off + c_lm_h * 2:col_m_off + c_lm_h * 4], dtype=torch.int16).to(device)
            col_old64 = unscale_2e_f16_gpu(cm_old, ce_old, dtype=torch.float64)
            del cm_old, ce_old
        finally:
            lm_mv_chk.release()
        w_fn_0 = torch.zeros((D,), dtype=torch.float32, device=device)

    lm_mv = mv.memoryview_at(int(lm_td.byte_offset), int(lm_td.byte_len))
    try:
        if int(lm_td.kind) == SCAR_QW4_TKIND_SC2D_BLOB:
            lm_hdr = lm_hdr_check if lm_hdr_check is not None else codec.parse_sc2d_header(lm_mv, verify_law1=True)
            codec.assert_qw4_codec_enabled(int(lm_hdr["codec_mode"]), "Stage-2B LM_HEAD")
            arr_lm, r_lm, c_lm = codec.decode_sc2d(lm_mv)
            w_lm_f32 = torch.frombuffer(arr_lm, dtype=torch.float32).reshape(r_lm, c_lm).to(device=device, dtype=torch.float32)
            del arr_lm
        elif int(lm_td.kind) == SCAR_QW4_TKIND_RAW_FP16:
            codec.validate_raw_tensor_bytes(lm_mv, int(lm_td.rows), int(lm_td.cols), SCAR_QW4_TKIND_RAW_FP16)
            w_lm_f32 = _from_ro_buffer(lm_mv, dtype=torch.float16).reshape(int(lm_td.rows), int(lm_td.cols)).to(device=device, dtype=torch.float32)
        else:
            print(f"[Stage 2B] Unsupported LM_HEAD kind={lm_td.kind} — skipping Stage-2B.")
            return None, None, None
    finally:
        lm_mv.release()

    sol_opt, s2b_info = solve_final_norm_tsallis15_stage2b_gpu(
        fh["h_final_stud"], fh["p_teach_idx"], fh["p_teach_val"], int(fh["val_start_idx"]),
        w_fn_0, w_lm_f32, tok_chunk=128, max_iters=12,
        apply_rms_norm=(fn_td is not None),
        col_scale_old_f64=col_old64,
    )
    del w_lm_f32, fh
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tgt_lbl = "FINAL_NORM" if fn_td is not None else "LM_HEAD.col_deq"
    if not s2b_info.get("accepted", False):
        print(
            f"[Stage 2B] {tgt_lbl} KEPT verbatim in {time.perf_counter() - t2b:.1f}s | "
            f"unseen L_FY: base={s2b_info.get('va_lfy_base', float('nan')):.5e} "
            f"beta={s2b_info.get('va_lfy_beta', float('nan')):.5e} "
            f"norm={s2b_info.get('va_lfy_norm', float('nan')):.5e}"
        )
        return None, None, s2b_info

    va_win = s2b_info["va_lfy_beta"] if s2b_info["winner"] == "scalar_beta" else s2b_info["va_lfy_norm"]
    if fn_td is not None:
        w_fn_cpu = _sanitize_f32_c11(sol_opt.detach().cpu()).reshape(D)
        fn_bytes = struct.pack(f"<{D}f", *w_fn_cpu.tolist())
        codec.validate_raw_tensor_bytes(fn_bytes, int(fn_td.rows), int(fn_td.cols), SCAR_QW4_TKIND_RAW_FP32)
        print(
            f"[Stage 2B] FINAL_NORM ACCEPTED [{s2b_info['winner']}] (beta*={s2b_info['beta_star']:.2f}) "
            f"in {time.perf_counter() - t2b:.1f}s | unseen Tsallis-1.5 L_FY: "
            f"{s2b_info['va_lfy_base']:.5e} -> {va_win:.5e}"
        )
        return fn_bytes, None, s2b_info

    cm_new_b = struct.pack(f"<{D}h", *s2b_info["col_m_f16_i16"].tolist())
    ce_new_b = struct.pack(f"<{D}h", *s2b_info["col_exp2_i16"].tolist())
    lm_mv_patch = mv.memoryview_at(int(lm_td.byte_offset), int(lm_td.byte_len))
    try:
        lm_patched = codec.patch_sc2d_col_deq(lm_mv_patch, cm_new_b, ce_new_b)
    finally:
        lm_mv_patch.release()
    print(
        f"[Stage 2B] LM_HEAD.col_deq ACCEPTED [{s2b_info['winner']}] (beta*={s2b_info['beta_star']:.2f}) "
        f"in {time.perf_counter() - t2b:.1f}s | unseen Tsallis-1.5 L_FY: "
        f"{s2b_info['va_lfy_base']:.5e} -> {va_win:.5e} (0 B extra, Law-1 CRC32 OK)"
    )
    return None, lm_patched, s2b_info


@torch.no_grad()
def run_stage2a_distill(
    codec: ScarCodecLib,
    in_qw4: str,
    out_qw4: str,
    cache_dir: str,
    ridge_scales: float = 1.0e-2,
    enable_shared_absorb: bool = True,
    enable_stage2b_head: bool = True,
    stage2b_only: bool = False,
    teacher_lm_head_model: str = "",
    device: Optional[torch.device] = None,
) -> str:
    """
    Stage-2A + Stage-2B Continuous-Parameter Refinement on frozen lattice codes (Modes 3..9, Block-64 & SCALE_TILE512!):
      - Enforces `SCAR_ENABLE_V1=0` fail-closed at entry.
      - Optional `stage2b_only=True`: skips `layer_anchors_fp16.pt` and copies all 40 `LAYER_MOE_SLAB`s verbatim
        zero-copy while running ONLY Stage-2B (`FINAL_NORM` or `LM_HEAD.col_deq`) in ~30s!
    """
    if codec.runtime_v1_enabled():
        raise RuntimeError("Sovereign Qw4 PoC requires SCAR_ENABLE_V1=0 (libscar_qw4 was built with V1=1)!")
    if stage2b_only and not enable_stage2b_head:
        raise ValueError("--stage2b-only cannot be combined with --no-stage2b-head (fail-closed)!")
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    anchors: Optional[Dict[str, Any]] = None
    ctx: Optional[Dict[str, Any]] = None
    if not stage2b_only:
        anchors_path = os.path.join(cache_dir, DISTILL_ANCHORS_FILE)
        anchors = torch.load(anchors_path, map_location="cpu", weights_only=True)
        ctx = build_lattice_gpu_ctx(codec, device)
    pack_workers = max(2, min(6, os.cpu_count() or 4))

    with Qw4MmapViewCtx(codec, in_qw4, verify_crc=True) as mv:
        hdr = mv.hdr
        D = int(hdr.d_model)
        L = int(hdr.num_layers)
        V = int(hdr.vocab_size)
        E = int(hdr.num_experts)
        K = int(hdr.moe_top_k)
        descs = mv.get_descs()

        val_starts = None
        if not stage2b_only:
            assert anchors is not None
            for k_name, expected in (("num_layers", L), ("d_model", D), ("num_experts", E), ("moe_top_k", K)):
                got_v = int(anchors.get(k_name, -1))
                if got_v != expected:
                    raise ValueError(f"Distill anchors metadata mismatch on '{k_name}': cache={got_v} vs qw4={expected}")
            if len(anchors.get("x_mlp", ())) != L or len(anchors.get("y_mlp", ())) != L:
                raise ValueError(f"Distill anchors x_mlp/y_mlp list length must equal num_layers={L}!")
            val_starts = anchors.get("val_start_idx", None)
        print(
            f"[Stage 2{'B-only' if stage2b_only else 'A'}] Verified CRC32 & opened {in_qw4} ({mv.byte_len / (1024 ** 3):.2f} GiB) | "
            f"L={L} D={D} V={V} E={E} K={K} | shared_absorb={enable_shared_absorb and not stage2b_only} "
            f"stage2b_head={enable_stage2b_head}"
        )

        final_norm_override: Optional[bytes] = None
        lm_head_override: Optional[bytearray] = None
        if enable_stage2b_head:
            final_norm_override, lm_head_override, _ = _maybe_run_stage2b_final_norm(
                codec, mv, descs, in_qw4, cache_dir, D, V, device,
                teacher_lm_head_model=teacher_lm_head_model,
            )

        moe_gate_by_layer = {int(d.layer_idx): d for d in descs if int(d.sub_id) == SCAR_QW4_SUB_MOE_GATE}
        shared_gate_by_layer = {int(d.layer_idx): d for d in descs if int(d.sub_id) == SCAR_QW4_SUB_MOE_SHARED_GATE}

        os.makedirs(os.path.dirname(os.path.abspath(out_qw4)), exist_ok=True)
        refined_experts_total = 0
        refined_layers_total = 0
        shared_absorbed_total = 0
        lattice_experts_seen = 0

        with ThreadPoolExecutor(max_workers=pack_workers) as pack_pool:
            with Qw4StreamWriterCtx(
                codec, out_qw4, int(hdr.flags), D, L, V, E, K, max_descriptors=max(4096, len(descs) + 16)
            ) as writer:
                with ThreadPoolExecutor(max_workers=1) as write_pool:
                    pending_writes: List[Future] = []
                    try:
                        for td in descs:
                            off = int(td.byte_offset)
                            blen = int(td.byte_len)
                            l_idx = int(td.layer_idx)
                            sub_id = int(td.sub_id)
                            kind = int(td.kind)

                            if kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB and not stage2b_only:
                                assert anchors is not None and ctx is not None
                                if sub_id != SCAR_QW4_SUB_MOE_SLAB or l_idx >= L:
                                    raise ValueError(
                                        f"Non-canonical LAYER_MOE_SLAB descriptor (layer={l_idx}, sub_id={sub_id}) — fail-closed!"
                                    )
                                x_anc = anchors["x_mlp"][l_idx]
                                y_anc = anchors["y_mlp"][l_idx]
                                gate_td = moe_gate_by_layer.get(l_idx)
                                vs_l = int(val_starts[l_idx]) if (val_starts is not None and l_idx < len(val_starts)) else None
                                valid_anc = (
                                    x_anc.ndim == 2 and int(x_anc.shape[1]) == D
                                    and y_anc.shape == x_anc.shape and int(x_anc.shape[0]) >= 64
                                    and gate_td is not None
                                )
                                if valid_anc:
                                    dl, de, ds, dt = _process_moe_slab_stage2a(
                                        codec, mv, writer, pack_pool, write_pool, pending_writes, td, l_idx, L, D, E, K,
                                        x_anc, y_anc, vs_l, gate_td, shared_gate_by_layer.get(l_idx),
                                        ctx, ridge_scales, enable_shared_absorb, device,
                                    )
                                    refined_layers_total += dl
                                    refined_experts_total += de
                                    shared_absorbed_total += ds
                                    lattice_experts_seen += dt
                                    continue
                                skip_mv = mv.memoryview_at(off, blen)
                                try:
                                    codec.validate_moe_slab_inner_blobs(skip_mv, l_idx, D, E, executor=pack_pool)
                                finally:
                                    skip_mv.release()
                                pending_writes.append(write_pool.submit(
                                    writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
                                    mv.ptr_at(off, blen), int(td.aux0), blen, verify_inner=False,
                                ))
                                continue

                            if l_idx == SCAR_QW4_ROOT_LAYER and sub_id == SCAR_QW4_SUB_FINAL_NORM and final_norm_override is not None:
                                pending_writes.append(write_pool.submit(
                                    writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
                                    final_norm_override, int(td.aux0), verify_inner=False,
                                ))
                                continue

                            if l_idx == SCAR_QW4_ROOT_LAYER and sub_id == SCAR_QW4_SUB_LM_HEAD and lm_head_override is not None:
                                pending_writes.append(write_pool.submit(
                                    writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
                                    lm_head_override, int(td.aux0), verify_inner=False,
                                ))
                                continue

                            pending_writes.append(write_pool.submit(
                                writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
                                mv.ptr_at(off, blen), int(td.aux0), blen, verify_inner=(not stage2b_only),
                            ))
                        for wf in pending_writes:
                            wf.result()
                        pending_writes.clear()
                    except BaseException:
                        for wf in pending_writes:
                            wf.cancel()
                        raise

    if not stage2b_only and lattice_experts_seen == 0:
        print("[Stage 2A] WARNING: 0 clean GPU-lattice routed experts were found in input file (all slabs copied verbatim).")

    info = codec.verify_qw4_file(out_qw4, verify_crc=True)
    print(
        f"[Stage 2{'B-only' if stage2b_only else 'A'}] DONE in {(time.perf_counter() - t0) / 60.0:.2f} min | "
        f"refined_layers={refined_layers_total}/{L} | refined_experts={refined_experts_total} | "
        f"shared_absorbed={shared_absorbed_total}/{L} | "
        f"VERIFIED CRC32 OK -> {out_qw4} ({info['total_bytes'] / (1024 ** 3):.2f} GiB)"
    )
    return out_qw4


@torch.no_grad()
def run_stage2a_self_test(lib_path: Optional[str] = None) -> None:
    import tempfile
    from stage1_convert_apex import (
        _SafetensorsReader,
        _build_synthetic_mini_qwen4_safetensors,
        _det_bf16_mat,
        _index_safetensors_weights,
        _open_apex_writers,
        _pack_single_layer_apex,
        _write_root_tensors,
    )

    codec = ScarCodecLib(lib_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_gpu_math_against_c11(codec, device)

    with tempfile.TemporaryDirectory() as td:
        snap = os.path.join(td, "snap")
        s1_dir = os.path.join(td, "s1")
        cache_dir = os.path.join(td, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        D, V, L, E, inter, K = 512, 64, 1, 4, 512, 2
        tensors = _build_synthetic_mini_qwen4_safetensors(snap, D=D, V=V, L=L, E=E, inter=inter)

        reader = _SafetensorsReader(snap)
        widx = _index_safetensors_weights(reader, L, E)
        ctx = build_lattice_gpu_ctx(codec, device)
        out_paths, writers = _open_apex_writers(codec, s1_dir, ("vitoria2b-pure",), widx["qw4_flags"], D, L, V, E, K)

        # Synthetic 768 anchors (614 train / 154 val) so BOTH Pass 2A (TILE512 n0>=48) AND Pass 2B (n_tr >= 576) run!
        x_a = _det_bf16_mat((768, D), 0.3).to(torch.float32)
        z = x_a @ tensors["model.layers.0.mlp.gate.weight"].to(torch.float32).T
        tw_a, tids_a = moe_route_topk_tsallis15_gpu(z, K)

        y_a = torch.zeros_like(x_a)
        wg_sh = tensors["model.layers.0.mlp.shared_expert.gate_proj.weight"].to(torch.float32)
        wu_sh = tensors["model.layers.0.mlp.shared_expert.up_proj.weight"].to(torch.float32)
        wd_sh = tensors["model.layers.0.mlp.shared_expert.down_proj.weight"].to(torch.float32)
        w_sgg = tensors["model.layers.0.mlp.shared_expert_gate.weight"].to(torch.float32)
        y_a = y_a + sovereign_shared_mlp_forward_gpu(x_a, wg_sh, wu_sh, wd_sh, w_sgg)
        for e in range(E):
            m = (tids_a == e)
            pos = m.any(dim=-1).nonzero(as_tuple=False).flatten()
            if pos.numel() == 0:
                continue
            we = (tw_a[pos] * m[pos].to(torch.float32)).sum(dim=-1)
            gu = x_a[pos] @ tensors["model.layers.0.mlp.experts.gate_up_proj"][e].to(torch.float32).T
            sw = c1_swiglu_packed_2e_gpu(gu)
            ye = sw @ tensors["model.layers.0.mlp.experts.down_proj"][e].to(torch.float32).T
            y_a.index_add_(0, pos, ye * we.unsqueeze(-1))

        with ThreadPoolExecutor(max_workers=1) as d_pool, \
             ThreadPoolExecutor(max_workers=2) as p_pool, \
             ThreadPoolExecutor(max_workers=1) as w_pool:
            _write_root_tensors(
                reader, widx, writers, codec=codec, lm_head_int4=True, hc_int4=True,
                H_lm_gpu=torch.eye(D, dtype=torch.float32, device=device), device=device, damp_lm=0.10, max_fb_energy=0.0,
            )
            wf = _pack_single_layer_apex(
                0, L, D, E, K, inter, codec, reader, widx, writers, ("vitoria2b-pure",), ctx,
                {},
                torch.eye(D, dtype=torch.float32),
                torch.ones((E, D), dtype=torch.float32),
                torch.eye(inter, dtype=torch.float32).unsqueeze(0).expand(E, inter, inter).clone(),
                torch.full((E,), 128.0, dtype=torch.float32),
                2, 16, 0.15, 0.05, d_pool, p_pool, w_pool, None, device,
                lm_head_int4=True, hc_int4=True, scale_tile512=True, shared_scar_r8=False, enable_cd1=True,
                H_sh_dn_l=torch.eye(inter, dtype=torch.float32), sh_n_eff_l=256.0, gu_cnt_l=256.0,
            )
            wf.result()
        for w in writers.values():
            w.commit()

        torch.save({
            "num_layers": L, "d_model": D, "num_experts": E, "moe_top_k": K, "moe_inter": inter,
            "x_mlp": [x_a.to(torch.float16)], "y_mlp": [y_a.to(torch.float16)],
            "val_start_idx": [614],
        }, os.path.join(cache_dir, DISTILL_ANCHORS_FILE))

        # Synthetic Stage-2B `final_head_tsallis15.pt` (teacher FINAL_NORM shifted by +0.12..+0.28 -> must be accepted & sealed!)
        h_fin_syn = _det_bf16_mat((160, D), 0.5).to(device=device, dtype=torch.float32)
        w_lm_syn = tensors["lm_head.weight"].to(device=device, dtype=torch.float32)
        w_fn_shift = torch.linspace(0.12, 0.28, D, dtype=torch.float32, device=device)
        z_t_syn = sat_inv_rms_2e_gpu(h_fin_syn, w_add_one=w_fn_shift) @ w_lm_syn.T
        pk_syn, idx_syn, _, _ = tsallis15_active_support_gpu(z_t_syn, dim=-1, min_k=V)
        torch.save({
            "h_final_stud": h_fin_syn.to(torch.bfloat16).cpu(),
            "p_teach_idx": idx_syn[:, :V].to(torch.int32).cpu(),
            "p_teach_val": pk_syn[:, :V].to(torch.float16).cpu(),
            "val_start_idx": 112,
            "primary_target": "vitoria2b-pure",
            "d_model": D,
            "vocab_size": V,
        }, os.path.join(cache_dir, FINAL_HEAD_TSALLIS15_FILE))

        out_s2 = os.path.join(td, "vitoria2b_distilled.qw4.scar")
        run_stage2a_distill(
            codec, out_paths["vitoria2b-pure"], out_s2, cache_dir,
            enable_shared_absorb=True, enable_stage2b_head=True, device=device,
        )
        assert os.path.isfile(out_s2)
        # Verify Stage-2B updated root FINAL_NORM away from all-zeros!
        with Qw4MmapViewCtx(codec, out_s2, verify_crc=True) as mv_chk:
            fn_td_chk = next(d for d in mv_chk.get_descs() if int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_FINAL_NORM)
            fn_mv_chk = mv_chk.memoryview_at(int(fn_td_chk.byte_offset), int(fn_td_chk.byte_len))
            try:
                fn_out_t = _from_ro_buffer(fn_mv_chk, dtype=torch.float32).clone()
            finally:
                fn_mv_chk.release()
            assert float(fn_out_t.abs().max().item()) > 1.0e-3, "Stage-2B did not update FINAL_NORM on shifted teacher!"

        # Also verify Path B: no-FINAL_NORM checkpoint + SC2D_BLOB LM_HEAD.col_deq + --stage2b-only (0 B extra!)
        no_fn_qw4 = os.path.join(td, "vitoria2b_nofn.qw4.scar")
        with Qw4MmapViewCtx(codec, out_paths["vitoria2b-pure"], verify_crc=True) as mv_src:
            sh = mv_src.hdr
            with Qw4StreamWriterCtx(codec, no_fn_qw4, int(sh.flags), D, L, V, E, K, max_descriptors=4096) as wr_nf:
                for td_i in mv_src.get_descs():
                    if int(td_i.layer_idx) == SCAR_QW4_ROOT_LAYER and int(td_i.sub_id) == SCAR_QW4_SUB_FINAL_NORM:
                        continue
                    wr_nf.append(
                        int(td_i.layer_idx), int(td_i.sub_id), int(td_i.kind),
                        int(td_i.rows), int(td_i.cols),
                        mv_src.ptr_at(int(td_i.byte_offset), int(td_i.byte_len)),
                        int(td_i.aux0), int(td_i.byte_len), verify_inner=False,
                    )
        with Qw4MmapViewCtx(codec, no_fn_qw4, verify_crc=True) as mv_nf:
            lm_td_nf = next(d for d in mv_nf.get_descs() if int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_LM_HEAD)
            lm_mv_nf = mv_nf.memoryview_at(int(lm_td_nf.byte_offset), int(lm_td_nf.byte_len))
            try:
                arr_lm0, r_lm0, c_lm0 = codec.decode_sc2d(lm_mv_nf)
                w_lm0 = torch.frombuffer(arr_lm0, dtype=torch.float32).reshape(r_lm0, c_lm0).clone()
                del arr_lm0
            finally:
                lm_mv_nf.release()
        h_nf = (torch.sin(torch.arange(160 * D, dtype=torch.float32).reshape(160, D) * 0.13 + 0.2) * 3.0).to(torch.bfloat16)
        g_shift = torch.linspace(1.12, 1.28, D, dtype=torch.float32)
        pt_i_nf, pt_v_nf = extract_head_tsallis15_targets_gpu(
            h_nf, (w_lm0 * g_shift.unsqueeze(0)).to(device=device, dtype=torch.bfloat16), w_fn_f32_opt=None, k_top=min(64, V), tok_chunk=64
        )
        nf_cache = os.path.join(td, "cache_nofn")
        os.makedirs(nf_cache, exist_ok=True)
        torch.save({
            "h_final_stud": h_nf, "p_teach_idx": pt_i_nf, "p_teach_val": pt_v_nf,
            "val_start_idx": 112, "primary_target": "vitoria2b-pure",
            "has_final_norm": False, "d_model": D, "vocab_size": V,
        }, os.path.join(nf_cache, FINAL_HEAD_TSALLIS15_FILE))
        out_s2b_only = os.path.join(td, "vitoria2b_nofn_s2b.qw4.scar")
        run_stage2a_distill(
            codec, no_fn_qw4, out_s2b_only, nf_cache,
            enable_shared_absorb=False, enable_stage2b_head=True, stage2b_only=True, device=device,
        )
        with Qw4MmapViewCtx(codec, out_s2b_only, verify_crc=True) as mv_nf_out:
            lm_td_out = next(d for d in mv_nf_out.get_descs() if int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_LM_HEAD)
            lm_mv_out = mv_nf_out.memoryview_at(int(lm_td_out.byte_offset), int(lm_td_out.byte_len))
            try:
                arr_lm1, r_lm1, c_lm1 = codec.decode_sc2d(lm_mv_out)
                w_lm1 = torch.frombuffer(arr_lm1, dtype=torch.float32).reshape(r_lm1, c_lm1).clone()
                del arr_lm1
            finally:
                lm_mv_out.release()
            assert float((w_lm1 - w_lm0).abs().max().item()) > 1.0e-3, "Stage-2B did not update LM_HEAD.col_deq!"

        # Explicitly verify BOTH Wave-5 H-5D (r=0, sp=0 GPU LDLQ) AND legacy (r=8, sp=8 C11 fallback) in Pass 2B!
        w_sd_syn = wd_sh.to(device)
        h_sd_syn = torch.eye(inter, dtype=torch.float32, device=device)
        sf_base = SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FWHT_WIDE
        b_w5, w_w5 = _reencode_shared_down_matching_stage1(
            codec, w_sd_syn,
            {"codec_mode": SCAR_SCI2D_CODEC_INT4_BLK64, "subflags2d": sf_base, "scar_rank": 0, "num_spikes": 0},
            None, H_phys_opt=h_sd_syn, n_eff_oas=256.0,
        )
        hw5 = codec.parse_sc2d_header(b_w5)
        assert int(hw5["scar_rank"]) == 0 and int(hw5["num_spikes"]) == 0 and bool(torch.isfinite(w_w5).all().item())
        b_leg, w_leg = _reencode_shared_down_matching_stage1(
            codec, w_sd_syn,
            {
                "codec_mode": SCAR_SCI2D_CODEC_INT4_BLK64,
                "subflags2d": sf_base | SCAR_SCI2D_SUBFLAG_INT4_SCAR,
                "scar_rank": 8, "num_spikes": 8,
            },
            torch.ones(inter, dtype=torch.float32, device=device), H_phys_opt=h_sd_syn, n_eff_oas=256.0,
        )
        hleg = codec.parse_sc2d_header(b_leg)
        assert int(hleg["scar_rank"]) == 8 and int(hleg["num_spikes"]) == 8 and bool(torch.isfinite(w_leg).all().item())

        # Forged-outer-CRC negative tests using single-source `assert_forged_qw4_rejected`!
        from scar_codec_bridge import (
            SCAR_QW4_SUB_PLE_KEY_PROJ,
            ScarQw4HeaderV1,
            ScarQw4TensorDescV1,
            scar_qw4_make_tensor_id,
        )
        with open(out_paths["vitoria2b-pure"], "rb") as f_in:
            clean_s1 = f_in.read()
        desc_sz = ctypes.sizeof(ScarQw4TensorDescV1)

        def _assert_stage2a_forged_rejected(mut_buf: bytearray, tag: str, c_dir: str = cache_dir, check_outer_ok: bool = True) -> None:
            b_out = os.path.join(td, f"tampered_out_{tag}.qw4.scar")
            assert_forged_qw4_rejected(
                codec, mut_buf, td, tag,
                also_check_outer_valid=check_outer_ok,
                extra_check_fn=lambda p: run_stage2a_distill(
                    codec, p, b_out, c_dir, enable_shared_absorb=False, enable_stage2b_head=False, device=device
                ),
            )
            assert not os.path.exists(b_out), f"Failed Stage-2A run left partial output for '{tag}'!"

        # (a) Tampered inner dense SC2D_BLOB
        b_dense = bytearray(clean_s1)
        hb = ScarQw4HeaderV1.from_buffer(b_dense, 0)
        tampered_d = False
        for di in range(int(hb.num_descriptors)):
            td_b = ScarQw4TensorDescV1.from_buffer(b_dense, int(hb.desc_offset) + di * desc_sz)
            if int(td_b.kind) == SCAR_QW4_TKIND_SC2D_BLOB and int(td_b.byte_len) > 96:
                b_dense[int(td_b.byte_offset) + int(td_b.byte_len) - 1] ^= 0xFF
                tampered_d = True
                del td_b
                break
            del td_b
        del hb
        assert tampered_d, "Expected at least one dense SCAR_QW4_TKIND_SC2D_BLOB in synthetic Stage-1 output"
        _assert_stage2a_forged_rejected(b_dense, "dense_sc2d")

        # (b) Tampered inner routed & (c) shared expert inside LAYER_MOE_SLAB (anchor-active AND anchor-skipped!)
        def _tamper_slab_entry(entry_idx: int) -> bytearray:
            buf_s = bytearray(clean_s1)
            hb_s = ScarQw4HeaderV1.from_buffer(buf_s, 0)
            found_s = False
            for di in range(int(hb_s.num_descriptors)):
                td_s = ScarQw4TensorDescV1.from_buffer(buf_s, int(hb_s.desc_offset) + di * desc_sz)
                if int(td_s.kind) == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                    so = int(td_s.byte_offset)
                    sh_b = ScarMoeSlabHeaderV1.from_buffer_copy(buf_s[so:so + _SLAB_HDR_BYTES])
                    idx_e = entry_idx if entry_idx >= 0 else (int(sh_b.num_entries) + entry_idx)
                    em = ScarMoeExpertEntry.from_buffer_copy(
                        buf_s[so + int(sh_b.entries_offset) + idx_e * _SLAB_ENT_BYTES:
                              so + int(sh_b.entries_offset) + (idx_e + 1) * _SLAB_ENT_BYTES]
                    )
                    buf_s[so + int(em.rel_offset) + int(em.byte_len) - 1] ^= 0xFF
                    found_s = True
                    del td_s
                    break
                del td_s
            del hb_s
            assert found_s
            return buf_s

        _assert_stage2a_forged_rejected(_tamper_slab_entry(0), "slab_routed_active")
        _assert_stage2a_forged_rejected(_tamper_slab_entry(-1), "slab_shared_active")

        skip_cache = os.path.join(td, "skip_cache")
        os.makedirs(skip_cache, exist_ok=True)
        torch.save({
            "num_layers": L, "d_model": D, "num_experts": E, "moe_top_k": K, "moe_inter": inter,
            "x_mlp": [x_a[:8].to(torch.float16)], "y_mlp": [y_a[:8].to(torch.float16)],
            "val_start_idx": [6],
        }, os.path.join(skip_cache, DISTILL_ANCHORS_FILE))
        _assert_stage2a_forged_rejected(_tamper_slab_entry(0), "slab_routed_skipped", c_dir=skip_cache)

        # (d) Non-canonical LAYER_MOE_SLAB descriptor
        b_nc = bytearray(clean_s1)
        hb_nc = ScarQw4HeaderV1.from_buffer(b_nc, 0)
        for di in range(int(hb_nc.num_descriptors)):
            td_nc = ScarQw4TensorDescV1.from_buffer(b_nc, int(hb_nc.desc_offset) + di * desc_sz)
            if int(td_nc.kind) == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                td_nc.sub_id = SCAR_QW4_SUB_PLE_KEY_PROJ
                td_nc.tensor_id = scar_qw4_make_tensor_id(int(td_nc.layer_idx), SCAR_QW4_SUB_PLE_KEY_PROJ)
                del td_nc
                break
            del td_nc
        del hb_nc
        _assert_stage2a_forged_rejected(b_nc, "slab_noncanon_subid")

        # (e) Forged LayerMoESlab structural cases (bad magic, has_shared=2, dup entry, overlapping spans)
        raw_slab_clean: Optional[bytes] = None
        hb_raw = ScarQw4HeaderV1.from_buffer_copy(clean_s1[:ctypes.sizeof(ScarQw4HeaderV1)])
        for di in range(int(hb_raw.num_descriptors)):
            td_r = ScarQw4TensorDescV1.from_buffer_copy(
                clean_s1[int(hb_raw.desc_offset) + di * desc_sz:int(hb_raw.desc_offset) + (di + 1) * desc_sz]
            )
            if int(td_r.kind) == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                raw_slab_clean = clean_s1[int(td_r.byte_offset):int(td_r.byte_offset) + int(td_r.byte_len)]
                break
        assert raw_slab_clean is not None

        def _mut_slab_and_check(f_tag: str, mut_slab_fn: Any) -> None:
            sb_raw = bytearray(raw_slab_clean)
            mut_slab_fn(sb_raw)
            py_rej = False
            try:
                validate_moe_slab_structure(codec, sb_raw, 0, E)
            except ValueError:
                py_rej = True
            assert py_rej, f"validate_moe_slab_structure failed to reject '{f_tag}'!"
            b_sh = bytearray(clean_s1)
            hb_sh = ScarQw4HeaderV1.from_buffer(b_sh, 0)
            for di in range(int(hb_sh.num_descriptors)):
                td_sh = ScarQw4TensorDescV1.from_buffer(b_sh, int(hb_sh.desc_offset) + di * desc_sz)
                if int(td_sh.kind) == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                    so = int(td_sh.byte_offset)
                    b_sh[so:so + int(td_sh.byte_len)] = sb_raw
                    del td_sh
                    break
                del td_sh
            del hb_sh
            _assert_stage2a_forged_rejected(b_sh, f_tag, check_outer_ok=False)

        def _m_dup_s2(sb: bytearray) -> None:
            sh_d = ScarMoeSlabHeaderV1.from_buffer_copy(sb[:_SLAB_HDR_BYTES])
            eo = int(sh_d.entries_offset)
            em0 = ScarMoeExpertEntry.from_buffer_copy(sb[eo:eo + _SLAB_ENT_BYTES])
            em1 = ScarMoeExpertEntry.from_buffer(sb, eo + _SLAB_ENT_BYTES)
            em1.expert_id = em0.expert_id
            em1.proj_kind = em0.proj_kind

        def _m_overlap_s2(sb: bytearray) -> None:
            sh_d = ScarMoeSlabHeaderV1.from_buffer_copy(sb[:_SLAB_HDR_BYTES])
            eo = int(sh_d.entries_offset)
            em0 = ScarMoeExpertEntry.from_buffer_copy(sb[eo:eo + _SLAB_ENT_BYTES])
            em1 = ScarMoeExpertEntry.from_buffer(sb, eo + _SLAB_ENT_BYTES)
            em1.rel_offset = em0.rel_offset
            em1.byte_len = em0.byte_len

        _mut_slab_and_check("slab_bad_magic", lambda sb: setattr(ScarMoeSlabHeaderV1.from_buffer(sb, 0), "magic", b"FORGED00"))
        _mut_slab_and_check("slab_bad_has_shared", lambda sb: setattr(ScarMoeSlabHeaderV1.from_buffer(sb, 0), "has_shared", 2))
        _mut_slab_and_check("slab_dup_entry", _m_dup_s2)
        _mut_slab_and_check("slab_overlap_span", _m_overlap_s2)

    print("[stage2a_distill_apex] --self-test PASS (Modes 3..9 + SCALE_TILE512 + Stage-2B FINAL_NORM + Pass 2A/2B 4-Way Gate + Law-1 CRC32 OK!)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab A100/G4 Stage-2A + Stage-2B Frozen-Code Compact v3.1 Refinement")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--in-qw4", default="/content/apex_out/qwen4_35b_compact_v3_vitoria1.qw4.scar")
    ap.add_argument("--out-qw4", default="/content/apex_out/qwen4_35b_compact_v3_vitoria1_distilled.qw4.scar")
    ap.add_argument("--cache-dir", default="/content/stage1_distill_cache")
    ap.add_argument("--drive-dir", default="")
    ap.add_argument("--purge-hf-cache", action="store_true", help="Free ~114 GiB HF+Xet cache before writing Stage-2A output")
    ap.add_argument("--ridge-scales", type=float, default=1.0e-2)
    ap.add_argument("--shared-absorb", action=argparse.BooleanOptionalAction, default=True,
                    help="Pass 2B FP64 thin-SVD GCV residual absorption into shared_expert.down_proj (default: enabled)")
    ap.add_argument("--stage2b-head", action=argparse.BooleanOptionalAction, default=True,
                    help="Stage-2B strictly convex Tsallis-1.5 Fenchel-Young on FINAL_NORM or LM_HEAD.col_deq [D] (default: enabled)")
    ap.add_argument("--stage2b-only", action="store_true",
                    help="Run ONLY Stage-2B (skipping layer_anchors_fp16.pt & copying all 40 MoE slabs verbatim zero-copy)")
    ap.add_argument("--teacher-lm-head-model", default="",
                    help="Optional HF model ID or local dir to recompute Stage-2B p_teach from h_final_stud x lm_head.weight (no RMSNorm)")
    ap.add_argument("--lib-path", default=None)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    if args.self_test:
        run_stage2a_self_test(args.lib_path)
        return

    codec = ScarCodecLib(args.lib_path)
    if codec.runtime_v1_enabled():
        raise RuntimeError("Sovereign Qw4 PoC requires SCAR_ENABLE_V1=0 (libscar_qw4 was built with V1=1)!")
    if args.stage2b_only and not args.stage2b_head:
        raise ValueError("--stage2b-only cannot be combined with --no-stage2b-head (fail-closed)!")

    if args.drive_dir:
        verify_drive_mount(args.drive_dir, tag="Stage 2A")
    for p_lbl, p_val in (("--in-qw4", args.in_qw4), ("--out-qw4", args.out_qw4)):
        if os.path.realpath(p_val).startswith("/content/drive"):
            print(f"[Stage 2A] WARNING: {p_lbl} '{p_val}' is on DriveFS FUSE; copy to local /content/apex_out/ for safe mmap & fast I/O!")
    if not math.isfinite(args.ridge_scales) or args.ridge_scales < 0.0:
        raise ValueError(f"--ridge-scales must be finite and >= 0, got {args.ridge_scales}")

    if args.purge_hf_cache:
        purge_hf_hub_cache(tag="Stage 2A")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_gpu_math_smoke_against_c11(codec, dev)
    out_p = run_stage2a_distill(
        codec, args.in_qw4, args.out_qw4, args.cache_dir,
        ridge_scales=args.ridge_scales,
        enable_shared_absorb=args.shared_absorb,
        enable_stage2b_head=args.stage2b_head,
        stage2b_only=args.stage2b_only,
        teacher_lm_head_model=args.teacher_lm_head_model,
        device=dev,
    )
    if args.drive_dir:
        backup_files_to_drive([out_p], args.drive_dir, tag="Stage 2A")


if __name__ == "__main__":
    main()

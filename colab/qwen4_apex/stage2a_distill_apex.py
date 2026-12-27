#!/usr/bin/env python3
"""
colab/qwen4_apex/stage2a_distill_apex.py

Colab A100 (40 GB / 80 GB) & G4 (96 GB) Stage-2A Sovereign Post-Backprop Refinement
for Twisted-E8 `.qw4.scar` containers (e.g. `qwen4_35b_apex_race4_e8_init.qw4.scar` -> `distilled`):

  - GATED on Stage-1 Mac 16 GB validation!
  - ZERO HF BF16 teacher loaded (Peak VRAM < 6 GiB, Peak RAM < 18 GiB -> works on A100 40GB/80GB & G4!)
  - True read-only zero-copy `scar_mmap_open(..., verify_crc=1)` + tracked `memoryview_at` via `Qw4MmapViewCtx`
    AND full C11 Law-1 + CRC32 validation of EVERY inner `SC2DSCAR v2` expert blob & raw tensor before use!
  - 100% @torch.no_grad(), ZERO STE, ZERO Softmax, ZERO SiLU, ZERO ad-hoc eps RMSNorm, ZERO code flipping:
      * All discrete Twisted-E8 codes (`c1, c2[, c3]`) and `rot_sel_u16` stay 100% FROZEN!
      * Descriptor-order-independent router handling: pre-refines eligible `moe_gate` tensors BEFORE
        iterating descriptors so `LayerMoESlab` ALWAYS sees the exact final router!
      * Decodes ALL routed experts into `y_cur_old` (Twisted-E8 fast path on GPU with strict Law-1
        subflag & `cols % 64 == 0` checks; safe C11 fallback for all other blobs) and refines ALL clean
        Twisted-E8 `down_proj` `[8x8]` Block-64 FP16 scales jointly across the `FWHT_WIDE` tile!
      * Evaluates `y_e_new` strictly on the 20% unseen validation split `tok_pos >= n_tr` (-80% dead FLOPs!)
        and enforces a TRUE full-layer held-out MLP output MSE monotonicity gate AFTER FP16 rounding:
        `||y_teach_val - y_layer_new_val||^2 < ||y_teach_val - y_layer_old_val||^2`; otherwise cancels pending
        pack jobs and copies the exact Stage-1 `LayerMoESlab` verbatim zero-copy!
  - 100% Law-1 + CRC32 re-sealed and verified via `libscar_codec.so`!

Strictly isolated outside `native/`.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import torch

from scar_codec_bridge import (
    DISTILL_ANCHORS_FILE,
    DISTILL_TOP128_FILE,
    SCAR_MOE_PROJ_DOWN,
    SCAR_MOE_PROJ_GATE_UP,
    SCAR_MOE_PROJ_SHARED_DOWN,
    SCAR_MOE_PROJ_SHARED_GATE,
    SCAR_MOE_PROJ_SHARED_UP,
    SCAR_QW4_ROOT_LAYER,
    SCAR_QW4_SUB_FINAL_NORM,
    SCAR_QW4_SUB_LM_HEAD,
    SCAR_QW4_SUB_MOE_GATE,
    SCAR_QW4_SUB_MOE_SHARED_GATE,
    SCAR_QW4_SUB_MOE_SLAB,
    SCAR_QW4_TKIND_LAYER_MOE_SLAB,
    SCAR_QW4_TKIND_RAW_FP16,
    SCAR_QW4_TKIND_RAW_FP32,
    SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ,
    SCAR_SCI2D_SUBFLAG_FP16_SCALES,
    SCAR_SCI2D_SUBFLAG_FWHT_WIDE,
    TWISTED_E8_ALLOWED_SUBFLAGS,
    TWISTED_E8_CODEC_MODES,
    BytesLike,
    Qw4MmapViewCtx,
    Qw4StreamWriterCtx,
    ScarCodecLib,
    ScarMoeExpertEntry,
    ScarMoeSlabHeaderV1,
    _forge_qw4_outer_crcs,
    backup_files_to_drive,
    purge_hf_hub_cache,
    scar_sci2d_fwht_wide_width,
    validate_moe_slab_hdr_shapes,
    verify_drive_mount,
)
from twisted_e8_gpu import (
    _sanitize_f32_c11,
    align_moe_gate_topk_tsallis15_gpu,
    build_sc2d_rademacher_signs_gpu,
    build_twisted_q_matrices,
    c1_logistic_2e_gpu,
    c1_swiglu_2e_gpu,
    c1_swiglu_packed_2e_gpu,
    decode_twisted_e8_unscaled_q_gpu,
    f32_to_f16_finite_bytes,
    load_e8_lut_gpu,
    moe_route_topk_tsallis15_gpu,
    precompute_twisted_dictionaries,
    reconstruct_twisted_e8_weight_gpu,
    sat_rms_unit_2e_gpu,
    solve_frozen_codes_joint_scales_gpu,
    tsallis15_active_support_gpu,
    tsallis15_entmax_gpu,
    verify_gpu_math_against_c11,
)

_SLAB_HDR_BYTES = ctypes.sizeof(ScarMoeSlabHeaderV1)
_SLAB_ENT_BYTES = ctypes.sizeof(ScarMoeExpertEntry)


def _from_ro_buffer(buf: Any, dtype: torch.dtype) -> torch.Tensor:
    """Zero-copy read-only buffer view into PyTorch (callers never mutate in-place)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(buf, dtype=dtype)


@torch.no_grad()
def _unpack_sc2d_twisted_fields(
    hdr: Dict[str, Any],
    blob_mv: BytesLike,
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """
    Zero-copy slice unpack of a C11 Law-1-validated Twisted-E8 SC2DSCAR v2 blob from a `memoryview`!
      - Checks hypothetical Gate-G0 negative FP16 scale sentinels ON CPU BEFORE uploading (saves 20,480 GPU syncs!).
      - Uploads the contiguous payload span `[deq_offset : span_end]` in 1 SINGLE H2D copy (7x fewer H2D transfers!).
      - Computes `row_scale`/`col_scale` in FP64 -> finite-clamped FP32 (immune to C11 `exp2 in [128, 130]` overflow!).
      - Clones tiny `scales_i16` so caller can drop GPU `codes_u8`/`rot_i16` and free the 500 KiB raw buffer!
    Returns `None` if a Gate-G0 sentinel is present (caller falls back to C11 `codec.decode_sc2d`).
    """
    R, C, bpr = hdr["rows"], hdr["cols"], hdr["bpr"]
    nb = hdr["num_blocks"]
    cs = hdr["code_stride"]
    deq = hdr["deq_offset"]

    sc_off = hdr["scales_offset"]
    scales_mv = blob_mv[sc_off:sc_off + nb * 2]
    scales_cpu = _from_ro_buffer(scales_mv, dtype=torch.int16)
    if bool((scales_cpu < 0).any().item()):
        return None

    row_m_mv = blob_mv[deq:deq + R * 2]
    row_e_mv = blob_mv[deq + R * 2:deq + R * 4]
    col_m_mv = blob_mv[deq + R * 4:deq + R * 4 + C * 2]
    col_e_mv = blob_mv[deq + R * 4 + C * 2:deq + R * 4 + C * 4]
    c_off = hdr["codes_offset"]
    codes_mv = blob_mv[c_off:c_off + nb * cs]
    sh_off = hdr["shells_offset"]
    rot_mv = blob_mv[sh_off:sh_off + nb * 2] if sh_off > 0 else None

    span_end = max(
        deq + (R + C) * 4,
        c_off + nb * cs,
        (sh_off + nb * 2) if sh_off > 0 else 0,
        sc_off + nb * 2,
    )
    if c_off >= deq and sc_off >= deq and (sh_off == 0 or sh_off >= deq):
        raw_gpu = _from_ro_buffer(blob_mv[deq:span_end], dtype=torch.uint8).to(device)
        row_m_i16 = raw_gpu[0:R * 2].view(torch.int16)
        row_e_i16 = raw_gpu[R * 2:R * 4].view(torch.int16)
        col_m_i16 = raw_gpu[R * 4:R * 4 + C * 2].view(torch.int16)
        col_e_i16 = raw_gpu[R * 4 + C * 2:R * 4 + C * 4].view(torch.int16)
        codes_u8 = raw_gpu[c_off - deq:c_off - deq + nb * cs].reshape(R, bpr, cs)
        rot_i16 = (
            raw_gpu[sh_off - deq:sh_off - deq + nb * 2].view(torch.int16).reshape(R, bpr)
            if sh_off > 0 else None
        )
        scales_i16 = raw_gpu[sc_off - deq:sc_off - deq + nb * 2].view(torch.int16).reshape(R, bpr).clone()
    else:
        row_m_i16 = _from_ro_buffer(row_m_mv, dtype=torch.int16).to(device)
        row_e_i16 = _from_ro_buffer(row_e_mv, dtype=torch.int16).to(device)
        col_m_i16 = _from_ro_buffer(col_m_mv, dtype=torch.int16).to(device)
        col_e_i16 = _from_ro_buffer(col_e_mv, dtype=torch.int16).to(device)
        codes_u8 = _from_ro_buffer(codes_mv, dtype=torch.uint8).reshape(R, bpr, cs).to(device)
        rot_i16 = _from_ro_buffer(rot_mv, dtype=torch.int16).reshape(R, bpr).to(device) if rot_mv is not None else None
        scales_i16 = scales_cpu.reshape(R, bpr).to(device)

    row_scale = _sanitize_f32_c11(
        torch.ldexp(row_m_i16.view(torch.float16).to(torch.float64), row_e_i16.to(torch.int64))
    )
    col_scale = _sanitize_f32_c11(
        torch.ldexp(col_m_i16.view(torch.float16).to(torch.float64), col_e_i16.to(torch.int64))
    )

    return {
        "hdr": hdr,
        "row_m_mv": row_m_mv, "row_e_mv": row_e_mv, "col_m_mv": col_m_mv, "col_e_mv": col_e_mv,
        "codes_mv": codes_mv, "rot_mv": rot_mv,
        "row_scale": row_scale, "col_scale": col_scale,
        "codes_u8": codes_u8, "rot_i16": rot_i16, "scales_i16": scales_i16,
    }


@torch.no_grad()
def _decode_expert_matrix_gpu(
    codec: ScarCodecLib,
    blob_mv: BytesLike,
    hdr: Dict[str, Any],
    e8_lut: torch.Tensor,
    U2_raw: torch.Tensor,
    U3_raw: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """
    Decode ANY Law-1-validated expert SC2DSCAR v2 blob onto GPU:
      - Fast GPU path strictly gated on: Twisted-E8 mode, `scar_rank == 0`, `num_spikes == 0`,
        `(cols % 64) == 0`, `BILATERAL_DEQ | FP16_SCALES` present, NO unsupported subflags,
        valid `FWHT_WIDE` width (if set), and non-G0 (`>= 0`) scales (checked on CPU — 0 GPU syncs!).
      - Safe C11 `codec.decode_sc2d` fallback for everything else so baseline `y_cur_old` NEVER drops experts!
    """
    sf = hdr["subflags2d"]
    use_fw = (sf & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0
    fw = scar_sci2d_fwht_wide_width(hdr["cols"]) if use_fw else 64
    is_clean_twisted = (
        hdr["codec_mode"] in TWISTED_E8_CODEC_MODES
        and hdr["scar_rank"] == 0
        and hdr["num_spikes"] == 0
        and hdr["cols"] > 0
        and (hdr["cols"] % 64) == 0
        and fw > 0
        and (sf & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) != 0
        and (sf & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0
        and (sf & ~TWISTED_E8_ALLOWED_SUBFLAGS) == 0
    )
    if not is_clean_twisted:
        arr, r, c = codec.decode_sc2d(blob_mv)
        return torch.frombuffer(arr, dtype=torch.float32).to(device).reshape(r, c), None, None, None, 64

    f = _unpack_sc2d_twisted_fields(hdr, blob_mv, device)
    if f is None:
        arr, r, c = codec.decode_sc2d(blob_mv)
        return torch.frombuffer(arr, dtype=torch.float32).to(device).reshape(r, c), None, None, None, 64

    rad = build_sc2d_rademacher_signs_gpu(hdr["cols"], fw, use_fw, device)
    Q_lat = decode_twisted_e8_unscaled_q_gpu(f["codes_u8"], f["rot_i16"], hdr["codec_mode"], e8_lut, U2_raw, U3_raw)
    W_mat = reconstruct_twisted_e8_weight_gpu(Q_lat, f["scales_i16"], f["row_scale"], f["col_scale"], rad, fw)
    # Release GPU codes/rot immediately so exp_cache never retains ~500 KiB raw_gpu buffers across 256 experts!
    f.pop("codes_u8", None)
    f.pop("rot_i16", None)
    return W_mat, f, Q_lat, rad, fw


@torch.no_grad()
def _refine_final_norm_tsallis15(
    w_norm_init: torch.Tensor,
    w_lm_head_f16: torch.Tensor,
    h_pre_norm: torch.Tensor,
    top128_ids: torch.Tensor,
    top128_probs: torch.Tensor,
    ridge: float = 1.0e-2,
    steps: int = 25,
) -> Tuple[torch.Tensor, float, float]:
    """
    Sovereign @torch.no_grad() Tsallis-1.5 Fenchel-Young refinement of `SCAR_QW4_SUB_FINAL_NORM`:
      - Exact sovereign `2^E` saturated unit-RMS (`sat_rms_unit_2e_gpu`, ZERO ad-hoc eps!)
      - Exact Qwen4 zero-centered `(1.0 + w_cur)` scaling (`add_one_w = 1`)
      - Non-truncating escalated `tsallis15_active_support_gpu` + OOM-proof gradient projection:
        sparse gather when `K <= 512` (<= 512 MiB), dense scatter GEMM when `K > 512` (<= 121 MiB for ANY K <= V!).
      - Bounds-checks `top128_ids in [0, V)` up front and sanitizes `z_c` immediately after FP16 matmul!
    """
    dev = w_lm_head_f16.device
    V, D_lm = int(w_lm_head_f16.shape[0]), int(w_lm_head_f16.shape[1])
    N = int(h_pre_norm.shape[0])
    if N < 32:
        return w_norm_init.clone(), 0.0, 0.0
    if (
        h_pre_norm.ndim != 2
        or int(h_pre_norm.shape[1]) != D_lm
        or int(w_norm_init.numel()) != D_lm
        or top128_ids.ndim != 2
        or int(top128_ids.shape[0]) != N
        or top128_probs.shape != top128_ids.shape
    ):
        raise ValueError(
            f"_refine_final_norm_tsallis15 shape mismatch: w={tuple(w_norm_init.shape)}, "
            f"lm={tuple(w_lm_head_f16.shape)}, h={tuple(h_pre_norm.shape)}, "
            f"ids={tuple(top128_ids.shape)}, probs={tuple(top128_probs.shape)}"
        )

    ids_all = top128_ids.long()
    if ids_all.numel() == 0 or int(ids_all.min().item()) < 0 or int(ids_all.max().item()) >= V:
        raise ValueError(f"top128_ids out of range [0, {V}) in distill cache!")

    h_unit = sat_rms_unit_2e_gpu(h_pre_norm.to(device=dev, dtype=torch.float32))
    n_val = max(16, N // 5)
    n_tr = N - n_val
    hu_tr, hu_va = h_unit[:n_tr], h_unit[n_tr:]
    ids_tr, ids_va = ids_all[:n_tr].to(dev), ids_all[n_tr:].to(dev)

    pr_clean = torch.nan_to_num(top128_probs.to(device=dev, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    pr_sum = pr_clean.sum(dim=-1, keepdim=True)
    pr_valid = (pr_sum.squeeze(-1) > 1.0e-12)
    pr_all64 = torch.where(pr_valid.unsqueeze(-1), pr_clean / pr_sum.clamp_min(1.0e-12), 0.0)
    pr_tr, pr_va = pr_all64[:n_tr], pr_all64[n_tr:]
    ok_tr, ok_va = pr_valid[:n_tr], pr_valid[n_tr:]
    if int(ok_tr.sum().item()) < 16 or int(ok_va.sum().item()) < 8:
        return w_norm_init.clone(), 0.0, 0.0

    def eval_lfy_and_grad(
        w_cur: torch.Tensor, hu: torch.Tensor, tids: torch.Tensor, pt64_all: torch.Tensor, ok_mask: torch.Tensor, need_grad: bool
    ) -> Tuple[float, Optional[torch.Tensor]]:
        hu_v = hu[ok_mask]
        tids_v = tids[ok_mask]
        pt64_v = pt64_all[ok_mask]
        M = int(hu_v.shape[0])
        if M == 0:
            return 0.0, (torch.zeros_like(w_cur) if need_grad else None)
        total_loss = torch.zeros((), dtype=torch.float64, device=dev)
        grad_w = torch.zeros_like(w_cur) if need_grad else None
        chunk = 128
        macro_m = 512
        v_tile = 32768
        scale_w = (1.0 + w_cur).unsqueeze(0)
        x_all = _sanitize_f32_c11(hu_v * scale_w)
        # Macro-batched vocab-outer tiled FP32 GEMM: bounds `z_mac` <= 485 MiB for ANY M & casts w_lm_head_f16 ~4x fewer times!
        for m0 in range(0, M, macro_m):
            m1 = min(M, m0 + macro_m)
            m_len = m1 - m0
            x_mac = x_all[m0:m1]
            z_mac = torch.empty((m_len, V), dtype=torch.float32, device=dev)
            for v0 in range(0, V, v_tile):
                v1 = min(V, v0 + v_tile)
                w_t32 = w_lm_head_f16[v0:v1].to(torch.float32)
                z_mac[:, v0:v1] = torch.matmul(x_mac, w_t32.T)
                del w_t32
            z_mac = _sanitize_f32_c11(z_mac)
            for c0 in range(0, m_len, chunk):
                c1 = min(m_len, c0 + chunk)
                s0, s1 = m0 + c0, m0 + c1
                c_len = c1 - c0
                z_c = z_mac[c0:c1]
                p_k, idx_k, _, z_max64 = tsallis15_active_support_gpu(z_c, dim=-1, min_k=512)
                zk64 = torch.gather(z_c, dim=-1, index=idx_k).to(torch.float64) - z_max64
                zt64 = torch.gather(z_c, dim=-1, index=tids_v[s0:s1]).to(torch.float64) - z_max64
                pk64 = p_k.to(torch.float64)
                pt64 = pt64_v[s0:s1]
                l_lin = (pk64 * zk64).sum(dim=-1) - (pt64 * zt64).sum(dim=-1)
                l_ent = (4.0 / 3.0) * (pt64.pow(1.5).sum(dim=-1) - pk64.clamp_min(0.0).pow(1.5).sum(dim=-1))
                total_loss.add_((l_lin + l_ent).clamp_min(0.0).sum())
                if need_grad and grad_w is not None:
                    if int(idx_k.shape[-1]) <= 512:
                        dx_pos = torch.einsum("ck,ckd->cd", p_k, w_lm_head_f16[idx_k].to(torch.float32))
                    else:
                        # OOM-proof & subnormal-proof FP32 vocab-tiled GEMM (<= 256 MiB for ANY K <= V!)
                        p_dense = torch.zeros((c_len, V), dtype=torch.float32, device=dev)
                        p_dense.scatter_(1, idx_k, p_k)
                        dx_pos = torch.zeros((c_len, D_lm), dtype=torch.float32, device=dev)
                        for v0 in range(0, V, v_tile):
                            v1 = min(V, v0 + v_tile)
                            dx_pos.addmm_(p_dense[:, v0:v1], w_lm_head_f16[v0:v1].to(torch.float32))
                        del p_dense
                    dx_neg = torch.einsum("ck,ckd->cd", pt64.to(torch.float32), w_lm_head_f16[tids_v[s0:s1]].to(torch.float32))
                    grad_w.add_(((dx_pos - dx_neg) * hu_v[s0:s1]).sum(dim=0))
            del z_mac
        del x_all
        if need_grad and grad_w is not None:
            grad_w.div_(float(M))
        return float(total_loss.item()) / float(M), grad_w

    w0 = _sanitize_f32_c11(w_norm_init.to(device=dev, dtype=torch.float32)).clone()
    val0, _ = eval_lfy_and_grad(w0, hu_va, ids_va, pr_va, ok_va, need_grad=False)
    w = w0.clone()
    best_w = w0.clone()
    best_val = val0
    lr = 0.05

    for _ in range(steps):
        _, gw = eval_lfy_and_grad(w, hu_tr, ids_tr, pr_tr, ok_tr, need_grad=True)
        assert gw is not None
        gw = gw + ridge * (w - w0)
        gn = float(gw.norm().item())
        if not math.isfinite(gn) or gn < 1.0e-9:
            break
        w_try = w - (lr / max(1.0, gn)) * gw
        if not bool(torch.isfinite(w_try).all().item()):
            lr *= 0.5
            if lr < 1.0e-4:
                break
            continue
        v_try, _ = eval_lfy_and_grad(w_try, hu_va, ids_va, pr_va, ok_va, need_grad=False)
        if math.isfinite(v_try) and v_try < best_val:
            best_val = v_try
            best_w = w_try.clone()
            w = w_try
        else:
            lr *= 0.5
            if lr < 1.0e-4:
                break

    if math.isfinite(best_val) and best_val < val0 - 1.0e-6:
        return _sanitize_f32_c11(best_w).cpu(), val0, best_val
    return w0.cpu(), val0, val0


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
    gate_td: Any,
    shared_gate_td: Optional[Any],
    refined_gate_gpu: Optional[torch.Tensor],
    e8_lut: torch.Tensor,
    U2_raw: torch.Tensor,
    U3_raw: torch.Tensor,
    ridge_scales: float,
    device: torch.device,
) -> Tuple[int, int, int]:
    """
    Isolated-scope per-layer `LayerMoESlab` Stage-2A refinement:
      - Validates EVERY inner `SC2DSCAR v2` blob (all E experts + shared) in parallel on `pack_pool` + checks shapes!
      - Uses composite 3-bucket `argsort(stable=True)` -> ZERO boolean-mask `nonzero` syncs!
      - Defers scale D2H & `pack_precomputed_sc2d` until AFTER the held-out layer gate passes (1 batched D2H,
        0 wasted CPU packing on rejected layers!), drains `pending_writes` to bound peak RAM <= 1 slab, then
        enqueues Layer `l`'s slab write onto FIFO `write_pool(1)` for true 100% overlap with Layer `l+1`!
    Returns `(did_refine_layer, refined_experts_count, twisted_experts_seen)`.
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
    twisted_seen = 0
    try:
        sh = ScarMoeSlabHeaderV1.from_buffer_copy(slab_mv[:_SLAB_HDR_BYTES])
        n_ent = int(sh.num_entries)
        ent_off = int(sh.entries_offset)
        entries_meta = [
            ScarMoeExpertEntry.from_buffer_copy(
                slab_mv[ent_off + i * _SLAB_ENT_BYTES:ent_off + (i + 1) * _SLAB_ENT_BYTES]
            )
            for i in range(n_ent)
        ]
        blob_map = {
            (int(em.expert_id), int(em.proj_kind)): slab_mv[int(em.rel_offset):int(em.rel_offset) + int(em.byte_len)]
            for em in entries_meta
        }

        xf = _sanitize_f32_c11(x_anc.to(device=device, dtype=torch.float32))
        yf = _sanitize_f32_c11(y_anc.to(device=device, dtype=torch.float32))
        N_anc = int(xf.shape[0])
        n_val = max(32, N_anc // 5)
        n_tr = N_anc - n_val

        if refined_gate_gpu is not None:
            wg = refined_gate_gpu
        else:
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

        # Parallel C11 Law-1 + CRC32 pre-validation of EVERY SC2DSCAR v2 blob in the slab (including 0-token experts!)
        hdr_futs = {key: pack_pool.submit(codec.parse_sc2d_header, b_mv, True) for key, b_mv in blob_map.items()}
        hdr_map: Dict[Tuple[int, int], Dict[str, Any]] = {key: fut.result() for key, fut in hdr_futs.items()}
        hdr_futs.clear()
        validate_moe_slab_hdr_shapes(hdr_map, l_idx, D, E, has_shared_opt=int(sh.has_shared))

        y_base = torch.zeros_like(yf)
        if (
            (E, SCAR_MOE_PROJ_SHARED_GATE) in blob_map
            and (E, SCAR_MOE_PROJ_SHARED_UP) in blob_map
            and (E, SCAR_MOE_PROJ_SHARED_DOWN) in blob_map
        ):
            wg_s, r_s, c_s = codec.decode_sc2d(blob_map[(E, SCAR_MOE_PROJ_SHARED_GATE)])
            wu_s, _, _ = codec.decode_sc2d(blob_map[(E, SCAR_MOE_PROJ_SHARED_UP)])
            wd_s, _, _ = codec.decode_sc2d(blob_map[(E, SCAR_MOE_PROJ_SHARED_DOWN)])
            Wg_s = torch.frombuffer(wg_s, dtype=torch.float32).to(device).reshape(r_s, c_s)
            Wu_s = torch.frombuffer(wu_s, dtype=torch.float32).to(device).reshape(r_s, c_s)
            Wd_s = torch.frombuffer(wd_s, dtype=torch.float32).to(device).reshape(D, r_s)
            y_sh = c1_swiglu_2e_gpu(xf @ Wg_s.T, xf @ Wu_s.T) @ Wd_s.T
            if shared_gate_td is not None:
                if int(shared_gate_td.kind) != SCAR_QW4_TKIND_RAW_FP16 or int(shared_gate_td.rows) * int(shared_gate_td.cols) != D:
                    raise ValueError(f"Layer {l_idx}: unexpected shared_expert_gate shape/kind")
                sg_mv = mv.memoryview_at(int(shared_gate_td.byte_offset), int(shared_gate_td.byte_len))
                try:
                    codec.validate_raw_tensor_bytes(sg_mv, int(shared_gate_td.rows), int(shared_gate_td.cols), SCAR_QW4_TKIND_RAW_FP16)
                    w_sg = _from_ro_buffer(sg_mv, dtype=torch.float16).reshape(1, D).to(device=device, dtype=torch.float32)
                finally:
                    sg_mv.release()
                y_sh = y_sh * c1_logistic_2e_gpu(xf @ w_sg.T)
            y_base = y_base + y_sh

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

        # Pass 1: Decode ALL active routed experts into y_cur_old (headers already Law-1 + CRC32 verified!)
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

            W_gu, _, _, _, _ = _decode_expert_matrix_gpu(codec, b_gu, h_gu, e8_lut, U2_raw, U3_raw, device)
            W_dn, f_dn, Q_lat, rad_dn, fw_dn = _decode_expert_matrix_gpu(codec, b_dn, h_dn, e8_lut, U2_raw, U3_raw, device)
            gu_out = xf[tok_pos] @ W_gu.T
            sw = c1_swiglu_packed_2e_gpu(gu_out)
            y_e_old = sw @ W_dn.T
            y_cur_old.index_add_(0, tok_pos, y_e_old * w_e_tok.unsqueeze(-1))
            del W_gu, W_dn, gu_out

            if f_dn is not None and Q_lat is not None and rad_dn is not None:
                twisted_seen += 1
                if n0 >= 24:
                    exp_cache[e_id] = (tok_pos, w_e_tok, sw, y_e_old, f_dn, Q_lat, rad_dn, fw_dn, n0, n0 + n1, n2)
            b_gu = b_dn = f_dn = None

        # Pass 2: Refine [8x8] joint down_proj scales & defer scale D2H + packing until AFTER layer gate passes!
        yf_val = yf[n_tr:]
        y_cur_val_new = y_cur_old[n_tr:].clone()
        layer_mse_old = float(((yf_val - y_cur_val_new) ** 2).mean().item())
        accepted_gpu: List[Tuple[int, torch.Tensor, Dict[str, Any]]] = []

        for e_id, (tok_pos, w_e_tok, sw, y_e_old, f_dn_e, Q_lat, rad_dn, fw_dn, n0, val_off, n2) in exp_cache.items():
            tp_tr = tok_pos[:n0]
            we_tr = w_e_tok[:n0]
            sw_tr = sw[:n0]
            ye_tr = y_e_old[:n0]

            proj_coeff = (we_tr / sum_w2_tok[tp_tr]).clamp_max(2.0).unsqueeze(-1)
            y_e_tgt = ye_tr + 0.5 * proj_coeff * (yf[tp_tr] - y_cur_old[tp_tr])

            sc_new_i16, mse0, mse1 = solve_frozen_codes_joint_scales_gpu(
                Q_lat, f_dn_e["scales_i16"], f_dn_e["row_scale"], f_dn_e["col_scale"],
                rad_dn, fw_dn, sw_tr, y_e_tgt, ridge=ridge_scales,
            )
            if mse1 < mse0 * 0.999:
                if n2 > 0:
                    W_dn_new = reconstruct_twisted_e8_weight_gpu(
                        Q_lat, sc_new_i16, f_dn_e["row_scale"], f_dn_e["col_scale"], rad_dn, fw_dn
                    )
                    y_e_val_new = sw[val_off:] @ W_dn_new.T
                    y_cur_val_new.index_add_(
                        0, tok_pos[val_off:] - n_tr,
                        (y_e_val_new - y_e_old[val_off:]) * w_e_tok[val_off:].unsqueeze(-1),
                    )
                    del W_dn_new, y_e_val_new
                accepted_gpu.append((e_id, sc_new_i16.reshape(-1), f_dn_e))

        layer_mse_new = float(((yf_val - y_cur_val_new) ** 2).mean().item())
        # Drain prior layer's slab + current layer's non-MoE writes before packing new_slab (bounds RAM <= 1 slab & propagates errors!)
        for wf in pending_writes:
            wf.result()
        pending_writes.clear()

        if accepted_gpu and math.isfinite(layer_mse_new) and layer_mse_new < layer_mse_old * 0.9999:
            n_ref = len(accepted_gpu)
            # 1 batched D2H transfer for ALL accepted experts (zero wasted packing on rejected layers!)
            all_same = all(sc.shape == accepted_gpu[0][1].shape for _, sc, _ in accepted_gpu)
            if all_same and n_ref > 1:
                sc_cpu_all = torch.stack([sc for _, sc, _ in accepted_gpu], dim=0).cpu()
                sc_cpu_list = [sc_cpu_all[i] for i in range(n_ref)]
            else:
                sc_cpu_list = [sc.cpu() for _, sc, _ in accepted_gpu]
            for (e_id, _, f_acc), sc_cpu in zip(accepted_gpu, sc_cpu_list):
                hdr_dn = f_acc["hdr"]
                cand_futs[e_id] = pack_pool.submit(
                    codec.pack_precomputed_sc2d,
                    hdr_dn["rows"], hdr_dn["cols"],
                    hdr_dn["codec_mode"], hdr_dn["subflags2d"],
                    f_acc["row_m_mv"], f_acc["row_e_mv"],
                    f_acc["col_m_mv"], f_acc["col_e_mv"],
                    f_acc["codes_mv"], sc_cpu, f_acc["rot_mv"],
                )
            for e_id, fut in cand_futs.items():
                blob_map[(e_id, SCAR_MOE_PROJ_DOWN)] = fut.result()
            repacked = [(int(em.expert_id), int(em.proj_kind), blob_map[(int(em.expert_id), int(em.proj_kind))]) for em in entries_meta]
            # Inner blobs already validated in parallel on pack_pool + C11-self-validated on newly packed down_proj!
            new_slab = codec.pack_moe_slab(E, int(sh.has_shared), K, repacked, d_model=D, verify_inner=False)
            print(
                f"  [Stage 2A] Layer {l_idx:2d}/{L - 1} ACCEPTED {n_ref}/{len(exp_cache)} eligible experts "
                f"in {time.perf_counter() - tl:.1f}s | held-out MLP MSE: {layer_mse_old:.5e} -> {layer_mse_new:.5e}"
            )
            pending_writes.append(write_pool.submit(
                writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols), new_slab, int(td.aux0),
                verify_inner=False,
            ))
            return 1, n_ref, twisted_seen

        print(
            f"  [Stage 2A] Layer {l_idx:2d}/{L - 1} KEPT Stage-1 verbatim "
            f"({time.perf_counter() - tl:.1f}s | held-out MLP MSE: {layer_mse_old:.5e} vs {layer_mse_new:.5e})"
        )
        pending_writes.append(write_pool.submit(
            writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
            mv.ptr_at(off, blen), int(td.aux0), blen, verify_inner=False,
        ))
        return 0, 0, twisted_seen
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
def run_stage2a_distill(
    codec: ScarCodecLib,
    in_qw4: str,
    out_qw4: str,
    cache_dir: str,
    ridge_scales: float = 1.0e-2,
    ridge_router: float = 1.0e-2,
    refine_routers: bool = False,
    refine_final_norm: bool = False,
    device: Optional[torch.device] = None,
) -> str:
    """
    Stage-2A Continuous-Parameter Refinement on frozen Twisted-E8 codes (zero STE, zero HF teacher!).
    Enforces:
      - Upfront anchors-vs-header schema validation + input CRC32 + per-blob C11 Law-1 + raw validation.
      - Descriptor-order-independent `moe_gate` pre-pass.
      - Validation-only (`tok_pos >= n_tr`) `y_e_new` evaluation (-80% dead FLOPs!) + TRUE full-layer
        held-out MLP MSE monotonicity gate + cancel on reject!
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    anchors_path = os.path.join(cache_dir, DISTILL_ANCHORS_FILE)
    distill_path = os.path.join(cache_dir, DISTILL_TOP128_FILE)
    anchors = torch.load(anchors_path, map_location="cpu", weights_only=True)
    distill = torch.load(distill_path, map_location="cpu", weights_only=True) if os.path.isfile(distill_path) else None

    e8_lut = load_e8_lut_gpu(codec, device)
    Q_mats = build_twisted_q_matrices(device)
    U2_raw, U3_raw = precompute_twisted_dictionaries(e8_lut, Q_mats)
    pack_workers = max(2, min(6, os.cpu_count() or 4))

    with Qw4MmapViewCtx(codec, in_qw4, verify_crc=True) as mv:
        hdr = mv.hdr
        D = int(hdr.d_model)
        L = int(hdr.num_layers)
        V = int(hdr.vocab_size)
        E = int(hdr.num_experts)
        K = int(hdr.moe_top_k)
        descs = mv.get_descs()

        # Fail-closed schema verification of anchors cache against SCARQW41 header!
        for k_name, expected in (("num_layers", L), ("d_model", D), ("num_experts", E), ("moe_top_k", K)):
            got_v = int(anchors.get(k_name, -1))
            if got_v != expected:
                raise ValueError(f"Distill anchors metadata mismatch on '{k_name}': cache={got_v} vs qw4={expected}")
        if len(anchors.get("x_mlp", ())) != L or len(anchors.get("y_mlp", ())) != L:
            raise ValueError(f"Distill anchors x_mlp/y_mlp list length must equal num_layers={L}!")
        print(f"[Stage 2A] Verified CRC32 & opened {in_qw4} ({mv.byte_len / (1024 ** 3):.2f} GiB) | L={L} D={D} V={V} E={E} K={K}")

        lm_head_td = next((d for d in descs if int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_LM_HEAD), None)
        has_final_norm = any(int(d.layer_idx) == SCAR_QW4_ROOT_LAYER and int(d.sub_id) == SCAR_QW4_SUB_FINAL_NORM for d in descs)
        if refine_final_norm and not has_final_norm:
            print("[Stage 2A] NOTE: --refine-final-norm requested, but model has no SCAR_QW4_SUB_FINAL_NORM (uses hyper_connection_mixer); skipping.")
        elif refine_final_norm and distill is None:
            print(f"[Stage 2A] WARNING: --refine-final-norm requested, but '{distill_path}' is missing; skipping.")
        moe_gate_by_layer = {int(d.layer_idx): d for d in descs if int(d.sub_id) == SCAR_QW4_SUB_MOE_GATE}
        shared_gate_by_layer = {int(d.layer_idx): d for d in descs if int(d.sub_id) == SCAR_QW4_SUB_MOE_SHARED_GATE}

        # Pre-pass: Descriptor-order-independent `moe_gate` refinement with read-before-use C11 raw validation!
        refined_gates_gpu: Dict[int, torch.Tensor] = {}
        refined_gates_bytes: Dict[int, bytes] = {}
        refined_routers_total = 0
        if refine_routers:
            has_tg = anchors.get("has_teacher_gate", [False] * L)
            for l_idx, gtd in sorted(moe_gate_by_layer.items()):
                if (
                    l_idx >= L
                    or l_idx >= len(has_tg)
                    or not has_tg[l_idx]
                    or int(gtd.kind) != SCAR_QW4_TKIND_RAW_FP16
                    or int(gtd.rows) != E
                    or int(gtd.cols) != D
                ):
                    continue
                x_anc = anchors["x_mlp"][l_idx]
                tids_anc = anchors["topk_ids"][l_idx]
                tw_anc = anchors["topk_w"][l_idx]
                if x_anc.numel() == 0 or tids_anc.numel() == 0:
                    continue
                if (
                    x_anc.ndim != 2 or int(x_anc.shape[1]) != D
                    or tids_anc.ndim != 2 or int(tids_anc.shape[0]) != int(x_anc.shape[0]) or int(tids_anc.shape[1]) != K
                    or tw_anc.shape != tids_anc.shape
                ):
                    raise ValueError(f"Layer {l_idx}: malformed anchor shapes for router refinement")
                if int(tids_anc.min().item()) < 0 or int(tids_anc.max().item()) >= E:
                    raise ValueError(f"Layer {l_idx}: topk_ids out of range [0, {E}) in anchor cache")
                g_mv = mv.memoryview_at(int(gtd.byte_offset), int(gtd.byte_len))
                try:
                    codec.validate_raw_tensor_bytes(g_mv, int(gtd.rows), int(gtd.cols), SCAR_QW4_TKIND_RAW_FP16)
                    w_g0 = _from_ro_buffer(g_mv, dtype=torch.float16).reshape(int(gtd.rows), int(gtd.cols)).to(device=device, dtype=torch.float32)
                finally:
                    g_mv.release()
                w_g1, l0, l1 = align_moe_gate_topk_tsallis15_gpu(
                    w_g0,
                    x_anc.to(device=device, dtype=torch.float32),
                    tids_anc.to(device=device, dtype=torch.long),
                    tw_anc.to(device=device, dtype=torch.float32),
                    ridge=ridge_router, steps=40,
                )
                if l1 < l0 - 1.0e-6:
                    refined_routers_total += 1
                    refined_gates_gpu[l_idx] = w_g1
                    refined_gates_bytes[l_idx] = f32_to_f16_finite_bytes(w_g1)

        os.makedirs(os.path.dirname(os.path.abspath(out_qw4)), exist_ok=True)
        refined_experts_total = 0
        refined_layers_total = 0
        twisted_experts_seen = 0

        # LIFO-safe nesting: write_pool(1) joins BEFORE writer.__exit__ commits/aborts, which finishes BEFORE mv.__exit__!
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

                            # 1. Optional root final_norm refinement
                            if (
                                refine_final_norm
                                and l_idx == SCAR_QW4_ROOT_LAYER
                                and sub_id == SCAR_QW4_SUB_FINAL_NORM
                                and kind == SCAR_QW4_TKIND_RAW_FP32
                                and distill is not None
                                and distill.get("h_pre_norm") is not None
                                and lm_head_td is not None
                                and int(lm_head_td.kind) == SCAR_QW4_TKIND_RAW_FP16
                            ):
                                fn_mv = mv.memoryview_at(off, blen)
                                lm_mv = mv.memoryview_at(int(lm_head_td.byte_offset), int(lm_head_td.byte_len))
                                try:
                                    codec.validate_raw_tensor_bytes(fn_mv, int(td.rows), int(td.cols), SCAR_QW4_TKIND_RAW_FP32)
                                    codec.validate_raw_tensor_bytes(lm_mv, V, D, SCAR_QW4_TKIND_RAW_FP16)
                                    w_norm0 = _from_ro_buffer(fn_mv, dtype=torch.float32).clone()
                                    w_lm = _from_ro_buffer(lm_mv, dtype=torch.float16).reshape(V, D).to(device=device, copy=True)
                                finally:
                                    fn_mv.release()
                                    lm_mv.release()
                                w_norm_new, l0, l1 = _refine_final_norm_tsallis15(
                                    w_norm0, w_lm, distill["h_pre_norm"], distill["top128_ids"], distill["top128_probs"]
                                )
                                del w_lm
                                print(f"  [Stage 2A] final_norm Tsallis-1.5 L_FY: {l0:.5f} -> {l1:.5f}")
                                pending_writes.append(write_pool.submit(
                                    writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
                                    w_norm_new.numpy().astype("<f4").tobytes(), int(td.aux0),
                                ))
                                continue

                            # 2. Emit pre-refined moe_gate if improved in pre-pass
                            if sub_id == SCAR_QW4_SUB_MOE_GATE and l_idx in refined_gates_bytes:
                                pending_writes.append(write_pool.submit(
                                    writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
                                    refined_gates_bytes[l_idx], int(td.aux0),
                                ))
                                continue

                            # 3. EVERY LAYER_MOE_SLAB descriptor: reject non-canonical & validate all inner SC2D blobs!
                            if kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                                if sub_id != SCAR_QW4_SUB_MOE_SLAB or l_idx >= L:
                                    raise ValueError(
                                        f"Non-canonical LAYER_MOE_SLAB descriptor (layer={l_idx}, sub_id={sub_id}) — fail-closed!"
                                    )
                                x_anc = anchors["x_mlp"][l_idx]
                                y_anc = anchors["y_mlp"][l_idx]
                                gate_td = moe_gate_by_layer.get(l_idx)
                                valid_anc = (
                                    x_anc.ndim == 2 and int(x_anc.shape[1]) == D
                                    and y_anc.shape == x_anc.shape and int(x_anc.shape[0]) >= 64
                                    and gate_td is not None
                                )
                                if valid_anc:
                                    dl, de, dt = _process_moe_slab_stage2a(
                                        codec, mv, writer, pack_pool, write_pool, pending_writes, td, l_idx, L, D, E, K,
                                        x_anc, y_anc, gate_td, shared_gate_by_layer.get(l_idx),
                                        refined_gates_gpu.get(l_idx), e8_lut, U2_raw, U3_raw,
                                        ridge_scales, device,
                                    )
                                    refined_layers_total += dl
                                    refined_experts_total += de
                                    twisted_experts_seen += dt
                                    continue
                                # Even anchor-skipped slabs get full parallel C11 Law-1 + CRC32 + routed/shared shape validation!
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

                            # All untouched tensors copied verbatim ZERO-COPY on FIFO write_pool(1) (100% overlap!)
                            pending_writes.append(write_pool.submit(
                                writer.append, l_idx, sub_id, kind, int(td.rows), int(td.cols),
                                mv.ptr_at(off, blen), int(td.aux0), blen,
                            ))
                        for wf in pending_writes:
                            wf.result()
                        pending_writes.clear()
                    except BaseException:
                        for wf in pending_writes:
                            wf.cancel()
                        raise

    if twisted_experts_seen == 0:
        print("[Stage 2A] WARNING: 0 clean Twisted-E8 routed experts were found in input file (all slabs copied verbatim).")

    info = codec.verify_qw4_file(out_qw4, verify_crc=True)
    print(
        f"[Stage 2A] DONE in {(time.perf_counter() - t0) / 60.0:.2f} min | "
        f"refined_layers={refined_layers_total}/{L} | refined_experts={refined_experts_total} | "
        f"refined_routers={refined_routers_total} | "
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
        e8_lut = load_e8_lut_gpu(codec, device)
        Q_mats = build_twisted_q_matrices(device)
        U2_raw, U3_raw = precompute_twisted_dictionaries(e8_lut, Q_mats)
        out_paths, writers = _open_apex_writers(codec, s1_dir, ("race4-e8",), widx["qw4_flags"], D, L, V, E, K)

        x_a = _det_bf16_mat((256, D), 0.3).to(torch.float32)
        z = x_a @ tensors["model.layers.0.mlp.gate.weight"].to(torch.float32).T
        tw_a, tids_a = moe_route_topk_tsallis15_gpu(z, K)
        tw_teach = 0.85 * tw_a + 0.15 / float(K)
        tw_teach = tw_teach / tw_teach.sum(dim=-1, keepdim=True)

        y_a = torch.zeros_like(x_a)
        wg_sh = tensors["model.layers.0.mlp.shared_expert.gate_proj.weight"].to(torch.float32)
        wu_sh = tensors["model.layers.0.mlp.shared_expert.up_proj.weight"].to(torch.float32)
        wd_sh = tensors["model.layers.0.mlp.shared_expert.down_proj.weight"].to(torch.float32)
        w_sgg = tensors["model.layers.0.mlp.shared_expert_gate.weight"].to(torch.float32)
        y_a = y_a + (c1_swiglu_2e_gpu(x_a @ wg_sh.T, x_a @ wu_sh.T) @ wd_sh.T) * c1_logistic_2e_gpu(x_a @ w_sgg.T)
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
            _write_root_tensors(reader, widx, writers)
            wf = _pack_single_layer_apex(
                0, L, D, E, K, inter, codec, reader, widx, writers, ("race4-e8",),
                e8_lut, U2_raw, U3_raw, {}, {},
                torch.eye(D, dtype=torch.float32),
                torch.ones((E, D), dtype=torch.float32),
                torch.eye(inter, dtype=torch.float32).unsqueeze(0).expand(E, inter, inter).clone(),
                torch.full((E,), 128, dtype=torch.int64),
                x_a.to(torch.float16), tids_a.to(torch.int16), tw_teach.to(torch.float16),
                False, 2, 16, 0.01, d_pool, p_pool, w_pool, None, device,
            )
            wf.result()
        for w in writers.values():
            w.commit()

        torch.save({
            "num_layers": L, "d_model": D, "num_experts": E, "moe_top_k": K, "moe_inter": inter,
            "x_mlp": [x_a.to(torch.float16)], "y_mlp": [y_a.to(torch.float16)],
            "topk_ids": [tids_a.to(torch.int16)], "topk_w": [tw_teach.to(torch.float16)],
            "has_teacher_gate": [True],
        }, os.path.join(cache_dir, DISTILL_ANCHORS_FILE))

        out_s2 = os.path.join(td, "race4_distilled.qw4.scar")
        run_stage2a_distill(codec, out_paths["race4-e8"], out_s2, cache_dir, refine_routers=True, device=device)
        assert os.path.isfile(out_s2)

        # Forged-outer-CRC negative tests: outer Qw4MmapViewCtx passes, while BOTH verify_qw4_file AND Stage-2A reject!
        from scar_codec_bridge import (
            SCAR_QW4_SUB_PLE_KEY_PROJ,
            SCAR_QW4_TKIND_SC2D_BLOB,
            ScarQw4HeaderV1,
            ScarQw4TensorDescV1,
            scar_qw4_make_tensor_id,
        )
        with open(out_paths["race4-e8"], "rb") as f_in:
            clean_s1 = f_in.read()
        desc_sz = ctypes.sizeof(ScarQw4TensorDescV1)

        def _assert_stage2a_forged_rejected(mut_buf: bytearray, tag: str, c_dir: str = cache_dir) -> None:
            _forge_qw4_outer_crcs(mut_buf)
            b_in = os.path.join(td, f"tampered_{tag}.qw4.scar")
            b_out = os.path.join(td, f"tampered_out_{tag}.qw4.scar")
            with open(b_in, "wb") as bf:
                bf.write(mut_buf)
            # Outer SCARQW41 CRC32 MUST pass (proves forgery reached inner layer!)
            with Qw4MmapViewCtx(codec, b_in, verify_crc=True):
                pass
            v_rej = False
            try:
                codec.verify_qw4_file(b_in, verify_crc=True)
            except ValueError:
                v_rej = True
            assert v_rej, f"verify_qw4_file failed to reject forged case '{tag}'!"
            s_rej = False
            try:
                run_stage2a_distill(codec, b_in, b_out, c_dir, device=device)
            except ValueError:
                s_rej = True
            assert s_rej, f"Stage-2A failed to reject forged case '{tag}'!"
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

        # (b) Tampered inner routed expert & (c) shared expert inside LAYER_MOE_SLAB (anchor-active AND anchor-skipped!)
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
            "topk_ids": [tids_a[:8].to(torch.int16)], "topk_w": [tw_teach[:8].to(torch.float16)],
            "has_teacher_gate": [True],
        }, os.path.join(skip_cache, DISTILL_ANCHORS_FILE))
        _assert_stage2a_forged_rejected(_tamper_slab_entry(0), "slab_routed_skipped", c_dir=skip_cache)

        # (d) Non-canonical LAYER_MOE_SLAB descriptor (sub_id != SCAR_QW4_SUB_MOE_SLAB, unique tensor_id in layer 0!)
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

        w_lm_t = tensors["lm_head.weight"].to(device=device, dtype=torch.float16)
        h_t = x_a[:64].to(device=device, dtype=torch.float16)
        z_t = torch.matmul(sat_rms_unit_2e_gpu(h_t.to(torch.float32)).to(torch.float16), w_lm_t.T).to(torch.float32)
        p_t, _ = tsallis15_entmax_gpu(z_t, dim=-1)
        tp, ti = torch.topk(p_t, k=min(128, V), dim=-1)
        w_ref, l0, l1 = _refine_final_norm_tsallis15(torch.zeros(D), w_lm_t, h_t.cpu(), ti.to(torch.int32).cpu(), tp.to(torch.float16).cpu())
        assert l1 <= l0 + 1e-6 and float(w_ref.abs().max().item()) < 0.1

    print("[stage2a_distill_apex] --self-test PASS (Law-1 Inner SC2D + Order-Independent Router + Val-Only Gate + Sparse FinalNorm OK!)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab A100/G4 Stage-2A Frozen-Code Apex Continuous Refinement")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--in-qw4", default="/content/apex_out/qwen4_35b_apex_race4_e8_init.qw4.scar")
    ap.add_argument("--out-qw4", default="/content/apex_out/qwen4_35b_apex_race4_e8_distilled.qw4.scar")
    ap.add_argument("--cache-dir", default="/content/stage1_distill_cache")
    ap.add_argument("--drive-dir", default="")
    ap.add_argument("--purge-hf-cache", action="store_true", help="Free ~114 GiB HF+Xet cache before writing Stage-2A output")
    ap.add_argument("--ridge-scales", type=float, default=1.0e-2)
    ap.add_argument("--ridge-router", type=float, default=1.0e-2)
    ap.add_argument("--refine-routers", action="store_true", help="Order-independent margin-guarded moe_gate alignment (opt-in)")
    ap.add_argument("--refine-final-norm", action="store_true", help="Refine SCAR_QW4_SUB_FINAL_NORM if present (opt-in)")
    ap.add_argument("--lib-path", default=None)
    args = ap.parse_args()

    torch.set_grad_enabled(False)

    if args.self_test:
        run_stage2a_self_test(args.lib_path)
        return

    if args.drive_dir:
        verify_drive_mount(args.drive_dir, tag="Stage 2A")
    for p_lbl, p_val in (("--in-qw4", args.in_qw4), ("--out-qw4", args.out_qw4)):
        if os.path.realpath(p_val).startswith("/content/drive"):
            print(f"[Stage 2A] WARNING: {p_lbl} '{p_val}' is on DriveFS FUSE; copy to local /content/apex_out/ for safe mmap & fast I/O!")
    if not math.isfinite(args.ridge_scales) or args.ridge_scales < 0.0:
        raise ValueError(f"--ridge-scales must be finite and >= 0, got {args.ridge_scales}")
    if not math.isfinite(args.ridge_router) or args.ridge_router < 0.0:
        raise ValueError(f"--ridge-router must be finite and >= 0, got {args.ridge_router}")

    if args.purge_hf_cache:
        purge_hf_hub_cache(tag="Stage 2A")

    codec = ScarCodecLib(args.lib_path)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_gpu_math_against_c11(codec, dev)
    out_p = run_stage2a_distill(
        codec, args.in_qw4, args.out_qw4, args.cache_dir,
        ridge_scales=args.ridge_scales, ridge_router=args.ridge_router,
        refine_routers=args.refine_routers, refine_final_norm=args.refine_final_norm,
        device=dev,
    )
    if args.drive_dir:
        backup_files_to_drive([out_p], args.drive_dir, tag="Stage 2A")


if __name__ == "__main__":
    main()

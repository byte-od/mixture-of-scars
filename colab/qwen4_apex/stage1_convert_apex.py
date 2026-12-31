#!/usr/bin/env python3
"""
colab/qwen4_apex/stage1_convert_apex.py

Colab A100 High-RAM (40 GB & 80 GB) & G4 Blackwell (96 GB) Stage-1 Analytical
Sovereign Converter for Qwen/Qwen4-35B-A3B -> Compact v3 (`Vitória #1` & `Vitória #2B-Pure`,
<= 8.50 GiB wired Full-ZC on Mac 16 GB) & Legacy Apex `.qw4.scar`:

  Auto-Adaptive Memory Modes (`--mode auto`):
    - `full` (VRAM >= 74 GiB & RAM >= 140 GiB: A100 80 GB / RTX PRO 6000 96 GB):
        Dynamic surgical device_map built from actual model skeleton (pinning 38.15 GiB
        PLE embedding in host RAM, 0 nonexistent keys), `model.model(...)` without full
        `[B, T, V]` logits materialization (-1.90 GiB BF16 VRAM), **1 SINGLE 40-layer forward
        pass on A100 80 GB** via resident GPU H_dn + async double-buffered `pinned_triu`
        flushing overflow layers to host RAM on a background CPU thread, GPU-resident RWF
        scoring before teacher unload, and complete teacher unload before GPU Block-8 LDLQ packing.
    - `streaming` (VRAM < 74 GiB or RAM < 140 GiB: A100 40 GB High-RAM 83.5 GiB!):
        Zero-OOM 1-layer-at-a-time streaming directly from HF safetensors using a meta
        `text_cfg` skeleton, in-place sharded PLE loading (no 2x cat RAM spike), GPU-
        resident `captured_h` + deduplicated kwargs, deferred train-only `H_lm_gpu`, and Xet purge.

  Mathematical & Engineering Guarantees (100% @torch.no_grad(), Zero STE, Zero Softmax, Zero SiLU):
    - Root heads: `embed_tokens` `RAW_FP16` (`0 B` wired on Mac via `embed_host_pread`);
      `lm_head` GPU `CS(0.75, 0.25)` RMS-capped `INT4_BLK64` LDLQ (`damp=0.10, fb=off`) + Schur-Hadamard
      (`258.6 MiB`, `+2.81 dB` ID / `+2.20 dB` OOD35 / `W-SNR > RTN`); `FINAL_HC_{DOWN,UP}` + `L0 HC_*_UP`
      shielded `RAW_FP16` (`16 MiB` total).
    - 40 Dense layers (`H-5A`, 112 matrices) + `HC_*_DOWN` (`H-5B`, 80 matrices `[256x8192]`):
        * `H-5A` Dense 40L via GPU `CS(0.75, 0.25)` `INT4_BLK64` LDLQ (`fb<=0.50`) + Spectral OAS + Schur (`r=0, sp=0`,
          `+3.61 dB` ID / `+3.28 dB` OOD35 / `+1.90 dB` W-SNR, `-11.76 MiB` wired, `-112 prep_scar/tok`).
        * `H-5B` `L0..39 HC_*_DOWN` via GPU batched `Tile-Diag FWHT-1024` LDLQ + per-col `DiagLS` (`r=0, sp=0`,
          `0 B` calib RAM, `+3.14 Hdiag / +3.12 OOD35 / +2.03 W-SNR`, `-0.32 MiB` wired, `-80 spikes/tok`).
        * `L1..39 HC_*_UP` (`cols=256`): libscar_codec `coupled-2 INT4_SCAR r=8 + col_spikes=8` with `diag(H_hc)`
          (encoded on `dense_pool` overlapped with GPU!).
    - 40 Shared experts (`H-5D`): 100% sovereign `S_sh = g_sh * sw_sh`
      (`c1_swiglu_2e_gpu * c1_logistic_2e_gpu`, zero HF SiLU/sigmoid!) full `H_sh_dn` + 0.0-ULP `SwiGLU D_e`
      congruence; ALL 3 projections (`shared.{gate,up,down}`) via GPU `CS(0.75, 0.25) INT4_BLK64 LDLQ (fb<=0.50) + Schur`
      (`r=0, sp=0`, `shared.down` `+7.53 dB` ID / `+6.14 OOD35` / `+3.64 W-SNR`, `-1.67 MiB` wired, `-40 prep_scar/tok`
      on `shared.down` / `-120` total across `shared.*`).
    - 10,240 Routed experts (`r=0, sp=0`, sub-indexed per `(cmode, use_t512)` spec with 100% Mode-9 dedup):
        * `ADV-1` Cold Expert Firewall: unified `n_eff < 16` hoisted `h_dn = s_med * I` BEFORE `SwiGLU D_e` & `CS-Ruiz`
          (2D & 3D, incl. all-dead layers -> `1.0 * I`, with NaN-safe `lam_eff = 1e6`)
        * Exact 0.0-ULP Sterbenz-Dekker `SwiGLU D_e` (`h_beta=-0.5`, Identity — `P_pi`/`S_sigma` pruned!)
        * Cauchy-Schwarz `CS(0.50, 0.50)` equilibration (`gamma=0.5, alpha=0.5`) + Kronecker FWHT
        * Dimension-invariant LDLQ feedback guard (`fb_mean = ||L_off||_F^2/C <= 0.50` + `col_cap`) on
          `H_gu [2048x2048]` (`damp_gu=0.05`) & `H_dn [512x512]` (Spectral OAS + cold diagonal `16 <= n_eff < 64`)
        * Stage-1.5A Damped Block-8 L->R CD-1 on BOTH `gate_up_proj` & `down_proj` (`E8H_12B`/`E8H_14B_PURE`,
          `cd_damp=max(0.15, lam_eff)`, VRAM-chunked, Triton FWHT-8 30x)
        * Stage-1.5B Schur-Hadamard `col_scale` polish (SPD Cholesky, free `W-SNR` guard) on BOTH `gate_up_proj`
          (`H-5C-Schur` `G_pol=8`, `+0.15/+0.16/+0.23 dB`) & `down_proj`!
        * Convex 3-tier KKT `compute_slot_rwf_plan` (`{7, 9, 6}` targeting `<= 8.50 GiB` wired Full-ZC)
        * Pipelined background `pack_moe_slab` + `writer.append` thread overlapping Layer L I/O with Layer L+1 GPU!
    - Disjoint 80/20 doc-index train/val calibration split + `val_start_idx` saved for Stage 2A!

Strictly isolated outside `native/`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scar_codec_bridge import (
    APEX_DENSE_SC2D_SUBS,
    APEX_EXPERT_CODEC_NAMES,
    CODEC_NAME_TO_MODE,
    DISTILL_ANCHORS_FILE,
    FINAL_HEAD_TSALLIS15_FILE,
    HC_DOWN_SC2D_SUBS,
    HC_UP_SC2D_SUBS,
    SCAR_APEX_COL_IMP_ALPHA_F32,
    SCAR_FLT_MAX_F32,
    SCAR_MOE_PROJ_DOWN,
    SCAR_MOE_PROJ_GATE_UP,
    SCAR_MOE_PROJ_SHARED_DOWN,
    SCAR_MOE_PROJ_SHARED_GATE,
    SCAR_MOE_PROJ_SHARED_UP,
    SCAR_QW4_FLAG_HAS_ENGRAM_EXT,
    SCAR_QW4_FLAG_HAS_SCACHE_10,
    SCAR_QW4_ROOT_LAYER,
    SCAR_QW4_SUB_DN_IN_QKV,
    SCAR_QW4_SUB_DN_IN_Z,
    SCAR_QW4_SUB_DN_OUT_PROJ,
    SCAR_QW4_SUB_EMBED_TOKENS,
    SCAR_QW4_SUB_FINAL_NORM,
    SCAR_QW4_SUB_HC_ATTN_DOWN,
    SCAR_QW4_SUB_HC_ATTN_UP,
    SCAR_QW4_SUB_HC_MLP_DOWN,
    SCAR_QW4_SUB_HC_MLP_UP,
    SCAR_QW4_SUB_LM_HEAD,
    SCAR_QW4_SUB_MOE_GATE,
    SCAR_QW4_SUB_MOE_SLAB,
    SCAR_QW4_SUB_PLE_KEY_PROJ,
    SCAR_QW4_SUB_PLE_VALUE_PROJ,
    SCAR_QW4_SUB_QSA_O_PROJ,
    SCAR_QW4_SUB_QSA_Q_PROJ,
    SCAR_QW4_TKIND_LAYER_MOE_SLAB,
    SCAR_QW4_TKIND_RAW_FP16,
    SCAR_QW4_TKIND_RAW_FP32,
    SCAR_QW4_TKIND_RAW_I64,
    SCAR_QW4_TKIND_SC2D_BLOB,
    SCAR_SCI2D_CODEC_E8H_12B,
    SCAR_SCI2D_CODEC_E8H_14B_PURE,
    SCAR_SCI2D_CODEC_INT4_BLK64,
    SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
    Qw4StreamWriterCtx,
    ScarCodecLib,
    backup_files_to_drive,
    classify_qwen4_tensor,
    free_disk_gib,
    purge_hf_hub_cache,
    purge_hf_xet_cache,
    scar_sci2d_build_subflags,
    scar_sci2d_fwht_wide_width,
    scar_sci2d_precomputed_byte_len,
    should_promote_raw_f16,
    verify_drive_mount,
)
from twisted_e8_gpu import (
    CD1_SUPPORTED_CODEC_MODES,
    apply_block_fwht_to_hessian,
    block8_cholesky_ldlq_factors_batched,
    build_lattice_gpu_ctx,
    build_sc2d_rademacher_signs_gpu,
    c1_logistic_2e_gpu,
    c1_swiglu_2e_gpu,
    c1_swiglu_packed_2e_gpu,
    compute_oas_damp_gpu,
    compute_rwf_plan_bytes,
    compute_slot_rwf_plan,
    compute_streaming_layer_rwf_budget,
    damped_block8_cd1_gpu,
    f32_to_f16_finite_bytes,
    fwht_lastdim,
    grouped_xtx_accum_gpu,
    moe_route_topk_tsallis15_gpu,
    polish_col_scales_schur_hadamard_gpu,
    quantize_int4_blk64_ldlq_gpu,
    quantize_int4_tilediag_ldlq_gpu,
    quantize_lattice_ldlq_batched_gpu,
    sat_inv_rms_2e_gpu,
    solve_router_alpha_sra_gpu,
    sovereign_moe_mlp_forward_gpu,
    swiglu_pow2_smooth_gpu,
    tsallis15_active_support_gpu,
    unscale_2e_f16_gpu,
    verify_gpu_math_against_c11,
    verify_gpu_math_smoke_against_c11,
    weighted_bilateral_ruiz_gpu,
)

# =============================================================================
# 1. Hardware Detection, Presets, Config Helpers & Cached Symmetric Triu Packing
# =============================================================================

_TRIU_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_HAS_GROUPED_MM: bool = hasattr(torch, "_grouped_mm")
COMPACT_V3_NAMED_TARGETS = frozenset({"vitoria1", "vitoria2b-pure"})
STAGE1_ALLOWED_TARGETS = APEX_EXPERT_CODEC_NAMES | COMPACT_V3_NAMED_TARGETS


def _first_submod(obj: Any, names: Tuple[str, ...]) -> Any:
    """Return the first non-None attribute among `names` on `obj`."""
    for nm in names:
        m = getattr(obj, nm, None)
        if m is not None:
            return m
    return None


def _estimate_backbone_wired_bytes(
    dims: Dict[str, Any],
    lm_head_int4: bool,
    hc_int4: bool,
    shared_scar_r8: bool,
) -> int:
    """
    Accurate non-routed wired backbone estimate (excludes `embed_tokens`, which stays 0 B wired on Mac Metal
    via `embed_host_pread`!). Mirrors Qwen4-35B-A3B exact Wave-5 Compact v3 wired backbone (1.2451 GiB).
    """
    L = int(dims["num_layers"])
    D = int(dims["d_model"])
    V = int(dims["vocab_size"])
    inter = int(dims["moe_inter"])
    # lm_head wired bytes: INT4_BLK64 FWHT_W r=0 sp=0 vs RAW_FP16
    if lm_head_int4:
        sf_lm = scar_sci2d_build_subflags(D, SCAR_SCI2D_CODEC_INT4_BLK64, use_tile512=False, use_fwht_wide=True)
        lm_b = scar_sci2d_precomputed_byte_len(V, D, SCAR_SCI2D_CODEC_INT4_BLK64, sf_lm)
    else:
        lm_b = V * D * 2
    # Exact ground-truth Qwen4-35B-A3B non-lm_head, non-embed wired backbone (measured live via libscar_codec):
    #   Wave-5 deltas vs Wave-4: H-5A (Dense 40L: -11.756 MiB), H-5B (HC_DOWN: -0.317 MiB), H-5D (shared.down: -1.670 MiB)
    #   = -13.744 MiB total (~110 extra Mode-6 GU slots in vitoria1 RWF!).
    #   Dense+norms+gates+PLE+slab_hdrs+shared_base = 814.95 MiB (+1.67 MiB only if --shared-scar-r8 forces C11 on shared.down)
    #   HC: 648.00 MiB RAW_FP16 vs 201.41 MiB under W2-A shielded HC-INT4 + H-5B Tile-Diag HC_DOWN
    #   Total Wave-5 Compact v3 wired backbone = 258.61 + 814.95 + 201.41 = 1,274.97 MiB = 1.2451 GiB.
    if D == 2048 and L == 40:
        base_non_hc = int(round((814.95 + (1.67 if shared_scar_r8 else 0.0)) * (1024 ** 2)))
        hc_b = int(round((201.41 if hc_int4 else 648.00) * (1024 ** 2)))
        return lm_b + base_non_hc + hc_b
    # Generic synthetic scaling
    sh_b = L * (3 * inter * D // 2 + (65536 if shared_scar_r8 else 0))
    dense_b = L * (4 * D * D // 2 + D * 64)
    hc_b = L * (D * D // 8 if hc_int4 else D * D // 2)
    return lm_b + dense_b + sh_b + hc_b


def _target_codec_spec(tname: str, scale_tile512: bool) -> Tuple[int, bool]:
    """Single-source resolver from non-RWF target name to `(codec_mode, use_tile512)`."""
    if tname == "vitoria2b-pure":
        return SCAR_SCI2D_CODEC_E8H_14B_PURE, True
    cmode = CODEC_NAME_TO_MODE[tname]
    use_t512 = bool(scale_tile512) and (cmode != SCAR_SCI2D_CODEC_INT4_BLK64)
    return cmode, use_t512


def estimate_targets_disk_gib(
    target_names: Sequence[str],
    dims: Dict[str, Any],
    lm_head_int4: bool,
    hc_int4: bool,
    scale_tile512: bool,
    shared_scar_r8: bool,
    rwf_target_wired_gib: float,
) -> float:
    """Single-source exact disk footprint estimator using `scar_sci2d_precomputed_byte_len`."""
    L = int(dims["num_layers"])
    D = int(dims["d_model"])
    V = int(dims["vocab_size"])
    E = int(dims["num_experts"])
    inter = int(dims["moe_inter"])
    embed_b = V * D * 2
    backbone_wired = _estimate_backbone_wired_bytes(dims, lm_head_int4, hc_int4, shared_scar_r8)
    tot_bytes = 0
    for tname in target_names:
        if tname == "vitoria1":
            sf_gu_min = scar_sci2d_build_subflags(D, SCAR_SCI2D_CODEC_E8H_12B, use_tile512=scale_tile512, use_fwht_wide=True)
            sf_dn_min = scar_sci2d_build_subflags(inter, SCAR_SCI2D_CODEC_E8H_12B, use_tile512=scale_tile512, use_fwht_wide=True)
            min_routed = L * E * (
                scar_sci2d_precomputed_byte_len(2 * inter, D, SCAR_SCI2D_CODEC_E8H_12B, sf_gu_min)
                + scar_sci2d_precomputed_byte_len(D, inter, SCAR_SCI2D_CODEC_E8H_12B, sf_dn_min)
            )
            wired_v1 = max(int(math.ceil(rwf_target_wired_gib * (1024 ** 3))), backbone_wired + min_routed)
            tot_bytes += wired_v1 + embed_b
            continue
        cmode, use_t512 = _target_codec_spec(tname, scale_tile512)
        sf_gu = scar_sci2d_build_subflags(D, cmode, use_tile512=use_t512, use_fwht_wide=True)
        sf_dn = scar_sci2d_build_subflags(inter, cmode, use_tile512=use_t512, use_fwht_wide=True)
        gu_b = scar_sci2d_precomputed_byte_len(2 * inter, D, cmode, sf_gu)
        dn_b = scar_sci2d_precomputed_byte_len(D, inter, cmode, sf_dn)
        tot_bytes += backbone_wired + embed_b + L * E * (gu_b + dn_b)
    return float(tot_bytes) / float(1024 ** 3)


def _default_pack_workers() -> int:
    ncpu = os.cpu_count() or 4
    return max(2, min(4, ncpu // 2))


@torch.no_grad()
def _get_triu_indices(n: int, device: torch.device) -> torch.Tensor:
    key = (n, str(device))
    if key not in _TRIU_CACHE:
        _TRIU_CACHE[key] = torch.triu_indices(n, n, device=device)
    return _TRIU_CACHE[key]


@torch.no_grad()
def pack_sym_triu(M: torch.Tensor) -> torch.Tensor:
    """Pack symmetric [..., n, n] tensor into upper triangle [..., n*(n+1)//2] (0.0-ULP exact, -50% RAM)."""
    n = M.shape[-1]
    iu = _get_triu_indices(n, M.device)
    return M[..., iu[0], iu[1]].contiguous()


@torch.no_grad()
def unpack_sym_triu(packed: torch.Tensor, n: int) -> torch.Tensor:
    """Unpack symmetric [..., n*(n+1)//2] tensor back to full [..., n, n]."""
    out = torch.zeros((*packed.shape[:-1], n, n), dtype=packed.dtype, device=packed.device)
    iu = _get_triu_indices(n, packed.device)
    out[..., iu[0], iu[1]] = packed
    out[..., iu[1], iu[0]] = packed
    return out


def detect_hardware_gb() -> Tuple[str, float, float, float]:
    """Return (gpu_name, vram_gib, ram_gib, free_disk_gib)."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    try:
        ram_gib = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except (ValueError, AttributeError, OSError):
        ram_gib = 16.0
    return gpu_name, vram_gib, ram_gib, free_disk_gib()


def resolve_execution_mode(req_mode: str, vram_gib: float, ram_gib: float, fresq: bool = False) -> str:
    if req_mode in ("full", "streaming"):
        if req_mode == "full" and fresq:
            raise ValueError("--fresq (closed-loop student propagation) requires --mode streaming (or --mode auto)!")
        return req_mode
    if fresq:
        return "streaming"
    if vram_gib >= 74.0 and ram_gib >= 140.0:
        return "full"
    return "streaming"


def _compute_anchor_budget(
    anchor_tokens_per_layer: int, n_tr_batches: int, n_va_batches: int
) -> Tuple[int, int, int, int]:
    """Single-source disjoint train/val anchor quota calculator shared by full & streaming modes."""
    tr_cap = int(round(0.8 * anchor_tokens_per_layer)) if n_va_batches > 0 else anchor_tokens_per_layer
    va_cap = max(0, anchor_tokens_per_layer - tr_cap)
    tr_per_b = max(1, math.ceil(tr_cap / max(1, n_tr_batches))) if tr_cap > 0 else 0
    va_per_b = max(1, math.ceil(va_cap / max(1, n_va_batches))) if (va_cap > 0 and n_va_batches > 0) else 0
    return tr_cap, va_cap, tr_per_b, va_per_b


@torch.no_grad()
def _select_anchor_indices(
    n_tok: int, cur_cnt: int, per_batch: int, cap: int, device: torch.device
) -> Optional[torch.Tensor]:
    """Single-source deterministic stride anchor index selector (zero RNG)."""
    if cur_cnt >= cap or per_batch <= 0 or n_tok <= 0:
        return None
    take_n = min(cap - cur_cnt, per_batch, n_tok)
    if take_n <= 0:
        return None
    stride_a = max(1, n_tok // take_n)
    return torch.arange(0, n_tok, stride_a, device=device)[:take_n]


def _check_disk_space(
    out_dir: str,
    codec_names: Sequence[str],
    dims: Dict[str, Any],
    lm_head_int4: bool,
    hc_int4: bool,
    scale_tile512: bool,
    shared_scar_r8: bool,
    rwf_target_wired_gib: float,
    tag: str,
) -> None:
    """Single-source fail-closed free disk check shared by main, full, and streaming modes."""
    need_disk = estimate_targets_disk_gib(
        codec_names, dims, lm_head_int4, hc_int4, scale_tile512, shared_scar_r8, rwf_target_wired_gib
    ) + 2.0
    avail = free_disk_gib(out_dir)
    if avail < need_disk:
        raise RuntimeError(
            f"[{tag}] Insufficient free disk ({avail:.1f} GiB < {need_disk:.1f} GiB needed for {list(codec_names)})!"
        )


def resolve_expert_batch(req_batch: int, vram_gib: float) -> int:
    if req_batch > 0:
        return req_batch
    if vram_gib >= 70.0:
        return 64
    if vram_gib >= 36.0:
        return 32
    return 16


def resolve_local_snapshot_dir(model_id: str) -> str:
    """
    Resolve an already-cached HuggingFace snapshot dir WITHOUT triggering `IncompleteSnapshotError`
    on `huggingface_hub >= 1.x` (since `AutoModelForCausalLM.from_pretrained` skips unused visual/MTP/README files!).
    """
    if os.path.isdir(model_id):
        return os.path.abspath(model_id)
    from huggingface_hub import hf_hub_download
    for fname in ("model.safetensors.index.json", "model.safetensors", "config.json"):
        try:
            p = hf_hub_download(model_id, filename=fname, local_files_only=True)
            return os.path.dirname(os.path.abspath(p))
        except Exception:
            continue
    raise FileNotFoundError(f"Unable to locate cached safetensors snapshot for '{model_id}'")


def download_text_snapshot_dir(model_id: str) -> str:
    """
    Download/resolve snapshot for streaming mode strictly for text-backbone shards:
      - Sets `HF_XET_CHUNK_CACHE_SIZE_BYTES=0` BEFORE importing `huggingface_hub` so Xet never doubles disk!
      - Downloads `model.safetensors.index.json` first and builds an exact `allow_patterns` list
        excluding pure `visual.*` and `mtp.*` shards (crucial on 167 GiB A100-40GB disks!).
    """
    if os.path.isdir(model_id):
        return os.path.abspath(model_id)
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    from huggingface_hub import hf_hub_download, snapshot_download

    allow_patterns: Optional[List[str]] = None
    try:
        idx_p = hf_hub_download(model_id, filename="model.safetensors.index.json")
        with open(idx_p, "r", encoding="utf-8") as f:
            wmap: Dict[str, str] = json.load(f).get("weight_map", {})
        if wmap:
            text_shards = sorted({
                shard for key, shard in wmap.items()
                if not (key.startswith("visual.") or key.startswith("model.visual.") or key.startswith("mtp."))
            })
            all_shards = set(wmap.values())
            skipped = len(all_shards) - len(text_shards)
            if text_shards:
                allow_patterns = ["*.json", "*.py", "*.txt", "*.tiktoken", "*.model"] + text_shards
                if skipped > 0:
                    print(f"[Stage 1/streaming] Skipping {skipped}/{len(all_shards)} non-text (visual/MTP) safetensors shard(s)!")
    except Exception:
        allow_patterns = None

    if allow_patterns is not None:
        snap = snapshot_download(model_id, allow_patterns=allow_patterns)
    else:
        snap = snapshot_download(model_id, ignore_patterns=["*.md", "tokenizer-compat/*", "*visual*", "*mtp*"])
    purge_hf_xet_cache(tag="Stage 1/streaming")
    return snap


def _submod(obj: Any, name: str) -> Any:
    """Safe submodule lookup (handles HF layers where optional attributes like `layer.ple` are None!)."""
    return getattr(obj, name, None)


def _extract_qwen4_dims(cfg: Any) -> Dict[str, Any]:
    """
    Single-source Qwen4 text_config unwrapper & dimension extractor.
    Note: official HF `Qwen4ExpTextConfig.ple_layer_ids` is 1-indexed (`[2]` -> 0-indexed layer 1!).
    """
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 40))
    layer_types = list(getattr(text_cfg, "layer_types", []))
    ple_ids_raw = getattr(text_cfg, "ple_layer_ids", None)
    if ple_ids_raw:
        ple_layers = sorted(int(x) - 1 for x in ple_ids_raw if 1 <= int(x) <= num_layers)
    else:
        ple_0 = getattr(text_cfg, "ple_layer_indices", None) or getattr(text_cfg, "engram_layer_ids", None)
        ple_layers = sorted(int(x) for x in ple_0 if 0 <= int(x) < num_layers) if ple_0 else [1]
    return {
        "text_cfg": text_cfg,
        "num_layers": num_layers,
        "d_model": int(getattr(text_cfg, "hidden_size", 2048)),
        "vocab_size": int(getattr(text_cfg, "vocab_size", 248320)),
        "num_experts": int(getattr(text_cfg, "num_experts", getattr(text_cfg, "num_local_experts", 256))),
        "moe_top_k": int(getattr(text_cfg, "num_experts_per_tok", 8)),
        "moe_inter": int(getattr(text_cfg, "moe_intermediate_size", 512)),
        "tie_word_embeddings": bool(getattr(text_cfg, "tie_word_embeddings", False)),
        "layer_types": layer_types,
        "ple_layers": ple_layers,
    }


def _check_not_fp8_tensor(name: str, t: torch.Tensor) -> None:
    """Fail-closed on FP8 weights (1:1 match to scar_qw4_convert.c:qw4_cache_resolve)."""
    if "float8" in str(t.dtype).lower():
        raise ValueError(f"Unsupported FP8 weight dtype ({t.dtype}) on tensor '{name}' (fail-closed)")


# =============================================================================
# 2. Benchmark-Disjoint Multi-Domain Calibration Corpus Builder
#    (10 diverse docs: C11, Python, Rust, TypeScript, SQL, JSON/TOML, PT-BR,
#     <tool_call> & <think> CoT + doc-disjoint 80/20 HF streams — 0 benchmark overlap!)
# =============================================================================

_CALIB_SEED_DOCUMENTS: Tuple[str, ...] = (
    # [0..7] STRICTLY TRAIN ONLY (80%)
    """/* Lock-free MPMC bounded queue and IEEE-754 compensated summation */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

typedef struct { double hi; double lo; } CompensatedSum;

static inline CompensatedSum two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    double e = (a - (s - bb)) + (b - bb);
    return (CompensatedSum){ s, e };
}

double neumaier_dot(const float* x, const float* y, size_t n) {
    double sum = 0.0, comp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = (double)x[i] * (double)y[i];
        double t = sum + p;
        if (fabs(sum) >= fabs(p)) comp += (sum - t) + p;
        else                      comp += (p - t) + sum;
        sum = t;
    }
    return sum + comp;
}
""",
    """def dijkstra_shortest_paths(adj: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:
    import heapq
    dist = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

def longest_increasing_subsequence(nums: list[int]) -> int:
    import bisect
    tails: list[int] = []
    for x in nums:
        idx = bisect.bisect_left(tails, x)
        if idx == len(tails):
            tails.append(x)
        else:
            tails[idx] = x
    return len(tails)
""",
    """Theorem (Block Cholesky Schur Complement): Let H in R^{n x n} be symmetric positive definite
partitioned into k x k diagonal blocks. Factoring H = L D L^T with unit block-lower-triangular L
and symmetric positive-definite block-diagonal D = blkdiag(D_0, ..., D_{m-1}) yields the exact
quadratic decomposition e H e^T = sum_b (e_b + sum_{j>b} e_j L_{j,b}) D_b (e_b + sum_{j>b} e_j L_{j,b})^T.
Consequently, sequential right-to-left lattice quantization with feedback target
tilde_w_b = w_b + sum_{j>b} (w_j - hat_w_j) L_{j,b} minimizes the exact global Hessian metric.

Corollary (Bregman Fenchel-Young Convexity): For any strictly convex regularizer Omega on the simplex,
the Fenchel-Young loss L_Omega(z, p*) = Omega*(z) + Omega(p*) - <z, p*> is non-negative, convex in z,
vanishes if and only if p* = nabla Omega*(z), and satisfies nabla_z L_Omega(z, p*) = nabla Omega*(z) - p*.
""",
    """Arquitetura de Sistemas Distribuídos e Memória Hierárquica:
Em processadores modernos de memória unificada, a largura de banda efetiva depende diretamente da
localidade espacial e temporal das estruturas de dados. Estruturas alinhadas a linhas de cache de
64 bytes e páginas virtuais de 16 KiB minimizam falhas de TLB e amplificação de leitura em SSD NVMe.
Quando tabelas de consulta compactas de 2 KiB permanecem residentes na memória compartilhada do núcleo
gráfico, cada bloco de 64 elementos é decodificado em registradores sem pressões adicionais de DRAM.

Resumo técnico em português:
1. Priorize leituras sequenciais alinhadas em memória mapeada para evitar page faults desnecessários.
2. Separe metadados imutáveis dos buffers dinâmicos para manter o conjunto residente estável.
""",
    """// TypeScript discriminated union state machine with exhaustive checks
type JobState =
  | { kind: "queued"; enqueuedAtMs: number; attempt: number }
  | { kind: "running"; workerId: string; startedAtMs: number }
  | { kind: "done"; elapsedMs: number; checksumHex: string }
  | { kind: "failed"; retryable: boolean; reason: string };

export function nextBackoffMs(state: JobState, baseMs = 250, capMs = 15000): number {
  switch (state.kind) {
    case "queued":
      return Math.min(capMs, baseMs * Math.pow(2, Math.min(state.attempt, 8)));
    case "running":
    case "done":
      return 0;
    case "failed":
      return state.retryable ? baseMs : -1;
  }
}
""",
    """# Service configuration (TOML) + structured tool invocation trace
[storage.wal]
segment_bytes = 67108864
fsync_policy = "group_commit"
checksum = "crc32c"

[telemetry]
sample_interval_ms = 500
export_format = "ndjson"

<|im_start|>user
Check disk usage on /var/log and report the three largest files.<|im_end|>
<|im_start|>assistant
<think>First invoke the read-only filesystem inspection tool on /var/log, then sort by size descending.</think>
<tool_call>
{"name": "list_directory", "arguments": {"path": "/var/log", "sort_by": "bytes_desc", "limit": 3}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"files": [{"path": "/var/log/syslog", "bytes": 41820160}, {"path": "/var/log/kern.log", "bytes": 12904448}, {"path": "/var/log/auth.log", "bytes": 3891200}]}
</tool_response><|im_end|>
<|im_start|>assistant
<think>Convert bytes to MiB using 1048576 B/MiB and summarize cleanly.</think>
The three largest logs in `/var/log` are `syslog` (39.88 MiB), `kern.log` (12.31 MiB), and `auth.log` (3.71 MiB).<|im_end|>
""",
    """Multi-step engineering reasoning trace:
<|im_start|>user
A water reservoir starts with 1,240 cubic meters. Pipe A adds 35 m^3/h while Pipe B drains 19 m^3/h.
After 6 hours, Pipe A closes and Pipe B continues alone for 4 hours. What is the final volume?<|im_end|>
<|im_start|>assistant
<think>
Step 1: Net inflow rate during the first 6 hours is 35 - 19 = 16 m^3/h.
Step 2: Volume gained in 6 hours is 16 * 6 = 96 m^3, giving 1240 + 96 = 1336 m^3.
Step 3: During the next 4 hours, only Pipe B drains at 19 m^3/h, removing 19 * 4 = 76 m^3.
Step 4: Final volume = 1336 - 76 = 1260 m^3. Double check: total in = 35*6 = 210, total out = 19*10 = 190, net = +20, 1240 + 20 = 1260.
</think>
The final volume of the reservoir is **1,260 cubic meters**.<|im_end|>
""",
    """SELECT department, COUNT(*) AS active_projects, ROUND(AVG(budget_usd), 2) AS mean_budget
FROM engineering_projects
WHERE status = 'active' AND started_at >= DATE '2024-01-01'
GROUP BY department
HAVING COUNT(*) >= 3
ORDER BY mean_budget DESC;

pub fn binary_gcd(mut u: u64, mut v: u64) -> u64 {
    if u == 0 { return v; }
    if v == 0 { return u; }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v { core::mem::swap(&mut u, &mut v); }
        v -= u;
        if v == 0 { return u << shift; }
    }
}
""",
    # [8..9] STRICTLY VAL ONLY (20%, 100% doc-disjoint from train!)
    """Atmospheric dynamics across mid-latitude ocean basins are governed by the balance between
pressure-gradient forces, Coriolis acceleration, and baroclinic instability. Satellite altimetry
paired with autonomous profiling floats reveals how mesoscale eddies transport heat and salinity
across subtropical gyres on timescales ranging from weeks to several years.

Step-by-step analytical verification:
1. Identify the conserved invariants of the coupled differential system before discretizing time.
2. Check boundary conditions at extreme regimes (very small amplitudes, steep shock gradients, and long horizons).
3. Validate numerical convergence by halving the step size and confirming quadratic error reduction.
""",
    """# Diagnóstico de Latência e Schemas JSON em Produção (PT-BR + Tooling)
{"service": "ingest-gateway", "p50_ms": 4.2, "p99_ms": 18.7, "drop_rate": 0.0, "region": "sa-east-1"}
{"service": "index-builder", "p50_ms": 11.8, "p99_ms": 46.3, "drop_rate": 0.0002, "region": "sa-east-1"}

<|im_start|>user
Qual serviço apresenta maior razão p99/p50 e qual ajuste inicial de fila você recomenda?<|im_end|>
<|im_start|>assistant
<think>Calcular p99/p50 para ambos: ingest-gateway = 18.7 / 4.2 = 4.45; index-builder = 46.3 / 11.8 = 3.92. Logo ingest-gateway tem maior cauda relativa.</think>
O `ingest-gateway` apresenta a maior razão `p99/p50` (4,45x contra 3,92x do `index-builder`). Recomenda-se limitar o batch de entrada por janela fixa e monitorar contenção de lock na fila de saída.<|im_end|>
""",
)


@torch.no_grad()
def build_calibration_batches(
    tokenizer: Any,
    total_tokens: int,
    seq_len: int,
    batch_size: int,
    hf_dataset: str = "auto",
) -> Tuple[List[torch.Tensor], int]:
    """
    Build deterministic [batch_size, seq_len] multi-domain calibration batches with an AIRTIGHT whole-document
    80/20 train/val split across ALL domains (WikiText-103, GSM8K math, Python/multi-lang code, CoT/tooling,
    PT-BR/JSON/TOML/C11/Rust/TS/SQL):
      - Every HF stream routes whole tokenized documents via `doc_idx % 5 != 4 -> train`, `== 4 -> val`
        (ZERO mid-document leakage between Stage-1 train Hessians and Stage-2A/SRA/Stage-2B val gates!).
      - Stage-1 Hessians/stats MUST ONLY accumulate on `bi < n_tr_batches`.
    Returns `(batches, n_tr_batches)`.
    """
    stride = batch_size * seq_len
    need_tokens = max(total_tokens, stride)

    # Disjoint seed documents by index ([0..7] train ONLY, [8..9] val ONLY — exact 80/20 zero verbatim leak!)
    seed_docs_tr = _CALIB_SEED_DOCUMENTS[:8]
    seed_docs_va = _CALIB_SEED_DOCUMENTS[8:]

    def _encode_seed_subset(docs: Sequence[str], cap: int, salt_idx: int) -> List[int]:
        toks: List[int] = []
        idx = 0
        while len(toks) < cap:
            doc = docs[idx % len(docs)]
            chat_doc = (
                f"<|im_start|>user\nAnalyze and explain excerpt #{salt_idx + idx + 1}:\n{doc}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>Reviewing structure, invariants, and edge cases for excerpt #{salt_idx + idx + 1}.</think>\n"
                f"{doc}<|im_end|>\n"
            )
            ids = tokenizer.encode(chat_doc, add_special_tokens=False)
            if ids:
                toks.extend(ids)
            idx += 1
        return toks

    seed_cap = min(max(stride, int(need_tokens * 0.16)), 40960)
    seed_tr = _encode_seed_subset(seed_docs_tr, max(256, int(seed_cap * 0.8)), salt_idx=0)
    seed_va = _encode_seed_subset(seed_docs_va, max(256, seed_cap - int(seed_cap * 0.8)), salt_idx=1000)

    wiki_docs: List[List[int]] = []
    extra_doc_streams: List[List[List[int]]] = []
    if hf_dataset != "offline":
        try:
            from datasets import load_dataset
            for ds_name, ds_cfg, split, col in (
                ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
                ("wikitext", "wikitext-103-raw-v1", "train", "text"),
            ):
                if sum(len(d) for d in wiki_docs) >= need_tokens:
                    break
                try:
                    ds = load_dataset(ds_name, ds_cfg, split=split, streaming=True)
                    tot_w = 0
                    for row in ds:
                        t = row.get(col, "")
                        if len(t) >= 80:
                            ids = tokenizer.encode(t + "\n\n", add_special_tokens=False)
                            if ids:
                                wiki_docs.append(ids)
                                tot_w += len(ids)
                                if tot_w >= need_tokens:
                                    break
                    print(f"[Calib] Streamed {tot_w:,} WikiText tokens ({len(wiki_docs)} docs) using {ds_name}/{ds_cfg}")
                    break
                except Exception as exc:
                    print(f"[Calib] Optional dataset {ds_name} skipped ({exc}); trying fallback...")

            # Stream open ungated Parquet/JSONL Math/CoT + Multi-Lang Code datasets (datasets 4.x safe!)
            mc_quota = int(need_tokens * 0.14)
            for label, ds_name, ds_cfg, split, fmt_fn in (
                (
                    "GSM8K-CoT", "openai/gsm8k", "main", "train",
                    lambda r: (
                        f"<|im_start|>user\n{r.get('question', '')}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>Solving step by step.</think>\n{r.get('answer', '')}<|im_end|>\n"
                    ),
                ),
                (
                    "Python-code", "iamtarun/python_code_instructions_18k_alpaca", None, "train",
                    lambda r: (
                        f"<|im_start|>user\n{r.get('instruction', '')}\n{r.get('input', '')}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>Writing clean code.</think>\n{r.get('output', '')}<|im_end|>\n"
                    ),
                ),
                (
                    "CodeFeedback-multi", "m-a-p/CodeFeedback-Filtered-Instruction", None, "train",
                    lambda r: (
                        f"<|im_start|>user\n{r.get('query', '')}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>Structuring a precise solution.</think>\n{r.get('answer', '')}<|im_end|>\n"
                    ),
                ),
                (
                    "MetaMath-CoT", "meta-math/MetaMathQA", None, "train",
                    lambda r: (
                        f"<|im_start|>user\n{r.get('query', '')}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>Verifying intermediate arithmetic.</think>\n{r.get('response', '')}<|im_end|>\n"
                    ),
                ),
            ):
                ds_docs: List[List[int]] = []
                tot_d = 0
                try:
                    ds = (
                        load_dataset(ds_name, ds_cfg, split=split, streaming=True)
                        if ds_cfg is not None else load_dataset(ds_name, split=split, streaming=True)
                    )
                    for row in ds:
                        txt = fmt_fn(row)
                        if len(txt) >= 60:
                            ids = tokenizer.encode(txt, add_special_tokens=False)
                            if ids:
                                ds_docs.append(ids)
                                tot_d += len(ids)
                                if tot_d >= mc_quota:
                                    break
                    if ds_docs:
                        extra_doc_streams.append(ds_docs)
                    print(f"[Calib] Streamed {tot_d:,} {label} tokens ({len(ds_docs)} docs) using {ds_name}")
                except Exception as exc:
                    print(f"[Calib] Optional {label} dataset {ds_name} skipped ({exc}); continuing.")
        except ImportError:
            print("[Calib] `datasets` unavailable; using built-in deterministic multi-domain corpus.")

    # Airtight whole-document 80/20 split of EVERY domain stream (`doc_idx % 5 != 4 -> train`, `== 4 -> val`)!
    n_steps = max(1, (need_tokens + stride - 1) // stride)
    n_tr_batches = 1 if n_steps == 1 else max(1, min(n_steps - 1, int(round(0.8 * n_steps))))
    n_va_batches = n_steps - n_tr_batches
    tr_need = n_tr_batches * stride
    va_need = n_va_batches * stride

    def _split_docs_80_20(docs: List[List[int]]) -> Tuple[List[int], List[int]]:
        if not docs:
            return [], []
        if n_va_batches == 0:
            out_all: List[int] = []
            for d in docs:
                out_all.extend(d)
            return out_all, []
        tr_out: List[int] = []
        va_out: List[int] = []
        n_docs = len(docs)
        for idx, d in enumerate(docs):
            if (idx % 5) == 4 or (2 <= n_docs < 5 and idx == n_docs - 1):
                va_out.extend(d)
            else:
                tr_out.extend(d)
        return tr_out, va_out

    def _interleave(streams: List[List[int]], slice_w: int = 256) -> List[int]:
        non_empty = [s for s in streams if s]
        out: List[int] = []
        pos = [0] * len(non_empty)
        while any(pos[i] < len(non_empty[i]) for i in range(len(non_empty))):
            for i, st in enumerate(non_empty):
                p = pos[i]
                if p < len(st):
                    out.extend(st[p:p + slice_w])
                    pos[i] = p + slice_w
        return out

    wiki_tr, wiki_va = _split_docs_80_20(wiki_docs)
    extra_tr: List[List[int]] = []
    extra_va: List[List[int]] = []
    for ds_docs in extra_doc_streams:
        s_t, s_v = _split_docs_80_20(ds_docs)
        extra_tr.append(s_t)
        extra_va.append(s_v)

    def _fill_pool(wiki_p: List[int], dom_p: List[int], target_n: int, salt: int, fallback_docs: Sequence[str]) -> List[int]:
        pool: List[int] = []
        if target_n <= 0:
            return pool
        n_b = max(1, target_n // stride)
        chunk_d = min(int(stride * 0.45), max(256, len(dom_p) // n_b)) if dom_p else 0
        chunk_w = max(1, stride - chunk_d)
        dp, wp = 0, 0
        while len(pool) < target_n and (dp < len(dom_p) or wp < len(wiki_p)):
            rem = target_n - len(pool)
            if chunk_d > 0 and dp < len(dom_p):
                tk = min(chunk_d, rem, len(dom_p) - dp)
                pool.extend(dom_p[dp:dp + tk])
                dp += tk
                rem -= tk
            if rem > 0 and wp < len(wiki_p):
                tk = min(chunk_w, rem, len(wiki_p) - wp)
                pool.extend(wiki_p[wp:wp + tk])
                wp += tk
            elif rem > 0 and dp < len(dom_p):
                tk = min(rem, len(dom_p) - dp)
                pool.extend(dom_p[dp:dp + tk])
                dp += tk
        v_i = 0
        while len(pool) < target_n:
            d0 = fallback_docs[(v_i + salt) % len(fallback_docs)]
            d1 = fallback_docs[(v_i * 3 + 1 + salt) % len(fallback_docs)]
            ids = tokenizer.encode(f"\n### Section {salt + v_i + 1} (stride={(v_i * 37 + salt) % 997})\n{d0}\n---\n{d1}\n", add_special_tokens=False)
            if ids:
                pool.extend(ids)
            v_i += 1
        return pool[:target_n]

    dom_tr = _interleave([seed_tr] + extra_tr)
    dom_va = _interleave([seed_va] + extra_va)
    tr_pool = _fill_pool(wiki_tr, dom_tr, tr_need, salt=0, fallback_docs=seed_docs_tr)
    va_pool = _fill_pool(wiki_va, dom_va, va_need, salt=10007, fallback_docs=seed_docs_va)

    batches: List[torch.Tensor] = []
    for s in range(n_tr_batches):
        batches.append(torch.tensor(tr_pool[s * stride:(s + 1) * stride], dtype=torch.long).reshape(batch_size, seq_len))
    for s in range(n_va_batches):
        batches.append(torch.tensor(va_pool[s * stride:(s + 1) * stride], dtype=torch.long).reshape(batch_size, seq_len))
    return batches, n_tr_batches


# =============================================================================
# 3. Shared Safetensors Reader, Dynamic Surgical Device Map & Core Helpers
# =============================================================================

class _SafetensorsReader:
    """Lightweight 4-slot shard cache over HF safetensors files with fail-closed FP8 guard."""

    def __init__(self, snap_dir: str):
        self.snap_dir = snap_dir
        idx_path = os.path.join(snap_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            single = os.path.join(snap_dir, "model.safetensors")
            from safetensors import safe_open
            with safe_open(single, framework="pt", device="cpu") as sf:
                self.weight_map = {k: "model.safetensors" for k in sf.keys()}
        self._handles: Dict[str, Any] = {}

    def get_tensor(self, name: str) -> torch.Tensor:
        from safetensors import safe_open
        shard = self.weight_map[name]
        if shard not in self._handles:
            if len(self._handles) >= 4:
                oldest = next(iter(self._handles))
                del self._handles[oldest]
            self._handles[shard] = safe_open(os.path.join(self.snap_dir, shard), framework="pt", device="cpu")
        t = self._handles[shard].get_tensor(name)
        _check_not_fp8_tensor(name, t)
        return t

    def clear_handles(self) -> None:
        self._handles.clear()


@torch.no_grad()
def _move_tree(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=False)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


@torch.no_grad()
def build_surgical_device_map(dims: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build an exact surgical device_map pinning 38.15 GiB PLE embedding in host RAM and all
    other real submodules on GPU 0. Prefers introspecting a 0-byte meta skeleton of `text_cfg`
    (fallback handles HF `indexed_attention` / `full_attention` vs `linear_attention` accurately!).
    """
    try:
        from transformers import AutoModelForCausalLM
        with torch.device("meta"):
            skel = AutoModelForCausalLM.from_config(dims["text_cfg"], trust_remote_code=True)
        dm: Dict[str, Any] = {}
        lm_dev: Any = "cpu" if not dims.get("tie_word_embeddings", False) else 0
        for top_name, top_mod in skel.named_children():
            if top_mod is None:
                continue
            if top_name != "model":
                dm[top_name] = lm_dev if top_name == "lm_head" else 0
                continue
            for m_name, m_mod in top_mod.named_children():
                if m_mod is None:
                    continue
                if m_name != "layers":
                    dm[f"model.{m_name}"] = 0
                    continue
                for l_idx, layer in enumerate(m_mod):
                    for l_name, l_mod in layer.named_children():
                        if l_mod is None:
                            continue
                        if l_name == "ple":
                            for p_name, p_mod in l_mod.named_children():
                                if p_mod is None:
                                    continue
                                dm[f"model.layers.{l_idx}.ple.{p_name}"] = "cpu" if p_name == "ple_embedding" else 0
                        else:
                            dm[f"model.layers.{l_idx}.{l_name}"] = 0
        del skel
        if dm:
            return dm
    except Exception as exc:
        print(f"[Stage 1] Meta skeleton device_map introspection skipped ({exc}); using config-derived map.")

    num_layers = dims["num_layers"]
    layer_types = dims["layer_types"]
    ple_set = set(dims["ple_layers"])
    dm = {"model.embed_tokens": 0}
    for l in range(num_layers):
        if l < len(layer_types):
            # Official Qwen4ExpTextConfig uses "linear_attention" vs "indexed_attention" (not "full_attention"!)
            attn_name = "linear_attn" if "linear" in str(layer_types[l]).lower() else "self_attn"
        else:
            attn_name = "self_attn" if (l % 4 == 3) else "linear_attn"
        dm[f"model.layers.{l}.{attn_name}"] = 0
        dm[f"model.layers.{l}.input_layernorm"] = 0
        dm[f"model.layers.{l}.post_attention_layernorm"] = 0
        dm[f"model.layers.{l}.mlp"] = 0
        dm[f"model.layers.{l}.attn_hyper_connection"] = 0
        dm[f"model.layers.{l}.mlp_hyper_connection"] = 0
        if l in ple_set:
            dm[f"model.layers.{l}.ple.ple_embedding"] = "cpu"
            dm[f"model.layers.{l}.ple.key_proj"] = 0
            dm[f"model.layers.{l}.ple.value_proj"] = 0
            dm[f"model.layers.{l}.ple.norm_key"] = 0
            dm[f"model.layers.{l}.ple.norm_query"] = 0
            dm[f"model.layers.{l}.ple.norm_conv"] = 0
            dm[f"model.layers.{l}.ple.conv1d"] = 0
    dm["model.norm"] = 0
    dm["model.rotary_emb"] = 0
    dm["model.hyper_connection_mixer"] = 0
    dm["lm_head"] = "cpu" if not dims.get("tie_word_embeddings", False) else 0
    return dm


@torch.no_grad()
def install_ple_cpu_bridge(ple_mod: Any, gpu_dev: torch.device) -> None:
    """
    Pin `ple.ple_embedding` strictly in host RAM and bridge GPU<->CPU tensors cleanly:
      - CRITICAL: snapshots any `accelerate` `AlignDevicesHook.weights_map` references BEFORE
        stripping hooks (`remove_hook_from_module(..., recurse=True)`), and restores any still-`meta`
        tensor directly from `weights_map` onto `"cpu"` (handles `accelerate` builds where
        `original_devices[name] == meta` causes `detach_hook` to leave tensors on `meta`!).
      - Verifies zero `meta` parameters/buffers remain and keeps all `ple_embedding` tensors on CPU.
    """
    ple_emb = _submod(ple_mod, "ple_embedding")
    if ple_emb is None:
        return

    saved_wmaps: List[Tuple[torch.nn.Module, Any]] = []
    for sub in ple_emb.modules():
        hk = getattr(sub, "_hf_hook", None)
        if hk is not None and getattr(hk, "weights_map", None) is not None:
            saved_wmaps.append((sub, hk.weights_map))

    try:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(ple_emb, recurse=True)
    except Exception:
        pass

    # Recover any offloaded weights that accelerate's detach_hook left on `meta`
    for sub, wmap in saved_wmaps:
        for pname, p in list(sub._parameters.items()):
            if p is not None and p.device.type == "meta" and pname in wmap:
                val = wmap[pname]
                sub._parameters[pname] = torch.nn.Parameter(val.to("cpu"), requires_grad=False)
        for bname, b in list(sub._buffers.items()):
            if b is not None and b.device.type == "meta" and bname in wmap:
                sub._buffers[bname] = wmap[bname].to("cpu")

    for pname, p in ple_emb.named_parameters():
        if p.device.type == "meta":
            raise RuntimeError(
                f"PLE parameter 'ple_embedding.{pname}' is still on 'meta' after removing accelerate hooks!"
            )
        if p.device.type != "cpu":
            p.data = p.data.to("cpu")
    for bname, b in ple_emb.named_buffers():
        if b.device.type == "meta":
            raise RuntimeError(
                f"PLE buffer 'ple_embedding.{bname}' is still on 'meta' after removing accelerate hooks!"
            )
        if b.device.type != "cpu":
            b.data = b.data.to("cpu")

    orig_forward = ple_emb.forward

    @torch.no_grad()
    def bridged_forward(*args: Any, **kwargs: Any) -> Any:
        cpu = torch.device("cpu")
        out = orig_forward(*_move_tree(args, cpu), **_move_tree(kwargs, cpu))
        return _move_tree(out, gpu_dev)

    ple_emb.forward = bridged_forward


@torch.no_grad()
def _extract_shared_expert_weights(
    mlp: Any,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    """Zero-copy detached views of `(se.gate_proj.weight, se.up_proj.weight, shared_expert_gate.weight)`."""
    se = _submod(mlp, "shared_expert")
    if se is None:
        return None
    gp = _submod(se, "gate_proj")
    up = _submod(se, "up_proj")
    if gp is None or up is None or not hasattr(gp, "weight") or not hasattr(up, "weight"):
        return None
    sgg = _submod(mlp, "shared_expert_gate")
    w_sgg = sgg.weight.detach() if (sgg is not None and hasattr(sgg, "weight") and isinstance(sgg.weight, torch.Tensor)) else None
    return gp.weight.detach(), up.weight.detach(), w_sgg


@torch.no_grad()
def _extract_expert_gate_up_weight(experts_mod: Any, E: int, D: int) -> torch.Tensor:
    """Zero-copy view of fused 3D gate_up_proj [E, 2*inter, D] (NO .contiguous() +20 GiB OOM bomb!)."""
    w = _submod(experts_mod, "gate_up_proj")
    if isinstance(w, (torch.nn.Parameter, torch.Tensor)):
        if w.ndim == 3 and w.shape[0] == E:
            return w if w.shape[2] == D else w.transpose(1, 2)
    if hasattr(experts_mod, "__len__") and len(experts_mod) == E:
        return torch.stack([experts_mod[e].gate_up_proj.weight for e in range(E)], dim=0)
    raise RuntimeError("Unable to resolve mlp.experts.gate_up_proj weight layout")


@torch.no_grad()
def _tensor_to_raw_bytes(t: torch.Tensor, kind: int) -> Tuple[Any, int, int]:
    """Memory-lean Law-1 finite serialization into raw LE bytes/bytearray (portable int16)."""
    if kind == SCAR_QW4_TKIND_RAW_I64:
        t64 = t.detach().cpu().to(torch.int64).contiguous()
        return t64.numpy().astype("<i8").tobytes(), int(t64.numel()), 1

    if t.ndim == 1:
        rows, cols = int(t.shape[0]), 1
    elif t.ndim == 2:
        rows, cols = int(t.shape[0]), int(t.shape[1])
    elif t.ndim == 3 and kind == SCAR_QW4_TKIND_RAW_FP16:
        rows, cols = int(t.shape[0]), int(t.shape[1] * t.shape[2])
    else:
        raise ValueError(f"Unexpected ndim={t.ndim} for kind={kind}")

    if kind == SCAR_QW4_TKIND_RAW_FP32:
        tf = t.detach().cpu().to(torch.float32).contiguous()
        torch.nan_to_num_(tf, nan=0.0, posinf=SCAR_FLT_MAX_F32, neginf=-SCAR_FLT_MAX_F32)
        return tf.numpy().astype("<f4").tobytes(), rows, cols

    if kind == SCAR_QW4_TKIND_RAW_FP16:
        t_cpu = t.detach().cpu().reshape(rows, cols)
        if rows <= 32768:
            return f32_to_f16_finite_bytes(t_cpu), rows, cols
        buf = bytearray(rows * cols * 2)
        mv = memoryview(buf)
        chunk = 32768
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            mv[r0 * cols * 2:r1 * cols * 2] = f32_to_f16_finite_bytes(t_cpu[r0:r1])
        mv.release()
        return buf, rows, cols

    raise ValueError(f"Unsupported raw kind={kind}")


def _index_safetensors_weights(
    reader: _SafetensorsReader,
    num_layers: int,
    num_experts: int,
    tie_word_embeddings: bool = False,
) -> Dict[str, Any]:
    """Fail-closed safetensors classifier (1:1 parity with scar_qw4_convert.c)."""
    root_items: List[Tuple[str, str, int]] = []
    layer_non_moe: Dict[int, List[Tuple[str, str, int]]] = defaultdict(list)
    layer_moe: Dict[int, Dict[str, Any]] = defaultdict(lambda: {"2d_gu": {}, "2d_dn": {}, "shared": {}})
    has_qsa = False
    has_ple_shards = False
    embed_name: Optional[str] = None
    has_lm_head = False

    def _put_unique(d: Dict[Any, str], key: Any, val: str, ctx: str) -> None:
        if key in d:
            raise ValueError(f"Duplicate MoE weight in {ctx}: '{val}' conflicts with '{d[key]}' (fail-closed)")
        d[key] = val

    for name in sorted(reader.weight_map.keys()):
        act, l_idx, sub_id, aux_idx = classify_qwen4_tensor(name, num_layers)
        if act == "DROP":
            continue
        if act == "UNKNOWN":
            raise ValueError(f"Unclassified safetensors weight (fail-closed): '{name}'")
        if act == "PLE_SHARD":
            has_ple_shards = True
            continue
        if sub_id in (SCAR_QW4_SUB_QSA_Q_PROJ, SCAR_QW4_SUB_QSA_O_PROJ):
            has_qsa = True
        if l_idx == SCAR_QW4_ROOT_LAYER:
            if sub_id == SCAR_QW4_SUB_EMBED_TOKENS:
                embed_name = name
            elif sub_id == SCAR_QW4_SUB_LM_HEAD:
                has_lm_head = True
            root_items.append((name, act, sub_id))
        elif act == "MOE_3D_GATE_UP":
            _put_unique(layer_moe[l_idx], "3d_gu", name, f"layer {l_idx}")
        elif act == "MOE_3D_DOWN":
            _put_unique(layer_moe[l_idx], "3d_dn", name, f"layer {l_idx}")
        elif act == "MOE_2D_GATE_UP":
            _put_unique(layer_moe[l_idx]["2d_gu"], aux_idx, name, f"layer {l_idx} 2d_gu")
        elif act == "MOE_2D_DOWN":
            _put_unique(layer_moe[l_idx]["2d_dn"], aux_idx, name, f"layer {l_idx} 2d_dn")
        elif act == "MOE_SHARED_GATE":
            _put_unique(layer_moe[l_idx]["shared"], SCAR_MOE_PROJ_SHARED_GATE, name, f"layer {l_idx} shared")
        elif act == "MOE_SHARED_UP":
            _put_unique(layer_moe[l_idx]["shared"], SCAR_MOE_PROJ_SHARED_UP, name, f"layer {l_idx} shared")
        elif act == "MOE_SHARED_DOWN":
            _put_unique(layer_moe[l_idx]["shared"], SCAR_MOE_PROJ_SHARED_DOWN, name, f"layer {l_idx} shared")
        else:
            layer_non_moe[l_idx].append((name, act, sub_id))

    if not has_lm_head and tie_word_embeddings and embed_name is not None:
        root_items.append((embed_name, "SC2D", SCAR_QW4_SUB_LM_HEAD))

    expected_eids = set(range(num_experts))
    for l_idx, mref in layer_moe.items():
        sh = mref["shared"]
        if len(sh) not in (0, 3):
            raise ValueError(f"Layer {l_idx}: partial shared_expert weights ({sorted(sh.keys())}) — fail-closed!")
        has_3d = ("3d_gu" in mref) or ("3d_dn" in mref)
        has_2d = (len(mref["2d_gu"]) > 0) or (len(mref["2d_dn"]) > 0)
        if has_3d and num_experts == 0:
            raise ValueError(f"Layer {l_idx}: 3D MoE experts present with num_experts=0 — fail-closed!")
        if has_3d and has_2d:
            raise ValueError(f"Layer {l_idx}: mixed 3D and 2D MoE experts in the same layer — fail-closed!")
        if has_3d and not ("3d_gu" in mref and "3d_dn" in mref):
            raise ValueError(f"Layer {l_idx}: incomplete 3D MoE experts pair — fail-closed!")
        if has_2d and (set(mref["2d_gu"].keys()) != expected_eids or set(mref["2d_dn"].keys()) != expected_eids):
            raise ValueError(
                f"Layer {l_idx}: 2D MoE expert IDs must form exact bijection 0..{num_experts - 1} — fail-closed!"
            )
        if len(sh) == 3 and not (has_3d or has_2d):
            raise ValueError(f"Layer {l_idx}: shared_expert present without routed experts — fail-closed!")

    qw4_flags = (SCAR_QW4_FLAG_HAS_SCACHE_10 if has_qsa else 0) | (SCAR_QW4_FLAG_HAS_ENGRAM_EXT if has_ple_shards else 0)
    return {
        "root_items": root_items,
        "layer_non_moe": layer_non_moe,
        "layer_moe": layer_moe,
        "qw4_flags": qw4_flags,
    }


@torch.no_grad()
def _write_root_tensors(
    reader: _SafetensorsReader,
    widx: Dict[str, Any],
    writers: Dict[str, Qw4StreamWriterCtx],
    codec: Optional[ScarCodecLib] = None,
    lm_head_int4: bool = False,
    hc_int4: bool = False,
    H_lm_gpu: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    damp_lm: float = 0.10,
    max_fb_energy: float = 0.0,
    lm_n_eff: Optional[float] = None,
    skip_lm_head: bool = False,
    only_lm_head: bool = False,
    tag: str = "Stage 1",
) -> Optional[Dict[str, Any]]:
    """
    Single-source root tensor writer shared by `full`, `streaming` (incl. deferred `LM_HEAD`), and `--self-test`:
      - `EMBED_TOKENS` ALWAYS RAW_FP16 (0 B wired RAM on Mac Metal via `embed_host_pread`!).
      - `FINAL_HC_{DOWN,UP}` ALWAYS shielded in RAW_FP16 under W2-A (`should_promote_raw_f16`).
      - `LM_HEAD`: RAW_FP16 when `not lm_head_int4`; GPU Block-8 `INT4_BLK64` LDLQ (`CS(0.75, 0.25)`,
        `damp_lm=0.10`, `max_fb_energy=0.0`, RMS-capped Pass-1 + Schur-Hadamard polish -> +2.81 dB over RTN!)
        when `lm_head_int4=True` and `H_lm_gpu` is provided (or C11 `encode_qw4_role_sc2d` fallback).
      - `skip_lm_head=True` / `only_lm_head=True` support streaming-mode deferred `LM_HEAD` cleanly (DRY).
    """
    lm_stats: Optional[Dict[str, Any]] = None
    for name, act, sub_id in widx["root_items"]:
        if skip_lm_head and sub_id == SCAR_QW4_SUB_LM_HEAD:
            continue
        if only_lm_head and sub_id != SCAR_QW4_SUB_LM_HEAD:
            continue
        t = reader.get_tensor(name)
        if act == "RAW_F32":
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_FP32)
            for w in writers.values():
                w.append(SCAR_QW4_ROOT_LAYER, sub_id, SCAR_QW4_TKIND_RAW_FP32, r, c, raw_b)
            del t, raw_b
            continue
        if act == "RAW_F16" or should_promote_raw_f16(sub_id, lm_head_int4=lm_head_int4, hc_int4=hc_int4, layer_idx=SCAR_QW4_ROOT_LAYER):
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_FP16)
            for w in writers.values():
                w.append(SCAR_QW4_ROOT_LAYER, sub_id, SCAR_QW4_TKIND_RAW_FP16, r, c, raw_b)
            del t, raw_b
            continue
        assert codec is not None
        r, c = int(t.shape[0]), int(t.shape[1])
        if sub_id == SCAR_QW4_SUB_LM_HEAD and H_lm_gpu is not None and device is not None:
            blob, lm_stats = quantize_int4_blk64_ldlq_gpu(
                t, H_lm_gpu, codec, device,
                damp_frac=damp_lm, max_fb_energy=max_fb_energy, use_fwht_wide=True, polish_col_scales=True,
                ruiz_gamma=0.75, col_imp_alpha=0.25, n_eff_oas=lm_n_eff, compute_snr=True,
            )
            print(
                f"[{tag}] LM_HEAD INT4_BLK64 LDLQ sealed ({lm_stats['byte_len'] / (1024 ** 2):.1f} MiB | "
                f"H-SNR={lm_stats['h_snr_db']:.2f}dB / W-SNR={lm_stats['w_snr_db']:.2f}dB | "
                f"col_polish={lm_stats['col_polished']})"
            )
        else:
            blob = codec.encode_qw4_role_sc2d(t.detach().cpu().to(torch.float32).contiguous(), r, c, "lm_head")
        for w in writers.values():
            w.append(SCAR_QW4_ROOT_LAYER, sub_id, SCAR_QW4_TKIND_SC2D_BLOB, r, c, blob, verify_inner=False)
        del t, blob
    return lm_stats


def _save_distill_cache(
    cache_dir: str,
    dims: Dict[str, Any],
    anchors_x: List[torch.Tensor],
    anchors_y: List[torch.Tensor],
    val_start_idx: Optional[List[int]] = None,
) -> None:
    """Single-source Stage-2A distillation cache writer (records exact disjoint train/val boundaries!)."""
    os.makedirs(cache_dir, exist_ok=True)
    anc_payload: Dict[str, Any] = {
        "num_layers": dims["num_layers"], "d_model": dims["d_model"],
        "num_experts": dims["num_experts"], "moe_top_k": dims["moe_top_k"],
        "moe_inter": dims["moe_inter"],
        "x_mlp": anchors_x, "y_mlp": anchors_y,
    }
    if val_start_idx is not None:
        anc_payload["val_start_idx"] = [int(v) for v in val_start_idx]
    torch.save(anc_payload, os.path.join(cache_dir, DISTILL_ANCHORS_FILE))


def _verify_qw4_outputs(codec: ScarCodecLib, out_paths: Dict[str, str], tag: str) -> None:
    """Single-source post-commit CRC32 verification loop."""
    for p in out_paths.values():
        info = codec.verify_qw4_file(p, verify_crc=True)
        print(f"[{tag}] VERIFIED CRC32 OK -> {p} ({info['total_bytes'] / (1024 ** 3):.2f} GiB)")


@torch.no_grad()
def _register_layer_calib_hooks(
    layer: Any,
    l: int,
    dense_diag_h: Dict[Tuple[int, int], torch.Tensor],
    dense_counts: Dict[Tuple[int, int], int],
    dense_full_h: Dict[Tuple[int, int], torch.Tensor],
    dense_full_counts: Dict[Tuple[int, int], int],
    train_flag: Optional[List[bool]] = None,
) -> List[Any]:
    """
    Single-source GPU-resident train-only Hessian hook registration (Zero-SiLU, Zero-Sync):
      - Strictly gated on `train_flag[0]` (zero leakage from held-out validation batches!).
      - Wave-5 `H-5A`: accumulates full `[C, C]` FP32 `H_dense` via in-place `addmm_(xf.T, xf)` for the 5
        unique Dense inputs (`in_proj_qkv`/`in_proj_z`, `out_proj`, `q_proj`, `o_proj`, `key_proj`/`value_proj`),
        aliasing shared-input pairs (81 unique Hessians across 40L -> 0 duplicated GEMMs!).
      - Wave-5 `H-5B` & W2-A: accumulates lightweight `diag(H_hc)` (`0 B` extra RAM!) for `HC_{ATTN,MLP}_{DOWN,UP}`.
      - `H-5D` `shared_expert.down_proj` is accumulated directly inside `_accumulate_layer_mlp_hessians_gpu`
        via sovereign `c1_swiglu_2e_gpu * c1_logistic_2e_gpu` (zero HF SiLU/sigmoid hook!).
    """
    def make_h_hk(
        store: Dict[Tuple[int, int], torch.Tensor],
        cnt_store: Dict[Tuple[int, int], int],
        keys: Tuple[Tuple[int, int], ...],
        full: bool = False,
    ):
        @torch.no_grad()
        def _hk(mod: Any, ins: Tuple[Any, ...]) -> None:
            if train_flag is not None and not train_flag[0]:
                return
            if not ins or not isinstance(ins[0], torch.Tensor):
                return
            x = ins[0].detach()
            cols_w: Optional[int] = None
            if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor) and mod.weight.ndim == 2:
                cols_w = int(mod.weight.shape[1])
            if cols_w is not None and cols_w > 0:
                if (x.numel() % cols_w) != 0:
                    return
                xf = x.reshape(-1, cols_w).to(torch.float32)
            else:
                cols_w = int(x.shape[-1])
                xf = x.reshape(-1, cols_w).to(torch.float32)
            torch.nan_to_num_(xf, nan=0.0, posinf=0.0, neginf=0.0)
            n_tok = int(xf.shape[0])
            k0 = keys[0]
            if full:
                if k0 not in store:
                    store[k0] = torch.zeros((cols_w, cols_w), dtype=torch.float32, device=xf.device)
                store[k0].addmm_(xf.T, xf)
            else:
                xf.square_()
                ds = xf.sum(dim=0, dtype=torch.float64)
                if k0 not in store:
                    store[k0] = ds
                else:
                    store[k0].add_(ds)
            cnt_store[k0] += n_tok
            for k_alias in keys[1:]:
                store[k_alias] = store[k0]
                cnt_store[k_alias] = cnt_store[k0]
        return _hk

    hooks: List[Any] = []
    la = _submod(layer, "linear_attn")
    if la is not None:
        hooks.append(la.in_proj_qkv.register_forward_pre_hook(
            make_h_hk(dense_full_h, dense_full_counts, ((l, SCAR_QW4_SUB_DN_IN_QKV), (l, SCAR_QW4_SUB_DN_IN_Z)), full=True)
        ))
        hooks.append(la.out_proj.register_forward_pre_hook(
            make_h_hk(dense_full_h, dense_full_counts, ((l, SCAR_QW4_SUB_DN_OUT_PROJ),), full=True)
        ))
    sa = _submod(layer, "self_attn")
    if sa is not None:
        hooks.append(sa.q_proj.register_forward_pre_hook(
            make_h_hk(dense_full_h, dense_full_counts, ((l, SCAR_QW4_SUB_QSA_Q_PROJ),), full=True)
        ))
        hooks.append(sa.o_proj.register_forward_pre_hook(
            make_h_hk(dense_full_h, dense_full_counts, ((l, SCAR_QW4_SUB_QSA_O_PROJ),), full=True)
        ))
    pl = _submod(layer, "ple")
    if pl is not None:
        hooks.append(pl.key_proj.register_forward_pre_hook(
            make_h_hk(dense_full_h, dense_full_counts, ((l, SCAR_QW4_SUB_PLE_KEY_PROJ), (l, SCAR_QW4_SUB_PLE_VALUE_PROJ)), full=True)
        ))
    # W2-A & H-5B HC-INT4 diag(H_hc) hooks (stored in dense_diag_h keyed by (l, HC_*_SUB_ID), 0 B extra RAM!)
    for hc_names, sub_dn, sub_up in (
        (("attn_hyper_connection", "hc_attn", "attn_hc"), SCAR_QW4_SUB_HC_ATTN_DOWN, SCAR_QW4_SUB_HC_ATTN_UP),
        (("mlp_hyper_connection", "hc_mlp", "mlp_hc"), SCAR_QW4_SUB_HC_MLP_DOWN, SCAR_QW4_SUB_HC_MLP_UP),
    ):
        hc_mod = _first_submod(layer, hc_names)
        if hc_mod is None:
            continue
        dn_m = _first_submod(hc_mod, ("input_mix_weight_down", "down"))
        if dn_m is not None and hasattr(dn_m, "register_forward_pre_hook"):
            hooks.append(dn_m.register_forward_pre_hook(make_h_hk(dense_diag_h, dense_counts, ((l, sub_dn),), full=False)))
        up_m = _first_submod(hc_mod, ("input_mix_weight_up", "up"))
        if up_m is not None and hasattr(up_m, "register_forward_pre_hook"):
            hooks.append(up_m.register_forward_pre_hook(make_h_hk(dense_diag_h, dense_counts, ((l, sub_up),), full=False)))
    return hooks


@torch.no_grad()
def _finalize_full_h(
    full_h: Dict[Tuple[int, int], torch.Tensor],
    counts: Dict[Tuple[int, int], int],
    to_cpu: bool,
) -> Dict[Tuple[int, int], Tuple[torch.Tensor, int]]:
    """
    Single-source alias-safe full-Hessian finalizer (`full` mode packs triu on CPU -> zero GPU `_TRIU_CACHE`
    leak & frees ~3.14 GiB VRAM; `streaming` mode normalizes in-place on GPU -> zero 6.4 GiB PCIe bounce!).
    Deduplicates strictly by `id(mat)` so aliased pairs (`DN_IN_QKV`/`DN_IN_Z`, `PLE_KEY`/`PLE_VAL`) are NEVER
    divided by `cnt^2` or duplicated in RAM!
    """
    seen: Dict[int, Tuple[torch.Tensor, int]] = {}
    out_h: Dict[Tuple[int, int], Tuple[torch.Tensor, int]] = {}
    for k, mat in full_h.items():
        cnt = int(counts.get(k, 0))
        mid = id(mat)
        if mid not in seen:
            c_dim = int(mat.shape[-1])
            if cnt > 0:
                mat.div_(float(cnt))
            if to_cpu:
                mat_cpu = mat.detach().to(device="cpu", dtype=torch.float32)
                seen[mid] = (pack_sym_triu(mat_cpu), c_dim)
                del mat_cpu
            else:
                seen[mid] = (mat, c_dim)
        out_h[k] = seen[mid]
    return out_h


@torch.no_grad()
def _diag_sums_to_rms(
    diag_h: Dict[Tuple[int, int], torch.Tensor],
    counts: Dict[Tuple[int, int], int],
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Single-source GPU->CPU RMS converter executed ONCE after calibration."""
    return {
        k: torch.sqrt((d / max(1, counts[k])).clamp_min(1e-24)).to(device="cpu", dtype=torch.float32).contiguous()
        for k, d in diag_h.items()
    }


@torch.no_grad()
def _normalize_layer_hessians(
    H_gu: torch.Tensor,
    H_gu_diag: torch.Tensor,
    H_dn: torch.Tensor,
    gu_cnt: float,
    exp_w2sum: torch.Tensor,
    exp_w4sum: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized single-source $g^2$-weighted Hessian normalization + exact Kish effective sample size
    `n_eff = (sum g^2)^2 / sum g^4` (zeroing dead `~(n_eff >= 4.0)` slots so they NEVER borrow another
    expert's private SwiGLU Hessian; authoritative `ADV-1` `n_eff < 16` scaled-identity firewall runs
    once in `_pack_single_layer_apex` BEFORE SwiGLU D_e & CS-Ruiz!).
    """
    dev = H_gu.device
    w2 = exp_w2sum.to(device=dev, dtype=torch.float64)
    w4 = exp_w4sum.to(device=dev, dtype=torch.float64)
    n_eff64 = torch.where((w2 > 0.0) & (w4 > 1.0e-30), (w2 * w2) / w4.clamp_min(1.0e-30), 0.0)
    n_eff = torch.nan_to_num(n_eff64, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float32)

    H_gu_n = H_gu / max(1.0, float(gu_cnt))
    denom = w2.clamp_min(1.0e-12).to(torch.float32)
    H_gd_n = H_gu_diag / denom.unsqueeze(-1)
    H_dn_n = H_dn / denom.view(-1, *([1] * (H_dn.ndim - 1)))

    # Clear dead slots cleanly (zero cross-expert contamination; zero shadowed eye_sym_triu!)
    alive = (n_eff >= 4.0).to(dtype=H_dn_n.dtype)
    H_dn_n = torch.nan_to_num(H_dn_n, nan=0.0, posinf=0.0, neginf=0.0) * alive.view(-1, *([1] * (H_dn_n.ndim - 1)))
    H_gd_n = torch.nan_to_num(H_gd_n, nan=0.0, posinf=0.0, neginf=0.0) * alive.unsqueeze(-1)
    return H_gu_n, H_gd_n, H_dn_n, n_eff


@torch.no_grad()
def _compute_layer_rwf_scores_gpu(
    H_gu_sum: torch.Tensor,   # [D, D] raw sum over train tokens
    H_dn_sum: torch.Tensor,   # [E, inter, inter] or [E, triu_len] raw g^2-weighted sum
    w_dn_all: Optional[torch.Tensor],  # [E, D, inter] or [E, inter, D]
    exp_w2sum: torch.Tensor,  # [E] FP64/FP32 sum(g^2)
    d_model: int,
    moe_inter: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Exact dimensionless physical Jacobian energy score for Reverse Water-Filling:
        `S[e] = tr((W_dn[e]^T W_dn[e]) H_dn_sum[e]) / tr(H_gu_sum)`
    Measures the exact fraction of residual energy contributed by expert `e` (0 extra passes, < 2 ms/layer!).
    """
    E = int(exp_w2sum.shape[0])
    tr_gu = float(torch.diagonal(H_gu_sum).to(torch.float64).sum().item())
    if w_dn_all is None or tr_gu <= 1.0e-30:
        w2 = exp_w2sum.to(dtype=torch.float64, device="cpu").clamp_min(0.0)
        return w2 / max(float(w2.mean().item()), 1.0e-30)

    # Chunk by 64 experts BEFORE H2D/FP32 cast to keep VRAM < 128 MiB even on 40 GB GPUs!
    need_t = (w_dn_all.shape[2] == d_model and w_dn_all.shape[1] != d_model)
    scores = torch.zeros((E,), dtype=torch.float64, device=device)
    is_packed = (H_dn_sum.ndim == 2)
    for e0 in range(0, E, 64):
        e1 = min(E, e0 + 64)
        wd_c = w_dn_all[e0:e1].to(device=device, dtype=torch.float32)
        if need_t:
            wd_c = wd_c.transpose(1, 2)
        wtw = torch.bmm(wd_c.transpose(1, 2), wd_c)  # [g, inter, inter]
        hd_raw = H_dn_sum[e0:e1].to(device=device, dtype=torch.float32)
        hd_c = unpack_sym_triu(hd_raw, moe_inter) if is_packed else hd_raw
        scores[e0:e1] = (wtw * hd_c).sum(dim=(-1, -2), dtype=torch.float64).clamp_min(0.0)
        del wd_c, wtw, hd_raw, hd_c
    scores = torch.nan_to_num(scores / tr_gu, nan=0.0, posinf=0.0, neginf=0.0)
    return scores.cpu()


@torch.no_grad()
def _compute_layer_corr_and_diag(H_gu_layer: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute unit-diagonal layer correlation matrix `corr` (16 MiB) ONCE per layer (saves 480 GB HBM!)."""
    layer_d = torch.nan_to_num(torch.diagonal(H_gu_layer), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1.0e-30)
    inv_sqrt_l = torch.rsqrt(layer_d)
    corr = H_gu_layer * inv_sqrt_l.unsqueeze(0) * inv_sqrt_l.unsqueeze(1)
    torch.nan_to_num_(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return corr, layer_d


@torch.no_grad()
def _accumulate_layer_mlp_hessians_gpu(
    x_raw: torch.Tensor,
    yf: torch.Tensor,
    gate_weight_raw: torch.Tensor,
    w_gu_all: torch.Tensor,
    moe_top_k: int,
    moe_inter: int,
    h_gu_gpu: torch.Tensor,
    h_gu_diag_gpu: torch.Tensor,
    h_dn_gpu: torch.Tensor,
    exp_w2sum_gpu: torch.Tensor,
    exp_w4sum_gpu: torch.Tensor,
    pending_anchors_gpu: List[Tuple[int, torch.Tensor, torch.Tensor]],
    layer_id: int,
    anchor_cur_cnt: int,
    anchor_per_batch: int,
    anchor_cap: int,
    accum_hessian: bool = True,
    shared_weights_opt: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
    h_sh_dn_gpu: Optional[torch.Tensor] = None,
    sh_w2_gpu: Optional[torch.Tensor] = None,
    sh_w4_gpu: Optional[torch.Tensor] = None,
) -> Tuple[int, int]:
    r"""
    Fast GPU $g^2$-Weighted Hessian & Deferred-Flush Anchor Accumulator (100% Sovereign Zero-Softmax/Zero-SiLU):
      - When `accum_hessian=False` (strictly held-out validation batches `bi >= n_tr_batches`): ONLY samples
        disjoint validation anchors without touching ANY Stage-1 Hessian or Kish counter!
      - When `accum_hessian=True`: routes natively via `moe_route_topk_tsallis15_gpu` (1:1 match with
        C99/Metal/CUDA runtime & Stage-2A!), accumulating $g^2$-weighted `H_gu_diag` & `H_dn` plus
        `exp_w2sum` ($\sum g^2$) & `exp_w4sum` ($\sum g^4$) for exact Kish `n_eff = w2sum^2 / w4sum`,
        AND Wave-5 `H-5D` sovereign `H_sh_dn = sum(S_sh^T S_sh)` (`S_sh = c1_swiglu_2e * c1_logistic_2e`) + Kish `sh_w2/sh_w4`!
    Returns (N_tok_accumulated, added_anchors).
    """
    global _HAS_GROUPED_MM
    N_tok = int(x_raw.shape[0])
    E = int(gate_weight_raw.shape[0])
    xf = x_raw.to(torch.float32)
    torch.nan_to_num_(xf, nan=0.0, posinf=0.0, neginf=0.0)

    added_anc = 0
    sel = _select_anchor_indices(N_tok, anchor_cur_cnt, anchor_per_batch, anchor_cap, xf.device)
    if sel is not None:
        yf_sel = yf[sel].to(torch.float32)
        torch.nan_to_num_(yf_sel, nan=0.0, posinf=0.0, neginf=0.0)
        pending_anchors_gpu.append((
            layer_id,
            xf[sel].to(torch.float16),
            yf_sel.to(torch.float16),
        ))
        added_anc = int(sel.numel())

    if not accum_hessian:
        return 0, added_anc

    z_route = xf @ gate_weight_raw.detach().to(torch.float32).T
    topk_w_cur, topk_idx = moe_route_topk_tsallis15_gpu(z_route, moe_top_k)

    h_gu_gpu.addmm_(xf.T, xf)
    w_clean = torch.nan_to_num(topk_w_cur, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    w2_cur = w_clean * w_clean
    w4_cur = w2_cur * w2_cur

    xf2 = xf.square()
    for k in range(moe_top_k):
        h_gu_diag_gpu.index_add_(0, topk_idx[:, k], xf2 * w2_cur[:, k:k + 1])
    del xf2

    flat_e = topk_idx.reshape(-1)
    flat_t = torch.arange(N_tok, device=xf.device).unsqueeze(1).expand(N_tok, moe_top_k).reshape(-1)
    flat_w = w_clean.reshape(-1)
    exp_w2sum_gpu.scatter_add_(0, flat_e, w2_cur.reshape(-1).to(torch.float64))
    exp_w4sum_gpu.scatter_add_(0, flat_e, w4_cur.reshape(-1).to(torch.float64))

    order = torch.argsort(flat_e)
    sorted_t = flat_t[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(flat_e, minlength=E)

    xf_w = xf.to(w_gu_all.dtype)
    x_sorted = xf_w[sorted_t]
    offs = counts.cumsum(0).to(torch.int32)
    gu_all: Optional[torch.Tensor] = None
    counts_cpu: Optional[List[int]] = None

    if _HAS_GROUPED_MM and x_sorted.is_cuda and x_sorted.shape[0] > 0 and w_gu_all.dtype in (torch.bfloat16, torch.float16):
        try:
            gu_all = torch._grouped_mm(x_sorted, w_gu_all.transpose(-1, -2), offs=offs)
        except Exception as exc:
            print(f"[Stage 1] torch._grouped_mm unavailable ({exc}); using per-expert matmul fallback.")
            _HAS_GROUPED_MM = False
            gu_all = None

    if gu_all is None:
        counts_cpu = counts.cpu().tolist()
        gu_all = torch.empty((int(x_sorted.shape[0]), 2 * moe_inter), dtype=w_gu_all.dtype, device=xf.device)
        cursor = 0
        for e_id, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            s0, s1 = cursor, cursor + cnt
            cursor = s1
            torch.matmul(x_sorted[s0:s1], w_gu_all[e_id].T, out=gu_all[s0:s1])

    # 1 SINGLE full-occupancy 2D-strided fused Triton kernel across ALL 256 experts + exact g_e weighting!
    sw_all = c1_swiglu_packed_2e_gpu(gu_all)
    sw_all.mul_(sorted_w.unsqueeze(-1))
    del gu_all, x_sorted
    if not grouped_xtx_accum_gpu(sw_all, offs, h_dn_gpu):
        if counts_cpu is None:
            counts_cpu = counts.cpu().tolist()
        cursor = 0
        for e_id, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            sw_e = sw_all[cursor:cursor + cnt]
            cursor += cnt
            h_dn_gpu[e_id].addmm_(sw_e.T, sw_e)
    del sw_all
    # Wave-5 H-5D: Sovereign gated shared_expert.down_proj Hessian `H_sh_dn = sum(S_sh^T S_sh)` + Kish `sh_w2/sh_w4`!
    if shared_weights_opt is not None and h_sh_dn_gpu is not None:
        w_sg_s, w_su_s, w_sgg_s = shared_weights_opt
        xf_sh = xf_w if (w_sg_s.dtype == xf_w.dtype) else xf.to(w_sg_s.dtype)
        sw_sh = c1_swiglu_2e_gpu(xf_sh @ w_sg_s.T, xf_sh @ w_su_s.T)
        if w_sgg_s is not None:
            g_sh = c1_logistic_2e_gpu(xf @ w_sgg_s.to(torch.float32).T)
            s_sh = sw_sh * g_sh
            if sh_w2_gpu is not None and sh_w4_gpu is not None:
                g2_sh = (g_sh * g_sh).to(torch.float64)
                sh_w2_gpu.add_(g2_sh.sum())
                sh_w4_gpu.add_((g2_sh * g2_sh).sum())
            del g_sh
        else:
            s_sh = sw_sh
            if sh_w2_gpu is not None and sh_w4_gpu is not None:
                sh_w2_gpu.add_(float(N_tok))
                sh_w4_gpu.add_(float(N_tok))
        h_sh_dn_gpu.addmm_(s_sh.T, s_sh)
        del sw_sh, s_sh
    return N_tok, added_anc


@torch.no_grad()
def _flush_pending_anchors_to_cpu(
    pending_anchors_gpu: List[Tuple[int, torch.Tensor, torch.Tensor]],
    anchor_x: List[List[torch.Tensor]],
    anchor_y: List[List[torch.Tensor]],
) -> None:
    """Stack equal-sized layer anchors on GPU and flush in 2 bulk D2H transfers per batch (vs 80 syncs!)."""
    if not pending_anchors_gpu:
        return
    n0 = int(pending_anchors_gpu[0][1].shape[0])
    if len(pending_anchors_gpu) > 1 and all(int(item[1].shape[0]) == n0 for item in pending_anchors_gpu):
        xs = torch.stack([it[1] for it in pending_anchors_gpu], dim=0).cpu()
        ys = torch.stack([it[2] for it in pending_anchors_gpu], dim=0).cpu()
        for idx, (lid, _, _) in enumerate(pending_anchors_gpu):
            anchor_x[lid].append(xs[idx])
            anchor_y[lid].append(ys[idx])
    else:
        for lid, xa, ya in pending_anchors_gpu:
            anchor_x[lid].append(xa.cpu())
            anchor_y[lid].append(ya.cpu())
    pending_anchors_gpu.clear()


@torch.no_grad()
def _fmt_ldlq_diag(
    lam_chunks: List[torch.Tensor],
    fbm_chunks: List[torch.Tensor],
    iso_cnt: int,
    diag_cnt: Optional[int] = None,
) -> str:
    """Single-source layer-wide LDLQ diagnostic formatter (empty/all-1e6/NaN-safe, zero GPU refs)."""
    if not lam_chunks:
        return "n/a"
    lams = torch.cat([t.reshape(-1).to(torch.float32) for t in lam_chunks], dim=0)
    fbms = torch.cat([t.reshape(-1).to(torch.float64) for t in fbm_chunks], dim=0) if fbm_chunks else torch.empty(0, dtype=torch.float64)
    fin_l = lams[torch.isfinite(lams) & (lams < 1.0e5)]
    lam_s = f"{float(fin_l.median().item()):.2f}" if fin_l.numel() > 0 else "1e6(iso)"
    if fbms.numel() == lams.numel():
        act_f = torch.isfinite(fbms) & torch.isfinite(lams) & (lams < 1.0e5) & (fbms > 0.0)
        fbm_s = f"{float(fbms[act_f].median().item()):.3f}" if bool(act_f.any().item()) else "0.000"
    else:
        fbm_s = "0.000"
    if diag_cnt is not None:
        return f"lam={lam_s} fbm={fbm_s} iso={iso_cnt} diag={diag_cnt}"
    return f"lam={lam_s} fbm={fbm_s} iso={iso_cnt}"


@torch.no_grad()
def _normalize_shared_down_h(
    h_sh_sum: torch.Tensor,
    sh_w2: torch.Tensor,
    sh_w4: torch.Tensor,
    to_cpu: bool,
) -> Tuple[torch.Tensor, float]:
    """Single-source sovereign `S_sh` Hessian normalization + exact Kish `n_eff_sh = w2^2 / w4` (1 fused D2H sync)."""
    w2, w4 = torch.stack((sh_w2.to(torch.float64), sh_w4.to(torch.float64))).cpu().tolist()
    n_eff = (w2 * w2) / w4 if (math.isfinite(w2) and math.isfinite(w4) and w2 > 0.0 and w4 > 1.0e-30) else 0.0
    if not math.isfinite(n_eff):
        n_eff = 0.0
    h_sh_sum.div_(max(1.0e-12, w2))
    if to_cpu:
        return h_sh_sum.detach().to(device="cpu", dtype=torch.float32), n_eff
    return h_sh_sum.detach().to(dtype=torch.float32), n_eff


@torch.no_grad()
def _pack_single_layer_apex(
    l: int,
    num_layers: int,
    d_model: int,
    num_experts: int,
    moe_top_k: int,
    moe_inter: int,
    codec: ScarCodecLib,
    reader: _SafetensorsReader,
    widx: Dict[str, Any],
    writers: Dict[str, Qw4StreamWriterCtx],
    target_names: Sequence[str],
    ctx: Dict[str, Any],
    dense_col_rms: Dict[Tuple[int, int], torch.Tensor],
    H_gu_l: torch.Tensor,
    H_gu_exp_diag_l: torch.Tensor,
    H_dn_l: torch.Tensor,
    n_eff_l: torch.Tensor,
    expert_batch: int,
    beam_k: int,
    damp_frac: float,
    damp_gu_frac: float,
    dense_pool: ThreadPoolExecutor,
    pack_pool: ThreadPoolExecutor,
    write_pool: ThreadPoolExecutor,
    prev_write_fut: Optional[Future],
    device: torch.device,
    preloaded_experts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    max_fb_energy: float = 0.50,
    lm_head_int4: bool = False,
    hc_int4: bool = False,
    scale_tile512: bool = False,
    shared_scar_r8: bool = False,
    enable_cd1: bool = True,
    cd1_damp: float = 0.15,
    vitoria1_layer_plan: Optional[torch.Tensor] = None,  # [E, 2] int64 codec_modes when "vitoria1" in target_names
    dense_full_h: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, int]]] = None,
    dense_full_counts: Optional[Dict[Tuple[int, int], int]] = None,
    H_sh_dn_l: Optional[torch.Tensor] = None,
    sh_n_eff_l: Optional[float] = None,
    gu_cnt_l: Optional[float] = None,
    return_primary_mlp_q: bool = False,
    sra_anchors_opt: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    shared_gate_raw: Optional[torch.Tensor] = None,
) -> Any:
    """
    Single-source per-layer Wave-5 Compact v3 / Apex packing with 3-way pipeline overlap & multi-target deduplication:
      - `dense_pool(1)` encodes `L1..39 HC_*_UP` (`r=8 sp=8`) and any C11 fallbacks on CPU FIRST so they overlap
        100% with main-thread GPU `H-5A` (Dense 40L), `H-5B` (`HC_*_DOWN` Tile-Diag), `H-5D` (`shared.*`), and experts!
      - Routed experts deduplicate unique `(cmode, use_t512)` pairs across ALL targets (`vitoria1,vitoria2b-pure`),
        applying `ADV-1` cold firewall (`n_eff < 16` hoisted before `SwiGLU D_e` & `CS-Ruiz`), `CS(0.50, 0.50)`,
        dimension-invariant `fb_mean <= max_fb_energy`, `Damped Block-8 CD-1` on `gate_up_proj` & `down_proj`,
        and SPD Cholesky `Schur-Hadamard` (`H-5C-Schur` `G_pol=8` on `gate_up_proj` + batched on `down_proj`)!
      - `write_pool(1)` pipelines Layer L's `pack_moe_slab` + `writer.append` behind Layer L+1 GPU!
    """
    tl = time.perf_counter()
    moe_gate_name: Optional[str] = None

    # 1. Submit CPU `dense_pool` jobs (`L1..39 HC_*_UP` & fallbacks) FIRST for maximum overlap with GPU!
    non_moe_jobs: List[Tuple[str, int, Any]] = []
    gpu_dense_queue: List[Tuple[int, torch.Tensor, Tuple[torch.Tensor, int], int]] = []
    gpu_hc_down_queue: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
    for name, act, sub_id in widx["layer_non_moe"][l]:
        if sub_id == SCAR_QW4_SUB_MOE_GATE:
            moe_gate_name = name
            continue
        t = reader.get_tensor(name)
        if act == "RAW_I64":
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_I64)
            non_moe_jobs.append(("RAW", sub_id, (SCAR_QW4_TKIND_RAW_I64, r, c, raw_b)))
        elif act == "RAW_F32":
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_FP32)
            non_moe_jobs.append(("RAW", sub_id, (SCAR_QW4_TKIND_RAW_FP32, r, c, raw_b)))
        elif act == "RAW_F16" or should_promote_raw_f16(sub_id, lm_head_int4=lm_head_int4, hc_int4=hc_int4, layer_idx=l):
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_FP16)
            non_moe_jobs.append(("RAW", sub_id, (SCAR_QW4_TKIND_RAW_FP16, r, c, raw_b)))
        elif act == "SC2D":
            if t.ndim != 2:
                raise ValueError(f"Layer {l} sub={sub_id} SC2D weight '{name}' must be 2D, got shape={tuple(t.shape)}")
            rows, cols = int(t.shape[0]), int(t.shape[1])
            # Wave-5 H-5A: Dense 40L -> GPU CS(0.75, 0.25) INT4_BLK64 LDLQ (fb<=0.50) + OAS + Schur (r=0, sp=0)!
            if sub_id in APEX_DENSE_SC2D_SUBS and (cols % 64) == 0 and dense_full_h is not None and (l, sub_id) in dense_full_h:
                h_item = dense_full_h.pop((l, sub_id))
                cnt_d = int(dense_full_counts.get((l, sub_id), 0)) if dense_full_counts is not None else 0
                if h_item[1] == cols and cnt_d > 0:
                    gpu_dense_queue.append((sub_id, t, h_item, cnt_d))
                    continue
            # Wave-5 H-5B: L0..39 HC_*_DOWN -> GPU batched Tile-Diag FWHT-1024 LDLQ + DiagLS (r=0, sp=0)!
            if sub_id in HC_DOWN_SC2D_SUBS and hc_int4 and scar_sci2d_fwht_wide_width(cols) > 0 and (l, sub_id) in dense_col_rms:
                col_rms_hc = dense_col_rms[(l, sub_id)]
                if col_rms_hc.numel() == cols:
                    gpu_hc_down_queue.append((sub_id, t, col_rms_hc))
                    continue
            tf = t.detach().cpu().to(torch.float32).contiguous()
            imp = dense_col_rms.get((l, sub_id), None)
            if sub_id in HC_UP_SC2D_SUBS:
                role = "hc_up"
            elif sub_id in HC_DOWN_SC2D_SUBS:
                role = "hc_down"
            elif sub_id in APEX_DENSE_SC2D_SUBS:
                role = "dense"
            else:
                role = "lm_head"
            fut = dense_pool.submit(
                codec.encode_qw4_role_sc2d,
                tf, rows, cols, role, imp,
                SCAR_APEX_COL_IMP_ALPHA_F32 if imp is not None else 0.0,
            )
            non_moe_jobs.append(("SC2D", sub_id, (rows, cols, fut)))
        del t

    # 1b. Execute main-thread GPU H-5A (Dense 40L) & H-5B (HC_*_DOWN Tile-Diag) while `dense_pool` runs HC_*_UP!
    while gpu_dense_queue:
        sub_id, t_d, (h_raw_d, c_d), cnt_d = gpu_dense_queue.pop(0)
        rows_d, cols_d = int(t_d.shape[0]), int(t_d.shape[1])
        # Unpack packed triu on CPU (zero GPU `_TRIU_CACHE[(4096, cuda)]` 134 MiB leak!) & validate in 1 fused op!
        h_mat_d = unpack_sym_triu(h_raw_d, c_d) if h_raw_d.ndim == 1 else h_raw_d
        del h_raw_d
        h_ok_d = bool((torch.isfinite(h_mat_d).all() & (torch.diagonal(h_mat_d).to(torch.float64).mean() > 1.0e-30)).item())
        if h_ok_d:
            h_gpu_d = h_mat_d.to(device=device, dtype=torch.float32)
            del h_mat_d
            blob_d, _ = quantize_int4_blk64_ldlq_gpu(
                t_d, h_gpu_d, codec, device,
                damp_frac=0.10, max_fb_energy=max_fb_energy, use_fwht_wide=True, polish_col_scales=True,
                ruiz_gamma=0.75, col_imp_alpha=0.25, n_eff_oas=float(cnt_d), compute_snr=False,
            )
            del h_gpu_d
            non_moe_jobs.append(("SC2D_BLOB", sub_id, (rows_d, cols_d, blob_d)))
        else:
            del h_mat_d
            tf_d = t_d.detach().cpu().to(torch.float32).contiguous()
            imp_d = dense_col_rms.get((l, sub_id), None)
            fut_d = dense_pool.submit(
                codec.encode_qw4_role_sc2d, tf_d, rows_d, cols_d, "dense", imp_d,
                SCAR_APEX_COL_IMP_ALPHA_F32 if imp_d is not None else 0.0,
            )
            non_moe_jobs.append(("SC2D", sub_id, (rows_d, cols_d, fut_d)))
        del t_d

    while gpu_hc_down_queue:
        sub_id, t_hc, col_rms_hc = gpu_hc_down_queue.pop(0)
        rows_hc, cols_hc = int(t_hc.shape[0]), int(t_hc.shape[1])
        # Pass exact variance E[x^2] = col_rms^2 (NOT RMS sqrt!) into Tile-Diag FWHT-1024 LDLQ + DiagLS!
        diag_h_hc = col_rms_hc.to(torch.float64).square()
        blob_hc, _ = quantize_int4_tilediag_ldlq_gpu(
            t_hc, diag_h_hc, codec, device, damp_frac=0.10, ruiz_gamma=0.75, col_imp_alpha=0.25,
        )
        non_moe_jobs.append(("SC2D_BLOB", sub_id, (rows_hc, cols_hc, blob_hc)))
        del t_hc, diag_h_hc

    H_gu_gpu = H_gu_l.to(device=device, dtype=torch.float32)
    h_gu_valid = bool((torch.isfinite(H_gu_gpu).all() & (torch.diagonal(H_gu_gpu).to(torch.float64).mean() > 1.0e-30)).item())

    mref = widx["layer_moe"].get(l, {})
    shared_blobs: Dict[int, Any] = {}
    shared_futs: Dict[int, Future] = {}
    has_shared = 0
    sh_map = mref.get("shared", {})
    if len(sh_map) == 3:
        has_shared = 1
        w_sg = reader.get_tensor(sh_map[SCAR_MOE_PROJ_SHARED_GATE]).to(device=device, dtype=torch.float32)
        w_su = reader.get_tensor(sh_map[SCAR_MOE_PROJ_SHARED_UP]).to(device=device, dtype=torch.float32)
        w_sd = reader.get_tensor(sh_map[SCAR_MOE_PROJ_SHARED_DOWN]).to(device=device, dtype=torch.float32)
        sh_inter = int(w_sg.shape[0])
        w_sgu_cat = torch.cat([w_sg, w_su], dim=0)

        # Wave-5 H-5D: Sovereign full `H_sh_dn` + <16 firewall BEFORE 0.0-ULP `SwiGLU D_e` congruence -> GPU LDLQ+Schur (r=0, sp=0)!
        sh_neff_val = float(sh_n_eff_l) if sh_n_eff_l is not None else 0.0
        h_sh_gpu: Optional[torch.Tensor] = None
        if (not shared_scar_r8) and (sh_neff_val >= 16.0) and H_sh_dn_l is not None and H_sh_dn_l.ndim == 2 and tuple(H_sh_dn_l.shape) == (sh_inter, sh_inter):
            h_sh_cand = H_sh_dn_l.detach().to(device=device, dtype=torch.float32)
            if bool((torch.isfinite(h_sh_cand).all() & (torch.diagonal(h_sh_cand).to(torch.float64).mean() > 1.0e-30)).item()):
                h_sh_gpu = h_sh_cand
            del h_sh_cand
        w_sgu_sm, w_sd_sm, h_sh_sm, _ = swiglu_pow2_smooth_gpu(w_sgu_cat, w_sd, H_dn=h_sh_gpu, h_beta=-0.5)

        if (not shared_scar_r8) and h_sh_sm is not None and (sh_inter % 64) == 0:
            sd_blob, _ = quantize_int4_blk64_ldlq_gpu(
                w_sd_sm.contiguous(), h_sh_sm, codec, device,
                damp_frac=0.10, max_fb_energy=max_fb_energy, use_fwht_wide=True, polish_col_scales=True,
                ruiz_gamma=0.75, col_imp_alpha=0.25, n_eff_oas=sh_neff_val, compute_snr=False,
            )
            shared_blobs[SCAR_MOE_PROJ_SHARED_DOWN] = sd_blob
        else:
            shared_futs[SCAR_MOE_PROJ_SHARED_DOWN] = dense_pool.submit(
                codec.encode_qw4_role_sc2d,
                w_sd_sm.detach().cpu().contiguous(), int(w_sd_sm.shape[0]), int(w_sd_sm.shape[1]),
                "shared_expert", None, 0.0, shared_scar_r8,
            )
        # shared_expert.{gate,up}: GPU CS(0.75, 0.25) INT4_BLK64 LDLQ (fb<=0.50) + Schur (+3.0 dB vs C11 RTN, -80 prep_scar/tok!)
        # Note: `--shared-scar-r8` targets ONLY `shared.down` (+1.67 MiB, exact Wave-4 parity); gate/up always use GPU LDLQ when H_gu is valid!
        for pkind, mat in (
            (SCAR_MOE_PROJ_SHARED_GATE, w_sgu_sm[:sh_inter].contiguous()),
            (SCAR_MOE_PROJ_SHARED_UP, w_sgu_sm[sh_inter:].contiguous()),
        ):
            rr, cc = int(mat.shape[0]), int(mat.shape[1])
            if h_gu_valid and cc == d_model and (cc % 64) == 0:
                sh_blob, _ = quantize_int4_blk64_ldlq_gpu(
                    mat, H_gu_gpu, codec, device,
                    damp_frac=0.10, max_fb_energy=max_fb_energy, use_fwht_wide=True, polish_col_scales=True,
                    ruiz_gamma=0.75, col_imp_alpha=0.25, n_eff_oas=gu_cnt_l, compute_snr=False,
                )
                shared_blobs[pkind] = sh_blob
            else:
                shared_futs[pkind] = dense_pool.submit(
                    codec.encode_qw4_role_sc2d,
                    mat.detach().cpu().contiguous(), rr, cc, "shared_expert", None, 0.0, False,
                )
        del w_sg, w_su, w_sd, w_sgu_cat, w_sgu_sm, w_sd_sm, h_sh_gpu, h_sh_sm

    # 2. Load verbatim lossless RAW_FP16 moe_gate (optionally refined via 1-DOF sovereign SRA for primary target ONLY!)
    moe_gate_payload: Optional[Tuple[int, int, Any]] = None
    moe_gate_raw_gpu: Optional[torch.Tensor] = None
    if moe_gate_name is not None:
        w_gate_raw = reader.get_tensor(moe_gate_name)
        raw_g, rg, cg = _tensor_to_raw_bytes(w_gate_raw, SCAR_QW4_TKIND_RAW_FP16)
        moe_gate_payload = (rg, cg, raw_g)
        if return_primary_mlp_q:
            moe_gate_raw_gpu = w_gate_raw.detach().to(device=device, dtype=torch.float32)
        del w_gate_raw

    # 3. GPU Routed-Expert Quantization (deduplicated across ALL requested targets!)
    if preloaded_experts is not None and num_experts > 0:
        w_gu_all, w_dn_all = preloaded_experts
        if w_gu_all.ndim != 3 or int(w_gu_all.shape[0]) != num_experts or w_dn_all.ndim != 3 or int(w_dn_all.shape[0]) != num_experts:
            raise ValueError(f"Layer {l}: invalid preloaded MoE tensor shapes gu={tuple(w_gu_all.shape)} dn={tuple(w_dn_all.shape)}")
        gu_need_t = (w_gu_all.shape[1] == d_model and w_gu_all.shape[2] != d_model)
        dn_need_t = (w_dn_all.shape[2] == d_model and w_dn_all.shape[1] != d_model)
    elif num_experts > 0 and "3d_gu" in mref and "3d_dn" in mref:
        w_gu_all = reader.get_tensor(mref["3d_gu"])
        w_dn_all = reader.get_tensor(mref["3d_dn"])
        if w_gu_all.ndim != 3 or int(w_gu_all.shape[0]) != num_experts or w_dn_all.ndim != 3 or int(w_dn_all.shape[0]) != num_experts:
            raise ValueError(f"Layer {l}: invalid 3D MoE tensor shapes gu={tuple(w_gu_all.shape)} dn={tuple(w_dn_all.shape)} (expected E={num_experts})")
        gu_need_t = (w_gu_all.shape[1] == d_model and w_gu_all.shape[2] != d_model)
        dn_need_t = (w_dn_all.shape[2] == d_model and w_dn_all.shape[1] != d_model)
    elif num_experts > 0 and len(mref.get("2d_gu", {})) == num_experts and len(mref.get("2d_dn", {})) == num_experts:
        w_gu_all = torch.stack([reader.get_tensor(mref["2d_gu"][e]) for e in range(num_experts)], dim=0)
        w_dn_all = torch.stack([reader.get_tensor(mref["2d_dn"][e]) for e in range(num_experts)], dim=0)
        gu_need_t = dn_need_t = False
    else:
        w_gu_all = w_dn_all = None
        gu_need_t = dn_need_t = False

    # Build exact per-target `(cmode, use_t512)` slot map `[E, 2]` so multi-target sharing is 100% deduplicated!
    target_slot_specs: Dict[str, List[Tuple[Tuple[int, bool], Tuple[int, bool]]]] = {}
    v1_plan_list = vitoria1_layer_plan.tolist() if vitoria1_layer_plan is not None else None
    for tname in target_names:
        if tname == "vitoria1":
            if v1_plan_list is None or len(v1_plan_list) != num_experts:
                raise ValueError(f"Layer {l}: target 'vitoria1' requires vitoria1_layer_plan [{num_experts}, 2]")
            target_slot_specs[tname] = [
                ((int(v1_plan_list[e][0]), bool(scale_tile512)), (int(v1_plan_list[e][1]), bool(scale_tile512)))
                for e in range(num_experts)
            ]
        else:
            sp_t = _target_codec_spec(tname, scale_tile512)
            target_slot_specs[tname] = [(sp_t, sp_t) for _ in range(num_experts)]

    all_gu_specs = sorted({target_slot_specs[tn][e][0] for tn in target_names for e in range(num_experts)})
    all_dn_specs = sorted({target_slot_specs[tn][e][1] for tn in target_names for e in range(num_experts)})
    any_gpu_lat = any(m != SCAR_SCI2D_CODEC_INT4_BLK64 for m, _ in (all_gu_specs + all_dn_specs))
    need_int4_routed = any(m == SCAR_SCI2D_CODEC_INT4_BLK64 for m, _ in (all_gu_specs + all_dn_specs))

    # Deduplicated blob future table keyed by `(eid, proj_kind, cmode, use_t512)`
    packed_blob_futs: Dict[Tuple[int, int, int, bool], Future] = {}
    dn_spec_snr_sig: Dict[Tuple[int, bool], torch.Tensor] = {sp: torch.zeros((), dtype=torch.float64, device=device) for sp in all_dn_specs if sp[0] != SCAR_SCI2D_CODEC_INT4_BLK64}
    dn_spec_wsnr_sig: Dict[Tuple[int, bool], torch.Tensor] = {sp: torch.zeros((), dtype=torch.float64, device=device) for sp in all_dn_specs if sp[0] != SCAR_SCI2D_CODEC_INT4_BLK64}
    dn_spec_snr_noi: Dict[Tuple[int, bool], torch.Tensor] = {sp: torch.zeros((), dtype=torch.float64, device=device) for sp in all_dn_specs if sp[0] != SCAR_SCI2D_CODEC_INT4_BLK64}
    dn_spec_wsnr_noi: Dict[Tuple[int, bool], torch.Tensor] = {sp: torch.zeros((), dtype=torch.float64, device=device) for sp in all_dn_specs if sp[0] != SCAR_SCI2D_CODEC_INT4_BLK64}
    cd1_gu_acc_tot = 0
    cd1_dn_acc_tot = 0
    schur_gu_acc_gpu = torch.zeros((), dtype=torch.int64, device=device)
    schur_dn_acc_gpu = torch.zeros((), dtype=torch.int64, device=device)
    gu_lam_chunks: List[torch.Tensor] = []
    gu_fbm_chunks: List[torch.Tensor] = []
    gu_iso_tot = 0
    dn_lam_chunks: List[torch.Tensor] = []
    dn_fbm_chunks: List[torch.Tensor] = []
    dn_iso_tot = 0
    dn_diag_tot = 0
    primary_t = target_names[0]
    primary_w_gu_q: Optional[torch.Tensor] = None
    primary_w_dn_q: Optional[torch.Tensor] = None
    if return_primary_mlp_q and num_experts > 0 and w_gu_all is not None and w_dn_all is not None:
        primary_w_gu_q = torch.empty((num_experts, 2 * moe_inter, d_model), dtype=torch.bfloat16, device=device)
        primary_w_dn_q = torch.empty((num_experts, d_model, moe_inter), dtype=torch.bfloat16, device=device)

    if w_gu_all is not None and w_dn_all is not None:
        gu_r = int(w_gu_all.shape[2] if gu_need_t else w_gu_all.shape[1])
        gu_c = int(w_gu_all.shape[1] if gu_need_t else w_gu_all.shape[2])
        dn_r = int(w_dn_all.shape[2] if dn_need_t else w_dn_all.shape[1])
        dn_c = int(w_dn_all.shape[1] if dn_need_t else w_dn_all.shape[2])
        fw_gu = scar_sci2d_fwht_wide_width(gu_c)
        fw_dn = scar_sci2d_fwht_wide_width(dn_c)
        rad_gu = build_sc2d_rademacher_signs_gpu(gu_c, fw_gu if fw_gu > 0 else 64, fw_gu > 0, device, codec=codec) if any_gpu_lat else None
        rad_dn = build_sc2d_rademacher_signs_gpu(dn_c, fw_dn if fw_dn > 0 else 64, fw_dn > 0, device, codec=codec) if any_gpu_lat else None

        corr_gu, layer_d_gu = _compute_layer_corr_and_diag(H_gu_gpu)
        h_dn_is_packed = (H_dn_l.ndim == 2)

        # Single authoritative Wave-5 ADV-1 scale: median diagonal of active `n_eff >= 16` experts (`1.0` if all-dead)
        # so ultra-cold `n_eff < 16` experts get `s_med_l * I` (scale-invariant quantization & unbiased H-SNR telemetry!).
        act_l_mask = (n_eff_l >= 16.0).to(device=H_dn_l.device)
        s_med_l = 1.0
        if bool(act_l_mask.any().item()):
            if h_dn_is_packed:
                diag_idx = torch.tensor(
                    [i * (2 * moe_inter - i + 1) // 2 for i in range(moe_inter)],
                    dtype=torch.long, device=H_dn_l.device,
                )
                act_dm = H_dn_l[act_l_mask][:, diag_idx].to(torch.float64).mean(dim=-1)
            else:
                act_dm = torch.diagonal(H_dn_l[act_l_mask], dim1=-2, dim2=-1).to(torch.float64).mean(dim=-1)
            act_dm = act_dm[torch.isfinite(act_dm) & (act_dm > 1.0e-30)]
            if act_dm.numel() > 0:
                s_med_l = float(act_dm.median().item())
        eye_inter_scaled = torch.eye(moe_inter, dtype=torch.float32, device=device).mul_(s_med_l)

        for e0 in range(0, num_experts, expert_batch):
            e1 = min(num_experts, e0 + expert_batch)
            G = e1 - e0
            # Exact set of `(cmode, use_t512)` actually needed by experts `[e0, e1)` across ALL targets!
            batch_gu_specs = sorted({
                target_slot_specs[tn][eid][0] for tn in target_names for eid in range(e0, e1)
                if target_slot_specs[tn][eid][0][0] != SCAR_SCI2D_CODEC_INT4_BLK64
            })
            batch_dn_specs = sorted({
                target_slot_specs[tn][eid][1] for tn in target_names for eid in range(e0, e1)
                if target_slot_specs[tn][eid][1][0] != SCAR_SCI2D_CODEC_INT4_BLK64
            })

            w_gu_b = w_gu_all[e0:e1].to(device=device, dtype=torch.float32)
            w_dn_b = w_dn_all[e0:e1].to(device=device, dtype=torch.float32)
            if gu_need_t:
                w_gu_b = w_gu_b.transpose(1, 2).contiguous()
            if dn_need_t:
                w_dn_b = w_dn_b.transpose(1, 2).contiguous()

            h_dn_raw = H_dn_l[e0:e1].to(device=device, dtype=torch.float32)
            h_dn_b = unpack_sym_triu(h_dn_raw, moe_inter) if h_dn_is_packed else h_dn_raw
            del h_dn_raw

            # Single authoritative Wave-5 ADV-1 Firewall: hoist ultra-cold (`~(n_eff >= 16.0)`) to `s_med_l * I` BEFORE SwiGLU D_e!
            n_eff_b = n_eff_l[e0:e1].to(device=device, dtype=torch.float32)
            ultra_cold_b = ~(n_eff_b >= 16.0)
            h_dn_b = torch.where(ultra_cold_b.view(G, 1, 1), eye_inter_scaled.unsqueeze(0), h_dn_b)

            w_gu_sm, w_dn_sm, h_dn_sm, _ = swiglu_pow2_smooth_gpu(w_gu_b, w_dn_b, h_dn_b, h_beta=-0.5)
            del w_gu_b, w_dn_b, h_dn_b
            assert h_dn_sm is not None

            exp_diags_b = torch.nan_to_num(
                H_gu_exp_diag_l[e0:e1].to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp_min(1.0e-30)
            use_exp_b = n_eff_b >= 32.0
            d_eff_gu = torch.where(use_exp_b.unsqueeze(-1), exp_diags_b, layer_d_gu.unsqueeze(0).expand(G, gu_c))
            imp_gu_b = torch.sqrt(d_eff_gu)
            imp_dn_b = torch.sqrt(torch.diagonal(h_dn_sm, dim1=-2, dim2=-1).clamp_min(0.0))

            if need_int4_routed:
                w_gu_c, w_dn_c = w_gu_sm.cpu(), w_dn_sm.cpu()
                igu_c, idn_c = imp_gu_b.cpu(), imp_dn_b.cpu()
                for g in range(G):
                    eid = e0 + g
                    k_gu = (eid, SCAR_MOE_PROJ_GATE_UP, SCAR_SCI2D_CODEC_INT4_BLK64, False)
                    k_dn = (eid, SCAR_MOE_PROJ_DOWN, SCAR_SCI2D_CODEC_INT4_BLK64, False)
                    if any(target_slot_specs[tn][eid][0] == (SCAR_SCI2D_CODEC_INT4_BLK64, False) for tn in target_names):
                        packed_blob_futs[k_gu] = dense_pool.submit(
                            codec.encode_qw4_role_sc2d, w_gu_c[g], gu_r, gu_c, "expert_int4", igu_c[g], SCAR_APEX_COL_IMP_ALPHA_F32,
                        )
                    if any(target_slot_specs[tn][eid][1] == (SCAR_SCI2D_CODEC_INT4_BLK64, False) for tn in target_names):
                        packed_blob_futs[k_dn] = dense_pool.submit(
                            codec.encode_qw4_role_sc2d, w_dn_c[g], dn_r, dn_c, "expert_int4", idn_c[g], SCAR_APEX_COL_IMP_ALPHA_F32,
                        )

            if batch_gu_specs:
                assert rad_gu is not None
                # Wave-4 proven Cauchy-Schwarz CS(0.50, 0.50) equilibration + GU LDLQ + CD-1 + H-5C-Schur!
                # Runs BEFORE DN rotation/Cholesky (-385 MiB peak VRAM!) and submits pack_pool immediately for overlap!
                ruiz_gu = weighted_bilateral_ruiz_gpu(w_gu_sm, col_imp=imp_gu_b, alpha=SCAR_APEX_COL_IMP_ALPHA_F32, gamma=0.5)
                fw_gu_eff = fw_gu if fw_gu > 0 else 64
                w_gu_rot = fwht_lastdim(ruiz_gu["W_eq"] * rad_gu.view(1, 1, gu_c), fw_gu_eff)
                del ruiz_gu["W_eq"]
                imp_norm = imp_gu_b / imp_gu_b.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                cs_gu_norm = ruiz_gu["col_scale"] / ruiz_gu["col_scale"].abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                sd_cs_gu = imp_norm * cs_gu_norm * rad_gu.view(1, gu_c)
                del imp_norm, cs_gu_norm
                sd_cs_gu = sd_cs_gu / sd_cs_gu.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                h_gu_scaled = corr_gu.unsqueeze(0) * sd_cs_gu.unsqueeze(-1)
                h_gu_scaled.mul_(sd_cs_gu.unsqueeze(-2))
                h_gu_rot = apply_block_fwht_to_hessian(h_gu_scaled, fw_gu_eff)
                del h_gu_scaled, sd_cs_gu

                L_gu, C_gu, ldlq_gu_stats = block8_cholesky_ldlq_factors_batched(
                    h_gu_rot, damp_frac=float(damp_gu_frac), max_fb_energy=max_fb_energy, return_stats=True,
                )
                lam_eff_gu_b = ldlq_gu_stats["lam_eff_vec"]
                gu_lam_chunks.append(lam_eff_gu_b.detach().cpu())
                gu_fbm_chunks.append(ldlq_gu_stats["fb_mean_vec"].detach().cpu())
                gu_iso_tot += int(ldlq_gu_stats["n_iso_fallback"])
                need_gu_cd1 = bool(enable_cd1) and any(cm in CD1_SUPPORTED_CODEC_MODES for cm, _ in batch_gu_specs)
                h_gu_rot_keep = h_gu_rot if need_gu_cd1 else None
                del h_gu_rot

                rm_gu_c = ruiz_gu["row_m_f16"].cpu()
                re_gu_c = ruiz_gu["row_exp2"].cpu()
                schur_gu_floor = max(0.15, float(cd1_damp))
                for sp in batch_gu_specs:
                    cmode, use_t512 = sp
                    sub_g = [
                        g for g in range(G)
                        if any(target_slot_specs[tn][e0 + g][0] == sp for tn in target_names)
                    ]
                    do_gu_cd1 = bool(enable_cd1) and (cmode in CD1_SUPPORTED_CODEC_MODES)
                    n_sub = len(sub_g)
                    if n_sub == G:
                        s_idx_gu: Optional[torch.Tensor] = None
                        w_sub, lg_sub, cg_sub, lam_gu_sub = w_gu_rot, L_gu, C_gu, lam_eff_gu_b
                    else:
                        s_idx_gu = torch.tensor(sub_g, dtype=torch.long, device=device)
                        w_sub, lg_sub, cg_sub, lam_gu_sub = w_gu_rot[s_idx_gu], L_gu[s_idx_gu], C_gu[s_idx_gu], lam_eff_gu_b[s_idx_gu]
                    q_gu = quantize_lattice_ldlq_batched_gpu(
                        w_sub, (lg_sub, cg_sub), cmode, ctx,
                        beam_k=beam_k, use_tile512=use_t512, use_fwht_wide=(fw_gu > 0), return_w_hat=True,
                    )
                    del lg_sub, cg_sub
                    if do_gu_cd1 and h_gu_rot_keep is not None:
                        cd_gu_st = damped_block8_cd1_gpu(
                            w_sub, q_gu["W_hat_rot"], q_gu["codes_u8"], q_gu["e8_shells_u16"], q_gu["scales_f16"],
                            h_gu_rot_keep, cmode, ctx, lam_eff=lam_gu_sub,
                            n_eff_vec=None, cd1_damp=cd1_damp, use_tile512=use_t512, h_group_idx=s_idx_gu,
                            beam_k=beam_k,
                        )
                        cd1_gu_acc_tot += cd_gu_st["n_accepted_octads"]
                    # Wave-5 H-5C-Schur (`G_pol=8`, SPD Cholesky, per-spec `(cm_gu_p, ce_gu_p)`, zero cross-spec overwrite!)
                    cm_gu_p = torch.empty((n_sub, gu_c), dtype=torch.int16, device=device)
                    ce_gu_p = torch.empty((n_sub, gu_c), dtype=torch.int16, device=device)
                    for p0 in range(0, n_sub, 8):
                        p1 = min(n_sub, p0 + 8)
                        g_idx_c = s_idx_gu[p0:p1] if s_idx_gu is not None else slice(p0, p1)
                        wh_eq_c = fwht_lastdim(q_gu["W_hat_rot"][p0:p1], fw_gu_eff) * rad_gu.view(1, 1, gu_c)
                        wh_phys_c = wh_eq_c * ruiz_gu["row_scale"][g_idx_c].unsqueeze(-1) * ruiz_gu["col_scale"][g_idx_c].unsqueeze(-2)
                        imp_c = imp_gu_b[g_idx_c]
                        imp_n = imp_c / imp_c.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                        h_phys_c = corr_gu.unsqueeze(0) * imp_n.unsqueeze(-1)
                        h_phys_c.mul_(imp_n.unsqueeze(-2))
                        lam_c = lam_gu_sub[p0:p1]
                        damp_c = torch.maximum(torch.full_like(lam_c, schur_gu_floor), lam_c)
                        cm_c, ce_c, acc_c, _ = polish_col_scales_schur_hadamard_gpu(
                            ruiz_gu["col_m_f16"][g_idx_c], ruiz_gu["col_exp2"][g_idx_c], h_phys_c,
                            W_phys=w_gu_sm[g_idx_c], W_hat_phys=wh_phys_c,
                            n_eff_vec=None, damp_h=damp_c, ridge=1.0e-2,
                        )
                        cm_gu_p[p0:p1].copy_(cm_c)
                        ce_gu_p[p0:p1].copy_(ce_c)
                        schur_gu_acc_gpu.add_(acc_c.sum())
                        if primary_w_gu_q is not None:
                            cs_post_gu = unscale_2e_f16_gpu(cm_c, ce_c, dtype=torch.float32)
                            rs_post_gu = unscale_2e_f16_gpu(ruiz_gu["row_m_f16"][g_idx_c], ruiz_gu["row_exp2"][g_idx_c], dtype=torch.float32)
                            wh_post_gu = (wh_eq_c * rs_post_gu.unsqueeze(-1) * cs_post_gu.unsqueeze(-2)).to(torch.bfloat16)
                            for loc_i in range(p1 - p0):
                                eid_i = e0 + sub_g[p0 + loc_i]
                                if target_slot_specs[primary_t][eid_i][0] == sp:
                                    primary_w_gu_q[eid_i].copy_(wh_post_gu[loc_i])
                            del cs_post_gu, rs_post_gu, wh_post_gu
                        del wh_eq_c, wh_phys_c, imp_c, imp_n, h_phys_c, lam_c, damp_c, cm_c, ce_c, acc_c
                    # Submit GU CPU packing immediately to overlap with DN GPU quantization!
                    c_gu = q_gu["codes_u8"].cpu()
                    s_gu = q_gu["scales_f16"].cpu()
                    sh_gu = q_gu["e8_shells_u16"].cpu() if q_gu["e8_shells_u16"] is not None else None
                    cmp_gu = cm_gu_p.cpu()
                    cep_gu = ce_gu_p.cpu()
                    sf_gu = scar_sci2d_build_subflags(gu_c, cmode, use_tile512=use_t512, use_fwht_wide=(fw_gu > 0))
                    for pos, g in enumerate(sub_g):
                        packed_blob_futs[(e0 + g, SCAR_MOE_PROJ_GATE_UP, cmode, use_t512)] = pack_pool.submit(
                            codec.pack_precomputed_sc2d,
                            gu_r, gu_c, cmode, sf_gu,
                            rm_gu_c[g], re_gu_c[g], cmp_gu[pos], cep_gu[pos],
                            c_gu[pos], s_gu[pos], sh_gu[pos] if sh_gu is not None else None,
                        )
                    del q_gu, w_sub, lam_gu_sub, s_idx_gu, cm_gu_p, ce_gu_p
                del L_gu, C_gu, w_gu_rot, h_gu_rot_keep, ruiz_gu, rm_gu_c, re_gu_c
            del w_gu_sm, imp_gu_b

            if batch_dn_specs:
                assert rad_dn is not None
                ruiz_dn = weighted_bilateral_ruiz_gpu(w_dn_sm, col_imp=imp_dn_b, alpha=SCAR_APEX_COL_IMP_ALPHA_F32, gamma=0.5)
                del imp_dn_b
                fw_dn_eff = fw_dn if fw_dn > 0 else 64
                w_dn_rot = fwht_lastdim(ruiz_dn["W_eq"] * rad_dn.view(1, 1, dn_c), fw_dn_eff)
                del ruiz_dn["W_eq"]
                h_dn_scale = torch.diagonal(h_dn_sm, dim1=-2, dim2=-1).to(torch.float64).mean(dim=-1).clamp_min(1.0e-30)
                cs_dn = ruiz_dn["col_scale"] * rad_dn.view(1, dn_c)
                cs_dn = cs_dn / cs_dn.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                h_dn_norm = (h_dn_sm.to(torch.float64) / h_dn_scale.view(G, 1, 1)).to(torch.float32)
                h_dn_norm.mul_(cs_dn.unsqueeze(-1)).mul_(cs_dn.unsqueeze(-2))
                h_dn_rot = apply_block_fwht_to_hessian(h_dn_norm, fw_dn_eff)
                del h_dn_norm, h_dn_scale, cs_dn

                # Wave-4 Spectral OAS shrinkage + cold diagonal (16 <= n_eff < 64) + NaN-safe ADV-1 (`ultra_cold_b -> 1e6`)!
                oas_dn_b = compute_oas_damp_gpu(h_dn_rot, n_eff_b, damp_floor=float(damp_frac), c_kurt=1.5)
                diag_only_b = (n_eff_b >= 16.0) & (n_eff_b < 64.0)
                damp_dn_vec = torch.where(ultra_cold_b, 1.0e6, oas_dn_b)
                L_dn, C_dn, ldlq_dn_stats = block8_cholesky_ldlq_factors_batched(
                    h_dn_rot, damp_frac=damp_dn_vec, max_fb_energy=max_fb_energy,
                    diag_only_mask=diag_only_b, return_stats=True,
                )
                lam_eff_dn_b = ldlq_dn_stats["lam_eff_vec"]
                dn_lam_chunks.append(lam_eff_dn_b.detach().cpu())
                dn_fbm_chunks.append(ldlq_dn_stats["fb_mean_vec"].detach().cpu())
                dn_iso_tot += int(ldlq_dn_stats["n_iso_fallback"])
                dn_diag_tot += int(ldlq_dn_stats["n_diag_only"])

                rm_dn_c = ruiz_dn["row_m_f16"].cpu()
                re_dn_c = ruiz_dn["row_exp2"].cpu()
                for sp in batch_dn_specs:
                    cmode, use_t512 = sp
                    sub_g = [
                        g for g in range(G)
                        if any(target_slot_specs[tn][e0 + g][1] == sp for tn in target_names)
                    ]
                    if len(sub_g) == G:
                        s_idx: Optional[torch.Tensor] = None
                        wd_rot_s, ld_s, cd_s, hd_rot_s = w_dn_rot, L_dn, C_dn, h_dn_rot
                        lam_s, neff_s = lam_eff_dn_b, n_eff_b
                        wd_sm_s, hd_sm_s = w_dn_sm, h_dn_sm
                        rs_s, cs_s = ruiz_dn["row_scale"], ruiz_dn["col_scale"]
                        rm_s, re_s = ruiz_dn["row_m_f16"], ruiz_dn["row_exp2"]
                        cm_s, ce_s = ruiz_dn["col_m_f16"], ruiz_dn["col_exp2"]
                    else:
                        s_idx = torch.tensor(sub_g, dtype=torch.long, device=device)
                        wd_rot_s, ld_s, cd_s, hd_rot_s = w_dn_rot[s_idx], L_dn[s_idx], C_dn[s_idx], h_dn_rot[s_idx]
                        lam_s, neff_s = lam_eff_dn_b[s_idx], n_eff_b[s_idx]
                        wd_sm_s, hd_sm_s = w_dn_sm[s_idx], h_dn_sm[s_idx]
                        rs_s, cs_s = ruiz_dn["row_scale"][s_idx], ruiz_dn["col_scale"][s_idx]
                        rm_s, re_s = ruiz_dn["row_m_f16"][s_idx], ruiz_dn["row_exp2"][s_idx]
                        cm_s, ce_s = ruiz_dn["col_m_f16"][s_idx], ruiz_dn["col_exp2"][s_idx]

                    q_dn = quantize_lattice_ldlq_batched_gpu(
                        wd_rot_s, (ld_s, cd_s), cmode, ctx,
                        beam_k=beam_k, use_tile512=use_t512, use_fwht_wide=(fw_dn > 0), return_w_hat=True,
                    )
                    if enable_cd1 and cmode in CD1_SUPPORTED_CODEC_MODES:
                        cd1_damp_dn_eff = max(float(cd1_damp), 0.20) if cmode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8 else float(cd1_damp)
                        cd_st = damped_block8_cd1_gpu(
                            wd_rot_s, q_dn["W_hat_rot"], q_dn["codes_u8"], q_dn["e8_shells_u16"], q_dn["scales_f16"],
                            hd_rot_s, cmode, ctx, lam_eff=lam_s,
                            n_eff_vec=neff_s, cd1_damp=cd1_damp_dn_eff, use_tile512=use_t512,
                            beam_k=beam_k,
                        )
                        cd1_dn_acc_tot += cd_st["n_accepted_octads"]

                    wh_eq_dn = fwht_lastdim(q_dn["W_hat_rot"], fw_dn_eff) * rad_dn.view(1, 1, dn_c)
                    wh_phys_dn = wh_eq_dn * rs_s.unsqueeze(-1) * cs_s.unsqueeze(-2)
                    cm_dn_p, ce_dn_p, acc_sh, _ = polish_col_scales_schur_hadamard_gpu(
                        cm_s, ce_s, hd_sm_s,
                        W_phys=wd_sm_s, W_hat_phys=wh_phys_dn,
                        n_eff_vec=neff_s, damp_h=lam_s, ridge=1.0e-2,
                    )
                    schur_dn_acc_gpu.add_(acc_sh.sum())

                    # Unbiased per-spec post-polish physical H-SNR & W-SNR telemetry strictly on `sub_g`!
                    w_sub64 = wd_sm_s.to(torch.float64)
                    h_sub64 = hd_sm_s.to(torch.float64)
                    dn_spec_snr_sig[sp].add_((torch.bmm(w_sub64, h_sub64) * w_sub64).sum())
                    dn_spec_wsnr_sig[sp].add_((w_sub64 * w_sub64).sum())
                    cs_post = unscale_2e_f16_gpu(cm_dn_p, ce_dn_p, dtype=torch.float64)
                    rs_post = unscale_2e_f16_gpu(rm_s, re_s, dtype=torch.float64)
                    wh_post64 = wh_eq_dn.to(torch.float64) * rs_post.unsqueeze(-1) * cs_post.unsqueeze(-2)
                    e_phys64 = w_sub64 - wh_post64
                    dn_spec_snr_noi[sp].add_((torch.bmm(e_phys64, h_sub64) * e_phys64).sum())
                    dn_spec_wsnr_noi[sp].add_((e_phys64 * e_phys64).sum())
                    if primary_w_dn_q is not None:
                        wh_post_dn_bf16 = wh_post64.to(torch.bfloat16)
                        for loc_i, g_val in enumerate(sub_g):
                            eid_i = e0 + g_val
                            if target_slot_specs[primary_t][eid_i][1] == sp:
                                primary_w_dn_q[eid_i].copy_(wh_post_dn_bf16[loc_i])
                        del wh_post_dn_bf16
                    del wh_eq_dn, wh_phys_dn, w_sub64, h_sub64, cs_post, rs_post, wh_post64, e_phys64

                    c_dn = q_dn["codes_u8"].cpu()
                    s_dn = q_dn["scales_f16"].cpu()
                    sh_dn = q_dn["e8_shells_u16"].cpu() if q_dn["e8_shells_u16"] is not None else None
                    cmp_dn = cm_dn_p.cpu()
                    cep_dn = ce_dn_p.cpu()
                    sf_dn = scar_sci2d_build_subflags(dn_c, cmode, use_tile512=use_t512, use_fwht_wide=(fw_dn > 0))
                    for pos, g in enumerate(sub_g):
                        packed_blob_futs[(e0 + g, SCAR_MOE_PROJ_DOWN, cmode, use_t512)] = pack_pool.submit(
                            codec.pack_precomputed_sc2d,
                            dn_r, dn_c, cmode, sf_dn,
                            rm_dn_c[g], re_dn_c[g], cmp_dn[pos], cep_dn[pos],
                            c_dn[pos], s_dn[pos], sh_dn[pos] if sh_dn is not None else None,
                        )
                    del q_dn, cm_dn_p, ce_dn_p
                    del wd_rot_s, ld_s, cd_s, hd_rot_s, lam_s, neff_s, wd_sm_s, hd_sm_s
                    del rs_s, cs_s, rm_s, re_s, cm_s, ce_s, s_idx
                del L_dn, C_dn, w_dn_rot, h_dn_rot, ruiz_dn, rm_dn_c, re_dn_c
            else:
                del imp_dn_b
            del w_dn_sm, h_dn_sm

        del w_gu_all, w_dn_all, corr_gu, layer_d_gu, eye_inter_scaled
    del H_gu_gpu

    schur_gu_acc_tot, schur_dn_acc_tot = torch.stack((schur_gu_acc_gpu, schur_dn_acc_gpu)).cpu().tolist()
    ldlq_gu_str = _fmt_ldlq_diag(gu_lam_chunks, gu_fbm_chunks, gu_iso_tot)
    ldlq_dn_str = _fmt_ldlq_diag(dn_lam_chunks, dn_fbm_chunks, dn_iso_tot, diag_cnt=dn_diag_tot)
    if gu_iso_tot > 0:
        print(f"  [Stage 1] WARNING L{l:02d}: {gu_iso_tot}/{num_experts} H_gu experts fell back to isotropic L=I!")
    snr_parts = []
    for sp, nt in dn_spec_snr_noi.items():
        sig_val = float(dn_spec_snr_sig[sp].item())
        wsig_val = float(dn_spec_wsnr_sig[sp].item())
        nv = float(nt.item())
        wnv = float(dn_spec_wsnr_noi[sp].item())
        if sig_val > 0.0 and wsig_val > 0.0:
            snr_parts.append(
                f"M{sp[0]}{'T' if sp[1] else ''}=H:{10.0 * math.log10(sig_val / max(nv, 1e-30)):.2f}dB/"
                f"W:{10.0 * math.log10(wsig_val / max(wnv, 1e-30)):.2f}dB"
            )
    snr_str = " | ".join(snr_parts) if snr_parts else "int4"

    # 3b. Wave FQ-1: Reconstruct primary shared_expert + run 1-DOF Sovereign Router Alignment (SRA, Tsallis-1.5 ONLY!)
    #     SRA applies strictly to `target_names[0]` (`MOE_GATE`); secondary targets always write verbatim `moe_gate_payload`!
    shared_q_primary: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None
    moe_gate_payload_primary: Optional[Tuple[int, int, Any]] = moe_gate_payload
    w_gate_eff_primary: Optional[torch.Tensor] = moe_gate_raw_gpu
    sra_info: Optional[Dict[str, Any]] = None
    if return_primary_mlp_q and primary_w_gu_q is not None and primary_w_dn_q is not None:
        # Handle any INT4_BLK64 routed primary slots (e.g. `--codecs int4 --fresq`) so buffers are never uninitialized!
        for eid_i in range(num_experts):
            sp_gu_p, sp_dn_p = target_slot_specs[primary_t][eid_i]
            if sp_gu_p[0] == SCAR_SCI2D_CODEC_INT4_BLK64:
                b_gu_p = packed_blob_futs[(eid_i, SCAR_MOE_PROJ_GATE_UP, sp_gu_p[0], sp_gu_p[1])].result()
                arr_gu, r_gu, c_gu = codec.decode_sc2d(b_gu_p)
                primary_w_gu_q[eid_i].copy_(torch.frombuffer(arr_gu, dtype=torch.float32).reshape(r_gu, c_gu).to(device=device, dtype=torch.bfloat16))
            if sp_dn_p[0] == SCAR_SCI2D_CODEC_INT4_BLK64:
                b_dn_p = packed_blob_futs[(eid_i, SCAR_MOE_PROJ_DOWN, sp_dn_p[0], sp_dn_p[1])].result()
                arr_dn, r_dn, c_dn = codec.decode_sc2d(b_dn_p)
                primary_w_dn_q[eid_i].copy_(torch.frombuffer(arr_dn, dtype=torch.float32).reshape(r_dn, c_dn).to(device=device, dtype=torch.bfloat16))
        if has_shared:
            sh_dec: Dict[int, torch.Tensor] = {}
            for pk in (SCAR_MOE_PROJ_SHARED_GATE, SCAR_MOE_PROJ_SHARED_UP, SCAR_MOE_PROJ_SHARED_DOWN):
                b_sh = shared_blobs[pk] if pk in shared_blobs else shared_futs[pk].result()
                shared_blobs[pk] = b_sh
                arr_sh, r_sh, c_sh = codec.decode_sc2d(b_sh)
                sh_dec[pk] = torch.frombuffer(arr_sh, dtype=torch.float32).reshape(r_sh, c_sh).to(device=device, dtype=torch.bfloat16)
            w_sgg_q = shared_gate_raw.detach().to(device=device, dtype=torch.float32) if shared_gate_raw is not None else None
            shared_q_primary = (
                sh_dec[SCAR_MOE_PROJ_SHARED_GATE],
                sh_dec[SCAR_MOE_PROJ_SHARED_UP],
                sh_dec[SCAR_MOE_PROJ_SHARED_DOWN],
                w_sgg_q,
            )
        if sra_anchors_opt is not None and moe_gate_raw_gpu is not None:
            x_sra_tr, y_sra_tr, x_sra_va, y_sra_va = sra_anchors_opt
            w_gate_sra, sra_info = solve_router_alpha_sra_gpu(
                x_sra_tr, y_sra_tr, x_sra_va, y_sra_va,
                moe_gate_raw_gpu, primary_w_gu_q, primary_w_dn_q, moe_top_k,
                shared_weights_opt=shared_q_primary,
            )
            w_gate_eff_primary = w_gate_sra
            if sra_info.get("accepted", False):
                raw_gp, rgp, cgp = _tensor_to_raw_bytes(w_gate_sra, SCAR_QW4_TKIND_RAW_FP16)
                moe_gate_payload_primary = (rgp, cgp, raw_gp)

    sra_str = ""
    if sra_info is not None:
        if sra_info.get("accepted", False):
            sra_str = f" | SRA({primary_t})=alpha:{sra_info['alpha_star']:.2f}"
        else:
            sra_str = f" | SRA=1.00({sra_info.get('reason', 'base')})"

    # 4. Pipeline Layer L's slab sealing + POSIX disk append onto `write_pool(1)` (overlaps with Layer L+1 GPU!)
    if prev_write_fut is not None:
        prev_write_fut.result()

    def _finalize_and_write_layer() -> None:
        for jkind, sub_id, payload in non_moe_jobs:
            if jkind == "RAW":
                tkind, r, c, raw_b = payload
                for w in writers.values():
                    w.append(l, sub_id, tkind, r, c, raw_b)
            elif jkind == "SC2D_BLOB":
                rows, cols, blob = payload
                for w in writers.values():
                    w.append(l, sub_id, SCAR_QW4_TKIND_SC2D_BLOB, rows, cols, blob, verify_inner=False)
            else:
                rows, cols, fut = payload
                blob = fut.result()
                for w in writers.values():
                    w.append(l, sub_id, SCAR_QW4_TKIND_SC2D_BLOB, rows, cols, blob, verify_inner=False)

        if moe_gate_payload is not None:
            rg, cg, raw_g = moe_gate_payload
            for tname, w in writers.items():
                if tname == primary_t and moe_gate_payload_primary is not None:
                    rgp, cgp, raw_gp = moe_gate_payload_primary
                    w.append(l, SCAR_QW4_SUB_MOE_GATE, SCAR_QW4_TKIND_RAW_FP16, rgp, cgp, raw_gp)
                else:
                    w.append(l, SCAR_QW4_SUB_MOE_GATE, SCAR_QW4_TKIND_RAW_FP16, rg, cg, raw_g)

        if packed_blob_futs:
            resolved_blobs = {k: fut.result() for k, fut in packed_blob_futs.items()}
            shared_entries: List[Tuple[int, int, Any]] = []
            if has_shared:
                for pk in (SCAR_MOE_PROJ_SHARED_GATE, SCAR_MOE_PROJ_SHARED_UP, SCAR_MOE_PROJ_SHARED_DOWN):
                    b_sh = shared_blobs[pk] if pk in shared_blobs else shared_futs[pk].result()
                    shared_entries.append((num_experts, pk, b_sh))
            for tname in target_names:
                # Strict canonical contiguous order: (eid, GATE_UP), (eid, DOWN) for eid=0..E-1, then shared!
                all_entries: List[Tuple[int, int, Any]] = []
                for eid in range(num_experts):
                    sp_gu, sp_dn = target_slot_specs[tname][eid]
                    all_entries.append((eid, SCAR_MOE_PROJ_GATE_UP, resolved_blobs[(eid, SCAR_MOE_PROJ_GATE_UP, sp_gu[0], sp_gu[1])]))
                    all_entries.append((eid, SCAR_MOE_PROJ_DOWN, resolved_blobs[(eid, SCAR_MOE_PROJ_DOWN, sp_dn[0], sp_dn[1])]))
                all_entries.extend(shared_entries)
                slab = codec.pack_moe_slab(num_experts, has_shared, moe_top_k, all_entries, d_model=d_model, verify_inner=False)
                writers[tname].append(
                    l, SCAR_QW4_SUB_MOE_SLAB, SCAR_QW4_TKIND_LAYER_MOE_SLAB,
                    num_experts, len(all_entries), slab, aux0=has_shared, verify_inner=False,
                )
        print(
            f"  [Stage 1] Layer {l:2d}/{num_layers - 1} sealed in {time.perf_counter() - tl:.1f}s | "
            f"gu[{ldlq_gu_str}] dn[{ldlq_dn_str}] | down: {snr_str} | "
            f"CD1=gu:{cd1_gu_acc_tot}/dn:{cd1_dn_acc_tot} Schur=gu:{int(schur_gu_acc_tot)}/dn:{int(schur_dn_acc_tot)}{sra_str}"
        )

    wf = write_pool.submit(_finalize_and_write_layer)
    if return_primary_mlp_q:
        mlp_q_bundle = (
            (w_gate_eff_primary, primary_w_gu_q, primary_w_dn_q, shared_q_primary, sra_info)
            if (w_gate_eff_primary is not None and primary_w_gu_q is not None and primary_w_dn_q is not None)
            else None
        )
        return wf, mlp_q_bundle
    return wf


def _validate_and_dedup_codecs(codec_names: Sequence[str]) -> List[str]:
    out: List[str] = []
    for c in codec_names:
        if c not in STAGE1_ALLOWED_TARGETS:
            raise ValueError(f"Unsupported Stage-1 target '{c}'; allowed={sorted(STAGE1_ALLOWED_TARGETS)}")
        if c not in out:
            out.append(c)
    if not out:
        raise ValueError("At least one valid Stage-1 target must be specified in --codecs")
    return out


def _open_apex_writers(
    codec: ScarCodecLib,
    out_dir: str,
    codec_names: Sequence[str],
    qw4_flags: int,
    d_model: int,
    num_layers: int,
    vocab_size: int,
    num_experts: int,
    moe_top_k: int,
    preset: str = "compact-v3",
) -> Tuple[Dict[str, str], Dict[str, Qw4StreamWriterCtx]]:
    validated = _validate_and_dedup_codecs(codec_names)
    os.makedirs(out_dir, exist_ok=True)
    max_desc = max(4096, num_layers * 32 + 64)
    out_paths: Dict[str, str] = {}
    writers: Dict[str, Qw4StreamWriterCtx] = {}
    pfx = "qwen4_35b_compact_v3" if preset == "compact-v3" else "qwen4_35b_apex"
    try:
        for cname in validated:
            fname = (
                "qwen4_35b_compact_v3_vitoria1.qw4.scar" if cname == "vitoria1"
                else "qwen4_35b_compact_v3_vitoria2b_pure.qw4.scar" if cname == "vitoria2b-pure"
                else f"{pfx}_triple_e8.qw4.scar" if cname == "triple-e8"
                else f"{pfx}_race4_e8_init.qw4.scar" if cname == "race4-e8"
                else f"{pfx}_{cname.replace('-', '_')}.qw4.scar"
            )
            p = os.path.join(out_dir, fname)
            out_paths[cname] = p
            writers[cname] = Qw4StreamWriterCtx(
                codec, p, qw4_flags, d_model, num_layers, vocab_size, num_experts, moe_top_k, max_descriptors=max_desc
            )
    except BaseException:
        for w in writers.values():
            w.abort()
        raise
    return out_paths, writers


# =============================================================================
# 4. Mode A (`full`): 1-SINGLE-PASS Async Double-Buffered Pipeline (A100 80GB / G4 96GB!)
# =============================================================================

@torch.no_grad()
def run_stage1_full_mode(
    codec: ScarCodecLib,
    model_id: str,
    out_dir: str,
    cache_dir: str,
    codec_names: Sequence[str],
    calib_tokens: int,
    seq_len: int,
    batch_size: int,
    expert_batch: int,
    beam_k: int,
    damp_frac: float,
    damp_gu_frac: float,
    hf_dataset: str,
    anchor_tokens_per_layer: int = 4096,
    max_fb_energy: float = 0.50,
    lm_head_int4: bool = True,
    hc_int4: bool = True,
    scale_tile512: bool = True,
    shared_scar_r8: bool = False,
    rwf_target_wired_gib: float = 8.50,
    enable_cd1: bool = True,
    cd1_damp: float = 0.15,
    damp_lm: float = 0.10,
    preset: str = "compact-v3",
) -> Dict[str, str]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if codec.runtime_v1_enabled():
        raise RuntimeError("Sovereign Qw4 PoC requires SCAR_ENABLE_V1=0 (libscar_qw4 was built with V1=1)!")
    if not torch.cuda.is_available():
        raise RuntimeError("--mode full requires a CUDA GPU (use --mode streaming on CPU-only hosts).")
    t0 = time.perf_counter()
    gpu_dev = torch.device("cuda:0")
    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Stage 1/full] Loading {model_id} | {torch.cuda.get_device_name(0)} ({vram_total_gb:.1f} GiB VRAM)")

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    dims = _extract_qwen4_dims(cfg)
    num_layers = dims["num_layers"]
    d_model = dims["d_model"]
    vocab_size = dims["vocab_size"]
    num_experts = dims["num_experts"]
    moe_top_k = dims["moe_top_k"]
    moe_inter = dims["moe_inter"]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dm = build_surgical_device_map(dims)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=dm, trust_remote_code=True,
    )
    model.eval()
    snap_dir = resolve_local_snapshot_dir(model_id)
    reader = _SafetensorsReader(snap_dir)
    widx = _index_safetensors_weights(reader, num_layers, num_experts, tie_word_embeddings=dims["tie_word_embeddings"])
    purge_hf_xet_cache(tag="Stage 1/full")
    _check_disk_space(
        out_dir, codec_names, dims, lm_head_int4, hc_int4, scale_tile512, shared_scar_r8, rwf_target_wired_gib,
        tag="Stage 1/full",
    )

    for l in range(num_layers):
        pl = _submod(model.model.layers[l], "ple")
        if pl is not None:
            install_ple_cpu_bridge(pl, gpu_dev)
            print(f"[Stage 1/full] Layer {l} PLE CPU bridge active (accelerate hooks stripped; ngram_embedding stays in host RAM)")
    gc.collect()
    torch.cuda.empty_cache()

    free_b, total_b = torch.cuda.mem_get_info(gpu_dev)
    vram_free_gb = free_b / (1024 ** 3)
    vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f"[Stage 1/full] Loaded in {time.perf_counter() - t0:.1f}s | "
        f"VRAM alloc={vram_alloc_gb:.2f} GiB | real free={vram_free_gb:.2f}/{total_b / (1024 ** 3):.1f} GiB"
    )

    batches, n_tr_batches = build_calibration_batches(tok, calib_tokens, seq_len, batch_size, hf_dataset=hf_dataset)
    n_batches = len(batches)
    n_va_batches = max(0, n_batches - n_tr_batches)
    tr_anc_cap, va_anc_cap, tr_anc_per_b, va_anc_per_b = _compute_anchor_budget(
        anchor_tokens_per_layer, n_tr_batches, n_va_batches
    )
    print(
        f"[Stage 1/full] Calibration: {n_tr_batches} train + {n_va_batches} val batches x [{batch_size}, {seq_len}] = "
        f"{n_batches * batch_size * seq_len:,} tok (disjoint anchors={tr_anc_cap}tr/{va_anc_cap}va per layer)"
    )

    triu_len = (moe_inter * (moe_inter + 1)) // 2
    H_dn_triu_cpu = torch.zeros((num_layers, num_experts, triu_len), dtype=torch.float32)
    H_gu_cpu = torch.zeros((num_layers, d_model, d_model), dtype=torch.float32)
    H_gu_exp_diag_cpu = torch.zeros((num_layers, num_experts, d_model), dtype=torch.float32)
    gu_layer_cnt = torch.zeros((num_layers,), dtype=torch.int64)
    exp_w2sum = torch.zeros((num_layers, num_experts), dtype=torch.float64)
    exp_w4sum = torch.zeros((num_layers, num_experts), dtype=torch.float64)
    H_lm_gpu = torch.zeros((d_model, d_model), dtype=torch.float32, device=gpu_dev) if lm_head_int4 else None
    lm_tok_cnt = 0

    dense_diag_h: Dict[Tuple[int, int], torch.Tensor] = {}
    dense_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    dense_full_h: Dict[Tuple[int, int], torch.Tensor] = {}
    dense_full_counts: Dict[Tuple[int, int], int] = defaultdict(int)

    anchor_x: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    anchor_y: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    anchor_cnts: List[int] = [0] * num_layers
    val_start_idx: List[int] = [0] * num_layers
    pending_anchors_gpu: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
    train_flag: List[bool] = [True]

    # Exact Wave-5 H-5A/H-5D VRAM reservation BEFORE sizing `n_resident` (zero OOM on A100-80GB / G4-96GB!)
    extra_h_bytes = 0
    sh_inter_by_layer: Dict[int, int] = {}
    for l in range(num_layers):
        layer_chk = model.model.layers[l]
        la_c = _submod(layer_chk, "linear_attn")
        if la_c is not None:
            for mod_c in (_submod(la_c, "in_proj_qkv"), _submod(la_c, "out_proj")):
                if mod_c is not None and hasattr(mod_c, "weight"):
                    cc_w = int(mod_c.weight.shape[1])
                    extra_h_bytes += cc_w * cc_w * 4
        sa_c = _submod(layer_chk, "self_attn")
        if sa_c is not None:
            for mod_c in (_submod(sa_c, "q_proj"), _submod(sa_c, "o_proj")):
                if mod_c is not None and hasattr(mod_c, "weight"):
                    cc_w = int(mod_c.weight.shape[1])
                    extra_h_bytes += cc_w * cc_w * 4
        pl_c = _submod(layer_chk, "ple")
        if pl_c is not None:
            kp_c = _submod(pl_c, "key_proj")
            if kp_c is not None and hasattr(kp_c, "weight"):
                cc_w = int(kp_c.weight.shape[1])
                extra_h_bytes += cc_w * cc_w * 4
        mlp_c = _submod(layer_chk, "mlp")
        se_c = _submod(mlp_c, "shared_expert") if mlp_c is not None else None
        if se_c is not None and hasattr(se_c, "down_proj") and hasattr(se_c.down_proj, "weight"):
            shi = int(se_c.down_proj.weight.shape[1])
            sh_inter_by_layer[l] = shi
            extra_h_bytes += shi * shi * 4
    extra_h_gb = float(extra_h_bytes) / float(1024 ** 3)

    hdn_gb = (num_experts * moe_inter * moe_inter * 4) / (1024 ** 3)
    hgu_all_gb = (num_layers * (d_model * d_model + num_experts * d_model) * 4) / (1024 ** 3)
    scratch_gb = hdn_gb * 2.1
    n_resident = max(0, min(num_layers, int((vram_free_gb - 6.0 - hgu_all_gb - extra_h_gb - scratch_gb) // max(hdn_gb, 1e-6))))
    use_scratch = n_resident < num_layers
    print(
        f"[Stage 1/full] 1-PASS Calibration Plan: {n_resident}/{num_layers} H_dn GPU-resident "
        f"({n_resident * hdn_gb:.2f} GiB) + {num_layers - n_resident} overflow via async pinned triu | "
        f"Wave-5 H_dense+H_sh_dn reserved={extra_h_gb:.2f} GiB"
    )

    h_gu_gpu = {l: torch.zeros((d_model, d_model), dtype=torch.float32, device=gpu_dev) for l in range(num_layers)}
    h_gu_diag_gpu = {l: torch.zeros((num_experts, d_model), dtype=torch.float32, device=gpu_dev) for l in range(num_layers)}
    exp_w2_gpu = {l: torch.zeros((num_experts,), dtype=torch.float64, device=gpu_dev) for l in range(num_layers)}
    exp_w4_gpu = {l: torch.zeros((num_experts,), dtype=torch.float64, device=gpu_dev) for l in range(num_layers)}
    h_sh_dn_gpu = {l: torch.zeros((shi, shi), dtype=torch.float32, device=gpu_dev) for l, shi in sh_inter_by_layer.items()}
    sh_w2_gpu = {l: torch.zeros((), dtype=torch.float64, device=gpu_dev) for l in sh_inter_by_layer}
    sh_w4_gpu = {l: torch.zeros((), dtype=torch.float64, device=gpu_dev) for l in sh_inter_by_layer}
    h_dn_resident = {l: torch.zeros((num_experts, moe_inter, moe_inter), dtype=torch.float32, device=gpu_dev) for l in range(n_resident)}
    h_dn_scratch = torch.zeros((num_experts, moe_inter, moe_inter), dtype=torch.float32, device=gpu_dev) if use_scratch else None

    copy_stream = torch.cuda.Stream(device=gpu_dev) if use_scratch else None
    pinned_slots = [torch.empty((num_experts, triu_len), dtype=torch.float32, pin_memory=True) for _ in range(2)] if use_scratch else []
    slot_futs: List[Optional[Future]] = [None, None]
    slot_idx = [0]

    gu_w_cache: Dict[int, torch.Tensor] = {}
    sh_w_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}
    hooks: List[Any] = []

    with ThreadPoolExecutor(max_workers=1) as triu_cpu_pool:
        for l in range(num_layers):
            layer = model.model.layers[l]
            hooks.extend(_register_layer_calib_hooks(
                layer, l, dense_diag_h, dense_counts, dense_full_h, dense_full_counts, train_flag=train_flag
            ))
            mlp = _submod(layer, "mlp")
            if mlp is not None:
                gu_w_cache[l] = _extract_expert_gate_up_weight(mlp.experts, num_experts, d_model)
                sh_w_l = _extract_shared_expert_weights(mlp)
                if sh_w_l is not None and l in h_sh_dn_gpu:
                    sh_w_cache[l] = sh_w_l

                def make_mlp_hk(lid: int, mmod: Any):
                    def _hk(_m: Any, ins: Tuple[Any, ...], out_v: Any) -> None:
                        x_raw = ins[0].detach().reshape(-1, d_model)
                        yf = (out_v[0] if isinstance(out_v, tuple) else out_v).detach().reshape(-1, d_model)
                        is_tr = train_flag[0]
                        is_res = lid < n_resident
                        if is_tr:
                            if is_res:
                                hdn_buf = h_dn_resident[lid]
                            else:
                                assert h_dn_scratch is not None
                                h_dn_scratch.zero_()
                                hdn_buf = h_dn_scratch
                        else:
                            hdn_buf = h_dn_resident[0] if n_resident > 0 else h_dn_scratch
                        assert hdn_buf is not None
                        cap_cur = tr_anc_cap if is_tr else anchor_tokens_per_layer
                        per_b = tr_anc_per_b if is_tr else va_anc_per_b
                        nt, added = _accumulate_layer_mlp_hessians_gpu(
                            x_raw, yf, mmod.gate.weight, gu_w_cache[lid],
                            moe_top_k, moe_inter,
                            h_gu_gpu[lid], h_gu_diag_gpu[lid], hdn_buf, exp_w2_gpu[lid], exp_w4_gpu[lid],
                            pending_anchors_gpu, lid, anchor_cnts[lid],
                            per_b, cap_cur, accum_hessian=is_tr,
                            shared_weights_opt=sh_w_cache.get(lid),
                            h_sh_dn_gpu=h_sh_dn_gpu.get(lid),
                            sh_w2_gpu=sh_w2_gpu.get(lid),
                            sh_w4_gpu=sh_w4_gpu.get(lid),
                        )
                        anchor_cnts[lid] += added
                        if is_tr and not is_res:
                            assert copy_stream is not None
                            si = slot_idx[0]
                            slot_idx[0] = 1 - si
                            if slot_futs[si] is not None:
                                slot_futs[si].result()
                                slot_futs[si] = None
                            packed_gpu = pack_sym_triu(hdn_buf)
                            packed_gpu.record_stream(copy_stream)
                            ev_ready = torch.cuda.Event()
                            ev_ready.record()
                            with torch.cuda.stream(copy_stream):
                                copy_stream.wait_event(ev_ready)
                                pinned_slots[si].copy_(packed_gpu, non_blocking=True)
                                ev_copied = torch.cuda.Event()
                                ev_copied.record(copy_stream)
                            @torch.no_grad()
                            def _bg_add(target_lid: int, s_i: int, ev_c: torch.cuda.Event, _keep_gpu: torch.Tensor) -> None:
                                ev_c.synchronize()
                                H_dn_triu_cpu[target_lid].add_(pinned_slots[s_i])
                            slot_futs[si] = triu_cpu_pool.submit(_bg_add, lid, si, ev_copied, packed_gpu)
                        gu_layer_cnt[lid] += nt
                    return _hk

                hooks.append(mlp.register_forward_hook(make_mlp_hk(l, mlp)))

        tp0 = time.perf_counter()
        for bi, ids_cpu in enumerate(batches):
            if bi == n_tr_batches:
                train_flag[0] = False
                for l in range(num_layers):
                    val_start_idx[l] = anchor_cnts[l]
            ids = ids_cpu.to(gpu_dev, non_blocking=True)
            out = model.model(input_ids=ids, use_cache=False)
            if train_flag[0] and H_lm_gpu is not None:
                h_last = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
                h_f = torch.nan_to_num(h_last.detach().reshape(-1, d_model).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                H_lm_gpu.addmm_(h_f.T, h_f)
                lm_tok_cnt += int(h_f.shape[0])
                del h_last, h_f
            _flush_pending_anchors_to_cpu(pending_anchors_gpu, anchor_x, anchor_y)
            del out, ids
            if (bi + 1) % 8 == 0 or (bi + 1) == n_batches:
                tok_done = (bi + 1) * batch_size * seq_len
                print(
                    f"  [full 1-pass] batch {bi + 1:3d}/{n_batches} ({'TR' if train_flag[0] else 'VA'}) | "
                    f"{tok_done:,} tok | {tok_done / max(time.perf_counter() - tp0, 1e-3):.0f} tok/s"
                )
        if n_va_batches == 0:
            for l in range(num_layers):
                val_start_idx[l] = anchor_cnts[l]

        for sf in slot_futs:
            if sf is not None:
                sf.result()

    for hk in hooks:
        hk.remove()
    H_sh_dn_cpu: Dict[int, torch.Tensor] = {}
    sh_n_eff_cpu: Dict[int, float] = {}
    for l in range(num_layers):
        if l < n_resident:
            H_dn_triu_cpu[l].copy_(pack_sym_triu(h_dn_resident[l]).cpu())
        H_gu_cpu[l].copy_(h_gu_gpu[l].cpu())
        H_gu_exp_diag_cpu[l].copy_(h_gu_diag_gpu[l].cpu())
        exp_w2sum[l].copy_(exp_w2_gpu[l].cpu())
        exp_w4sum[l].copy_(exp_w4_gpu[l].cpu())
        if l in h_sh_dn_gpu:
            H_sh_dn_cpu[l], sh_n_eff_cpu[l] = _normalize_shared_down_h(
                h_sh_dn_gpu[l], sh_w2_gpu[l], sh_w4_gpu[l], to_cpu=True
            )
    del h_dn_resident, h_dn_scratch, pinned_slots, h_gu_gpu, h_gu_diag_gpu, exp_w2_gpu, exp_w4_gpu, gu_w_cache
    del h_sh_dn_gpu, sh_w2_gpu, sh_w4_gpu, sh_w_cache
    if H_lm_gpu is not None and lm_tok_cnt > 0:
        H_lm_gpu.div_(float(lm_tok_cnt))

    dense_col_rms = _diag_sums_to_rms(dense_diag_h, dense_counts)
    dense_full_h_cpu = _finalize_full_h(dense_full_h, dense_full_counts, to_cpu=True)
    del dense_diag_h, dense_full_h

    # Compute 40-layer 3-tier RWF plan BEFORE unloading `model` (reuses GPU-resident down_proj -> avoids 21.5 GiB disk re-read!)
    vitoria1_plan: Optional[torch.Tensor] = None
    if "vitoria1" in codec_names:
        rwf_scores = torch.zeros((num_layers, num_experts), dtype=torch.float64)
        for l in range(num_layers):
            w_dn_s: Optional[torch.Tensor] = None
            mlp_l = _submod(model.model.layers[l], "mlp")
            ex_l = _submod(mlp_l, "experts") if mlp_l is not None else None
            w_dn_p = _submod(ex_l, "down_proj") if ex_l is not None else None
            if (
                isinstance(w_dn_p, (torch.nn.Parameter, torch.Tensor))
                and w_dn_p.ndim == 3 and int(w_dn_p.shape[0]) == num_experts
            ):
                w_dn_s = w_dn_p.detach()
            else:
                mref_l = widx["layer_moe"].get(l, {})
                if "3d_dn" in mref_l:
                    w_dn_s = reader.get_tensor(mref_l["3d_dn"])
                elif len(mref_l.get("2d_dn", {})) == num_experts:
                    w_dn_s = torch.stack([reader.get_tensor(mref_l["2d_dn"][e]) for e in range(num_experts)], dim=0)
            rwf_scores[l] = _compute_layer_rwf_scores_gpu(
                H_gu_cpu[l], H_dn_triu_cpu[l], w_dn_s, exp_w2sum[l], d_model, moe_inter, gpu_dev
            )
            del w_dn_s
        bb_wired = _estimate_backbone_wired_bytes(dims, lm_head_int4, hc_int4, shared_scar_r8)
        vitoria1_plan = compute_slot_rwf_plan(
            rwf_scores, d_model=d_model, moe_inter=moe_inter,
            target_wired_gib=rwf_target_wired_gib, backbone_wired_bytes=bb_wired, use_tile512=scale_tile512,
            border_boost=1.25,
        )
        m7_c = int((vitoria1_plan == SCAR_SCI2D_CODEC_E8H_12B).sum().item())
        m9_c = int((vitoria1_plan == SCAR_SCI2D_CODEC_E8H_14B_PURE).sum().item())
        m6_c = int((vitoria1_plan == SCAR_SCI2D_CODEC_JOINT_RACE4_E8).sum().item())
        print(
            f"[Stage 1/full] Vitória #1 3-Tier RWF Plan (target={rwf_target_wired_gib:.2f} GiB wired, "
            f"backbone={bb_wired / (1024 ** 3):.3f} GiB): M7={m7_c} | M9={m9_c} | M6={m6_c} slots"
        )

    del model, tok, batches
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 1/full] Teacher UNLOADED in {time.perf_counter() - t0:.1f}s | VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GiB")

    anchors_x_cat = [torch.cat(v, dim=0) if v else torch.empty(0, d_model, dtype=torch.float16) for v in anchor_x]
    anchors_y_cat = [torch.cat(v, dim=0) if v else torch.empty(0, d_model, dtype=torch.float16) for v in anchor_y]
    _save_distill_cache(cache_dir, dims, anchors_x_cat, anchors_y_cat, val_start_idx=val_start_idx)

    # Phase 1B Packing (shared GPU lattice ctx + 3-way pipeline overlap + deduplicated multi-target slabs!)
    ctx = build_lattice_gpu_ctx(codec, gpu_dev)
    out_paths, writers = _open_apex_writers(
        codec, out_dir, codec_names, widx["qw4_flags"], d_model, num_layers, vocab_size, num_experts, moe_top_k,
        preset=preset,
    )
    pack_workers = _default_pack_workers()
    try:
        with ThreadPoolExecutor(max_workers=1) as dense_pool, \
             ThreadPoolExecutor(max_workers=pack_workers) as pack_pool, \
             ThreadPoolExecutor(max_workers=1) as write_pool:
            print(f"[Stage 1/full] Writing {len(widx['root_items'])} root tensors (lm_head_int4={lm_head_int4}, hc_int4={hc_int4})...")
            _write_root_tensors(
                reader, widx, writers, codec=codec, lm_head_int4=lm_head_int4, hc_int4=hc_int4,
                H_lm_gpu=H_lm_gpu, device=gpu_dev, damp_lm=damp_lm, max_fb_energy=0.0,
                lm_n_eff=(float(lm_tok_cnt) if lm_tok_cnt > 0 else None),
            )
            del H_lm_gpu

            prev_wf: Optional[Future] = None
            for l in range(num_layers):
                gu_cnt_val = float(gu_layer_cnt[l].item())
                H_gu_l, H_gd_l, H_dn_triu_l, n_eff_l = _normalize_layer_hessians(
                    H_gu_cpu[l], H_gu_exp_diag_cpu[l], H_dn_triu_cpu[l],
                    gu_cnt_val, exp_w2sum[l], exp_w4sum[l],
                )
                prev_wf = _pack_single_layer_apex(
                    l, num_layers, d_model, num_experts, moe_top_k, moe_inter,
                    codec, reader, widx, writers, codec_names, ctx,
                    dense_col_rms, H_gu_l, H_gd_l, H_dn_triu_l, n_eff_l,
                    expert_batch, beam_k, damp_frac, damp_gu_frac, dense_pool, pack_pool, write_pool, prev_wf, gpu_dev,
                    max_fb_energy=max_fb_energy, lm_head_int4=lm_head_int4, hc_int4=hc_int4,
                    scale_tile512=scale_tile512, shared_scar_r8=shared_scar_r8,
                    enable_cd1=enable_cd1, cd1_damp=cd1_damp,
                    vitoria1_layer_plan=(vitoria1_plan[l] if vitoria1_plan is not None else None),
                    dense_full_h=dense_full_h_cpu, dense_full_counts=dense_full_counts,
                    H_sh_dn_l=H_sh_dn_cpu.pop(l, None), sh_n_eff_l=sh_n_eff_cpu.get(l), gu_cnt_l=gu_cnt_val,
                )
                del H_gu_l, H_gd_l, H_dn_triu_l, n_eff_l
            if prev_wf is not None:
                prev_wf.result()
        for w in writers.values():
            w.commit()
    except BaseException:
        for w in writers.values():
            w.abort()
        raise

    _verify_qw4_outputs(codec, out_paths, "Stage 1/full")
    print(f"[Stage 1/full] COMPLETE in {(time.perf_counter() - t0) / 60.0:.2f} min!")
    return out_paths


# =============================================================================
# 5. Mode B (`streaming`): Zero-OOM 1-Layer-at-a-Time Pipeline (A100 40GB High-RAM!)
# =============================================================================

def _resolve_safetensors_key(reader: _SafetensorsReader, full_key: str) -> str:
    """Resolve weight keys across standard, `model.`, and `model.language_model.` prefixes (incl. lm_head!)."""
    if full_key in reader.weight_map:
        return full_key
    if full_key.startswith("model."):
        alt = full_key.replace("model.", "model.language_model.", 1)
        if alt in reader.weight_map:
            return alt
    else:
        for pfx in ("model.", "model.language_model."):
            cand = pfx + full_key
            if cand in reader.weight_map:
                return cand
    return ""


def _find_sharded_weight_keys(reader: _SafetensorsReader, full_key: str) -> List[str]:
    """Locate `...ngram_embedding.shard_0.weight .. shard_N.weight` shards in exact numeric order."""
    if not full_key.endswith(".weight"):
        return []
    stem = full_key[:-len(".weight")]
    candidates = [stem, stem.replace("model.", "model.language_model.", 1)]
    for cand in candidates:
        pfx = cand + ".shard_"
        matched: List[Tuple[int, str]] = []
        for k in reader.weight_map.keys():
            if k.startswith(pfx) and k.endswith(".weight"):
                idx_s = k[len(pfx):-len(".weight")]
                if idx_s.isdigit():
                    matched.append((int(idx_s), k))
        if matched:
            matched.sort(key=lambda x: x[0])
            return [k for _, k in matched]
    return []


@torch.no_grad()
def _load_submodule_from_safetensors(
    mod: torch.nn.Module,
    prefix: str,
    reader: _SafetensorsReader,
    device: torch.device,
    dtype: torch.dtype,
    cpu_subprefixes: Tuple[str, ...] = (),
    text_cfg: Optional[Any] = None,
    layer_idx: Optional[int] = None,
) -> None:
    """Materialize a meta-device submodule directly from safetensors (in-place sharded PLE, fail-closed)."""
    for name, param in list(mod.named_parameters()):
        full_key = f"{prefix}.{name}"
        resolved = _resolve_safetensors_key(reader, full_key)
        use_cpu = any(name.startswith(cp) for cp in cpu_subprefixes)
        target_dev = torch.device("cpu") if use_cpu else device

        t: Optional[torch.Tensor] = None
        if resolved:
            raw_t = reader.get_tensor(resolved)
            if raw_t.dtype in (torch.float16, torch.bfloat16) or (raw_t.dtype == torch.float32 and raw_t.ndim >= 2):
                t = raw_t.to(device=target_dev, dtype=dtype)
            else:
                t = raw_t.to(device=target_dev)
            del raw_t
        else:
            shard_keys = _find_sharded_weight_keys(reader, full_key)
            if shard_keys:
                t = torch.empty(param.shape, dtype=dtype, device=target_dev)
                row_off = 0
                for sk in shard_keys:
                    sh = reader.get_tensor(sk)
                    nrows = int(sh.shape[0])
                    t[row_off:row_off + nrows].copy_(sh.to(dtype=dtype))
                    row_off += nrows
                    del sh
                    reader.clear_handles()
                if row_off != int(param.shape[0]):
                    raise RuntimeError(f"Sharded param {full_key} row count mismatch: loaded {row_off} vs expected {param.shape[0]}")

        if t is None:
            if param.is_meta:
                raise RuntimeError(f"Missing required safetensors weight for meta parameter '{full_key}' (fail-closed!)")
            continue

        parts = name.split(".")
        parent = mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], torch.nn.Parameter(t, requires_grad=False))

    # Lightweight leaf-only non-persistent buffer reconstruction (NEVER instantiates full DecoderLayer/PLE/experts!)
    for name, buf in list(mod.named_buffers()):
        full_key = f"{prefix}.{name}"
        resolved = _resolve_safetensors_key(reader, full_key)
        use_cpu = any(name.startswith(cp) for cp in cpu_subprefixes)
        target_dev = torch.device("cpu") if use_cpu else device
        parts = name.split(".")
        parent = mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        is_pers = parts[-1] not in getattr(parent, "_non_persistent_buffers_set", ())
        if resolved:
            t = reader.get_tensor(resolved).to(device=target_dev)
            parent.register_buffer(parts[-1], t, persistent=is_pers)
        elif buf.is_meta:
            parent_is_heavy = (
                any(
                    sn in ("ple_embedding", "experts")
                    or sn.endswith(".ple_embedding")
                    or sn.endswith(".experts")
                    for sn, _ in parent.named_modules()
                )
                or sum(int(p.numel()) for p in parent.parameters()) > 64_000_000
                or any(heavy in name for heavy in ("ple_embedding", "experts"))
            )
            if not is_pers and text_cfg is not None and not parent_is_heavy:
                rebuilt_buf = None
                p_cls = type(parent)
                for ctor_call in (
                    (lambda: p_cls(config=text_cfg, layer_idx=layer_idx)) if layer_idx is not None else None,
                    (lambda: p_cls(text_cfg, layer_idx)) if layer_idx is not None else None,
                    (lambda: p_cls(config=text_cfg)),
                    (lambda: p_cls(text_cfg)),
                ):
                    if ctor_call is None:
                        continue
                    try:
                        tmp_sub = ctor_call()
                        cand = tmp_sub._buffers.get(parts[-1])
                        if cand is not None and not cand.is_meta:
                            rebuilt_buf = cand.detach().to(device=target_dev)
                        del tmp_sub
                        if rebuilt_buf is not None:
                            break
                    except Exception:
                        continue
                if rebuilt_buf is not None:
                    parent.register_buffer(parts[-1], rebuilt_buf, persistent=False)
                    continue
            raise RuntimeError(f"Missing required safetensors buffer for meta buffer '{full_key}' (fail-closed!)")

    for name, p in mod.named_parameters():
        if p.is_meta:
            raise RuntimeError(f"Parameter '{prefix}.{name}' remained on meta device after load!")
    for name, b in mod.named_buffers():
        if b.is_meta:
            raise RuntimeError(f"Buffer '{prefix}.{name}' remained on meta device after load!")


@torch.no_grad()
def _unload_submodule_to_meta(mod: torch.nn.Module) -> None:
    """Release all VRAM & CPU RAM of a materialized submodule back to 0-byte meta tensors (preserving persistent flags!)."""
    for name, p in list(mod.named_parameters()):
        parts = name.split(".")
        parent = mod
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        setattr(parent, parts[-1], torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False))
    for name, b in list(mod.named_buffers()):
        parts = name.split(".")
        parent = mod
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        is_pers = parts[-1] not in getattr(parent, "_non_persistent_buffers_set", ())
        parent.register_buffer(parts[-1], torch.empty(b.shape, dtype=b.dtype, device="meta"), persistent=is_pers)


class _SpyStop(Exception):
    pass


@torch.no_grad()
def run_stage1_streaming_mode(
    codec: ScarCodecLib,
    model_id: str,
    out_dir: str,
    cache_dir: str,
    codec_names: Sequence[str],
    calib_tokens: int,
    seq_len: int,
    batch_size: int,
    expert_batch: int,
    beam_k: int,
    damp_frac: float,
    damp_gu_frac: float,
    hf_dataset: str,
    anchor_tokens_per_layer: int = 4096,
    max_fb_energy: float = 0.50,
    lm_head_int4: bool = True,
    hc_int4: bool = True,
    scale_tile512: bool = True,
    shared_scar_r8: bool = False,
    rwf_target_wired_gib: float = 8.50,
    enable_cd1: bool = True,
    cd1_damp: float = 0.15,
    damp_lm: float = 0.10,
    preset: str = "compact-v3",
    fresq: bool = True,
) -> Dict[str, str]:
    """
    Zero-OOM 1-Layer-at-a-Time Streaming Pipeline for A100 40 GB & 80 GB / G4 96 GB:
      - Bug B3 exact running `remaining_routed_bytes` RWF ledger with `border_boost=1.25`.
      - When `fresq=True` (Compact v3.1 default): On-Policy closed-loop student propagation
        (Pass 1 collects student Hessians + on-policy HF teacher MLP anchors -> packs layer + 1-DOF sovereign
        `Tsallis-1.5` SRA on `target_names[0]` -> Pass 2 swaps ONLY `layer_m.mlp.forward` with quantized
        sovereign MLP to advance `captured_h` -> unloads `layer_m`), plus Layer-39 `final_head_tsallis15.pt`!
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if codec.runtime_v1_enabled():
        raise RuntimeError("Sovereign Qw4 PoC requires SCAR_ENABLE_V1=0 (libscar_qw4 was built with V1=1)!")
    t0 = time.perf_counter()
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    # Under FreSQ + 131K tokens, 4-stream HC `captured_h` is ~2.0 GiB: keep on CPU BF16 when VRAM < 48 GiB (A100-40GB)!
    keep_h_on_gpu = torch.cuda.is_available() and (vram_gib >= 48.0 if fresq else vram_gib >= 16.0)

    print(f"[Stage 1/streaming] Resolving text-only snapshot for {model_id} (fresq={fresq}) ...")
    snap_dir = download_text_snapshot_dir(model_id)
    cfg = AutoConfig.from_pretrained(snap_dir, trust_remote_code=True)
    dims = _extract_qwen4_dims(cfg)
    text_cfg = dims["text_cfg"]
    num_layers = dims["num_layers"]
    d_model = dims["d_model"]
    vocab_size = dims["vocab_size"]
    num_experts = dims["num_experts"]
    moe_top_k = dims["moe_top_k"]
    moe_inter = dims["moe_inter"]

    _check_disk_space(
        out_dir, codec_names, dims, lm_head_int4, hc_int4, scale_tile512, shared_scar_r8, rwf_target_wired_gib,
        tag="Stage 1/streaming",
    )

    tok = AutoTokenizer.from_pretrained(snap_dir, trust_remote_code=True)
    batches, n_tr_batches = build_calibration_batches(tok, calib_tokens, seq_len, batch_size, hf_dataset=hf_dataset)
    n_batches = len(batches)
    n_va_batches = max(0, n_batches - n_tr_batches)
    tr_anc_cap, va_anc_cap, tr_anc_per_b, va_anc_per_b = _compute_anchor_budget(
        anchor_tokens_per_layer, n_tr_batches, n_va_batches
    )
    print(
        f"[Stage 1/streaming] Calibration: {n_tr_batches} train + {n_va_batches} val batches x [{batch_size}, {seq_len}] = "
        f"{n_batches * batch_size * seq_len:,} tok (disjoint anchors={tr_anc_cap}tr/{va_anc_cap}va per layer, fresq={fresq})"
    )

    reader = _SafetensorsReader(snap_dir)
    widx = _index_safetensors_weights(reader, num_layers, num_experts, tie_word_embeddings=dims["tie_word_embeddings"])
    ctx = build_lattice_gpu_ctx(codec, gpu_dev)
    bb_wired = _estimate_backbone_wired_bytes(dims, lm_head_int4, hc_int4, shared_scar_r8)
    remaining_routed_bytes = max(0, int(math.floor(float(rwf_target_wired_gib) * float(1024 ** 3))) - int(bb_wired))
    total_rwf_used_bytes = 0

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text_cfg, trust_remote_code=True)
    model.eval()

    _load_submodule_from_safetensors(model.model.embed_tokens, "model.embed_tokens", reader, gpu_dev, torch.bfloat16)
    rot_mod = _submod(model.model, "rotary_emb")
    if rot_mod is not None:
        rot_cls = type(rot_mod)
        try:
            model.model.rotary_emb = rot_cls(config=text_cfg, device=gpu_dev)
        except TypeError:
            model.model.rotary_emb = rot_cls(config=text_cfg).to(gpu_dev)

    ple_layers_actual = [l for l in range(num_layers) if _submod(model.model.layers[l], "ple") is not None]
    ple_probe = ple_layers_actual[0] if ple_layers_actual else None
    last_ple_layer = ple_layers_actual[-1] if ple_layers_actual else -1
    qsa_probe = next(
        (l for l in range(num_layers) if _submod(model.model.layers[l], "self_attn") is not None and l != ple_probe),
        next((l for l in range(num_layers) if _submod(model.model.layers[l], "self_attn") is not None), None),
    )
    lin_probe = next((l for l in range(num_layers) if _submod(model.model.layers[l], "linear_attn") is not None and l != ple_probe), 0)
    stop_layer = max([p for p in (0, lin_probe, ple_probe, qsa_probe) if p is not None])

    h_store_dev = gpu_dev if keep_h_on_gpu else torch.device("cpu")
    captured_h: List[torch.Tensor] = []
    kw_linear: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    kw_ple: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    kw_qsa: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    def _strip_hidden(args_in: Tuple[Any, ...], kwargs_in: Dict[str, Any], target_dev: torch.device) -> Tuple[torch.Tensor, Tuple[Any, ...], Dict[str, Any]]:
        if len(args_in) > 0 and isinstance(args_in[0], torch.Tensor):
            h = args_in[0].detach().to(target_dev)
            rest_a = _move_tree(args_in[1:], target_dev)
            rest_k = {k: _move_tree(v, target_dev) for k, v in kwargs_in.items() if k != "hidden_states"}
        else:
            h = kwargs_in["hidden_states"].detach().to(target_dev)
            rest_a = _move_tree(args_in, target_dev)
            rest_k = {k: _move_tree(v, target_dev) for k, v in kwargs_in.items() if k != "hidden_states"}
        return h, rest_a, rest_k

    orig_layer_forwards = {}
    for l_p in range(stop_layer + 1):
        layer_m = model.model.layers[l_p]
        orig_layer_forwards[l_p] = layer_m.forward

        def make_spy(lid: int):
            def _spy(*args: Any, **kwargs: Any) -> Any:
                need_rec = (
                    lid == 0
                    or (lid == lin_probe and len(kw_linear) < 1)
                    or (ple_probe is not None and lid == ple_probe)
                    or (qsa_probe is not None and lid == qsa_probe and len(kw_qsa) < 1)
                )
                if need_rec:
                    is_ple_only = (ple_probe is not None and lid == ple_probe and lid != 0)
                    tdev = torch.device("cpu") if is_ple_only else h_store_dev
                    h_c, ra, rk = _strip_hidden(args, kwargs, tdev)
                    if lid == 0:
                        captured_h.append(h_c)
                    if lid == lin_probe and len(kw_linear) < 1:
                        kw_linear.append((_move_tree(ra, h_store_dev), _move_tree(rk, h_store_dev)) if is_ple_only else (ra, rk))
                    if ple_probe is not None and lid == ple_probe:
                        kw_ple.append((ra, rk) if is_ple_only else (_move_tree(ra, torch.device("cpu")), _move_tree(rk, torch.device("cpu"))))
                    if qsa_probe is not None and lid == qsa_probe and len(kw_qsa) < 1:
                        kw_qsa.append((_move_tree(ra, h_store_dev), _move_tree(rk, h_store_dev)) if is_ple_only else (ra, rk))
                if lid == stop_layer:
                    raise _SpyStop()
                return args[0] if len(args) > 0 else kwargs["hidden_states"]
            return _spy

        layer_m.forward = make_spy(l_p)

    for ids_cpu in batches:
        try:
            model.model(input_ids=ids_cpu.to(gpu_dev), use_cache=False)
        except _SpyStop:
            pass

    for l_p, orig_fn in orig_layer_forwards.items():
        model.model.layers[l_p].forward = orig_fn
    _unload_submodule_to_meta(model.model.embed_tokens)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[Stage 1/streaming] Captured {len(captured_h)} exact batches on {h_store_dev} "
        f"(shape={tuple(captured_h[0].shape)}, size={sum(x.numel()*x.element_size() for x in captured_h)/(1024**2):.1f} MiB)"
    )

    out_paths, writers = _open_apex_writers(
        codec, out_dir, codec_names, widx["qw4_flags"], d_model, num_layers, vocab_size, num_experts, moe_top_k,
        preset=preset,
    )
    anchor_x_all: List[torch.Tensor] = []
    anchor_y_all: List[torch.Tensor] = []
    val_start_idx: List[int] = [0] * num_layers
    pack_workers = _default_pack_workers()

    try:
        with ThreadPoolExecutor(max_workers=1) as dense_pool, \
             ThreadPoolExecutor(max_workers=pack_workers) as pack_pool, \
             ThreadPoolExecutor(max_workers=1) as write_pool:
            print(f"[Stage 1/streaming] Writing root tensors (skip_lm_head={lm_head_int4}, hc_int4={hc_int4})...")
            _write_root_tensors(
                reader, widx, writers, codec=codec, lm_head_int4=lm_head_int4, hc_int4=hc_int4,
                skip_lm_head=lm_head_int4,
            )

            prev_wf: Optional[Future] = None
            for l in range(num_layers):
                layer_m = model.model.layers[l]
                is_ple = _submod(layer_m, "ple") is not None
                is_qsa = _submod(layer_m, "self_attn") is not None
                cpu_subs = ("ple.ple_embedding",) if is_ple else ()

                _load_submodule_from_safetensors(
                    layer_m, f"model.layers.{l}", reader, gpu_dev, torch.bfloat16,
                    cpu_subprefixes=cpu_subs, text_cfg=text_cfg, layer_idx=l,
                )
                if is_ple:
                    install_ple_cpu_bridge(layer_m.ple, gpu_dev)

                dense_diag_h: Dict[Tuple[int, int], torch.Tensor] = {}
                dense_counts: Dict[Tuple[int, int], int] = defaultdict(int)
                dense_full_h: Dict[Tuple[int, int], torch.Tensor] = {}
                dense_full_counts: Dict[Tuple[int, int], int] = defaultdict(int)
                h_gu_gpu = torch.zeros((d_model, d_model), dtype=torch.float32, device=gpu_dev)
                h_gu_diag_gpu = torch.zeros((num_experts, d_model), dtype=torch.float32, device=gpu_dev)
                h_dn_gpu = torch.zeros((num_experts, moe_inter, moe_inter), dtype=torch.float32, device=gpu_dev)
                exp_w2_gpu = torch.zeros((num_experts,), dtype=torch.float64, device=gpu_dev)
                exp_w4_gpu = torch.zeros((num_experts,), dtype=torch.float64, device=gpu_dev)
                gu_tok_total = 0
                anc_x_l: List[List[torch.Tensor]] = [[]]
                anc_y_l: List[List[torch.Tensor]] = [[]]
                anc_cnt_l = [0]
                pending_l: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
                train_flag_l: List[bool] = [True]

                hooks = _register_layer_calib_hooks(
                    layer_m, l, dense_diag_h, dense_counts, dense_full_h, dense_full_counts, train_flag=train_flag_l
                )
                mlp = _submod(layer_m, "mlp")
                w_gu_mod: Optional[torch.Tensor] = None
                sh_w_mod: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None
                h_sh_dn_l_gpu: Optional[torch.Tensor] = None
                sh_w2_l_gpu: Optional[torch.Tensor] = None
                sh_w4_l_gpu: Optional[torch.Tensor] = None
                mlp_ret_meta: List[int] = [0, 1]  # [is_tuple (0/1), tuple_arity]
                sh_gate_w_cpu: Optional[torch.Tensor] = None
                if mlp is not None:
                    w_gu_mod = _extract_expert_gate_up_weight(mlp.experts, num_experts, d_model)
                    sh_w_mod = _extract_shared_expert_weights(mlp)
                    if sh_w_mod is not None:
                        shi_l = int(sh_w_mod[0].shape[0])
                        h_sh_dn_l_gpu = torch.zeros((shi_l, shi_l), dtype=torch.float32, device=gpu_dev)
                        sh_w2_l_gpu = torch.zeros((), dtype=torch.float64, device=gpu_dev)
                        sh_w4_l_gpu = torch.zeros((), dtype=torch.float64, device=gpu_dev)
                        if sh_w_mod[2] is not None:
                            sh_gate_w_cpu = sh_w_mod[2].detach().cpu().clone()

                    def _mlp_hk(_m: Any, ins: Tuple[Any, ...], out_v: Any) -> None:
                        nonlocal gu_tok_total
                        assert w_gu_mod is not None
                        if isinstance(out_v, tuple):
                            mlp_ret_meta[0] = 1
                            mlp_ret_meta[1] = len(out_v)
                            yf = out_v[0].detach().reshape(-1, d_model)
                        else:
                            yf = out_v.detach().reshape(-1, d_model)
                        x_raw = ins[0].detach().reshape(-1, d_model)
                        is_tr = train_flag_l[0]
                        nt, added = _accumulate_layer_mlp_hessians_gpu(
                            x_raw, yf, mlp.gate.weight, w_gu_mod,
                            moe_top_k, moe_inter,
                            h_gu_gpu, h_gu_diag_gpu, h_dn_gpu, exp_w2_gpu, exp_w4_gpu,
                            pending_l, 0, anc_cnt_l[0],
                            tr_anc_per_b if is_tr else va_anc_per_b,
                            tr_anc_cap if is_tr else anchor_tokens_per_layer,
                            accum_hessian=is_tr,
                            shared_weights_opt=sh_w_mod,
                            h_sh_dn_gpu=h_sh_dn_l_gpu,
                            sh_w2_gpu=sh_w2_l_gpu,
                            sh_w4_gpu=sh_w4_l_gpu,
                        )
                        gu_tok_total += nt
                        anc_cnt_l[0] += added

                    hooks.append(mlp.register_forward_hook(_mlp_hk))

                kw_src = kw_ple if (is_ple and kw_ple) else (kw_qsa if (is_qsa and kw_qsa) else kw_linear)
                kw_on_cpu = is_ple or (not keep_h_on_gpu)

                def _run_layer_batches(update_h: bool, is_pass1: bool = False) -> None:
                    for bi in range(len(captured_h)):
                        if is_pass1 and bi == n_tr_batches:
                            train_flag_l[0] = False
                            val_start_idx[l] = anc_cnt_l[0]
                        # Guarantee a fresh copy when !update_h (FreSQ Pass 1 on A100-80GB, A100-40GB, AND CPU-only!)
                        h_gpu = captured_h[bi].to(gpu_dev, copy=(not update_h))
                        ra, rk = kw_src[bi] if len(kw_src) == len(captured_h) else kw_src[0]
                        ra_g = _move_tree(ra, gpu_dev) if kw_on_cpu else ra
                        rk_g = _move_tree(rk, gpu_dev) if kw_on_cpu else rk
                        out_l = layer_m(h_gpu, *ra_g, **rk_g)
                        h_next = out_l[0] if isinstance(out_l, tuple) else out_l
                        if update_h:
                            captured_h[bi] = h_next.detach() if keep_h_on_gpu else h_next.detach().cpu()
                        if is_pass1:
                            _flush_pending_anchors_to_cpu(pending_l, anc_x_l, anc_y_l)
                        del out_l, h_next

                def _release_layer_m() -> None:
                    _unload_submodule_to_meta(layer_m)
                    if l == last_ple_layer and kw_ple:
                        kw_ple.clear()
                    if is_ple:
                        gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # Pass 1: Collect exact student Hessians + on-policy BF16 teacher MLP anchors!
                _run_layer_batches(update_h=(not fresq), is_pass1=True)
                if n_va_batches == 0:
                    val_start_idx[l] = anc_cnt_l[0]

                for hk in hooks:
                    hk.remove()
                preloaded_exp: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                mlp_u = _submod(layer_m, "mlp")
                if mlp_u is not None:
                    ex_u = _submod(mlp_u, "experts")
                    w_gu_p = _submod(ex_u, "gate_up_proj") if ex_u is not None else None
                    w_dn_p = _submod(ex_u, "down_proj") if ex_u is not None else None
                    if (
                        isinstance(w_gu_p, (torch.nn.Parameter, torch.Tensor))
                        and isinstance(w_dn_p, (torch.nn.Parameter, torch.Tensor))
                        and w_gu_p.ndim == 3 and w_dn_p.ndim == 3
                        and int(w_gu_p.shape[0]) == num_experts and int(w_dn_p.shape[0]) == num_experts
                    ):
                        preloaded_exp = (w_gu_p.detach(), w_dn_p.detach())
                del hooks, w_gu_mod, sh_w_mod
                if not fresq:
                    _release_layer_m()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()

                v1_plan_l: Optional[torch.Tensor] = None
                if "vitoria1" in codec_names:
                    w_dn_ref = preloaded_exp[1] if preloaded_exp is not None else None
                    rwf_l = _compute_layer_rwf_scores_gpu(h_gu_gpu, h_dn_gpu, w_dn_ref, exp_w2_gpu, d_model, moe_inter, gpu_dev)
                    budget_l = compute_streaming_layer_rwf_budget(
                        remaining_routed_bytes, l, num_layers, num_experts, d_model, moe_inter,
                        use_tile512=scale_tile512, border_boost=1.25,
                    )
                    v1_plan_l = compute_slot_rwf_plan(
                        rwf_l, d_model=d_model, moe_inter=moe_inter,
                        target_wired_gib=rwf_target_wired_gib, backbone_wired_bytes=bb_wired,
                        use_tile512=scale_tile512, layer_idx_1d=l, total_layers_1d=num_layers,
                        layer_budget_bytes_1d=budget_l, border_boost=1.25,
                    )
                    used_l = compute_rwf_plan_bytes(v1_plan_l, d_model=d_model, moe_inter=moe_inter, use_tile512=scale_tile512)
                    total_rwf_used_bytes += used_l
                    remaining_routed_bytes = max(0, remaining_routed_bytes - used_l)

                H_gu_n, H_gd_n, H_dn_n, n_eff_l = _normalize_layer_hessians(
                    h_gu_gpu, h_gu_diag_gpu, h_dn_gpu, float(gu_tok_total), exp_w2_gpu, exp_w4_gpu
                )
                del h_gu_gpu, h_gu_diag_gpu, h_dn_gpu, exp_w2_gpu, exp_w4_gpu

                H_sh_dn_n: Optional[torch.Tensor] = None
                sh_neff_l: Optional[float] = None
                if h_sh_dn_l_gpu is not None and sh_w2_l_gpu is not None and sh_w4_l_gpu is not None:
                    H_sh_dn_n, sh_neff_l = _normalize_shared_down_h(h_sh_dn_l_gpu, sh_w2_l_gpu, sh_w4_l_gpu, to_cpu=False)
                del h_sh_dn_l_gpu, sh_w2_l_gpu, sh_w4_l_gpu

                dense_rms_l = _diag_sums_to_rms(dense_diag_h, dense_counts)
                dense_full_h_l = _finalize_full_h(dense_full_h, dense_full_counts, to_cpu=False)
                del dense_diag_h, dense_full_h

                x_cat = torch.cat(anc_x_l[0], dim=0) if anc_x_l[0] else torch.empty(0, d_model, dtype=torch.float16)
                y_cat = torch.cat(anc_y_l[0], dim=0) if anc_y_l[0] else torch.empty(0, d_model, dtype=torch.float16)
                anchor_x_all.append(x_cat)
                anchor_y_all.append(y_cat)

                sra_anc_l: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
                if fresq and val_start_idx[l] >= 32 and (int(x_cat.shape[0]) - val_start_idx[l]) >= 16:
                    vs_l = val_start_idx[l]
                    sra_anc_l = (x_cat[:vs_l], y_cat[:vs_l], x_cat[vs_l:], y_cat[vs_l:])

                pack_ret = _pack_single_layer_apex(
                    l, num_layers, d_model, num_experts, moe_top_k, moe_inter,
                    codec, reader, widx, writers, codec_names, ctx,
                    dense_rms_l, H_gu_n, H_gd_n, H_dn_n, n_eff_l,
                    expert_batch, beam_k, damp_frac, damp_gu_frac, dense_pool, pack_pool, write_pool, prev_wf, gpu_dev,
                    preloaded_experts=preloaded_exp, max_fb_energy=max_fb_energy,
                    lm_head_int4=lm_head_int4, hc_int4=hc_int4, scale_tile512=scale_tile512,
                    shared_scar_r8=shared_scar_r8, enable_cd1=enable_cd1, cd1_damp=cd1_damp,
                    vitoria1_layer_plan=v1_plan_l,
                    dense_full_h=dense_full_h_l, dense_full_counts=dense_full_counts,
                    H_sh_dn_l=H_sh_dn_n, sh_n_eff_l=sh_neff_l, gu_cnt_l=float(gu_tok_total),
                    return_primary_mlp_q=fresq, sra_anchors_opt=sra_anc_l, shared_gate_raw=sh_gate_w_cpu,
                )
                del preloaded_exp, H_gu_n, H_gd_n, H_dn_n, n_eff_l, dense_full_h_l, H_sh_dn_n, sh_gate_w_cpu

                if fresq:
                    prev_wf, mlp_q_bundle = pack_ret
                    del pack_ret
                    # Pass 2 isolated in a local function scope so w_gate_q / w_gu_q / w_dn_q / sh_q (~1.61 GiB)
                    # and `_quant_mlp_fwd` closure release 100% of VRAM BEFORE `_release_layer_m()`!
                    def _run_fresq_pass2(bundle: Any) -> None:
                        orig_mlp_fwd = None
                        if mlp_u is not None and bundle is not None:
                            w_gate_q, w_gu_q, w_dn_q, sh_q, _ = bundle
                            orig_mlp_fwd = mlp_u.forward
                            ret_is_tup = bool(mlp_ret_meta[0])
                            ret_arity = int(mlp_ret_meta[1])

                            def _quant_mlp_fwd(x_in: torch.Tensor, *_a: Any, **_kw: Any) -> Any:
                                y_q = sovereign_moe_mlp_forward_gpu(
                                    x_in, w_gate_q, w_gu_q, w_dn_q, moe_top_k, shared_weights_opt=sh_q,
                                ).to(dtype=x_in.dtype)
                                if ret_is_tup:
                                    if ret_arity >= 2:
                                        r_log = x_in.reshape(-1, d_model).to(torch.float32) @ w_gate_q.T
                                        extra = (r_log,) + (None,) * max(0, ret_arity - 2)
                                        return (y_q, *extra)
                                    return (y_q,)
                                return y_q

                            mlp_u.forward = _quant_mlp_fwd
                        try:
                            _run_layer_batches(update_h=True, is_pass1=False)
                        finally:
                            if orig_mlp_fwd is not None and mlp_u is not None:
                                mlp_u.forward = orig_mlp_fwd

                    _run_fresq_pass2(mlp_q_bundle)
                    del mlp_q_bundle
                    _release_layer_m()
                else:
                    prev_wf = pack_ret
                    del pack_ret
                reader.clear_handles()
            if prev_wf is not None:
                prev_wf.result()
            if "vitoria1" in codec_names:
                print(
                    f"[Stage 1/streaming] Vitória #1 Ledger Final: routed={total_rwf_used_bytes / (1024 ** 3):.3f} GiB + "
                    f"backbone={bb_wired / (1024 ** 3):.3f} GiB = {(total_rwf_used_bytes + bb_wired) / (1024 ** 3):.3f} GiB "
                    f"(target={rwf_target_wired_gib:.2f} GiB)"
                )

            # Deferred train-only H_lm_gpu + Stage-2B `final_head_tsallis15.pt` extraction + calibrated INT4_BLK64 lm_head!
            if lm_head_int4 or fresq:
                norm_mod = _submod(model.model, "norm") if lm_head_int4 else None
                if norm_mod is not None:
                    _load_submodule_from_safetensors(norm_mod, "model.norm", reader, gpu_dev, torch.bfloat16, text_cfg=text_cfg)
                hc_mixer = _submod(model.model, "hyper_connection_mixer")
                if hc_mixer is not None:
                    _load_submodule_from_safetensors(hc_mixer, "model.hyper_connection_mixer", reader, gpu_dev, torch.bfloat16, text_cfg=text_cfg)
                H_lm_gpu = torch.zeros((d_model, d_model), dtype=torch.float32, device=gpu_dev) if lm_head_int4 else None
                lm_tok_cnt = 0
                head_cap_total = 8192
                h_tr_cap, _, h_tr_pb, h_va_pb = _compute_anchor_budget(head_cap_total, n_tr_batches, n_va_batches)
                head_h_list: List[torch.Tensor] = []
                head_cnt = 0
                head_val_start = 0

                for bi in range(len(captured_h)):
                    if bi == n_tr_batches:
                        head_val_start = head_cnt
                    h_pre = captured_h[bi].to(gpu_dev)
                    if hc_mixer is not None and (h_pre.ndim == 4 or h_pre.shape[-1] != d_model):
                        hc_out = hc_mixer(h_pre)
                        h_pre = hc_out[0] if isinstance(hc_out, tuple) else hc_out
                    elif hc_mixer is None:
                        if h_pre.ndim == 4:
                            h_pre = h_pre.mean(dim=-2)
                        elif h_pre.shape[-1] > d_model and (h_pre.shape[-1] % d_model) == 0:
                            h_pre = h_pre.reshape(*h_pre.shape[:-1], -1, d_model).mean(dim=-2)
                    h_pre_2d = torch.nan_to_num(h_pre.reshape(-1, d_model).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    is_tr_b = (bi < n_tr_batches)
                    sel_h = _select_anchor_indices(
                        int(h_pre_2d.shape[0]), head_cnt,
                        h_tr_pb if is_tr_b else h_va_pb,
                        h_tr_cap if is_tr_b else head_cap_total,
                        gpu_dev,
                    )
                    if sel_h is not None:
                        # Store pre-FINAL_NORM residual stream in BF16 (2 B/elem, ±3.4e38 range -> zero FP16 >65504 overflow!)
                        head_h_list.append(h_pre_2d[sel_h].to(torch.bfloat16).cpu())
                        head_cnt += int(sel_h.numel())
                    if is_tr_b and H_lm_gpu is not None:
                        h_fin = norm_mod(h_pre) if norm_mod is not None else h_pre
                        h_f = torch.nan_to_num(h_fin.reshape(-1, d_model).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                        H_lm_gpu.addmm_(h_f.T, h_f)
                        lm_tok_cnt += int(h_f.shape[0])
                        del h_fin, h_f
                    del h_pre, h_pre_2d
                if n_va_batches == 0:
                    head_val_start = head_cnt
                if H_lm_gpu is not None and lm_tok_cnt > 0:
                    H_lm_gpu.div_(float(lm_tok_cnt))
                captured_h.clear()

                # Save sparse Top-128 Tsallis-1.5 `final_head_tsallis15.pt` for Stage-2B FINAL_NORM [D] optimization!
                lm_key_root = next(
                    (nm for nm, _, sid in widx["root_items"] if sid == SCAR_QW4_SUB_LM_HEAD),
                    next((nm for nm, _, sid in widx["root_items"] if sid == SCAR_QW4_SUB_EMBED_TOKENS), None),
                )
                fn_key_root = next((nm for nm, _, sid in widx["root_items"] if sid == SCAR_QW4_SUB_FINAL_NORM), None)
                if head_h_list and lm_key_root is not None:
                    h_head_cat = torch.cat(head_h_list, dim=0)
                    del head_h_list
                    w_lm_bf16 = reader.get_tensor(lm_key_root).to(device=gpu_dev, dtype=torch.bfloat16)
                    w_fn_f32 = (
                        reader.get_tensor(fn_key_root).to(device=gpu_dev, dtype=torch.float32).reshape(d_model)
                        if fn_key_root is not None else torch.zeros((d_model,), dtype=torch.float32, device=gpu_dev)
                    )
                    N_hd = int(h_head_cat.shape[0])
                    K_hd = min(128, vocab_size)
                    pt_idx_all = torch.empty((N_hd, K_hd), dtype=torch.int32)
                    pt_val_all = torch.empty((N_hd, K_hd), dtype=torch.float16)
                    for t0_h in range(0, N_hd, 128):
                        t1_h = min(N_hd, t0_h + 128)
                        hb = h_head_cat[t0_h:t1_h].to(device=gpu_dev, dtype=torch.float32)
                        ub = sat_inv_rms_2e_gpu(hb, w_add_one=w_fn_f32).to(torch.bfloat16)
                        zb = (ub @ w_lm_bf16.T).to(torch.float32)
                        pk_b, idx_b, _, _ = tsallis15_active_support_gpu(zb, dim=-1, min_k=K_hd)
                        p_top = pk_b[:, :K_hd].to(torch.float64).clamp_min(0.0)
                        p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)
                        pt_idx_all[t0_h:t1_h].copy_(idx_b[:, :K_hd].to(torch.int32).cpu())
                        pt_val_all[t0_h:t1_h].copy_(p_top.to(torch.float16).cpu())
                        del hb, ub, zb, pk_b, idx_b, p_top
                    os.makedirs(cache_dir, exist_ok=True)
                    fh_path = os.path.join(cache_dir, FINAL_HEAD_TSALLIS15_FILE)
                    torch.save(
                        {
                            "h_final_stud": h_head_cat,
                            "p_teach_idx": pt_idx_all,
                            "p_teach_val": pt_val_all,
                            "val_start_idx": int(head_val_start),
                            "primary_target": str(codec_names[0]),
                            "fresq": bool(fresq),
                            "d_model": int(d_model),
                            "vocab_size": int(vocab_size),
                        },
                        fh_path,
                    )
                    print(
                        f"[Stage 1/streaming] Saved Stage-2B head cache -> {fh_path} "
                        f"(N={N_hd} [tr={head_val_start}/va={N_hd - head_val_start}], K={K_hd} Tsallis-1.5, primary={codec_names[0]})"
                    )
                    del w_lm_bf16, w_fn_f32, h_head_cat, pt_idx_all, pt_val_all
                else:
                    head_h_list.clear()

                # Release norm/hc_mixer VRAM BEFORE quantizing 248320x2048 lm_head!
                if norm_mod is not None:
                    _unload_submodule_to_meta(norm_mod)
                if hc_mixer is not None:
                    _unload_submodule_to_meta(hc_mixer)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if lm_head_int4 and H_lm_gpu is not None:
                    _write_root_tensors(
                        reader, widx, writers, codec=codec, lm_head_int4=True, hc_int4=hc_int4,
                        H_lm_gpu=H_lm_gpu, device=gpu_dev, damp_lm=damp_lm, max_fb_energy=0.0,
                        lm_n_eff=(float(lm_tok_cnt) if lm_tok_cnt > 0 else None),
                        only_lm_head=True, tag="Stage 1/streaming",
                    )
                    del H_lm_gpu

        for w in writers.values():
            w.commit()
    except BaseException:
        for w in writers.values():
            w.abort()
        raise

    _save_distill_cache(cache_dir, dims, anchor_x_all, anchor_y_all, val_start_idx=val_start_idx)

    del model, captured_h, kw_linear, kw_ple, kw_qsa
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _verify_qw4_outputs(codec, out_paths, "Stage 1/streaming")
    print(f"[Stage 1/streaming] COMPLETE in {(time.perf_counter() - t0) / 60.0:.2f} min!")
    return out_paths


# =============================================================================
# 6. Shared Synthetic Mini-Qwen4 Builder (DRY for stage1 & stage2a --self-test!)
# =============================================================================

@torch.no_grad()
def _det_bf16_mat(shape: Tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    return (torch.sin(torch.arange(n, dtype=torch.float32) * 0.13 + len(shape)) * scale).reshape(shape).to(torch.bfloat16)


@torch.no_grad()
def _build_synthetic_mini_qwen4_safetensors(
    snap_dir: str,
    D: int = 512,
    V: int = 64,
    L: int = 2,
    E: int = 4,
    inter: int = 512,
) -> Dict[str, torch.Tensor]:
    """Single-source deterministic mini-Qwen4 safetensors generator (includes shared_expert + shared_expert_gate!)."""
    from safetensors.torch import save_file
    os.makedirs(snap_dir, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16_mat((V, D)),
        "model.norm.weight": torch.zeros(D, dtype=torch.float32),
        "lm_head.weight": _det_bf16_mat((V, D)),
    }
    for l in range(L):
        pfx = f"model.layers.{l}"
        tensors[f"{pfx}.input_layernorm.weight"] = torch.zeros(D, dtype=torch.float32)
        tensors[f"{pfx}.post_attention_layernorm.weight"] = torch.zeros(D, dtype=torch.float32)
        tensors[f"{pfx}.self_attn.q_proj.weight"] = _det_bf16_mat((D, D))
        tensors[f"{pfx}.self_attn.k_proj.weight"] = _det_bf16_mat((D // 2, D))
        tensors[f"{pfx}.self_attn.v_proj.weight"] = _det_bf16_mat((D // 2, D))
        tensors[f"{pfx}.self_attn.o_proj.weight"] = _det_bf16_mat((D, D))
        tensors[f"{pfx}.attn_hyper_connection.input_mix_weight_down.weight"] = _det_bf16_mat((64, 2 * D))
        tensors[f"{pfx}.mlp.gate.weight"] = _det_bf16_mat((E, D))
        tensors[f"{pfx}.mlp.shared_expert_gate.weight"] = _det_bf16_mat((1, D), 0.1)
        tensors[f"{pfx}.mlp.shared_expert.gate_proj.weight"] = _det_bf16_mat((inter, D))
        tensors[f"{pfx}.mlp.shared_expert.up_proj.weight"] = _det_bf16_mat((inter, D))
        tensors[f"{pfx}.mlp.shared_expert.down_proj.weight"] = _det_bf16_mat((D, inter))
        tensors[f"{pfx}.mlp.experts.gate_up_proj"] = _det_bf16_mat((E, 2 * inter, D))
        tensors[f"{pfx}.mlp.experts.down_proj"] = _det_bf16_mat((E, D, inter))
    save_file(tensors, os.path.join(snap_dir, "model.safetensors"))
    return tensors


@torch.no_grad()
def run_stage1_self_test(lib_path: Optional[str] = None) -> None:
    import tempfile

    codec = ScarCodecLib(lib_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_gpu_math_against_c11(codec, device)

    M = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    M = 0.5 * (M + M.T)
    assert torch.equal(unpack_sym_triu(pack_sym_triu(M), 4), M)

    # _finalize_full_h alias deduplication test: shared object MUST be divided by cnt ONCE (never cnt^2!)
    h_alias = torch.eye(8, dtype=torch.float32) * 16.0
    fin_alias = _finalize_full_h(
        {(0, SCAR_QW4_SUB_DN_IN_QKV): h_alias, (0, SCAR_QW4_SUB_DN_IN_Z): h_alias},
        {(0, SCAR_QW4_SUB_DN_IN_QKV): 16, (0, SCAR_QW4_SUB_DN_IN_Z): 16},
        to_cpu=True,
    )
    assert fin_alias[(0, SCAR_QW4_SUB_DN_IN_QKV)][0] is fin_alias[(0, SCAR_QW4_SUB_DN_IN_Z)][0]
    assert torch.allclose(unpack_sym_triu(fin_alias[(0, SCAR_QW4_SUB_DN_IN_QKV)][0], 8), torch.eye(8), atol=1e-6)

    # ADV-1 Firewall tests: BOTH 2D packed triu AND 3D unpacked — dead/negative w2 cleanly zeroed (NEVER copy expert 0!)
    for nd_t in (2, 3):
        h_gu_t = 2.0 * torch.eye(16, dtype=torch.float32)
        h_gd_t = torch.zeros((3, 16), dtype=torch.float32)
        h_dn_3d = torch.zeros((3, 8, 8), dtype=torch.float32)
        h_dn_3d[0] = 3.0 * torch.eye(8) + 0.25
        h_dn_in = pack_sym_triu(h_dn_3d) if nd_t == 2 else h_dn_3d.clone()
        _, h_gd_out, h_dn_out, ne_out = _normalize_layer_hessians(
            h_gu_t, h_gd_t.clone(), h_dn_in.clone(), 10.0,
            torch.tensor([10.0, 0.0, -5.0], dtype=torch.float64),
            torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64),
        )
        assert float(ne_out[0].item()) > 99.0 and float(ne_out[1].item()) == 0.0 and float(ne_out[2].item()) == 0.0
        assert float(h_dn_out[1].abs().max().item()) == 0.0 and float(h_dn_out[2].abs().max().item()) == 0.0
        assert float(h_gd_out[1].abs().max().item()) == 0.0 and float(h_gd_out[2].abs().max().item()) == 0.0

    # ADV-2 device_map check: untied -> lm_head="cpu" & fallback includes model.norm/layernorms; tied -> lm_head=0!
    dm_untied = build_surgical_device_map({
        "num_layers": 2, "layer_types": ["linear_attention", "indexed_attention"],
        "ple_layers": [], "tie_word_embeddings": False, "text_cfg": None,
    })
    dm_tied = build_surgical_device_map({
        "num_layers": 2, "layer_types": ["linear_attention", "indexed_attention"],
        "ple_layers": [], "tie_word_embeddings": True, "text_cfg": None,
    })
    assert dm_untied["lm_head"] == "cpu" and dm_tied["lm_head"] == 0 and dm_untied["model.norm"] == 0

    with tempfile.TemporaryDirectory() as td:
        snap = os.path.join(td, "snap")
        out_dir = os.path.join(td, "out")
        D, V, L, E, inter, K = 512, 64, 2, 4, 512, 2
        _build_synthetic_mini_qwen4_safetensors(snap, D=D, V=V, L=L, E=E, inter=inter)

        reader = _SafetensorsReader(snap)
        widx = _index_safetensors_weights(reader, L, E)
        ctx = build_lattice_gpu_ctx(codec, device)
        dims_s = {"num_layers": L, "d_model": D, "vocab_size": V, "num_experts": E, "moe_inter": inter}
        rwf_scores = torch.linspace(0.2, 2.0, L * E, dtype=torch.float64).reshape(L, E)
        bb_s = _estimate_backbone_wired_bytes(dims_s, lm_head_int4=True, hc_int4=True, shared_scar_r8=False)
        v1_plan = compute_slot_rwf_plan(
            rwf_scores, d_model=D, moe_inter=inter, target_wired_gib=0.015, backbone_wired_bytes=bb_s, use_tile512=True,
        )

        # Wave-5 Compact v3 multi-target test: H-5A (Dense GPU LDLQ r=0,sp=0) + H-5B (HC_DOWN Tile-Diag r=0,sp=0)
        # + H-5C-Schur (partial sub_g per-spec col_scale!) + H-5D (shared.down r=0,sp=0) + ADV-1!
        out_paths, writers = _open_apex_writers(
            codec, out_dir, ("vitoria1", "vitoria2b-pure", "e8h-12b"), widx["qw4_flags"], D, L, V, E, K
        )
        H_lm_syn = torch.eye(D, dtype=torch.float32, device=device)
        U_gu_syn = torch.sin(torch.arange(D * 32, dtype=torch.float32).reshape(D, 32) * 0.17)
        H_gu_syn = (U_gu_syn @ U_gu_syn.T) / 32.0 + 0.10 * torch.eye(D, dtype=torch.float32)
        dense_rms_syn = {(l, SCAR_QW4_SUB_HC_ATTN_DOWN): torch.linspace(0.5, 2.0, 2 * D, dtype=torch.float32) for l in range(L)}
        dense_full_raw: Dict[Tuple[int, int], torch.Tensor] = {}
        dense_full_cnt: Dict[Tuple[int, int], int] = {}
        for l in range(L):
            dense_full_raw[(l, SCAR_QW4_SUB_QSA_Q_PROJ)] = H_gu_syn.clone() * 256.0
            dense_full_cnt[(l, SCAR_QW4_SUB_QSA_Q_PROJ)] = 256
            dense_full_raw[(l, SCAR_QW4_SUB_QSA_O_PROJ)] = H_gu_syn.clone() * 256.0
            dense_full_cnt[(l, SCAR_QW4_SUB_QSA_O_PROJ)] = 256
        dense_full_syn = _finalize_full_h(dense_full_raw, dense_full_cnt, to_cpu=True)
        with ThreadPoolExecutor(max_workers=1) as d_pool, \
             ThreadPoolExecutor(max_workers=2) as p_pool, \
             ThreadPoolExecutor(max_workers=1) as w_pool:
            _write_root_tensors(
                reader, widx, writers, codec=codec, lm_head_int4=True, hc_int4=True,
                H_lm_gpu=H_lm_syn, device=device, damp_lm=0.10, max_fb_energy=0.0, lm_n_eff=256.0,
            )
            prev_wf: Optional[Future] = None
            for l in range(L):
                h_dn_packed = pack_sym_triu(torch.eye(inter, dtype=torch.float32).unsqueeze(0).expand(E, inter, inter).clone())
                # Layer 0 tests mixed hot/cold/ultra-cold [256, 96, 32, 8] + return_primary_mlp_q/SRA;
                # Layer 1 tests ALL-dead [0, 0, 0, 0] ADV-1 firewall!
                neff_syn = torch.tensor([256.0, 96.0, 32.0, 8.0], dtype=torch.float32) if l == 0 else torch.zeros(E, dtype=torch.float32)
                sra_anc_syn = None
                if l == 0:
                    xs_syn = torch.sin(torch.arange(64 * D, dtype=torch.float32).reshape(64, D) * 0.11).to(torch.float16)
                    ys_syn = torch.cos(torch.arange(64 * D, dtype=torch.float32).reshape(64, D) * 0.13).to(torch.float16)
                    sra_anc_syn = (xs_syn[:40], ys_syn[:40], xs_syn[40:], ys_syn[40:])
                pack_r = _pack_single_layer_apex(
                    l, L, D, E, K, inter, codec, reader, widx, writers, ("vitoria1", "vitoria2b-pure", "e8h-12b"), ctx,
                    dense_rms_syn,
                    H_gu_syn,
                    torch.diagonal(H_gu_syn).unsqueeze(0).expand(E, D).clone(),
                    h_dn_packed,
                    neff_syn,
                    2, 16, 0.15, 0.05, d_pool, p_pool, w_pool, prev_wf, device,
                    lm_head_int4=True, hc_int4=True, scale_tile512=True, shared_scar_r8=False,
                    enable_cd1=True, cd1_damp=0.15, vitoria1_layer_plan=v1_plan[l],
                    dense_full_h=dense_full_syn, dense_full_counts=dense_full_cnt,
                    H_sh_dn_l=H_gu_syn, sh_n_eff_l=256.0, gu_cnt_l=256.0,
                    return_primary_mlp_q=(l == 0), sra_anchors_opt=sra_anc_syn,
                    shared_gate_raw=reader.get_tensor("model.layers.0.mlp.shared_expert_gate.weight") if l == 0 else None,
                )
                if l == 0:
                    prev_wf, mlp_qb = pack_r
                    assert mlp_qb is not None and mlp_qb[1].shape == (E, 2 * inter, D) and mlp_qb[2].shape == (E, D, inter)
                    assert mlp_qb[3] is not None
                    del mlp_qb
                else:
                    prev_wf = pack_r
            if prev_wf is not None:
                prev_wf.result()
        for w in writers.values():
            w.commit()
        for p in out_paths.values():
            info = codec.verify_qw4_file(p, verify_crc=True)
            assert info["num_layers"] == L and info["d_model"] == D

        # Verify exact Wave-5 r=0, sp=0 SC2D headers on H-5A (QSA_Q_PROJ), H-5B (HC_ATTN_DOWN), H-5D (SHARED_DOWN)!
        from scar_codec_bridge import Qw4MmapViewCtx, validate_moe_slab_structure
        seen_w5 = set()
        with Qw4MmapViewCtx(codec, out_paths["vitoria1"], verify_crc=True) as mv_v1:
            for td_v1 in mv_v1.get_descs():
                if int(td_v1.layer_idx) != 0:
                    continue
                if int(td_v1.sub_id) in (SCAR_QW4_SUB_QSA_Q_PROJ, SCAR_QW4_SUB_HC_ATTN_DOWN):
                    b_mv = mv_v1.memoryview_at(int(td_v1.byte_offset), int(td_v1.byte_len))
                    try:
                        h_v1 = codec.parse_sc2d_header(b_mv)
                        assert int(h_v1["codec_mode"]) == SCAR_SCI2D_CODEC_INT4_BLK64
                        assert int(h_v1["scar_rank"]) == 0 and int(h_v1["num_spikes"]) == 0, f"sub={td_v1.sub_id}: {h_v1}"
                        seen_w5.add(int(td_v1.sub_id))
                    finally:
                        b_mv.release()
                elif int(td_v1.kind) == SCAR_QW4_TKIND_LAYER_MOE_SLAB:
                    s_mv = mv_v1.memoryview_at(int(td_v1.byte_offset), int(td_v1.byte_len))
                    bmap_v1: Dict[Tuple[int, int], Any] = {}
                    try:
                        _, _, bmap_v1 = validate_moe_slab_structure(codec, s_mv, 0, E)
                        h_sd = codec.parse_sc2d_header(bmap_v1[(E, SCAR_MOE_PROJ_SHARED_DOWN)])
                        assert int(h_sd["codec_mode"]) == SCAR_SCI2D_CODEC_INT4_BLK64
                        assert int(h_sd["scar_rank"]) == 0 and int(h_sd["num_spikes"]) == 0, f"shared.down: {h_sd}"
                        seen_w5.add("SHARED_DOWN")
                    finally:
                        bmap_v1.clear()
                        s_mv.release()
        assert seen_w5 == {SCAR_QW4_SUB_QSA_Q_PROJ, SCAR_QW4_SUB_HC_ATTN_DOWN, "SHARED_DOWN"}, f"Missing Wave-5 headers: {seen_w5}"

        # Also verify pure `--codecs int4` (`any_gpu_lat == False`) branch explicitly!
        int4_dir = os.path.join(td, "out_int4_only")
        p_i4, w_i4 = _open_apex_writers(codec, int4_dir, ("int4",), widx["qw4_flags"], D, 1, V, E, K)
        with ThreadPoolExecutor(max_workers=1) as d_pool, \
             ThreadPoolExecutor(max_workers=2) as p_pool, \
             ThreadPoolExecutor(max_workers=1) as w_pool:
            _write_root_tensors(reader, widx, w_i4, codec=codec, lm_head_int4=False, hc_int4=False)
            wf_i4 = _pack_single_layer_apex(
                0, 1, D, E, K, inter, codec, reader, widx, w_i4, ("int4",), ctx,
                {},
                torch.eye(D, dtype=torch.float32), torch.ones((E, D), dtype=torch.float32),
                pack_sym_triu(torch.eye(inter, dtype=torch.float32).unsqueeze(0).expand(E, inter, inter).clone()),
                torch.full((E,), 64.0, dtype=torch.float32),
                2, 16, 0.15, 0.05, d_pool, p_pool, w_pool, None, device,
            )
            wf_i4.result()
        for w in w_i4.values():
            w.commit()
        assert codec.verify_qw4_file(p_i4["int4"], verify_crc=True)["num_layers"] == 1
    print("[stage1_convert_apex] --self-test PASS (Wave-5 H-5A/B/C-Schur/D + ADV-1/2/3 + INT4-only, Law-1 CRC32 OK!)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab A100/G4 Stage-1 Sovereign Compact v3 / Apex Converter")
    ap.add_argument("--self-test", action="store_true", help="Run GPU/C11 parity & synthetic E2E self-test")
    ap.add_argument("--preset", default="compact-v3", choices=["compact-v3", "apex"],
                    help="compact-v3 (Mac 16 GB Full-ZC <=8.50 GiB wired) or legacy apex")
    ap.add_argument("--mode", default="auto", choices=["auto", "full", "streaming"])
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out-dir", default="/content/apex_out")
    ap.add_argument("--cache-dir", default="/content/stage1_distill_cache")
    ap.add_argument("--drive-dir", default="", help="Optional Google Drive dir to copy verified outputs + distill cache")
    ap.add_argument("--purge-hf-cache", action="store_true", help="Free ~114 GiB HF+Xet cache after CRC32 verify & before Drive copy")
    ap.add_argument("--codecs", default="", help="Comma-separated targets (empty=preset default: vitoria1,vitoria2b-pure or triple-e8)")
    ap.add_argument("--fresq", action=argparse.BooleanOptionalAction, default=None,
                    help="On-Policy closed-loop FreSQ + 1-DOF sovereign SRA + Stage-2B head cache (default: True for compact-v3, False for apex)")
    ap.add_argument("--lm-head-int4", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--hc-int4", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--scale-tile512", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--shared-scar-r8", action=argparse.BooleanOptionalAction, default=False,
                    help="Force legacy C11 coupled-2 scar_rank=8 + sp=8 on shared_expert.down_proj (+1.67 MiB) instead of Wave-5 H-5D GPU LDLQ (default: False)")
    ap.add_argument("--cd1", action=argparse.BooleanOptionalAction, default=True,
                    help="Stage-1.5A Damped Block-8 CD-1 on Modes {6, 7, 9} gate_up_proj & down_proj (default: enabled)")
    ap.add_argument("--rwf-target-wired-gib", type=float, default=8.50, help="Target wired GiB for vitoria1 3-tier RWF (default 8.50)")
    ap.add_argument("--calib-tokens", type=int, default=0, help="0 = auto (262144 in full, 131072 in streaming)")
    ap.add_argument("--seq-len", type=int, default=0, help="0 = auto (2048 in full, 1024 in streaming)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--expert-batch", type=int, default=0, help="0 = auto (64 on >=70 GiB VRAM, 32 on >=36 GiB, 16 otherwise)")
    ap.add_argument("--anchor-tokens-per-layer", type=int, default=4096, help="Uniformly sampled anchors per layer for Stage 2A")
    ap.add_argument("--beam-k", type=int, default=16)
    ap.add_argument("--damp-frac", type=float, default=0.15, help="Baseline OAS LDLQ damping floor for H_dn (default 0.15)")
    ap.add_argument("--damp-gu-frac", type=float, default=0.05, help="Unlocked H_gu LDLQ damping under max_fb_energy (default 0.05)")
    ap.add_argument("--damp-lm", type=float, default=0.10, help="INT4_BLK64 LDLQ damping for calibrated lm_head (default 0.10)")
    ap.add_argument("--cd1-damp", type=float, default=0.15, help="Minimum damping floor for Damped CD-1 (actual = max(cd1_damp, lam_eff))")
    ap.add_argument("--max-fb-energy", type=float, default=0.50,
                    help="Dimension-invariant ceiling on mean_j ||L_{>b(j),j}||_2^2 (+ scaled col cap) for MoE LDLQ (0=off)")
    ap.add_argument("--hf-dataset", default="auto", choices=["auto", "offline"])
    ap.add_argument("--lib-path", default=None)
    args = ap.parse_args()

    # Process-wide zero-autograd & exact IEEE-754 FP32 matmuls (keep BF16 Tensor Cores + Triton tf32x3 fast,
    # while blocking 10-bit TF32 truncation in FP32 Hessian/LDLQ/Schur algebra on Ampere+ GPUs!)
    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    ncpu = os.cpu_count() or 4
    pack_w = _default_pack_workers()
    os.environ.setdefault("SCAR_NUM_THREADS", str(max(2, ncpu - pack_w - 2)))

    if args.self_test:
        run_stage1_self_test(args.lib_path)
        return

    # Instantiate C11 codec FIRST and enforce V1=0 fail-closed before preset/codec resolution!
    codec = ScarCodecLib(args.lib_path)
    if codec.runtime_v1_enabled():
        raise RuntimeError("Sovereign Qw4 PoC requires SCAR_ENABLE_V1=0 (libscar_qw4 was built with V1=1)!")

    is_cv3 = (args.preset == "compact-v3")
    fresq = is_cv3 if args.fresq is None else bool(args.fresq)
    lm_head_int4 = is_cv3 if args.lm_head_int4 is None else bool(args.lm_head_int4)
    hc_int4 = is_cv3 if args.hc_int4 is None else bool(args.hc_int4)
    scale_tile512 = is_cv3 if args.scale_tile512 is None else bool(args.scale_tile512)
    shared_scar_r8 = bool(args.shared_scar_r8)
    raw_codecs = args.codecs.strip() or ("vitoria1,vitoria2b-pure" if is_cv3 else "triple-e8")

    if args.drive_dir:
        verify_drive_mount(args.drive_dir, tag="Stage 1")
    if os.path.realpath(args.out_dir).startswith("/content/drive"):
        print(f"[Stage 1] WARNING: --out-dir '{args.out_dir}' is on DriveFS FUSE; write to local /content/apex_out and use --drive-dir for backup!")
    codec_names = _validate_and_dedup_codecs([c.strip() for c in raw_codecs.split(",") if c.strip()])
    if any(c in COMPACT_V3_NAMED_TARGETS for c in codec_names) and not scale_tile512:
        raise ValueError(
            f"Targets {sorted(COMPACT_V3_NAMED_TARGETS & set(codec_names))} require --scale-tile512 "
            f"(pass --preset compact-v3 or --scale-tile512; use --codecs e8h-14b-pure for Block-64 scales)."
        )
    if not (1 <= args.beam_k <= 241):
        raise ValueError(f"--beam-k must be in [1, 241], got {args.beam_k}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.calib_tokens < 0 or args.seq_len < 0 or args.expert_batch < 0 or args.anchor_tokens_per_layer < 0:
        raise ValueError("calib-tokens / seq-len / expert-batch / anchor-tokens-per-layer must be >= 0")
    for fl_name, fl_val in (
        ("--damp-frac", args.damp_frac), ("--damp-gu-frac", args.damp_gu_frac),
        ("--damp-lm", args.damp_lm), ("--cd1-damp", args.cd1_damp),
        ("--rwf-target-wired-gib", args.rwf_target_wired_gib),
    ):
        if not math.isfinite(fl_val) or fl_val <= 0.0:
            raise ValueError(f"{fl_name} must be finite and > 0, got {fl_val}")
    if not math.isfinite(args.max_fb_energy) or args.max_fb_energy < 0.0:
        raise ValueError(f"--max-fb-energy must be finite and >= 0, got {args.max_fb_energy}")

    gpu_name, vram_gib, ram_gib, disk_gib = detect_hardware_gb()
    mode = resolve_execution_mode(args.mode, vram_gib, ram_gib, fresq=fresq)
    calib_tokens = args.calib_tokens if args.calib_tokens > 0 else (262144 if mode == "full" else 131072)
    seq_len = args.seq_len if args.seq_len > 0 else (2048 if mode == "full" else 1024)
    expert_batch = resolve_expert_batch(args.expert_batch, vram_gib)
    print(
        f"[Stage 1] Preset={args.preset} | GPU={gpu_name} ({vram_gib:.1f} GiB VRAM) | "
        f"RAM={ram_gib:.1f} GiB | Free Disk={disk_gib:.1f} GiB | Mode={mode} | fresq={fresq} | "
        f"targets={codec_names} | calib_tokens={calib_tokens:,} (seq_len={seq_len}) | "
        f"lm_head_int4={lm_head_int4} hc_int4={hc_int4} tile512={scale_tile512} shared_r8={shared_scar_r8} "
        f"cd1={args.cd1} | damp_dn={args.damp_frac} damp_gu={args.damp_gu_frac} damp_lm={args.damp_lm} | "
        f"rwf_target={args.rwf_target_wired_gib:.2f}GiB | SCAR_NUM_THREADS={os.environ.get('SCAR_NUM_THREADS')}"
    )

    est_qwen4_dims = {"num_layers": 40, "d_model": 2048, "vocab_size": 248320, "num_experts": 256, "moe_inter": 512}
    _check_disk_space(
        args.out_dir, codec_names, est_qwen4_dims, lm_head_int4, hc_int4, scale_tile512, shared_scar_r8,
        args.rwf_target_wired_gib, tag="Stage 1",
    )

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_gpu_math_smoke_against_c11(codec, dev)

    if mode == "full":
        out_paths = run_stage1_full_mode(
            codec, args.model_id, args.out_dir, args.cache_dir, codec_names,
            calib_tokens, seq_len, args.batch_size, expert_batch, args.beam_k,
            args.damp_frac, args.damp_gu_frac, args.hf_dataset,
            anchor_tokens_per_layer=args.anchor_tokens_per_layer, max_fb_energy=args.max_fb_energy,
            lm_head_int4=lm_head_int4, hc_int4=hc_int4, scale_tile512=scale_tile512,
            shared_scar_r8=shared_scar_r8, rwf_target_wired_gib=args.rwf_target_wired_gib,
            enable_cd1=args.cd1, cd1_damp=args.cd1_damp, damp_lm=args.damp_lm, preset=args.preset,
        )
    else:
        out_paths = run_stage1_streaming_mode(
            codec, args.model_id, args.out_dir, args.cache_dir, codec_names,
            calib_tokens, seq_len, args.batch_size, expert_batch, args.beam_k,
            args.damp_frac, args.damp_gu_frac, args.hf_dataset,
            anchor_tokens_per_layer=args.anchor_tokens_per_layer, max_fb_energy=args.max_fb_energy,
            lm_head_int4=lm_head_int4, hc_int4=hc_int4, scale_tile512=scale_tile512,
            shared_scar_r8=shared_scar_r8, rwf_target_wired_gib=args.rwf_target_wired_gib,
            enable_cd1=args.cd1, cd1_damp=args.cd1_damp, damp_lm=args.damp_lm, preset=args.preset,
            fresq=fresq,
        )

    if args.purge_hf_cache:
        purge_hf_hub_cache(tag="Stage 1")

    if args.drive_dir:
        backup_targets = list(out_paths.values())
        if os.path.isdir(args.cache_dir):
            backup_targets.append(args.cache_dir)
        backup_files_to_drive(backup_targets, args.drive_dir, tag="Stage 1")


if __name__ == "__main__":
    main()

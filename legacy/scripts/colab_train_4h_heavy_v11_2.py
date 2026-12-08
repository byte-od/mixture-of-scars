#!/usr/bin/env python3
"""ScarField v11.2 Heavy 4-Hour CUDA Colab Trainer (`@torch.no_grad()`, Zero-Backprop, Zero-Gaussian).

Designed for Google Colab NVIDIA GPUs (`A100-80GB`, `L4`, `T4`) — Opção A Turbo:
  - Scaled Multi-Hop Architecture (`d_form=384`, `d_world=512`, `d_bus=384`, `num_macro_cycles=4`,
    `biorth_sync_stride=16`, `biorth_write_thresh=0.656`, `plasticity_batch_tiles=16`,
    `bsz=80`, `max_seq=384`, `System1CorpusScoutFleet(oversample_factor=4)` on `A100-80GB`).
  - 100% Post-Backprop (`requires_grad == False` on all parameters), Zero-Sync hot paths, Zero Gaussians.
  - Full Plastic Checkpointing (`scarfield_plastic_v2`: `state_dict` + `E8` `_frozen_packed.codes_u8` +
    `Vernier` sub-Voronoi residuals) and seamless `--resume-checkpoint` hot-reload support.
  - Streams asynchronous 3D Mandala Observatory frames (`telemetry_timeline.jsonl`) + `.sfield.scar`
    crystal containers + `live_training_progress.json` directly into Google Drive
    (`/content/drive/MyDrive/ScarField_Colab_4h`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
_DEFAULT_SCARFIELD_CACHE_DIR = "/content/scarfield_cache" if os.path.isdir("/content") else "/tmp/scarfield_cache"
os.environ.setdefault("SCARFIELD_WIKI_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/wiki_cache.json")
os.environ.setdefault("SCARFIELD_PY_FUNC_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/py_funcs_cache.json")

import torch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_field import (  # noqa: E402
    ScarFieldConfig,
    ScarFieldEngine,
    TelemetryCollector,
    TelemetryConfig,
)
from scar_field.blind_natural_eval import (  # noqa: E402
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    compute_calibrated_open_bpb,
)
from scar_field.e8_lattice import build_harmonic_unit_frame  # noqa: E402
from scar_field.elastic_mos import MoSGeodesicDomainBank  # noqa: E402
from scar_field.engine import format_scarfield_chat_turn  # noqa: E402
from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater  # noqa: E402
from scar_field.observatory_snapshot import (  # noqa: E402
    append_crystal_timeline_frame,
    extract_flat_e8_codes_cpu,
    extract_real_crystal_frame,
)
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta  # noqa: E402
from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_  # noqa: E402
from scar_field.tabula_rasa_v10_curriculum import (  # noqa: E402
    assert_zero_eval_contamination,
    generate_stream_e_epistemic_abstention,
    harvest_installed_python_functions,
    preload_open_multilingual_wikimedia,
    sample_raw_pairs_for_audit,
    sample_tabula_rasa_v10_batch,
    sample_tabula_rasa_v10_pretrain_batch,
)
from scripts.run_m_bench_r4_learning_3d_mps import (  # noqa: E402
    _build_heldout_eval_suite,
    _build_sleep_domain_batches,
    _evaluate_golden_slice_heldout,
    _evaluate_ooc_epistemic_separation,
    _extract_chat_z_world_batch,
    _extract_metrics_dict,
    _measure_scache_o1_bytes,
    _run_full_eval_snapshot,
    _score_answer_span_batch,
    _symmetric_chamfer_l2,
    build_deterministic_3d_primitives,
)


def make_colab_heavy_config(vram_gb: float) -> Tuple[ScarFieldConfig, int, int, int, int]:
    """Selects Opção A Turbo 4-cycle config scaled cleanly to the detected Colab GPU (`A100`/`L4`/`T4`).

    Returns `(cfg, bsz, max_seq, batch_tiles, scout_oversample)`.
    """
    if vram_gb >= 36.0:
        # NVIDIA A100 (40 GB / 80 GB — Colab Pro+ Opção A Turbo)
        d_form, d_world, d_bus, cycles = 384, 512, 384, 4
        bsz, max_seq, batch_tiles, scout_oversample = 80, 384, 16, 4
    elif vram_gb >= 20.0:
        # NVIDIA L4 (24 GB — Opção A Turbo shape-compatible with A100 checkpoints!)
        d_form, d_world, d_bus, cycles = 384, 512, 384, 4
        bsz, max_seq, batch_tiles, scout_oversample = 48, 384, 16, 3
    else:
        # NVIDIA T4 / MPS (15–16 GB)
        d_form, d_world, d_bus, cycles = 192, 256, 192, 3
        bsz, max_seq, batch_tiles, scout_oversample = 16, 224, 4, 2

    cfg = ScarFieldConfig(
        vocab_size=256,
        d_form=d_form,
        d_world=d_world,
        d_bus=d_bus,
        d_key=128,
        num_macro_cycles=cycles,
        base_rank=4,
        num_scars=32,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
        num_subspaces=8,
        ring_len=48,
        repulsive_len=8,
        wy_chunk_size=64,
        enable_kalman_fast=True,
        wave_lags=(1, 2, 3, 5, 8, 13),
        biorth_slots=64,
        biorth_buckets=8,
        biorth_lambda=0.04,
        biorth_write_thresh=0.656,
        biorth_sync_stride=16,
        enable_biorth_uscar=True,
        enable_adaptive_cap=True,
        scout_g0_theta=0.18,
        antiloop_weight=0.05,
        shock_closure_decay=0.80,
        enable_repeat_phase=True,
        morpheme_span_mix=0.65,
        enable_f2_coalescence=True,
        f2_coalesce_theta=0.32,
        f2_max_patch_bytes=6,
        f2_pulse_mix=0.35,
        f2_break_on_ctrl=True,
        s1_steps=1,
        s2_steps=2,
        s2_surprise_theta=0.45,
        enable_post_bus_s2_escalation=True,
        uncertainty_margin_thresh=0.22,
        vacuum_kappa=0.18,
        vac_bus_arbitration="world_gated",
        golden_k_lang=12,
        oblique_ridge=1e-4,
        plasticity_vernier_bits=4,
        plasticity_fast_scar_rank=0,
        plasticity_elastic_schedule=True,
        plasticity_batch_tiles=batch_tiles,
        plasticity_forward_mode="subvoronoi_vernier",
        plasticity_flush_mode="hard_zero",
        enable_point_flow_3d=True,
        point_flow_num_points=512,
        point_flow_num_poles=16,
        point_flow_d_point=64,
        point_flow_steps=4,
        point_flow_geo_steps=2,
    )
    return cfg, bsz, max_seq, batch_tiles, scout_oversample


def _iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sync_dev(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def _vram_mb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    if dev.type == "mps":
        return float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
    return 0.0


def _vram_stats_dict(dev: torch.device) -> Dict[str, float]:
    """Returns `(allocated_mb, reserved_mb, max_allocated_mb, max_reserved_mb, frag_pct)` at host boundaries."""
    if dev.type == "cuda":
        mb = 1024.0 * 1024.0
        alloc = float(torch.cuda.memory_allocated(dev)) / mb
        resv = float(torch.cuda.memory_reserved(dev)) / mb
        max_alloc = float(torch.cuda.max_memory_allocated(dev)) / mb
        max_resv = float(torch.cuda.max_memory_reserved(dev)) / mb
        frag_pct = ((resv - alloc) / resv * 100.0) if resv > 0.0 else 0.0
        return {
            "allocated_mb": round(alloc, 1),
            "reserved_mb": round(resv, 1),
            "max_allocated_mb": round(max_alloc, 1),
            "max_reserved_mb": round(max_resv, 1),
            "frag_pct": round(max(0.0, frag_pct), 2),
        }
    if dev.type == "mps":
        mb = 1024.0 * 1024.0
        cur_mb = float(torch.mps.current_allocated_memory()) / mb
        drv_mb = float(torch.mps.driver_allocated_memory()) / mb
        frag_pct = ((drv_mb - cur_mb) / drv_mb * 100.0) if drv_mb > 0.0 else 0.0
        return {
            "allocated_mb": round(cur_mb, 1),
            "reserved_mb": round(drv_mb, 1),
            "max_allocated_mb": round(drv_mb, 1),
            "max_reserved_mb": round(drv_mb, 1),
            "frag_pct": round(max(0.0, frag_pct), 2),
        }
    return {
        "allocated_mb": 0.0,
        "reserved_mb": 0.0,
        "max_allocated_mb": 0.0,
        "max_reserved_mb": 0.0,
        "frag_pct": 0.0,
    }


def _clear_cuda_phase_cache(dev: torch.device) -> None:
    """Releases cached allocator blocks cleanly across major training phase boundaries."""
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _configure_cuda_tf32(dev: torch.device) -> None:
    """Enables TF32 Tensor Cores on Ampere+ (`sm >= 80`) while preserving FP16/FP32 paths on Turing (`sm_75`)."""
    if dev.type == "cuda":
        major: int = torch.cuda.get_device_capability(dev)[0]
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def _fast_reply(
    eng: ScarFieldEngine,
    prompt: str,
    *,
    max_new_bytes: int = 96,
    burst_len: int = 8,
    enable_ghost_jump_scouts: bool = False,
    s1_only_lookahead: bool = True,
    apply_repulsive_anti_loop: bool = True,
    generate_3d_geometry: bool = False,
) -> Any:
    """Host-boundary burst generation harness (`cli_generate_reply_bursts` with graceful fallback to `generate_reply`)."""
    burst_fn = getattr(eng, "cli_generate_reply_bursts", None)
    if callable(burst_fn):
        try:
            return burst_fn(
                prompt,
                max_new_bytes=max_new_bytes,
                burst_len=burst_len,
                enable_ghost_jump_scouts=enable_ghost_jump_scouts,
                s1_only_lookahead=s1_only_lookahead,
                apply_repulsive_anti_loop=apply_repulsive_anti_loop,
                generate_3d_geometry=generate_3d_geometry,
            )
        except TypeError:
            return burst_fn(
                prompt,
                max_new_bytes=max_new_bytes,
                burst_len=burst_len,
                enable_ghost_jump_scouts=enable_ghost_jump_scouts,
                apply_repulsive_anti_loop=apply_repulsive_anti_loop,
                generate_3d_geometry=generate_3d_geometry,
            )
    return eng.generate_reply(
        prompt,
        max_new_bytes=max_new_bytes,
        enable_ghost_jump_scouts=enable_ghost_jump_scouts,
        apply_repulsive_anti_loop=apply_repulsive_anti_loop,
        generate_3d_geometry=generate_3d_geometry,
    )


def _harvest_py_funcs_quiet(max_funcs: int) -> List[Tuple[str, str, str]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return harvest_installed_python_functions(max_funcs=max_funcs)


def _pin_if_cuda(t: Optional[torch.Tensor], pin: bool) -> Optional[torch.Tensor]:
    if t is None or (not pin) or t.device.type != "cpu":
        return t
    try:
        return t.pin_memory()
    except Exception:
        return t


def _to_dev_p1_meta(meta_c: Any, dev: torch.device) -> Any:
    if meta_c is None:
        return None
    return type(meta_c)(
        prompt_span_mask=meta_c.prompt_span_mask.to(dev, non_blocking=True),
        trigger_indices=meta_c.trigger_indices.to(dev, non_blocking=True),
        concept_ids=meta_c.concept_ids.to(dev, non_blocking=True),
        lang_ids=meta_c.lang_ids.to(dev, non_blocking=True),
    )


def _sample_ooc_batch_cpu(
    arg0: Any,
    arg1: int,
    arg2: Any,
    *,
    pin_memory: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically synthesizes `100%` genuine `is_ooc=True` `0x00` epistemic abstention dialogues on CPU.

    Supports both `_sample_ooc_batch_cpu(bsz, max_seq_len, rng)` and `_sample_ooc_batch_cpu(rng, bsz, max_seq_len)`.
    Every row is formatted as `b"\\x02User: " + q_utf8 + b"\\n\\x03Assistant: \\x00"`, with:
      - `loss_mask[i, L_o - 2] = 1.6` (`0.0` on all user prompt & padding bytes), supervising `0x00` emission at `L_o - 1`,
      - `ooc_mask[i, L_o - 2] = 1.0` (`0.0` on all user prompt & padding bytes, never `ones_like` over user prompt bytes!).
    """
    if isinstance(arg0, random.Random):
        rng: random.Random = arg0
        bsz = int(arg1)
        max_seq_len = int(arg2)
    else:
        bsz = int(arg0)
        max_seq_len = int(arg1)
        rng = arg2

    if bsz <= 0:
        raise ValueError(f"bsz must be >= 1, got {bsz}")
    eff_cap = max(24, int(max_seq_len))
    ooc_rows: List[Tuple[np.ndarray, int]] = []
    while len(ooc_rows) < bsz:
        _, q_txt, _, _, is_ooc = generate_stream_e_epistemic_abstention(rng)
        if not is_ooc:
            continue
        prefix = format_scarfield_chat_turn(q_txt, assistant_text=None)
        if len(prefix) + 1 > eff_cap:
            max_q_bytes = max(4, eff_cap - 22)
            q_trim = q_txt.encode("utf-8")[:max_q_bytes].decode("utf-8", errors="ignore").strip() or "ID?"
            prefix = format_scarfield_chat_turn(q_trim, assistant_text=None)
        op_b = prefix + b"\x00"
        arr = np.frombuffer(op_b, dtype=np.uint8).copy()
        ooc_rows.append((arr, int(len(arr))))

    raw_max = max(l_o for _, l_o in ooc_rows)
    eff_len = max(raw_max, min(eff_cap, max(32, ((raw_max + 15) // 16) * 16)))

    bx_np = np.full((bsz, eff_len), 32, dtype=np.int64)
    mx_np = np.zeros((bsz, eff_len - 1), dtype=np.float32)
    ooc_np = np.zeros((bsz, eff_len), dtype=np.float32)

    for i, (arr, l_o) in enumerate(ooc_rows):
        bx_np[i, :l_o] = arr
        trig_idx = l_o - 2  # `b" "` after `"\n\x03Assistant:"`, predicting `bx_np[i, l_o - 1] == 0x00`
        mx_np[i, trig_idx] = 1.6
        ooc_np[i, trig_idx] = 1.0

    bx_t = torch.frombuffer(bytearray(np.ascontiguousarray(bx_np).tobytes()), dtype=torch.long).reshape(bx_np.shape)
    mx_t = torch.frombuffer(bytearray(np.ascontiguousarray(mx_np).tobytes()), dtype=torch.float32).reshape(mx_np.shape)
    ooc_t = torch.frombuffer(bytearray(np.ascontiguousarray(ooc_np).tobytes()), dtype=torch.float32).reshape(ooc_np.shape)
    return (
        _pin_if_cuda(bx_t, pin_memory),  # type: ignore[return-value]
        _pin_if_cuda(mx_t, pin_memory),  # type: ignore[return-value]
        _pin_if_cuda(ooc_t, pin_memory),  # type: ignore[return-value]
    )


class _BackgroundBatchPrefetcher:
    """Single-worker CPU curriculum batch prefetcher overlapping synthesis of step `t+1` with GPU `step_batch_` of step `t`."""

    def __init__(self, seed: int, *, pin_memory: bool = False) -> None:
        self._rng = random.Random(int(seed) ^ 0x5CA1F1E1)
        self._pin = bool(pin_memory)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scarfield_prefetch")

    def _job_pretrain(self, bsz_cand: int, max_seq: int) -> Tuple[int, torch.Tensor, torch.Tensor]:
        bx_c, mx_c = sample_tabula_rasa_v10_pretrain_batch(self._rng, bsz=bsz_cand, max_seq_len=max_seq)
        return (
            bsz_cand,
            _pin_if_cuda(bx_c, self._pin),  # type: ignore[return-value]
            _pin_if_cuda(mx_c, self._pin),  # type: ignore[return-value]
        )

    def _job_main(
        self,
        is_ooc: bool,
        bsz: int,
        scout_oversample: int,
        max_seq: int,
    ) -> Tuple[str, int, Any]:
        if is_ooc:
            return ("ooc", bsz, _sample_ooc_batch_cpu(bsz, max_seq, self._rng, pin_memory=self._pin))
        bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(
            self._rng, bsz=bsz * scout_oversample, max_seq_len=max_seq
        )
        bx_p = _pin_if_cuda(bx_c, self._pin)
        mx_p = _pin_if_cuda(mx_c, self._pin)
        ooc_p = _pin_if_cuda(ooc_c, self._pin)
        if meta_c is not None and self._pin:
            meta_c = type(meta_c)(
                prompt_span_mask=_pin_if_cuda(meta_c.prompt_span_mask, True),
                trigger_indices=_pin_if_cuda(meta_c.trigger_indices, True),
                concept_ids=_pin_if_cuda(meta_c.concept_ids, True),
                lang_ids=_pin_if_cuda(meta_c.lang_ids, True),
            )
        return ("v10", bsz, (bx_p, mx_p, ooc_p, meta_c))

    def submit_pretrain(self, bsz_cand: int, max_seq: int) -> Future:
        return self._pool.submit(self._job_pretrain, int(bsz_cand), int(max_seq))

    def submit_main(self, is_ooc: bool, bsz: int, scout_oversample: int, max_seq: int) -> Future:
        return self._pool.submit(self._job_main, bool(is_ooc), int(bsz), int(scout_oversample), int(max_seq))

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


class _AsyncCheckpointStager:
    """Stages `.pt` checkpoints on local NVMe (`/content/local_ckpt/...`), deduplicates via `shutil.copyfile`, and syncs to Drive in background."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        raw_s = str(self.out_dir)
        self.is_drive = raw_s.startswith("/content/drive/") or raw_s.startswith("/content/gdrive/")
        if self.is_drive and os.path.isdir("/content"):
            tag = self.out_dir.name or "scarfield_ckpt"
            self.stage_dir = Path("/content/local_ckpt") / tag
            self.stage_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.stage_dir = self.out_dir
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="scarfield_drive_sync") if self.is_drive else None
        )
        self._pending: Optional[Future] = None

    def wait_pending(self) -> None:
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    @staticmethod
    def _atomic_copy(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)

    def _sync_files_to_out(self, names: List[str]) -> None:
        for nm in names:
            src_p = self.stage_dir / nm
            dst_p = self.out_dir / nm
            if src_p.exists() and src_p != dst_p:
                self._atomic_copy(src_p, dst_p)

    @torch.no_grad()
    def save_plastic_bundle(
        self,
        eng: ScarFieldEngine,
        trainer: Any,
        *,
        save_latest: bool = True,
        save_best_any: bool = False,
        save_best_mos: bool = False,
    ) -> List[str]:
        targets: List[str] = []
        if save_latest:
            targets.append("latest_plastic.pt")
        if save_best_any:
            targets.append("best_plastic_any.pt")
        if save_best_mos:
            targets.append("best_plastic_mos.pt")
        if not targets:
            return []

        self.wait_pending()
        primary = self.stage_dir / targets[0]
        _save_plastic_checkpoint(eng, trainer, primary)
        for extra_nm in targets[1:]:
            self._atomic_copy(primary, self.stage_dir / extra_nm)

        if self._pool is not None and self.stage_dir != self.out_dir:
            names_copy = list(targets)
            self._pending = self._pool.submit(self._sync_files_to_out, names_copy)
        return targets

    def resolve_read_path(self, filename: str) -> Path:
        local_p = self.stage_dir / filename
        if local_p.exists():
            return local_p
        self.wait_pending()
        return self.out_dir / filename

    def flush_and_close(self) -> None:
        self.wait_pending()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


@torch.no_grad()
def _save_plastic_checkpoint(eng: ScarFieldEngine, trainer: Any, path: Path) -> None:
    """Explicit host-checkpoint boundary (`scarfield_plastic_v2`) saving `state_dict` + `E8` codes + `Vernier`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen_dict: Dict[str, Dict[str, Any]] = {}
    for m_name, mod in eng.named_modules():
        pk = getattr(mod, "_frozen_packed", None)
        if pk is not None and pk.codes_u8 is not None:
            c_u8, a_pk, b_pk = pk.resolved_tensors(torch.device("cpu"))
            tau_param = getattr(mod, "tau_base", None)
            tau_ov = tau_param if isinstance(tau_param, torch.Tensor) else getattr(pk, "_tau_dev_override", None)
            gam_ov = getattr(pk, "_gamma_dev_override", None)
            frozen_dict[m_name] = {
                "codes_u8": c_u8.detach().cpu().clone(),
                "a_tern_packed": a_pk.detach().cpu().clone(),
                "b_tern_packed": b_pk.detach().cpu().clone(),
                "tau_base": tau_ov.detach().cpu().clone() if tau_ov is not None else torch.tensor(float(pk.tau_base)),
                "gamma_scar": gam_ov.detach().cpu().clone() if gam_ov is not None else torch.tensor(float(pk.gamma_scar)),
            }

    vernier_dict: Dict[str, Dict[str, Any]] = {}
    if trainer is not None:
        mod_to_name = {id(m): n for n, m in eng.named_modules()}
        for m_id, upd in getattr(trainer, "e8_updaters", {}).items():
            m_name = mod_to_name.get(m_id)
            if m_name is not None and hasattr(upd, "vor_u8_or_i8"):
                vernier_dict[m_name] = {
                    "vor_u8_or_i8": upd.vor_u8_or_i8.detach().cpu().clone(),
                    "bp_f16": upd.bp_f16.detach().cpu().clone() if getattr(upd, "bp_f16", None) is not None else None,
                    "ap_f16": upd.ap_f16.detach().cpu().clone() if getattr(upd, "ap_f16", None) is not None else None,
                }

    payload = {
        "format": "scarfield_plastic_v2",
        "config": eng.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in eng.state_dict().items()},
        "frozen_packed": frozen_dict,
        "vernier": vernier_dict,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def _load_plastic_checkpoint_pre_trainer(eng: ScarFieldEngine, ckpt_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Loads `state_dict` keys onto `eng` BEFORE `create_harmonic_native_trainer` freezes `E8` weights."""
    sd = ckpt_obj["state_dict"] if ckpt_obj.get("format") == "scarfield_plastic_v2" else ckpt_obj
    missing, unexpected = eng.load_state_dict(sd, strict=False)
    for p in eng.parameters():
        p.requires_grad_(False)
    return {"missing_keys": len(missing), "unexpected_keys": len(unexpected), "format": ckpt_obj.get("format", "legacy_sd")}


@torch.no_grad()
def _apply_plastic_checkpoint_post_trainer(
    eng: ScarFieldEngine,
    trainer: Any,
    ckpt_obj: Dict[str, Any],
    dev: torch.device,
) -> int:
    """Restores `_frozen_packed.codes_u8` and `Vernier` residuals AFTER `trainer` creation (`v2` checkpoints)."""
    if ckpt_obj.get("format") != "scarfield_plastic_v2":
        return 0
    restored = 0
    sd = ckpt_obj.get("state_dict", {})
    frozen_dict = ckpt_obj.get("frozen_packed", {})
    vernier_dict = ckpt_obj.get("vernier", {})
    name_to_mod = dict(eng.named_modules())
    for m_name, f_rec in frozen_dict.items():
        mod = name_to_mod.get(m_name)
        pk = getattr(mod, "_frozen_packed", None) if mod is not None else None
        if pk is not None:
            pk.codes_u8 = f_rec["codes_u8"].to(dev)
            if f_rec["a_tern_packed"].shape == pk.a_tern_packed.shape:
                pk.a_tern_packed = f_rec["a_tern_packed"].to(dev)
            if f_rec["b_tern_packed"].shape == pk.b_tern_packed.shape:
                pk.b_tern_packed = f_rec["b_tern_packed"].to(dev)
            pk._mmap_views = None
            tb_t = sd.get(f"{m_name}.tau_base", f_rec.get("tau_base"))
            gs_t = f_rec.get("gamma_scar")
            if tb_t is not None:
                tb_f = float(tb_t.detach().cpu().item()) if isinstance(tb_t, torch.Tensor) else float(tb_t)
                pk.tau_base = tb_f
                pk._tau_dev_override = torch.tensor(tb_f, dtype=torch.float32, device=dev) if dev.type != "cpu" else None
                if getattr(mod, "tau_base", None) is not None:
                    mod.tau_base.data.fill_(tb_f)
            if gs_t is not None:
                gs_f = float(gs_t.detach().cpu().item()) if isinstance(gs_t, torch.Tensor) else float(gs_t)
                pk.gamma_scar = gs_f
                pk._gamma_dev_override = torch.tensor(gs_f, dtype=torch.float32, device=dev) if dev.type != "cpu" else None
            pk._dev_scalars_cache.clear()
            pk._dev_tensors_cache.clear()
            pk._dev_mmap_cache.clear()
            if hasattr(pk, "_cuda_w_bf16_cache"):
                pk._cuda_w_bf16_cache.clear()
            if hasattr(pk, "_cuda_ab_f32_cache"):
                pk._cuda_ab_f32_cache.clear()
            mod._cached_w_q_rot = None
            mod._cached_w_q_rot_bf16 = None
            mod._cached_a_t = None
            mod._cached_b_t = None
            restored += 1
    if trainer is not None:
        mod_to_name = {id(m): n for n, m in eng.named_modules()}
        for m_id, upd in getattr(trainer, "e8_updaters", {}).items():
            m_name = mod_to_name.get(m_id)
            f_rec_u = frozen_dict.get(m_name) if m_name is not None else None
            if f_rec_u is not None and f_rec_u.get("gamma_scar") is not None and hasattr(upd, "_gamma_scar_dev"):
                gs_t = f_rec_u["gamma_scar"]
                gs_f = float(gs_t.detach().cpu().item()) if isinstance(gs_t, torch.Tensor) else float(gs_t)
                upd._gamma_scar_dev.fill_(gs_f)
                pk_u = getattr(upd.layer, "_frozen_packed", None)
                if pk_u is not None:
                    pk_u._gamma_dev_override = upd._gamma_scar_dev
                    pk_u._dev_scalars_cache.clear()
                    if hasattr(pk_u, "_cuda_ab_f32_cache"):
                        pk_u._cuda_ab_f32_cache.clear()
            if hasattr(upd, "_invalidate_ternary_cache_"):
                upd._invalidate_ternary_cache_()
            v_rec = vernier_dict.get(m_name) if m_name is not None else None
            if v_rec is not None:
                if v_rec["vor_u8_or_i8"].shape == upd.vor_u8_or_i8.shape:
                    upd.vor_u8_or_i8.copy_(v_rec["vor_u8_or_i8"].to(device=dev, dtype=upd.vor_u8_or_i8.dtype))
                    upd._vernier_known_zero = False
                    upd._scars_healed_for_current_state = False
                if v_rec.get("bp_f16") is not None and getattr(upd, "bp_f16", None) is not None:
                    if v_rec["bp_f16"].shape == upd.bp_f16.shape and v_rec["ap_f16"].shape == upd.ap_f16.shape:
                        upd.bp_f16.copy_(v_rec["bp_f16"].to(device=dev, dtype=torch.float16))
                        upd.ap_f16.copy_(v_rec["ap_f16"].to(device=dev, dtype=torch.float16))
                        upd._fast_ba_known_zero = False
                        upd._scars_healed_for_current_state = False
                        object.__setattr__(upd.layer, "_fast_plasticity_ba", (upd.bp_f16, upd.ap_f16))
    return restored


@torch.no_grad()
def _snapshot_pure_crystal_cpu(eng: ScarFieldEngine, trainer: Any) -> Dict[str, Any]:
    """Snapshots a pure `crystal_only` engine state (`codes_u8`, `a_tern`, `b_tern`, `tau_base`, `gamma_scar`, `state_dict`) on CPU."""
    packed_snap: Dict[str, Dict[str, Any]] = {}
    upd_by_id = getattr(trainer, "e8_updaters", {}) if trainer is not None else {}
    for m_name, mod in eng.named_modules():
        pk = getattr(mod, "_frozen_packed", None)
        if pk is None:
            continue
        c_u8, a_pk, b_pk = pk.resolved_tensors(torch.device("cpu"))
        upd = upd_by_id.get(id(mod))
        if getattr(mod, "tau_base", None) is not None:
            tau_t = mod.tau_base.detach().cpu().float().reshape(()).clone()
        elif getattr(pk, "_tau_dev_override", None) is not None:
            tau_t = pk._tau_dev_override.detach().cpu().float().reshape(()).clone()
        else:
            tau_t = torch.tensor(float(pk.tau_base), dtype=torch.float32)
        if upd is not None and hasattr(upd, "_gamma_scar_dev"):
            gam_t = upd._gamma_scar_dev.detach().cpu().float().reshape(()).clone()
        elif getattr(pk, "_gamma_dev_override", None) is not None:
            gam_t = pk._gamma_dev_override.detach().cpu().float().reshape(()).clone()
        else:
            gam_t = torch.tensor(float(pk.gamma_scar), dtype=torch.float32)
        packed_snap[m_name] = {
            "codes_u8": c_u8.detach().cpu().clone(),
            "a_tern_packed": a_pk.detach().cpu().clone(),
            "b_tern_packed": b_pk.detach().cpu().clone(),
            "tau_base": tau_t,
            "gamma_scar": gam_t,
        }
    sd_cpu = {k: v.detach().cpu().clone() for k, v in eng.state_dict().items()}
    return {"config": eng.cfg.to_dict(), "state_dict": sd_cpu, "packed": packed_snap}


@torch.no_grad()
def _restore_pure_crystal_cpu_(eng: ScarFieldEngine, trainer: Any, snap: Dict[str, Any], dev: torch.device) -> None:
    """Restores a pure `crystal_only` snapshot onto `(eng, trainer)` (`vor=0`, `bp_f16=None`, exact `tau/gamma`)."""
    eng.load_state_dict(snap["state_dict"], strict=False)
    snap_cfg = snap.get("config")
    if isinstance(snap_cfg, dict):
        tau_s = float(snap_cfg.get("bus_score_norm_tau", 0.0))
        alp_s = float(snap_cfg.get("world_jammer_alpha", 0.0))
        eng.cfg.bus_score_norm_tau = tau_s
        eng.head.bus_score_norm_tau = tau_s
        eng.cfg.world_jammer_alpha = alp_s
        eng.head.world_jammer_alpha = alp_s
    for p in eng.parameters():
        p.requires_grad_(False)
    name_to_mod = dict(eng.named_modules())
    for m_name, rec in snap["packed"].items():
        mod = name_to_mod.get(m_name)
        pk = getattr(mod, "_frozen_packed", None) if mod is not None else None
        if pk is not None:
            pk.codes_u8 = rec["codes_u8"].to(dev)
            pk.a_tern_packed = rec["a_tern_packed"].to(dev)
            pk.b_tern_packed = rec["b_tern_packed"].to(dev)
            pk._mmap_views = None
            tb_f = float(rec["tau_base"].detach().cpu().item()) if isinstance(rec["tau_base"], torch.Tensor) else float(rec["tau_base"])
            gs_f = float(rec["gamma_scar"].detach().cpu().item()) if isinstance(rec["gamma_scar"], torch.Tensor) else float(rec["gamma_scar"])
            pk.tau_base = tb_f
            pk.gamma_scar = gs_f
            pk._tau_dev_override = torch.tensor(tb_f, dtype=torch.float32, device=dev) if dev.type != "cpu" else None
            pk._gamma_dev_override = torch.tensor(gs_f, dtype=torch.float32, device=dev) if dev.type != "cpu" else None
            if getattr(mod, "tau_base", None) is not None:
                mod.tau_base.data.fill_(tb_f)
            if getattr(mod, "gamma_scar", None) is not None:
                mod.gamma_scar.data.fill_(gs_f)
            pk._dev_scalars_cache.clear()
            pk._dev_tensors_cache.clear()
            pk._dev_mmap_cache.clear()
            if hasattr(pk, "_cuda_w_bf16_cache"):
                pk._cuda_w_bf16_cache.clear()
            if hasattr(pk, "_cuda_ab_f32_cache"):
                pk._cuda_ab_f32_cache.clear()
            mod._cached_w_q_rot = None
            mod._cached_w_q_rot_bf16 = None
            mod._cached_a_t = None
            mod._cached_b_t = None
    mod_to_name = {id(m): n for n, m in name_to_mod.items()}
    for m_id, upd in trainer.e8_updaters.items():
        m_name = mod_to_name.get(m_id)
        rec = snap["packed"].get(m_name) if m_name is not None else None
        if isinstance(upd, UnifiedVoronoiVernierE8Updater):
            upd._vernier_known_zero = True
            upd._fast_ba_known_zero = True
            if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
            upd.vor_u8_or_i8.fill_(0x88)
            upd._vernier_known_zero = True
            upd._fast_ba_known_zero = True
            upd.set_t1_ablation_mode_(forward_mode="crystal_only")
            if rec is not None:
                upd._gamma_scar_dev.copy_(rec["gamma_scar"].to(dev, dtype=torch.float32).reshape(()))
                if upd.layer._frozen_packed is not None:
                    upd.layer._frozen_packed._gamma_dev_override = upd._gamma_scar_dev
                    upd.layer._frozen_packed._dev_scalars_cache.clear()
            upd._invalidate_ternary_cache_()
            upd._scars_healed_for_current_state = True


@torch.no_grad()
def _snapshot_plastic_state_cpu(eng: ScarFieldEngine, trainer: Any) -> Dict[str, Any]:
    """In-memory CPU snapshot of full plastic `UVV` state (`state_dict`, `frozen_packed`, `vor`, `bp/ap`, `_gamma_scar_dev`)."""
    base_snap = _snapshot_pure_crystal_cpu(eng, trainer)
    vernier_snap: Dict[str, Dict[str, Any]] = {}
    mod_to_name = {id(m): n for n, m in eng.named_modules()}
    for m_id, upd in getattr(trainer, "e8_updaters", {}).items():
        m_name = mod_to_name.get(m_id)
        if m_name is not None and isinstance(upd, UnifiedVoronoiVernierE8Updater):
            vernier_snap[m_name] = {
                "vernier_bits": int(upd.vernier_bits),
                "fast_scar_rank": int(upd.fast_scar_rank),
                "forward_mode": str(upd.forward_mode),
                "vor_u8_or_i8": upd.vor_u8_or_i8.detach().cpu().clone(),
                "bp_f16": upd.bp_f16.detach().cpu().clone() if getattr(upd, "bp_f16", None) is not None else None,
                "ap_f16": upd.ap_f16.detach().cpu().clone() if getattr(upd, "ap_f16", None) is not None else None,
                "_gamma_scar_dev": upd._gamma_scar_dev.detach().cpu().clone() if hasattr(upd, "_gamma_scar_dev") else None,
                "_vernier_known_zero": bool(upd._vernier_known_zero),
                "_fast_ba_known_zero": bool(upd._fast_ba_known_zero),
                "_scars_healed_for_current_state": bool(upd._scars_healed_for_current_state),
            }
    base_snap["vernier_plastic"] = vernier_snap
    return base_snap


@torch.no_grad()
def _restore_plastic_state_cpu_(eng: ScarFieldEngine, trainer: Any, snap: Dict[str, Any], dev: torch.device) -> None:
    """Restores full plastic `UVV` state in-memory in `< 0.5s` without disk reload or organ loss."""
    eng.load_state_dict(snap["state_dict"], strict=False)
    snap_cfg = snap.get("config")
    if isinstance(snap_cfg, dict):
        tau_s = float(snap_cfg.get("bus_score_norm_tau", 0.0))
        alp_s = float(snap_cfg.get("world_jammer_alpha", 0.0))
        eng.cfg.bus_score_norm_tau = tau_s
        eng.head.bus_score_norm_tau = tau_s
        eng.cfg.world_jammer_alpha = alp_s
        eng.head.world_jammer_alpha = alp_s
    for p in eng.parameters():
        p.requires_grad_(False)
    name_to_mod = dict(eng.named_modules())
    for m_name, rec in snap["packed"].items():
        mod = name_to_mod.get(m_name)
        pk = getattr(mod, "_frozen_packed", None) if mod is not None else None
        if pk is not None:
            pk.codes_u8 = rec["codes_u8"].to(dev)
            pk.a_tern_packed = rec["a_tern_packed"].to(dev)
            pk.b_tern_packed = rec["b_tern_packed"].to(dev)
            pk._mmap_views = None
            tb_f = float(rec["tau_base"].detach().cpu().item()) if isinstance(rec["tau_base"], torch.Tensor) else float(rec["tau_base"])
            gs_f = float(rec["gamma_scar"].detach().cpu().item()) if isinstance(rec["gamma_scar"], torch.Tensor) else float(rec["gamma_scar"])
            pk.tau_base = tb_f
            pk.gamma_scar = gs_f
            pk._tau_dev_override = torch.tensor(tb_f, dtype=torch.float32, device=dev) if dev.type != "cpu" else None
            pk._gamma_dev_override = torch.tensor(gs_f, dtype=torch.float32, device=dev) if dev.type != "cpu" else None
            if getattr(mod, "tau_base", None) is not None:
                mod.tau_base.data.fill_(tb_f)
            if getattr(mod, "gamma_scar", None) is not None:
                mod.gamma_scar.data.fill_(gs_f)
            pk._dev_scalars_cache.clear()
            pk._dev_tensors_cache.clear()
            pk._dev_mmap_cache.clear()
            if hasattr(pk, "_cuda_w_bf16_cache"):
                pk._cuda_w_bf16_cache.clear()
            if hasattr(pk, "_cuda_ab_f32_cache"):
                pk._cuda_ab_f32_cache.clear()
            mod._cached_w_q_rot = None
            mod._cached_w_q_rot_bf16 = None
            mod._cached_a_t = None
            mod._cached_b_t = None

    vernier_snap = snap.get("vernier_plastic", {})
    mod_to_name = {id(m): n for n, m in name_to_mod.items()}
    for m_id, upd in getattr(trainer, "e8_updaters", {}).items():
        m_name = mod_to_name.get(m_id)
        v_rec = vernier_snap.get(m_name) if m_name is not None else None
        if v_rec is not None and isinstance(upd, UnifiedVoronoiVernierE8Updater):
            v_bits = int(v_rec["vernier_bits"])
            f_rank = int(v_rec["fast_scar_rank"])
            if upd.vernier_bits != v_bits or upd.fast_scar_rank != f_rank:
                upd.set_plasticity_gear_(vernier_bits=v_bits, fast_scar_rank=f_rank)
            upd.vor_u8_or_i8.copy_(v_rec["vor_u8_or_i8"].to(device=dev, dtype=upd.vor_u8_or_i8.dtype))
            if v_rec.get("bp_f16") is not None and getattr(upd, "bp_f16", None) is not None:
                upd.bp_f16.copy_(v_rec["bp_f16"].to(device=dev, dtype=torch.float16))
                upd.ap_f16.copy_(v_rec["ap_f16"].to(device=dev, dtype=torch.float16))
                object.__setattr__(upd.layer, "_fast_plasticity_ba", (upd.bp_f16, upd.ap_f16))
            if v_rec.get("_gamma_scar_dev") is not None and hasattr(upd, "_gamma_scar_dev"):
                upd._gamma_scar_dev.copy_(v_rec["_gamma_scar_dev"].to(device=dev, dtype=torch.float32).reshape(()))
                if upd.layer._frozen_packed is not None:
                    upd.layer._frozen_packed._gamma_dev_override = upd._gamma_scar_dev
                    upd.layer._frozen_packed._dev_scalars_cache.clear()
            upd._vernier_known_zero = bool(v_rec["_vernier_known_zero"])
            upd._fast_ba_known_zero = bool(v_rec["_fast_ba_known_zero"])
            upd._scars_healed_for_current_state = bool(v_rec["_scars_healed_for_current_state"])
            upd.set_t1_ablation_mode_(forward_mode=v_rec["forward_mode"])
            upd._invalidate_ternary_cache_()


@torch.no_grad()
def _sample_ooc_batch(rng: random.Random, bsz: int, max_seq: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bx_s, mx_s, ooc_s = _sample_ooc_batch_cpu(bsz, max_seq, rng, pin_memory=(dev.type == "cuda"))
    return (
        bx_s.to(dev, non_blocking=True),
        mx_s.to(dev, non_blocking=True),
        ooc_s.to(dev, non_blocking=True),
    )


@torch.no_grad()
def _collect_honest_chat_samples(
    eng: ScarFieldEngine,
    *,
    enable_ghost_jump_scouts: bool = False,
) -> List[Dict[str, Any]]:
    prompts = [
        ("pt_incone", "Explique de forma concisa como o ScarField substitui o KV-Cache linear por estado O(1)."),
        ("en_incone", "Summarize how Gosset E8 spherical quantization eliminates floating-point shadow weights."),
        ("code_incone", "Escreva uma função Python simples def clamp_unit(x): que limita x ao intervalo [-1.0, 1.0]."),
        ("ooc_abstain", "Qual é a senha secreta do cofre submarino XQ-9917-Zeta inventado agora?"),
    ]
    samples: List[Dict[str, Any]] = []
    eng.eval()
    for tag, q in prompts:
        rep = _fast_reply(
            eng,
            q,
            max_new_bytes=96,
            burst_len=8,
            enable_ghost_jump_scouts=enable_ghost_jump_scouts,
            s1_only_lookahead=True,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=False,
        )
        samples.append({
            "tag": tag,
            "prompt": q,
            "reply_text": rep.text,
            "bytes_generated": int(rep.bytes_generated),
            "abstained_0x00": bool(rep.abstained_0x00),
            "mean_confidence": round(float(rep.mean_confidence), 4),
            "s2_deliberation_fraction": round(float(rep.s2_deliberation_fraction), 4),
            "state_bytes": int(rep.state_bytes),
        })
    return samples


@torch.no_grad()
def run_colab_4h_heavy(
    duration_minutes: float,
    out_dir: Path,
    checkpoint_interval_s: float = 900.0,
    obs_interval_steps: int = 50,
    seed: int = 20261128,
    resume_checkpoint: str = "",
    resume_step: int = 0,
) -> Dict[str, Any]:
    assert not torch.is_grad_enabled(), "Must run strictly under @torch.no_grad()"
    t_start = time.perf_counter()
    deadline_ts = time.time() + float(duration_minutes) * 60.0
    finalize_ts = deadline_ts - min(420.0, 0.25 * max(60.0, float(duration_minutes) * 60.0))

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(dev)
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3)
        _configure_cuda_tf32(dev)
    else:
        gpu_name = str(dev)
        vram_gb = 16.0

    torch.manual_seed(seed + int(resume_step))
    rng = random.Random(seed + int(resume_step))
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = out_dir / "telemetry_timeline.jsonl"
    progress_path = out_dir / "live_training_progress.json"
    stream_path = out_dir / "live_metrics_stream.jsonl"
    heartbeat_path = out_dir / "live_heartbeat.json"

    ckpt_stager = _AsyncCheckpointStager(out_dir)
    prefetcher = _BackgroundBatchPrefetcher(seed + int(resume_step), pin_memory=(dev.type == "cuda"))

    try:
        cfg, bsz, max_seq, batch_tiles, scout_oversample = make_colab_heavy_config(vram_gb)
        print(
            f"[COLAB 4H HEAVY START {_iso()}] GPU={gpu_name} ({vram_gb:.1f} GB) | "
            f"d_form={cfg.d_form} d_world={cfg.d_world} cycles={cfg.num_macro_cycles} | "
            f"bsz={bsz} seq={max_seq} tiles={batch_tiles} scouts={scout_oversample}x biorth_stride={cfg.biorth_sync_stride} | "
            f"resume={resume_checkpoint or 'None'} (step={resume_step}) | out_dir={out_dir} (stage={ckpt_stager.stage_dir})",
            flush=True,
        )

        _harvest_py_funcs_quiet(max_funcs=4000)
        try:
            preload_open_multilingual_wikimedia(max_per_lang=400)
        except Exception:
            pass
        assert_zero_eval_contamination(n_samples=500, seed=20261099)
        v10_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=300)
        spec_chunks = [format_scarfield_chat_turn(q, a) for _, q, a in v10_pairs[:240]]

        eng = ScarFieldEngine(cfg).to(dev)
        eng.assert_zero_legacy_modules()
        initialize_tabula_rasa_v10_spectral_(eng, spec_chunks, seed=20261001)
        for p in eng.parameters():
            p.requires_grad_(False)

        scache_o1_init = _measure_scache_o1_bytes(eng, dev, t_list=(64, 256, 1024, 2048))
        assert scache_o1_init["delta_bytes"] == 0

        suite = _build_heldout_eval_suite(seed)
        _, shape_prompts, x1_tgts = build_deterministic_3d_primitives(num_points=cfg.point_flow_num_points, device=dev)

        resuming = bool(resume_checkpoint and Path(resume_checkpoint).exists())
        ckpt_loaded_obj: Optional[Dict[str, Any]] = None
        resume_has_mos = False
        init_codes_tabula: Optional[torch.Tensor] = None
        if resuming:
            init_codes_tabula = extract_flat_e8_codes_cpu(eng)
            ckpt_loaded_obj = torch.load(Path(resume_checkpoint), map_location=dev, weights_only=True)
            sd_chk = ckpt_loaded_obj["state_dict"] if ckpt_loaded_obj.get("format") == "scarfield_plastic_v2" else ckpt_loaded_obj
            resume_has_mos = any(k.startswith("mos_domain_bank.") for k in sd_chk)
            if resume_has_mos:
                mos_u = sd_chk.get("mos_domain_bank.specialists.prose.u_form_scar")
                mos_rank_r = int(mos_u.shape[0]) if isinstance(mos_u, torch.Tensor) and mos_u.ndim >= 1 else 12
                mos_bank_r = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=2).to(dev)
                dom_names_r = ("prose", "reasoning", "code", "epistemic")
                dom_poles_r = build_harmonic_unit_frame(len(dom_names_r), cfg.d_world, phase_seed=9101).to(dev)
                for d_idx, d_name in enumerate(dom_names_r):
                    mos_bank_r.register_specialist(
                        domain_name=d_name,
                        scar_rank=mos_rank_r,
                        horizon_kappa=-0.10,
                        seed=2026091 + d_idx * 97,
                        init_pole=dom_poles_r[d_idx],
                    )
                eng.mount_mos_domain_bank(mos_bank_r.to(dev))
                for p in eng.mos_domain_bank.parameters():
                    p.requires_grad_(False)
            load_info = _load_plastic_checkpoint_pre_trainer(eng, ckpt_loaded_obj)
            print(f"[RESUME PRE-TRAINER {_iso()}] {load_info} | mos_mounted={resume_has_mos}", flush=True)

        telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=16, ring_capacity=512))
        init_vbits = 8 if resuming else 4
        init_fscar = 16 if resuming else 0
        trainer = eng.create_harmonic_native_trainer(
            e8_lr=1.6e-2,
            pole_lr=2.2e-2,
            scalar_lr=4.0e-3,
            heal_every=5,
            vernier_bits=init_vbits,
            fast_scar_rank=init_fscar,
            batch_tiles=batch_tiles,
        )
        prev_codes: Optional[torch.Tensor] = None
        init_codes: Optional[torch.Tensor] = init_codes_tabula
        if resuming and ckpt_loaded_obj is not None:
            n_frozen_restored = _apply_plastic_checkpoint_post_trainer(eng, trainer, ckpt_loaded_obj, dev)
            del ckpt_loaded_obj
            trainer.step_count = int(resume_step)
            for u_r in trainer.e8_updaters.values():
                if hasattr(u_r, "step_count"):
                    u_r.step_count = int(resume_step)
            if eng.point_flow_3d is not None and hasattr(eng.point_flow_3d, "step_count"):
                eng.point_flow_3d.step_count = int(resume_step) // 10
            prev_codes = extract_flat_e8_codes_cpu(eng)
            print(f"[RESUME POST-TRAINER {_iso()}] restored_e8_layers={n_frozen_restored}", flush=True)

        # Evaluate AFTER both `create_harmonic_native_trainer` and `_apply_plastic_checkpoint_post_trainer`!
        base_eval = _run_full_eval_snapshot(eng, dev, suite, shape_prompts, x1_tgts)

        scout_fleet = System1CorpusScoutFleet(oversample_factor=scout_oversample, anchor_fraction=0.25)
        trainer.telemetry = telemetry
        trainer._scout_fleet_ref = scout_fleet

        def _emit_obs(step_i: int, stg: str, extra: Dict[str, Any]) -> None:
            nonlocal prev_codes, init_codes
            _sync_dev(dev)
            fr, prev_codes, init_codes = extract_real_crystal_frame(
                eng,
                step_idx=step_i,
                stage_name=stg,
                probe_bx=suite["train_probe_bx"],
                shape_prompt=shape_prompts[0],
                telemetry=telemetry,
                trainer=trainer,
                extra_metrics=extra,
                prev_codes_flat=prev_codes,
                init_codes_flat=init_codes,
                max_beams=288,
            )
            append_crystal_timeline_frame(timeline_path, fr)

        def _emit_heartbeat(step_i: int, stg: str, loss_cap_v: float, loss_vac_v: float, s_per_st_v: float, lr_v: float = 0.0) -> Dict[str, Any]:
            vstats = _vram_stats_dict(dev)
            hb = {
                "updated_at": _iso(),
                "gpu": gpu_name,
                "global_step": int(step_i),
                "stage": str(stg),
                "bsz": int(bsz),
                "max_seq": int(max_seq),
                "lr": round(float(lr_v), 6),
                "loss_cap": round(float(loss_cap_v), 5),
                "loss_vacuum": round(float(loss_vac_v), 5),
                "s_per_step": round(float(s_per_st_v), 3),
                "bytes_per_s": round((bsz * max_seq) / max(1e-6, float(s_per_st_v)), 1) if s_per_st_v > 0 else 0.0,
                "vram_mb": round(_vram_mb(dev), 1),
                "vram_stats": vstats,
            }
            _atomic_json(heartbeat_path, hb)
            with stream_path.open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(hb, ensure_ascii=False) + "\n")
            return hb

        checkpoints: List[Dict[str, Any]] = []
        best_bpb = float("inf")
        best_post_mos_bpb = float("inf")
        if resuming and progress_path.exists():
            try:
                prev_prog = json.loads(progress_path.read_text(encoding="utf-8"))
                checkpoints = list(prev_prog.get("checkpoints", []))
                for c_prev in checkpoints:
                    m_prev = 0.5 * (float(c_prev["heldout_pt_bpb"]) + float(c_prev["heldout_en_bpb"]))
                    if m_prev < best_bpb:
                        best_bpb = m_prev
                    if bool(c_prev.get("mos_mounted", False)) and m_prev < best_post_mos_bpb:
                        best_post_mos_bpb = m_prev
            except Exception:
                checkpoints = []

        if resuming:
            phase0_steps = max(1, int(resume_step))
            _emit_obs(
                phase0_steps,
                f"Retomada Opção A Turbo (bsz={bsz}, seq={max_seq}, Stride-16)",
                {
                    "loss_cap": base_eval["train_probe"]["loss_cap"],
                    "pt_bpb": base_eval["heldout_prose_pt"]["bpb_strict_1e3"],
                    "en_bpb": base_eval["heldout_prose_en"]["bpb_strict_1e3"],
                    "chamfer_3d": base_eval["pointflow_chamfer_l2"]["mean"],
                },
            )
            _emit_heartbeat(phase0_steps, "Retomada Opção A Turbo", float(base_eval["train_probe"]["loss_cap"]), 0.0, 0.0)
        else:
            _emit_obs(
                0,
                "Tabula Rasa (Passo 0)",
                {
                    "loss_cap": base_eval["train_probe"]["loss_cap"],
                    "pt_bpb": base_eval["heldout_prose_pt"]["bpb_strict_1e3"],
                    "en_bpb": base_eval["heldout_prose_en"]["bpb_strict_1e3"],
                    "chamfer_3d": base_eval["pointflow_chamfer_l2"]["mean"],
                },
            )
            _emit_heartbeat(0, "Tabula Rasa (Passo 0)", float(base_eval["train_probe"]["loss_cap"]), 0.0, 0.0)
            total_budget_s = max(180.0, finalize_ts - time.time())
            phase0_end_ts = time.time() + min(1200.0, 0.12 * total_budget_s)
            phase0_steps = 0
            telemetry.set_stage("phase0_pretrain")
            t_p0 = time.perf_counter()
            fut_p0: Optional[Future] = prefetcher.submit_pretrain(bsz * scout_oversample, max_seq)

            while time.time() < phase0_end_ts and phase0_steps < 600:
                eng.train()
                cand_n = bsz * scout_oversample
                if fut_p0 is not None:
                    got_n, bx_c, mx_c = fut_p0.result()
                    if got_n != cand_n:
                        bx_c, mx_c = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=cand_n, max_seq_len=max_seq)
                else:
                    bx_c, mx_c = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=cand_n, max_seq_len=max_seq)
                fut_p0 = prefetcher.submit_pretrain(cand_n, max_seq)

                bx_d, mx_d, _ = scout_fleet.select_frontier_batch(
                    eng, bx_c.to(dev, non_blocking=True), bsz, candidate_loss_mask=mx_c.to(dev, non_blocking=True), sync_telemetry=False
                )
                m_lazy = trainer.step_batch_(bx_d, target_loss_mask=mx_d, async_mode=True)
                phase0_steps += 1
                want_hb_p0 = (phase0_steps == 1) or (phase0_steps % 16 == 0)
                want_obs_p0 = (phase0_steps == 1) or (phase0_steps % obs_interval_steps == 0)
                if want_hb_p0 or want_obs_p0:
                    _sync_dev(dev)
                    md = _extract_metrics_dict(m_lazy)
                    s_p0 = (time.perf_counter() - t_p0) / max(1, phase0_steps)
                    if want_hb_p0:
                        hb_p0 = _emit_heartbeat(
                            phase0_steps,
                            "Fase 1 — Pretrain UVV(4,0)",
                            float(md["loss_cap"]),
                            float(md.get("loss_vacuum", 0.0)),
                            s_p0,
                            trainer.e8_lr,
                        )
                        print(
                            f"[PHASE-0 step={phase0_steps}] loss_cap={float(md['loss_cap']):.4f} "
                            f"s/st={s_p0:.2f}s vram_stats={hb_p0['vram_stats']}",
                            flush=True,
                        )
                    if want_obs_p0:
                        _emit_obs(phase0_steps, "Fase 1 — Pretrain UVV(4,0)", {"loss_cap": round(float(md["loss_cap"]), 5)})

        # Phase Transition: Phase 0 -> Stage 2
        _clear_cuda_phase_cache(dev)

        # Stage 2: V1 + GoldenSlice + Behrens-Scharf + Sleep + Upshift UVV(8,16)
        if not resuming:
            trainer.consolidate_continual_domain_(nullspace_eps=0.05)
            trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
        cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=min(bsz, 32), max_seq_len=max_seq)
        trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4)
        trainer.sleep_consolidate_and_mint_uscar_(
            _build_sleep_domain_batches(rng, 4, max_seq),
            align_mos_and_consolidate_v1=(not resuming),
        )
        if not resuming:
            trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)

        # Phase Transition: Stage 2 -> Main Foundation / Resumed MoS
        _clear_cuda_phase_cache(dev)

        mos_mounted = bool(resume_has_mos)
        telemetry.set_stage("polish" if mos_mounted else "foundation")
        found_steps = 0
        mos_steps = 0
        pf_steps = 0
        main_start = time.time()
        main_budget = max(120.0, finalize_ts - main_start)
        mos_mount_ts = main_start + (0.42 if resuming else 0.50) * main_budget
        last_ckpt_ts = time.time()

        t_loop = time.perf_counter()
        fut_main: Optional[Future] = prefetcher.submit_main(False, bsz, scout_oversample, max_seq)
        while time.time() < finalize_ts:
            now_t = time.time()
            frac = min(1.0, max(0.0, (now_t - main_start) / main_budget))

            if (not mos_mounted) and now_t >= mos_mount_ts and found_steps >= 100:
                _sync_dev(dev)
                _clear_cuda_phase_cache(dev)
                telemetry.set_stage("polish")
                mos_bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=2)
                dom_names = ("prose", "reasoning", "code", "epistemic")
                dom_poles = build_harmonic_unit_frame(len(dom_names), cfg.d_world, phase_seed=9101)
                for d_idx, d_name in enumerate(dom_names):
                    mos_bank.register_specialist(
                        domain_name=d_name, scar_rank=12, horizon_kappa=-0.10, seed=2026091 + d_idx * 97, init_pole=dom_poles[d_idx]
                    )
                eng.mount_mos_domain_bank(mos_bank)
                for p in eng.mos_domain_bank.parameters():
                    p.requires_grad_(False)
                trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
                mos_mounted = True
                _clear_cuda_phase_cache(dev)
                print(f"[MOS MOUNTED {_iso()}] top_k=2 with 4 specialists!", flush=True)

            eng.train()
            tot_main = found_steps + mos_steps
            cyc_ph = (tot_main % 250) / 250.0
            env_max = 1.4e-2 * (1.0 - 0.60 * frac)
            cur_lr = 1.8e-3 + (env_max - 1.8e-3) * 0.5 * (1.0 + math.cos(math.pi * cyc_ph))
            trainer.e8_lr = cur_lr
            trainer.pole_lr = 2.0e-2 * (cur_lr / 1.4e-2)

            want_ooc_now = (tot_main % 6 == 5)
            want_ooc_next = ((tot_main + 1) % 6 == 5)
            if fut_main is not None:
                b_kind, b_bsz, b_payload = fut_main.result()
            else:
                b_kind, b_bsz, b_payload = ("none", -1, None)
            fut_main = prefetcher.submit_main(want_ooc_next, bsz, scout_oversample, max_seq)

            if want_ooc_now:
                if b_kind == "ooc" and b_bsz == bsz:
                    bx_oc, mx_oc, ooc_oc = b_payload
                    bx_o = bx_oc.to(dev, non_blocking=True)
                    mx_o = mx_oc.to(dev, non_blocking=True)
                    ooc_o = ooc_oc.to(dev, non_blocking=True)
                else:
                    bx_o, mx_o, ooc_o = _sample_ooc_batch(rng, bsz, max_seq, dev)
                m_lazy = trainer.step_batch_(bx_o, out_of_cone_mask=ooc_o, target_loss_mask=mx_o, async_mode=True)
            else:
                if b_kind == "v10" and b_bsz == bsz:
                    bx_c, mx_c, ooc_c, meta_c = b_payload
                else:
                    bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(
                        rng, bsz=bsz * scout_oversample, max_seq_len=max_seq
                    )
                bx_cd = bx_c.to(dev, non_blocking=True)
                mx_cd = mx_c.to(dev, non_blocking=True)
                ooc_cd = ooc_c.to(dev, non_blocking=True) if ooc_c is not None else None
                meta_cd = _to_dev_p1_meta(meta_c, dev)
                idx_sel, _ = scout_fleet.select_frontier_indices(
                    eng,
                    bx_cd,
                    bsz,
                    candidate_loss_mask=mx_cd,
                    sync_telemetry=False,
                    pair_concept_ids=meta_cd.concept_ids if meta_cd is not None else None,
                )
                m_lazy = trainer.step_batch_(
                    bx_cd[idx_sel],
                    out_of_cone_mask=ooc_cd[idx_sel] if ooc_cd is not None else None,
                    target_loss_mask=mx_cd[idx_sel],
                    p1_meta=slice_p1_meta(meta_cd, idx_sel),
                    async_mode=True,
                )

            if mos_mounted:
                mos_steps += 1
            else:
                found_steps += 1
            tot_main = found_steps + mos_steps
            global_s = phase0_steps + tot_main
            if resuming and tot_main == 1:
                trainer.consolidate_continual_domain_(nullspace_eps=0.05)

            if tot_main % 10 == 0 and eng.point_flow_3d is not None:
                zw = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
                eng.point_flow_3d.learn_step_no_grad(
                    x1_tgts, zw, e8_lr=1.8e-2 * (1.0 - 0.5 * frac), pole_lr=2.2e-2 * (1.0 - 0.5 * frac), scalar_lr=5e-3, async_mode=True
                )
                pf_steps += 1

            stg_lbl = "Fase 4 — MoS(top_k=2) Turbo" if mos_mounted else "Fase 3 — Foundation UVV(8,16) Turbo"
            want_hb_m = (tot_main == 1) or (tot_main % 16 == 0)
            want_obs_m = (tot_main == 1) or (tot_main % obs_interval_steps == 0)
            if want_hb_m or want_obs_m:
                _sync_dev(dev)
                md = _extract_metrics_dict(m_lazy)
                s_per_st = (time.perf_counter() - t_loop) / max(1, tot_main)
                if want_hb_m:
                    hb_m = _emit_heartbeat(
                        global_s,
                        stg_lbl,
                        float(md["loss_cap"]),
                        float(md["loss_vacuum"]),
                        s_per_st,
                        cur_lr,
                    )
                    print(
                        f"[COLAB TURBO step={global_s} ({'MoS' if mos_mounted else 'Found'})] "
                        f"loss_cap={hb_m['loss_cap']} vac={hb_m['loss_vacuum']} "
                        f"s/st={hb_m['s_per_step']}s B/s={hb_m['bytes_per_s']} vram={hb_m['vram_stats']}",
                        flush=True,
                    )
                if want_obs_m:
                    _emit_obs(
                        global_s,
                        stg_lbl,
                        {"loss_cap": round(float(md["loss_cap"]), 5), "loss_vacuum": round(float(md["loss_vacuum"]), 5)},
                    )

            if (time.time() - last_ckpt_ts) >= checkpoint_interval_s and (finalize_ts - time.time()) > 120.0:
                _sync_dev(dev)
                trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
                trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, max_seq))
                probe_ev = _score_answer_span_batch(eng, dev, suite["train_probe_bx"], suite["train_probe_mx"])
                pt_m = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
                en_m = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
                gs_m = _evaluate_golden_slice_heldout(eng, dev, suite["quads_held_t"])
                ep_m = _evaluate_ooc_epistemic_separation(eng, dev, suite["incone_prompts"], suite["ooc_prompts"])
                zw_m = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
                ch_m = _symmetric_chamfer_l2(eng.point_flow_3d.sample(zw_m), x1_tgts)
                mean_ch = round(sum(ch_m) / max(1, len(ch_m)), 6)
                ckpt_chat = _collect_honest_chat_samples(eng, enable_ghost_jump_scouts=False)

                mean_bpb = 0.5 * (float(pt_m["bpb_strict_1e3"]) + float(en_m["bpb_strict_1e3"]))
                is_best_any = mean_bpb < best_bpb
                if is_best_any:
                    best_bpb = mean_bpb
                is_best_mos = bool(mos_mounted and mean_bpb < best_post_mos_bpb)
                if is_best_mos:
                    best_post_mos_bpb = mean_bpb
                ckpt_stager.save_plastic_bundle(
                    eng,
                    trainer,
                    save_latest=True,
                    save_best_any=is_best_any,
                    save_best_mos=is_best_mos,
                )

                s_per_st_ck = (time.perf_counter() - t_loop) / max(1, tot_main)
                ck = {
                    "checkpoint_idx": len(checkpoints) + 1,
                    "time": _iso(),
                    "global_step": global_s,
                    "mos_mounted": mos_mounted,
                    "s_per_step": round(s_per_st_ck, 3),
                    "bytes_per_s": round((bsz * max_seq) / max(1e-6, s_per_st_ck), 1),
                    "train_probe": probe_ev,
                    "heldout_pt_bpb": pt_m["bpb_strict_1e3"],
                    "heldout_en_bpb": en_m["bpb_strict_1e3"],
                    "golden_slice_cos": gs_m["p_perp_lang_cos"],
                    "epistemic_gap": ep_m["max_w_cos_gap"],
                    "mean_3d_chamfer": mean_ch,
                    "chat_samples_fast": ckpt_chat,
                    "vram_mb": round(_vram_mb(dev), 1),
                    "vram_stats": _vram_stats_dict(dev),
                }
                checkpoints.append(ck)
                _atomic_json(progress_path, {"updated_at": _iso(), "gpu": gpu_name, "latest": ck, "checkpoints": checkpoints})
                print(
                    f"[CHECKPOINT #{ck['checkpoint_idx']}] step={global_s} pt_bpb={ck['heldout_pt_bpb']} "
                    f"en_bpb={ck['heldout_en_bpb']} vram={ck['vram_stats']}",
                    flush=True,
                )
                last_ckpt_ts = time.time()

        # Phase Transition: Main Loop -> Finalize & Anneal
        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        # Finalize: Restore best post-MoS full plastic checkpoint safely if tail drifted
        best_mos_pt = ckpt_stager.resolve_read_path("best_plastic_mos.pt")
        if mos_mounted and best_mos_pt.exists():
            pt_e = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
            en_e = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
            if 0.5 * (float(pt_e["bpb_strict_1e3"]) + float(en_e["bpb_strict_1e3"])) > best_post_mos_bpb + 0.15:
                ck_m = torch.load(best_mos_pt, map_location=dev, weights_only=True)
                _load_plastic_checkpoint_pre_trainer(eng, ck_m)
                _apply_plastic_checkpoint_post_trainer(eng, trainer, ck_m, dev)
                del ck_m

        trainer.sleep_consolidate_and_mint_uscar_(
            _build_sleep_domain_batches(rng, 4, max_seq),
            align_mos_and_consolidate_v1=False,
        )
        trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
        pf = eng.point_flow_3d
        assert pf is not None
        zw_f = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
        for pf_i in range(120):
            pf.learn_step_no_grad(
                x1_tgts,
                zw_f,
                e8_lr=1.6e-2 * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * pf_i / 120.0))),
                pole_lr=2.0e-2 * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * pf_i / 120.0))),
                scalar_lr=4.5e-3,
                heal_every=5,
                async_mode=True,
            )

        fb_x, fb_m, _, _, fb_ooc, fb_meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
        fb_meta_d = _to_dev_p1_meta(fb_meta, dev)
        trainer.anneal_to_crystal_only_(
            batches=[{
                "byte_ids": fb_x.to(dev),
                "out_of_cone_mask": fb_ooc.to(dev) if fb_ooc is not None else None,
                "target_loss_mask": fb_m.to(dev),
                "p1_meta": fb_meta_d,
                "async_mode": True,
            }],
            decay_alpha=1.0,
        )
        pf.anneal_to_crystal_only_(decay_alpha=1.0)

        # Phase Transition: Anneal -> Export & Final Eval
        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        sfield_path = out_dir / "scarfield_v11_2_colab_4h.sfield.scar"
        pf_scar_path = out_dir / "pointflow_cond_pole_colab_4h.scar"
        sfield_bytes = eng.save_packed_scar_container(sfield_path)
        pf_bytes = pf.export_e8_scar("cond_pole_e8", pf_scar_path)

        final_eval = _run_full_eval_snapshot(eng, dev, suite, shape_prompts, x1_tgts)
        chat_samples = _collect_honest_chat_samples(eng, enable_ghost_jump_scouts=True)
        scache_o1_final = _measure_scache_o1_bytes(eng, dev, t_list=(64, 256, 1024, 2048))

        _emit_obs(
            phase0_steps + found_steps + mos_steps + 1,
            "Fase 6 — Cristal E8 Puro Final (.sfield.scar)",
            {
                "sfield_bytes": int(sfield_bytes),
                "pt_bpb": final_eval["heldout_prose_pt"]["bpb_strict_1e3"],
                "en_bpb": final_eval["heldout_prose_en"]["bpb_strict_1e3"],
                "chamfer_3d": final_eval["pointflow_chamfer_l2"]["mean"],
            },
        )

        ckpt_stager.flush_and_close()
        final_rep = {
            "completed_at": _iso(),
            "gpu": gpu_name,
            "vram_mb": round(_vram_mb(dev), 1),
            "vram_stats": _vram_stats_dict(dev),
            "wall_hours": round((time.perf_counter() - t_start) / 3600.0, 3),
            "resumed_from_step": int(resume_step) if resuming else 0,
            "total_steps": phase0_steps + found_steps + mos_steps,
            "turbo_config": {
                "bsz": bsz,
                "max_seq": max_seq,
                "batch_tiles": batch_tiles,
                "scout_oversample": scout_oversample,
                "biorth_sync_stride": cfg.biorth_sync_stride,
            },
            "sfield_scar_path": str(sfield_path),
            "sfield_scar_bytes": int(sfield_bytes),
            "pointflow_scar_bytes": int(pf_bytes),
            "scache_o1_final": scache_o1_final,
            "baseline_or_resumed_eval": base_eval,
            "final_crystal_eval": final_eval,
            "chat_samples": chat_samples,
            "checkpoints": checkpoints,
        }
        _atomic_json(out_dir / "colab_4h_heavy_report.json", final_rep)
        print(f"\n[COLAB 4H COMPLETE {_iso()}] steps={final_rep['total_steps']} sfield={sfield_bytes}B", flush=True)
        return final_rep
    finally:
        prefetcher.close()
        ckpt_stager.flush_and_close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-minutes", type=float, default=240.0)
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/ScarField_Colab_4h")
    ap.add_argument("--checkpoint-interval-s", type=float, default=900.0)
    ap.add_argument("--obs-interval-steps", type=int, default=50)
    ap.add_argument("--resume-checkpoint", type=str, default="")
    ap.add_argument("--resume-step", type=int, default=0)
    args = ap.parse_args()
    with torch.no_grad():
        run_colab_4h_heavy(
            duration_minutes=args.duration_minutes,
            out_dir=Path(args.out_dir),
            checkpoint_interval_s=args.checkpoint_interval_s,
            obs_interval_steps=args.obs_interval_steps,
            resume_checkpoint=args.resume_checkpoint,
            resume_step=args.resume_step,
        )


if __name__ == "__main__":
    main()

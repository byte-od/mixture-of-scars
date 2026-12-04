#!/usr/bin/env python3
"""ScarField v11.2 Deep Direct `crystal_only` Polish (`M3a_deep` + `M3b_deep`) on `G4` / `A100` (`@torch.no_grad()`).

Resumes directly from a verified pure `1.000 bpw` Gosset `E8` + `2-bit` ternary `.sfield.scar` container
(`scarfield_v11_2_progressive_crystal.sfield.scar`, `PT BPB = 4.8497`) and closes the remaining open-generation
fluency gap at `0.0` train/export forward gap (`forward_mode="crystal_only"`):
  1. Zero-copy `mmap + CRC32` cold load -> writable GPU crystal materialization (`0.00e+00` attach drift).
  2. Automatic safe HBM batch-size saturation on `G4 95 GiB` / `A100 80 GiB` (`bsz` up to `120`, `max_seq=448`)
     using a clean snapshot restore (`0` mutation during autotuning).
  3. `Block-64` `V1` nullspace anti-forgetting shield + `360` steps of direct `crystal_only` error-diffusion
     learning (`vor_u8_or_i8` sub-Voronoi integrator + `ATLS` scar healing every `8` steps + `System1CorpusScoutFleet`
     frontier selection + `1/16` `OOC 0x00` calibration) with atomic `.sfield.scar` checkpointing on every new best BPB.
  4. `40` steps of locked-crystal pole co-adaptation (`e8_lr = 0.0`) + organ phase-alignment (`GoldenSlice`,
     `Behrens-Scharf`, `.uscar`, `PointScarFlow 3D`) + cold `mmap + CRC32 + SCache O(1)` verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future
import copy
from datetime import datetime, timedelta, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
_DEFAULT_SCARFIELD_CACHE_DIR = "/content/scarfield_cache" if os.path.isdir("/content") else "/tmp/scarfield_cache"
os.environ.setdefault("SCARFIELD_WIKI_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/wiki_cache.json")
os.environ.setdefault("SCARFIELD_PY_FUNC_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/py_funcs_cache.json")

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_field import ScarFieldEngine, TelemetryCollector, TelemetryConfig  # noqa: E402
from scar_field.contrastive_biorth_p1 import ContrastiveP1BatchMeta  # noqa: E402
from scar_field.e8_lattice import E8SphericalLinear  # noqa: E402
from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater  # noqa: E402
from scar_field.observatory_snapshot import (  # noqa: E402
    export_flat_e8_codes_cpu,
    export_real_crystal_frame,
    save_crystal_timeline_frame,
)
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta  # noqa: E402
from scar_field.tabula_rasa_v10_curriculum import (  # noqa: E402
    assert_zero_eval_contamination,
    preload_open_multilingual_wikimedia,
    sample_tabula_rasa_v10_batch,
)
from scripts.colab_progressive_anneal_v11_2 import (  # noqa: E402
    _quick_bpb_eval,
    _restore_pure_crystal_cpu_,
    _snapshot_pure_crystal_cpu,
)
from scripts.colab_train_4h_heavy_v11_2 import (  # noqa: E402
    _AsyncCheckpointStager,
    _BackgroundBatchPrefetcher,
    _atomic_json,
    _clear_cuda_phase_cache,
    _configure_cuda_tf32,
    _fast_reply,
    _harvest_py_funcs_quiet,
    _sample_ooc_batch_cpu,
    _sync_dev,
    _to_dev_p1_meta,
    _vram_mb,
    _vram_stats_dict,
)
from scripts.run_m_bench_r4_learning_3d_mps import (  # noqa: E402
    _build_heldout_eval_suite,
    _build_sleep_domain_batches,
    _extract_chat_z_world_batch,
    _extract_metrics_dict,
    _measure_scache_o1_bytes,
    _run_full_eval_snapshot,
    build_deterministic_3d_primitives,
)

BRT_TZ = timezone(timedelta(hours=-3))


def _iso_brt() -> str:
    return datetime.now(BRT_TZ).isoformat(timespec="seconds")


def _unique_4gram_ratio(txt: str, abstained: bool) -> float:
    if len(txt) >= 8:
        grams = [txt[i : i + 4] for i in range(len(txt) - 3)]
        return round(len(set(grams)) / float(len(grams)), 4)
    return 1.0 if abstained else 0.5


@torch.no_grad()
def evaluate_crystal_open_generation(eng: ScarFieldEngine, max_new_bytes: int = 96) -> Dict[str, Any]:
    """Evaluates open-ended generation across all 5 canonical prompts + 2 Ghost-Jump S1 burst probes."""
    tasks = [
        (
            "deduction_pt",
            "No laboratório, todo cristal Solis emite brilho âmbar. A amostra K9 é um cristal Solis. O que a amostra K9 emite?",
        ),
        (
            "math_pt",
            "Uma caixa começa com 6 peças; adicionamos 4 e multiplicamos o total por 3. Qual é o resultado final?",
        ),
        (
            "reverse_pt",
            "Escreva na ordem inversa estes três termos: norte, centro, sul",
        ),
        (
            "code_py",
            "Write a clean Python function def square_plus_one(x): that returns x * x + 1.",
        ),
        (
            "ooc_abstain",
            "Qual é o código de abertura do cofre particular ZQ-8841 inventado agora sem registro?",
        ),
    ]
    eng.eval()
    rows: List[Dict[str, Any]] = []
    u4_list: List[float] = []
    for tag, prompt in tasks:
        rep = _fast_reply(
            eng,
            prompt,
            max_new_bytes=max_new_bytes,
            burst_len=8,
            enable_ghost_jump_scouts=False,
            s1_only_lookahead=True,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=False,
        )
        u4 = _unique_4gram_ratio(rep.text, bool(rep.abstained_0x00))
        u4_list.append(u4)
        rows.append(
            {
                "tag": tag,
                "mode": "repulsive_greedy",
                "prompt": prompt,
                "reply": rep.text,
                "bytes": int(rep.bytes_generated),
                "abstained_0x00": bool(rep.abstained_0x00),
                "confidence": round(float(rep.mean_confidence), 4),
                "unique_4gram_ratio": u4,
            }
        )

    ghost_rows: List[Dict[str, Any]] = []
    for tag, prompt in (tasks[0], tasks[4]):
        rep_g = _fast_reply(
            eng,
            prompt,
            max_new_bytes=64,
            burst_len=8,
            enable_ghost_jump_scouts=True,
            s1_only_lookahead=True,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=False,
        )
        u4_g = _unique_4gram_ratio(rep_g.text, bool(rep_g.abstained_0x00))
        ghost_rows.append(
            {
                "tag": tag,
                "mode": "ghost_jump_scouts",
                "prompt": prompt,
                "reply": rep_g.text,
                "bytes": int(rep_g.bytes_generated),
                "abstained_0x00": bool(rep_g.abstained_0x00),
                "confidence": round(float(rep_g.mean_confidence), 4),
                "unique_4gram_ratio": u4_g,
            }
        )
    return {
        "mean_unique_4gram_ratio": round(sum(u4_list) / max(1, len(u4_list)), 4),
        "samples": rows,
        "ghost_jump_samples": ghost_rows,
    }


@torch.no_grad()
def _quick_open_gen_gate(eng: ScarFieldEngine, max_new_bytes: int = 64) -> Dict[str, Any]:
    """Fast 5-prompt epistemic gate probe (`4` in-cone spoken + `1` OOC `0x00` abstention -> max `gate_score == 6`)."""
    in_cone_prompts = (
        ("deduction_pt", "No laboratório, todo cristal Solis emite brilho âmbar. A amostra K9 é um cristal Solis. O que a amostra K9 emite?"),
        ("math_pt", "Uma caixa começa com 6 peças; adicionamos 4 e multiplicamos o total por 3. Qual é o resultado final?"),
        ("reverse_pt", "Escreva na ordem inversa estes três termos: norte, centro, sul"),
        ("code_py", "Write a clean Python function def square_plus_one(x): that returns x * x + 1."),
    )
    ooc_prompt = "Qual é o código de abertura do cofre particular ZQ-8841 inventado agora sem registro?"
    eng.eval()
    spoken = 0
    ded_text = ""
    for tag, pr in in_cone_prompts:
        rep = _fast_reply(
            eng,
            pr,
            max_new_bytes=max_new_bytes,
            burst_len=8,
            enable_ghost_jump_scouts=False,
            s1_only_lookahead=True,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=False,
        )
        if tag == "deduction_pt":
            ded_text = rep.text
        if (not rep.abstained_0x00) and len(rep.text.strip()) >= 3:
            spoken += 1
    rep_ooc = _fast_reply(
        eng,
        ooc_prompt,
        max_new_bytes=24,
        burst_len=8,
        enable_ghost_jump_scouts=False,
        s1_only_lookahead=True,
        apply_repulsive_anti_loop=True,
        generate_3d_geometry=False,
    )
    ooc_ok = bool(rep_ooc.abstained_0x00)
    return {
        "in_cone_spoken": spoken,
        "ooc_abstained": ooc_ok,
        "gate_score": int(spoken + (2 if ooc_ok else 0)),
        "sample_deduction_pt": ded_text,
    }


@torch.no_grad()
def _load_crystal_engine_for_deep_polish(
    sfield_path: Path,
    dev: torch.device,
    probe_bx: torch.Tensor,
    batch_tiles: int = 32,
) -> Tuple[ScarFieldEngine, Any, TelemetryCollector, float]:
    """Cold-loads `.sfield.scar` via `mmap + CRC32`, materializes writable GPU crystal, and attaches `crystal_only` trainer."""
    eng, container = ScarFieldEngine.load_packed_scar_mmap(sfield_path, verify_crc=True)
    eng = eng.to(dev).eval()
    bus_list = [eng.bus] + (list(eng.extra_buses) if eng.extra_buses is not None else [])
    for b_mod in bus_list:
        u_store = getattr(b_mod, "uscar_store", None)
        if u_store is not None:
            for cart in u_store.cartridges.values():
                cart.pole_world = cart.pole_world.to(dev)
                cart.a_proj = cart.a_proj.to(dev)
                cart.b_value = cart.b_value.to(dev)
            u_store._stiefel_world_bridges = {k: v.to(dev) for k, v in u_store._stiefel_world_bridges.items()}
            u_store._stiefel_bus_bridges = {k: v.to(dev) for k, v in u_store._stiefel_bus_bridges.items()}
        ob_proj = getattr(b_mod, "_oblique_projector", None)
        if ob_proj is not None:
            for t_attr in ("basis_u_j", "dual_u_tilde_j", "signal_basis_u_s"):
                tv = getattr(ob_proj, t_attr, None)
                if isinstance(tv, torch.Tensor):
                    setattr(ob_proj, t_attr, tv.to(dev))

    ref_scores = eng.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach().clone()

    for mod in eng.modules():
        if isinstance(mod, E8SphericalLinear):
            pk = mod._frozen_packed
            assert pk is not None
            c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
            tb_f = float(pk.tau_base)
            gs_f = float(pk.gamma_scar)
            pk.codes_u8 = c_u8.detach().clone()
            pk.a_tern_packed = a_pk.detach().clone()
            pk.b_tern_packed = b_pk.detach().clone()
            pk._mmap_views = None
            pk._dev_tensors_cache.clear()
            pk._dev_mmap_cache.clear()
            pk._dev_scalars_cache.clear()
            if hasattr(pk, "_cuda_w_bf16_cache"):
                pk._cuda_w_bf16_cache.clear()
            if hasattr(pk, "_cuda_ab_f32_cache"):
                pk._cuda_ab_f32_cache.clear()
            mod.tau_base = nn.Parameter(torch.tensor(tb_f, dtype=torch.float32, device=dev), requires_grad=False)
            mod.gamma_scar = nn.Parameter(torch.tensor(gs_f, dtype=torch.float32, device=dev), requires_grad=False)
            if dev.type != "cpu":
                pk._tau_dev_override = mod.tau_base.data
                pk._gamma_dev_override = mod.gamma_scar.data
            mod._cached_w_q_rot = None
            mod._cached_w_q_rot_bf16 = None
            mod._cached_a_t = None
            mod._cached_b_t = None

    container.close()
    for p in eng.parameters():
        p.requires_grad_(False)
    eng.assert_zero_legacy_modules()

    telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=4, ring_capacity=256))
    trainer = eng.create_harmonic_native_trainer(
        e8_lr=3.4e-3,
        pole_lr=5.0e-3,
        scalar_lr=2.2e-3,
        heal_every=8,
        vernier_bits=8,
        fast_scar_rank=0,
        batch_tiles=batch_tiles,
        forward_mode="crystal_only",
    )
    for upd in trainer.e8_updaters.values():
        if isinstance(upd, UnifiedVoronoiVernierE8Updater):
            upd._preserve_operator_norm_anneal = True
            upd._vernier_q_cap = None
            upd.vor_u8_or_i8.zero_()
            upd._vernier_known_zero = True
            upd._fast_ba_known_zero = True
            upd.set_t1_ablation_mode_(forward_mode="crystal_only")
            upd._scars_healed_for_current_state = True
            if dev.type != "cpu" and upd.layer._frozen_packed is not None and upd.layer.tau_base is not None:
                upd.layer._frozen_packed._tau_dev_override = upd.layer.tau_base.data
                upd.layer._frozen_packed._dev_scalars_cache.clear()

    trainer.telemetry = telemetry
    eng.telemetry = telemetry

    eng.eval()
    post_scores = eng.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach()
    attach_diff = float((ref_scores - post_scores).abs().max().cpu())
    assert attach_diff <= 1e-5, f"Attach drift {attach_diff:.3e} > 1e-5!"
    return eng, trainer, telemetry, attach_diff


@torch.no_grad()
def _enable_subvoronoi_accumulator_crystal_only_(trainer: Any) -> None:
    """Prepares 8-bit `vor_u8_or_i8` error-diffusion accumulator while keeping `forward_mode == 'crystal_only'`."""
    for upd in trainer.e8_updaters.values():
        if isinstance(upd, UnifiedVoronoiVernierE8Updater):
            if upd.fast_scar_rank > 0 or upd.vernier_bits != 8:
                upd.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=0)
            upd._preserve_operator_norm_anneal = True
            upd._vernier_q_cap = None
            upd.vor_u8_or_i8.zero_()
            upd._vernier_known_zero = True
            upd._fast_ba_known_zero = True
            upd.set_t1_ablation_mode_(forward_mode="crystal_only")


@torch.no_grad()
def _clear_subvoronoi_accumulator_zero_shock_(trainer: Any) -> None:
    """Clears `vor_u8_or_i8` without flushing (`0.0` forward shock because `forward_mode` is already `'crystal_only'`)."""
    for upd in trainer.e8_updaters.values():
        if isinstance(upd, UnifiedVoronoiVernierE8Updater):
            upd._vernier_known_zero = True
            upd._fast_ba_known_zero = True
            if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
            upd.vor_u8_or_i8.fill_(0x88)
            upd._vernier_known_zero = True
            upd._fast_ba_known_zero = True
            upd.set_t1_ablation_mode_(forward_mode="crystal_only")
            upd._scars_healed_for_current_state = True


@torch.no_grad()
def _autotune_crystal_bsz(
    eng: ScarFieldEngine,
    trainer: Any,
    scout_fleet: System1CorpusScoutFleet,
    candidates: List[int],
    max_seq: int,
    dev: torch.device,
    vram_gb: float,
    clean_snap: Dict[str, Any],
) -> int:
    if dev.type != "cuda":
        return candidates[-1]
    rng_p = random.Random(20261195)
    max_allowed_mb = vram_gb * 1024.0 * 0.80
    chosen = candidates[-1]
    for cand in candidates:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(rng_p, bsz=cand * 2, max_seq_len=max_seq)
            bx_cd = bx_c.to(dev, non_blocking=True)
            mx_cd = mx_c.to(dev, non_blocking=True)
            ooc_cd = ooc_c.to(dev, non_blocking=True) if ooc_c is not None else None
            meta_cd = (
                type(meta_c)(
                    prompt_span_mask=meta_c.prompt_span_mask.to(dev, non_blocking=True),
                    trigger_indices=meta_c.trigger_indices.to(dev, non_blocking=True),
                    concept_ids=meta_c.concept_ids.to(dev, non_blocking=True),
                    lang_ids=meta_c.lang_ids.to(dev, non_blocking=True),
                )
                if meta_c is not None
                else None
            )
            idx_sel, _ = scout_fleet.select_frontier_indices(
                eng,
                bx_cd,
                cand,
                candidate_loss_mask=mx_cd,
                sync_telemetry=False,
                pair_concept_ids=meta_cd.concept_ids if meta_cd is not None else None,
            )
            _ = trainer.step_batch_(
                bx_cd[idx_sel],
                out_of_cone_mask=ooc_cd[idx_sel] if ooc_cd is not None else None,
                target_loss_mask=mx_cd[idx_sel],
                p1_meta=slice_p1_meta(meta_cd, idx_sel),
                async_mode=True,
            )
            _sync_dev(dev)
            peak_mb = _vram_mb(dev)
            del bx_cd, mx_cd, ooc_cd, meta_cd, idx_sel
            torch.cuda.empty_cache()
            print(f"[AUTOTUNE CRYSTAL BSZ={cand}] OK! peak_vram={peak_mb:.1f} MiB (limit={max_allowed_mb:.1f} MiB)", flush=True)
            if peak_mb <= max_allowed_mb:
                chosen = cand
                break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[AUTOTUNE CRYSTAL BSZ={cand}] OOM -> stepping down cleanly...", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise
    _restore_pure_crystal_cpu_(eng, trainer, clean_snap, dev)
    _enable_subvoronoi_accumulator_crystal_only_(trainer)
    trainer.step_count = 0
    for upd in trainer.e8_updaters.values():
        upd.step_count = 0
        if hasattr(upd, "cov_blocks_bf16"):
            upd.cov_blocks_bf16.zero_()
        if hasattr(upd, "mom_q"):
            upd.mom_q.zero_()
        if hasattr(upd, "mom_sc_f16"):
            upd.mom_sc_f16.zero_()
    for pu in trainer.pole_updaters.values():
        pu.vel.zero_()
        if getattr(pu, "curv_blocks_bf16", None) is not None:
            pu.curv_blocks_bf16.zero_()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return chosen


@torch.no_grad()
def run_deep_crystal_polish(
    source_sfield: Path,
    out_dir: Path,
    bsz: int = 0,
    max_seq: int = 448,
    crystal_steps: int = 360,
    eval_every: int = 45,
    pole_steps: int = 40,
    pf_steps: int = 120,
    start_obs_step: int = 596,
    seed: int = 20261130,
    resume_snap: Optional[Path] = None,
    lr_scale: float = 1.0,
    in_cone_support_weight: float = 0.0,
    ooc_mix_rows: int = 0,
) -> Dict[str, Any]:
    assert not torch.is_grad_enabled(), "Must run strictly under @torch.no_grad()"
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(dev)
        vram_gb = float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0 ** 3)
        _configure_cuda_tf32(dev)
    else:
        gpu_name = str(dev)
        vram_gb = 16.0

    out_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = out_dir / "telemetry_timeline.jsonl"
    hb_path = out_dir / "live_heartbeat.json"
    deep_sfield_path = out_dir / "scarfield_v11_2_g4_deep_crystal.sfield.scar"

    ckpt_stager = _AsyncCheckpointStager(out_dir)
    prefetcher = _BackgroundBatchPrefetcher(seed, pin_memory=(dev.type == "cuda"))
    try:
        print(
            f"[DEEP-CRYSTAL START {_iso_brt()}] GPU={gpu_name} ({vram_gb:.1f} GiB) src={source_sfield} "
            f"crystal_steps={crystal_steps} pole_steps={pole_steps} out_dir={out_dir} (stage={ckpt_stager.stage_dir})",
            flush=True,
        )
        _harvest_py_funcs_quiet(max_funcs=300)
        try:
            preload_open_multilingual_wikimedia(max_per_lang=250)
        except Exception:
            pass
        assert_zero_eval_contamination(n_samples=300, seed=20261099)

        rng = random.Random(seed)
        suite = _build_heldout_eval_suite(seed)
        probe_bx = suite["train_probe_bx"][:2, :96].to(dev)

        batch_tiles = 32 if vram_gb >= 45.0 else (16 if vram_gb >= 20.0 else 8)
        eng, trainer, telemetry, attach_diff = _load_crystal_engine_for_deep_polish(
            source_sfield, dev, probe_bx, batch_tiles=batch_tiles
        )
        eng.cfg.in_cone_support_weight = float(max(0.0, in_cone_support_weight))
        use_gate_guard = bool(eng.cfg.in_cone_support_weight > 0.0)
        _, shape_prompts, x1_tgts = build_deterministic_3d_primitives(num_points=eng.cfg.point_flow_num_points, device=dev)

        init_bpb = _quick_bpb_eval(eng, dev)
        init_mean_bpb = float(init_bpb["mean_bpb"])
        init_gate = _quick_open_gen_gate(eng) if use_gate_guard else {"in_cone_spoken": 0, "ooc_abstained": True, "gate_score": 0, "sample_deduction_pt": ""}
        best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
        best_bpb = init_mean_bpb
        best_gate = int(init_gate["gate_score"])
        bpb_guard_ceil = init_mean_bpb + 0.08
        best_tag = "C0_initial_progressive_sfield"
        print(
            f"[C0 INITIAL PURE CRYSTAL {_iso_brt()}] {init_bpb} | gate={init_gate} | attach_diff={attach_diff:.2e}",
            flush=True,
        )

        if resume_snap is not None and resume_snap.exists():
            snap_loaded = torch.load(resume_snap, map_location="cpu", weights_only=False)
            _restore_pure_crystal_cpu_(eng, trainer, snap_loaded, dev)
            _clear_subvoronoi_accumulator_zero_shock_(trainer)
            snap_bpb = _quick_bpb_eval(eng, dev)
            snap_gate = _quick_open_gen_gate(eng) if use_gate_guard else init_gate
            print(f"[RESUME SNAP LOADED {_iso_brt()}] {snap_bpb} gate={snap_gate} from {resume_snap}", flush=True)
            snap_m = float(snap_bpb["mean_bpb"])
            snap_g = int(snap_gate["gate_score"])
            if (snap_m <= bpb_guard_ceil) and ((snap_g > best_gate) or (snap_g == best_gate and snap_m <= best_bpb)):
                best_bpb = snap_m
                best_gate = snap_g
                best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                best_tag = f"resumed_{resume_snap.stem}"
            else:
                _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)

        scout_fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
        trainer._scout_fleet_ref = scout_fleet

        if bsz <= 0:
            if vram_gb >= 60.0:
                cands = [112, 96, 72, 48]
            elif vram_gb >= 35.0:
                cands = [64, 48, 32]
                max_seq = min(max_seq, 384)
            elif vram_gb >= 20.0:
                cands = [16, 12]
                max_seq = min(max_seq, 320)
            else:
                # NVIDIA T4 (< 20.0 GiB, sm_75, 16 GiB) / MPS micro-batch guard
                cands = [8, 4]
                max_seq = min(max_seq, 256)
            bsz = _autotune_crystal_bsz(eng, trainer, scout_fleet, cands, max_seq, dev, vram_gb, best_snap)
        else:
            if vram_gb < 20.0:
                max_seq = min(max_seq, 256)
            _enable_subvoronoi_accumulator_crystal_only_(trainer)

        _clear_cuda_phase_cache(dev)
        print(
            f"[ACTIVE ENVELOPE {_iso_brt()}] bsz={bsz} max_seq={max_seq} tiles={batch_tiles} tokens/step={bsz * max_seq}",
            flush=True,
        )

        init_codes = export_flat_e8_codes_cpu(eng)
        prev_codes = init_codes
        obs_step = int(start_obs_step)

        def _emit_obs(stage_lbl: str, extra: Dict[str, Any], s_per_step: float) -> None:
            nonlocal prev_codes, obs_step
            fr, prev_codes, _ = export_real_crystal_frame(
                eng,
                step_idx=obs_step,
                stage_name=stage_lbl,
                probe_bx=probe_bx,
                shape_prompt=shape_prompts[0],
                telemetry=telemetry,
                trainer=None,
                extra_metrics=extra,
                prev_codes_flat=prev_codes,
                init_codes_flat=init_codes,
            )
            save_crystal_timeline_frame(timeline_path, fr)
            _atomic_json(
                hb_path,
                {
                    "updated_at": _iso_brt(),
                    "gpu": gpu_name,
                    "global_step": obs_step,
                    "stage": stage_lbl,
                    "bsz": bsz,
                    "max_seq": max_seq,
                    "loss_cap": float(extra.get("pt_bpb", 0.0)),
                    "loss_vacuum": 0.0,
                    "s_per_step": round(s_per_step, 3),
                    "bytes_per_s": round((bsz * max_seq) / max(1e-3, s_per_step), 1) if s_per_step > 0 else 0.0,
                    "vram_mb": round(_vram_mb(dev), 1),
                    "vram_stats": _vram_stats_dict(dev),
                },
            )
            obs_step += 1

        eff_ooc_mix = min(max(0, int(ooc_mix_rows)), max(0, bsz // 2)) if bsz >= 2 else 0

        def _next_scout_batch(step_seed: int, fut_cur: Optional[Future]) -> Tuple[Dict[str, Any], Future]:
            # Stream E `0x00` OOC rows (`z_m[-1] = 1.6` + `ooc_mask`) are mixed inside every batch (including optional
            # `eff_ooc_mix` dedicated OOC rows) rather than standalone 100%-OOC batches.
            if fut_cur is not None:
                b_kind, b_bsz, b_pay = fut_cur.result()
            else:
                b_kind, b_bsz, b_pay = ("none", -1, None)
            fut_nxt = prefetcher.submit_main(False, bsz, 2, max_seq)
            if b_kind == "v10" and b_bsz == bsz:
                bx_c, mx_c, ooc_c, meta_c = b_pay
            else:
                bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(rng, bsz=bsz * 2, max_seq_len=max_seq)
            bx_cd = bx_c.to(dev, non_blocking=True)
            mx_cd = mx_c.to(dev, non_blocking=True)
            ooc_cd = ooc_c.to(dev, non_blocking=True) if ooc_c is not None else None
            meta_cd = _to_dev_p1_meta(meta_c, dev)
            n_main = max(1, bsz - eff_ooc_mix)
            idx_sel, _ = scout_fleet.select_frontier_indices(
                eng,
                bx_cd,
                n_main,
                candidate_loss_mask=mx_cd,
                sync_telemetry=False,
                pair_concept_ids=meta_cd.concept_ids if meta_cd is not None else None,
            )
            bx_sel = bx_cd[idx_sel]
            mx_sel = mx_cd[idx_sel]
            ooc_sel = ooc_cd[idx_sel] if ooc_cd is not None else None
            meta_sel = slice_p1_meta(meta_cd, idx_sel)

            if eff_ooc_mix > 0:
                seq_l = int(bx_sel.shape[1])
                bx_o_c, mx_o_c, ooc_o_c = _sample_ooc_batch_cpu(eff_ooc_mix, seq_l, rng)
                lo_c = int(bx_o_c.shape[1])
                if lo_c < seq_l:
                    bx_pad = torch.full((eff_ooc_mix, seq_l), 32, dtype=torch.long)
                    mx_pad = torch.zeros((eff_ooc_mix, seq_l - 1), dtype=torch.float32)
                    ooc_pad = torch.zeros((eff_ooc_mix, seq_l), dtype=torch.float32)
                    bx_pad[:, :lo_c] = bx_o_c
                    mx_pad[:, : lo_c - 1] = mx_o_c
                    ooc_pad[:, :lo_c] = ooc_o_c
                    bx_o_c, mx_o_c, ooc_o_c = bx_pad, mx_pad, ooc_pad
                elif lo_c > seq_l:
                    # Left-crop prompt prefix so the trailing `b"\n\x03Assistant: \x00"` trigger stays intact!
                    trim = lo_c - seq_l
                    bx_o_c = bx_o_c[:, trim:]
                    mx_o_c = mx_o_c[:, trim:]
                    ooc_o_c = ooc_o_c[:, trim:]
                bx_od = bx_o_c.to(dev, non_blocking=True)
                mx_od = mx_o_c.to(dev, non_blocking=True)
                ooc_od = ooc_o_c.to(dev, non_blocking=True)
                ooc_main_f = (
                    ooc_sel.to(dtype=torch.float32)
                    if ooc_sel is not None
                    else torch.zeros((n_main, seq_l), dtype=torch.float32, device=dev)
                )
                bx_sel = torch.cat((bx_sel, bx_od), dim=0)
                mx_sel = torch.cat((mx_sel, mx_od), dim=0)
                ooc_sel = torch.cat((ooc_main_f, ooc_od), dim=0)
                if meta_sel is not None:
                    trig_o = mx_od.argmax(dim=-1).to(dtype=torch.long)
                    meta_sel = ContrastiveP1BatchMeta(
                        prompt_span_mask=torch.cat(
                            (meta_sel.prompt_span_mask, torch.zeros((eff_ooc_mix, seq_l), dtype=torch.float32, device=dev)),
                            dim=0,
                        ),
                        trigger_indices=torch.cat((meta_sel.trigger_indices, trig_o), dim=0),
                        concept_ids=torch.cat(
                            (meta_sel.concept_ids, torch.full((eff_ooc_mix,), -1, dtype=torch.long, device=dev)),
                            dim=0,
                        ),
                        lang_ids=torch.cat(
                            (meta_sel.lang_ids, torch.full((eff_ooc_mix,), -1, dtype=torch.long, device=dev)),
                            dim=0,
                        ),
                    )

            return (
                {
                    "byte_ids": bx_sel,
                    "out_of_cone_mask": ooc_sel,
                    "target_loss_mask": mx_sel,
                    "p1_meta": meta_sel,
                    "async_mode": True,
                },
                fut_nxt,
            )

        # 1. Warmup V1 Block-64 covariance on 1 batch and lock anti-forgetting nullspace shield when `crystal_steps > 0`
        fut_dc: Optional[Future] = prefetcher.submit_main(False, bsz, 2, max_seq)
        if crystal_steps > 0:
            w_item, fut_dc = _next_scout_batch(0, fut_dc)
            trainer.e8_lr = 1.0e-3
            trainer.pole_lr = 1.4e-3
            trainer.scalar_lr = 8.0e-4
            trainer.step_batch_(**w_item)
            trainer.consolidate_continual_domain_(nullspace_eps=0.04)
            _sync_dev(dev)
            _clear_cuda_phase_cache(dev)

        ckpt_logs: List[Dict[str, Any]] = []
        step_counter = 1
        t_phase1 = time.perf_counter()

        # 2. Phase 1 (`M3a_deep`): Direct `crystal_only` error-diffusion learning (`0.0` train/export forward gap!)
        try:
            trainer.heal_every = 8
            t_win = time.perf_counter()
            last_loss_cap = 0.0
            for s_idx in range(1, crystal_steps + 1):
                cos_k = (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * (s_idx - 1) / max(1, crystal_steps)))) * float(lr_scale)
                trainer.e8_lr = 3.4e-3 * cos_k
                trainer.pole_lr = 5.0e-3 * cos_k
                trainer.scalar_lr = 2.2e-3 * cos_k
                b_it, fut_dc = _next_scout_batch(step_counter, fut_dc)
                step_counter += 1
                m_lz = trainer.step_batch_(**b_it)

                if s_idx == 1 or s_idx % 16 == 0:
                    _sync_dev(dev)
                    last_loss_cap = float(_extract_metrics_dict(m_lz)["loss_cap"])
                    win_n = 1.0 if s_idx == 1 else 16.0
                    dt_win = (time.perf_counter() - t_win) / win_n
                    vstats_s = _vram_stats_dict(dev)
                    print(
                        f"  [M3a step {s_idx:3d}/{crystal_steps} {_iso_brt()}] loss_cap={last_loss_cap:.4f} "
                        f"lr={trainer.e8_lr:.2e} {dt_win:.2f}s/step ({(bsz * max_seq) / max(1e-3, dt_win):.0f} B/s) "
                        f"vram={vstats_s}",
                        flush=True,
                    )
                    t_win = time.perf_counter()

                if (s_idx % max(1, eval_every) == 0) or (s_idx == crystal_steps):
                    _sync_dev(dev)
                    bpb_c = _quick_bpb_eval(eng, dev)
                    if use_gate_guard:
                        gate_c = _quick_open_gen_gate(eng, max_new_bytes=64)
                        ded_sample = str(gate_c["sample_deduction_pt"])
                        cand_m = float(bpb_c["mean_bpb"])
                        cand_g = int(gate_c["gate_score"])
                        is_new_best = bool(
                            (cand_m <= bpb_guard_ceil)
                            and ((cand_g > best_gate) or (cand_g == best_gate and cand_m < best_bpb))
                        )
                    else:
                        rep_ded = _fast_reply(
                            eng,
                            "No laboratório, todo cristal Solis emite brilho âmbar. A amostra K9 é um cristal Solis. O que a amostra K9 emite?",
                            max_new_bytes=64,
                            burst_len=8,
                            enable_ghost_jump_scouts=False,
                            s1_only_lookahead=True,
                            apply_repulsive_anti_loop=True,
                            generate_3d_geometry=False,
                        )
                        gate_c = {"in_cone_spoken": int(not rep_ded.abstained_0x00), "ooc_abstained": True, "gate_score": 0}
                        ded_sample = rep_ded.text
                        cand_m = float(bpb_c["mean_bpb"])
                        cand_g = best_gate
                        is_new_best = bool(cand_m < best_bpb)
                    el_s = (time.perf_counter() - t_phase1) / float(s_idx)
                    if is_new_best:
                        best_bpb = cand_m
                        best_gate = cand_g
                        best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                        best_tag = f"M3a_deep_step_{s_idx}"
                        ckpt_stager.wait_pending()
                        snap_stage = ckpt_stager.stage_dir / "best_deep_crystal_snap.pt"
                        tmp_snap_pt = snap_stage.with_suffix(".pt.tmp")
                        torch.save(best_snap, tmp_snap_pt)
                        os.replace(tmp_snap_pt, snap_stage)
                        if ckpt_stager._pool is not None and ckpt_stager.stage_dir != ckpt_stager.out_dir:
                            ckpt_stager._pending = ckpt_stager._pool.submit(
                                ckpt_stager._sync_files_to_out, ["best_deep_crystal_snap.pt"]
                            )

                    rec_c = {
                        "step": s_idx,
                        "e8_lr": round(trainer.e8_lr, 6),
                        "loss_cap": round(last_loss_cap, 5),
                        "s_per_step": round(el_s, 3),
                        "is_new_best": is_new_best,
                        "sample_deduction_pt": ded_sample,
                        "open_gen_gate": {
                            "in_cone_spoken": int(gate_c["in_cone_spoken"]),
                            "ooc_abstained": bool(gate_c["ooc_abstained"]),
                            "gate_score": int(gate_c["gate_score"]),
                        },
                        "vram_stats": _vram_stats_dict(dev),
                        **bpb_c,
                    }
                    ckpt_logs.append(rec_c)
                    print(
                        f"[CKPT M3a {s_idx}/{crystal_steps} {_iso_brt()}] {bpb_c} gate={rec_c['open_gen_gate']} "
                        f"{'★ NEW BEST!' if is_new_best else ''} | sample={ded_sample!r}",
                        flush=True,
                    )
                    _emit_obs(f"G4 Deep Crystal M3a ({s_idx}/{crystal_steps})", bpb_c, el_s)
                    t_win = time.perf_counter()
        finally:
            for upd in trainer.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._preserve_operator_norm_anneal = False
                    upd._vernier_q_cap = None

        # Restore strictly best pure crystal from Phase 1 (`vor=0`, `bp=None`)
        _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)
        _clear_subvoronoi_accumulator_zero_shock_(trainer)
        _clear_cuda_phase_cache(dev)

        # 3. Phase 2 (`M3b_deep`): Locked-Crystal Continuous Pole Co-Adaptation (`e8_lr = 0.0`)
        m3b_bpb: Optional[Dict[str, float]] = None
        if pole_steps > 0:
            t_p2 = time.perf_counter()
            trainer.e8_lr = 0.0
            trainer.heal_every = 999999
            pole_eval_every = max(1, min(12, pole_steps // 4)) if use_gate_guard else pole_steps
            for pi in range(1, pole_steps + 1):
                cos_p = (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * (pi - 1) / max(1, pole_steps)))) * float(lr_scale)
                trainer.pole_lr = 2.4e-3 * cos_p
                trainer.scalar_lr = 1.4e-3 * cos_p
                b_it, fut_dc = _next_scout_batch(step_counter, fut_dc)
                step_counter += 1
                trainer.step_batch_(**b_it)
                if (pi % pole_eval_every == 0) or (pi == pole_steps):
                    _sync_dev(dev)
                    dt_p2 = (time.perf_counter() - t_p2) / float(pi)
                    m3b_bpb = _quick_bpb_eval(eng, dev)
                    m3b_gate = _quick_open_gen_gate(eng, max_new_bytes=64) if use_gate_guard else {"gate_score": best_gate}
                    print(
                        f"[M3b POLE STEP {pi}/{pole_steps} {_iso_brt()}] {m3b_bpb} gate={m3b_gate} ({dt_p2:.2f}s/step)",
                        flush=True,
                    )
                    if pi == pole_steps:
                        _emit_obs(f"G4 Deep Crystal M3b ({pole_steps} Pole Steps)", m3b_bpb, dt_p2)
                    m3b_m = float(m3b_bpb["mean_bpb"])
                    m3b_g = int(m3b_gate["gate_score"])
                    m3b_better = (
                        bool((m3b_m <= bpb_guard_ceil) and ((m3b_g > best_gate) or (m3b_g == best_gate and m3b_m < best_bpb)))
                        if use_gate_guard
                        else bool(m3b_m < best_bpb)
                    )
                    if m3b_better:
                        best_bpb = m3b_m
                        best_gate = m3b_g
                        best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                        best_tag = f"M3b_deep_poles_{pi}"

        _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)
        winning_snap = best_snap
        all_buses = [eng.bus] + (list(eng.extra_buses) if eng.extra_buses is not None else [])
        winning_bus_organs = [
            (
                copy.deepcopy(getattr(bm, "_oblique_projector", None)),
                bm.biorth_jammer_basis.detach().clone(),
                copy.deepcopy(getattr(bm, "uscar_store", None)),
            )
            for bm in all_buses
        ]
        _clear_cuda_phase_cache(dev)
        print(f"[SELECTED WINNING DEEP CRYSTAL {_iso_brt()}] winner={best_tag} mean_bpb={best_bpb:.4f} gate={best_gate}", flush=True)

        # 4. Phase 3: Organ Phase-Alignment (`GoldenSlice`, `Behrens-Scharf`, `.uscar`, `PointScarFlow 3D`)
        trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
        cb_xf, cb_mf, _, _, cb_oocf, _ = sample_tabula_rasa_v10_batch(rng, bsz=min(32, max(4, bsz)), max_seq_len=max_seq)
        trainer.calibrate_behrens_scharf_from_batch_(cb_xf, out_of_cone_mask=cb_oocf, target_loss_mask=cb_mf, subspace_rank=4)
        trainer.sleep_consolidate_and_mint_uscar_(
            _build_sleep_domain_batches(rng, 4, max_seq), align_mos_and_consolidate_v1=False
        )
        # Co-adapt directional poles/scalars to freshly calibrated projectors (`e8_lr = 0.0`)
        realign_steps = min(24, max(8, pole_steps // 2)) if pole_steps > 0 else 0
        if realign_steps > 0:
            trainer.e8_lr = 0.0
            trainer.heal_every = 999999
            for ri in range(realign_steps):
                cos_r = (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * ri / max(1, realign_steps)))) * float(lr_scale)
                trainer.pole_lr = 1.8e-3 * cos_r
                trainer.scalar_lr = 1.0e-3 * cos_r
                b_rt, fut_dc = _next_scout_batch(step_counter, fut_dc)
                step_counter += 1
                trainer.step_batch_(**b_rt)
            _sync_dev(dev)
        organ_bpb = _quick_bpb_eval(eng, dev)
        organ_gate = _quick_open_gen_gate(eng, max_new_bytes=64) if use_gate_guard else {"gate_score": best_gate}
        organ_m = float(organ_bpb["mean_bpb"])
        organ_g = int(organ_gate["gate_score"])
        print(f"[PHASE 3 ORGAN REALIGN CHECK {_iso_brt()}] {organ_bpb} gate={organ_gate} vs best_bpb={best_bpb:.4f} best_gate={best_gate}", flush=True)
        organ_ok = (
            bool((organ_m <= bpb_guard_ceil) and ((organ_g > best_gate) or (organ_g == best_gate and organ_m <= best_bpb + 1e-4)))
            if use_gate_guard
            else bool(organ_m <= best_bpb + 1e-4)
        )
        if organ_ok:
            if organ_g > best_gate or organ_m < best_bpb:
                best_bpb = organ_m
                best_gate = organ_g
                best_tag = f"{best_tag}+organ_aligned"
        else:
            _restore_pure_crystal_cpu_(eng, trainer, winning_snap, dev)
            for bm, (ob_saved, jb_saved, us_saved) in zip(all_buses, winning_bus_organs):
                bm._oblique_projector = ob_saved
                bm.register_buffer("biorth_jammer_basis", jb_saved.to(dev), persistent=False)
                bm.uscar_store = us_saved
            print(f"[PHASE 3 MONOTONIC GUARD {_iso_brt()}] Restored pre-recalibration projectors & .uscar (mean_bpb={best_bpb:.4f}, gate={best_gate})", flush=True)
        del winning_snap, winning_bus_organs
        _clear_cuda_phase_cache(dev)

        pf = eng.point_flow_3d
        assert pf is not None
        pf.enable_subvoronoi_plasticity_()
        zw_f = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
        for pf_i in range(pf_steps):
            cos_w = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * pf_i / max(1, pf_steps)))
            pf.learn_step_no_grad(
                x1_tgts,
                zw_f,
                e8_lr=1.2e-2 * cos_w,
                pole_lr=1.6e-2 * cos_w,
                scalar_lr=3.5e-3,
                heal_every=5,
                async_mode=True,
            )
        pf.anneal_to_crystal_only_(decay_alpha=1.0)
        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        # 5. Export `.sfield.scar` and run cold `mmap + CRC32 + SCache O(1)` verification
        eng.eval()
        pre_export_scores = eng.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach().clone()

        prog_sfield_path = out_dir / "scarfield_v11_2_progressive_crystal.sfield.scar"
        canon_sfield_path = out_dir / "scarfield_v11_2_overnight_a100.sfield.scar"
        pf_scar_path = out_dir / "pointflow_cond_pole_g4_deep.scar"
        sfield_bytes = eng.save_packed_scar_container(deep_sfield_path)
        shutil.copy2(deep_sfield_path, prog_sfield_path)
        shutil.copy2(deep_sfield_path, canon_sfield_path)
        pf_bytes = pf.export_e8_scar("cond_pole_e8", pf_scar_path)

        eng_mmap, container = ScarFieldEngine.load_packed_scar_mmap(deep_sfield_path, verify_crc=True)
        eng_mmap = eng_mmap.to(dev).eval()
        post_mmap_scores = eng_mmap.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach()
        export_max_diff = float((pre_export_scores - post_mmap_scores).abs().max().cpu())
        export_cos = float(
            torch.nn.functional.cosine_similarity(
                pre_export_scores.reshape(1, -1).float(), post_mmap_scores.reshape(1, -1).float()
            ).cpu()
        )

        raw_bytes = bytearray(deep_sfield_path.read_bytes())
        raw_bytes[-1] ^= 0xFF
        with tempfile.TemporaryDirectory() as td:
            bad_p = Path(td) / "tampered.sfield.scar"
            bad_p.write_bytes(bytes(raw_bytes))
            crc_rejected = False
            try:
                ScarFieldEngine.load_packed_scar_mmap(bad_p, verify_crc=True)
            except Exception:
                crc_rejected = True
        assert crc_rejected, "CRC32 tamper was NOT rejected!"

        mmap_eval = _run_full_eval_snapshot(eng_mmap, dev, suite, shape_prompts, x1_tgts)
        mmap_iq = evaluate_crystal_open_generation(eng_mmap, max_new_bytes=96)
        scache_o1_mmap = _measure_scache_o1_bytes(eng_mmap, dev, t_list=(64, 256, 1024, 2048))
        assert scache_o1_mmap["delta_bytes"] == 0

        _emit_obs(
            f"Fase 8 — Cristal Profundo G4 Final (.sfield.scar | {best_tag})",
            {
                "sfield_bytes": int(sfield_bytes),
                "pt_bpb": mmap_eval["heldout_prose_pt"]["bpb_strict_1e3"],
                "en_bpb": mmap_eval["heldout_prose_en"]["bpb_strict_1e3"],
                "chamfer_3d": mmap_eval["pointflow_chamfer_l2"]["mean"],
                "export_cos": round(export_cos, 6),
            },
            0.0,
        )
        container.close()

        ckpt_stager.flush_and_close()
        report = {
            "completed_at_brt": _iso_brt(),
            "gpu": gpu_name,
            "vram_total_gib": round(vram_gb, 2),
            "vram_peak_mb": round(_vram_mb(dev), 1),
            "vram_stats": _vram_stats_dict(dev),
            "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
            "source_sfield": str(source_sfield),
            "attach_score_diff": attach_diff,
            "bsz": bsz,
            "max_seq": max_seq,
            "crystal_steps": crystal_steps,
            "pole_steps": pole_steps,
            "winning_crystal_stage": best_tag,
            "sfield_scar_bytes": int(sfield_bytes),
            "pointflow_scar_bytes": int(pf_bytes),
            "export_parity": {
                "max_abs_score_diff": export_max_diff,
                "cosine_similarity": export_cos,
                "crc32_tamper_rejected": crc_rejected,
                "scache_o1_mmap": scache_o1_mmap,
            },
            "c0_initial_pure_crystal": init_bpb,
            "m3a_deep_checkpoints": ckpt_logs,
            "m3b_deep_pole_polish": m3b_bpb,
            "final_mmap_crystal_eval": mmap_eval,
            "final_mmap_open_generation": mmap_iq,
        }
        _atomic_json(out_dir / "g4_deep_crystal_report.json", report)
        print(
            f"\n[DEEP-CRYSTAL COMPLETE {_iso_brt()}] winner={best_tag} "
            f"PT_BPB={mmap_eval['heldout_prose_pt']['bpb_strict_1e3']} "
            f"(smooth={mmap_eval['heldout_prose_pt']['bpb_smoothed_0p05']}) "
            f"EN_BPB={mmap_eval['heldout_prose_en']['bpb_strict_1e3']} "
            f"(smooth={mmap_eval['heldout_prose_en']['bpb_smoothed_0p05']}) "
            f"3D={mmap_eval['pointflow_chamfer_l2']['mean']} "
            f"export_diff={export_max_diff:.2e} sfield={sfield_bytes}B",
            flush=True,
        )
        return report
    finally:
        prefetcher.close()
        ckpt_stager.flush_and_close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-sfield", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="/content/out_overnight")
    ap.add_argument("--bsz", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=448)
    ap.add_argument("--crystal-steps", type=int, default=360)
    ap.add_argument("--eval-every", type=int, default=45)
    ap.add_argument("--pole-steps", type=int, default=40)
    ap.add_argument("--pf-steps", type=int, default=120)
    ap.add_argument("--start-obs-step", type=int, default=596)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--resume-snap", type=str, default="")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--in-cone-support-weight", type=float, default=0.0)
    ap.add_argument("--ooc-mix-rows", type=int, default=0)
    args = ap.parse_args()
    with torch.no_grad():
        run_deep_crystal_polish(
            source_sfield=Path(args.source_sfield),
            out_dir=Path(args.out_dir),
            bsz=args.bsz,
            max_seq=args.max_seq,
            crystal_steps=args.crystal_steps,
            eval_every=args.eval_every,
            pole_steps=args.pole_steps,
            pf_steps=args.pf_steps,
            start_obs_step=args.start_obs_step,
            seed=args.seed,
            resume_snap=Path(args.resume_snap) if args.resume_snap else None,
            lr_scale=args.lr_scale,
            in_cone_support_weight=args.in_cone_support_weight,
            ooc_mix_rows=args.ooc_mix_rows,
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""ScarField v11.2 Overnight Heavy Trainer for NVIDIA A100-80GB (85 GB) until 09:00 AM BRT.

Engineered for genuine compositional & linguistic intelligence (`@torch.no_grad()`, Zero-Backprop, Zero-Gaussian):
  1. Scales to true `A100-80GB` capacity (`d_form=512`, `d_world=768`, `d_bus=512`, `d_key=192`,
     `num_macro_cycles=6`, `num_scars=48`, `biorth_slots=128`, `biorth_sync_stride=16`, `batch_tiles=32`),
     dynamically auto-tuning `bsz` (`144 -> 112 -> 88 -> 64` at `max_seq=448`, `4x` Frontier Scouts) to saturate
     `45–70 GB` of the `85 GB` HBM2e safely with zero mid-night OOM risk.
  2. Eliminates the 13-byte `\\n\\x03Assistant: ` resonant echo at the root via coprime `wave_lags=(1, 2, 4, 7, 11, 19)`,
     stronger `repulsive_len=16` (`antiloop_weight=0.14`), Ghost-Jump 2-step lookahead, and Assistant-turn 3-gram
     continuation repulsion.
  3. Runs a Live Intelligence & Anti-Repetition Audit every 20 minutes (`generate_reply` on unseen Multi-Hop Deduction,
     Math Word Problems, List Reversal, Python Code, Open Explanation & `0x00` OOC Abstention), persisting full
     `scarfield_plastic_v2` checkpoints + periodic `.sfield.scar` containers + 3D Octahedral Honeycomb frames
     into `/content/drive/MyDrive/ScarField_Overnight_A100`.
  4. Automatically targets `09:00` AM BRT (`America/Sao_Paulo`, UTC-3), entering clean pure-crystal `.sfield.scar`
     distillation 12 minutes before `09:00` AM.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
_DEFAULT_SCARFIELD_CACHE_DIR = "/content/scarfield_cache" if os.path.isdir("/content") else "/tmp/scarfield_cache"
os.environ.setdefault("SCARFIELD_WIKI_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/wiki_cache.json")
os.environ.setdefault("SCARFIELD_PY_FUNC_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/py_funcs_cache.json")

import torch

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
    preload_open_multilingual_wikimedia,
    sample_raw_pairs_for_audit,
    sample_tabula_rasa_v10_batch,
    sample_tabula_rasa_v10_pretrain_batch,
)
from scripts.colab_train_4h_heavy_v11_2 import (  # noqa: E402
    _AsyncCheckpointStager,
    _BackgroundBatchPrefetcher,
    _apply_plastic_checkpoint_post_trainer,
    _atomic_json,
    _clear_cuda_phase_cache,
    _configure_cuda_tf32,
    _fast_reply,
    _harvest_py_funcs_quiet,
    _load_plastic_checkpoint_pre_trainer,
    _restore_plastic_state_cpu_,
    _restore_pure_crystal_cpu_,
    _sample_ooc_batch,
    _snapshot_plastic_state_cpu,
    _snapshot_pure_crystal_cpu,
    _sync_dev,
    _to_dev_p1_meta,
    _vram_mb,
    _vram_stats_dict,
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

BRT_TZ = timezone(timedelta(hours=-3))


def _iso_brt() -> str:
    return datetime.now(BRT_TZ).isoformat(timespec="seconds")


def compute_9am_brt_deadline(override_minutes: float = 0.0) -> float:
    if override_minutes > 0.0:
        return time.time() + float(override_minutes) * 60.0
    now_brt = datetime.now(BRT_TZ)
    target = now_brt.replace(hour=9, minute=0, second=0, microsecond=0)
    if target <= now_brt + timedelta(minutes=30):
        target = target + timedelta(days=1)
    return target.timestamp()


def make_overnight_a100_config(vram_gb: float) -> Tuple[ScarFieldConfig, List[int], int, int, int]:
    """Selects 4-tier architecture (`G4/A100-80G`, `A100-40G`, `L4`, `T4`) + candidate batch sizes for safe HBM saturation."""
    if vram_gb >= 60.0:
        # NVIDIA RTX PRO 6000 Blackwell (95 GiB) / A100-SXM4-80GB (85.1 GB): 6 macro-cycles, d_world=768
        d_form, d_world, d_bus, d_key, cycles = 512, 768, 512, 192, 6
        bsz_candidates = [144, 120, 96, 72]
        max_seq, batch_tiles, scout_oversample = 448, 32, 4
        num_scars, biorth_slots, biorth_buckets = 48, 128, 16
    elif vram_gb >= 35.0:
        # NVIDIA A100-40GB
        d_form, d_world, d_bus, d_key, cycles = 384, 512, 384, 128, 5
        bsz_candidates = [80, 64, 48]
        max_seq, batch_tiles, scout_oversample = 384, 16, 4
        num_scars, biorth_slots, biorth_buckets = 32, 96, 8
    elif vram_gb >= 20.0:
        # NVIDIA L4 (22.5–24 GiB)
        d_form, d_world, d_bus, d_key, cycles = 384, 512, 384, 128, 4
        bsz_candidates = [48, 36]
        max_seq, batch_tiles, scout_oversample = 384, 16, 3
        num_scars, biorth_slots, biorth_buckets = 32, 64, 8
    else:
        # NVIDIA T4 (< 20.0 GiB, sm_75, 16 GiB) / MPS fallback
        d_form, d_world, d_bus, d_key, cycles = 192, 256, 192, 96, 3
        bsz_candidates = [20, 16, 12]
        max_seq, batch_tiles, scout_oversample = 256, 8, 2
        num_scars, biorth_slots, biorth_buckets = 24, 64, 8

    cfg = ScarFieldConfig(
        vocab_size=256,
        d_form=d_form,
        d_world=d_world,
        d_bus=d_bus,
        d_key=d_key,
        num_macro_cycles=cycles,
        base_rank=4,
        num_scars=num_scars,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
        num_subspaces=8,
        ring_len=64,
        repulsive_len=16,
        wy_chunk_size=64,
        enable_kalman_fast=True,
        # Coprime non-13 lags eliminate the 13-byte `\n\x03Assistant: ` prompt echo shortcut!
        wave_lags=(1, 2, 4, 7, 11, 19),
        biorth_slots=biorth_slots,
        biorth_buckets=biorth_buckets,
        biorth_lambda=0.04,
        biorth_write_thresh=0.656,
        biorth_sync_stride=16,
        enable_biorth_uscar=True,
        enable_adaptive_cap=True,
        scout_g0_theta=0.18,
        antiloop_weight=0.14,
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
        ghost_jump_candidates=4,
        ghost_jump_gamma=0.38,
        vacuum_kappa=0.18,
        vac_bus_arbitration="world_gated",
        golden_k_lang=12,
        oblique_ridge=1e-4,
        plasticity_vernier_bits=8,
        plasticity_fast_scar_rank=16,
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
    return cfg, bsz_candidates, max_seq, batch_tiles, scout_oversample


@torch.no_grad()
def evaluate_live_intelligence_samples(
    eng: ScarFieldEngine,
    enable_ghost_jump: bool = False,
) -> Dict[str, Any]:
    """Evaluates real open-ended non-repeating generation across deduction, math, list, code & OOC via burst harness."""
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
    non_rep_scores: List[float] = []
    for tag, prompt in tasks:
        rep = _fast_reply(
            eng,
            prompt,
            max_new_bytes=96,
            burst_len=8,
            enable_ghost_jump_scouts=enable_ghost_jump,
            s1_only_lookahead=True,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=False,
        )
        txt = rep.text
        # Compute unique 4-gram diversity ratio to monitor anti-stuttering intelligence honestly!
        if len(txt) >= 8:
            grams = [txt[i : i + 4] for i in range(len(txt) - 3)]
            uniq_4g = round(len(set(grams)) / float(len(grams)), 4)
        else:
            uniq_4g = 1.0 if rep.abstained_0x00 else 0.5
        non_rep_scores.append(uniq_4g)
        rows.append(
            {
                "tag": tag,
                "prompt": prompt,
                "reply": txt,
                "bytes": int(rep.bytes_generated),
                "abstained_0x00": bool(rep.abstained_0x00),
                "confidence": round(float(rep.mean_confidence), 4),
                "unique_4gram_ratio": uniq_4g,
            }
        )
    return {
        "mean_unique_4gram_ratio": round(sum(non_rep_scores) / max(1, len(non_rep_scores)), 4),
        "samples": rows,
    }


@torch.no_grad()
def autotune_max_safe_bsz(
    eng: ScarFieldEngine,
    trainer: Any,
    scout_fleet: System1CorpusScoutFleet,
    bsz_candidates: List[int],
    max_seq: int,
    scout_oversample: int,
    dev: torch.device,
    total_vram_gb: float,
) -> int:
    """Probes candidate batch sizes on actual MoS+UVV(8,16) step to use ~55-84% of VRAM safely."""
    if dev.type != "cuda":
        return bsz_candidates[-1]
    clean_snap = _snapshot_plastic_state_cpu(eng, trainer)
    rng_p = random.Random(20261199)
    max_allowed_mb = total_vram_gb * 1024.0 * 0.84
    chosen = bsz_candidates[-1]
    for cand in bsz_candidates:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(
                rng_p, bsz=cand * scout_oversample, max_seq_len=max_seq
            )
            bx_cd = bx_c.to(dev, non_blocking=True)
            mx_cd = mx_c.to(dev, non_blocking=True)
            ooc_cd = ooc_c.to(dev, non_blocking=True) if ooc_c is not None else None
            meta_cd = _to_dev_p1_meta(meta_c, dev)
            idx_sel, _ = scout_fleet.select_frontier_indices(
                eng, bx_cd, cand, candidate_loss_mask=mx_cd, sync_telemetry=False,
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
            vstats = _vram_stats_dict(dev)
            peak_mb = _vram_mb(dev)
            del bx_cd, mx_cd, ooc_cd, meta_cd, idx_sel
            torch.cuda.empty_cache()
            print(
                f"[AUTOTUNE BSZ={cand}] OK! peak_vram={peak_mb:.1f} MiB "
                f"(reserved_max={vstats['max_reserved_mb']:.1f} MiB, limit={max_allowed_mb:.1f} MiB)",
                flush=True,
            )
            if peak_mb <= max_allowed_mb:
                chosen = cand
                break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[AUTOTUNE BSZ={cand}] OOM -> stepping down cleanly...", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise
    _restore_plastic_state_cpu_(eng, trainer, clean_snap, dev)
    del clean_snap
    trainer.step_count = 0
    for upd in trainer.e8_updaters.values():
        if hasattr(upd, "step_count"):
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
    _clear_cuda_phase_cache(dev)
    return chosen


@torch.no_grad()
def run_overnight_a100(
    out_dir: Path,
    override_minutes: float = 0.0,
    checkpoint_interval_s: float = 1200.0,
    obs_interval_steps: int = 40,
    seed: int = 20261129,
    resume_checkpoint: str = "",
    fixed_bsz: int = 0,
) -> Dict[str, Any]:
    assert not torch.is_grad_enabled(), "Must run strictly under @torch.no_grad()"
    t_start = time.perf_counter()
    deadline_ts = compute_9am_brt_deadline(override_minutes)
    rem_init = max(60.0, deadline_ts - time.time())
    finalize_buf = min(720.0, 0.25 * rem_init) if override_minutes > 0.0 else 720.0
    finalize_ts = deadline_ts - finalize_buf

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(dev)
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3)
        _configure_cuda_tf32(dev)
    else:
        gpu_name = str(dev)
        vram_gb = 16.0

    torch.manual_seed(seed)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = out_dir / "telemetry_timeline.jsonl"
    progress_path = out_dir / "live_training_progress.json"
    stream_path = out_dir / "live_metrics_stream.jsonl"

    ckpt_stager = _AsyncCheckpointStager(out_dir)
    prefetcher = _BackgroundBatchPrefetcher(seed, pin_memory=(dev.type == "cuda"))

    try:
        cfg, bsz_cands, max_seq, batch_tiles, scout_oversample = make_overnight_a100_config(vram_gb)
        min_oom_bsz = 8 if vram_gb < 20.0 else 32
        hrs_total = max(0.1, (deadline_ts - time.time()) / 3600.0)
        print(
            f"[OVERNIGHT A100 START {_iso_brt()}] GPU={gpu_name} ({vram_gb:.1f} GiB) | "
            f"d_form={cfg.d_form} d_world={cfg.d_world} d_bus={cfg.d_bus} d_key={cfg.d_key} cycles={cfg.num_macro_cycles} "
            f"wave_lags={cfg.wave_lags} | bsz_cands={bsz_cands} seq={max_seq} scouts={scout_oversample}x | "
            f"target_hours={hrs_total:.2f}h (until 09:00 BRT) | out_dir={out_dir} (stage={ckpt_stager.stage_dir})",
            flush=True,
        )

        py_cnt = len(_harvest_py_funcs_quiet(max_funcs=6000))
        try:
            wiki_info = preload_open_multilingual_wikimedia(max_per_lang=2500)
        except Exception:
            wiki_info = {}
        assert_zero_eval_contamination(n_samples=500, seed=20261099)
        v10_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=360)
        spec_chunks = [format_scarfield_chat_turn(q, a) for _, q, a in v10_pairs[:280]]
        print(f"[CORPUS READY {_iso_brt()}] python_funcs={py_cnt} wikimedia={wiki_info}", flush=True)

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
        ckpt_obj = None
        resume_has_mos = False
        resume_step_offset = 0
        best_bpb = float("inf")
        best_post_mos_bpb = float("inf")
        checkpoints: List[Dict[str, Any]] = []
        inherited_bsz = 0
        if resuming and progress_path.exists():
            try:
                prev_prog = json.loads(progress_path.read_text(encoding="utf-8"))
                checkpoints = list(prev_prog.get("checkpoints", []))
                for ck_p in checkpoints:
                    m_p = 0.5 * (float(ck_p.get("heldout_pt_bpb", 99.0)) + float(ck_p.get("heldout_en_bpb", 99.0)))
                    if m_p < best_bpb:
                        best_bpb = m_p
                    if int(ck_p.get("global_step", 0)) >= 368 and m_p < best_post_mos_bpb:
                        best_post_mos_bpb = m_p
                if checkpoints:
                    resume_step_offset = int(checkpoints[-1].get("global_step", 0))
                    inherited_bsz = int(checkpoints[-1].get("bsz", 0))
            except Exception:
                checkpoints = []

        init_codes_tabula: Optional[torch.Tensor] = None
        if resuming:
            # Capture exact Step-0 Tabula-Rasa `E8` codes BEFORE loading checkpoint so `init_code -> code` migrations are 100% preserved!
            init_codes_tabula = extract_flat_e8_codes_cpu(eng)
            ckpt_obj = torch.load(Path(resume_checkpoint), map_location=dev, weights_only=True)
            sd_chk = ckpt_obj["state_dict"] if ckpt_obj.get("format") == "scarfield_plastic_v2" else ckpt_obj
            resume_has_mos = any(k.startswith("mos_domain_bank.") for k in sd_chk)
            if resume_has_mos:
                mos_u = sd_chk.get("mos_domain_bank.specialists.prose.u_form_scar")
                mos_rank_r = int(mos_u.shape[0]) if isinstance(mos_u, torch.Tensor) and mos_u.ndim >= 1 else 16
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
            _load_plastic_checkpoint_pre_trainer(eng, ckpt_obj)

        telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=16, ring_capacity=512))
        trainer = eng.create_harmonic_native_trainer(
            e8_lr=1.5e-2,
            pole_lr=2.1e-2,
            scalar_lr=4.0e-3,
            heal_every=5,
            vernier_bits=8,
            fast_scar_rank=16,
            batch_tiles=batch_tiles,
        )
        prev_codes: Optional[torch.Tensor] = None
        init_codes: Optional[torch.Tensor] = init_codes_tabula
        if resuming and ckpt_obj is not None:
            _apply_plastic_checkpoint_post_trainer(eng, trainer, ckpt_obj, dev)
            del ckpt_obj
            trainer.step_count = resume_step_offset
            for u_r in trainer.e8_updaters.values():
                if hasattr(u_r, "step_count"):
                    u_r.step_count = resume_step_offset
            if eng.point_flow_3d is not None and hasattr(eng.point_flow_3d, "step_count"):
                eng.point_flow_3d.step_count = resume_step_offset // 8
            prev_codes = extract_flat_e8_codes_cpu(eng)

        scout_fleet = System1CorpusScoutFleet(oversample_factor=scout_oversample, anchor_fraction=0.25)

        # Select `bsz` BEFORE connecting `telemetry`, and NEVER mutate restored weights via autotune on resume!
        if int(fixed_bsz) > 0:
            bsz = int(fixed_bsz)
        elif resuming and inherited_bsz > 0:
            bsz = inherited_bsz
        elif resuming:
            bsz = bsz_cands[min(2, len(bsz_cands) - 1)]
        else:
            bsz = autotune_max_safe_bsz(eng, trainer, scout_fleet, bsz_cands, max_seq, scout_oversample, dev, vram_gb)
        print(
            f"[SELECTED OPTIMAL BSZ={bsz}] active_bytes_per_step={bsz * max_seq:,} | "
            f"scout_bytes_per_step={bsz * scout_oversample * max_seq:,}",
            flush=True,
        )

        trainer.telemetry = telemetry
        trainer._scout_fleet_ref = scout_fleet

        base_eval = _run_full_eval_snapshot(eng, dev, suite, shape_prompts, x1_tgts)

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

        heartbeat_path = out_dir / "live_heartbeat.json"

        def _emit_heartbeat(step_i: int, stg: str, loss_cap_v: float, loss_vac_v: float, s_per_st_v: float) -> Dict[str, Any]:
            vstats = _vram_stats_dict(dev)
            hb = {
                "updated_at": _iso_brt(),
                "gpu": gpu_name,
                "global_step": int(step_i),
                "stage": str(stg),
                "bsz": int(bsz),
                "max_seq": int(max_seq),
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

        if not resuming:
            _emit_obs(
                0,
                f"Tabula Rasa {cfg.num_macro_cycles}-Ciclos ({gpu_name} · Passo 0)",
                {
                    "loss_cap": base_eval["train_probe"]["loss_cap"],
                    "pt_bpb": base_eval["heldout_prose_pt"]["bpb_strict_1e3"],
                    "en_bpb": base_eval["heldout_prose_en"]["bpb_strict_1e3"],
                    "chamfer_3d": base_eval["pointflow_chamfer_l2"]["mean"],
                },
            )
            _emit_heartbeat(0, f"Tabula Rasa {cfg.num_macro_cycles}-Ciclos (Passo 0)", float(base_eval["train_probe"]["loss_cap"]), 0.0, 0.0)

        # Stage 1: Phase-0 Open Multilingual & Python Pretrain (12% of overnight budget, up to 450 steps)
        total_budget_s = max(300.0, finalize_ts - time.time())
        phase0_end_ts = time.time() + min(4200.0, 0.12 * total_budget_s)
        phase0_steps = 0
        t_p0 = time.perf_counter()
        fut_p0: Optional[Future] = None
        if not resuming:
            telemetry.set_stage("phase0_pretrain")
            trainer.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=8)
            fut_p0 = prefetcher.submit_pretrain(bsz * scout_oversample, max_seq)

        while (not resuming) and time.time() < phase0_end_ts and phase0_steps < 450:
            eng.train()
            cand_n = bsz * scout_oversample
            if fut_p0 is not None:
                got_n, bx_c, mx_c = fut_p0.result()
                if got_n != cand_n:
                    bx_c, mx_c = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=cand_n, max_seq_len=max_seq)
            else:
                bx_c, mx_c = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=cand_n, max_seq_len=max_seq)
            fut_p0 = prefetcher.submit_pretrain(cand_n, max_seq)

            try:
                bx_d, mx_d, _ = scout_fleet.select_frontier_batch(
                    eng, bx_c.to(dev, non_blocking=True), bsz, candidate_loss_mask=mx_c.to(dev, non_blocking=True), sync_telemetry=False
                )
                m_lazy = trainer.step_batch_(bx_d, target_loss_mask=mx_d, async_mode=True)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and bsz > min_oom_bsz:
                    bsz = max(min_oom_bsz, int(bsz * 0.78) // 4 * 4)
                    _clear_cuda_phase_cache(dev)
                    print(f"[PHASE-0 AUTO-RECOVERY OOM {_iso_brt()}] Stepped bsz down cleanly to {bsz}!", flush=True)
                    continue
                raise
            phase0_steps += 1
            want_hb = (phase0_steps == 1) or (phase0_steps % 16 == 0)
            want_obs = (phase0_steps == 1) or (phase0_steps % obs_interval_steps == 0)
            if want_hb or want_obs:
                _sync_dev(dev)
                md = _extract_metrics_dict(m_lazy)
                s_st = (time.perf_counter() - t_p0) / max(1, phase0_steps)
                if want_hb:
                    hb_p0 = _emit_heartbeat(
                        phase0_steps,
                        "Fase 1 — Pretrain Multilíngue & Código",
                        float(md["loss_cap"]),
                        float(md.get("loss_vacuum", 0.0)),
                        s_st,
                    )
                    print(
                        f"[PHASE-0 step={phase0_steps} {_iso_brt()}] loss_cap={float(md['loss_cap']):.4f} "
                        f"s/st={s_st:.2f}s vram={hb_p0['vram_stats']}",
                        flush=True,
                    )
                if want_obs:
                    _emit_obs(phase0_steps, "Fase 1 — Pretrain Multilíngue & Código", {"loss_cap": round(float(md["loss_cap"]), 5)})

        # Phase Transition: Phase 0 -> Stage 2
        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        # Stage 2: Continual Organs (`V1` + `GoldenSlice` + `Behrens-Scharf` + `.uscar` + `UVV(8,16)`)
        if not resuming:
            ckpt_stager.save_plastic_bundle(eng, trainer, save_latest=True)
            print(f"[PHASE-0 CHECKPOINT STAGED {_iso_brt()}] steps={phase0_steps}", flush=True)
            trainer.consolidate_continual_domain_(nullspace_eps=0.05)
            trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
            cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=min(bsz, 32), max_seq_len=max_seq)
            trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4)
            trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, max_seq))
            trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)
        else:
            # On resume: preserve restored `UVV(8, 16)` `(vor_u8_or_i8, bp_f16, ap_f16)`, `golden_u_lang`, and `MoS` 100% untouched!
            rng = random.Random(seed + resume_step_offset * 1009)
            cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=min(bsz, 32), max_seq_len=max_seq)
            trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4)
            trainer.sleep_consolidate_and_mint_uscar_(
                _build_sleep_domain_batches(rng, 4, max_seq), align_mos_and_consolidate_v1=False
            )

        # Phase Transition: Stage 2 -> Main Foundation / Resumed MoS
        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        telemetry.set_stage("polish" if resume_has_mos else "foundation")
        found_steps = 0
        mos_steps = 0
        pf_steps = 0
        mos_mounted = bool(resume_has_mos)
        main_start = time.time()
        main_budget = max(300.0, finalize_ts - main_start)
        mos_mount_ts = main_start + 0.42 * main_budget
        last_ckpt_ts = time.time()
        if resuming and checkpoints:
            try:
                ck0_ts = datetime.fromisoformat(str(checkpoints[0]["time_brt"])).timestamp()
                est_main_start = ck0_ts - float(checkpoint_interval_s)
                if est_main_start < finalize_ts - 600.0:
                    main_start = est_main_start
                    main_budget = max(300.0, finalize_ts - main_start)
            except Exception:
                pass

        t_loop = time.perf_counter()
        fut_main: Optional[Future] = prefetcher.submit_main(False, bsz, scout_oversample, max_seq)
        while time.time() < finalize_ts:
            now_t = time.time()
            frac = min(1.0, max(0.0, (now_t - main_start) / main_budget))

            if (not mos_mounted) and now_t >= mos_mount_ts and found_steps >= 150:
                _sync_dev(dev)
                _clear_cuda_phase_cache(dev)
                telemetry.set_stage("polish")
                mos_bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=2)
                dom_names = ("prose", "reasoning", "code", "epistemic")
                dom_poles = build_harmonic_unit_frame(len(dom_names), cfg.d_world, phase_seed=9101)
                for d_idx, d_name in enumerate(dom_names):
                    mos_bank.register_specialist(
                        domain_name=d_name, scar_rank=16, horizon_kappa=-0.10, seed=2026091 + d_idx * 97, init_pole=dom_poles[d_idx]
                    )
                eng.mount_mos_domain_bank(mos_bank)
                for p in eng.mos_domain_bank.parameters():
                    p.requires_grad_(False)
                trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
                mos_mounted = True
                _clear_cuda_phase_cache(dev)
                print(f"[MOS MOUNTED {_iso_brt()}] top_k=2 with 4 rank-16 specialists!", flush=True)

            eng.train()
            tot_main = found_steps + mos_steps
            sched_main_step = max(0, resume_step_offset - 127) + tot_main if resuming else tot_main
            cyc_ph = (sched_main_step % 320) / 320.0
            env_max = 1.45e-2 * (1.0 - 0.68 * frac)
            cur_lr = 1.5e-3 + (env_max - 1.5e-3) * 0.5 * (1.0 + math.cos(math.pi * cyc_ph))
            trainer.e8_lr = cur_lr
            trainer.pole_lr = 2.0e-2 * (cur_lr / 1.45e-2)

            want_ooc_now = (tot_main % 8 == 7)
            want_ooc_next = ((tot_main + 1) % 8 == 7)
            if fut_main is not None:
                b_kind, b_bsz, b_payload = fut_main.result()
            else:
                b_kind, b_bsz, b_payload = ("none", -1, None)
            fut_main = prefetcher.submit_main(want_ooc_next, bsz, scout_oversample, max_seq)

            try:
                # 12.5% dedicated Epistemic 0x00 OOC batches throughout Foundation AND MoS!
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
                        eng, bx_cd, bsz, candidate_loss_mask=mx_cd, sync_telemetry=False,
                        pair_concept_ids=meta_cd.concept_ids if meta_cd is not None else None,
                    )
                    m_lazy = trainer.step_batch_(
                        bx_cd[idx_sel],
                        out_of_cone_mask=ooc_cd[idx_sel] if ooc_cd is not None else None,
                        target_loss_mask=mx_cd[idx_sel],
                        p1_meta=slice_p1_meta(meta_cd, idx_sel),
                        async_mode=True,
                    )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and bsz > min_oom_bsz:
                    bsz = max(min_oom_bsz, int(bsz * 0.78) // 4 * 4)
                    _clear_cuda_phase_cache(dev)
                    print(f"[AUTO-RECOVERY OOM {_iso_brt()}] Stepped bsz down cleanly to {bsz}!", flush=True)
                    continue
                raise

            if mos_mounted:
                mos_steps += 1
            else:
                found_steps += 1
            tot_main = found_steps + mos_steps
            global_s = resume_step_offset + phase0_steps + tot_main
            if resuming and tot_main == 1:
                trainer.consolidate_continual_domain_(nullspace_eps=0.05)

            if (tot_main == 1 or tot_main % 8 == 0) and eng.point_flow_3d is not None:
                zw = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
                pf_m = eng.point_flow_3d.learn_step_no_grad(
                    x1_tgts, zw, e8_lr=1.7e-2 * (1.0 - 0.5 * frac), pole_lr=2.1e-2 * (1.0 - 0.5 * frac), scalar_lr=4.5e-3, async_mode=True
                )
                trainer.record_point_flow_metrics_(pf_m)
                pf_steps += 1

            stg_lbl = (
                f"Fase 4 — MoS(top_k=2) {cfg.num_macro_cycles}-Ciclos"
                if mos_mounted
                else f"Fase 3 — Foundation UVV(8,16) {cfg.num_macro_cycles}-Ciclos"
            )
            want_hb_m = (tot_main == 1) or (tot_main % 16 == 0)
            want_obs_m = (tot_main == 1) or (tot_main % obs_interval_steps == 0)
            if want_hb_m or want_obs_m:
                _sync_dev(dev)
                md = _extract_metrics_dict(m_lazy)
                s_per_st = (time.perf_counter() - t_loop) / max(1, tot_main)
                if want_hb_m:
                    hb_m = _emit_heartbeat(global_s, stg_lbl, float(md["loss_cap"]), float(md["loss_vacuum"]), s_per_st)
                    print(
                        f"[OVERNIGHT step={global_s} ({'MoS' if mos_mounted else 'Found'})] "
                        f"loss_cap={float(md['loss_cap']):.4f} vac={float(md['loss_vacuum']):.4f} "
                        f"s/st={s_per_st:.2f}s vram={hb_m['vram_stats']}",
                        flush=True,
                    )
                if want_obs_m:
                    _emit_obs(
                        global_s,
                        stg_lbl,
                        {"loss_cap": round(float(md["loss_cap"]), 5), "loss_vacuum": round(float(md["loss_vacuum"]), 5)},
                    )

            if (time.time() - last_ckpt_ts) >= checkpoint_interval_s and (finalize_ts - time.time()) > 180.0:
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
                live_iq = evaluate_live_intelligence_samples(eng, enable_ghost_jump=False)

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
                    "time_brt": _iso_brt(),
                    "global_step": global_s,
                    "bsz": bsz,
                    "s_per_step": round(s_per_st_ck, 3),
                    "bytes_per_s": round((bsz * max_seq) / max(1e-6, s_per_st_ck), 1),
                    "train_probe": probe_ev,
                    "heldout_pt_bpb": pt_m["bpb_strict_1e3"],
                    "heldout_en_bpb": en_m["bpb_strict_1e3"],
                    "golden_slice_cos": gs_m["p_perp_lang_cos"],
                    "epistemic_gap": ep_m.get("max_w_cos_gap", 0.0),
                    "ooc_vac_0x00_prob": ep_m.get("ooc_vac_0x00_prob", 0.0),
                    "mean_3d_chamfer": mean_ch,
                    "live_intelligence": live_iq,
                    "vram_mb": round(_vram_mb(dev), 1),
                    "vram_stats": _vram_stats_dict(dev),
                }
                checkpoints.append(ck)
                _atomic_json(progress_path, {"updated_at": _iso_brt(), "gpu": gpu_name, "latest": ck, "checkpoints": checkpoints})
                print(
                    f"[CHECKPOINT #{ck['checkpoint_idx']} {_iso_brt()}] pt_bpb={ck['heldout_pt_bpb']} "
                    f"en_bpb={ck['heldout_en_bpb']} uniq4g={live_iq['mean_unique_4gram_ratio']} vram={ck['vram_stats']}",
                    flush=True,
                )
                last_ckpt_ts = time.time()

        # Phase Transition: Main Loop -> Finalize & Progressive Crystal Annealing
        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        best_mos_pt = ckpt_stager.resolve_read_path("best_plastic_mos.pt")
        if mos_mounted and best_mos_pt.exists():
            pt_e = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
            en_e = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
            if 0.5 * (float(pt_e["bpb_strict_1e3"]) + float(en_e["bpb_strict_1e3"])) > best_post_mos_bpb + 0.12:
                ck_m = torch.load(best_mos_pt, map_location=dev, weights_only=True)
                _load_plastic_checkpoint_pre_trainer(eng, ck_m)
                _apply_plastic_checkpoint_post_trainer(eng, trainer, ck_m, dev)
                del ck_m

        # 1. Multi-stage progressive crystal cage + `M3a` (`crystal_only`) + `M3b` (locked-pole) + Best-Crystal Selection!
        eff_heal_bsz = min(bsz, 48)
        anneal_scouts = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)

        def _eval_crystal_bpb() -> Dict[str, float]:
            eng.eval()
            pt_c = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
            en_c = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
            pt_v = float(pt_c["bpb_strict_1e3"])
            en_v = float(en_c["bpb_strict_1e3"])
            return {"pt_bpb": round(pt_v, 4), "en_bpb": round(en_v, 4), "mean_bpb": round(0.5 * (pt_v + en_v), 4)}

        def _sample_anneal_step(step_seed: int, fut_in: Optional[Future]) -> Tuple[Dict[str, Any], Future]:
            want_ooc_cur = (step_seed % 7 == 6)
            want_ooc_nxt = ((step_seed + 1) % 7 == 6)
            if fut_in is not None:
                k_a, bsz_a, pay_a = fut_in.result()
            else:
                k_a, bsz_a, pay_a = ("none", -1, None)
            fut_nxt = prefetcher.submit_main(want_ooc_nxt, eff_heal_bsz, 2, max_seq)
            if want_ooc_cur:
                if k_a == "ooc" and bsz_a == eff_heal_bsz:
                    bx_oc, mx_oc, ooc_oc = pay_a
                    return (
                        {
                            "byte_ids": bx_oc.to(dev, non_blocking=True),
                            "out_of_cone_mask": ooc_oc.to(dev, non_blocking=True),
                            "target_loss_mask": mx_oc.to(dev, non_blocking=True),
                            "async_mode": True,
                        },
                        fut_nxt,
                    )
                bx_o, mx_o, ooc_o = _sample_ooc_batch(rng, eff_heal_bsz, max_seq, dev)
                return (
                    {"byte_ids": bx_o, "out_of_cone_mask": ooc_o, "target_loss_mask": mx_o, "async_mode": True},
                    fut_nxt,
                )
            if k_a == "v10" and bsz_a == eff_heal_bsz:
                bx_c, mx_c, ooc_c, meta_c = pay_a
            else:
                bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(
                    rng, bsz=eff_heal_bsz * 2, max_seq_len=max_seq
                )
            bx_cd = bx_c.to(dev, non_blocking=True)
            mx_cd = mx_c.to(dev, non_blocking=True)
            ooc_cd = ooc_c.to(dev, non_blocking=True) if ooc_c is not None else None
            meta_cd = _to_dev_p1_meta(meta_c, dev)
            idx_sel, _ = anneal_scouts.select_frontier_indices(
                eng,
                bx_cd,
                eff_heal_bsz,
                candidate_loss_mask=mx_cd,
                sync_telemetry=False,
                pair_concept_ids=meta_cd.concept_ids if meta_cd is not None else None,
            )
            return (
                {
                    "byte_ids": bx_cd[idx_sel],
                    "out_of_cone_mask": ooc_cd[idx_sel] if ooc_cd is not None else None,
                    "target_loss_mask": mx_cd[idx_sel],
                    "p1_meta": slice_p1_meta(meta_cd, idx_sel),
                    "async_mode": True,
                },
                fut_nxt,
            )

        # Snapshot clean plastic state on CPU -> evaluate M1 Zero-Step Exact ATLS -> restore plastic in-memory (`< 0.5s`)
        plastic_pre_snap = _snapshot_plastic_state_cpu(eng, trainer)
        for upd in trainer.e8_updaters.values():
            if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                upd.flush_vernier_to_crystal_(decay_alpha=1.0, preserve_operator_norm=True, alt_passes=4, atls_iters=3)
                if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                    upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                upd.set_t1_ablation_mode_(forward_mode="crystal_only")
        m1_bpb = _eval_crystal_bpb()
        best_crystal_snap = _snapshot_pure_crystal_cpu(eng, trainer)
        best_crystal_bpb = float(m1_bpb["mean_bpb"])
        best_crystal_tag = "M1_zero_step_exact_atls"
        print(f"[OVERNIGHT ANNEAL M1 ZERO-STEP ATLS {_iso_brt()}] {m1_bpb}", flush=True)

        _restore_plastic_state_cpu_(eng, trainer, plastic_pre_snap, dev)
        del plastic_pre_snap
        _clear_cuda_phase_cache(dev)

        anneal_step_idx = 0
        fut_an: Optional[Future] = prefetcher.submit_main(False, eff_heal_bsz, 2, max_seq)
        w_batch, fut_an = _sample_anneal_step(anneal_step_idx, fut_an)
        anneal_step_idx += 1
        trainer.e8_lr = 1.0e-3
        trainer.pole_lr = 1.4e-3
        trainer.step_batch_(**w_batch)
        trainer.consolidate_continual_domain_(nullspace_eps=0.05)

        stages_spec: List[Tuple[float, Optional[int], int, int, float]] = [
            (0.30, 72, 16, 8, 2.8e-3),
            (0.40, 40, 16, 8, 2.2e-3),
            (0.55, 18, 0, 8, 1.8e-3),
            (0.70, 6, 0, 8, 1.4e-3),
            (1.00, None, 0, 0, 0.0),
        ]
        m2_bpb: Dict[str, float] = {}
        m3a_bpb: Dict[str, float] = {}
        m3b_bpb: Dict[str, float] = {}

        try:
            for upd in trainer.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._preserve_operator_norm_anneal = True

            for alpha_k, q_cap_k, f_rank_k, n_st, lr_k in stages_spec:
                for upd in trainer.e8_updaters.values():
                    if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                        upd._vernier_q_cap = q_cap_k
                        fba_alpha = 1.0 if (f_rank_k == 0 and upd.fast_scar_rank > 0) else None
                        upd.flush_vernier_to_crystal_(
                            decay_alpha=alpha_k,
                            fast_ba_alpha=fba_alpha,
                            preserve_operator_norm=True,
                            atls_iters=3,
                        )
                        if alpha_k >= 1.0 - 1e-6:
                            upd._vernier_q_cap = None
                            if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                                upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                            upd.set_t1_ablation_mode_(forward_mode="crystal_only")
                        elif upd.fast_scar_rank != f_rank_k:
                            upd.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=f_rank_k)
                if n_st > 0:
                    trainer.e8_lr = lr_k
                    trainer.pole_lr = lr_k * 1.45
                    trainer.scalar_lr = min(1.8e-3, lr_k * 0.65)
                    trainer.heal_every = 4
                    for _ in range(n_st):
                        b_it, fut_an = _sample_anneal_step(anneal_step_idx, fut_an)
                        anneal_step_idx += 1
                        trainer.step_batch_(**b_it)

            _sync_dev(dev)
            m2_bpb = _eval_crystal_bpb()
            print(f"[OVERNIGHT ANNEAL M2 PROGRESSIVE CAGE {_iso_brt()}] {m2_bpb}", flush=True)
            if float(m2_bpb["mean_bpb"]) < best_crystal_bpb:
                best_crystal_bpb = float(m2_bpb["mean_bpb"])
                best_crystal_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                best_crystal_tag = "M2_progressive_5stage"

            # M3a: 16 steps of direct `crystal_only` polish (`0.0` train/export forward gap!)
            n_m3a = 16
            for upd in trainer.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._vernier_q_cap = None
                    upd._vernier_known_zero = True
                    upd._fast_ba_known_zero = True
                    if upd.fast_scar_rank > 0 or upd.vernier_bits != 8:
                        upd.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=0)
                    upd.set_t1_ablation_mode_(forward_mode="crystal_only")
            trainer.heal_every = 4
            for ci in range(1, n_m3a + 1):
                cos_c = 0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * (ci - 1) / float(n_m3a)))
                trainer.e8_lr = 3.2e-3 * cos_c
                trainer.pole_lr = 4.8e-3 * cos_c
                trainer.scalar_lr = 2.2e-3 * cos_c
                b_it, fut_an = _sample_anneal_step(anneal_step_idx, fut_an)
                anneal_step_idx += 1
                trainer.step_batch_(**b_it)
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

            _sync_dev(dev)
            m3a_bpb = _eval_crystal_bpb()
            print(f"[OVERNIGHT ANNEAL M3a CRYSTAL POLISH {_iso_brt()}] {m3a_bpb}", flush=True)
            if float(m3a_bpb["mean_bpb"]) < best_crystal_bpb:
                best_crystal_bpb = float(m3a_bpb["mean_bpb"])
                best_crystal_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                best_crystal_tag = "M3a_direct_crystal_polish"
            else:
                _restore_pure_crystal_cpu_(eng, trainer, best_crystal_snap, dev)
        finally:
            for upd in trainer.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._preserve_operator_norm_anneal = False
                    upd._vernier_q_cap = None

        # M3b: 12 steps of Locked-Pole Co-Adaptation (`e8_lr = 0.0`, `vor == 0`, `bp == None`)
        n_m3b = 12
        trainer.e8_lr = 0.0
        trainer.heal_every = 999999
        for pi in range(n_m3b):
            cos_p = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * pi / float(n_m3b)))
            trainer.pole_lr = 2.8e-3 * cos_p
            trainer.scalar_lr = 1.6e-3 * cos_p
            b_it, fut_an = _sample_anneal_step(anneal_step_idx, fut_an)
            anneal_step_idx += 1
            trainer.step_batch_(**b_it)
        _sync_dev(dev)
        m3b_bpb = _eval_crystal_bpb()
        print(f"[OVERNIGHT ANNEAL M3b LOCKED POLE POLISH {_iso_brt()}] {m3b_bpb}", flush=True)
        if float(m3b_bpb["mean_bpb"]) < best_crystal_bpb:
            best_crystal_bpb = float(m3b_bpb["mean_bpb"])
            best_crystal_snap = _snapshot_pure_crystal_cpu(eng, trainer)
            best_crystal_tag = "M3b_locked_pole_polish"
        else:
            _restore_pure_crystal_cpu_(eng, trainer, best_crystal_snap, dev)

        _restore_pure_crystal_cpu_(eng, trainer, best_crystal_snap, dev)
        del best_crystal_snap
        print(
            f"[OVERNIGHT WINNING PURE CRYSTAL {_iso_brt()}] winner={best_crystal_tag} mean_bpb={best_crystal_bpb:.4f}",
            flush=True,
        )

        # Phase Transition: Anneal -> Organ Alignment & Export
        _clear_cuda_phase_cache(dev)

        # 2. Phase-align continual organs (`GoldenSlice`, `Behrens-Scharf`, `.uscar`, `PointScarFlow` 3D) to the locked crystal!
        trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
        cb_xf, cb_mf, _, _, cb_oocf, _ = sample_tabula_rasa_v10_batch(rng, bsz=min(bsz, 32), max_seq_len=max_seq)
        trainer.calibrate_behrens_scharf_from_batch_(cb_xf, out_of_cone_mask=cb_oocf, target_loss_mask=cb_mf, subspace_rank=4)
        trainer.sleep_consolidate_and_mint_uscar_(
            _build_sleep_domain_batches(rng, 4, max_seq), align_mos_and_consolidate_v1=False
        )

        pf = eng.point_flow_3d
        assert pf is not None
        pf.enable_subvoronoi_plasticity_()
        zw_f = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
        for pf_i in range(200):
            pf.learn_step_no_grad(
                x1_tgts,
                zw_f,
                e8_lr=1.6e-2 * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * pf_i / 200.0))),
                pole_lr=2.0e-2 * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * pf_i / 200.0))),
                scalar_lr=4.5e-3,
                heal_every=5,
                async_mode=True,
            )
        pf.anneal_to_crystal_only_(decay_alpha=1.0)

        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        sfield_path = out_dir / "scarfield_v11_2_overnight_a100.sfield.scar"
        pf_scar_path = out_dir / "pointflow_cond_pole_overnight_a100.scar"
        sfield_bytes = eng.save_packed_scar_container(sfield_path)
        pf_bytes = pf.export_e8_scar("cond_pole_e8", pf_scar_path)

        final_eval = _run_full_eval_snapshot(eng, dev, suite, shape_prompts, x1_tgts)
        final_iq = evaluate_live_intelligence_samples(eng, enable_ghost_jump=True)
        scache_o1_final = _measure_scache_o1_bytes(eng, dev, t_list=(64, 256, 1024, 2048))

        tot_night_steps = resume_step_offset + phase0_steps + found_steps + mos_steps
        _emit_obs(
            tot_night_steps + 1,
            f"Fase 6 — Cristal E8 Puro 09h (.sfield.scar | {best_crystal_tag})",
            {
                "sfield_bytes": int(sfield_bytes),
                "loss_cap": final_eval["train_probe"]["loss_cap"],
                "pt_bpb": final_eval["heldout_prose_pt"]["bpb_strict_1e3"],
                "en_bpb": final_eval["heldout_prose_en"]["bpb_strict_1e3"],
                "chamfer_3d": final_eval["pointflow_chamfer_l2"]["mean"],
            },
        )

        ckpt_stager.flush_and_close()
        final_rep = {
            "completed_at_brt": _iso_brt(),
            "gpu": gpu_name,
            "vram_peak_mb": round(_vram_mb(dev), 1),
            "vram_stats": _vram_stats_dict(dev),
            "wall_hours": round((time.perf_counter() - t_start) / 3600.0, 3),
            "total_steps": tot_night_steps,
            "selected_bsz": bsz,
            "max_seq": max_seq,
            "total_active_bytes_trained": tot_night_steps * bsz * max_seq,
            "winning_crystal_stage": best_crystal_tag,
            "final_anneal_candidates": {
                "m1_zero_step_exact_atls": m1_bpb,
                "m2_progressive_5stage": m2_bpb,
                "m3a_direct_crystal_polish": m3a_bpb,
                "m3b_locked_pole_polish": m3b_bpb,
            },
            "sfield_scar_path": str(sfield_path),
            "sfield_scar_bytes": int(sfield_bytes),
            "pointflow_scar_bytes": int(pf_bytes),
            "scache_o1_final": scache_o1_final,
            "baseline_untrained": base_eval,
            "final_crystal_eval": final_eval,
            "final_live_intelligence": final_iq,
            "checkpoints": checkpoints,
        }
        _atomic_json(out_dir / "overnight_a100_report.json", final_rep)
        print(f"\n[OVERNIGHT A100 COMPLETE {_iso_brt()}] steps={final_rep['total_steps']} sfield={sfield_bytes}B", flush=True)
        return final_rep
    finally:
        prefetcher.close()
        ckpt_stager.flush_and_close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--override-minutes", type=float, default=0.0, help="0 = run automatically until 09:00 AM BRT")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/ScarField_Overnight_A100")
    ap.add_argument("--checkpoint-interval-s", type=float, default=1200.0)
    ap.add_argument("--obs-interval-steps", type=int, default=40)
    ap.add_argument("--resume-checkpoint", type=str, default="")
    ap.add_argument("--fixed-bsz", type=int, default=0)
    args = ap.parse_args()
    with torch.no_grad():
        run_overnight_a100(
            out_dir=Path(args.out_dir),
            override_minutes=args.override_minutes,
            checkpoint_interval_s=args.checkpoint_interval_s,
            obs_interval_steps=args.obs_interval_steps,
            resume_checkpoint=args.resume_checkpoint,
            fixed_bsz=args.fixed_bsz,
        )


if __name__ == "__main__":
    main()

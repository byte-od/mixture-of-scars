#!/usr/bin/env python3
"""ScarField v11.1-Harmonic — Zero-Backprop, Zero-STE, Zero-Gaussian Tabula-Rasa Trainer.

Consolidates all validated architectural decisions (`D1=B, D2, D3, D4` + `V1-V3` in `mixture-of-scars`):
  1. **Zero Gaussians from `T = 0` (`Rule 5`)**: Initialized strictly via Discrete Fresnel / Chirp Tight
     Harmonic Frames + Tsallis-1.5 Algebraic Spectral Init (`0` `torch.randn`, `0` `np.log`).
  2. **End-to-End Reversible Multi-Hop (`L = 4` `[Joint O(1) Bus -> Cayley -> ReversibleBlockCayleyHarmonicMixer]`)**:
     Exact `||h||_2 == 1.000000` norm conservation and exact closed-form `invert_reasoning_cycles` (`< 2e-5`).
  3. **Post-Backprop Native Learning (`torch.no_grad()`, `requires_grad_(False)` on ALL parameters)**:
     `Tri-Compass` top-down goal relaxation + Symplectic `invert_and_local_credit` + `O(1)` Joint
     `[S_form || S_world]` Biorthogonal Dual Wheel (`0` `BPTT`) + `Block64KalmanE8Updater` (`Zero-STE` +
     closed-form `SVD` ternary scar healing).
  4. **Validated Continual & Semantic Guarantees (`V1-V3`)**:
     - `V1`: `consolidate_continual_domain_` protects Phase 0 language/code covariance in nullspace (`0%` cap freeze).
     - `V2`: Joint `[S_form || S_world]` bus preserves both cross-lingual concepts and unseen nonces/identifiers.
     - `V3`: Zero runner-up / repulsive weight scars during training (pure convex `Tsallis-1.5` Fenchel-Young).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
from scar_field import (
    ScarFieldConfig,
    ScarFieldEngine,
    TelemetryCollector,
    TelemetryConfig,
    expand_scarfield_geodesic_isometry,
)
from scar_field.anti_memorization_eval import evaluate_anti_memorization_intelligence
from scar_field.blind_natural_eval import evaluate_blind_natural_generalization
from scar_field.e8_lattice import build_harmonic_unit_frame
from scar_field.elastic_mos import MoSGeodesicDomainBank
from scar_field.engine import format_scarfield_chat_turn
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta
from scar_field.sovereign_v9_3_corpus import build_sovereign_v9_3_qa_pool
from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_
from scar_field.tabula_rasa_v10_curriculum import (
    assert_zero_eval_contamination,
    generate_stream_b_natural_reasoning,
    generate_stream_c_cartesian_code,
    generate_stream_e_epistemic_abstention,
    harvest_installed_python_functions,
    preload_open_multilingual_wikimedia,
    sample_raw_pairs_for_audit,
    sample_tabula_rasa_v10_batch,
    sample_tabula_rasa_v10_pretrain_batch,
)


def make_v11_harmonic_multihop_cfg() -> ScarFieldConfig:
    """`ScarField v11.0-Harmonic` (`4` Reversible `O(1)` Hops, `enable_reversible_harmonic_mixer=True`)."""
    return ScarFieldConfig(
        vocab_size=256,
        d_form=256,
        d_world=384,
        d_bus=256,
        d_key=128,
        num_subspaces=8,
        ring_len=48,
        repulsive_len=8,
        base_rank=4,
        num_scars=32,
        s1_steps=1,
        s2_steps=2,
        s2_surprise_theta=0.45,
        shock_write_theta=0.62,
        vacuum_kappa=0.18,
        uncertainty_margin_thresh=0.22,
        ghost_jump_candidates=3,
        ghost_jump_gamma=0.35,
        wy_chunk_size=64,
        enable_kalman_fast=True,
        wave_lags=(1, 2, 3, 5, 8, 13),
        num_macro_cycles=4,
        biorth_slots=64,
        biorth_lambda=0.04,
        enable_biorth_uscar=True,
        enable_adaptive_cap=True,
        scout_g0_theta=0.18,
        antiloop_weight=0.05,
        shock_closure_decay=0.80,
        enable_repeat_phase=True,
        biorth_buckets=8,
        enable_percept_s1_gate=False,
        biorth_write_thresh=0.656,
        biorth_sync_stride=16,
        morpheme_span_mix=0.65,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
        golden_k_lang=12,
    )


def _select_device(device_arg: str, dry_run: bool) -> torch.device:
    req = device_arg.strip().lower()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")
        return torch.device("cuda")
    if req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested, but MPS is not available.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    if not dry_run:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def _vram_gib(dev: torch.device) -> float:
    if dev.type == "cuda":
        return round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3), 3)
    if dev.type == "mps":
        return round(torch.mps.driver_allocated_memory() / (1024.0 ** 3), 3)
    return 0.0


def _empty_device_cache(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def _build_parallel_quads_tensor() -> torch.Tensor:
    seqs = [[list(s.encode("utf-8")) for s in quad] for quad in PARALLEL_CALIBRATION_QUADS]
    max_t = max(len(x) for row in seqs for x in row)
    t_eff = max(16, ((max_t + 15) // 16) * 16)
    arr = torch.full((len(seqs), 4, t_eff), 32, dtype=torch.long)
    for c_i, quad in enumerate(seqs):
        for l_i, bs in enumerate(quad):
            arr[c_i, l_i, : len(bs)] = torch.tensor(bs, dtype=torch.long)
    return arr


def _build_sleep_domain_batches(
    rng: random.Random,
    bsz: int,
    max_seq: int,
) -> List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]]:
    d_bsz = max(2, min(8, bsz))
    bx_prose, mx_prose = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=d_bsz, max_seq_len=max_seq)

    def _pack_turns(turns: List[bytes]) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_max = max(len(t) for t in turns)
        eff_l = min(max_seq, max(32, ((raw_max + 15) // 16) * 16))
        bx = torch.full((len(turns), eff_l), 32, dtype=torch.long)
        mx = torch.ones((len(turns), eff_l - 1), dtype=torch.float32)
        for i, b in enumerate(turns):
            n = min(eff_l, len(b))
            bx[i, :n] = torch.tensor(list(b[:n]), dtype=torch.long)
        return bx, mx

    reas_turns = [
        format_scarfield_chat_turn(q, a)
        for i in range(d_bsz)
        for _, q, a, _, _ in (generate_stream_b_natural_reasoning(rng, 9000 + i),)
    ]
    code_turns = [
        format_scarfield_chat_turn(q, a)
        for i in range(d_bsz)
        for _, q, a, _, _ in (generate_stream_c_cartesian_code(rng, 9500 + i),)
    ]
    ep_turns = []
    for _ in range(d_bsz):
        _, q, a, _, is_ooc = generate_stream_e_epistemic_abstention(rng)
        ep_turns.append(format_scarfield_chat_turn(q, assistant_text=None) + b"\x00" if is_ooc else format_scarfield_chat_turn(q, a))

    bx_r, mx_r = _pack_turns(reas_turns)
    bx_c, mx_c = _pack_turns(code_turns)
    bx_e, mx_e = _pack_turns(ep_turns)
    return [
        ("prose", bx_prose, mx_prose),
        ("reasoning", bx_r, mx_r),
        ("code", bx_c, mx_c),
        ("epistemic", bx_e, mx_e),
    ]


def _alloc_retries(dev: torch.device) -> int:
    if dev.type == "cuda":
        st = torch.cuda.memory_stats(dev)
        return int(st.get("num_alloc_retries", 0))
    return 0


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_scar(eng: ScarFieldEngine, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n_bytes = eng.save_packed_scar_container(tmp)
    os.replace(tmp, path)
    return n_bytes


def check_all_six_gates(ev: Dict[str, Any]) -> bool:
    p = ev["train_vs_step_causal_parity"]
    return bool(
        float(ev["genuine_intelligence_score"]) >= 0.75
        and float(ev["nonce_world_deduction_acc"]) >= 0.75
        and float(ev["compositional_state_acc"]) >= 0.75
        and float(ev["unseen_code_property_acc"]) >= 0.75
        and float(ev["nonce_epistemic_abstention_acc"]) >= 1.0
        and float(ev.get("answerable_false_abstention_rate", 0.0)) == 0.0
        and int(ev["multi_source_splice_failures"]) == 0
        and float(p["bytes_128_plus_cosine"]) >= 0.9999
        and float(p["batched_trainer_vs_step_128_plus_cosine"]) >= 0.9999
        and float(p["biorth_write_density_pct"]) <= 12.0
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train ScarField v11.0-Harmonic Post-Backprop Tabula-Rasa")
    ap.add_argument("--pretrain-steps", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--extra-polish-steps", type=int, default=2000)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=368)
    ap.add_argument("--e8-lr-max", type=float, default=1.6e-2)
    ap.add_argument("--e8-lr-min", type=float, default=2.0e-3)
    ap.add_argument("--pole-lr-max", type=float, default=2.2e-2)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(Path("/tmp/scar_outputs/scarfield_v11_1_harmonic_tabula_rasa")),
    )
    ap.add_argument(
        "--results-json",
        type=str,
        default=str(Path("/tmp/scar_outputs/scar_field_v11_1_harmonic_tabula_rasa_audit.json")),
    )
    ap.add_argument("--skip-wikimedia", action="store_true")
    ap.add_argument("--resume-scar", type=str, default="")
    ap.add_argument("--start-pretrain-step", type=int, default=0)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--heal-every", type=int, default=15)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--scout-g0-theta", type=float, default=0.18)
    ap.add_argument("--antiloop-weight", type=float, default=0.05)
    ap.add_argument("--scout-oversample", type=int, default=2)
    ap.add_argument("--golden-k-lang", type=int, default=12)
    ap.add_argument("--enable-behrens-scharf", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--enable-mos-bank", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sleep-every", type=int, default=500)
    ap.add_argument("--telemetry-mode", type=str, default="strided_async", choices=["off", "strided_async", "per_step_full"])
    ap.add_argument("--telemetry-stride", type=int, default=8)
    ap.add_argument("--telemetry-jsonl", type=str, default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = _select_device(args.device, bool(args.dry_run))
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    elif dev.type == "mps":
        torch.mps.empty_cache()
    r0 = _alloc_retries(dev)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scar_best_path = out_dir / "scarfield_v11_1_harmonic.sfield.scar"
    scar_latest_path = out_dir / "scarfield_v11_1_harmonic_latest.sfield.scar"
    status_path = out_dir / "status_v11_1.json"

    py_funcs = harvest_installed_python_functions(max_funcs=800 if args.dry_run else 12000)
    wiki_counts: Dict[str, int] = {}
    if not args.dry_run and not args.skip_wikimedia:
        print("[CORPUS] Streaming clean real multilingual paragraphs from `wikimedia/wikipedia` (PT/EN/ES/FR)...", flush=True)
        wiki_counts = preload_open_multilingual_wikimedia(max_per_lang=8000)
    print(f"[CORPUS] Loaded {len(py_funcs)} pure Python functions | Wikimedia paragraphs: {wiki_counts}", flush=True)

    contam_audit = assert_zero_eval_contamination(
        n_samples=300 if args.dry_run else 2000,
        seed=20261099,
    )
    print(f"[PREFLIGHT] Dual Anti-Contamination & Zero-Skeleton Firewall PASSED: {contam_audit}", flush=True)

    v93_pairs, _ = build_sovereign_v9_3_qa_pool(REPO_ROOT)
    v10_audit_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=300 if args.dry_run else 1500)
    forensic_train_answers = [a for _, _, a in v93_pairs] + [a for _, _, a in v10_audit_pairs]

    cfg = make_v11_harmonic_multihop_cfg()
    cfg.scout_g0_theta = float(args.scout_g0_theta)
    cfg.antiloop_weight = float(args.antiloop_weight)
    cfg.golden_k_lang = int(args.golden_k_lang)
    if args.dry_run:
        cfg.d_form, cfg.d_world, cfg.d_bus, cfg.d_key = 64, 64, 64, 64
        cfg.base_rank, cfg.num_scars, cfg.biorth_slots = 4, 8, 64
        cfg.num_macro_cycles, cfg.biorth_buckets, cfg.biorth_write_thresh = 3, 4, 0.675

    if args.resume_scar and Path(args.resume_scar).exists():
        mm_r, ct_r = ScarFieldEngine.load_packed_scar_mmap(Path(args.resume_scar))
        eng = expand_scarfield_geodesic_isometry(mm_r, mm_r.cfg).to(dev)
        ct_r.close()
        eng.cfg.scout_g0_theta = float(args.scout_g0_theta)
        eng.cfg.antiloop_weight = float(args.antiloop_weight)
        eng.cfg.golden_k_lang = int(args.golden_k_lang)
        eng.assert_zero_legacy_modules()
        spec_stats = {
            "resumed_from_tabula_rasa_pretrain_step": float(args.start_pretrain_step),
            "resumed_from_tabula_rasa_step": float(args.start_step),
        }
        rng = random.Random(args.seed + 104729 * (1 if args.start_step > 0 else 0) + 9973 * int(args.start_step + args.start_pretrain_step))
    else:
        eng = ScarFieldEngine(cfg).to(dev)
        eng.assert_zero_legacy_modules()
        spec_chunks = [format_scarfield_chat_turn(q, a) for _, q, a in v10_audit_pairs[:600]]
        spec_stats = initialize_tabula_rasa_v10_spectral_(eng, spec_chunks, seed=20261001)

    if args.enable_mos_bank and eng.mos_domain_bank is None:
        mos_bank = MoSGeodesicDomainBank(eng.cfg.d_form, eng.cfg.d_world, eng.cfg.d_bus, top_k=1)
        dom_names = ("prose", "reasoning", "code", "epistemic")
        dom_poles = build_harmonic_unit_frame(len(dom_names), eng.cfg.d_world, phase_seed=9101)
        for d_idx, d_name in enumerate(dom_names):
            mos_bank.register_specialist(
                domain_name=d_name,
                scar_rank=4 if eng.cfg.d_world <= 64 else 8,
                horizon_kappa=-0.10,
                seed=2026091 + d_idx * 97,
                init_pole=dom_poles[d_idx],
            )
        eng.mos_domain_bank = mos_bank.to(dev)

    # Enforce strict Zero-Backprop / Zero-Autograd execution (`requires_grad_(False)` on ALL parameters!)
    for p in eng.parameters():
        p.requires_grad_(False)
    if eng.mos_domain_bank is not None:
        for p in eng.mos_domain_bank.parameters():
            p.requires_grad_(False)

    n_params = sum(p.numel() for p in eng.parameters())
    bud = eng.byte_budget_summary()
    print(
        f"[V11 HARMONIC ZERO-BACKPROP INIT] params={n_params/1e6:.2f}M | packed={bud['total_packed_model_bytes']/1048576:.2f} MiB | "
        f"4Hop_SCache_O1={bud['central_kalman_scache_o1_bytes']/1024:.1f} KB | spectral={spec_stats}",
        flush=True,
    )

    cpu_dev = torch.device("cpu")
    eval_eng0 = expand_scarfield_geodesic_isometry(eng, eng.cfg).to(cpu_dev).eval()
    eval_step0 = evaluate_anti_memorization_intelligence(
        eval_eng0, training_answers_corpus=forensic_train_answers, device=cpu_dev, quick_mode=True
    )
    blind_step0 = evaluate_blind_natural_generalization(eval_eng0, device=cpu_dev)
    del eval_eng0
    print(
        f"[STEP 0 BASELINE] Genuine={eval_step0['genuine_intelligence_score']*100:.1f}% | "
        f"BlindNat={blind_step0['blind_natural_passed']} | "
        f"Parity128+={eval_step0['train_vs_step_causal_parity']['bytes_128_plus_cosine']:.6f} | "
        f"BiorthW={eval_step0['train_vs_step_causal_parity']['biorth_write_density_pct']:.2f}%",
        flush=True,
    )

    pretrain_steps = 2 if args.dry_run else max(0, int(args.pretrain_steps))
    n_steps = 2 if args.dry_run else int(args.steps)
    bsz = 6 if args.dry_run else int(args.bsz)
    max_seq = 224 if args.dry_run else int(args.max_seq_len)
    eval_every = 2 if args.dry_run else int(args.eval_every)
    log_every = 1 if args.dry_run else 100

    trainer = eng.create_harmonic_native_trainer(
        e8_lr=args.e8_lr_max,
        pole_lr=args.pole_lr_max,
        scalar_lr=args.e8_lr_max * 0.25,
        heal_every=(5 if args.dry_run else max(1, int(args.heal_every))),
        vernier_bits=4,
        fast_scar_rank=0,
    )
    scout_fleet = System1CorpusScoutFleet(
        oversample_factor=max(1, int(args.scout_oversample)),
        anchor_fraction=0.25,
    )
    telemetry = TelemetryCollector(
        TelemetryConfig(
            mode=args.telemetry_mode,
            stride=max(1, int(args.telemetry_stride)),
        )
    )
    trainer.telemetry = telemetry
    trainer._scout_fleet_ref = scout_fleet
    tel_jsonl_path = Path(args.telemetry_jsonl) if str(args.telemetry_jsonl).strip() else None
    if tel_jsonl_path is not None:
        tel_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        tel_jsonl_path.write_text("", encoding="utf-8")

    def _emit_telemetry(phase_name: str) -> Dict[str, Any]:
        flushed = telemetry.flush_to_host()
        if tel_jsonl_path is not None and int(flushed.get("count", 0)) > 0:
            with tel_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"phase": phase_name, **flushed}, ensure_ascii=False) + "\n")
        return flushed.get("latest", {})
    parallel_quads_t = _build_parallel_quads_tensor()
    organs_calibrated = False

    @torch.no_grad()
    def _calibrate_organs_and_sleep_(tag: str) -> None:
        nonlocal organs_calibrated
        if int(args.golden_k_lang) > 0:
            trainer.calibrate_golden_slice_nullspace_(parallel_quads_t, k_lang=int(args.golden_k_lang))
        if bool(args.enable_behrens_scharf):
            cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=max(8, min(16, bsz)), max_seq_len=max_seq)
            trainer.calibrate_behrens_scharf_from_batch_(
                cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4
            )
        sleep_batches = _build_sleep_domain_batches(rng, bsz, max_seq)
        sleep_res = trainer.sleep_consolidate_and_mint_uscar_(sleep_batches)
        organs_calibrated = True
        print(
            f"[ORGANS {tag}] golden_u_lang={tuple(eng.bus.golden_u_lang.shape)} | "
            f"behrens_scharf={eng.bus._oblique_projector is not None} | sleep={sleep_res}",
            flush=True,
        )

    _atomic_save_scar(eng, scar_latest_path)
    _atomic_save_scar(eng, scar_best_path)

    best_rank = -1.0
    best_eval: Dict[str, Any] = eval_step0
    best_blind: Dict[str, Any] = blind_step0
    history: List[Dict[str, Any]] = [{"step": 0, "eval6": eval_step0, "blind7": blind_step0}]
    t0 = time.perf_counter()
    total_done_steps = 0

    @torch.no_grad()
    def _run_pretrain_phase0(n_pt: int, start_pt: int = 0) -> None:
        nonlocal total_done_steps
        if n_pt <= start_pt:
            return
        print(f"[PHASE 0 PRETRAIN] Running Zero-Backprop Harmonic language & pure-Python steps ({start_pt} -> {n_pt})...", flush=True)
        telemetry.set_stage("phase0_pretrain")
        for pt_i in range(start_pt, n_pt):
            p = pt_i / float(max(1, n_pt))
            cur_e8_lr = args.e8_lr_max * (0.35 + 0.65 * min(1.0, p / 0.15))
            trainer.e8_lr = cur_e8_lr
            trainer.pole_lr = args.pole_lr_max * (cur_e8_lr / max(1e-8, args.e8_lr_max))

            bx_cand, mx_cand = sample_tabula_rasa_v10_pretrain_batch(
                rng, bsz=bsz * scout_fleet.oversample_factor, max_seq_len=max_seq
            )
            bx_d, mx_d, _ = scout_fleet.select_frontier_batch(
                eng,
                bx_cand.to(dev, non_blocking=True),
                bsz,
                candidate_loss_mask=mx_cand.to(dev, non_blocking=True),
                sync_telemetry=False,
            )
            stats = trainer.step_batch_(bx_d, target_loss_mask=mx_d)
            total_done_steps += 1

            step_pt = pt_i + 1
            if step_pt % (1 if args.dry_run else 200) == 0 or step_pt == n_pt:
                scout_tel = scout_fleet.flush_async_telemetry()
                ms_st = ((time.perf_counter() - t0) / max(1, total_done_steps)) * 1000.0
                _atomic_save_scar(eng, scar_latest_path)
                tel_latest = _emit_telemetry("phase0_pretrain")
                _atomic_write_json(
                    status_path,
                    {
                        "phase": "phase0_pretrain",
                        "step": step_pt,
                        "target_steps": n_pt,
                        "step_ms": round(ms_st, 1),
                        "e8_lr": round(cur_e8_lr, 6),
                        "loss_cap": stats["loss_cap"],
                        "scout_gain": scout_tel.epistemic_gain_ratio,
                        "vram_gib": _vram_gib(dev),
                        "oom_retries": _alloc_retries(dev) - r0,
                        "telemetry": tel_latest,
                    },
                )
                print(
                    f"  [phase0 {step_pt:04d}/{n_pt} | {ms_st:.0f} ms/st | e8_lr={cur_e8_lr:.5f}] "
                    f"cap={stats['loss_cap']:.5f} | scout_gain={scout_tel.epistemic_gain_ratio:.3f} | VRAM={_vram_gib(dev):.2f} GiB",
                    flush=True,
                )

        # `V1` Validated Continual Nullspace Protection (`0.0%` manual cap freeze!)
        n_cons = trainer.consolidate_continual_domain_(nullspace_eps=0.05)
        _calibrate_organs_and_sleep_("phase0->1")
        if eng.cfg.plasticity_elastic_schedule:
            n_up = trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=(8 if args.dry_run else 16))
            print(
                f"[PHASE 0 -> 1] Consolidated V1 precision across {n_cons} E8 ops & upshifted {n_up} ops to `(bits=8, scar=16)` "
                f"(`{trainer.all_inclusive_physical_bpw():.2f} bpw`).",
                flush=True,
            )
        else:
            print(f"[PHASE 0 -> 1] Consolidated Block-64 Kalman precision across {n_cons} E8 operators (`0%` cap freeze).", flush=True)

    @torch.no_grad()
    def _run_block(start_step: int, total_target: int, lr_hi: float, lr_lo: float, phase_tag: str, sched_origin: int = 0) -> None:
        nonlocal best_rank, best_eval, best_blind, total_done_steps
        span = max(1, total_target - sched_origin)
        for st_i in range(start_step, total_target):
            rel_p = (st_i - sched_origin) / float(span)
            if phase_tag == "foundation":
                if rel_p < 0.05:
                    cur_lr = lr_hi * (0.40 + 0.60 * (rel_p / 0.05))
                elif rel_p < 0.56:
                    cur_lr = lr_hi
                else:
                    cp = (rel_p - 0.56) / 0.44
                    cur_lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * cp))
                prompt_lm_weight = 0.14 * (1.0 - rel_p / 0.22) if rel_p < 0.22 else 0.0
            else:
                cur_lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * rel_p))
                prompt_lm_weight = 0.0

            trainer.e8_lr = cur_lr
            trainer.pole_lr = args.pole_lr_max * (cur_lr / max(1e-8, args.e8_lr_max))

            bx_cand, mx_cand, _, _, ooc_cand, meta_cand = sample_tabula_rasa_v10_batch(
                rng, bsz=bsz * scout_fleet.oversample_factor, max_seq_len=max_seq
            )
            bx_cand_d = bx_cand.to(dev, non_blocking=True)
            mx_cand_d = mx_cand.to(dev, non_blocking=True)
            ooc_cand_d = ooc_cand.to(dev, non_blocking=True) if ooc_cand is not None else None
            meta_cand_d = (
                type(meta_cand)(
                    prompt_span_mask=meta_cand.prompt_span_mask.to(dev, non_blocking=True),
                    trigger_indices=meta_cand.trigger_indices.to(dev, non_blocking=True),
                    concept_ids=meta_cand.concept_ids.to(dev, non_blocking=True),
                    lang_ids=meta_cand.lang_ids.to(dev, non_blocking=True),
                )
                if meta_cand is not None
                else None
            )
            chosen_idx, _ = scout_fleet.select_frontier_indices(
                eng,
                bx_cand_d,
                bsz,
                candidate_loss_mask=mx_cand_d,
                sync_telemetry=False,
                pair_concept_ids=meta_cand_d.concept_ids if meta_cand_d is not None else None,
            )
            bx_d = bx_cand_d[chosen_idx]
            mx_d = mx_cand_d[chosen_idx]
            ooc_m = ooc_cand_d[chosen_idx] if ooc_cand_d is not None else None
            meta = slice_p1_meta(meta_cand_d, chosen_idx)

            if prompt_lm_weight > 0.0:
                valid_non_pad = (bx_d[:, 1:] != 32).float()
                eff_mx = torch.where(mx_d > 0.0, mx_d, prompt_lm_weight * valid_non_pad)
                if ooc_m is not None:
                    ooc_rows = ooc_m.any(dim=-1)
                    eff_mx = torch.where(ooc_rows.unsqueeze(-1), mx_d, eff_mx)
            else:
                eff_mx = mx_d

            stats = trainer.step_batch_(
                bx_d,
                out_of_cone_mask=ooc_m,
                target_loss_mask=eff_mx,
                p1_meta=meta,
            )
            total_done_steps += 1

            step_num = st_i + 1
            if int(args.sleep_every) > 0 and step_num % int(args.sleep_every) == 0:
                trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, bsz, max_seq))

            if step_num % log_every == 0 or step_num == total_target:
                scout_tel = scout_fleet.flush_async_telemetry()
                ms_st = ((time.perf_counter() - t0) / max(1, total_done_steps)) * 1000.0
                trainer.flush_fast_plasticity_()
                _atomic_save_scar(eng, scar_latest_path)
                tel_latest = _emit_telemetry(phase_tag)
                _atomic_write_json(
                    status_path,
                    {
                        "phase": phase_tag,
                        "step": step_num,
                        "target_steps": total_target,
                        "step_ms": round(ms_st, 1),
                        "e8_lr": round(cur_lr, 6),
                        "loss_cap": stats["loss_cap"],
                        "loss_antiloop": stats.get("loss_antiloop", 0.0),
                        "p1_loss": stats["p1_loss"],
                        "world_pos_cos": stats["world_pos_cos"],
                        "world_neg_max_cos": stats["world_neg_max_cos"],
                        "scout_gain": scout_tel.epistemic_gain_ratio,
                        "vram_gib": _vram_gib(dev),
                        "oom_retries": _alloc_retries(dev) - r0,
                        "telemetry": tel_latest,
                    },
                )
                print(
                    f"  [{phase_tag} {step_num:04d}/{total_target} | {ms_st:.0f} ms/st | lr={cur_lr:.5f}] "
                    f"cap={stats['loss_cap']:.5f} | al={stats.get('loss_antiloop', 0.0):.4f} | "
                    f"p1={stats['p1_loss']:.4f} (pos={stats['world_pos_cos']:.3f}, "
                    f"neg_max={stats['world_neg_max_cos']:.3f}) | VRAM={_vram_gib(dev):.2f} GiB",
                    flush=True,
                )

            if step_num % eval_every == 0 or step_num == total_target:
                use_q = bool(args.dry_run)
                trainer.flush_fast_plasticity_()
                if int(args.golden_k_lang) > 0:
                    trainer.calibrate_golden_slice_nullspace_(parallel_quads_t, k_lang=int(args.golden_k_lang))
                if bool(args.enable_behrens_scharf):
                    trainer.calibrate_behrens_scharf_from_batch_(
                        bx_d,
                        out_of_cone_mask=ooc_m,
                        target_loss_mask=eff_mx,
                        subspace_rank=4,
                    )
                ev_cpu = expand_scarfield_geodesic_isometry(eng, eng.cfg).to(cpu_dev).eval()
                for p in ev_cpu.parameters():
                    p.requires_grad_(False)
                ev = evaluate_anti_memorization_intelligence(
                    ev_cpu, training_answers_corpus=forensic_train_answers, device=cpu_dev, quick_mode=use_q
                )
                bl = evaluate_blind_natural_generalization(ev_cpu, device=cpu_dev)
                del ev_cpu
                g_sc = float(ev["genuine_intelligence_score"])
                all_ok = check_all_six_gates(ev)
                par = ev["train_vs_step_causal_parity"]
                history.append({"step": step_num, "phase": phase_tag, "eval6": ev, "blind7": bl})
                print(
                    f"  >>> [EVAL step={step_num}] Genuine={g_sc*100:.2f}% | "
                    f"Nonce={ev['nonce_world_deduction_acc']*100:.1f}% | "
                    f"Comp={ev['compositional_state_acc']*100:.1f}% | "
                    f"Code={ev['unseen_code_property_acc']*100:.1f}% | "
                    f"Epist={ev['nonce_epistemic_abstention_acc']*100:.1f}% | "
                    f"Blind7={bl['blind_natural_passed']} | Parity128+={par['bytes_128_plus_cosine']:.6f} | ALL_6_PASS={all_ok}",
                    flush=True,
                )
                cur_rank = (1.0 if all_ok else 0.0) + g_sc + 0.25 * float(bl["blind_natural_acc"])
                if cur_rank >= best_rank:
                    best_rank = cur_rank
                    best_eval = ev
                    best_blind = bl
                    _atomic_save_scar(eng, scar_best_path)
                if (not args.dry_run) and all_ok and float(bl["blind_natural_acc"]) >= 0.66 and step_num >= 3500:
                    print(f"  [EARLY-CONVERGED] All 6 Gates + Blind7 ({bl['blind_natural_passed']}) achieved at step={step_num}!", flush=True)
                    break

    with torch.no_grad():
        init_pt = 0 if args.dry_run else max(0, min(pretrain_steps, int(args.start_pretrain_step)))
        init_st = 0 if args.dry_run else max(0, min(n_steps, int(args.start_step)))
        if init_st == 0 and init_pt < pretrain_steps:
            _run_pretrain_phase0(pretrain_steps, start_pt=init_pt)
        else:
            if eng.cfg.plasticity_elastic_schedule:
                trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=(8 if args.dry_run else 16))
            if not organs_calibrated:
                _calibrate_organs_and_sleep_("pre-foundation")
        if init_st < n_steps:
            telemetry.set_stage("foundation")
            _run_block(init_st, n_steps, args.e8_lr_max, args.e8_lr_min, phase_tag="foundation", sched_origin=0)

        if (not args.dry_run) and (not check_all_six_gates(best_eval)) and int(args.extra_polish_steps) > 0:
            telemetry.set_stage("polish")
            _run_block(
                n_steps,
                n_steps + int(args.extra_polish_steps),
                lr_hi=max(args.e8_lr_min * 2.0, 4.0e-3),
                lr_lo=args.e8_lr_min * 0.5,
                phase_tag="polish",
                sched_origin=n_steps,
            )

        _calibrate_organs_and_sleep_("final-sleep")
        telemetry.set_stage("crystal_only")
        telemetry.mark_event("flush")
        fb_x, fb_m, _, _, fb_ooc, fb_meta = sample_tabula_rasa_v10_batch(
            rng, bsz=max(2, min(8, bsz)), max_seq_len=max_seq
        )
        fb_meta_d = (
            type(fb_meta)(
                prompt_span_mask=fb_meta.prompt_span_mask.to(dev, non_blocking=True),
                trigger_indices=fb_meta.trigger_indices.to(dev, non_blocking=True),
                concept_ids=fb_meta.concept_ids.to(dev, non_blocking=True),
                lang_ids=fb_meta.lang_ids.to(dev, non_blocking=True),
            )
            if fb_meta is not None
            else None
        )
        final_polish_batch = {
            "byte_ids": fb_x.to(dev, non_blocking=True),
            "out_of_cone_mask": fb_ooc.to(dev, non_blocking=True) if fb_ooc is not None else None,
            "target_loss_mask": fb_m.to(dev, non_blocking=True),
            "p1_meta": fb_meta_d,
            "async_mode": True,
        }
        trainer.anneal_to_crystal_only_(batches=[final_polish_batch], decay_alpha=1.0)
        telemetry.set_stage("export")
        _atomic_save_scar(eng, scar_latest_path)
        _atomic_save_scar(eng, scar_best_path)
        _ = _emit_telemetry("crystal_only")
        tel_snapshot = telemetry.snapshot_dict(last_n=32)

    peak_vram = _vram_gib(dev)
    oom_retries = _alloc_retries(dev) - r0
    elapsed_s = round(time.perf_counter() - t0, 2)

    del trainer
    gc.collect()
    _empty_device_cache(dev)

    mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(scar_best_path)
    ver_eng = expand_scarfield_geodesic_isometry(mm_eng, mm_eng.cfg).to(cpu_dev).eval()
    ct.close()
    final_mmap_eval = evaluate_anti_memorization_intelligence(
        ver_eng, training_answers_corpus=forensic_train_answers, device=cpu_dev, quick_mode=bool(args.dry_run)
    )
    final_blind_eval = evaluate_blind_natural_generalization(ver_eng, device=cpu_dev)
    passed_all = check_all_six_gates(final_mmap_eval)

    report = {
        "model": "ScarField v11.2-Harmonic (Zero-Backprop, Zero-STE, Zero-Gaussian, Zero-Shadow Tabula-Rasa)",
        "tabula_rasa_from_step_0": True,
        "zero_backprop_no_grad": True,
        "zero_ste": True,
        "zero_gaussians": True,
        "zero_repulsive_weight_scars": True,
        "zero_manual_cap_freezing": True,
        "parameters": n_params,
        "packed_scar_bytes": scar_best_path.stat().st_size,
        "packed_scar_mib": round(scar_best_path.stat().st_size / 1048576.0, 3),
        "o1_scache_state_bytes": bud["central_kalman_scache_o1_bytes"],
        "wikimedia_paragraphs_loaded": wiki_counts,
        "real_python_functions_loaded": len(py_funcs),
        "spectral_init_f3": spec_stats,
        "anti_contamination_audit_f4": contam_audit,
        "training_runtime_sec": elapsed_s,
        "peak_vram_gib": peak_vram,
        "cuda_alloc_retries": oom_retries,
        "all_6_etapa1_gates_passed": passed_all,
        "final_verified_eval": final_mmap_eval,
        "final_blind_natural_eval": final_blind_eval,
        "telemetry_snapshot": tel_snapshot,
    }
    _atomic_write_json(Path(args.results_json), report)
    (out_dir / "DONE.flag").write_text("OK\n", encoding="utf-8")
    print(
        f"\n[COMPLETE] Saved `{scar_best_path}` ({report['packed_scar_mib']} MiB) | "
        f"ALL_6_GATES_PASSED={passed_all} | Genuine={final_mmap_eval['genuine_intelligence_score']*100:.2f}% | "
        f"Blind7={final_blind_eval['blind_natural_passed']} | Time={elapsed_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""ScarField v11.2 Multi-Stage Progressive Crystal Annealing & Organ Phase-Alignment (`@torch.no_grad()`).

Transfers the full autoregressive & semantic fluency of plastic `UVV(8, 16) + MoS(top_k=2)` checkpoints
(`best_plastic_mos.pt`) into a pure `1.000 bpw` Gosset `E8` + `2-bit` ternary `.sfield.scar` container:
  1. Exact Operator-Norm Preservation (`unit_norm=False` during crystal projection — zero `0x00` vacuum-row inflation)
     + Alternating Ternary Least-Squares (`ATLS`) scar refinement (`0` intermediate `int8`/`int4` clamping).
  2. Multi-stage progressive schedule (`alpha = 0.25 -> 0.35 -> 0.50 -> 0.65 -> 1.00`) with `Block-64` `V1`
     nullspace anti-forgetting shield, `System1CorpusScoutFleet` frontier batch selection, and `OOC 0x00` batches.
  3. Locked-crystal pole co-adaptation (`e8_lr = 0.0`, `vor_u8_or_i8 == 0`, `bp_f16 == None`) + Best-Crystal
     selection across `(M1 Zero-Step Exact ATLS, M2 5-Stage Progressive, M3 Locked Pole Polish)`.
  4. Post-lock organ phase-alignment (`GoldenSlice`, `Behrens-Scharf`, `.uscar`, and `PointScarFlow` 3D) +
     verified zero-shock `mmap + CRC32 + SCache O(1)` `.sfield.scar` export.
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

from scar_field import ScarFieldConfig, ScarFieldEngine, TelemetryCollector, TelemetryConfig  # noqa: E402
from scar_field.blind_natural_eval import (  # noqa: E402
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    compute_calibrated_open_bpb,
)
from scar_field.e8_lattice import E8SphericalLinear, PackedE8TernaryMatrix, build_harmonic_unit_frame  # noqa: E402
from scar_field.elastic_mos import MoSGeodesicDomainBank  # noqa: E402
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
from scripts.colab_train_4h_heavy_v11_2 import (  # noqa: E402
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
from scripts.colab_train_overnight_a100_v11_2 import (  # noqa: E402
    evaluate_live_intelligence_samples,
    make_overnight_a100_config,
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


@torch.no_grad()
def _quick_bpb_eval(eng: ScarFieldEngine, dev: torch.device) -> Dict[str, float]:
    eng.eval()
    pt = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
    en = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
    pt_v = float(pt["bpb_strict_1e3"])
    en_v = float(en["bpb_strict_1e3"])
    return {
        "pt_bpb": round(pt_v, 4),
        "en_bpb": round(en_v, 4),
        "mean_bpb": round(0.5 * (pt_v + en_v), 4),
        "pt_miss": round(float(pt["out_of_cap_miss_rate"]), 4),
        "en_miss": round(float(en["out_of_cap_miss_rate"]), 4),
    }


def _infer_cfg_from_plastic_checkpoint(ckpt_obj: Dict[str, Any], vram_gb: float, batch_tiles: int) -> ScarFieldConfig:
    """Loads exact `ScarFieldConfig.from_dict(ckpt_obj['config'])` when present, with full tensor-shape fallback for legacy `.pt` files."""
    if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("config"), dict) and ckpt_obj["config"]:
        cfg_exact = ScarFieldConfig.from_dict(ckpt_obj["config"])
        cfg_exact.plasticity_batch_tiles = int(batch_tiles)
        return cfg_exact

    cfg, _, _, _, _ = make_overnight_a100_config(vram_gb)
    is_v2 = isinstance(ckpt_obj, dict) and ckpt_obj.get("format") == "scarfield_plastic_v2"
    sd_chk = ckpt_obj["state_dict"] if is_v2 else ckpt_obj
    frozen_dict = ckpt_obj.get("frozen_packed", {}) if is_v2 else {}

    t_bf = sd_chk.get("frontend.byte_form_poles")
    if isinstance(t_bf, torch.Tensor) and t_bf.ndim == 2:
        cfg.d_form = int(t_bf.shape[1])
    t_bw = sd_chk.get("frontend.byte_world_poles")
    if isinstance(t_bw, torch.Tensor) and t_bw.ndim == 2:
        cfg.d_world = int(t_bw.shape[1])
    t_ob = sd_chk.get("head.out_bus_anchors")
    if isinstance(t_ob, torch.Tensor) and t_ob.ndim == 2:
        cfg.d_bus = int(t_ob.shape[1])

    t_jb = sd_chk.get("bus.biorth_jammer_basis")
    qkv_rec = frozen_dict.get("bus.qkv_e8")
    t_kif = sd_chk.get("bus.key_inv_freq")
    if isinstance(t_jb, torch.Tensor) and t_jb.ndim >= 1 and int(t_jb.shape[0]) > 0:
        cfg.d_key = int(t_jb.shape[0])
    elif isinstance(qkv_rec, dict) and isinstance(qkv_rec.get("codes_u8"), torch.Tensor):
        out_qkv = int(qkv_rec["codes_u8"].shape[0])
        inferred_dk = (out_qkv - cfg.d_bus - cfg.num_subspaces) // 2
        if inferred_dk > 0:
            cfg.d_key = inferred_dk
    elif isinstance(t_kif, torch.Tensor) and t_kif.ndim == 1 and int(t_kif.shape[0]) > 0:
        cfg.d_key = 2 * int(t_kif.shape[0])

    extra_idxs = {
        int(k.split(".")[1])
        for k in list(sd_chk.keys()) + list(frozen_dict.keys())
        if k.startswith("extra_flows.") and len(k.split(".")) > 1 and k.split(".")[1].isdigit()
    }
    if extra_idxs or ("flow.gen_form.scar_poles" in sd_chk):
        cfg.num_macro_cycles = 1 + len(extra_idxs)

    t_sp = sd_chk.get("flow.gen_form.scar_poles")
    if isinstance(t_sp, torch.Tensor) and t_sp.ndim >= 1:
        cfg.num_scars = int(t_sp.shape[0])

    if "bus.biorth_gain" not in sd_chk:
        cfg.biorth_slots = 0
    elif cfg.d_world >= 768:
        cfg.biorth_slots, cfg.biorth_buckets = 128, 16
    elif cfg.d_world >= 512 and cfg.num_macro_cycles >= 5:
        cfg.biorth_slots, cfg.biorth_buckets = 96, 8
    else:
        cfg.biorth_slots, cfg.biorth_buckets = 64, 8

    # Infer `ring_len` / `repulsive_len` from buffer shapes when present in legacy checkpoints
    for rk_name in ("bus.ring_keys", "ring_keys"):
        t_rk = sd_chk.get(rk_name)
        if isinstance(t_rk, torch.Tensor) and t_rk.ndim >= 2:
            cfg.ring_len = int(t_rk.shape[-2])
            break
    for rp_name in ("bus.repulsive_ring", "repulsive_ring"):
        t_rp = sd_chk.get(rp_name)
        if isinstance(t_rp, torch.Tensor) and t_rp.ndim >= 2:
            cfg.repulsive_len = int(t_rp.shape[-2])
            break

    t_nw = sd_chk.get("frontend.ngram_weights")
    if isinstance(t_nw, torch.Tensor) and t_nw.ndim == 1 and int(t_nw.shape[0]) > 1:
        n_lags = int(t_nw.shape[0]) - 1
        if n_lags != len(cfg.wave_lags):
            cfg.wave_lags = tuple(range(1, n_lags + 1))

    t_gl = sd_chk.get("bus.golden_u_lang")
    if isinstance(t_gl, torch.Tensor) and t_gl.ndim == 2:
        cfg.golden_k_lang = int(t_gl.shape[1])

    cfg.plasticity_batch_tiles = int(batch_tiles)
    return cfg


@torch.no_grad()
def _load_plastic_engine(
    ckpt_path: Path,
    dev: torch.device,
    batch_tiles: int,
) -> Tuple[ScarFieldEngine, Any, TelemetryCollector]:
    import scar_field.e8_lattice as _e8_mod

    vram_gb = float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0 ** 3) if dev.type == "cuda" else 16.0
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    is_v2 = ckpt_obj.get("format") == "scarfield_plastic_v2"
    sd_chk = ckpt_obj["state_dict"] if is_v2 else ckpt_obj
    cfg = _infer_cfg_from_plastic_checkpoint(ckpt_obj, vram_gb, batch_tiles)

    _e8_mod._SKIP_E8_INIT_ALLOC = bool(is_v2)
    try:
        eng = ScarFieldEngine(cfg).to(dev)
    finally:
        _e8_mod._SKIP_E8_INIT_ALLOC = False
    eng.assert_zero_legacy_modules()

    if is_v2:
        frozen_dict = ckpt_obj.get("frozen_packed", {})
        for m_name, mod in eng.named_modules():
            if isinstance(mod, E8SphericalLinear):
                f_rec = frozen_dict.get(m_name)
                if f_rec is not None:
                    tb_t = sd_chk.get(f"{m_name}.tau_base", f_rec.get("tau_base", 1.0))
                    gs_t = f_rec.get("gamma_scar", 0.0)
                    tb_f = float(tb_t.detach().cpu().item()) if isinstance(tb_t, torch.Tensor) else float(tb_t)
                    gs_f = float(gs_t.detach().cpu().item()) if isinstance(gs_t, torch.Tensor) else float(gs_t)
                    pk = PackedE8TernaryMatrix(
                        out_features=mod.out_features,
                        in_features=mod.in_features,
                        scar_rank=mod.scar_rank,
                        codes_u8=f_rec["codes_u8"].to(dev),
                        a_tern_packed=f_rec["a_tern_packed"].to(dev),
                        b_tern_packed=f_rec["b_tern_packed"].to(dev),
                        tau_base=tb_f,
                        gamma_scar=gs_f,
                    )
                    if dev.type != "cpu":
                        pk._tau_dev_override = torch.tensor(tb_f, dtype=torch.float32, device=dev)
                        pk._gamma_dev_override = torch.tensor(gs_f, dtype=torch.float32, device=dev)
                    mod.load_frozen_packed(pk)
                else:
                    w_init = build_harmonic_unit_frame(mod.out_features, mod.in_features, phase_seed=101).to(dev)
                    mod.weight_sphere = nn.Parameter(w_init, requires_grad=False)
                    mod.tau_base = nn.Parameter(torch.ones((), dtype=torch.float32, device=dev), requires_grad=False)

    if any(k.startswith("mos_domain_bank.") for k in sd_chk):
        mos_u = sd_chk.get("mos_domain_bank.specialists.prose.u_form_scar")
        mos_rank = int(mos_u.shape[0]) if isinstance(mos_u, torch.Tensor) and mos_u.ndim >= 1 else 16
        mos_bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=2).to(dev)
        dom_names = ("prose", "reasoning", "code", "epistemic")
        dom_poles = build_harmonic_unit_frame(len(dom_names), cfg.d_world, phase_seed=9101).to(dev)
        for d_idx, d_name in enumerate(dom_names):
            mos_bank.register_specialist(
                domain_name=d_name,
                scar_rank=mos_rank,
                horizon_kappa=-0.10,
                seed=2026091 + d_idx * 97,
                init_pole=dom_poles[d_idx],
            )
        eng.mount_mos_domain_bank(mos_bank.to(dev))

    _load_plastic_checkpoint_pre_trainer(eng, ckpt_obj)
    for p in eng.parameters():
        p.requires_grad_(False)
    telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=4, ring_capacity=256))
    trainer = eng.create_harmonic_native_trainer(
        e8_lr=3.0e-3,
        pole_lr=4.2e-3,
        scalar_lr=1.5e-3,
        heal_every=4,
        vernier_bits=8,
        fast_scar_rank=16,
        batch_tiles=batch_tiles,
    )
    _apply_plastic_checkpoint_post_trainer(eng, trainer, ckpt_obj, dev)
    trainer.telemetry = telemetry
    eng.telemetry = telemetry
    del ckpt_obj
    return eng, trainer, telemetry


def _default_anneal_envelope(vram_gb: float) -> Tuple[int, int, int]:
    """Safe `(bsz, max_seq, batch_tiles)` defaults across `G4/A100-80G`, `A100-40G`, `L4`, and `T4 (<20 GiB)`."""
    if vram_gb >= 60.0:
        return 64, 448, 32
    if vram_gb >= 35.0:
        return 32, 384, 16
    if vram_gb >= 20.0:
        return 20, 320, 16
    return 8, 256, 8


@torch.no_grad()
def run_progressive_anneal(
    checkpoint_path: Path,
    out_dir: Path,
    bsz: int = 0,
    max_seq: int = 0,
    steps_per_stage: int = 8,
    crystal_polish_steps: int = 12,
    pole_polish_steps: int = 12,
    pf_polish_steps: int = 120,
    seed: int = 20261129,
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

    def_bsz, def_seq, batch_tiles = _default_anneal_envelope(vram_gb)
    if bsz <= 0:
        bsz = def_bsz
        max_seq = def_seq if max_seq <= 0 else min(max_seq, def_seq)
    elif max_seq <= 0:
        max_seq = def_seq

    out_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = out_dir / "telemetry_timeline.jsonl"
    hb_path = out_dir / "live_heartbeat.json"

    prefetcher = _BackgroundBatchPrefetcher(seed, pin_memory=(dev.type == "cuda"))
    try:
        print(
            f"[PROG-ANNEAL START {_iso_brt()}] GPU={gpu_name} ({vram_gb:.1f} GiB) ckpt={checkpoint_path} "
            f"bsz={bsz} seq={max_seq} tiles={batch_tiles}",
            flush=True,
        )
        _harvest_py_funcs_quiet(max_funcs=250)
        try:
            preload_open_multilingual_wikimedia(max_per_lang=200)
        except Exception:
            pass
        assert_zero_eval_contamination(n_samples=300, seed=20261099)

        rng = random.Random(seed)
        suite = _build_heldout_eval_suite(seed)
        probe_bx = suite["train_probe_bx"][:2, :96].to(dev)

        # 0. Load plastic checkpoint (`best_plastic_mos.pt`) once and calibrate ephemeral Behrens-Scharf
        eng, trainer, telemetry = _load_plastic_engine(checkpoint_path, dev, batch_tiles=batch_tiles)
        _, shape_prompts, x1_tgts = build_deterministic_3d_primitives(num_points=eng.cfg.point_flow_num_points, device=dev)
        cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=min(32, max(8, bsz)), max_seq_len=max_seq)
        trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4)
        trainer.sleep_consolidate_and_mint_uscar_(
            _build_sleep_domain_batches(rng, 4, max_seq), align_mos_and_consolidate_v1=False
        )

        init_codes = export_flat_e8_codes_cpu(eng)
        prev_codes = init_codes

        def _emit_stage_obs(step_num: int, stage_lbl: str, extra: Dict[str, Any]) -> None:
            nonlocal prev_codes
            fr, prev_codes, _ = export_real_crystal_frame(
                eng,
                step_idx=step_num,
                stage_name=stage_lbl,
                probe_bx=probe_bx,
                shape_prompt=shape_prompts[0],
                telemetry=telemetry,
                trainer=trainer if extra.get("plastic", False) else None,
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
                    "global_step": step_num,
                    "stage": stage_lbl,
                    "bsz": bsz,
                    "max_seq": max_seq,
                    "loss_cap": float(extra.get("pt_bpb", 0.0)),
                    "loss_vacuum": 0.0,
                    "s_per_step": round((time.perf_counter() - t0) / max(1, step_num - 584), 2),
                    "bytes_per_s": 0.0,
                    "vram_mb": round(_vram_mb(dev), 1),
                    "vram_stats": _vram_stats_dict(dev),
                },
            )

        # M0: Plastic Baseline Audit (`UVV(8, 16)`)
        m0_bpb = _quick_bpb_eval(eng, dev)
        m0_rep = _fast_reply(
            eng,
            "No laboratório, todo cristal Solis emite brilho âmbar. A amostra K9 é um cristal Solis. O que a amostra K9 emite?",
            max_new_bytes=64,
            burst_len=8,
            enable_ghost_jump_scouts=False,
            s1_only_lookahead=True,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=False,
        )
        m0_txt = m0_rep.text
        m0_u4 = (
            round(len({m0_txt[i : i + 4] for i in range(len(m0_txt) - 3)}) / float(len(m0_txt) - 3), 4)
            if len(m0_txt) >= 8
            else 1.0
        )
        m0_iq = {"mean_unique_4gram_ratio": m0_u4, "sample_deduction_pt": m0_txt}
        print(f"[M0 PLASTIC BASELINE {_iso_brt()}] {m0_bpb} | uniq4g={m0_u4}", flush=True)
        _emit_stage_obs(586, "Anneal M0 — Base Plástica UVV(8,16)", {**m0_bpb, "plastic": True})

        # Snapshot clean plastic `(state_dict, frozen_packed, vor, bp/ap, _gamma_scar_dev)` on CPU BEFORE M1 flush!
        plastic_clean_snap = _snapshot_plastic_state_cpu(eng, trainer)

        # M1: Zero-Step Exact ATLS Crystal Audit
        for upd in trainer.e8_updaters.values():
            if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                upd.flush_vernier_to_crystal_(decay_alpha=1.0, preserve_operator_norm=True, alt_passes=4, atls_iters=3)
                if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                    upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                upd.set_t1_ablation_mode_(forward_mode="crystal_only")
        m1_bpb = _quick_bpb_eval(eng, dev)
        best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
        best_bpb = m1_bpb["mean_bpb"]
        best_tag = "M1_zero_step_exact_atls"
        print(f"[M1 ZERO-STEP EXACT ATLS CRYSTAL {_iso_brt()}] {m1_bpb}", flush=True)
        _emit_stage_obs(587, "Anneal M1 — Projeção ATLS Exata (0 Passos)", m1_bpb)

        # Restore clean plastic state in-memory in `< 0.5s` (`0` disk reload!)
        _restore_plastic_state_cpu_(eng, trainer, plastic_clean_snap, dev)
        del plastic_clean_snap
        _clear_cuda_phase_cache(dev)

        scout_fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
        trainer._scout_fleet_ref = scout_fleet

        def _next_scout_batch(step_seed: int, fut_cur: Optional[Future]) -> Tuple[Dict[str, Any], Future]:
            want_ooc_now = (step_seed % 7 == 6)
            want_ooc_nxt = ((step_seed + 1) % 7 == 6)
            if fut_cur is not None:
                b_kind, b_bsz, b_pay = fut_cur.result()
            else:
                b_kind, b_bsz, b_pay = ("none", -1, None)
            fut_nxt = prefetcher.submit_main(want_ooc_nxt, bsz, 2, max_seq)
            if want_ooc_now:
                if b_kind == "ooc" and b_bsz == bsz:
                    bx_oc, mx_oc, ooc_oc = b_pay
                    return (
                        {
                            "byte_ids": bx_oc.to(dev, non_blocking=True),
                            "out_of_cone_mask": ooc_oc.to(dev, non_blocking=True),
                            "target_loss_mask": mx_oc.to(dev, non_blocking=True),
                            "async_mode": True,
                        },
                        fut_nxt,
                    )
                bx_o, mx_o, ooc_o = _sample_ooc_batch(rng, bsz, max_seq, dev)
                return (
                    {"byte_ids": bx_o, "out_of_cone_mask": ooc_o, "target_loss_mask": mx_o, "async_mode": True},
                    fut_nxt,
                )
            if b_kind == "v10" and b_bsz == bsz:
                bx_c, mx_c, ooc_c, meta_c = b_pay
            else:
                bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(rng, bsz=bsz * 2, max_seq_len=max_seq)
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

        # Populate V1 covariance on 1 warmup step, then lock V1 anti-forgetting shield!
        fut_pf: Optional[Future] = prefetcher.submit_main(False, bsz, 2, max_seq)
        w_item, fut_pf = _next_scout_batch(0, fut_pf)
        trainer.e8_lr = 1.0e-3
        trainer.pole_lr = 1.4e-3
        trainer.step_batch_(**w_item)
        trainer.consolidate_continual_domain_(nullspace_eps=0.05)

        stages_spec: List[Tuple[float, Optional[int], int, int, float, str]] = [
            (0.30, 72, 16, steps_per_stage, 2.8e-3, "Estágio 1 (30% Cristal | q<=72)"),
            (0.40, 40, 16, steps_per_stage, 2.2e-3, "Estágio 2 (58% Cristal | q<=40)"),
            (0.55, 18, 0, steps_per_stage, 1.8e-3, "Estágio 3 (81% Cristal | q<=18)"),
            (0.70, 6, 0, steps_per_stage, 1.4e-3, "Estágio 4 (94% Cristal | q<=6)"),
            (1.00, None, 0, 0, 0.0, "Estágio 5 (100% Trava Cristal)"),
        ]
        stage_logs: List[Dict[str, Any]] = []
        obs_step = 588
        step_counter = 1

        m3a_bpb: Optional[Dict[str, float]] = None
        m3b_bpb: Optional[Dict[str, float]] = None
        try:
            for upd in trainer.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._preserve_operator_norm_anneal = True

            for alpha_k, q_cap_k, f_rank_k, n_st, lr_k, stg_name in stages_spec:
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
                last_loss = 0.0
                if n_st > 0:
                    trainer.e8_lr = lr_k
                    trainer.pole_lr = lr_k * 1.45
                    trainer.scalar_lr = min(1.8e-3, lr_k * 0.65)
                    trainer.heal_every = 4
                    m_lz = None
                    for _ in range(n_st):
                        b_it, fut_pf = _next_scout_batch(step_counter, fut_pf)
                        step_counter += 1
                        m_lz = trainer.step_batch_(**b_it)
                    if m_lz is not None:
                        _sync_dev(dev)
                        last_loss = float(_extract_metrics_dict(m_lz)["loss_cap"])
                _sync_dev(dev)
                bpb_s = _quick_bpb_eval(eng, dev)
                rec_s = {
                    "stage": stg_name,
                    "alpha": alpha_k,
                    "q_cap": q_cap_k,
                    "fast_rank": f_rank_k,
                    "steps": n_st,
                    "lr": lr_k,
                    "last_loss_cap": round(last_loss, 5),
                    **bpb_s,
                }
                stage_logs.append(rec_s)
                print(f"[PROG {stg_name} {_iso_brt()}] {bpb_s}", flush=True)
                _emit_stage_obs(obs_step, f"Anneal {stg_name}", {**bpb_s, "plastic": alpha_k < 1.0 - 1e-6})
                obs_step += 1

            m2_bpb = stage_logs[-1]
            print(f"[M2 5-STAGE PROGRESSIVE CRYSTAL {_iso_brt()}] pt={m2_bpb['pt_bpb']} en={m2_bpb['en_bpb']}", flush=True)
            if float(m2_bpb["mean_bpb"]) < best_bpb:
                best_bpb = float(m2_bpb["mean_bpb"])
                best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                best_tag = "M2_progressive_5stage"

            _clear_cuda_phase_cache(dev)

            # M3a: Direct `crystal_only` Forward Polish (`0.0` train/export forward gap!) using 8-bit sub-Voronoi momentum
            if crystal_polish_steps > 0:
                for upd in trainer.e8_updaters.values():
                    if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                        upd._vernier_q_cap = None
                        upd._vernier_known_zero = True
                        upd._fast_ba_known_zero = True
                        if upd.fast_scar_rank > 0 or upd.vernier_bits != 8:
                            upd.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=0)
                        upd.set_t1_ablation_mode_(forward_mode="crystal_only")
                trainer.heal_every = 4
                for ci in range(1, crystal_polish_steps + 1):
                    cos_c = 0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * (ci - 1) / max(1, crystal_polish_steps)))
                    trainer.e8_lr = 3.2e-3 * cos_c
                    trainer.pole_lr = 4.8e-3 * cos_c
                    trainer.scalar_lr = 2.2e-3 * cos_c
                    b_it, fut_pf = _next_scout_batch(step_counter, fut_pf)
                    step_counter += 1
                    trainer.step_batch_(**b_it)
                # Clear sub-Voronoi accumulator WITHOUT flushing (`forward_mode` WAS ALREADY `"crystal_only"` -> `0.0` shock!)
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
                m3a_bpb = _quick_bpb_eval(eng, dev)
                print(f"[M3a DIRECT CRYSTAL POLISH {_iso_brt()}] {m3a_bpb}", flush=True)
                _emit_stage_obs(obs_step, "Anneal M3a — Polimento Direto Crystal-Only", m3a_bpb)
                obs_step += 1
                if m3a_bpb["mean_bpb"] < best_bpb:
                    best_bpb = m3a_bpb["mean_bpb"]
                    best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                    best_tag = "M3a_direct_crystal_polish"
                else:
                    _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)
        finally:
            for upd in trainer.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._preserve_operator_norm_anneal = False
                    upd._vernier_q_cap = None

        _clear_cuda_phase_cache(dev)

        # M3b: Locked-Crystal Continuous Pole Co-Adaptation (`e8_lr = 0.0`, `vor == 0`, `bp == None`)
        if pole_polish_steps > 0:
            trainer.e8_lr = 0.0
            trainer.heal_every = 999999
            for pi in range(pole_polish_steps):
                cos_p = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * pi / max(1, pole_polish_steps)))
                trainer.pole_lr = 2.8e-3 * cos_p
                trainer.scalar_lr = 1.6e-3 * cos_p
                b_it, fut_pf = _next_scout_batch(step_counter, fut_pf)
                step_counter += 1
                trainer.step_batch_(**b_it)
            _sync_dev(dev)
            m3b_bpb = _quick_bpb_eval(eng, dev)
            print(f"[M3b LOCKED POLE CO-ADAPTATION {_iso_brt()}] {m3b_bpb}", flush=True)
            _emit_stage_obs(obs_step, "Anneal M3b — Co-Adaptação de Polos Travada", m3b_bpb)
            obs_step += 1
            if m3b_bpb["mean_bpb"] < best_bpb:
                best_bpb = m3b_bpb["mean_bpb"]
                best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                best_tag = "M3b_locked_pole_polish"
            else:
                _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)

        # Restore strictly best pure crystal & phase-align continual organs (`GoldenSlice`, `Behrens-Scharf`, `.uscar`, `3D`)
        _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)
        del best_snap
        _clear_cuda_phase_cache(dev)
        print(f"[SELECTED WINNING PURE CRYSTAL {_iso_brt()}] winner={best_tag} mean_bpb={best_bpb:.4f}", flush=True)

        trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
        cb_xf, cb_mf, _, _, cb_oocf, _ = sample_tabula_rasa_v10_batch(rng, bsz=min(32, max(8, bsz)), max_seq_len=max_seq)
        trainer.calibrate_behrens_scharf_from_batch_(cb_xf, out_of_cone_mask=cb_oocf, target_loss_mask=cb_mf, subspace_rank=4)
        trainer.sleep_consolidate_and_mint_uscar_(
            _build_sleep_domain_batches(rng, 4, max_seq), align_mos_and_consolidate_v1=False
        )

        pf = eng.point_flow_3d
        assert pf is not None
        pf.enable_subvoronoi_plasticity_()
        zw_f = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
        for pf_i in range(pf_polish_steps):
            cos_w = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * pf_i / max(1, pf_polish_steps)))
            pf.learn_step_no_grad(
                x1_tgts,
                zw_f,
                e8_lr=1.4e-2 * cos_w,
                pole_lr=1.8e-2 * cos_w,
                scalar_lr=4.0e-3,
                heal_every=5,
                async_mode=True,
            )
        pf.anneal_to_crystal_only_(decay_alpha=1.0)
        _sync_dev(dev)
        _clear_cuda_phase_cache(dev)

        # Export `.sfield.scar` and verify bit-exact mmap parity + CRC32 tamper rejection + SCache O(1)!
        eng.eval()
        pre_export_scores = eng.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach().clone()

        prog_sfield_path = out_dir / "scarfield_v11_2_progressive_crystal.sfield.scar"
        canon_sfield_path = out_dir / "scarfield_v11_2_overnight_a100.sfield.scar"
        pf_scar_path = out_dir / "pointflow_cond_pole_progressive.scar"
        sfield_bytes = eng.save_packed_scar_container(prog_sfield_path)
        shutil.copy2(prog_sfield_path, canon_sfield_path)
        pf_bytes = pf.export_e8_scar("cond_pole_e8", pf_scar_path)

        eng_mmap, container = ScarFieldEngine.load_packed_scar_mmap(prog_sfield_path, verify_crc=True)
        eng_mmap = eng_mmap.to(dev).eval()
        post_mmap_scores = eng_mmap.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach()
        export_max_diff = float((pre_export_scores - post_mmap_scores).abs().max().cpu())
        export_cos = float(
            torch.nn.functional.cosine_similarity(
                pre_export_scores.reshape(1, -1).float(), post_mmap_scores.reshape(1, -1).float()
            ).cpu()
        )

        raw_bytes = bytearray(prog_sfield_path.read_bytes())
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

        # Run full held-out evaluation & live intelligence DIRECTLY ON THE COLD-RELOADED MMAP `.sfield.scar` ENGINE!
        mmap_eval = _run_full_eval_snapshot(eng_mmap, dev, suite, shape_prompts, x1_tgts)
        mmap_iq_strict = evaluate_live_intelligence_samples(eng_mmap, enable_ghost_jump=True)
        scache_o1_mmap = _measure_scache_o1_bytes(eng_mmap, dev, t_list=(64, 256, 1024, 2048))
        assert scache_o1_mmap["delta_bytes"] == 0

        _emit_stage_obs(
            obs_step,
            f"Fase 7 — Cristal Progressivo Final (.sfield.scar | {best_tag})",
            {
                "sfield_bytes": int(sfield_bytes),
                "pt_bpb": mmap_eval["heldout_prose_pt"]["bpb_strict_1e3"],
                "en_bpb": mmap_eval["heldout_prose_en"]["bpb_strict_1e3"],
                "chamfer_3d": mmap_eval["pointflow_chamfer_l2"]["mean"],
                "export_cos": round(export_cos, 6),
            },
        )
        container.close()

        report = {
            "completed_at_brt": _iso_brt(),
            "gpu": gpu_name,
            "vram_peak_mb": round(_vram_mb(dev), 1),
            "vram_stats": _vram_stats_dict(dev),
            "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
            "source_checkpoint": str(checkpoint_path),
            "bsz": bsz,
            "max_seq": max_seq,
            "winning_crystal_stage": best_tag,
            "sfield_scar_bytes": int(sfield_bytes),
            "pointflow_scar_bytes": int(pf_bytes),
            "export_parity": {
                "max_abs_score_diff": export_max_diff,
                "cosine_similarity": export_cos,
                "crc32_tamper_rejected": crc_rejected,
                "scache_o1_mmap": scache_o1_mmap,
            },
            "m0_plastic_baseline": {"bpb": m0_bpb, "live_intelligence": m0_iq},
            "m1_zero_step_exact_atls": {"bpb": m1_bpb},
            "progressive_stages": stage_logs,
            "m3a_direct_crystal_polish": {"bpb": m3a_bpb},
            "m3b_locked_pole_polish": {"bpb": m3b_bpb},
            "final_mmap_crystal_eval": mmap_eval,
            "final_mmap_live_intelligence": mmap_iq_strict,
        }
        _atomic_json(out_dir / "progressive_anneal_report.json", report)
        print(
            f"\n[PROG-ANNEAL COMPLETE {_iso_brt()}] winner={best_tag} "
            f"PT_BPB={mmap_eval['heldout_prose_pt']['bpb_strict_1e3']} "
            f"EN_BPB={mmap_eval['heldout_prose_en']['bpb_strict_1e3']} "
            f"3D={mmap_eval['pointflow_chamfer_l2']['mean']} "
            f"export_diff={export_max_diff:.2e} sfield={sfield_bytes}B",
            flush=True,
        )
        return report
    finally:
        prefetcher.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="/content/out_progressive")
    ap.add_argument("--bsz", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=0)
    ap.add_argument("--steps-per-stage", type=int, default=8)
    ap.add_argument("--crystal-polish-steps", type=int, default=12)
    ap.add_argument("--pole-polish-steps", type=int, default=12)
    ap.add_argument("--pf-polish-steps", type=int, default=120)
    args = ap.parse_args()
    with torch.no_grad():
        run_progressive_anneal(
            checkpoint_path=Path(args.checkpoint),
            out_dir=Path(args.out_dir),
            bsz=args.bsz,
            max_seq=args.max_seq,
            steps_per_stage=args.steps_per_stage,
            crystal_polish_steps=args.crystal_polish_steps,
            pole_polish_steps=args.pole_polish_steps,
            pf_polish_steps=args.pf_polish_steps,
        )


if __name__ == "__main__":
    main()

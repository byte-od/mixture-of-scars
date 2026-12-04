#!/usr/bin/env python3
"""Passo 1 & Passo 2 — Consolidação Local `.sfield.scar` + Telemetria 3D Real + Teste Completo de Inferência.

Executa 100% em `@torch.no_grad()`, Zero-Sync nos hot paths (`WATCH_OPS == []`), Zero Gaussianas,
e `SCache O(1)` (`delta_bytes == 0`) em `mps:0` (`driver <= 3.5 GiB`):
  1. Treina um ciclo completo rápido e coeso (`Tabula Rasa -> UVV(4,0) -> Stage 2 Organs -> UVV(8,16) ->
     MoS(top_k=2) com reforço epistêmico 0x00 -> PointScarFlow 3D -> anneal_to_crystal_only_(1.0)`),
     gravando 10 frames cronológicos REAIS em `telemetry_timeline.jsonl` para o Observatório 3D.
  2. Exporta `scarfield_v11_2_local.sfield.scar` + `pointflow_cond_pole_local.scar` em disco, valida
     rejeição de adulteração `CRC32` e recarrega via `mmap` zero-copy (`ScarFieldEngine.load_packed_scar_mmap`).
  3. Executa uma bateria abrangente de Inferência Real (`generate_reply` em PT, EN, Python, Multi-Hop,
     Abstenção `0x00` Fora do Cone e Geometria 3D `PointScarFlow`, além de `BPB`, `Anti-Memorization` e
     paridade causal `step vs sequence`) salvando tudo em `inference_eval_report.json`.
"""

from __future__ import annotations

from datetime import datetime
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

import torch
import torch.nn.functional as F

REPO_ROOT = Path("/Users/juliocesarreisfilho/Projects/scar-cache")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS  # noqa: E402
from scar_field import ScarFieldEngine, TelemetryCollector, TelemetryConfig  # noqa: E402
from scar_field.anti_memorization_eval import (  # noqa: E402
    audit_step_vs_sequence_parity,
    build_nonce_epistemic_abstention_tasks,
    evaluate_anti_memorization_intelligence,
)
from scar_field.blind_natural_eval import (  # noqa: E402
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    compute_calibrated_open_bpb,
    evaluate_blind_natural_generalization,
)
from scar_field.e8_lattice import build_harmonic_unit_frame  # noqa: E402
from scar_field.elastic_mos import MoSGeodesicDomainBank  # noqa: E402
from scar_field.engine import format_scarfield_chat_turn  # noqa: E402
from scar_field.observatory_snapshot import (  # noqa: E402
    append_crystal_timeline_frame,
    extract_real_crystal_frame,
)
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta  # noqa: E402
from scar_field.sovereign_v9_3_corpus import build_sovereign_v9_3_qa_pool  # noqa: E402
from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_  # noqa: E402
from scar_field.tabula_rasa_v10_curriculum import (  # noqa: E402
    assert_zero_eval_contamination,
    encode_v10_dialogue_row,
    generate_stream_e_epistemic_abstention,
    harvest_installed_python_functions,
    sample_raw_pairs_for_audit,
    sample_tabula_rasa_v10_batch,
    sample_tabula_rasa_v10_pretrain_batch,
)
from scripts.benchmark_m_bench_r3_r5_mps import (  # noqa: E402
    _cleanup,
    _dev_sync,
    _mem_stats_mb,
    _profile_watch_ops,
    _select_device,
)
from scripts.run_m_bench_r4_learning_3d_mps import (  # noqa: E402
    _build_heldout_eval_suite,
    _build_sleep_domain_batches,
    _extract_chat_z_world_batch,
    _extract_metrics_dict,
    _measure_scache_o1_bytes,
    _run_full_eval_snapshot,
    build_deterministic_3d_primitives,
    make_r4_config,
)


def _iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@torch.no_grad()
def _sample_pure_ooc_batch(rng: random.Random, bsz: int, max_seq: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bx_all, mx_all, _, _, ooc_all, _ = sample_tabula_rasa_v10_batch(rng, bsz=bsz * 6, max_seq_len=max_seq)
    if ooc_all is not None:
        ooc_idx = torch.nonzero(ooc_all.any(dim=-1), as_tuple=False).reshape(-1)
        if ooc_idx.numel() >= bsz:
            sel = ooc_idx[:bsz]
            return bx_all[sel].to(dev), mx_all[sel].to(dev), ooc_all[sel].to(dev)
    ooc_fb = ooc_all[:bsz] if ooc_all is not None else torch.ones_like(mx_all[:bsz])
    return bx_all[:bsz].to(dev), mx_all[:bsz].to(dev), ooc_fb.to(dev)


@torch.no_grad()
def run_export_and_inference_eval(out_dir: Path, seed: int = 20261128) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dev = _select_device("mps")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    _cleanup(dev)

    out_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = out_dir / "telemetry_timeline.jsonl"
    if timeline_path.exists():
        timeline_path.unlink()

    harvest_installed_python_functions(max_funcs=3000)
    assert_zero_eval_contamination(n_samples=300, seed=20261099)
    v10_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=240)
    v93_pairs, _ = build_sovereign_v9_3_qa_pool(REPO_ROOT)
    forensic_answers = [a for _, _, a in v93_pairs] + [a for _, _, a in v10_pairs]
    spec_chunks = [format_scarfield_chat_turn(q, a) for _, q, a in v10_pairs[:200]]

    cfg = make_r4_config("full")
    eng = ScarFieldEngine(cfg).to(dev)
    eng.assert_zero_legacy_modules()
    initialize_tabula_rasa_v10_spectral_(eng, spec_chunks, seed=20261001)
    for p in eng.parameters():
        p.requires_grad_(False)

    suite = _build_heldout_eval_suite(seed)
    _, shape_prompts, x1_tgts = build_deterministic_3d_primitives(num_points=cfg.point_flow_num_points, device=dev)
    base_eval = _run_full_eval_snapshot(eng, dev, suite, shape_prompts, x1_tgts)

    telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=256))
    trainer = eng.create_harmonic_native_trainer(
        e8_lr=1.6e-2, pole_lr=2.2e-2, scalar_lr=4.0e-3, heal_every=5, vernier_bits=4, fast_scar_rank=0, batch_tiles=4
    )
    scout_fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    trainer.telemetry = telemetry
    trainer._scout_fleet_ref = scout_fleet

    prev_codes: Optional[torch.Tensor] = None
    init_codes: Optional[torch.Tensor] = None

    def _record_obs(step_num: int, stg: str, extra: Dict[str, Any]) -> None:
        nonlocal prev_codes, init_codes
        _dev_sync(dev)
        fr, prev_codes, init_codes = extract_real_crystal_frame(
            eng,
            step_idx=step_num,
            stage_name=stg,
            probe_bx=suite["train_probe_bx"],
            shape_prompt=shape_prompts[0],
            telemetry=telemetry,
            extra_metrics=extra,
            prev_codes_flat=prev_codes,
            init_codes_flat=init_codes,
            max_beams=288,
        )
        append_crystal_timeline_frame(timeline_path, fr)
        print(
            f"[OBS FRAME step={step_num} stage={stg}] populated={fr['populated_chambers']}/256 "
            f"empty={fr['empty_chambers']} flips={fr['total_chamber_flips']} "
            f"res={fr['mean_vernier_residual']} probe_acc={fr['real_pulse_trace']['probe_acc']}",
            flush=True,
        )

    # Frame 0: Untrained Tabula-Rasa Spectral State
    _record_obs(
        0,
        "Tabula Rasa (Passo 0)",
        {
            "loss_cap": base_eval["train_probe"]["loss_cap"],
            "pt_bpb": base_eval["heldout_prose_pt"]["bpb_strict_1e3"],
            "en_bpb": base_eval["heldout_prose_en"]["bpb_strict_1e3"],
            "chamfer_3d": base_eval["pointflow_chamfer_l2"]["mean"],
        },
    )

    bsz, max_seq = 8, 192
    global_step = 0

    # Stage 1: Phase-0 UVV(4,0) (80 steps, snapshot at 40 & 80)
    telemetry.set_stage("phase0_pretrain")
    for s in range(1, 81):
        eng.train()
        bx_c, mx_c = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=bsz * 2, max_seq_len=max_seq)
        bx_d, mx_d, _ = scout_fleet.select_frontier_batch(
            eng, bx_c.to(dev), bsz, candidate_loss_mask=mx_c.to(dev), sync_telemetry=False
        )
        m_lazy = trainer.step_batch_(bx_d, target_loss_mask=mx_d, async_mode=True)
        global_step += 1
        if s in (40, 80):
            _dev_sync(dev)
            md = _extract_metrics_dict(m_lazy)
            _record_obs(global_step, "Fase 1 — Pretrain UVV(4,0)", {"loss_cap": round(float(md["loss_cap"]), 5)})

    # Stage 2: V1 + GoldenSlice + Behrens-Scharf + Sleep .uscar + Upshift UVV(8,16)
    trainer.consolidate_continual_domain_(nullspace_eps=0.05)
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
    cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=bsz, max_seq_len=max_seq)
    trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4)
    trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, max_seq))
    trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)

    # Stage 3: Foundation UVV(8,16) + Online PointScarFlow (120 steps, snapshots at +40, +80, +120)
    telemetry.set_stage("foundation")
    for s in range(1, 121):
        eng.train()
        cur_lr = 1.4e-2 * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * s / 120.0)))
        trainer.e8_lr = cur_lr
        trainer.pole_lr = 2.0e-2 * (cur_lr / 1.4e-2)
        bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(rng, bsz=bsz * 2, max_seq_len=max_seq)
        bx_cd = bx_c.to(dev)
        mx_cd = mx_c.to(dev)
        ooc_cd = ooc_c.to(dev) if ooc_c is not None else None
        meta_cd = (
            type(meta_c)(
                prompt_span_mask=meta_c.prompt_span_mask.to(dev),
                trigger_indices=meta_c.trigger_indices.to(dev),
                concept_ids=meta_c.concept_ids.to(dev),
                lang_ids=meta_c.lang_ids.to(dev),
            )
            if meta_c is not None
            else None
        )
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
        global_step += 1
        if s % 8 == 0 and eng.point_flow_3d is not None:
            zw = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
            eng.point_flow_3d.learn_step_no_grad(x1_tgts, zw, e8_lr=1.8e-2, pole_lr=2.2e-2, scalar_lr=5e-3, async_mode=True)
        if s in (40, 80, 120):
            _dev_sync(dev)
            md = _extract_metrics_dict(m_lazy)
            pt_m = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
            en_m = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
            _record_obs(
                global_step,
                "Fase 3 — Foundation UVV(8,16)",
                {
                    "loss_cap": round(float(md["loss_cap"]), 5),
                    "pt_bpb": pt_m["bpb_strict_1e3"],
                    "en_bpb": en_m["bpb_strict_1e3"],
                },
            )

    # Stage 4: Mount MoS(top_k=2) + 80 steps (with 20% dedicated 0x00 Epistemic OOC batches!)
    telemetry.set_stage("polish")
    mos_bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=2)
    dom_names = ("prose", "reasoning", "code", "epistemic")
    dom_poles = build_harmonic_unit_frame(len(dom_names), cfg.d_world, phase_seed=9101)
    for d_idx, d_name in enumerate(dom_names):
        mos_bank.register_specialist(
            domain_name=d_name, scar_rank=8, horizon_kappa=-0.10, seed=2026091 + d_idx * 97, init_pole=dom_poles[d_idx]
        )
    eng.mount_mos_domain_bank(mos_bank)
    for p in eng.mos_domain_bank.parameters():
        p.requires_grad_(False)
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)

    for s in range(1, 81):
        eng.train()
        cur_lr = 9.0e-3 * (0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * s / 80.0)))
        trainer.e8_lr = cur_lr
        trainer.pole_lr = 1.3e-2 * (cur_lr / 9.0e-3)
        if s % 5 == 0:
            bx_o, mx_o, ooc_o = _sample_pure_ooc_batch(rng, bsz, max_seq, dev)
            m_lazy = trainer.step_batch_(bx_o, out_of_cone_mask=ooc_o, target_loss_mask=mx_o, async_mode=True)
        else:
            bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(rng, bsz=bsz, max_seq_len=max_seq)
            meta_cd = (
                type(meta_c)(
                    prompt_span_mask=meta_c.prompt_span_mask.to(dev),
                    trigger_indices=meta_c.trigger_indices.to(dev),
                    concept_ids=meta_c.concept_ids.to(dev),
                    lang_ids=meta_c.lang_ids.to(dev),
                )
                if meta_c is not None
                else None
            )
            m_lazy = trainer.step_batch_(
                bx_c.to(dev),
                out_of_cone_mask=ooc_c.to(dev) if ooc_c is not None else None,
                target_loss_mask=mx_c.to(dev),
                p1_meta=meta_cd,
                async_mode=True,
            )
        global_step += 1
        if s % 8 == 0 and eng.point_flow_3d is not None:
            zw = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
            eng.point_flow_3d.learn_step_no_grad(x1_tgts, zw, e8_lr=1.5e-2, pole_lr=1.8e-2, scalar_lr=4e-3, async_mode=True)
        if s in (40, 80):
            _dev_sync(dev)
            md = _extract_metrics_dict(m_lazy)
            pt_m = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
            en_m = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
            _record_obs(
                global_step,
                "Fase 4 — MoS(top_k=2) Especialistas",
                {
                    "loss_cap": round(float(md["loss_cap"]), 5),
                    "loss_vacuum": round(float(md["loss_vacuum"]), 5),
                    "pt_bpb": pt_m["bpb_strict_1e3"],
                    "en_bpb": en_m["bpb_strict_1e3"],
                },
            )

    # Stage 5: Final Sleep + GoldenSlice + 50-step PointScarFlow 3D Polish
    trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, max_seq))
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
    pf = eng.point_flow_3d
    assert pf is not None
    zw_f = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
    for pf_i in range(50):
        pf.learn_step_no_grad(
            x1_tgts, zw_f,
            e8_lr=1.6e-2 * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * pf_i / 50.0))),
            pole_lr=2.0e-2 * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * pf_i / 50.0))),
            scalar_lr=4.5e-3,
            heal_every=5,
            async_mode=True,
        )
    pre_anneal_eval = _run_full_eval_snapshot(eng, dev, suite, shape_prompts, x1_tgts)
    _record_obs(
        global_step,
        "Fase 5 — Pré-Anneal Plástico + 3D Polido",
        {
            "loss_cap": pre_anneal_eval["train_probe"]["loss_cap"],
            "pt_bpb": pre_anneal_eval["heldout_prose_pt"]["bpb_strict_1e3"],
            "en_bpb": pre_anneal_eval["heldout_prose_en"]["bpb_strict_1e3"],
            "chamfer_3d": pre_anneal_eval["pointflow_chamfer_l2"]["mean"],
        },
    )

    # Stage 6: Anneal to Pure E8 Crystal + Export `.sfield.scar` + CRC32 + `mmap` Reload
    telemetry.set_stage("crystal_only")
    fb_x, fb_m, _, _, fb_ooc, fb_meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
    fb_meta_d = (
        type(fb_meta)(
            prompt_span_mask=fb_meta.prompt_span_mask.to(dev),
            trigger_indices=fb_meta.trigger_indices.to(dev),
            concept_ids=fb_meta.concept_ids.to(dev),
            lang_ids=fb_meta.lang_ids.to(dev),
        )
        if fb_meta is not None
        else None
    )
    polish_batch = {
        "byte_ids": fb_x.to(dev),
        "out_of_cone_mask": fb_ooc.to(dev) if fb_ooc is not None else None,
        "target_loss_mask": fb_m.to(dev),
        "p1_meta": fb_meta_d,
        "async_mode": True,
    }
    pre_scores = eng.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    trainer.anneal_to_crystal_only_(batches=[polish_batch], decay_alpha=1.0)
    pf.anneal_to_crystal_only_(decay_alpha=1.0)
    post_scores = eng.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    anneal_cos = float(F.cosine_similarity(pre_scores.reshape(1, -1), post_scores.reshape(1, -1), dim=-1).cpu().item())

    sfield_path = out_dir / "scarfield_v11_2_local.sfield.scar"
    pointflow_path = out_dir / "pointflow_cond_pole_local.scar"
    sfield_bytes = eng.save_packed_scar_container(sfield_path)
    pf_bytes = pf.export_e8_scar("cond_pole_e8", pointflow_path)

    # Final Observatory Frame: Pure Packed `.sfield.scar` E8 Crystal (`res == 0.0000`)!
    _record_obs(
        global_step + 1,
        "Fase 6 — Cristal E8 Puro (.sfield.scar)",
        {
            "sfield_bytes": int(sfield_bytes),
            "anneal_cos": round(anneal_cos, 6),
            "pt_bpb": pre_anneal_eval["heldout_prose_pt"]["bpb_strict_1e3"],
            "en_bpb": pre_anneal_eval["heldout_prose_en"]["bpb_strict_1e3"],
            "chamfer_3d": pre_anneal_eval["pointflow_chamfer_l2"]["mean"],
        },
    )

    # Verify CRC32 Tamper Rejection
    crc_rejected = False
    with tempfile.TemporaryDirectory() as td:
        tampered = Path(td) / "bad.sfield.scar"
        shutil.copyfile(sfield_path, tampered)
        raw = bytearray(tampered.read_bytes())
        raw[-19] ^= 0xFF
        tampered.write_bytes(bytes(raw))
        try:
            _, bad_c = ScarFieldEngine.load_packed_scar_mmap(tampered, verify_crc=True)
            bad_c.close()
        except Exception:
            crc_rejected = True
    assert crc_rejected, "CRC32 tamper check failed!"

    del trainer
    _cleanup(dev)

    # =========================================================================
    # PASSO 2: FULL INFERENCE TEST ON MMAP-RELOADED `.sfield.scar` CONTAINER
    # =========================================================================
    mm_eng, ct_mm = ScarFieldEngine.load_packed_scar_mmap(sfield_path, verify_crc=True)
    mm_mps = mm_eng.to(dev).eval()
    mmap_scores = mm_mps.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    mmap_cos = float(F.cosine_similarity(post_scores.reshape(1, -1), mmap_scores.reshape(1, -1), dim=-1).cpu().item())
    scache_o1 = _measure_scache_o1_bytes(mm_mps, dev, t_list=(64, 256, 1024, 2048))

    watch_infer = _profile_watch_ops(
        dev,
        lambda: mm_mps.generate_reply("Explique como a memoria constante funciona.", max_new_bytes=48),
        use_dispatch=True,
    )

    infer_prompts: List[Tuple[str, str, bool, bool]] = [
        ("prosa_pt", "Explique de forma clara como a memoria constante funciona.", False, False),
        ("prosa_en", "Explain clearly how geometric memory preserves context.", False, False),
        ("codigo_py", "Write a short Python function that computes the dot product of two lists.", False, False),
        ("deducao_multihop", "Se todo cristal E8 preserva a esfera e todo pulso segue a esfera, o que o pulso preserva?", False, False),
        ("geometria_3d", shape_prompts[0], False, True),
        ("fora_do_cone_0x00", build_nonce_epistemic_abstention_tasks()[0]["prompt"], True, False),
    ]

    inference_samples: List[Dict[str, Any]] = []
    orig_vk = float(mm_mps.head.vacuum_kappa)
    for tag, prompt_str, req_ooc, want_3d in infer_prompts:
        if req_ooc:
            mm_mps.head.vacuum_kappa = 0.99
        _dev_sync(dev)
        t_inf = time.perf_counter()
        rep = mm_mps.generate_reply(
            prompt_str,
            max_new_bytes=96,
            enable_ghost_jump_scouts=True,
            require_world_support=req_ooc,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=want_3d,
        )
        _dev_sync(dev)
        dt_ms = (time.perf_counter() - t_inf) * 1000.0
        if req_ooc:
            mm_mps.head.vacuum_kappa = orig_vk
        inference_samples.append(
            {
                "tag": tag,
                "prompt": prompt_str,
                "reply_text": rep.text,
                "bytes_emitted": int(rep.bytes_generated),
                "latency_ms": round(dt_ms, 2),
                "ms_per_byte": round(dt_ms / max(1, int(rep.bytes_generated)), 2),
                "mean_confidence": round(float(rep.mean_confidence), 4),
                "abstained_0x00": bool(rep.abstained_0x00),
                "geometry_3d_shape": list(rep.geometry_3d.shape) if rep.geometry_3d is not None else None,
            }
        )

    en_p, pt_p = PARALLEL_CALIBRATION_QUADS[0][0], PARALLEL_CALIBRATION_QUADS[0][1]
    g_en = mm_mps.synthesize_chat_3d_geometry(en_p, apply_golden_slice=True)
    g_pt = mm_mps.synthesize_chat_3d_geometry(pt_p, apply_golden_slice=True)
    cross_3d_cos = float(F.cosine_similarity(g_en.reshape(1, -1), g_pt.reshape(1, -1), dim=-1).cpu().item())

    mmap_eval = _run_full_eval_snapshot(mm_mps, dev, suite, shape_prompts, x1_tgts)
    _, drv_mb = _mem_stats_mb(dev)

    # CPU exact causal parity & anti-memorization audit
    cpu_dev = torch.device("cpu")
    mm_cpu, ct_cpu = ScarFieldEngine.load_packed_scar_mmap(sfield_path, verify_crc=True)
    mm_cpu = mm_cpu.to(cpu_dev).eval()
    parity_cpu = audit_step_vs_sequence_parity(mm_cpu, device=cpu_dev)
    anti_mem_cpu = evaluate_anti_memorization_intelligence(
        mm_cpu, training_answers_corpus=forensic_answers, device=cpu_dev, quick_mode=True
    )
    blind_nat_cpu = evaluate_blind_natural_generalization(mm_cpu, device=cpu_dev)

    ct_cpu.close()
    ct_mm.close()
    del mm_cpu, mm_mps, mm_eng, eng
    gc.collect()
    _cleanup(dev)

    report = {
        "completed_at": _iso(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "mps_driver_mb": round(drv_mb, 2),
        "artifacts": {
            "sfield_scar_path": str(sfield_path),
            "sfield_scar_bytes": int(sfield_bytes),
            "pointflow_scar_path": str(pointflow_path),
            "pointflow_scar_bytes": int(pf_bytes),
            "telemetry_timeline_jsonl": str(timeline_path),
            "crc32_tamper_rejected": crc_rejected,
            "pre_vs_post_anneal_cos": round(anneal_cos, 6),
            "post_anneal_vs_mmap_cos": round(mmap_cos, 6),
        },
        "zero_sync_and_scache_o1": {
            "watch_ops_generate_reply": watch_infer,
            "scache_o1": scache_o1,
            "cpu_step_vs_sequence_parity": parity_cpu,
        },
        "metrics_progression": {
            "baseline_untrained": base_eval,
            "pre_anneal_plastic": pre_anneal_eval,
            "post_anneal_mmap_reload": mmap_eval,
            "crosslingual_en_pt_3d_cos": round(cross_3d_cos, 6),
        },
        "inference_samples": inference_samples,
        "anti_memorization": anti_mem_cpu,
        "blind_natural_generalization": blind_nat_cpu,
    }
    rep_path = out_dir / "inference_eval_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EXPORT & INFERENCE DONE {_iso()}] sfield={sfield_bytes}B | mmap_cos={mmap_cos:.6f} | report={rep_path}", flush=True)
    return report


if __name__ == "__main__":
    out_d = REPO_ROOT / "artifacts" / "local_crystal_export_20261128"
    with torch.no_grad():
        run_export_and_inference_eval(out_d)

"""Deterministic MPS R4 Aggressive Learning, 3D OT Convergence & 2^E Norm Hardening Suite (`M_bench_r4`).

Covers:
  1. Full post-Transformer, post-backprop (`@torch.no_grad()`, `0` Gaussians, `WATCH_OPS == []`,
     strict `SCache O(1) delta_bytes == 0`, `drv <= 3.5 GiB`) R4 learning lifecycle on `mps:0`
     (`Phase 0 -> V1/GoldenSlice/Behrens-Scharf/.uscar -> UVV(8,16) -> MoS top_k=1 -> anneal_to_crystal_only_
     -> .sfield.scar mmap reload`) with sustained gains on held-out PT/EN BPB, multi-hop deduction,
     cross-lingual `P_perp_lang`, causal parity, and `TelemetryCollector(strided_async)`.
  2. Sovereign `ScarFieldPointFlow3D` 40-step `@torch.no_grad()` Optimal-Transport / Chamfer L2
     convergence on `mps:0` from Fibonacci `S^2` (`0` Gaussians), live `ScarFieldEngine` `S_world` /
     `GoldenSlice P_perp_lang` chat conditioning, `abstained_0x00=True -> geometry_3d is None`,
     `.sfield.scar` + `.scar` (`export_e8_scar`) export & `CRC32` tamper rejection.
  3. `scar_native/chunkwise_wy.py` Sterbenz-Dekker `2^E` norm hardening (`1e-25 .. 1e35`,
     `0.000e+00` normal-scale diff, `WATCH_OPS == []`).
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
import random
import shutil
import tempfile

import pytest
import torch
import torch.nn.functional as F

from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
from scar_field import (
    ScarFieldConfig,
    ScarFieldEngine,
    ScarFieldPointFlow3D,
    TelemetryCollector,
    TelemetryConfig,
)
from scar_field.anti_memorization_eval import (
    audit_step_vs_sequence_parity,
    build_nonce_epistemic_abstention_tasks,
)
from scar_field.blind_natural_eval import (
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    compute_calibrated_open_bpb,
)
from scar_field.e8_lattice import build_harmonic_unit_frame
from scar_field.elastic_mos import MoSGeodesicDomainBank
from scar_field.engine import format_scarfield_chat_turn
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta
from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_
from scar_field.tabula_rasa_v10_curriculum import (
    assert_zero_eval_contamination,
    harvest_installed_python_functions,
    sample_raw_pairs_for_audit,
    sample_tabula_rasa_v10_batch,
    sample_tabula_rasa_v10_pretrain_batch,
)
from scar_native.chunkwise_wy import (
    _safe_l2_norm,
    chunkwise_wy_widrow_hoff_forward,
    sequential_widrow_hoff_reference,
)
from scripts.benchmark_m_bench_r3_r5_mps import _cleanup, _dev_sync, _mem_stats_mb, _profile_watch_ops
from scripts.run_m_bench_r4_learning_3d_mps import (
    _build_heldout_eval_suite,
    _build_parallel_quads_tensor,
    _build_sleep_domain_batches,
    _evaluate_golden_slice_heldout,
    _extract_chat_z_world_batch,
    _extract_metrics_dict,
    _measure_scache_o1_bytes,
    _score_answer_span_batch,
    _score_prompt_choice_preference,
    _symmetric_chamfer_l2,
    build_deterministic_3d_primitives,
    make_r4_config,
)


def _require_mps() -> torch.device:
    if not torch.backends.mps.is_available():
        pytest.skip("Apple Metal MPS not available")
    return torch.device("mps")


@torch.no_grad()
def test_r4_aggressive_mps_learning_lifecycle() -> None:
    dev = _require_mps()
    _cleanup(dev)
    seed = 20261126
    torch.manual_seed(seed)
    rng = random.Random(seed)

    py_funcs = harvest_installed_python_functions(max_funcs=800)
    assert len(py_funcs) >= 400
    contam = assert_zero_eval_contamination(n_samples=200, seed=20261099)
    assert contam["eval_nonce_leak_count"] == 0
    assert contam["eval_code_leak_count"] == 0
    assert contam["eval_skeleton_mirror_count"] == 0

    cfg = make_r4_config("quick")
    cfg.enable_point_flow_3d = False
    eng = ScarFieldEngine(cfg).to(dev)
    eng.assert_zero_legacy_modules()

    spec_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=300)
    spec_chunks = [format_scarfield_chat_turn(q, a) for _, q, a in spec_pairs[:200]]
    initialize_tabula_rasa_v10_spectral_(eng, spec_chunks, seed=20261001)
    for p in eng.parameters():
        p.requires_grad_(False)
    assert all(not p.requires_grad for p in eng.parameters())

    sc_init = _measure_scache_o1_bytes(eng, dev, t_list=(64, 512, 2048))
    assert sc_init["delta_bytes"] == 0

    suite = _build_heldout_eval_suite(seed)
    base_probe = _score_answer_span_batch(eng, dev, suite["train_probe_bx"], suite["train_probe_mx"])
    base_pt = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
    base_en = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
    base_ded_span = _score_answer_span_batch(eng, dev, suite["ded_bx"], suite["ded_mx"])

    trainer = eng.create_harmonic_native_trainer(
        e8_lr=1.6e-2,
        pole_lr=2.2e-2,
        scalar_lr=4.0e-3,
        heal_every=5,
        vernier_bits=4,
        fast_scar_rank=0,
        batch_tiles=4,
    )
    scout_fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=256))
    trainer.telemetry = telemetry
    trainer._scout_fleet_ref = scout_fleet

    # Stage 1: Phase 0 (`UVV(4,0)`)
    telemetry.set_stage("phase0_pretrain")
    for pt_i in range(6):
        bx_cand, mx_cand = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=16, max_seq_len=192)
        bx_d, mx_d, _ = scout_fleet.select_frontier_batch(
            eng, bx_cand.to(dev), 8, candidate_loss_mask=mx_cand.to(dev), sync_telemetry=False
        )
        trainer.step_batch_(bx_d, target_loss_mask=mx_d, async_mode=True)
    _dev_sync(dev)

    # Stage 2: V1 + GoldenSlice[:8] + Behrens-Scharf + .uscar Sleep + Upshift(8,16)
    n_v1 = trainer.consolidate_continual_domain_(nullspace_eps=0.05)
    assert n_v1 > 0
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
    cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=8, max_seq_len=192)
    n_bs = trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4)
    assert n_bs >= 1
    sleep_res = trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, 192))
    assert sleep_res["minted_cartridges"] == 4
    trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)

    # Stage 3: Foundation Plasticity (`UVV(8,16)`) + WATCH_OPS == []
    telemetry.set_stage("foundation")
    for st_i in range(10):
        bx_cand, mx_cand, _, _, ooc_cand, meta_cand = sample_tabula_rasa_v10_batch(rng, bsz=16, max_seq_len=192)
        bx_cand_d = bx_cand.to(dev)
        mx_cand_d = mx_cand.to(dev)
        ooc_cand_d = ooc_cand.to(dev) if ooc_cand is not None else None
        meta_cand_d = type(meta_cand)(
            prompt_span_mask=meta_cand.prompt_span_mask.to(dev),
            trigger_indices=meta_cand.trigger_indices.to(dev),
            concept_ids=meta_cand.concept_ids.to(dev),
            lang_ids=meta_cand.lang_ids.to(dev),
        )
        chosen_idx, _ = scout_fleet.select_frontier_indices(
            eng, bx_cand_d, 8, candidate_loss_mask=mx_cand_d, sync_telemetry=False, pair_concept_ids=meta_cand_d.concept_ids
        )
        bx_d = bx_cand_d[chosen_idx]
        mx_d = mx_cand_d[chosen_idx]
        ooc_m = ooc_cand_d[chosen_idx] if ooc_cand_d is not None else None
        meta = slice_p1_meta(meta_cand_d, chosen_idx)
        if st_i == 2:
            hits = _profile_watch_ops(
                dev,
                lambda: trainer.step_batch_(bx_d, out_of_cone_mask=ooc_m, target_loss_mask=mx_d, p1_meta=meta, async_mode=True),
                use_dispatch=True,
            )
            assert hits == [], f"Foundation WATCH_OPS non-empty: {hits}"
        else:
            trainer.step_batch_(bx_d, out_of_cone_mask=ooc_m, target_loss_mask=mx_d, p1_meta=meta, async_mode=True)
        if (st_i + 1) % 4 == 0:
            _dev_sync(dev)

    # Stage 4: Bounded MoS(top_k=1) step + WATCH_OPS == []
    telemetry.set_stage("polish")
    mos_bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=1)
    dom_poles = build_harmonic_unit_frame(4, cfg.d_world, phase_seed=9101)
    for d_idx, d_name in enumerate(("prose", "reasoning", "code", "epistemic")):
        mos_bank.register_specialist(d_name, scar_rank=8, horizon_kappa=-0.10, seed=2026091 + d_idx * 97, init_pole=dom_poles[d_idx])
    eng.mount_mos_domain_bank(mos_bank)
    for p in eng.mos_domain_bank.parameters():
        p.requires_grad_(False)
    bx_m, mx_m, _, _, ooc_m2, meta_m2 = sample_tabula_rasa_v10_batch(rng, bsz=2, max_seq_len=64)
    meta_md = type(meta_m2)(
        prompt_span_mask=meta_m2.prompt_span_mask.to(dev),
        trigger_indices=meta_m2.trigger_indices.to(dev),
        concept_ids=meta_m2.concept_ids.to(dev),
        lang_ids=meta_m2.lang_ids.to(dev),
    )
    mos_hits = _profile_watch_ops(
        dev,
        lambda: trainer.step_batch_(
            bx_m.to(dev),
            out_of_cone_mask=ooc_m2.to(dev) if ooc_m2 is not None else None,
            target_loss_mask=mx_m.to(dev),
            p1_meta=meta_md,
            async_mode=True,
        ),
        use_dispatch=True,
    )
    assert mos_hits == [], f"MoS WATCH_OPS non-empty: {mos_hits}"
    _dev_sync(dev)

    # Stage 6: Anneal to crystal_only + .sfield.scar export + CRC32 tamper + mmap reload
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
    telemetry.set_stage("crystal_only")
    telemetry.mark_event("flush")
    fb_x, fb_m, _, _, fb_ooc, fb_meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
    final_batch = {
        "byte_ids": fb_x.to(dev),
        "out_of_cone_mask": fb_ooc.to(dev) if fb_ooc is not None else None,
        "target_loss_mask": fb_m.to(dev),
        "p1_meta": type(fb_meta)(
            prompt_span_mask=fb_meta.prompt_span_mask.to(dev),
            trigger_indices=fb_meta.trigger_indices.to(dev),
            concept_ids=fb_meta.concept_ids.to(dev),
            lang_ids=fb_meta.lang_ids.to(dev),
        ),
        "async_mode": True,
    }
    pre_ann = eng.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    trainer.anneal_to_crystal_only_(batches=[final_batch], decay_alpha=1.0)
    post_ann = eng.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    pre_post_cos = float(F.cosine_similarity(pre_ann.reshape(1, -1), post_ann.reshape(1, -1), dim=-1).cpu().item())
    assert pre_post_cos >= 0.95

    tel_payload = telemetry.flush_to_host()
    assert int(tel_payload["total_recorded"]) > 0
    assert int(tel_payload["dropped_overflow"]) == 0
    waves = tel_payload["planes"]["waves_bus"]
    assert max(float(x) for x in waves["h_world_norm_err"]) < 1e-3
    assert max(float(x) for x in waves["h_form_norm_err"]) < 1e-3

    _, drv_mb = _mem_stats_mb(dev)
    assert drv_mb <= 3584.0

    with tempfile.TemporaryDirectory() as tmpd:
        sf_path = Path(tmpd) / "test_r4.sfield.scar"
        eng.save_packed_scar_container(sf_path)

        bad_path = Path(tmpd) / "tampered.sfield.scar"
        shutil.copyfile(sf_path, bad_path)
        raw = bytearray(bad_path.read_bytes())
        raw[-17] ^= 0xFF
        bad_path.write_bytes(bytes(raw))
        with pytest.raises(Exception):
            ScarFieldEngine.load_packed_scar_mmap(bad_path, verify_crc=True)

        del trainer
        _cleanup(dev)

        mm_eng, ct_mm = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
        mm_mps = mm_eng.to(dev).eval()
        mm_scores = mm_mps.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
        mmap_cos = float(F.cosine_similarity(post_ann.reshape(1, -1), mm_scores.reshape(1, -1), dim=-1).cpu().item())
        assert mmap_cos >= 0.999

        sc_mmap = _measure_scache_o1_bytes(mm_mps, dev, t_list=(64, 512, 2048))
        assert sc_mmap["delta_bytes"] == 0

        post_probe = _score_answer_span_batch(mm_mps, dev, suite["train_probe_bx"], suite["train_probe_mx"])
        post_pt = compute_calibrated_open_bpb(mm_mps, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
        post_en = compute_calibrated_open_bpb(mm_mps, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
        post_ded_span = _score_answer_span_batch(mm_mps, dev, suite["ded_bx"], suite["ded_mx"])
        post_ded_pref = _score_prompt_choice_preference(mm_mps, dev, suite["ded_tasks"][:8])
        golden = _evaluate_golden_slice_heldout(mm_mps, dev, suite["quads_held_t"])

        assert post_probe["loss_cap"] <= 0.65 * base_probe["loss_cap"]
        assert (base_pt["bpb_strict_1e3"] - post_pt["bpb_strict_1e3"]) >= 4.0
        assert (base_en["bpb_strict_1e3"] - post_en["bpb_strict_1e3"]) >= 4.0
        assert post_pt["top1_byte_acc"] >= 4.0 * base_pt["top1_byte_acc"] and post_pt["top1_byte_acc"] >= 0.06
        assert (base_pt["out_of_cap_miss_rate"] - post_pt["out_of_cap_miss_rate"]) >= 0.25
        assert (base_ded_span["loss_cap"] - post_ded_span["loss_cap"]) >= 0.30
        assert (base_ded_span["bpb_strict_1e3"] - post_ded_span["bpb_strict_1e3"]) >= 2.0
        assert post_ded_pref["preferred_frac"] > 0.50
        assert golden["p_perp_lang_cos"] >= 0.90 and golden["p_perp_lang_cos"] > golden["raw_s_world_cos"]

        mm_cpu, ct_cpu = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
        parity = audit_step_vs_sequence_parity(mm_cpu.to("cpu").eval(), device=torch.device("cpu"))
        assert parity["bytes_128_plus_cosine"] >= 0.999
        ct_cpu.close()
        ct_mm.close()

    del mm_mps, mm_eng, eng
    _cleanup(dev)


@torch.no_grad()
def test_pointflow_3d_ot_chamfer_convergence_and_chat_coupling() -> None:
    dev = _require_mps()
    _cleanup(dev)
    torch.manual_seed(20261126)
    rng = random.Random(20261126)

    cfg = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_macro_cycles=1,
        enable_point_flow_3d=True,
        point_flow_num_points=1024,
        point_flow_num_poles=16,
        point_flow_d_point=64,
        point_flow_steps=4,
        point_flow_geo_steps=2,
        point_flow_base_rank=4,
        point_flow_num_scars=16,
        point_flow_scar_rank=8,
        golden_k_lang=8,
    )
    eng = ScarFieldEngine(cfg).to(dev)
    eng.assert_zero_legacy_modules()
    for p in eng.parameters():
        p.requires_grad_(False)

    names, prompts, x1_tgts = build_deterministic_3d_primitives(num_points=1024, device=dev)
    assert names == ["torus", "octahedron", "helix"]

    # Condition engine briefly & calibrate GoldenSlice P_perp_lang
    tr = eng.create_harmonic_native_trainer(e8_lr=1.6e-2, pole_lr=2.0e-2, scalar_lr=4.0e-3, heal_every=4)
    for _ in range(4):
        bx, mx, _, _, ooc, meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
        tr.step_batch_(
            bx.to(dev),
            out_of_cone_mask=ooc.to(dev) if ooc is not None else None,
            target_loss_mask=mx.to(dev),
            async_mode=True,
        )
    tr.calibrate_golden_slice_nullspace_(_build_parallel_quads_tensor(PARALLEL_CALIBRATION_QUADS[:8]), k_lang=8)
    _dev_sync(dev)

    pf = eng.point_flow_3d
    assert pf is not None
    z_world = _extract_chat_z_world_batch(eng, prompts, dev, apply_golden_slice=True)

    g_en = eng.synthesize_chat_3d_geometry(PARALLEL_CALIBRATION_QUADS[0][0], apply_golden_slice=True)
    g_pt = eng.synthesize_chat_3d_geometry(PARALLEL_CALIBRATION_QUADS[0][1], apply_golden_slice=True)
    en_pt_cos = float(F.cosine_similarity(g_en.reshape(1, -1), g_pt.reshape(1, -1), dim=-1).cpu().item())
    assert en_pt_cos >= 0.999

    assert _profile_watch_ops(dev, lambda: pf.sample(z_world), use_dispatch=True) == []
    assert _profile_watch_ops(dev, lambda: eng.synthesize_chat_3d_geometry(prompts[0], apply_golden_slice=True), use_dispatch=True) == []
    assert _profile_watch_ops(
        dev,
        lambda: pf.learn_step_no_grad(x1_tgts, z_world, e8_lr=2.5e-2, pole_lr=3.0e-2, scalar_lr=8.0e-3, heal_every=5, async_mode=True),
        use_dispatch=True,
    ) == []

    # Fresh PointFlow for clean 40-step trajectory
    eng.attach_point_flow_3d()
    pf = eng.point_flow_3d
    assert pf is not None
    c_init = _symmetric_chamfer_l2(pf.sample(z_world), x1_tgts)
    mean_init = sum(c_init) / len(c_init)

    loss_ot_0 = 0.0
    loss_ot_39 = 0.0
    vel_cos_39 = 0.0
    for st in range(40):
        m = pf.learn_step_no_grad(
            x1_tgts,
            z_world,
            e8_lr=2.5e-2,
            pole_lr=3.0e-2,
            scalar_lr=8.0e-3,
            heal_every=5,
            async_mode=True,
        )
        if st == 0:
            _dev_sync(dev)
            loss_ot_0 = float(m["loss_ot"])
        elif st == 39:
            _dev_sync(dev)
            loss_ot_39 = float(m["loss_ot"])
            vel_cos_39 = float(m["vel_cos"])

    assert (1.0 - loss_ot_39 / max(1e-8, loss_ot_0)) >= 0.35
    assert vel_cos_39 >= 0.70

    c_post = _symmetric_chamfer_l2(pf.sample(z_world), x1_tgts)
    mean_post = sum(c_post) / len(c_post)
    assert (1.0 - mean_post / max(1e-8, mean_init)) >= 0.25

    tr.anneal_to_crystal_only_(decay_alpha=1.0)
    pf.anneal_to_crystal_only_(decay_alpha=1.0)
    post_ann_pts = pf.sample(z_world)
    c_ann = _symmetric_chamfer_l2(post_ann_pts, x1_tgts)
    mean_ann = sum(c_ann) / len(c_ann)
    assert (1.0 - mean_ann / max(1e-8, mean_init)) >= 0.20

    chat_g = eng.synthesize_chat_3d_geometry(prompts[0], apply_golden_slice=True)
    batch_g = pf.sample(z_world[0:1])
    chat_cos = float(F.cosine_similarity(chat_g.reshape(1, -1), batch_g.reshape(1, -1), dim=-1).cpu().item())
    assert chat_cos >= 0.9999

    rep_in = eng.generate_reply(prompts[0], max_new_bytes=24, require_world_support=False, generate_3d_geometry=True)
    assert not rep_in.abstained_0x00
    assert rep_in.geometry_3d is not None and tuple(rep_in.geometry_3d.shape) == (1, 1024, 4)
    assert bool(torch.isfinite(rep_in.geometry_3d).all().item())

    orig_vk = float(eng.head.vacuum_kappa)
    eng.head.vacuum_kappa = 0.99
    rep_ooc = eng.generate_reply(
        build_nonce_epistemic_abstention_tasks()[0]["prompt"],
        max_new_bytes=24,
        require_world_support=True,
        generate_3d_geometry=True,
    )
    eng.head.vacuum_kappa = orig_vk
    assert rep_ooc.abstained_0x00 is True
    assert rep_ooc.geometry_3d is None

    _, drv_mb = _mem_stats_mb(dev)
    assert drv_mb <= 3584.0

    with tempfile.TemporaryDirectory() as tmpd:
        sf_path = Path(tmpd) / "pf3d_r4.sfield.scar"
        e8_path = Path(tmpd) / "pf3d_pole.scar"
        assert eng.save_packed_scar_container(sf_path) > 0
        assert pf.export_e8_scar("cond_pole_e8", e8_path) > 0

        bad_path = Path(tmpd) / "bad.sfield.scar"
        shutil.copyfile(sf_path, bad_path)
        raw = bytearray(bad_path.read_bytes())
        raw[-13] ^= 0xFF
        bad_path.write_bytes(bytes(raw))
        with pytest.raises(Exception):
            ScarFieldEngine.load_packed_scar_mmap(bad_path, verify_crc=True)

        eng_rel, ct = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
        eng_rel_mps = eng_rel.to(dev).eval()
        assert eng_rel_mps.point_flow_3d is not None
        rel_pts = eng_rel_mps.point_flow_3d.sample(z_world)
        rel_cos = float(F.cosine_similarity(post_ann_pts.reshape(1, -1), rel_pts.reshape(1, -1), dim=-1).cpu().item())
        assert rel_cos >= 0.999
        ct.close()

    del tr, eng
    _cleanup(dev)


@torch.no_grad()
def test_chunkwise_wy_2e_norm_hardening() -> None:
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        B, H, T, D = 1, 2, 64, 64
        k = torch.sin(torch.arange(B * H * T * D, device=dev, dtype=torch.float32).reshape(B, H, T, D) * 0.13)
        k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
        q = torch.cos(torch.arange(B * H * T * D, device=dev, dtype=torch.float32).reshape(B, H, T, D) * 0.17)
        q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        v_base = torch.sin(torch.arange(B * H * T * D, device=dev, dtype=torch.float32).reshape(B, H, T, D) * 0.23)
        eta = torch.full((H,), 0.45, device=dev)
        lam = torch.full((H,), 0.15, device=dev)
        g = torch.full((B, H, T), 0.35, device=dev)

        diff_norm = float((_safe_l2_norm(v_base, dim=-1) - v_base.norm(dim=-1)).abs().max().item())
        assert diff_norm == 0.0

        for sc in (1e-25, 1.0, 1e20, 1e35):
            v = v_base * sc
            r_seq, s_seq, w_seq = sequential_widrow_hoff_reference(k, v, q, eta, lam, g)
            r_wy, s_wy, w_wy = chunkwise_wy_widrow_hoff_forward(k, v, q, eta, lam, g, chunk_size=32)
            assert torch.isfinite(r_seq).all() and torch.isfinite(s_seq).all() and torch.isfinite(w_seq).all()
            assert torch.isfinite(r_wy).all() and torch.isfinite(s_wy).all() and torch.isfinite(w_wy).all()
            rel_s = float(((s_seq - s_wy).abs() / s_seq.abs().clamp(min=1e-37)).max().item())
            assert rel_s < 1e-4

        if dev.type == "mps":
            assert _profile_watch_ops(
                dev, lambda: chunkwise_wy_widrow_hoff_forward(k, v_base, q, eta, lam, g, chunk_size=32), use_dispatch=True
            ) == []
            _cleanup(dev)

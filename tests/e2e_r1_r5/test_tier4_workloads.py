"""Tier 4: Real-world end-to-end application workloads on MPS & CPU (8 tests)."""

from __future__ import annotations

import gc
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.e2e_r1_r5.conftest import (
    GLOBAL_AGENTS_PATH,
    REPO_AGENTS_PATH,
    REPO_ROOT,
    agents_scache_o1_policy_ok,
    assert_driver_memory_bounded,
    assert_scache_o1_bytes,
    cosine_similarity_flat,
    find_r3_report_doc,
    find_r4_peer_review_doc,
    find_r5_plan_doc,
    get_active_py_files,
    harmonic_byte_sequence,
    harmonic_unit_tensor,
    has_mps_word,
    mps_subprocess_env,
    profile_watch_ops_dispatch,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_layers,
    scan_hot_paths_for_float64,
    scan_hot_paths_for_syncs,
    sha256_file,
)

pytestmark = pytest.mark.tier4


def test_t4_01_governance_post_purge_zero_autograd_zero_sync_zero_gaussian_audit(
    repo_root: Path,
) -> None:
    """Workload 1 (F01+F02+F03): Full Post-Purge Governance, Zero-Autograd, Zero-Sync, Zero-Gaussian Audit."""
    assert sha256_file(GLOBAL_AGENTS_PATH) == sha256_file(REPO_AGENTS_PATH)
    agents_txt = REPO_AGENTS_PATH.read_text(encoding="utf-8")
    o1_ok, o1_reason = agents_scache_o1_policy_ok(agents_txt)
    assert o1_ok, o1_reason
    assert (".item()" in agents_txt) and ("loss.backward()" in agents_txt)
    assert "scar_field/point_scar_flow.py" in agents_txt

    for legacy_dir in ("archive", "huggingface_space", "webgpu_dist", "models", "results", "scar_field/webgpu", "scar_cache/webgpu"):
        assert not (repo_root / legacy_dir).exists()

    all_py = get_active_py_files(
        repo_root,
        packages=("scar_field", "scar_cache", "scar_codec", "scar_native", "mixture_of_scars", "scripts", "examples", "adversarial"),
    )
    assert scan_files_for_gaussians(all_py) == []
    assert scan_files_for_autograd(all_py) == []

    pkg_py = get_active_py_files(repo_root)
    assert scan_files_for_legacy_layers(pkg_py) == []
    assert scan_hot_paths_for_syncs(pkg_py) == []
    assert scan_hot_paths_for_float64(pkg_py) == []


def test_t4_02_multiscale_scache_mos_gate_o1_lifecycle_mps(mps_device: torch.device) -> None:
    """Workload 2 (F02+F07+F12): Multi-Scale SCache O(1) Memory Lifecycle (T=64..2048, > 34.8 KB)."""
    from scar_cache import SurpriseGatedAnomalySCache
    from scar_cache.core import SCache
    from scar_cache.mos import MixtureOfScarsGate
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    sc = SCache(slot_dim=128, mode="hybrid").to(mps_device)
    assert_scache_o1_bytes(
        lambda t: (
            sc.reset_scars(),
            sc.record_scar(
                harmonic_unit_tensor((max(1, t // 64), 8, 128), device=mps_device, seed_offset=1),
                harmonic_unit_tensor((max(1, t // 64), 8, 128), device=mps_device, seed_offset=2) * 0.1,
            ),
            sc.memory_bytes,
        )[-1],
        lengths=(64, 512, 2048),
        min_bytes=34816,
    )

    ms = MultiSlotSCache(slot_dim=64, num_slots=16, use_delta_rule=True).to(mps_device)
    assert_scache_o1_bytes(
        lambda t: (
            ms.reset_scars(),
            ms.write_chunk_key_value(
                harmonic_unit_tensor((1, t, 64), device=mps_device, seed_offset=12),
                harmonic_unit_tensor((1, t, 64), device=mps_device, seed_offset=13),
            ),
            ms.memory_bytes,
        )[-1],
        lengths=(64, 512, 2048),
        min_bytes=34816,
    )
    k_target = harmonic_unit_tensor((64,), device=mps_device, seed_offset=10)
    v_target = harmonic_unit_tensor((64,), device=mps_device, seed_offset=11)
    ms.reset_scars()
    ms.write_key_value(k_target, v_target, slot_index=0)
    assert cosine_similarity_flat(ms.read_key(k_target, slot_index=0), v_target) >= 0.90

    gate = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=8).to(mps_device)
    assert_scache_o1_bytes(
        lambda t: (gate(harmonic_unit_tensor((1, t, 64), device=mps_device, seed_offset=15)), gate.total_bytes)[-1],
        lengths=(64, 512, 2048),
        min_bytes=34816,
    )

    sg = SurpriseGatedAnomalySCache(channels=128, num_slots=64, ring_len=64)
    assert_scache_o1_bytes(
        lambda t: (
            [sg.ingest(harmonic_unit_tensor((128,), seed_offset=i + 1), i) for i in range(0, t, 32)],
            sg.physical_bytes(),
        )[-1],
        lengths=(64, 512, 2048),
        min_bytes=34816,
    )

    for kw in (
        dict(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2, enable_multihop_buses=True, scache_state_dtype="float32"),
        dict(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2, enable_multihop_buses=True, scache_state_dtype="float16", scache_w_fast_quant_mode="int8"),
    ):
        eng = ScarFieldEngine(ScarFieldConfig(**kw)).to(mps_device)
        st = eng.init_state(1, device=mps_device)
        b0 = st.total_state_bytes
        assert b0 > 34816
        for t_blk in (64, 512, 2048):
            bx = harmonic_byte_sequence(1, 64, device=mps_device, seed_offset=t_blk)
            st = eng.forward_sequence(bx, state=st, record_inversion_trace=False)["state"]
            assert st.total_state_bytes == b0
    assert_driver_memory_bounded(mps_device)


def test_t4_03_full_mps_vs_cpu_math_anneal_and_sfield_scar_roundtrip(
    mps_device: torch.device, tmp_path: Path
) -> None:
    """Workload 3 (F03+F04+F05+F06+F08): Full MPS-vs-CPU Math, UVV Anneal & .sfield.scar Mmap Roundtrip."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, enable_f2_coalescence=True, wy_chunk_size=16
    )
    eng_cpu = ScarFieldEngine(cfg)
    eng_mps = ScarFieldEngine(cfg).to(mps_device)
    eng_mps.load_state_dict(eng_cpu.state_dict())

    bx_cpu = harmonic_byte_sequence(2, 48, device="cpu", seed_offset=30)
    out_cpu = eng_cpu.forward_sequence(bx_cpu, record_inversion_trace=False)
    out_mps = eng_mps.forward_sequence(bx_cpu.to(mps_device), record_inversion_trace=False)
    assert cosine_similarity_flat(out_cpu["scores"], out_mps["scores"]) >= 0.9999

    tr = eng_mps.create_harmonic_native_trainer(e8_lr=1.6e-2, pole_lr=2.0e-2, heal_every=2)
    tr.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=8)
    for s in range(4):
        tr.step_batch_(harmonic_byte_sequence(4, 32, device=mps_device, seed_offset=31 + s), async_mode=True)
    tr.anneal_to_crystal_only_(
        batches=[harmonic_byte_sequence(4, 32, device=mps_device, seed_offset=39)], decay_alpha=1.0
    )

    probe = harmonic_byte_sequence(2, 32, device=mps_device, seed_offset=40)
    live_scores = eng_mps.forward_sequence(probe, record_inversion_trace=False)["scores"]
    scar_path = tmp_path / "mps_roundtrip.sfield.scar"
    eng_mps.save_packed_scar_container(scar_path)

    eng_reloaded, container = ScarFieldEngine.load_packed_scar_mmap(scar_path, verify_crc=True)
    try:
        mmap_scores = eng_reloaded.to(mps_device).forward_sequence(probe, record_inversion_trace=False)["scores"]
    finally:
        container.close()
    assert cosine_similarity_flat(live_scores, mmap_scores) >= 0.999


def test_t4_04_r3_smoke_mps_benchmarks_and_committed_r3_doc(
    repo_root: Path, tmp_path: Path
) -> None:
    """Workload 4 (F12+F14): R3 Live MPS Smoke Benchmark Suite + Committed R3 Explored/Unexplored Report."""
    out_json = tmp_path / "r3_smoke_t4.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "benchmark_m_bench_r3_r5_mps.py"),
            "--suite",
            "smoke",
            "--device",
            "mps",
            "--out-json",
            str(out_json),
        ],
        cwd=str(repo_root),
        env=mps_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr
    live = json.loads(out_json.read_text(encoding="utf-8"))
    assert has_mps_word(live["meta"]["device"])
    for sec in ("smoke_tier1", "smoke_tier2", "smoke_pointflow", "smoke_substrate", "smoke_unexplored", "smoke_r5"):
        assert sec in live
    assert live["smoke_pointflow"]["PF1_scaling"][0]["watch_ops"] == []
    for r5_grp in live["smoke_r5"].values():
        assert r5_grp["B1_strided_async_8"]["scache_delta_bytes"] == 0

    r3_doc = find_r3_report_doc(repo_root)
    assert r3_doc is not None
    txt_l = r3_doc.read_text(encoding="utf-8").lower()
    assert has_mps_word(txt_l) and "8.494" in txt_l and "u1" in txt_l and "u6" in txt_l


def test_t4_05_r4_live_mps_dry_run_training_telemetry_and_mmap_eval(
    repo_root: Path, tmp_path: Path
) -> None:
    """Workload 5 (F10+F11+F13): R4 Live MPS --dry-run Training + Telemetry + Mmap Reload + Audit Doc."""
    from scar_field.engine import ScarFieldEngine
    from scar_field.tabula_rasa_v10_curriculum import assert_zero_eval_contamination

    assert assert_zero_eval_contamination(n_samples=300, seed=20261099)["eval_nonce_leak_count"] == 0

    out_dir = tmp_path / "r4_dry"
    res_json = tmp_path / "r4_dry_audit.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "colab_train_scar_field_v11_harmonic_tabula_rasa.py"),
            "--dry-run",
            "--skip-wikimedia",
            "--device",
            "mps",
            "--telemetry-mode",
            "strided_async",
            "--telemetry-stride",
            "2",
            "--out-dir",
            str(out_dir),
            "--results-json",
            str(res_json),
        ],
        cwd=str(repo_root),
        env=mps_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "DONE.flag").read_text(encoding="utf-8").strip() == "OK"
    scar_path = out_dir / "scarfield_v11_1_harmonic.sfield.scar"
    assert scar_path.is_file() and res_json.is_file()

    eng, mm = ScarFieldEngine.load_packed_scar_mmap(scar_path, verify_crc=True)
    try:
        st = eng.init_state(1, device="cpu")
        b0 = st.total_state_bytes
        for off in (0, 64):
            st = eng.forward_sequence(
                harmonic_byte_sequence(1, 64, device="cpu", seed_offset=off),
                state=st,
                record_inversion_trace=False,
            )["state"]
            assert st.total_state_bytes == b0
    finally:
        mm.close()

    doc_path = find_r4_peer_review_doc(repo_root)
    assert doc_path is not None
    doc_txt = doc_path.read_text(encoding="utf-8").lower()
    assert not re.search(r"verdict\s*:\s*(?:request_changes|fail)\b", doc_txt)


def test_t4_06_pointflow_3d_chat_coupling_ot_learn_and_0x00_abstention_mps(
    mps_device: torch.device, tmp_path: Path
) -> None:
    """Workload 6 (F01+F08+F10+F13): PointScarFlow 3D OT Convergence, Chat Coupling, Mmap & 0x00 Abstention."""
    from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
    from scar_field.anti_memorization_eval import build_nonce_epistemic_abstention_tasks
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scripts.run_m_bench_r4_learning_3d_mps import (
        _extract_chat_z_world_batch,
        _symmetric_chamfer_l2,
        build_deterministic_3d_primitives,
    )

    eng = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64,
            d_world=64,
            d_bus=64,
            d_key=64,
            enable_point_flow_3d=True,
            point_flow_num_points=256,
            point_flow_num_poles=8,
            point_flow_steps=2,
            point_flow_geo_steps=1,
        )
    ).to(mps_device)
    assert all(not p.requires_grad for p in eng.parameters())

    tr = eng.create_harmonic_native_trainer()
    seqs = [[list(s.encode("utf-8"))[:48] for s in q] for q in PARALLEL_CALIBRATION_QUADS[:6]]
    q_t = torch.full((len(seqs), 4, 48), 32, dtype=torch.long, device=mps_device)
    for ci, q in enumerate(seqs):
        for li, bs in enumerate(q):
            q_t[ci, li, : len(bs)] = torch.tensor(bs[:48], dtype=torch.long, device=mps_device)
    tr.calibrate_golden_slice_nullspace_(q_t, k_lang=8)

    pf = eng.point_flow_3d
    assert pf is not None
    _, prompts, x1_tgts = build_deterministic_3d_primitives(256, device=mps_device)
    z_world = _extract_chat_z_world_batch(eng, prompts, mps_device, apply_golden_slice=True)

    chamfer_init = sum(_symmetric_chamfer_l2(pf.sample(z_world), x1_tgts)) / 3.0
    losses = []
    for _ in range(20):
        md = pf.learn_step_no_grad(x1_tgts, z_world, e8_lr=2.5e-2, pole_lr=3.0e-2, scalar_lr=8.0e-3, async_mode=True).flush_host()
        losses.append(md["loss_ot"])
    chamfer_post = sum(_symmetric_chamfer_l2(pf.sample(z_world), x1_tgts)) / 3.0
    assert losses[-1] < losses[0] * 0.75 and chamfer_post < chamfer_init

    pf.anneal_to_crystal_only_()
    sf_path = tmp_path / "chat_3d.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    eng_mm, mm = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        eng_mm = eng_mm.to(mps_device)
        chat_g = eng_mm.synthesize_chat_3d_geometry(prompts[0], apply_golden_slice=True)
        batch_g = eng_mm.point_flow_3d.sample(_extract_chat_z_world_batch(eng_mm, [prompts[0]], mps_device, apply_golden_slice=True))
        assert cosine_similarity_flat(chat_g, batch_g) >= 0.9999

        eng_mm.head.vacuum_kappa = 0.99
        rep_ooc = eng_mm.generate_reply(
            build_nonce_epistemic_abstention_tasks()[0]["prompt"],
            max_new_bytes=16,
            require_world_support=True,
            generate_3d_geometry=True,
        )
        assert rep_ooc.abstained_0x00 is True and rep_ooc.geometry_3d is None
    finally:
        mm.close()
    assert profile_watch_ops_dispatch(mps_device, lambda: pf.sample(z_world)) == []


def test_t4_07_r5_4plane_telemetry_live_mps_overhead_flush_and_plan(
    repo_root: Path, mps_device: torch.device
) -> None:
    """Workload 7 (F11+F14): R5 4-Plane Telemetry Live mps:0 Overhead (< 5%), Warm Flush (< 2 ms) & Plan Doc."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    plan_doc = find_r5_plan_doc(repo_root)
    assert plan_doc is not None
    plan_txt = plan_doc.read_text(encoding="utf-8")
    assert "-1.70%" in plan_txt and "-3.67%" in plan_txt

    bx = harmonic_byte_sequence(4, 96, device=mps_device, seed_offset=50)
    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=1)
    ).to(mps_device)
    tr = eng.create_harmonic_native_trainer(heal_every=0)
    tel_off = TelemetryCollector(TelemetryConfig(mode="off", stride=8))
    tel_sa = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8))

    # Full round-robin & thermal warmup across all E8/Vernier updaters before timing
    tr.telemetry = tel_off
    for _ in range(6):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()

    tel_sa._ensure_device_buffers(mps_device)
    tr.telemetry = tel_sa
    n_rr = max(6, len(tr.e8_updaters))
    for wi in range(n_rr):
        tr.step_count = wi * 8
        tr.step_batch_(bx, async_mode=True)
    for si in (1, 2):
        tr.step_count = si
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    _ = tel_sa.flush_to_host()

    def timed_step(tel: TelemetryCollector, step_count: int) -> float:
        tr.telemetry = tel
        tr.step_count = step_count
        torch.mps.synchronize()
        t0 = time.perf_counter()
        tr.step_batch_(bx, async_mode=True)
        torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    perms = (
        ("off", "nt", "tk"),
        ("nt", "tk", "off"),
        ("tk", "off", "nt"),
        ("tk", "nt", "off"),
        ("nt", "off", "tk"),
        ("off", "tk", "nt"),
    ) * 3
    off_ms, nt_ms, tk_ms = [], [], []
    for idx, order in enumerate(perms):
        if idx > 0 and idx % 6 == 0:
            gc.collect()
            torch.mps.empty_cache()
        vals: dict[str, float] = {}
        for arm in order:
            arm_rec0 = tel_sa._total_recorded
            if arm == "off":
                vals["off"] = timed_step(tel_off, 1)
                assert tel_sa._total_recorded == arm_rec0
            elif arm == "nt":
                vals["nt"] = timed_step(tel_sa, 1)
                assert tel_sa._total_recorded == arm_rec0
            else:
                vals["tk"] = timed_step(tel_sa, 8)
                assert tel_sa._total_recorded == arm_rec0 + 1
        off_ms.append(vals["off"])
        nt_ms.append(vals["nt"])
        tk_ms.append(vals["tk"])

    nt_med_ratio = statistics.median(nt / max(o, 1e-9) for nt, o in zip(nt_ms, off_ms))
    tk_med_ratio = statistics.median(tk / max(o, 1e-9) for tk, o in zip(tk_ms, off_ms))
    overhead = ((7.0 * nt_med_ratio + 1.0 * tk_med_ratio) / 8.0) - 1.0
    assert overhead < 0.05, (
        f"strided_async overhead {overhead * 100:.2f}% >= 5% "
        f"(nt_med_ratio={nt_med_ratio:.4f}, tk_med_ratio={tk_med_ratio:.4f}, "
        f"off={off_ms}, nt={nt_ms}, tk={tk_ms})"
    )

    assert tel_sa._ring_packed is not None
    assert tel_sa._ring_packed.nbytes == 135168
    tr.telemetry = tel_sa
    rec_burst = tel_sa._total_recorded
    for bi in range(8):
        tr.step_count = bi
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    assert tel_sa._total_recorded == rec_burst + 1
    _ = tel_sa.flush_to_host()
    warm_flush_samples = []
    for _ in range(5):
        tel_sa.mark_event("flush")
        tr.step_batch_(bx, async_mode=True)
        torch.mps.synchronize()
        _ = tel_sa.snapshot_dict(last_n=1)
        t0 = time.perf_counter()
        payload = tel_sa.flush_to_host()
        warm_flush_samples.append((time.perf_counter() - t0) * 1000.0)
        assert payload["count"] >= 1
    assert statistics.median(warm_flush_samples) < 2.0, f"warm flush {warm_flush_samples} >= 2.0 ms"
    rec_before = tel_sa._total_recorded
    tr.step_count = 56
    hits_tick = profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True))
    assert hits_tick == [], f"tick step watch ops: {hits_tick}"
    assert tel_sa._total_recorded == rec_before + 1
    tr.step_count = 57
    hits_nontick = profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True))
    assert hits_nontick == [], f"non-tick step watch ops: {hits_nontick}"
    assert tel_sa._total_recorded == rec_before + 1
    assert_driver_memory_bounded(mps_device)


def test_t4_08_canonical_section42_synergy_end_to_end_mps(
    mps_device: torch.device,
) -> None:
    """Workload 8 (F08+F09+F10+F11): §4.2 Canonical Synergy End-to-End on mps:0."""
    from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
    from scar_field.batched_super_fleet import BatchedScarFieldSuperEngine
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.s1_scouts import System1CorpusScoutFleet, compute_ghost_jump_antiloop_loss
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, scout_g0_theta=0.22, antiloop_weight=0.05
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=1).to(mps_device)
    bank.register_specialist("science", scar_rank=4)
    eng.mount_mos_domain_bank(bank)

    tr = eng.create_harmonic_native_trainer()
    fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    tr._scout_fleet_ref = fleet
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    tr.telemetry = tel

    seqs = [[list(s.encode("utf-8"))[:48] for s in q] for q in PARALLEL_CALIBRATION_QUADS[:6]]
    q_t = torch.full((len(seqs), 4, 48), 32, dtype=torch.long, device=mps_device)
    for ci, q in enumerate(seqs):
        for li, bs in enumerate(q):
            q_t[ci, li, : len(bs)] = torch.tensor(bs[:48], dtype=torch.long, device=mps_device)
    tr.calibrate_golden_slice_nullspace_(q_t, k_lang=4)

    cands = harmonic_byte_sequence(8, 24, device=mps_device, seed_offset=64)
    sel, _, _ = fleet.select_frontier_batch(eng, cands, batch_size=4, sync_telemetry=False)
    tr.calibrate_behrens_scharf_from_batch_(sel, subspace_rank=4)
    sleep_res = tr.sleep_consolidate_and_mint_uscar_([("science", sel[:2], None)], rank=4)
    assert sleep_res["minted_cartridges"] == 1

    out = eng.forward_sequence(sel, record_inversion_trace=False)
    assert torch.isfinite(compute_ghost_jump_antiloop_loss(out["h_world"], sel))

    super_eng = BatchedScarFieldSuperEngine(eng, num_replicas=2)
    bout = super_eng.forward_sequence_batched(torch.stack([sel[:2], sel[2:4]], dim=0))
    assert torch.isfinite(bout["scores"]).all()

    md = tr.step_batch_(sel[:2], async_mode=True).flush_host()
    assert np.isfinite(md["loss_cap"]) and np.isfinite(md["loss_antiloop"])
    torch.mps.synchronize()
    payload = tel.flush_to_host()
    assert payload["count"] == 1 and "model_reflex" in payload["planes"]
    assert_driver_memory_bounded(mps_device)

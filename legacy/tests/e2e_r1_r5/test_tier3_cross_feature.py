"""Tier 3: Pairwise cross-feature integration tests (16 tests across F01-F14)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.e2e_r1_r5.conftest import (
    GLOBAL_AGENTS_PATH,
    REPO_AGENTS_PATH,
    REPO_ROOT,
    assert_scache_o1_bytes,
    cosine_similarity_flat,
    find_r3_report_doc,
    find_r5_plan_doc,
    function_has_sequential_token_or_batch_loops,
    get_active_py_files,
    harmonic_byte_sequence,
    harmonic_matrix_np,
    harmonic_unit_tensor,
    has_mps_word,
    profile_watch_ops_dispatch,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_layers,
    scan_hot_paths_for_syncs,
    sha256_file,
)

pytestmark = pytest.mark.tier3


def test_t3_01_f01_f02_agents_parity_zero_autograd_zero_sync_ast(repo_root: Path) -> None:
    assert sha256_file(GLOBAL_AGENTS_PATH) == sha256_file(REPO_AGENTS_PATH)
    files = get_active_py_files(repo_root)
    assert scan_files_for_gaussians(files) == []
    assert scan_files_for_autograd(files) == []
    assert scan_files_for_legacy_layers(files) == []
    assert scan_hot_paths_for_syncs(files) == []


def test_t3_02_f02_f07_scache_multislot_mos_gate_and_engine_v1_v2_o1_mps(
    mps_device: torch.device,
) -> None:
    from scar_cache.core import SCache
    from scar_cache.mos import MixtureOfScarsGate
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    c = SCache(slot_dim=128).to(mps_device)
    ms = MultiSlotSCache(slot_dim=64, num_slots=16).to(mps_device)
    gate = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=4).to(mps_device)
    eng = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64,
            d_world=64,
            d_bus=64,
            d_key=64,
            scache_state_dtype="float16",
            scache_w_fast_quant_mode="int8",
        )
    ).to(mps_device)

    def measure_all(t_len: int) -> int:
        c.reset_scars()
        ms.reset_scars()
        st = eng.init_state(1, device=mps_device)
        for off in range(0, t_len, 64):
            s = harmonic_unit_tensor((1, 8, 128), device=mps_device, seed_offset=off)
            c.record_scar(s, s * 0.05)
            k = harmonic_unit_tensor((1, 16, 64), device=mps_device, seed_offset=off + 1)
            ms.write_chunk_key_value(k, k)
            _ = gate(harmonic_unit_tensor((1, 16, 64), device=mps_device, seed_offset=off + 2))
            bx = harmonic_byte_sequence(1, 64, device=mps_device, seed_offset=off)
            st = eng.forward_sequence(bx, state=st, record_inversion_trace=False)["state"]
        return c.memory_bytes + ms.memory_bytes + gate.total_bytes + st.total_state_bytes

    assert_scache_o1_bytes(measure_all, lengths=(64, 512, 2048), min_bytes=34816)


def test_t3_03_f03_f05_e8_cayley_scache_forward_mps_vs_cpu(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=2, enable_multihop_buses=True
    )
    eng_cpu = ScarFieldEngine(cfg)
    eng_mps = ScarFieldEngine(cfg).to(mps_device)
    eng_mps.load_state_dict(eng_cpu.state_dict())

    bx_cpu = harmonic_byte_sequence(2, 48, device="cpu", seed_offset=3)
    out_cpu = eng_cpu.forward_sequence(bx_cpu, record_inversion_trace=False)
    out_mps = eng_mps.forward_sequence(bx_cpu.to(mps_device), record_inversion_trace=False)
    assert out_mps["scores"].device.type == "mps"
    assert cosine_similarity_flat(out_cpu["scores"], out_mps["scores"]) >= 0.9999
    assert cosine_similarity_flat(out_cpu["bus_ctx"], out_mps["bus_ctx"]) >= 0.9999


def test_t3_04_f04_f05_f2_coalescence_into_chunkwise_wy_bus_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.byte_shock_simplex import ByteShockFrontEnd
    from scar_field.proper_time_bus import ChannelSelectiveKalmanScarBus

    fe_cpu = ByteShockFrontEnd(64, 64, enable_f2_coalescence=True)
    bus_cpu = ChannelSelectiveKalmanScarBus(64, 64, 64, 64, wy_chunk_size=16)
    fe_mps = ByteShockFrontEnd(64, 64, enable_f2_coalescence=True).to(mps_device)
    bus_mps = ChannelSelectiveKalmanScarBus(64, 64, 64, 64, wy_chunk_size=16).to(mps_device)
    fe_mps.load_state_dict(fe_cpu.state_dict())
    bus_mps.load_state_dict(bus_cpu.state_dict())

    bx_cpu = harmonic_byte_sequence(2, 64, device="cpu", seed_offset=4)
    hf_c, hw_c, su_c = fe_cpu(bx_cpu)
    ctx_c, _, _, _ = bus_cpu.forward_sequence(hf_c, hw_c, su_c, byte_ids=bx_cpu)

    bx_mps = bx_cpu.to(mps_device)
    hf_m, hw_m, su_m = fe_mps(bx_mps)
    ctx_m, _, _, _ = bus_mps.forward_sequence(hf_m, hw_m, su_m, byte_ids=bx_mps)
    assert ctx_m.device.type == "mps"
    assert cosine_similarity_flat(ctx_c, ctx_m) >= 0.9999
    assert profile_watch_ops_dispatch(
        mps_device, lambda: bus_mps.forward_sequence(hf_m, hw_m, su_m, byte_ids=bx_mps)
    ) == []


def test_t3_05_f05_f06_reverse_wy_adjoint_plus_mps_e8_linalg_step(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, wy_chunk_size=16)
    eng = ScarFieldEngine(cfg).to(mps_device)
    tr = eng.create_harmonic_native_trainer(heal_every=2)
    bx = harmonic_byte_sequence(2, 32, device=mps_device, seed_offset=5)
    for _ in range(2):
        md = tr.step_batch_(bx, async_mode=True).flush_host()
        assert np.isfinite(md["loss_cap"])
    assert profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True)) == []
    assert function_has_sequential_token_or_batch_loops(
        REPO_ROOT / "scar_field" / "harmonic_native_learning.py",
        "ScarFieldHarmonicNativeTrainer._credit_bus_joint_o1_",
    ) == []


def test_t3_06_f08_f03_uvv_ternary_scars_plus_crystal_only_to_sfield_scar_mps(
    mps_device: torch.device, tmp_path: Path
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer(e8_lr=2.0e-2, pole_lr=2.0e-2)
    tr.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=8)
    bx = harmonic_byte_sequence(4, 32, device=mps_device, seed_offset=6)
    for _ in range(3):
        tr.step_batch_(bx, async_mode=True)
    tr.anneal_to_crystal_only_(batches=[bx], decay_alpha=1.0)

    probe = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=7)
    live_scores = eng.forward_sequence(probe, record_inversion_trace=False)["scores"]
    p = tmp_path / "annealed.sfield.scar"
    eng.save_packed_scar_container(p)
    eng_loaded, mm = ScarFieldEngine.load_packed_scar_mmap(p, verify_crc=True)
    try:
        mmap_scores = eng_loaded.to(mps_device).forward_sequence(probe, record_inversion_trace=False)["scores"]
    finally:
        mm.close()
    assert cosine_similarity_flat(live_scores, mmap_scores) >= 0.999


def test_t3_07_f09_f05_symplectic_u_perp_v_plus_pole_updater_cayley_flow_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.cayley_geodesic import ReversibleSymplecticCayleyFlow
    from scar_field.harmonic_native_learning import SphericalPoleGeodesicUpdater

    flow = ReversibleSymplecticCayleyFlow(64, 64, 64, base_rank=4, num_scars=8).to(mps_device)
    pole_upd = SphericalPoleGeodesicUpdater(flow.gen_form.scar_poles, momentum=0.85)
    with torch.no_grad():
        pole_upd.step_tangent_(
            harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=8) * 0.1, lr=0.02
        )
    hf0 = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=9)
    hw0 = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=10)
    bc = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=11)
    u, v = flow.gen_form(hf0, bc, tau_scalar=1.0)
    dot = (u[..., 4:] * v[..., 4:]).sum(dim=-2).abs().max().item()
    hf1, hw1 = flow.forward(hf0, hw0, bc, num_steps=4)
    hf_r, _ = flow.invert_flow(hf1, hw1, bc, num_steps=4)
    assert (hf_r - hf0).abs().max().item() < 1e-4
    assert dot < 1e-4


def test_t3_08_f10_f07_s1_scouts_g0_antiloop_trainer_o1_state_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.s1_scouts import System1CorpusScoutFleet

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, scout_g0_theta=0.22, antiloop_weight=0.05)
    eng = ScarFieldEngine(cfg).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    tr._scout_fleet_ref = fleet
    cands = harmonic_byte_sequence(8, 24, device=mps_device, seed_offset=12)
    sel, _, _ = fleet.select_frontier_batch(eng, cands, batch_size=4, sync_telemetry=False)
    md = tr.step_batch_(sel, async_mode=True).flush_host()
    assert np.isfinite(md["loss_cap"]) and np.isfinite(md["loss_antiloop"])
    assert eng._last_cycle_inversion_trace is None
    st = eng.init_state(1, device=mps_device)
    b0 = st.total_state_bytes
    st = eng.forward_sequence(sel[:1], state=st, record_inversion_trace=False)["state"]
    assert st.total_state_bytes == b0


def test_t3_09_f10_f02_goldenslice_nullspace_plus_behrens_scharf_bus_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.proper_time_bus import ChannelSelectiveKalmanScarBus

    bus = ChannelSelectiveKalmanScarBus(64, 64, 64, 64).to(mps_device)
    parallel = harmonic_unit_tensor((24, 4, 64), device=mps_device, seed_offset=13)
    u_lang = bus.calibrate_golden_slice_nullspace(parallel, k_lang=4)
    interf = harmonic_unit_tensor((16, 64), device=mps_device, seed_offset=14)
    proj = bus.calibrate_behrens_scharf_oblique_(interf, subspace_rank=4)
    assert u_lang.shape == (64, 4) and proj is not None

    st = bus.init_state(2, device=mps_device)
    b0 = st.total_state_bytes
    hf = harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=15)
    hw = bus.project_lang_free(harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=16))
    su = torch.full((2, 16), 0.7, device=mps_device)
    ctx, st2_bus = None, None
    _, ctx, _, st2 = bus.forward_sequence(hf, hw, su, state=st)
    assert ctx.device.type == "mps" and torch.isfinite(ctx).all() and st2.total_state_bytes == b0


def test_t3_10_f10_f08_mos_domain_bank_uscar_sleep_consolidate_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=1).to(mps_device)
    bank.register_specialist("code", scar_rank=4)
    eng.mount_mos_domain_bank(bank)

    tr = eng.create_harmonic_native_trainer()
    res = tr.sleep_consolidate_and_mint_uscar_(
        [("code", harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=17), None)], rank=4
    )
    assert res["minted_cartridges"] == 1 and res["consolidated_ops"] > 0

    wq = harmonic_unit_tensor((2, 64), device=mps_device, seed_offset=18)
    eng.bus.uscar_store.wipe_cartridge_0x00("sleep_code")
    q_res, _ = eng.bus.uscar_store.query(wq)
    assert float(q_res.abs().max().item()) == 0.0


def test_t3_11_f10_f06_batched_super_engine_plus_shared_crystal_swarm_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.batched_super_fleet import (
        BatchedScarFieldSuperEngine,
        VectorizedSharedCrystalSwarm,
    )
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    swarm = VectorizedSharedCrystalSwarm(eng, num_workers=2)
    assert isinstance(swarm.bank, BatchedScarFieldSuperEngine)
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=19)
    out = swarm.bank.forward_sequence_batched(torch.stack([bx, bx], dim=0))
    assert out["scores"].shape[:2] == (2, 2) and torch.isfinite(out["scores"]).all()


def test_t3_12_f10_f08_pointflow_3d_learn_anneal_to_sfield_scar_and_scar_mmap_mps(
    mps_device: torch.device, tmp_path: Path
) -> None:
    from scar_codec.binary_format import ScarMmapFile
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scripts.run_m_bench_r4_learning_3d_mps import build_deterministic_3d_primitives

    eng = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64, d_world=64, d_bus=64, d_key=64, enable_point_flow_3d=True, point_flow_num_points=128, point_flow_steps=2
        )
    ).to(mps_device)
    pf = eng.point_flow_3d
    assert pf is not None
    _, prompts, x1_tgts = build_deterministic_3d_primitives(128, device=mps_device)
    zw = harmonic_unit_tensor((3, 64), device=mps_device, seed_offset=20)
    for _ in range(3):
        pf.learn_step_no_grad(x1_tgts, zw, async_mode=True)
    pf.anneal_to_crystal_only_()

    g_live = eng.synthesize_chat_3d_geometry(prompts[0], apply_golden_slice=False)
    sf_path = tmp_path / "eng_pf.sfield.scar"
    assert eng.save_packed_scar_container(sf_path) > 0
    eng_mm, mm = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        g_mm = eng_mm.to(mps_device).synthesize_chat_3d_geometry(prompts[0], apply_golden_slice=False)
        assert cosine_similarity_flat(g_live, g_mm) >= 0.9999
    finally:
        mm.close()

    sc_path = tmp_path / "pf_head.scar"
    pf.export_e8_scar("vel_head_e8", sc_path)
    with ScarMmapFile(sc_path, verify_crc=True) as sf:
        assert sf.read_full().shape == (4, 128)


def test_t3_13_f12_f05_chunkwise_wy_2e_hardening_plus_scar_codec_mmap_o1(
    mps_device: torch.device, tmp_path: Path
) -> None:
    from scar_codec.binary_format import ScarMmapFile, save_scar_file
    from scar_codec.core import PhysicalVQ4ScarCodec
    from scar_native.chunkwise_wy import chunkwise_wy_widrow_hoff_forward

    B, H, N, D = 1, 2, 32, 16
    k = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=21)
    q = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=22)
    v = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=23) * 1e20
    _, _, w_wy = chunkwise_wy_widrow_hoff_forward(
        k, v, q, torch.full((H,), 0.1, device=mps_device), torch.full((H,), 0.05, device=mps_device), torch.ones((B, H, N), device=mps_device), chunk_size=16
    )
    assert torch.isfinite(w_wy).all()

    codec = PhysicalVQ4ScarCodec(rank=8)
    field = torch.from_numpy(harmonic_matrix_np(16, 32, seed_offset=24))
    p = tmp_path / "wy_pkg.scar"
    save_scar_file(codec.encode(field), p)
    with ScarMmapFile(p, verify_crc=True) as mm:
        full = mm.read_full()
        blk = mm.read_block_o1(0, 0)
        assert np.max(np.abs(full[0, : blk.shape[-1]] - blk)) < 1e-6


def test_t3_14_f11_f08_trainer_4plane_telemetry_tracks_uvv_flips_and_e8_hist_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer(e8_lr=5.0e-2, heal_every=2)
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    tr.telemetry = tel
    tel.set_stage("polish")
    bx = harmonic_byte_sequence(4, 24, device=mps_device, seed_offset=25)
    for _ in range(4):
        tr.step_batch_(bx, async_mode=True)
    if tr._last_metrics_lazy is not None:
        tel.record_step_(
            step_idx=100,
            trainer=tr,
            lazy_metrics=tr._last_metrics_lazy,
            step_tensors={
                "point_flow_loss": torch.tensor(0.125, device=mps_device),
                "point_flow_vel_cos": torch.tensor(0.875, device=mps_device),
            },
        )
    torch.mps.synchronize()
    payload = tel.flush_to_host()
    crys = payload["planes"]["crystals_scars"]
    ann = payload["planes"]["annealing"]
    assert len(crys["e8_flip_count_delta"]) == 5
    assert abs(sum(crys["e8_hist"][-1]) - 1.0) < 1e-4
    assert ann["point_flow_loss"][-1] == pytest.approx(0.125, abs=1e-4)
    assert ann["point_flow_vel_cos"][-1] == pytest.approx(0.875, abs=1e-4)


def test_t3_15_f13_f10_curriculum_anti_contamination_into_trainer_mps(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.tabula_rasa_v10_curriculum import (
        assert_zero_eval_contamination,
        sample_tabula_rasa_v10_batch,
    )

    audit = assert_zero_eval_contamination(n_samples=200, seed=20261099)
    assert audit["eval_nonce_leak_count"] == 0

    bx, mx, _, _, ooc, meta = sample_tabula_rasa_v10_batch(random.Random(20261119), bsz=2, max_seq_len=96)
    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    md = tr.step_batch_(
        bx.to(mps_device),
        out_of_cone_mask=ooc.to(mps_device) if ooc is not None else None,
        target_loss_mask=mx.to(mps_device),
        p1_meta=meta,
        async_mode=True,
    ).flush_host()
    assert np.isfinite(md["loss_cap"])


def test_t3_16_f12_f14_r3_report_and_r5_telemetry_plan_consistency(repo_root: Path) -> None:
    r3 = find_r3_report_doc(repo_root)
    r5 = find_r5_plan_doc(repo_root)
    assert r3 is not None and r5 is not None
    r3_txt = r3.read_text(encoding="utf-8")
    r5_txt = r5.read_text(encoding="utf-8")
    assert has_mps_word(r3_txt) and has_mps_word(r5_txt)
    for tok in ("-1.70%", "-3.67%", "0.242", "0.266", "132.0"):
        assert tok in r3_txt and tok in r5_txt

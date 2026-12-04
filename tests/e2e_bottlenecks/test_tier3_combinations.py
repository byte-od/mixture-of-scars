"""Tier 3: Pairwise Cross-Feature Combination Suite (15 tests covering 100% of {B1..B5, Q} pairs)."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
from typing import Any, List

import pytest
import torch

from tests.e2e_bottlenecks.conftest import (
    GLOBAL_AGENTS_PATH,
    REPO_AGENTS_PATH,
    REPO_ROOT,
    assert_driver_memory_bounded,
    assert_scache_o1_bytes,
    assert_zero_watch_ops,
    cosine_similarity_flat,
    make_harmonic_tensor,
    make_structured_utf8_batch,
    parse_watch_hit_counts,
    profile_dispatch_ops,
    profile_watch_ops_dispatch,
    scan_all_active_paths_for_syncs,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_facades,
    scan_files_for_metal_compile_shader_active,
    sha256_file,
)

pytestmark = pytest.mark.tier3

ACTIVE_PKGS = (
    REPO_ROOT / "scar_field",
    REPO_ROOT / "scar_cache",
    REPO_ROOT / "scar_codec",
    REPO_ROOT / "scar_native",
    REPO_ROOT / "mixture_of_scars",
)


def _mount_mos(eng, dev: torch.device, d_dim: int, top_k: int = 2, scar_rank: int = 8):
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank

    bank = MoSGeodesicDomainBank(d_dim, d_dim, d_dim, top_k=top_k).to(dev)
    poles = build_harmonic_unit_frame(4, d_dim, phase_seed=9101, device=dev)
    for idx, name in enumerate(("prose", "reasoning", "code", "epistemic")):
        sp = bank.register_specialist(name, scar_rank=scar_rank, horizon_kappa=0.10, seed=2026091 + idx * 37, init_pole=poles[idx]).to(dev)
        with torch.no_grad():
            sp.gamma_form.fill_(0.40)
            sp.gamma_world.fill_(0.40)
    eng.mount_mos_domain_bank(bank)
    for p in eng.parameters():
        p.requires_grad_(False)
    return bank


@pytest.mark.mps
@torch.no_grad()
def test_t3_01_f2_mos_topk2_e8_gemm_wy_uvv816_train_step_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-01 (B1,B2,B3,B4,Q): Full F2 + MoS(top_k=2) + UVV(8,16) + 32x32 WY training steps Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2,
        enable_f2_coalescence=True, wy_chunk_size=32,
        scache_state_dtype="float16", scache_w_fast_quant_mode="int8",
        plasticity_vernier_bits=8, plasticity_fast_scar_rank=16,
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    _mount_mos(eng, mps_device, 128, top_k=2, scar_rank=8)
    tr = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=16, batch_tiles=4)

    losses: List[float] = []
    for si in range(4):
        bx = make_structured_utf8_batch(4, 128, step_idx=si, device=mps_device)
        m_lazy, hits = profile_watch_ops_dispatch(lambda: tr.step_batch_(bx, async_mode=True), dev=mps_device)
        assert hits == [], f"T3-01 step {si} WATCH_OPS: {hits}"
        val = float(m_lazy.flush_host()["loss_cap"]) if hasattr(m_lazy, "flush_host") else float(m_lazy["loss_cap"])
        assert torch.isfinite(torch.tensor(val))
        losses.append(val)
    assert losses[-1] <= losses[0]
    assert_scache_o1_bytes(
        lambda t_len: int(eng.forward_sequence(make_structured_utf8_batch(1, t_len, device=mps_device), record_inversion_trace=False)["state"].total_state_bytes),
        lengths=(64, 192, 512),
    )
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t3_02_generate_reply_ghost_jump_s1s2_damper_0x00_zerosync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-02 (B4,B5,Q): `generate_reply` + `GhostJump` + `S1/S2` + `RepeatDamper` + `0x00` + `3D` Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=2,
            enable_f2_coalescence=True, enable_post_bus_s2_escalation=True,
            scout_g0_theta=0.22, antiloop_weight=0.05,
            enable_point_flow_3d=True, point_flow_num_points=128,
        )
    ).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    for si in range(4):
        tr.step_batch_(make_structured_utf8_batch(4, 64, step_idx=si, device=mps_device), async_mode=True)

    st_d = eng.init_state(1, device=mps_device)
    assert_zero_watch_ops(lambda: eng.step_byte_raw_scores_device(65, st_d), label="t3_02_raw_dev", dev=mps_device)
    assert_zero_watch_ops(
        lambda: eng.step_byte_interactive_device(66, st_d, enable_ghost_jump_scouts=True, apply_repulsive_anti_loop=True),
        label="t3_02_int_dev",
        dev=mps_device,
    )

    d2h = {}
    state_bytes = []
    for max_b in (8, 24):
        st_r = eng.init_state(1, device=mps_device)
        rep, hits = profile_watch_ops_dispatch(
            lambda: eng.generate_reply(
                "Explain O(1) memory.", state=st_r, max_new_bytes=max_b,
                enable_ghost_jump_scouts=True, apply_repulsive_anti_loop=True,
                require_world_support=False, generate_3d_geometry=True,
            ),
            dev=mps_device,
        )
        counts = parse_watch_hit_counts(hits)
        for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts.get(bad, 0) == 0
        d2h[max_b] = counts.get("aten::d2h_copy", 0)
        state_bytes.append(int(rep.state_bytes))
    assert d2h[8] == d2h[24] and d2h[24] <= 2
    assert state_bytes[0] == state_bytes[1]

    eng.head.vacuum_kappa = 0.99
    rep_ooc = eng.generate_reply("zzqqxx unknown", max_new_bytes=12, require_world_support=True, generate_3d_geometry=True)
    assert rep_ooc.abstained_0x00 is True and rep_ooc.geometry_3d is None


@pytest.mark.mps
@torch.no_grad()
def test_t3_03_msl_train_sfield_scar_mmap_export_pointflow_3d_decode_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """T3-03 (B1,B3,Q): MSL train + `PointScarFlow3D` 10-step OT + anneal + `.sfield.scar` mmap & CRC32."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.point_scar_flow import ScarFieldPointFlow3D
    from scripts.run_m_bench_r4_learning_3d_mps import build_deterministic_3d_primitives

    eng = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64, d_world=64, d_bus=64, d_key=64,
            enable_point_flow_3d=True, point_flow_num_points=256,
            plasticity_vernier_bits=8, plasticity_fast_scar_rank=8,
        )
    ).to(mps_device)
    tr = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=8)
    for si in range(4):
        tr.step_batch_(make_structured_utf8_batch(4, 32, step_idx=si, device=mps_device), async_mode=True)

    assert eng.point_flow_3d is not None
    _, _, targets = build_deterministic_3d_primitives(num_points=256, device=mps_device)
    z_w = make_harmonic_tensor((3, 64), seed_phase=0.41, device=mps_device)
    for _ in range(10):
        eng.point_flow_3d.learn_step_no_grad(targets, z_w, async_mode=True)

    tr.anneal_to_crystal_only_(batches=[make_structured_utf8_batch(4, 32, step_idx=9, device=mps_device)], decay_alpha=1.0)
    eng.point_flow_3d.anneal_to_crystal_only_(1.0)

    probe = make_structured_utf8_batch(2, 32, step_idx=10, device=mps_device)
    live_sc = eng.forward_sequence(probe, record_inversion_trace=False)["scores"]
    live_3d = assert_zero_watch_ops(lambda: eng.point_flow_3d.sample(z_w), label="pf_sample", dev=mps_device)

    sf_path = tmp_path / "t3_03.sfield.scar"
    pf_path = tmp_path / "t3_03_pf.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    eng.point_flow_3d.save_packed_scar_container(pf_path)
    eng.point_flow_3d.export_e8_scar("cond_pole_e8", tmp_path / "pole.scar")

    bad_sf = tmp_path / "t3_03_bad.sfield.scar"
    shutil.copyfile(sf_path, bad_sf)
    raw = bytearray(bad_sf.read_bytes())
    raw[-9] ^= 0xFF
    bad_sf.write_bytes(bytes(raw))
    with pytest.raises(Exception):
        ScarFieldEngine.load_packed_scar_mmap(bad_sf, verify_crc=True)

    mm_eng, ct_e = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
    mm_pf, ct_p = ScarFieldPointFlow3D.load_packed_scar_mmap(pf_path, verify_crc=True)
    try:
        mm_sc = mm_eng.to(mps_device).forward_sequence(probe, record_inversion_trace=False)["scores"]
        mm_3d = mm_pf.to(mps_device).sample(z_w)
        assert cosine_similarity_flat(live_sc, mm_sc) >= 0.9999
        assert cosine_similarity_flat(live_3d, mm_3d) >= 0.9999
    finally:
        ct_e.close()
        ct_p.close()


@pytest.mark.mps
@torch.no_grad()
def test_t3_04_telemetry_strided_async_plus_msl_training_f2_wy_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-04 (B1,B4,Q): `TelemetryCollector(strided_async)` + MSL + F2 + 32x32 WY Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2, enable_f2_coalescence=True, wy_chunk_size=32)
    ).to(mps_device)
    tr = eng.create_harmonic_native_trainer(vernier_bits=4, fast_scar_rank=0, heal_every=0)
    tel = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=64))
    tr.telemetry = tel
    bx = make_structured_utf8_batch(4, 128, step_idx=2, device=mps_device)

    for si in range(16):
        tr.step_count = si
        if si in (8, 9):
            assert_zero_watch_ops(lambda: tr.step_batch_(bx, async_mode=True), label=f"t3_04_step_{si}", dev=mps_device)
        else:
            tr.step_batch_(bx, async_mode=True)
    tel.mark_event("flush")
    tr.step_count = 16
    tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    payload = tel.flush_to_host()
    waves = payload["planes"]["waves_bus"]
    assert max(float(x) for x in waves["h_form_norm_err"]) < 1e-3
    assert max(float(x) for x in waves["h_world_norm_err"]) < 1e-3
    assert all(0.0 <= float(x) <= 1.0 for x in waves["kalman_write_density"])
    assert all(math.isfinite(float(x)) for x in waves["surprise_mean"])
    assert all(math.isfinite(float(x)) for x in waves["proper_time_rate"])
    assert all(0.0 <= float(x) <= 1.0 for x in waves["kalman_beta_mean"])
    f2_rates = [float(x) for x in payload["planes"]["model_reflex"]["f2_break_rate"]]
    assert all(0.0 <= r <= 1.0 for r in f2_rates)


@pytest.mark.mps
@torch.no_grad()
def test_t3_05_block64_kalman_mos_invert_bank_e8_parity_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-05 (B2,B3,B4,Q): `Block64KalmanE8Updater` + `consolidate_continual_domain_` + `MoS invert_bank`."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=2)).to(mps_device)
    bank = _mount_mos(eng, mps_device, 64, top_k=2, scar_rank=4)
    tr = eng.create_harmonic_native_trainer(use_unified_voronoi_vernier=False)
    bx = make_structured_utf8_batch(4, 64, step_idx=1, device=mps_device)
    assert_zero_watch_ops(lambda: tr.step_batch_(bx, async_mode=True), label="block64_step", dev=mps_device)
    assert_zero_watch_ops(lambda: tr.consolidate_continual_domain_(nullspace_eps=0.05), label="block64_consolidate", dev=mps_device)

    hf = make_harmonic_tensor((8, 64), seed_phase=0.2, device=mps_device)
    hw = make_harmonic_tensor((8, 64), seed_phase=0.4, device=mps_device)
    bc = make_harmonic_tensor((8, 64), seed_phase=0.6, device=mps_device)
    hf_o, hw_o = bank.forward(hf, hw, bc)
    hf_r, hw_r = assert_zero_watch_ops(lambda: bank.invert_bank(hf_o, hw_o, bc), label="t3_05_inv", dev=mps_device)
    hf_c, hw_c = bank.forward(hf_r, hw_r, bc)
    assert cosine_similarity_flat(hf_c, hf_o) >= 0.9999
    assert float((hf_c - hf_o).abs().amax()) < 2e-5 and float((hw_c - hw_o).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_t3_06_msl_e8_cayley_zerosync_interactive_device_parity_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-06 (B1,B3,B5): MSL + E8 + Cayley Zero-Sync interactive device & `invert_reasoning_cycles` vs CPU."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2, enable_reversible_harmonic_mixer=True)
    eng_cpu = ScarFieldEngine(cfg).to("cpu")
    eng_mps = ScarFieldEngine(cfg).to(mps_device)
    eng_mps.load_state_dict(eng_cpu.state_dict())
    for p in list(eng_cpu.parameters()) + list(eng_mps.parameters()):
        p.requires_grad_(False)

    st_c = eng_cpu.init_state(1, device="cpu")
    st_m = eng_mps.init_state(1, device=mps_device)
    sc_c, _, _, _ = eng_cpu.step_byte_raw_scores(72, st_c)
    sc_m, _, _, _ = assert_zero_watch_ops(lambda: eng_mps.step_byte_raw_scores_device(72, st_m), label="t3_06_raw_dev", dev=mps_device)
    assert cosine_similarity_flat(sc_m, sc_c) >= 0.9999

    rep_m, hits_r = profile_watch_ops_dispatch(
        lambda: eng_mps.generate_reply("Harmonic", max_new_bytes=16, require_world_support=False), dev=mps_device
    )
    counts_r = parse_watch_hit_counts(hits_r)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts_r.get(bad, 0) == 0
    assert counts_r.get("aten::d2h_copy", 0) <= 2

    bx = make_structured_utf8_batch(2, 16, device=mps_device)
    out = eng_mps.forward_sequence(bx, adaptive_depth=False, record_inversion_trace=True)
    assert_zero_watch_ops(
        lambda: eng_mps.invert_reasoning_cycles(
            out["h_form"], out["h_world"], out["bus_ctx"],
            num_steps=eng_mps.cfg.s2_steps, step_mask=out["step_mask"],
            cycle_bus_ctxs=out.get("cycle_bus_ctxs"),
            extra_proper_times=out.get("extra_proper_times"),
            extra_step_mask=out.get("extra_step_mask"),
        ),
        label="t3_06_inv_cycles",
        dev=mps_device,
    )


@pytest.mark.mps
@torch.no_grad()
def test_t3_07_mos_topk2_invert_bank_inside_ghost_jump_interactive_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-07 (B2,B5,Q): `MoS(top_k=2)` mounted during `generate_reply(ghost_jump=True)` & `step_batch_` Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    bank = _mount_mos(eng, mps_device, 64, top_k=2, scar_rank=4)
    tr = eng.create_harmonic_native_trainer()

    bx_t3_07 = make_structured_utf8_batch(4, 32, device=mps_device)
    assert_zero_watch_ops(
        lambda: tr.step_batch_(bx_t3_07, async_mode=True),
        label="t3_07_train",
        dev=mps_device,
    )
    st = eng.init_state(1, device=mps_device)
    rep, hits = profile_watch_ops_dispatch(
        lambda: eng.generate_reply("Crystal", state=st, max_new_bytes=12, enable_ghost_jump_scouts=True, require_world_support=False),
        dev=mps_device,
    )
    counts = parse_watch_hit_counts(hits)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts.get(bad, 0) == 0
    assert counts.get("aten::d2h_copy", 0) <= 2 and rep.state_bytes == st.total_state_bytes

    hf = make_harmonic_tensor((8, 64), device=mps_device)
    hw = make_harmonic_tensor((8, 64), seed_phase=0.4, device=mps_device)
    bc = make_harmonic_tensor((8, 64), seed_phase=0.6, device=mps_device)
    ho_f, ho_w = bank.forward(hf, hw, bc)
    ri_f, ri_w = assert_zero_watch_ops(lambda: bank.invert_bank(ho_f, ho_w, bc), label="t3_07_inv", dev=mps_device)
    cf, cw = bank.forward(ri_f, ri_w, bc)
    assert float((cf - ho_f).abs().amax()) < 2e-5 and float((cw - ho_w).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_t3_08_ghost_jump_speculative_trace_with_mos_gate_o1_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-08 (B2,B5,Q): `GhostJumpSpeculativeEngine` + `MixtureOfScarsGate` + `SCache O(1)` Zero-Sync trace."""
    from scar_cache.core import SCache
    from scar_cache.mos import MixtureOfScarsGate
    from scar_cache.speculative_ghost_jump import GhostJumpSpeculativeEngine

    gate = MixtureOfScarsGate(32, 32, num_experts=4, top_k=2, rank=4).to(mps_device)
    for p in gate.parameters():
        p.requires_grad_(False)

    class _GateHarmonicModel:
        def __init__(self, dev: torch.device):
            self.device = dev

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            idx = torch.arange(32, device=self.device, dtype=torch.float32).view(1, 1, 32)
            emb = torch.cos((input_ids.float().unsqueeze(-1) + 1.0) * 0.17 + idx * 0.23)
            out = gate(emb)
            if scache is not None:
                if hasattr(scache, "write_key_value"):
                    scache.write_key_value(emb[0, -1], out[0, -1])
                elif hasattr(scache, "record_scar"):
                    n_sl = int(getattr(scache, "num_slots", 1))
                    scache.record_scar(
                        emb[:, -1:].expand(b, n_sl, 32),
                        out[:, -1:].expand(b, n_sl, 32),
                        surprise=0.5,
                    )
            return out

    gj = GhostJumpSpeculativeEngine(_GateHarmonicModel(mps_device), _GateHarmonicModel(mps_device), max_draft_tokens=4)
    d_cache = SCache(slot_dim=32, num_slots=8).to(mps_device)
    t_cache = SCache(slot_dim=32, num_slots=8).to(mps_device)
    prompt_ids = torch.tensor([[1, 2, 3]], device=mps_device)
    res, hits = profile_watch_ops_dispatch(
        lambda: gj.generate(
            prompt_ids,
            max_new_tokens=16,
            draft_cache=d_cache,
            target_cache=t_cache,
            slot_dim=32,
            num_slots=8,
            eos_token_id=2,
            record_reflex_trace=True,
            sync_for_timing=False,
        ),
        dev=mps_device,
    )
    counts = parse_watch_hit_counts(hits)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts.get(bad, 0) == 0
    assert counts.get("aten::d2h_copy", 0) <= 2
    assert res.draft_storage_discrepancy_bytes == 0 and res.target_storage_discrepancy_bytes == 0
    assert float(d_cache.W_scar.abs().max()) > 0.0
    assert float(t_cache.W_scar.abs().max()) > 0.0
    assert len(res.reflex_trace) > 0


@pytest.mark.mps
@torch.no_grad()
def test_t3_09_msl_core_plus_mos_invert_bank_2x2_cramer_vs_cpu_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-09 (B1,B2,Q): MSL Cayley + `MoSGeodesicDomainBank(128, top_k=2)` at `N=3072` vs CPU."""
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank

    bank_c = MoSGeodesicDomainBank(128, 128, 128, top_k=2).to("cpu")
    bank_m = MoSGeodesicDomainBank(128, 128, 128, top_k=2).to(mps_device)
    poles = build_harmonic_unit_frame(4, 128, phase_seed=777, device="cpu")
    for i in range(4):
        for bk, dev in ((bank_c, "cpu"), (bank_m, mps_device)):
            sp = bk.register_specialist(f"d_{i}", scar_rank=8, horizon_kappa=0.15, seed=100 + i * 19, init_pole=poles[i].to(dev)).to(dev)
            with torch.no_grad():
                sp.gamma_form.fill_(0.5)
                sp.gamma_world.fill_(0.5)
    bank_m.load_state_dict(bank_c.state_dict())

    hf_c = make_harmonic_tensor((16, 192, 128), seed_phase=0.15, device="cpu")
    hw_c = make_harmonic_tensor((16, 192, 128), seed_phase=0.35, device="cpu")
    bc_c = make_harmonic_tensor((16, 192, 128), seed_phase=0.55, device="cpu")
    hf_oc, hw_oc = bank_c.forward(hf_c, hw_c, bc_c)
    hf_om, hw_om = bank_m.forward(hf_c.to(mps_device), hw_c.to(mps_device), bc_c.to(mps_device))

    hf_rc, hw_rc = bank_c.invert_bank(hf_oc, hw_oc, bc_c)
    hf_rm, hw_rm = assert_zero_watch_ops(
        lambda: bank_m.invert_bank(hf_om, hw_om, bc_c.to(mps_device)), label="t3_09_mos128_3072", dev=mps_device
    )
    assert cosine_similarity_flat(hf_rm, hf_rc) >= 0.9999
    assert cosine_similarity_flat(hw_rm, hw_rc) >= 0.9999
    cf, cw = bank_m.forward(hf_rm, hw_rm, bc_c.to(mps_device))
    assert float((cf - hf_om).abs().amax()) < 2e-5 and float((cw - hw_om).abs().amax()) < 2e-5
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t3_10_e8_packed_gemm_plus_interactive_chat_and_scar_roundtrip_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """T3-10 (B3,B5,Q): Frozen packed E8 `generate_reply` identical before & after `.sfield.scar` mmap."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, plasticity_vernier_bits=8, plasticity_fast_scar_rank=16)
    ).to(mps_device)
    tr = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=16)
    for si in range(3):
        tr.step_batch_(make_structured_utf8_batch(4, 32, step_idx=si, device=mps_device), async_mode=True)
    tr.anneal_to_crystal_only_(batches=[make_structured_utf8_batch(4, 32, step_idx=5, device=mps_device)], decay_alpha=1.0)
    eng.freeze_to_packed_e8()

    rep_live, hits_live = profile_watch_ops_dispatch(
        lambda: eng.generate_reply("Test crystal", max_new_bytes=12, require_world_support=False), dev=mps_device
    )
    counts_live = parse_watch_hit_counts(hits_live)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts_live.get(bad, 0) == 0
    assert counts_live.get("aten::d2h_copy", 0) <= 2

    sf_path = tmp_path / "t3_10.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        mm_mps = mm_eng.to(mps_device).eval()
        rep_mm = mm_mps.generate_reply("Test crystal", max_new_bytes=12, require_world_support=False)
        assert rep_mm.text == rep_live.text
        assert rep_mm.state_bytes == rep_live.state_bytes
    finally:
        ct.close()


@pytest.mark.mps
@torch.no_grad()
def test_t3_11_macro_scout_fleet_vectorized_mos_e8_wy_zerosync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-11 (B2,B3,B4,B5,Q): `MacroScoutGeodesicFleet`, `VectorizedMacroScoutFleet`, `SharedCrystalMacroSwarm` + MoS."""
    from scar_field.batched_super_fleet import VectorizedMacroScoutFleet, VectorizedRoundBatch
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.macro_scout_fleet import MacroBatchSpec, MacroScoutGeodesicFleet, MacroScoutSpec, SharedCrystalMacroSwarm

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, enable_f2_coalescence=True, wy_chunk_size=16, biorth_slots=4)
    master = ScarFieldEngine(cfg).to(mps_device)
    _mount_mos(master, mps_device, 64, top_k=1, scar_rank=4)

    specs = [MacroScoutSpec(name="f0", owns_biorth_organ=True), MacroScoutSpec(name="f1", owns_biorth_organ=False)]
    sampler_batches = [
        [MacroBatchSpec(byte_ids=make_structured_utf8_batch(2, 32, step_idx=st + i, device=mps_device)) for st in range(4)]
        for i in range(2)
    ]
    samplers = [lambda _eng, st, i=i, _b=sampler_batches: _b[i][st % len(_b[i])] for i in range(2)]

    fleet = MacroScoutGeodesicFleet(master, specs, enable_sinkhorn_rebasin=True)
    _ = fleet.run_concurrent_round(samplers, local_steps=1, merge_after=True)
    _, hits_f = profile_watch_ops_dispatch(lambda: fleet.run_concurrent_round(samplers, local_steps=2, merge_after=True), dev=mps_device)
    assert hits_f == []

    swarm = SharedCrystalMacroSwarm(master, num_workers=2, enable_sinkhorn_rebasin=True)
    _ = swarm.run_swarm_round(samplers, local_steps=1)
    _, hits_s = profile_watch_ops_dispatch(lambda: swarm.run_swarm_round(samplers, local_steps=2), dev=mps_device)
    assert hits_s == []

    vfleet = VectorizedMacroScoutFleet(master, specs, enable_sinkhorn_rebasin=True)
    rb_batches = [
        VectorizedRoundBatch(byte_ids=make_structured_utf8_batch(2, 32, step_idx=st, device=mps_device).unsqueeze(0).expand(2, 2, 32))
        for st in range(4)
    ]
    rb_fn = lambda _bank, st, _states, _b=rb_batches: _b[st % len(_b)]
    _ = vfleet.run_vectorized_round(rb_fn, local_steps=1, merge_after=True)
    _, hits_vf = profile_watch_ops_dispatch(lambda: vfleet.run_vectorized_round(rb_fn, local_steps=2, merge_after=True), dev=mps_device)
    assert hits_vf == []


@pytest.mark.mps
@torch.no_grad()
def test_t3_12_msl_f2_causal_coalesce_plus_tsallis15_plus_wy_bus_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-12 (B1,B4,Q): `ByteShockFrontEnd` (F2) -> `ChannelSelectiveKalmanScarBus` (WY) -> `SphericalCapSimplexHead`."""
    from scar_field.byte_shock_simplex import ByteShockFrontEnd, SphericalCapSimplexHead
    from scar_field.proper_time_bus import ChannelSelectiveKalmanScarBus

    fe = ByteShockFrontEnd(128, 128, enable_f2_coalescence=True).to(mps_device)
    bus = ChannelSelectiveKalmanScarBus(128, 128, d_bus=128, d_key=128, wy_chunk_size=32).to(mps_device)
    head = SphericalCapSimplexHead(128, 128, d_bus=128).to(mps_device)
    for mod in (fe, bus, head):
        for p in mod.parameters():
            p.requires_grad_(False)

    bx = torch.tensor(list(b"abcd" * 64), dtype=torch.long, device=mps_device).unsqueeze(0).expand(4, 256).contiguous()
    pulses = assert_zero_watch_ops(lambda: fe.coalesce_pulses(bx), label="t3_12_pulses", dev=mps_device)
    hf, hw, surp = assert_zero_watch_ops(lambda: fe(bx), label="t3_12_fe", dev=mps_device)
    hf_p, bc, _, st = assert_zero_watch_ops(lambda: bus.forward_sequence(hf, hw, surp), label="t3_12_bus", dev=mps_device)
    scores, _ = assert_zero_watch_ops(lambda: head.forward_scores(hf_p, hw, bc), label="t3_12_head", dev=mps_device)
    assert bool(torch.isfinite(scores).all()) and pulses["pulse_hf"].shape[0] == 4
    assert_scache_o1_bytes(
        lambda t_len: int(
            bus.forward_sequence(
                make_harmonic_tensor((1, t_len, 128), device=mps_device),
                make_harmonic_tensor((1, t_len, 128), seed_phase=0.3, device=mps_device),
                torch.full((1, t_len), 0.5, device=mps_device),
            )[3].total_state_bytes
        ),
        lengths=(64, 192, 256),
    )


@pytest.mark.static_ast
def test_t3_13_ast_full_repo_zero_sync_zero_gaussian_zero_autograd_closure() -> None:
    """T3-13 (B5,Q): `tests/e2e_r1_r5/conftest.py` has 0 exemptions & full repo AST + AGENTS.md parity pass."""
    from tests.e2e_r1_r5 import conftest as r1_r5_conftest

    assert len(r1_r5_conftest.DISCLOSED_NON_HOT_QUALNAMES) == 0, (
        f"DISCLOSED_NON_HOT_QUALNAMES must be empty: {sorted(r1_r5_conftest.DISCLOSED_NON_HOT_QUALNAMES)}"
    )
    assert len(r1_r5_conftest.DISCLOSED_NON_HOT_FILES) == 0, (
        f"DISCLOSED_NON_HOT_FILES must be empty: {sorted(r1_r5_conftest.DISCLOSED_NON_HOT_FILES)}"
    )
    assert scan_files_for_metal_compile_shader_active(REPO_ROOT / "scar_field" / "metal_kernels.py")
    assert scan_all_active_paths_for_syncs(ACTIVE_PKGS) == []
    assert scan_files_for_autograd(ACTIVE_PKGS) == []
    assert scan_files_for_gaussians(ACTIVE_PKGS) == []
    assert scan_files_for_legacy_facades(ACTIVE_PKGS) == []
    assert sha256_file(GLOBAL_AGENTS_PATH) == sha256_file(REPO_AGENTS_PATH)


@pytest.mark.mps
@torch.no_grad()
def test_t3_14_msl_2e_ftz_subnormal_into_mos_and_telemetry_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T3-14 (B1,B2,B4,Q): `1e-39` / `1e-35` / `1e20` tensors through MSL `2^E` -> MoS -> WY -> Telemetry."""
    from scar_field.e8_lattice import project_rows_to_unit_sphere
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.proper_time_bus import chunkwise_wy_channel_selective_scan
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    x_sub = (make_harmonic_tensor((8, 64), seed_phase=0.3, device="cpu") * 1e-39).to(mps_device)
    u_sub = assert_zero_watch_ops(lambda: project_rows_to_unit_sphere(x_sub), label="t3_14_2e", dev=mps_device)
    assert bool(torch.isfinite(u_sub).all()) and float((u_sub.norm(dim=-1) - 1.0).abs().max()) < 1e-5

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    bank: MoSGeodesicDomainBank = _mount_mos(eng, mps_device, 64, top_k=2, scar_rank=4)
    hf_o, hw_o = bank.forward(u_sub, u_sub, u_sub)
    hf_i, hw_i = assert_zero_watch_ops(lambda: bank.invert_bank(hf_o, hw_o, u_sub), label="t3_14_mos", dev=mps_device)
    assert bool(torch.isfinite(hf_i).all()) and bool(torch.isfinite(hw_i).all())

    wy_out, wy_w = assert_zero_watch_ops(
        lambda: chunkwise_wy_channel_selective_scan(
            u_sub.unsqueeze(0), u_sub.unsqueeze(0), u_sub.view(1, 8, 8, 8), torch.full((1, 8, 8), 0.5, device=mps_device), chunk_size=32
        ),
        label="t3_14_wy",
        dev=mps_device,
    )
    assert bool(torch.isfinite(wy_out).all()) and bool(torch.isfinite(wy_w).all())

    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    tr = eng.create_harmonic_native_trainer()
    tr.telemetry = tel
    tr.step_batch_(make_structured_utf8_batch(2, 32, device=mps_device), async_mode=True)
    torch.mps.synchronize()
    fl = tel.flush_to_host()
    assert fl["count"] >= 1


@pytest.mark.mps
@torch.no_grad()
def test_t3_15_b1_b5_all_organs_micro_lifecycle_e2e_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """T3-15 (All 15 pairs joint smoke): Train + MoS + Telemetry + PointFlow + mmap + chat + Fleet Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.macro_scout_fleet import MacroBatchSpec, MacroScoutGeodesicFleet, MacroScoutSpec
    from scar_field.s1_scouts import System1CorpusScoutFleet
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=2,
        enable_f2_coalescence=True, enable_point_flow_3d=True, point_flow_num_points=64,
        plasticity_vernier_bits=8, plasticity_fast_scar_rank=16, biorth_slots=4,
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    _mount_mos(eng, mps_device, 64, top_k=2, scar_rank=4)
    tr = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=16)
    tr.telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=2))
    scouts = System1CorpusScoutFleet(oversample_factor=2)

    cand = make_structured_utf8_batch(4, 32, device=mps_device)
    bx_f, _, _ = scouts.select_frontier_batch(eng, cand, 2, sync_telemetry=False)
    assert_zero_watch_ops(lambda: tr.step_batch_(bx_f, async_mode=True), label="t3_15_train", dev=mps_device)
    tr.anneal_to_crystal_only_(batches=[bx_f], decay_alpha=1.0)
    assert eng.point_flow_3d is not None
    eng.point_flow_3d.anneal_to_crystal_only_(1.0)

    sf_path = tmp_path / "t3_15.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        mm_mps = mm_eng.to(mps_device).eval()
        rep, hits_chat = profile_watch_ops_dispatch(
            lambda: mm_mps.generate_reply("Harmonic", max_new_bytes=8, enable_ghost_jump_scouts=True, require_world_support=False, generate_3d_geometry=True),
            dev=mps_device,
        )
        counts_chat = parse_watch_hit_counts(hits_chat)
        for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts_chat.get(bad, 0) == 0
        assert rep.geometry_3d is not None
    finally:
        ct.close()

    fleet = MacroScoutGeodesicFleet(
        eng,
        [MacroScoutSpec(name="s0", owns_biorth_organ=True), MacroScoutSpec(name="s1", owns_biorth_organ=False)],
    )
    t3_15_batches = [
        [MacroBatchSpec(byte_ids=make_structured_utf8_batch(2, 16, step_idx=st + i, device=mps_device)) for st in range(4)]
        for i in range(2)
    ]
    samplers = [lambda _eng, st, i=i, _b=t3_15_batches: _b[i][st % len(_b[i])] for i in range(2)]
    assert_zero_watch_ops(lambda: fleet.run_concurrent_round(samplers, local_steps=1, merge_after=True), label="t3_15_fleet", dev=mps_device)
    assert_driver_memory_bounded(mps_device)

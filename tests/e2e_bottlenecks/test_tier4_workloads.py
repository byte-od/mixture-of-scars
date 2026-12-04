"""Tier 4: Real-World End-User Workload Scenarios (5 comprehensive workloads)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

from tests.e2e_bottlenecks.conftest import (
    MAX_DRIVER_BYTES,
    assert_driver_memory_bounded,
    assert_scache_o1_bytes,
    assert_zero_watch_ops,
    cosine_similarity_flat,
    make_harmonic_tensor,
    make_structured_utf8_batch,
    make_t1d_config_and_trainer,
    parse_watch_hit_counts,
    profile_dispatch_ops,
    profile_watch_ops_dispatch,
)

pytestmark = pytest.mark.tier4


@pytest.mark.mps
@torch.no_grad()
def test_t4_01_full_t1c_t1d_40step_throughput_and_ops_reduction_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T4-01 (B1,B3,B4,Q): Full 40-step `T1_C` & `T1_D` benchmarks verify op collapse, speedup & convergence."""
    from scripts.benchmark_m_bench_r3_r5_mps import run_tier1

    res = run_tier1(
        mps_device,
        d_dim=128,
        bsz=16,
        seq_len=192,
        cycles=3,
        n_steps=40,
        smoke=False,
        arms_filter=("T1_C_full_organs_sota", "T1_D_uvv816_plastic"),
    )
    t1c = res["T1_C_full_organs_sota"]
    t1d = res["T1_D_uvv816_plastic"]

    assert t1c["watch_ops"] == [] and t1d["watch_ops"] == []
    assert float(t1c["drv_peak_mb"]) <= 3584.0 and float(t1d["drv_peak_mb"]) <= 3584.0
    assert float(t1c["loss_cap_end"]) < float(t1c["loss_cap_start"]) and float(t1c["loss_cap_end"]) <= 0.15
    assert float(t1d["loss_cap_end"]) < float(t1d["loss_cap_start"]) and float(t1d["loss_cap_end"]) <= 0.12

    # Substantial throughput improvement vs pre-MSL baselines (11.5583 s/step T1_C, 18.3106 s/step T1_D)
    assert float(t1c["s_per_step_steady"]) <= 11.5583 * 0.5, f"T1_C steady {t1c['s_per_step_steady']}s >= 50% of 11.5583s"
    assert float(t1d["s_per_step_steady"]) <= 18.3106 * 0.5, f"T1_D steady {t1d['s_per_step_steady']}s >= 50% of 18.3106s"

    # Verify steady dispatched ATen op count on T1_D collapsed >= 5x from 814,692 ops/step
    _, eng_d, tr_d = make_t1d_config_and_trainer(device=mps_device, vernier_bits=8, fast_scar_rank=16, cycles=3, d_dim=128)
    bx_w = make_structured_utf8_batch(16, 192, step_idx=0, device=mps_device)
    tr_d.step_batch_(bx_w, async_mode=True)
    bx_p = make_structured_utf8_batch(16, 192, step_idx=1, device=mps_device)
    torch.mps.synchronize()
    prof_d = profile_dispatch_ops(
        lambda: tr_d.step_batch_(bx_p, async_mode=True),
        dev=mps_device,
    )
    assert prof_d.watch_hits == []
    assert prof_d.total_ops <= 160_000, f"T1_D steady ops {prof_d.total_ops} not reduced >= 5x from 814,692"

    assert_scache_o1_bytes(
        lambda t_len: int(eng_d.forward_sequence(make_structured_utf8_batch(1, t_len, device=mps_device), record_inversion_trace=False)["state"].total_state_bytes),
        lengths=(64, 192, 512),
    )
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


@pytest.mark.mps
@torch.no_grad()
def test_t4_02_r4_bilingual_pt_en_multihop_goldenslice_pointflow_3d_lifecycle_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """T4-02 (B1,B2,B3,B4,Q): Full R4 bilingual PT/EN + multi-hop + `GoldenSlice` + `PointScarFlow` 3D lifecycle."""
    from scripts.run_m_bench_r4_learning_3d_mps import run_r4_pipeline

    rep = run_r4_pipeline(
        mode="quick",
        device_arg="mps",
        seed=20261126,
        output_path=tmp_path / "r4_t4.json",
        artifact_dir=tmp_path / "r4_t4_artifacts",
    )
    assert rep["preflight"]["anti_contamination"]["eval_nonce_leak_count"] == 0
    assert rep["preflight"]["requires_grad_false_all"] is True
    assert rep["preflight"]["scache_o1_init"]["delta_bytes"] == 0
    assert rep["preflight"]["scache_o1_post_mmap"]["delta_bytes"] == 0
    assert float(rep["meta"]["drv_peak_mb"]) <= 3584.0

    for k, hits in rep["watch_ops"].items():
        assert hits == [], f"R4 watch_ops[{k}] non-empty: {hits}"

    base = rep["baseline_untrained"]
    post = rep["post_anneal_mmap"]
    assert post["train_probe"]["loss_cap"] <= 0.65 * base["train_probe"]["loss_cap"]
    assert (base["heldout_prose_pt"]["bpb_strict_1e3"] - post["heldout_prose_pt"]["bpb_strict_1e3"]) >= 4.0
    assert (base["heldout_prose_en"]["bpb_strict_1e3"] - post["heldout_prose_en"]["bpb_strict_1e3"]) >= 4.0
    assert post["heldout_prose_pt"]["top1_byte_acc"] >= 0.06
    assert (base["heldout_prose_pt"]["out_of_cap_miss_rate"] - post["heldout_prose_pt"]["out_of_cap_miss_rate"]) >= 0.25
    assert (base["heldout_multihop_span"]["loss_cap"] - post["heldout_multihop_span"]["loss_cap"]) >= 0.30
    assert (base["heldout_multihop_span"]["bpb_strict_1e3"] - post["heldout_multihop_span"]["bpb_strict_1e3"]) >= 2.0
    assert post["heldout_multihop_pref"]["preferred_frac"] > 0.50
    assert post["heldout_golden_slice"]["p_perp_lang_cos"] >= 0.90
    assert post["heldout_golden_slice"]["p_perp_lang_cos"] > post["heldout_golden_slice"]["raw_s_world_cos"]

    pf3 = rep["pointflow_3d"]
    assert pf3["ot_loss_drop_pct"] >= 35.0
    assert pf3["ot_trajectory"][-1]["vel_cos"] >= 0.70
    assert pf3["chamfer_post_learn"]["drop_vs_init_pct"] >= 25.0
    assert pf3["chamfer_post_anneal"]["drop_vs_init_pct"] >= 20.0
    assert pf3["chat_vs_batch_cos"] >= 0.9999
    assert pf3["crosslingual_en_pt_3d_cos"] >= 0.999
    assert pf3["ooc_reply_abstained"] is True and pf3["ooc_geometry_3d_is_none"] is True

    pers = rep["persistence_and_parity"]
    assert pers["crc32_tamper_rejected"] is True
    assert pers["post_anneal_vs_mmap_cos"] >= 0.999
    assert pers["pointflow_post_anneal_vs_mmap_cos"] >= 0.9999
    assert pers["cpu_step_vs_seq_parity"]["bytes_128_plus_cosine"] >= 0.999


@pytest.mark.mps
@torch.no_grad()
def test_t4_03_interactive_multiturn_byte_chat_ghost_jump_zerosync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T4-03 (B4,B5,Q): Multi-turn byte chat + `GhostJump` + `RepeatDamper` + `0x00` OOC + `O(1)` D2H."""
    from scar_cache.core import SCache
    from scar_cache.speculative_ghost_jump import GhostJumpSpeculativeEngine
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    torch.manual_seed(20261127)
    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=2,
        enable_f2_coalescence=True, enable_post_bus_s2_escalation=True,
        enable_point_flow_3d=True, point_flow_num_points=64,
    )
    eng_cpu = ScarFieldEngine(cfg).to("cpu")
    for p in eng_cpu.parameters():
        p.requires_grad_(False)
    tr_warm = eng_cpu.create_harmonic_native_trainer(
        e8_lr=5e-2, pole_lr=5e-2, scalar_lr=1e-2, use_unified_voronoi_vernier=False
    )
    chat_turns = (
        ("Turn 1: O(1) SCache.", 8),
        ("Turn 2: MoS routing.", 64),
        ("Turn 3: 3D flow.", 64),
    )
    bx_warm = torch.tensor(
        [list((p.encode("ascii") * 3)[:32]) for p, _ in chat_turns],
        dtype=torch.long,
    )
    for _ in range(10):
        tr_warm.step_batch_(bx_warm, async_mode=True)

    eng = ScarFieldEngine(cfg).to(mps_device)
    eng.load_state_dict(eng_cpu.state_dict())
    for p in eng.parameters():
        p.requires_grad_(False)

    # Device interactive stream check
    st_dev = eng.init_state(1, device=mps_device)
    assert_zero_watch_ops(lambda: eng.step_byte_raw_scores_device(65, st_dev), label="t4_03_raw", dev=mps_device)
    assert_zero_watch_ops(lambda: eng.step_byte_interactive_device(66, st_dev), label="t4_03_int", dev=mps_device)

    # 3-turn chat preserving strictly O(1) state bytes & O(1) D2H across 8 vs 64 max_new_bytes
    st_chat = eng.init_state(1, device=mps_device)
    b0 = int(st_chat.total_state_bytes)
    d2h_by_len: Dict[int, int] = {}
    for turn_i, (prompt, max_b) in enumerate(chat_turns):
        rep, hits = profile_watch_ops_dispatch(
            lambda prompt=prompt, max_b=max_b: eng.generate_reply(
                prompt, state=st_chat, max_new_bytes=max_b,
                enable_ghost_jump_scouts=True, apply_repulsive_anti_loop=True,
                require_world_support=False, generate_3d_geometry=True,
            ),
            dev=mps_device,
        )
        counts = parse_watch_hit_counts(hits)
        for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts.get(bad, 0) == 0, f"Turn {turn_i} sync {bad}: {hits}"
        d2h_by_len[max_b] = counts.get("aten::d2h_copy", 0)
        assert rep.state_bytes == b0 and int(st_chat.total_state_bytes) == b0
        assert rep.abstained_0x00 is False and rep.bytes_generated > 0 and len(rep.text) > 0
        assert rep.geometry_3d is not None and bool(torch.isfinite(rep.geometry_3d).all())
    assert d2h_by_len[8] == d2h_by_len[64] and d2h_by_len[64] <= 2

    # GhostJump speculative engine across 4 vs 32 tokens
    class _HarmonicSpecModel:
        def __init__(self, dev: torch.device):
            self.device = dev

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            idx = torch.arange(32, device=self.device, dtype=torch.float32).view(1, 1, 32)
            logits = torch.cos((input_ids.float().unsqueeze(-1) + 1.0) * 0.19 + idx * 0.31)
            if scache is not None:
                k = make_harmonic_tensor((b, 32), device=self.device)
                v = make_harmonic_tensor((b, 32), seed_phase=0.5, device=self.device)
                if hasattr(scache, "write_key_value"):
                    scache.write_key_value(k[0], v[0])
                elif hasattr(scache, "record_scar"):
                    n_sl = int(getattr(scache, "num_slots", 1))
                    scache.record_scar(
                        k.unsqueeze(1).expand(b, n_sl, 32),
                        v.unsqueeze(1).expand(b, n_sl, 32),
                        surprise=0.5,
                    )
            return logits

    gj = GhostJumpSpeculativeEngine(_HarmonicSpecModel(mps_device), _HarmonicSpecModel(mps_device), max_draft_tokens=4)
    gj_d2h: Dict[int, int] = {}
    prompt_ids = torch.tensor([[1, 2, 3]], device=mps_device)
    for m_tok in (4, 32):
        d_cache = SCache(slot_dim=32, num_slots=8).to(mps_device)
        t_cache = SCache(slot_dim=32, num_slots=8).to(mps_device)
        res, hits_g = profile_watch_ops_dispatch(
            lambda d_cache=d_cache, t_cache=t_cache, m_tok=m_tok: gj.generate(
                prompt_ids,
                max_new_tokens=m_tok,
                draft_cache=d_cache,
                target_cache=t_cache,
                slot_dim=32,
                num_slots=8,
                record_reflex_trace=True,
                sync_for_timing=False,
            ),
            dev=mps_device,
        )
        counts_g = parse_watch_hit_counts(hits_g)
        for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts_g.get(bad, 0) == 0
        gj_d2h[m_tok] = counts_g.get("aten::d2h_copy", 0)
        assert res.draft_storage_discrepancy_bytes == 0 and res.target_storage_discrepancy_bytes == 0
        assert float(d_cache.W_scar.abs().max()) > 0.0
        assert float(t_cache.W_scar.abs().max()) > 0.0
    assert gj_d2h[4] == gj_d2h[32] and gj_d2h[32] <= 2

    # 0x00 OOC abstention
    eng.head.vacuum_kappa = 0.99
    rep_ooc = eng.generate_reply("zqvxk unknown", max_new_bytes=16, require_world_support=True, generate_3d_geometry=True)
    assert rep_ooc.abstained_0x00 is True and rep_ooc.geometry_3d is None


@pytest.mark.mps
@torch.no_grad()
def test_t4_04_mos_topk2_bsz16_t192_stress_workload_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T4-04 (B1,B2,B3,B5,Q): Full `MoS top_k=2` at `bsz=16, T=192, D=128` (`0` OOM, `<= 3.5 GiB`, Zero-Sync)."""
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=3)).to(mps_device)
    bank = MoSGeodesicDomainBank(128, 128, 128, top_k=2).to(mps_device)
    poles = build_harmonic_unit_frame(4, 128, phase_seed=9101, device=mps_device)
    for idx, name in enumerate(("prose", "reasoning", "code", "epistemic")):
        sp = bank.register_specialist(name, scar_rank=8, horizon_kappa=0.10, seed=2026091 + idx * 37, init_pole=poles[idx]).to(mps_device)
        with torch.no_grad():
            sp.gamma_form.fill_(0.45)
            sp.gamma_world.fill_(0.45)
    eng.mount_mos_domain_bank(bank)
    for p in eng.parameters():
        p.requires_grad_(False)

    tr = eng.create_harmonic_native_trainer()
    for si in range(5):
        bx = make_structured_utf8_batch(16, 192, step_idx=si, device=mps_device)
        m_lazy, hits = profile_watch_ops_dispatch(lambda: tr.step_batch_(bx, async_mode=True), dev=mps_device)
        assert hits == [], f"T4-04 step {si} WATCH_OPS: {hits}"
        val = float(m_lazy.flush_host()["loss_cap"]) if hasattr(m_lazy, "flush_host") else float(m_lazy["loss_cap"])
        assert torch.isfinite(torch.tensor(val))
        assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)

    hf = make_harmonic_tensor((3072, 128), seed_phase=0.22, device=mps_device)
    hw = make_harmonic_tensor((3072, 128), seed_phase=0.44, device=mps_device)
    bc = make_harmonic_tensor((3072, 128), seed_phase=0.66, device=mps_device)
    hf_o, hw_o = bank.forward(hf, hw, bc)
    hf_r, hw_r = assert_zero_watch_ops(lambda: bank.invert_bank(hf_o, hw_o, bc), label="t4_04_invert_3072", dev=mps_device)
    hf_c, hw_c = bank.forward(hf_r, hw_r, bc)
    assert cosine_similarity_flat(hf_c, hf_o) >= 0.9999
    assert float((hf_c - hf_o).abs().amax()) < 2e-5 and float((hw_c - hw_o).abs().amax()) < 2e-5
    assert_scache_o1_bytes(
        lambda t_len: int(eng.forward_sequence(make_structured_utf8_batch(1, t_len, device=mps_device), record_inversion_trace=False)["state"].total_state_bytes),
        lengths=(64, 192, 512),
    )
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


@pytest.mark.mps
@torch.no_grad()
def test_t4_05_macro_scout_geodesic_fleet_merge_and_distill_zerosync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T4-05 (B2,B3,B4,B5,Q): `MacroScoutGeodesicFleet` + `SharedCrystalMacroSwarm` + `VectorizedMacroScoutFleet` Zero-Sync."""
    from scar_field.batched_super_fleet import VectorizedMacroScoutFleet, VectorizedRoundBatch
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.macro_scout_fleet import MacroBatchSpec, MacroScoutGeodesicFleet, MacroScoutSpec, SharedCrystalMacroSwarm

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, enable_f2_coalescence=True, biorth_slots=4)
    master = ScarFieldEngine(cfg).to(mps_device)
    for p in master.parameters():
        p.requires_grad_(False)

    domains = ("prose", "reasoning", "code", "epistemic")
    specs = [MacroScoutSpec(name=d, weight=1.0, owns_biorth_organ=(i == 0)) for i, d in enumerate(domains)]
    sampler_batches = [
        [MacroBatchSpec(byte_ids=make_structured_utf8_batch(2, 32, step_idx=st + i * 7, device=mps_device)) for st in range(8)]
        for i in range(4)
    ]
    samplers = [
        lambda _eng, st, i=i, _b=sampler_batches: _b[i][st % len(_b[i])]
        for i in range(4)
    ]

    fleet = MacroScoutGeodesicFleet(master, specs, enable_sinkhorn_rebasin=True)
    _ = fleet.run_concurrent_round(samplers, local_steps=1, merge_after=True)
    tel_f, hits_f = profile_watch_ops_dispatch(lambda: fleet.run_concurrent_round(samplers, local_steps=4, merge_after=True), dev=mps_device)
    assert hits_f == [], f"Fleet WATCH_OPS: {hits_f}"
    assert float(tel_f.biorth_gain_after_merge) >= 0.32

    swarm = SharedCrystalMacroSwarm(master, num_workers=4, enable_sinkhorn_rebasin=True)
    _ = swarm.run_swarm_round(samplers, local_steps=1)
    tel_s, hits_s = profile_watch_ops_dispatch(lambda: swarm.run_swarm_round(samplers, local_steps=4), dev=mps_device)
    assert hits_s == [], f"Swarm WATCH_OPS: {hits_s}"
    assert tel_s.crystal_layers_distilled > 0
    assert math.isfinite(float(tel_s.mean_scar_innovation_fro))
    assert math.isfinite(float(tel_s.rebasin_mean_affinity_gain))
    assert float(tel_s.param_reduction_ratio_x) >= 1.0

    vfleet = VectorizedMacroScoutFleet(master, specs, enable_sinkhorn_rebasin=True)
    rb_batches = [
        VectorizedRoundBatch(
            byte_ids=torch.stack([make_structured_utf8_batch(2, 32, step_idx=st + i * 7, device=mps_device) for i in range(4)], dim=0)
        )
        for st in range(8)
    ]
    rb_fn = lambda _bank, st, _states, _b=rb_batches: _b[st % len(_b)]
    _ = vfleet.run_vectorized_round(rb_fn, local_steps=1, merge_after=True)
    tel_vf, hits_vf = profile_watch_ops_dispatch(lambda: vfleet.run_vectorized_round(rb_fn, local_steps=4, merge_after=True), dev=mps_device)
    assert hits_vf == [], f"VectorizedFleet WATCH_OPS: {hits_vf}"
    assert float(tel_vf.biorth_gain_after_merge) >= 0.55

    master.assert_zero_legacy_modules()
    assert all(not p.requires_grad for p in master.parameters())
    probe = make_structured_utf8_batch(2, 32, step_idx=99, device=mps_device)
    loss_eval = master.compute_loss(probe)["loss_cap"]
    assert bool(torch.isfinite(loss_eval))
    assert_scache_o1_bytes(
        lambda t_len: int(master.forward_sequence(make_structured_utf8_batch(1, t_len, device=mps_device), record_inversion_trace=False)["state"].total_state_bytes),
        lengths=(64, 192, 512),
    )
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)

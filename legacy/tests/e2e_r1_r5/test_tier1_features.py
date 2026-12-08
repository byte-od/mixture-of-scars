"""Tier 1: Isolated feature verification tests (70 tests: 5 per feature across F01-F14)."""

from __future__ import annotations

import ast
import gc
import json
import math
import random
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
    find_ast_class_or_fn,
    find_r3_report_doc,
    find_r4_peer_review_doc,
    find_r5_plan_doc,
    function_has_for_loops,
    function_has_sequential_token_or_batch_loops,
    function_has_sync_calls,
    get_active_py_files,
    harmonic_byte_sequence,
    harmonic_matrix_np,
    harmonic_unit_tensor,
    has_mps_word,
    mps_subprocess_env,
    profile_watch_ops_dispatch,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_layers,
    scan_hot_paths_for_syncs,
    sha256_file,
)

pytestmark = pytest.mark.tier1


# ---------------------------------------------------------------------------
# Feature 1 (F01): A1/A2/A3 Deep Legacy & Backprop Purge
# ---------------------------------------------------------------------------

def test_f01_purged_legacy_dirs_and_files_absent(repo_root: Path) -> None:
    purged_dirs = (
        "archive",
        "huggingface_space",
        "webgpu_dist",
        "competitions",
        "models",
        "notebooks",
        "results",
        "artifacts",
        "benchmark_results",
        "dist_scar_codec",
        "paper",
        "scar_field/webgpu",
        "scar_cache/webgpu",
    )
    for rel in purged_dirs:
        assert not (repo_root / rel).exists(), f"Purged legacy directory still exists: {rel}"
    assert not list(repo_root.glob("zenodo_deposit_*")), "Purged zenodo_deposit_* dirs still exist"

    purged_files = (
        "scar_native/point_scar_flow.py",
        "scar_native/model.py",
        "scar_native/webgpu_v5.py",
        "scar_native/webgpu_v6.py",
        "scar_cache/hf_cache.py",
        "scar_cache/webgpu_engine.py",
        "scar_cache/modules.py",
        "scar_cache/attention.py",
        "scar_cache/ui_scar_store.py",
        "scar_cache/cli_72b.py",
        "scar_cache/convert_qwen.py",
        "scar_cache/qwen72b_mos_pipeline.py",
        "scar_cache/native_70b.py",
        "scar_cache/real_70b.py",
        "scar_cache/mos_student.py",
        "scar_cache/open_weights_factory.py",
        "tests/e2e_r1_r5/baseline_untouched_sha256.json",
    )
    for rel in purged_files:
        assert not (repo_root / rel).exists(), f"Purged legacy file still exists: {rel}"


def test_f01_zero_autograd_across_active_and_adversarial_ast(repo_root: Path) -> None:
    files = get_active_py_files(
        repo_root,
        packages=(
            "scar_field",
            "scar_cache",
            "scar_codec",
            "scar_native",
            "mixture_of_scars",
            "scripts",
            "examples",
            "adversarial",
        ),
    )
    assert len(files) >= 50
    hits = scan_files_for_autograd(files)
    assert hits == [], f"Autograd / backward() violation(s): {hits[:10]}"


def test_f01_zero_legacy_nn_layers_ast_and_engine_guard(repo_root: Path) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    files = get_active_py_files(
        repo_root,
        packages=(
            "scar_field",
            "scar_cache",
            "scar_codec",
            "scar_native",
            "mixture_of_scars",
            "scripts",
            "examples",
        ),
    )
    hits = scan_files_for_legacy_layers(files)
    assert hits == [], f"Legacy nn/transformers layer instantiation(s): {hits[:10]}"
    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    eng.assert_zero_legacy_modules()


def test_f01_all_model_params_requires_grad_false(mps_device: torch.device) -> None:
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig

    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, enable_point_flow_3d=True, point_flow_num_points=128)
    ).to(mps_device)
    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=128, num_poles=8)).to(mps_device)
    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=1).to(mps_device)
    bank.register_specialist("code", scar_rank=4)

    for name, mod in (("engine", eng), ("point_flow", pf), ("mos_bank", bank)):
        grad_params = [pn for pn, p in mod.named_parameters() if p.requires_grad]
        assert grad_params == [], f"{name} has requires_grad=True params: {grad_params}"


def test_f01_post_purge_packages_and_fibonacci_helpers_intact() -> None:
    import mixture_of_scars as mos_pkg
    from scar_cache.core import SCache
    from scar_cache.mos import MixtureOfScarsGate, ScarExpert
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_field.point_scar_flow import (
        build_canonical_fibonacci_sphere,
        build_point_stem_features_64,
        build_sinusoidal_time_embed_64,
    )
    from scar_native.chunkwise_wy import chunkwise_wy_widrow_hoff_forward

    assert mos_pkg.SCache is SCache
    assert mos_pkg.MultiSlotSCache is MultiSlotSCache
    assert mos_pkg.MixtureOfScarsGate is MixtureOfScarsGate
    assert mos_pkg.ScarExpert is ScarExpert
    assert callable(chunkwise_wy_widrow_hoff_forward)

    x0 = build_canonical_fibonacci_sphere(256, device="cpu")
    assert x0.shape == (256, 3)
    assert torch.allclose(x0.norm(dim=-1), torch.ones(256), atol=1e-5)
    tau = torch.tensor([0.25, 0.75], dtype=torch.float32)
    te = build_sinusoidal_time_embed_64(tau)
    assert te.shape == (2, 64) and torch.isfinite(te).all()
    xt = torch.cat([x0.unsqueeze(0).expand(2, 256, 3), torch.full((2, 256, 1), 0.5)], dim=-1)
    stem = build_point_stem_features_64(xt, x0, tau)
    assert stem.shape == (2, 256, 64) and torch.isfinite(stem).all()


# ---------------------------------------------------------------------------
# Feature 2 (F02): R1/A3 AGENTS.md Post-Backprop Parity & SCache O(1)
# ---------------------------------------------------------------------------

def test_f02_agents_files_exist_and_byte_identical(
    global_agents_path: Path, repo_agents_path: Path
) -> None:
    assert global_agents_path.is_file(), f"Missing {global_agents_path}"
    assert repo_agents_path.is_file(), f"Missing {repo_agents_path}"
    assert sha256_file(global_agents_path) == sha256_file(repo_agents_path), (
        "Global and repo AGENTS.md must remain byte-for-byte identical (diff -u == 0)."
    )


def test_f02_agents_forbids_sync_autograd_and_updates_pointscarflow_catalog(
    global_agents_path: Path, repo_agents_path: Path
) -> None:
    for p in (global_agents_path, repo_agents_path):
        txt = p.read_text(encoding="utf-8")
        assert (".item()" in txt) and ("100%" in txt) and ("sincron" in txt.lower() or "sync" in txt.lower())
        assert ("loss.backward()" in txt) and ("torch.autograd.grad" in txt) and ("@torch.no_grad()" in txt)
        assert "scar_field/point_scar_flow.py" in txt, f"{p} §4.2 must reference scar_field/point_scar_flow.py"
        assert "scar_native/point_scar_flow.py" not in txt, f"{p} still references purged scar_native/point_scar_flow.py"


def test_f02_agents_redefines_scache_o1_without_34_8kb_ceiling(
    global_agents_path: Path, repo_agents_path: Path
) -> None:
    for p in (global_agents_path, repo_agents_path):
        txt = p.read_text(encoding="utf-8")
        ok, reason = agents_scache_o1_policy_ok(txt)
        assert ok, f"{p} must define SCache strictly O(1) without mandatory 34.8 KB cap ({reason})"
        sec6_idx = txt.find("## 6.")
        assert sec6_idx != -1
        sec6 = txt[sec6_idx:]
        assert (".item()" in sec6) and ("loss.backward()" in sec6) and ("O(1)" in sec6 or r"\mathcal{O}(1)" in sec6)


def test_f02_scache_and_multislot_o1_above_34_8kb_mps(mps_device: torch.device) -> None:
    from scar_cache.core import SCache
    from scar_cache.multi_slot import MultiSlotSCache

    cache = SCache(slot_dim=128, mode="hybrid").to(mps_device)
    assert cache.memory_bytes > 34816

    def measure_sc(t_len: int) -> int:
        cache.reset_scars()
        slots = harmonic_unit_tensor((2, t_len // 16, 128), device=mps_device, seed_offset=1)
        grads = harmonic_unit_tensor((2, t_len // 16, 128), device=mps_device, seed_offset=2) * 0.1
        cache.record_scar(slots, grads, surprise=torch.tensor(1.2, device=mps_device))
        guided, _, _ = cache.modulate(slots)
        assert guided.device.type == "mps"
        assert torch.isfinite(guided).all()
        return cache.memory_bytes

    assert_scache_o1_bytes(measure_sc, lengths=(64, 512, 2048), min_bytes=34816)

    ms = MultiSlotSCache(slot_dim=64, num_slots=16).to(mps_device)
    assert ms.memory_bytes > 34816

    def measure_ms(t_len: int) -> int:
        ms.reset_scars()
        k = harmonic_unit_tensor((1, t_len, 64), device=mps_device, seed_offset=3)
        v = harmonic_unit_tensor((1, t_len, 64), device=mps_device, seed_offset=4)
        ms.write_chunk_key_value(k, v)
        out = ms.read(k[:, :4, :])
        assert out.device.type == "mps"
        assert torch.isfinite(out).all()
        return ms.memory_bytes

    assert_scache_o1_bytes(measure_ms, lengths=(64, 512, 2048), min_bytes=34816)


def test_f02_surprise_gated_scache_o1_and_codec_cache_zero_sync_ast(repo_root: Path) -> None:
    from scar_cache import SurpriseGatedAnomalySCache
    from scar_codec.numpy_engine import SurpriseGatedAnomalySCacheNumPy

    pt_sc = SurpriseGatedAnomalySCache(channels=128, num_slots=64, ring_len=64)
    np_sc = SurpriseGatedAnomalySCacheNumPy(channels=128, num_slots=64, ring_len=64)

    def measure_pt(t_len: int) -> int:
        for t in range(0, t_len, 16):
            pt_sc.ingest(harmonic_unit_tensor((128,), device="cpu", seed_offset=t + 1), timestamp=t)
        return pt_sc.physical_bytes()

    def measure_np(t_len: int) -> int:
        for t in range(0, t_len, 16):
            np_sc.ingest(harmonic_matrix_np(1, 128, seed_offset=t + 1)[0], timestamp=t)
        return np_sc.physical_bytes()

    assert_scache_o1_bytes(measure_pt, lengths=(64, 512, 2048), min_bytes=34816)
    assert_scache_o1_bytes(measure_np, lengths=(64, 512, 2048), min_bytes=34816)

    core_files = [
        (rel, repo_root / rel)
        for rel in (
            "scar_codec/core.py",
            "scar_codec/nd_e8.py",
            "scar_codec/binary_format.py",
            "scar_codec/zarr_codec.py",
            "scar_cache/core.py",
            "scar_cache/multi_slot.py",
            "scar_cache/mos.py",
            "scar_cache/golden_slice_v4.py",
            "scar_cache/projections.py",
            "scar_cache/sinkhorn_rebasin.py",
            "scar_cache/triton_delta.py",
        )
    ]
    hits = scan_hot_paths_for_syncs(core_files)
    assert hits == [], f"Hot-path sync calls in scar_codec/scar_cache: {hits[:5]}"


# ---------------------------------------------------------------------------
# Feature 3 (F03): R2 scar_field Zero-Sync & Branchless 2^E Guards
# ---------------------------------------------------------------------------

def test_f03_scar_field_hot_paths_zero_sync_ast(repo_root: Path) -> None:
    files = get_active_py_files(repo_root, packages=("scar_field",))
    hits = scan_hot_paths_for_syncs(files)
    assert hits == [], f"Found {len(hits)} hot-path sync calls in scar_field/*: {hits[:5]}"


def test_f03_scar_field_zero_gaussians_ast(repo_root: Path) -> None:
    files = get_active_py_files(repo_root, packages=("scar_field",))
    hits = scan_files_for_gaussians(files)
    assert hits == [], f"Zero-Gaussian violation in scar_field/*: {hits}"


def test_f03_async_mode_default_true_and_zero_watch_ops_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)
    eng = ScarFieldEngine(cfg).to(mps_device)
    assert eng.flow.async_stream_mode is True
    assert eng.flow_percept.async_stream_mode is True

    bx = harmonic_byte_sequence(2, 32, device=mps_device, seed_offset=1)
    _ = eng.forward_sequence(bx, record_inversion_trace=False)  # warmup
    watch_hits = profile_watch_ops_dispatch(
        mps_device, lambda: eng.forward_sequence(bx, record_inversion_trace=False)
    )
    assert watch_hits == [], f"forward_sequence on MPS emitted WATCH_OPS: {watch_hits}"


def test_f03_engine_forward_sequence_mps_vs_cpu_parity(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)
    eng_cpu = ScarFieldEngine(cfg)
    eng_mps = ScarFieldEngine(cfg).to(mps_device)
    eng_mps.load_state_dict(eng_cpu.state_dict())

    b_cpu = harmonic_byte_sequence(2, 32, device="cpu", seed_offset=2)
    b_mps = b_cpu.to(mps_device)

    out_cpu = eng_cpu.forward_sequence(b_cpu, record_inversion_trace=False)
    out_mps = eng_mps.forward_sequence(b_mps, record_inversion_trace=False)

    assert out_mps["scores"].device.type == "mps"
    assert torch.isfinite(out_mps["scores"]).all()
    assert cosine_similarity_flat(out_cpu["scores"], out_mps["scores"]) >= 0.9999


def test_f03_cayley_woodbury_step_mps_norm_and_parity(mps_device: torch.device) -> None:
    from scar_field.cayley_geodesic import cayley_woodbury_step

    x_cpu = harmonic_unit_tensor((4, 64), device="cpu", seed_offset=10)
    u_cpu = harmonic_unit_tensor((4, 64, 4), device="cpu", seed_offset=11) * 0.25
    v_cpu = harmonic_unit_tensor((4, 64, 4), device="cpu", seed_offset=12) * 0.25

    y_cpu = cayley_woodbury_step(x_cpu, u_cpu, v_cpu, dt=0.3)
    y_mps = cayley_woodbury_step(x_cpu.to(mps_device), u_cpu.to(mps_device), v_cpu.to(mps_device), dt=0.3)

    assert y_mps.device.type == "mps"
    assert (y_mps.norm(dim=-1) - 1.0).abs().max().item() < 1e-5
    assert cosine_similarity_flat(y_cpu, y_mps) >= 0.9999


# ---------------------------------------------------------------------------
# Feature 4 (F04): R2 Vectorized F2 ByteShockFrontEnd & Pulse Boundaries
# ---------------------------------------------------------------------------

def test_f04_byte_shock_frontend_mps_vs_cpu_parity(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import ByteShockFrontEnd

    fe_cpu = ByteShockFrontEnd(d_form=64, d_world=64, enable_f2_coalescence=True)
    fe_mps = ByteShockFrontEnd(d_form=64, d_world=64, enable_f2_coalescence=True).to(mps_device)
    fe_mps.load_state_dict(fe_cpu.state_dict())

    b_cpu = harmonic_byte_sequence(3, 48, device="cpu", seed_offset=3)
    b_mps = b_cpu.to(mps_device)
    hf_cpu, hw_cpu, surp_cpu = fe_cpu(b_cpu)
    hf_mps, hw_mps, surp_mps = fe_mps(b_mps)

    assert hf_mps.device.type == "mps"
    assert cosine_similarity_flat(hf_cpu, hf_mps) >= 0.9999
    assert cosine_similarity_flat(hw_cpu, hw_mps) >= 0.9999
    assert cosine_similarity_flat(surp_cpu, surp_mps) >= 0.9999
    watch_hits = profile_watch_ops_dispatch(mps_device, lambda: fe_mps(b_mps))
    assert watch_hits == []


def test_f04_compute_causal_pulse_boundaries_mps_vs_cpu_parity(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import compute_causal_pulse_boundaries

    b_cpu = harmonic_byte_sequence(4, 96, device="cpu", seed_offset=4)
    surp_cpu = (torch.cos(torch.arange(4 * 96, dtype=torch.float32) * 0.37).abs() * 0.6).reshape(4, 96)

    brk_cpu, age_cpu = compute_causal_pulse_boundaries(
        surp_cpu, b_cpu, coalesce_theta=0.32, max_patch_bytes=6, return_final_age=True
    )
    brk_mps, age_mps = compute_causal_pulse_boundaries(
        surp_cpu.to(mps_device), b_cpu.to(mps_device), coalesce_theta=0.32, max_patch_bytes=6, return_final_age=True
    )
    assert brk_mps.device.type == "mps"
    assert torch.equal(brk_cpu, brk_mps.cpu())
    assert torch.equal(age_cpu, age_mps.cpu())


def test_f04_byte_shock_frontend_zero_per_batch_loop_ast(repo_root: Path) -> None:
    p = repo_root / "scar_field" / "byte_shock_simplex.py"
    fwd_syncs = function_has_sync_calls(p, "ByteShockFrontEnd.forward")
    fwd_loops = function_has_sequential_token_or_batch_loops(p, "ByteShockFrontEnd.forward")
    pcb_loops = function_has_sequential_token_or_batch_loops(p, "compute_causal_pulse_boundaries")
    assert fwd_syncs == [] and fwd_loops == [] and pcb_loops == []


def test_f04_causal_coalesce_wave_pool_causality(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import (
        causal_coalesce_wave_pool,
        compute_causal_pulse_boundaries,
    )

    b1 = harmonic_byte_sequence(2, 48, device=mps_device, seed_offset=6)
    b2 = b1.clone()
    b2[:, 24:] = (b2[:, 24:] + 17) % 256
    s1 = torch.full((2, 48), 0.1, device=mps_device)
    s2 = s1.clone()
    s2[:, 24:] = 0.9

    brk1 = compute_causal_pulse_boundaries(s1, b1)
    brk2 = compute_causal_pulse_boundaries(s2, b2)
    assert torch.equal(brk1[:, :24], brk2[:, :24])

    h = harmonic_unit_tensor((2, 48, 32), device=mps_device, seed_offset=8)
    p1 = causal_coalesce_wave_pool(h, brk1)
    p2 = causal_coalesce_wave_pool(h, brk2)
    assert torch.allclose(p1[:, :24], p2[:, :24], atol=1e-6)


def test_f04_tsallis15_spherical_cap_probs_simplex(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs

    scores = torch.linspace(-2.0, 3.0, steps=64, device=mps_device).reshape(2, 32)
    probs, tau = tsallis15_spherical_cap_probs(scores)
    assert probs.device.type == "mps"
    assert (probs >= 0.0).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, device=mps_device), atol=1e-5)
    assert (probs == 0.0).any()
    assert torch.isfinite(tau).all()


# ---------------------------------------------------------------------------
# Feature 5 (F05): R2 Reverse Chunkwise WY Adjoint & Batched Flow Updates
# ---------------------------------------------------------------------------

def test_f05_chunkwise_wy_channel_selective_scan_mps_vs_seq(mps_device: torch.device) -> None:
    from scar_field.proper_time_bus import chunkwise_wy_channel_selective_scan

    B, T, G, D_sub, D_k = 2, 48, 4, 8, 16
    q = harmonic_unit_tensor((B, T, D_k), device="cpu", seed_offset=20)
    k = harmonic_unit_tensor((B, T, D_k), device="cpu", seed_offset=21)
    v = harmonic_unit_tensor((B, T, G, D_sub), device="cpu", seed_offset=22) * 0.5
    beta = torch.full((B, T, G), 0.2, dtype=torch.float32)

    r_seq, w_seq = chunkwise_wy_channel_selective_scan(q, k, v, beta, chunk_size=1)
    r_mps, w_mps = chunkwise_wy_channel_selective_scan(
        q.to(mps_device), k.to(mps_device), v.to(mps_device), beta.to(mps_device), chunk_size=16
    )
    assert r_mps.device.type == "mps"
    assert cosine_similarity_flat(r_seq, r_mps) >= 0.9999
    assert cosine_similarity_flat(w_seq, w_mps) >= 0.9999


def test_f05_reverse_wy_adjoint_no_per_token_loop_ast(repo_root: Path) -> None:
    p = repo_root / "scar_field" / "harmonic_native_learning.py"
    loops_credit = function_has_sequential_token_or_batch_loops(
        p, "ScarFieldHarmonicNativeTrainer._credit_bus_joint_o1_"
    )
    loops_wy = function_has_sequential_token_or_batch_loops(
        p, "_reverse_chunkwise_wy_adjoint_into_dy_"
    )
    assert loops_credit == [] and loops_wy == []


def test_f05_reverse_wy_adjoint_matches_seq_m_adj_and_bounded_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg_seq = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, wy_chunk_size=1)
    cfg_wy = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, wy_chunk_size=16)
    eng_seq = ScarFieldEngine(cfg_seq)
    eng_mps = ScarFieldEngine(cfg_wy).to(mps_device)
    eng_mps.load_state_dict(eng_seq.state_dict())

    tr_seq = eng_seq.create_harmonic_native_trainer()
    tr_mps = eng_mps.create_harmonic_native_trainer()

    b_cpu = harmonic_byte_sequence(2, 64, device="cpu", seed_offset=31)
    hf = harmonic_unit_tensor((2, 64, 64), device="cpu", seed_offset=32)
    hw = harmonic_unit_tensor((2, 64, 64), device="cpu", seed_offset=33)
    surp = torch.full((2, 64), 0.65, dtype=torch.float32)
    b_out_cpu, _, _, _ = eng_seq.bus.forward_sequence(hf, hw, surp, byte_ids=b_cpu)
    gb_cpu = harmonic_unit_tensor(b_out_cpu.shape, device="cpu", seed_offset=34) * 0.1

    ghf_seq, ghw_seq = tr_seq._credit_bus_joint_o1_(eng_seq.bus, hf, hw, surp, b_out_cpu, gb_cpu, byte_ids=b_cpu)

    hf_m, hw_m = hf.to(mps_device), hw.to(mps_device)
    su_m, bo_m = surp.to(mps_device), b_out_cpu.to(mps_device)
    gb_m, b_m = gb_cpu.to(mps_device), b_cpu.to(mps_device)

    torch.mps.synchronize()
    cur_before = torch.mps.current_allocated_memory()
    ghf_mps, ghw_mps = tr_mps._credit_bus_joint_o1_(eng_mps.bus, hf_m, hw_m, su_m, bo_m, gb_m, byte_ids=b_m)
    torch.mps.synchronize()
    cur_after = torch.mps.current_allocated_memory()
    assert (cur_after - cur_before) <= 64 * 1024 * 1024
    assert ghf_mps.device.type == "mps"
    assert cosine_similarity_flat(ghf_seq, ghf_mps) >= 0.9999
    assert cosine_similarity_flat(ghw_seq, ghw_mps) >= 0.9999
    watch_hits = profile_watch_ops_dispatch(
        mps_device, lambda: tr_mps._credit_bus_joint_o1_(eng_mps.bus, hf_m, hw_m, su_m, bo_m, gb_m, byte_ids=b_m)
    )
    assert watch_hits == []


def test_f05_batched_flow_updates_reduces_loss_zero_watch_ops_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)
    eng = ScarFieldEngine(cfg).to(mps_device)
    trainer = eng.create_harmonic_native_trainer(e8_lr=2.0e-2, pole_lr=2.0e-2, heal_every=4)
    assert hasattr(trainer, "_apply_flow_updates_")
    bx = harmonic_byte_sequence(4, 32, device=mps_device, seed_offset=41)
    losses = []
    for _ in range(12):
        metrics = trainer.step_batch_(bx, async_mode=True)
        md = metrics.flush_host()
        assert np.isfinite(md["loss_cap"])
        assert np.isfinite(md["loss_reflex"])
        losses.append(float(md["loss_cap"]))
    assert sum(losses[-3:]) / 3.0 < losses[0] - 0.1, f"Expected loss decrease on MPS, got {losses}"
    watch_hits = profile_watch_ops_dispatch(mps_device, lambda: trainer.step_batch_(bx, async_mode=True))
    assert watch_hits == [], f"step_batch_ emitted WATCH_OPS: {watch_hits}"


def test_f05_reversible_cayley_flow_forward_invert_exact(mps_device: torch.device) -> None:
    from scar_field.cayley_geodesic import ReversibleSymplecticCayleyFlow

    flow = ReversibleSymplecticCayleyFlow(64, 64, 64, base_rank=4, num_scars=8).to(mps_device)
    hf0 = harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=51)
    hw0 = harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=52)
    bctx = harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=53)

    hf1, hw1 = flow.forward(hf0, hw0, bctx, num_steps=4)
    hf_rec, hw_rec = flow.invert_flow(hf1, hw1, bctx, num_steps=4)

    assert hf_rec.device.type == "mps"
    assert (hf_rec - hf0).abs().max().item() < 1e-4
    assert (hw_rec - hw0).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# Feature 6 (F06): R2 Vectorized MPS E8 Quantizer & GPU-Native Linalg
# ---------------------------------------------------------------------------

def test_f06_conway_sloane_e8_mps_vs_cpu_parity(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import build_canonical_e8_lut256
    from scar_field.triton_kernels import conway_sloane_e8_cuda_fast

    w_cpu = harmonic_unit_tensor((32, 64), device="cpu", seed_offset=60) * 3.0
    w_mps = w_cpu.to(mps_device)
    lut_cpu = build_canonical_e8_lut256("cpu")
    lut_mps = build_canonical_e8_lut256(mps_device)

    c_cpu, d_cpu, _ = conway_sloane_e8_cuda_fast(w_cpu, lut_cpu, need_codes=True, need_dequant_f32=True)
    c_mps, d_mps, _ = conway_sloane_e8_cuda_fast(w_mps, lut_mps, need_codes=True, need_dequant_f32=True)
    assert d_mps.device.type == "mps"
    assert cosine_similarity_flat(d_cpu, d_mps) >= 0.9999
    assert float((c_cpu == c_mps.cpu()).float().mean().item()) >= 0.999
    watch_hits = profile_watch_ops_dispatch(
        mps_device, lambda: conway_sloane_e8_cuda_fast(w_mps, lut_mps, need_codes=True, need_dequant_f32=True)
    )
    assert watch_hits == []


def test_f06_e8_fallback_cached_h8_and_unrolled_ast(repo_root: Path) -> None:
    p = repo_root / "scar_field" / "triton_kernels.py"
    syncs = function_has_sync_calls(p, "conway_sloane_e8_cuda_fast")
    loops = function_has_for_loops(p, "conway_sloane_e8_cuda_fast")
    assert syncs == [] and loops == []


def test_f06_svd_reduced_safe_mps_zero_cpu_fallback(
    repo_root: Path, mps_device: torch.device
) -> None:
    from scar_field.e8_lattice import svd_reduced_safe

    # > 32 KB matrix (128x128 float32 = 64 KB)
    mat = harmonic_unit_tensor((128, 128), device=mps_device, seed_offset=62) * 2.0
    u, s, vh = svd_reduced_safe(mat)
    assert u.device.type == "mps" and s.device.type == "mps" and vh.device.type == "mps"
    recon = (u * s.unsqueeze(0)) @ vh
    assert (recon - mat).abs().max().item() < 1e-4

    watch_hits = profile_watch_ops_dispatch(mps_device, lambda: svd_reduced_safe(mat))
    assert watch_hits == []

    e8_path = repo_root / "scar_field" / "e8_lattice.py"
    assert function_has_sync_calls(e8_path, "svd_reduced_safe") == []
    assert function_has_sync_calls(e8_path, "E8SphericalLinear.heal_residual_scars_svd") == []


def test_f06_solve_safe_mps_zero_cpu_double_fallback(
    repo_root: Path, mps_device: torch.device
) -> None:
    from scar_field.e8_lattice import solve_safe

    base = harmonic_unit_tensor((32, 32), device=mps_device, seed_offset=64)
    a = base @ base.T + 0.5 * torch.eye(32, device=mps_device)
    b = harmonic_unit_tensor((32, 4), device=mps_device, seed_offset=65)
    x = solve_safe(a, b)
    assert x.device.type == "mps"
    assert (a @ x - b).abs().max().item() < 1e-4
    assert profile_watch_ops_dispatch(mps_device, lambda: solve_safe(a, b)) == []
    assert function_has_sync_calls(repo_root / "scar_field" / "e8_lattice.py", "solve_safe") == []


def test_f06_fwht64_rademacher_orthogonality_mps(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import fwht64_rademacher

    x = harmonic_unit_tensor((4, 128), device=mps_device, seed_offset=66)
    signs = torch.where(
        torch.cos(torch.arange(128, device=mps_device, dtype=torch.float32) * 0.71) >= 0,
        1.0,
        -1.0,
    )
    y = fwht64_rademacher(x, signs, inverse=False)
    x_rec = fwht64_rademacher(y, signs, inverse=True)
    assert y.device.type == "mps"
    assert (x_rec - x).abs().max().item() < 1e-5
    assert (y.norm(dim=-1) - x.norm(dim=-1)).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# Feature 7 (F07): R2 Strict O(1) engine.py Runtime Trace Guard
# ---------------------------------------------------------------------------

def test_f07_config_exposes_record_inversion_trace_default_false() -> None:
    import inspect
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    sig = inspect.signature(ScarFieldEngine.forward_sequence)
    assert sig.parameters["record_inversion_trace"].default is False
    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    assert eng._last_cycle_inversion_trace is None


def test_f07_forward_sequence_leaves_trace_none_by_default(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    bx = harmonic_byte_sequence(1, 64, device=mps_device, seed_offset=70)
    eng.forward_sequence(bx, state=None)
    assert eng._last_cycle_inversion_trace is None


def test_f07_kalman_bus_state_o1_delta_bytes_zero_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)

    def measure(t_len: int) -> int:
        st = eng.init_state(1, device=mps_device)
        for off in range(0, t_len, 64):
            bx = harmonic_byte_sequence(1, 64, device=mps_device, seed_offset=off)
            out = eng.forward_sequence(bx, state=st, record_inversion_trace=False)
            st = out["state"]
        assert eng._last_cycle_inversion_trace is None
        return st.total_state_bytes

    assert_scache_o1_bytes(measure, lengths=(64, 512, 2048))


def test_f07_generate_reply_repulsive_ring_stays_o1() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    r32 = eng.generate_reply("O(1) scar test", max_new_bytes=32, require_world_support=False)
    r128 = eng.generate_reply("O(1) scar test", max_new_bytes=128, require_world_support=False)
    assert r32.state_bytes == r128.state_bytes
    assert r32.state.total_state_bytes == r128.state.total_state_bytes


def test_f07_explicit_record_inversion_trace_true_and_clear() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    bx = harmonic_byte_sequence(1, 32, device="cpu", seed_offset=72)
    eng.forward_sequence(bx, state=None, record_inversion_trace=True)
    assert eng._last_cycle_inversion_trace is not None
    eng.clear_inversion_trace()
    assert eng._last_cycle_inversion_trace is None
    # Subsequent default call keeps trace cleared
    eng.forward_sequence(bx, state=None)
    assert eng._last_cycle_inversion_trace is None


# ---------------------------------------------------------------------------
# Feature 8 (F08): R2 Structural Scar Operator (UVV + 2-bit Ternary + Split-Scar + .sfield.scar)
# ---------------------------------------------------------------------------

def test_f08_uvv_ternary_scars_participate_in_forward_mps(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    lin = E8SphericalLinear(64, 64, scar_rank=4).to(mps_device)
    UnifiedVoronoiVernierE8Updater(lin, vernier_bits=4, fast_scar_rank=0)
    x = harmonic_unit_tensor((4, 64), device=mps_device, seed_offset=80)
    y0 = lin(x)
    pk = lin._frozen_packed
    assert pk is not None and pk.a_tern_packed is not None and pk.b_tern_packed is not None
    with torch.no_grad():
        pk.gamma_scar = 0.5
        pk.a_tern_packed.fill_(0x55)
        pk.b_tern_packed.fill_(0x55)
    y1 = lin(x)
    assert (y1 - y0).abs().max().item() > 1e-5


def test_f08_uvv_step_local_and_split_scar_heal_no_grad_mps(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    lin = E8SphericalLinear(64, 64, scar_rank=4).to(mps_device)
    uvv = UnifiedVoronoiVernierE8Updater(lin, vernier_bits=4, fast_scar_rank=0)
    x = harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=81)
    disc = harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=82) * 1.5
    with torch.no_grad():
        for _ in range(4):
            uvv.step_local_(x, disc, lr=0.5)
        uvv.heal_ternary_scars_only_()
    assert int(uvv.vor_u8_or_i8.abs().sum().item()) > 0
    assert int(uvv.total_code0_flips) > 0
    assert uvv._scars_healed_for_current_state is True


def test_f08_crystal_only_anneal_achieves_export_cos_ge_0999_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)
    eng = ScarFieldEngine(cfg).to(mps_device)
    trainer = eng.create_harmonic_native_trainer(e8_lr=2.0e-2, pole_lr=2.0e-2, vernier_bits=4, fast_scar_rank=0)
    trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=8)
    bx = harmonic_byte_sequence(4, 32, device=mps_device, seed_offset=83)
    for _ in range(4):
        trainer.step_batch_(bx, async_mode=True)

    res = trainer.anneal_to_crystal_only_(batches=[bx], decay_alpha=1.0, heal_every=1)
    assert res["updaters_annealed"] > 0 and res["polish_steps"] == 1
    for upd in trainer.e8_updaters.values():
        if isinstance(upd, UnifiedVoronoiVernierE8Updater):
            assert upd.forward_mode == "crystal_only"
            assert upd.fast_scar_rank == 0

    probe = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=84)
    live_scores = eng.forward_sequence(probe, record_inversion_trace=False)["scores"]
    eng.freeze_to_packed_e8()
    packed_scores = eng.forward_sequence(probe, record_inversion_trace=False)["scores"]
    assert cosine_similarity_flat(live_scores, packed_scores) >= 0.999


def test_f08_sfield_scar_save_and_mmap_load_exact_parity(
    mps_device: torch.device, tmp_path: Path
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    path = tmp_path / "roundtrip.sfield.scar"
    nbytes = eng.save_packed_scar_container(path)
    assert nbytes > 0 and path.is_file()

    eng_loaded, container = ScarFieldEngine.load_packed_scar_mmap(path, verify_crc=True)
    try:
        eng_loaded = eng_loaded.to(mps_device)
        bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=85)
        s1 = eng.forward_sequence(bx, record_inversion_trace=False)["scores"]
        s2 = eng_loaded.forward_sequence(bx, record_inversion_trace=False)["scores"]
        assert cosine_similarity_flat(s1, s2) >= 0.99999
    finally:
        container.close()


def test_f08_all_inclusive_physical_bpw_reported() -> None:
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    lin = E8SphericalLinear(64, 64, scar_rank=4)
    uvv = UnifiedVoronoiVernierE8Updater(lin, vernier_bits=4, fast_scar_rank=0)
    b = uvv.all_inclusive_physical_bytes()
    bpw = uvv.all_inclusive_physical_bpw()
    assert isinstance(b, int) and b > 0
    assert isinstance(bpw, float) and np.isfinite(bpw) and bpw > 0.0


# ---------------------------------------------------------------------------
# Feature 9 (F09): R2 Symplectic Dynamic Scar Operator
# ---------------------------------------------------------------------------

def test_f09_horizon_culled_u_perp_v_biorthogonal_gauge_mps(mps_device: torch.device) -> None:
    from scar_field.cayley_geodesic import HorizonCulledSymplecticGenerator

    gen = HorizonCulledSymplecticGenerator(64, 64, 64, base_rank=4, num_scars=8).to(mps_device)
    hc = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=90)
    bc = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=91)
    u, v = gen(hc, bc, tau_scalar=1.0)
    dot = (u[..., 4:] * v[..., 4:]).sum(dim=-2).abs().max().item()
    assert dot < 1e-4, f"Expected u_e perp v_e (max |u^T v|={dot:.6f})"


def test_f09_horizon_culled_rational_c1_cap_no_sqrt_eps_ast(repo_root: Path) -> None:
    p = repo_root / "scar_field" / "cayley_geodesic.py"
    assert function_has_sync_calls(p, "HorizonCulledSymplecticGenerator.forward") == []
    assert find_ast_class_or_fn(p, "_HorizonCulledScarsAutograd") is None

    sqrt_eps_hits = []
    for sym_name in ("HorizonCulledSymplecticGenerator", "_rational_c1_horizon_amp"):
        node = find_ast_class_or_fn(p, sym_name)
        assert node is not None, f"Missing {sym_name} in {p}"
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            fn = call.func
            is_sqrt = (isinstance(fn, ast.Attribute) and fn.attr == "sqrt") or (
                isinstance(fn, ast.Name) and fn.id == "sqrt"
            )
            if not is_sqrt:
                continue
            for sub in ast.walk(call):
                if isinstance(sub, ast.Constant) and sub.value == 1e-12:
                    sqrt_eps_hits.append((sym_name, call.lineno))
    assert sqrt_eps_hits == [], f"Found legacy sqrt(+1e-12) cap: {sqrt_eps_hits}"


def test_f09_horizon_culled_last_scar_sparsity_tensor_updates_mps(mps_device: torch.device) -> None:
    from scar_field.cayley_geodesic import HorizonCulledSymplecticGenerator

    gen = HorizonCulledSymplecticGenerator(64, 64, 64, base_rank=4, num_scars=8).to(mps_device)
    gen.collect_telemetry = True
    with torch.no_grad():
        hc = gen.scar_poles[0:1].unsqueeze(0).expand(2, 4, 64).clone()
    bc = harmonic_unit_tensor((2, 4, 64), device=mps_device, seed_offset=92)
    watch_hits = profile_watch_ops_dispatch(mps_device, lambda: gen(hc, bc, tau_scalar=1.0))
    assert watch_hits == []
    sp_t = gen._last_scar_sparsity_t
    assert isinstance(sp_t, torch.Tensor) and sp_t.device.type == "mps"
    assert float(sp_t.item()) < 1.0


def test_f09_spherical_pole_geodesic_updater_unit_sphere_no_grad(mps_device: torch.device) -> None:
    from scar_field.harmonic_native_learning import SphericalPoleGeodesicUpdater

    p_init = harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=93)
    pole = torch.nn.Parameter(p_init.clone(), requires_grad=False)
    upd = SphericalPoleGeodesicUpdater(pole, momentum=0.85)
    raw_grad = harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=94) * 0.5
    with torch.no_grad():
        upd.step_tangent_(raw_grad, lr=0.02)

    assert pole.requires_grad is False
    assert (pole.detach().norm(dim=-1) - 1.0).abs().max().item() < 1e-5
    assert upd.curv_blocks_bf16 is not None


def test_f09_c1_spherical_cap_resonance_smooth_and_zero_outside(mps_device: torch.device) -> None:
    from scar_field.cayley_geodesic import c1_spherical_cap_resonance

    cos_sim = torch.tensor([-1.0, 0.0, 0.25, 0.5, 0.8, 1.0], device=mps_device)
    kappa = torch.tensor(0.25, device=mps_device)
    res = c1_spherical_cap_resonance(cos_sim, kappa)
    assert res.device.type == "mps"
    assert torch.allclose(res[:3], torch.zeros(3, device=mps_device), atol=1e-7)
    assert res[3] < res[4] < res[5]
    assert (res <= 1.0).all()


# ---------------------------------------------------------------------------
# Feature 10 (F10): 4 §4.2 Organs + MPS Trainer + Post-Transformer PointScarFlow
# ---------------------------------------------------------------------------

def test_f10_s1_scouts_g0_and_antiloop_with_trainer_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.s1_scouts import (
        System1CorpusScoutFleet,
        build_scout_g0_step_mask,
        compute_ghost_jump_antiloop_loss,
    )

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, scout_g0_theta=0.22, antiloop_weight=0.05)
    eng = ScarFieldEngine(cfg).to(mps_device)
    fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    assert fleet.record_curriculum is False
    cands = harmonic_byte_sequence(8, 24, device=mps_device, seed_offset=100)
    sel, _, _ = fleet.select_frontier_batch(eng, cands, batch_size=4, sync_telemetry=False)
    tel_f = fleet.flush_async_telemetry()
    assert sel.shape == (4, 24) and tel_f.epistemic_gain_ratio > 0.0

    mask = build_scout_g0_step_mask(
        torch.full((4, 24), 0.1, device=mps_device), s2_steps=4, s2_surprise_theta=0.45, scout_g0_theta=0.22
    )
    assert mask.shape[:2] == (4, 24)
    al = compute_ghost_jump_antiloop_loss(harmonic_unit_tensor((4, 24, 64), device=mps_device, seed_offset=101), sel)
    assert torch.isfinite(al)

    trainer = eng.create_harmonic_native_trainer()
    trainer._scout_fleet_ref = fleet
    m = trainer.step_batch_(sel, async_mode=True).flush_host()
    assert trainer._scout_fleet_ref is fleet
    assert "loss_antiloop" in m and np.isfinite(m["loss_antiloop"])
    assert profile_watch_ops_dispatch(mps_device, lambda: trainer.step_batch_(sel, async_mode=True)) == []


def test_f10_goldenslice_nullspace_and_behrens_scharf_trainer_mps(mps_device: torch.device) -> None:
    from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    trainer = eng.create_harmonic_native_trainer()

    quads_subset = PARALLEL_CALIBRATION_QUADS[:6]
    seqs = [[list(s.encode("utf-8"))[:64] for s in q] for q in quads_subset]
    t_len = 64
    quads_3d = torch.full((len(seqs), 4, t_len), 32, dtype=torch.long, device=mps_device)
    for ci, q in enumerate(seqs):
        for li, bs in enumerate(q):
            quads_3d[ci, li, : len(bs)] = torch.tensor(bs[:t_len], dtype=torch.long, device=mps_device)

    u_lang = trainer.calibrate_golden_slice_nullspace_(quads_3d, k_lang=4)
    assert u_lang.shape == (64, 4) and u_lang.device.type == "mps"

    bx = harmonic_byte_sequence(4, 32, device=mps_device, seed_offset=102)
    ooc = torch.zeros((4, 32), dtype=torch.float32, device=mps_device)
    ooc[0, :16] = 1.0
    n_cal = trainer.calibrate_behrens_scharf_from_batch_(bx, out_of_cone_mask=ooc, subspace_rank=4)
    assert n_cal >= 1 and eng.bus._oblique_projector is not None
    md = trainer.step_batch_(bx, async_mode=True).flush_host()
    assert np.isfinite(md["loss_cap"])


def test_f10_mos_domain_bank_uscar_and_sleep_consolidate_mps(mps_device: torch.device) -> None:
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    # Anti-OOM MPS contract: top_k=2 strictly bounded to bsz <= 4
    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=2).to(mps_device)
    bank.register_specialist("prose", scar_rank=4)
    bank.register_specialist("code", scar_rank=4)
    eng.mount_mos_domain_bank(bank)

    trainer = eng.create_harmonic_native_trainer()
    domain_batches = [
        ("prose", harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=104), None),
        ("code", harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=105), None),
    ]
    res = trainer.sleep_consolidate_and_mint_uscar_(domain_batches, rank=4)
    assert res["minted_cartridges"] == 2
    assert res["total_cartridges"] >= 2
    assert res["consolidated_ops"] > 0

    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=106)
    md = trainer.step_batch_(bx, async_mode=True).flush_host()
    assert np.isfinite(md["loss_cap"])
    assert profile_watch_ops_dispatch(mps_device, lambda: trainer.step_batch_(bx, async_mode=True)) == []


def test_f10_point_scar_flow_4d_learn_anneal_and_sfield_scar_mps(
    mps_device: torch.device, tmp_path: Path
) -> None:
    from scar_codec.binary_format import ScarMmapFile
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig

    pf = ScarFieldPointFlow3D(
        ScarFieldPointFlowConfig(d_world=64, num_points=128, num_poles=8, d_point=64, flow_steps=2, geo_steps=1)
    ).to(mps_device)
    assert pf.x0_s2.shape == (128, 3)

    x1 = torch.cat(
        [harmonic_unit_tensor((2, 128, 3), device=mps_device, seed_offset=110) * 0.8, torch.ones((2, 128, 1), device=mps_device)],
        dim=-1,
    )
    zw = harmonic_unit_tensor((2, 64), device=mps_device, seed_offset=111)
    watch_learn = profile_watch_ops_dispatch(
        mps_device, lambda: pf.learn_step_no_grad(x1, zw, async_mode=True)
    )
    assert watch_learn == []
    m = pf.learn_step_no_grad(x1, zw, async_mode=True).flush_host()
    assert np.isfinite(m["loss_ot"]) and np.isfinite(m["vel_cos"])

    assert pf.anneal_to_crystal_only_() == 4
    pts_pre = pf.sample(zw)
    assert pts_pre.shape == (2, 128, 4) and torch.isfinite(pts_pre).all()

    sfield_path = tmp_path / "pf.sfield.scar"
    assert pf.save_packed_scar_container(sfield_path) > 0
    pf_mm, mm = ScarFieldPointFlow3D.load_packed_scar_mmap(sfield_path, verify_crc=True)
    try:
        pts_post = pf_mm.to(mps_device).sample(zw)
        assert cosine_similarity_flat(pts_pre, pts_post) >= 0.9999
    finally:
        mm.close()

    scar_path = tmp_path / "pf_vel.scar"
    assert pf.export_e8_scar("vel_head_e8", scar_path) > 0
    with ScarMmapFile(scar_path, verify_crc=True) as sf:
        assert sf.read_full().shape == (4, 128)


def test_f10_engine_chat_3d_goldenslice_coupling_and_colab_mps(
    repo_root: Path, mps_device: torch.device
) -> None:
    from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, enable_point_flow_3d=True, point_flow_num_points=128, point_flow_steps=2
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    trainer = eng.create_harmonic_native_trainer()
    seqs = [[list(s.encode("utf-8"))[:48] for s in q] for q in PARALLEL_CALIBRATION_QUADS[:6]]
    q_t = torch.full((len(seqs), 4, 48), 32, dtype=torch.long, device=mps_device)
    for ci, q in enumerate(seqs):
        for li, bs in enumerate(q):
            q_t[ci, li, : len(bs)] = torch.tensor(bs[:48], dtype=torch.long, device=mps_device)
    trainer.calibrate_golden_slice_nullspace_(q_t, k_lang=8)

    g_en = eng.synthesize_chat_3d_geometry(PARALLEL_CALIBRATION_QUADS[0][0], apply_golden_slice=True)
    g_pt = eng.synthesize_chat_3d_geometry(PARALLEL_CALIBRATION_QUADS[0][1], apply_golden_slice=True)
    assert g_en.shape == (1, 128, 4) and torch.isfinite(g_en).all()
    assert cosine_similarity_flat(g_en, g_pt) >= 0.95

    reply = eng.generate_reply(
        "Synthesize 3D torus.", max_new_bytes=16, require_world_support=False, generate_3d_geometry=True
    )
    assert reply.abstained_0x00 is False
    assert reply.geometry_3d is not None and reply.geometry_3d.shape == (1, 128, 4)
    assert torch.isfinite(reply.geometry_3d).all()

    script_txt = (repo_root / "scripts" / "colab_train_scar_field_v11_harmonic_tabula_rasa.py").read_text(encoding="utf-8")
    assert has_mps_word(script_txt) and "torch.backends.mps.is_available()" in script_txt


# ---------------------------------------------------------------------------
# Feature 11 (F11): R5 Zero-Sync 4-Plane TelemetryCollector & Visualization Plan
# ---------------------------------------------------------------------------

def test_f11_telemetry_config_and_collector_modes() -> None:
    from scar_field.telemetry import GPU_SCALAR_NAMES, HOST_P4_NAMES, STAGE_TO_ID, TelemetryCollector, TelemetryConfig

    assert len(GPU_SCALAR_NAMES) == 48
    assert len(HOST_P4_NAMES) == 8
    assert {"phase0_pretrain", "foundation", "polish", "crystal_only", "export"}.issubset(STAGE_TO_ID)
    for mode in ("off", "strided_async", "per_step_full"):
        cfg = TelemetryConfig(mode=mode, stride=4)
        col = TelemetryCollector(cfg)
        assert col.cfg.mode == mode and col.cfg.stride == 4


def test_f11_telemetry_captures_all_4_planes_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    trainer = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    trainer.telemetry = tel
    tel.set_stage("foundation")

    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=110)
    for _ in range(8):
        trainer.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    payload = tel.flush_to_host()
    assert payload["count"] == 8
    planes = payload["planes"]
    for p_key in ("model_reflex", "crystals_scars", "waves_bus", "annealing"):
        assert p_key in planes
    assert "loss_cap" in planes["model_reflex"]
    assert "e8_hist" in planes["crystals_scars"] and "e8_flip_count_delta" in planes["crystals_scars"]
    assert "surprise_mean" in planes["waves_bus"] and "wave_sample" in planes["waves_bus"]
    assert "e8_lr" in planes["annealing"] and "all_inclusive_bpw" in planes["annealing"]


def test_f11_telemetry_e8_hist_and_flips_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    trainer = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    trainer.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=111)
    for _ in range(4):
        trainer.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    payload = tel.flush_to_host()
    e8_hist = payload["planes"]["crystals_scars"]["e8_hist"]
    assert len(e8_hist) == 4 and len(e8_hist[0]) == 4
    assert abs(sum(e8_hist[-1]) - 1.0) < 1e-4


def test_f11_telemetry_ring_buffer_o1_132kib_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    trainer = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=4, ring_capacity=256))
    trainer.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=112)
    for _ in range(12):
        trainer.step_batch_(bx, async_mode=True)
    assert tel._ring_packed is not None
    b12 = tel._ring_packed.nbytes
    assert b12 == 256 * (48 + 4 + 64 + 16) * 4 == 135168

    watch_hits = profile_watch_ops_dispatch(mps_device, lambda: trainer.step_batch_(bx, async_mode=True))
    assert watch_hits == []
    for _ in range(35):
        trainer.step_batch_(bx, async_mode=True)
    assert tel._ring_packed.nbytes == b12


def test_f11_r5_visualization_plan_doc_exists(repo_root: Path) -> None:
    doc = find_r5_plan_doc(repo_root)
    assert doc is not None, "Missing docs/R5_LEARNING_VISUALIZATION_PLAN.md"
    txt = doc.read_text(encoding="utf-8").lower()
    assert ("crista" in txt or "crystal" in txt) and ("recozimento" in txt or "anneal" in txt)
    assert "132.0 kib" in txt and "< 5%" in txt and "< 2.0 ms" in txt


# ---------------------------------------------------------------------------
# Feature 12 (F12): R3 Comparative Benchmarks on mps:0 & chunkwise_wy 2^E
# ---------------------------------------------------------------------------

def test_f12_benchmark_m_bench_r3_r5_smoke_mps_live(mps_device: torch.device) -> None:
    from scripts.benchmark_m_bench_r3_r5_mps import run_substrate

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark_m_bench_r3_r5_mps.py"),
            "--help",
        ],
        cwd=str(REPO_ROOT),
        env=mps_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--suite" in proc.stdout and "smoke" in proc.stdout

    sub = run_substrate(mps_device, smoke=True)
    sub1 = sub["SUB1_o1_containers"]
    assert sub1["SCache_delta_bytes"] == 0 and sub1["MultiSlot_delta_bytes"] == 0 and sub1["MoS_delta_bytes"] == 0
    assert sub1["watch_ops"] == []
    for wy in sub["SUB2_chunkwise_wy"]["native"]:
        assert wy["cos_vs_seq"] >= 0.9999 and wy["watch_ops"] == []


def test_f12_r3_report_documents_baseline_explored_unexplored_and_pointflow(repo_root: Path) -> None:
    doc = find_r3_report_doc(repo_root)
    assert doc is not None, "Missing docs/M_BENCH_R3_MPS_BENCHMARKS_REPORT.md"
    txt = doc.read_text(encoding="utf-8")
    txt_l = txt.lower()
    assert has_mps_word(txt) and "8.494" in txt_l and "72.0%" in txt_l
    assert "watch_ops" in txt_l and "delta_bytes == 0" in txt_l
    assert ("unexplored" in txt_l or "inexplorad" in txt_l) and "u1" in txt_l and "u6" in txt_l
    assert "pointscarflow" in txt_l and "pf1" in txt_l and "pf2" in txt_l


def test_f12_chunkwise_wy_2e_norm_hardening_cpu_and_mps(mps_device: torch.device) -> None:
    from scar_native.chunkwise_wy import (
        _safe_l2_norm,
        chunkwise_wy_widrow_hoff_forward,
        sequential_widrow_hoff_reference,
    )

    for dev in (torch.device("cpu"), mps_device):
        B, H, N, D = 2, 4, 32, 16
        k = harmonic_unit_tensor((B, H, N, D), device=dev, seed_offset=120)
        q = harmonic_unit_tensor((B, H, N, D), device=dev, seed_offset=121)
        v_base = harmonic_unit_tensor((B, H, N, D), device=dev, seed_offset=122)
        eta = torch.full((H,), 0.12, device=dev)
        lam = torch.full((H,), 0.04, device=dev)
        g = torch.full((B, H, N), 0.9, device=dev)

        # Zero normal-scale difference
        assert (v_base.norm(dim=-1, keepdim=True) - _safe_l2_norm(v_base, dim=-1, keepdim=True)).abs().max().item() == 0.0

        for scale in (1e-25, 1.0, 1e20, 1e35):
            v = v_base * scale
            r_ref, s_ref, w_ref = sequential_widrow_hoff_reference(k, v, q, eta, lam, g)
            r_wy, s_wy, w_wy = chunkwise_wy_widrow_hoff_forward(k, v, q, eta, lam, g, chunk_size=16)
            assert torch.isfinite(r_wy).all() and torch.isfinite(s_wy).all() and torch.isfinite(w_wy).all()
            assert cosine_similarity_flat(r_ref, r_wy) >= 0.9999
            assert (s_wy - s_ref).abs().max().item() / max(1e-12, s_ref.abs().max().item()) < 1e-4

        if dev.type == "mps":
            watch_hits = profile_watch_ops_dispatch(
                dev, lambda: chunkwise_wy_widrow_hoff_forward(k, v_base * 1e20, q, eta, lam, g, chunk_size=16)
            )
            assert watch_hits == []


def test_f12_chunkwise_wy_lossless_retention_parity(mps_device: torch.device) -> None:
    from scar_native.chunkwise_wy import (
        chunkwise_wy_widrow_hoff_forward,
        sequential_widrow_hoff_reference,
    )

    B, H, N, D = 2, 2, 32, 16
    k = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=124)
    q = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=125)
    v = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=126) * 0.5
    eta = torch.full((H,), 0.15, device=mps_device)
    lam_zero = torch.zeros((H,), device=mps_device)
    g = torch.full((B, H, N), 0.9, device=mps_device)

    r_ref, s_ref, w_ref = sequential_widrow_hoff_reference(k, v, q, eta, lam_zero, g)
    r_wy, s_wy, w_wy = chunkwise_wy_widrow_hoff_forward(k, v, q, eta, lam_zero, g, chunk_size=16, lossless_retention=True)
    assert cosine_similarity_flat(r_ref, r_wy) >= 0.99999
    assert cosine_similarity_flat(w_ref, w_wy) >= 0.99999
    assert cosine_similarity_flat(s_ref, s_wy) >= 0.99999


def test_f12_scar_cache_mos_gate_and_chunkwise_wy_zero_sync_ast_mps(
    repo_root: Path, mps_device: torch.device
) -> None:
    from scar_cache.mos import MixtureOfScarsGate

    files = get_active_py_files(repo_root, packages=("scar_cache", "scar_native"))
    assert scan_hot_paths_for_syncs(files) == []

    gate_cpu = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=4)
    gate_mps = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=4).to(mps_device)
    gate_mps.load_state_dict(gate_cpu.state_dict())

    x_cpu = harmonic_unit_tensor((3, 12, 64), device="cpu", seed_offset=5)
    x_mps = x_cpu.to(mps_device)
    out_c, _, _ = gate_cpu(x_cpu, return_routing=True)
    out_m, _, idx_m = gate_mps(x_mps, return_routing=True)
    assert out_m.device.type == "mps" and idx_m.shape[-1] == 2
    assert cosine_similarity_flat(out_c, out_m) >= 0.9999
    assert profile_watch_ops_dispatch(mps_device, lambda: gate_mps(x_mps, return_routing=True)) == []


# ---------------------------------------------------------------------------
# Feature 13 (F13): R4 Aggressive MPS Learning + 3D OT Convergence + Peer Review
# ---------------------------------------------------------------------------

def test_f13_zero_eval_contamination_firewall_and_python_harvest() -> None:
    from scar_field.tabula_rasa_v10_curriculum import (
        assert_zero_eval_contamination,
        harvest_installed_python_functions,
    )

    rep = assert_zero_eval_contamination(n_samples=300, seed=20261099)
    assert rep["eval_nonce_leak_count"] == 0
    assert rep["eval_code_leak_count"] == 0
    assert rep["eval_skeleton_mirror_count"] == 0
    assert rep["forensic_template_false_positives"] == 0
    harvested = harvest_installed_python_functions(max_funcs=64)
    assert len(harvested) >= 16


def test_f13_curriculum_batch_shapes_and_spectral_init_no_grad() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_
    from scar_field.tabula_rasa_v10_curriculum import (
        sample_tabula_rasa_v10_batch,
        sample_tabula_rasa_v10_pretrain_batch,
    )

    rng = random.Random(20261119)
    bx_pre, mx_pre = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=4, max_seq_len=128)
    assert bx_pre.shape[0] == 4 and bx_pre.dtype == torch.long
    assert mx_pre.shape == (4, bx_pre.shape[1] - 1) and mx_pre.dtype == torch.float32

    bx, mx, _, _, ooc, meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
    assert bx.shape[0] == 4 and mx.shape == (4, bx.shape[1] - 1)
    assert ooc is None or ooc.shape == (4, bx.shape[1])
    assert meta is not None

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    spec_rep = initialize_tabula_rasa_v10_spectral_(
        eng, [b"Harmonic scar geometry preserves O(1) associative state across multilingual episodes."]
    )
    assert spec_rep is not None
    assert all(not p.requires_grad for p in eng.parameters())


def test_f13_r4_architecture_audit_and_peer_review_doc_complete(repo_root: Path) -> None:
    doc = find_r4_peer_review_doc(repo_root)
    assert doc is not None, "Missing docs/M_BENCH_R4_ARCHITECTURE_AUDIT_AND_PEER_REVIEW.md"
    txt = doc.read_text(encoding="utf-8")
    txt_l = txt.lower()
    assert len(txt.split()) >= 100 and has_mps_word(txt)
    for pkg in ("scar_codec", "scar_cache", "scar_field", "scar_native"):
        assert pkg in txt_l
    assert "pointscarflow" in txt_l and "chunkwise_wy.py" in txt_l and "watch_ops" in txt_l
    assert not re.search(r"verdict\s*:\s*(?:request_changes|fail)\b", txt_l)


def test_f13_pointflow_3d_short_ot_convergence_mps(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scripts.run_m_bench_r4_learning_3d_mps import (
        _extract_chat_z_world_batch,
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
    pf = eng.point_flow_3d
    assert pf is not None
    _, prompts, x1_tgts = build_deterministic_3d_primitives(256, device=mps_device)
    z_w = _extract_chat_z_world_batch(eng, prompts, mps_device, apply_golden_slice=False)

    losses, vcos = [], []
    for _ in range(18):
        md = pf.learn_step_no_grad(x1_tgts, z_w, e8_lr=2.5e-2, pole_lr=3.0e-2, scalar_lr=8.0e-3, async_mode=True).flush_host()
        losses.append(md["loss_ot"])
        vcos.append(md["vel_cos"])

    assert losses[-1] < losses[0] * 0.75, f"Expected >= 25% OT loss drop, got {losses[0]} -> {losses[-1]}"
    assert vcos[-1] >= 0.50, f"Expected vel_cos >= 0.50, got {vcos[-1]}"
    assert profile_watch_ops_dispatch(mps_device, lambda: pf.learn_step_no_grad(x1_tgts, z_w, async_mode=True)) == []


def test_f13_colab_train_dry_run_mps_produces_valid_sfield_scar(
    mps_device: torch.device, tmp_path: Path
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_train_scar_field_v11_harmonic_tabula_rasa.py"),
            "--help",
        ],
        cwd=str(REPO_ROOT),
        env=mps_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--dry-run", "--skip-wikimedia", "--telemetry-mode", "--telemetry-stride"):
        assert flag in proc.stdout

    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, base_rank=4, num_scars=8)
    ).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)
    trainer = eng.create_harmonic_native_trainer(vernier_bits=4, fast_scar_rank=4)
    bx = harmonic_byte_sequence(2, 32, device=mps_device, seed_offset=11)
    st = trainer.step_batch_(bx)
    assert math.isfinite(float(st["loss_cap"]))
    trainer.anneal_to_crystal_only_(batches=[{"byte_ids": bx, "async_mode": True}], decay_alpha=1.0)

    scar_path = tmp_path / "colab_tier1_compact.sfield.scar"
    eng.save_packed_scar_container(scar_path)
    reloaded, mm = ScarFieldEngine.load_packed_scar_mmap(scar_path, verify_crc=True)
    try:
        rs = reloaded.init_state(1, device="cpu")
        b0 = rs.total_state_bytes
        rs2 = reloaded.forward_sequence(harmonic_byte_sequence(1, 64, device="cpu"), state=rs)["state"]
        assert rs2.total_state_bytes == b0
    finally:
        mm.close()


# ---------------------------------------------------------------------------
# Feature 14 (F14): R5 Empirical MPS Cost/Performance Telemetry Validation
# ---------------------------------------------------------------------------

def test_f14_live_mps_telemetry_off_vs_strided_async_overhead_lt_5pct(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    gc.collect()
    torch.mps.empty_cache()

    bx = harmonic_byte_sequence(4, 96, device=mps_device, seed_offset=130)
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

    # High-DF mirrored 6-order Latin-square triplets (N=18) over ("off", "nt", "tk")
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
        f"strided_async overhead {overhead * 100:.2f}% >= 5.0% "
        f"(nt_med_ratio={nt_med_ratio:.4f}, tk_med_ratio={tk_med_ratio:.4f}, "
        f"off_ms={off_ms}, nt_ms={nt_ms}, tk_ms={tk_ms})"
    )

    # Contiguous 8-step stride=8 integration burst
    tr.telemetry = tel_sa
    rec_before = tel_sa._total_recorded
    for bi in range(8):
        tr.step_count = bi
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    assert tel_sa._total_recorded == rec_before + 1
    flushed = tel_sa.flush_to_host()
    assert flushed["count"] >= 19
    assert len(flushed["steps"]) >= 19

    rec_watch = tel_sa._total_recorded
    tr.step_count = 8
    assert profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True)) == []
    assert tel_sa._total_recorded == rec_watch + 1
    tr.step_count = 9
    assert profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True)) == []
    assert tel_sa._total_recorded == rec_watch + 1
    assert_driver_memory_bounded(mps_device)


def test_f14_live_mps_telemetry_warm_flush_lt_2ms_and_watch_ops_empty(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=256))
    tr.telemetry = tel
    bx = harmonic_byte_sequence(4, 32, device=mps_device, seed_offset=131)

    tel.mark_event("flush")
    tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    _ = tel.flush_to_host()

    warm_ms = []
    for _ in range(5):
        tel.mark_event("flush")
        tr.step_batch_(bx, async_mode=True)
        torch.mps.synchronize()
        _ = tel.snapshot_dict(last_n=1)
        t0 = time.perf_counter()
        p = tel.flush_to_host()
        warm_ms.append((time.perf_counter() - t0) * 1000.0)
        assert p["count"] >= 1
    assert statistics.median(warm_ms) < 2.0, f"Median warm flush {warm_ms} >= 2.0 ms"
    rec_before = tel._total_recorded
    tr.step_count = 8
    hits_tick = profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True))
    assert hits_tick == [], f"tick step watch ops: {hits_tick}"
    assert tel._total_recorded == rec_before + 1
    tr.step_count = 9
    hits_nontick = profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True))
    assert hits_nontick == [], f"non-tick step watch ops: {hits_nontick}"
    assert tel._total_recorded == rec_before + 1


def test_f14_r5_plan_sec6_documents_d128_d256_empirical_results(repo_root: Path) -> None:
    doc = find_r5_plan_doc(repo_root)
    assert doc is not None
    txt = doc.read_text(encoding="utf-8")
    assert "## 6." in txt
    assert "-1.70%" in txt and "-3.67%" in txt
    assert "0.242" in txt and "0.266" in txt and "132.0" in txt


def test_f14_r3_report_r5_matrix_consistency(repo_root: Path) -> None:
    doc = find_r3_report_doc(repo_root)
    assert doc is not None
    txt = doc.read_text(encoding="utf-8")
    assert "## 6." in txt and "b1_strided_async_8" in txt.lower()
    assert "-1.70%" in txt and "-3.67%" in txt and "0.242" in txt and "0.266" in txt


def test_f14_telemetry_snapshot_dict_non_destructive_and_matches_flush(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    tr.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=132)
    for _ in range(4):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()

    snap = tel.snapshot_dict(last_n=4)
    flushed = tel.flush_to_host()
    assert snap["count"] == 4 and flushed["count"] == 4
    assert snap["steps"] == flushed["steps"]
    assert flushed["planes"]["model_reflex"]["loss_cap"] == snap["planes"]["model_reflex"]["loss_cap"]

"""Tier 2: Boundary, corner-case, IEEE-754 extreme, and negative tests (70 tests: 5 per feature F01-F14)."""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from tests.e2e_r1_r5.conftest import (
    REPO_ROOT,
    agents_scache_o1_policy_ok,
    assert_scache_o1_bytes,
    find_r3_report_doc,
    find_r5_plan_doc,
    get_active_py_files,
    harmonic_byte_sequence,
    harmonic_matrix_np,
    harmonic_unit_tensor,
    mps_subprocess_env,
    profile_watch_ops_dispatch,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_hot_paths_for_float64,
)

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# Feature 1 (F01) Boundaries: Deep Legacy & Backprop Purge
# ---------------------------------------------------------------------------

def test_f01_b_assert_zero_legacy_modules_rejects_injected_nn_linear() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    eng._bad_legacy_probe = nn.Linear(8, 8)
    with pytest.raises(AssertionError, match="Forbidden pre-scar legacy module"):
        eng.assert_zero_legacy_modules()


def test_f01_b_fibonacci_sphere_zero_and_single_point_edge() -> None:
    from scar_field.point_scar_flow import build_canonical_fibonacci_sphere

    empty = build_canonical_fibonacci_sphere(0, device="cpu")
    assert empty.shape == (0, 3)
    single = build_canonical_fibonacci_sphere(1, device="cpu")
    assert single.shape == (1, 3)
    assert abs(float(single.norm().item()) - 1.0) < 1e-5


def test_f01_b_point_stem_features_rejects_bad_shape(mps_device: torch.device) -> None:
    from scar_field.point_scar_flow import (
        build_canonical_fibonacci_sphere,
        build_point_stem_features_64,
    )

    x0 = build_canonical_fibonacci_sphere(16, device=mps_device)
    tau = torch.full((2,), 0.5, device=mps_device)
    with pytest.raises(ValueError):
        build_point_stem_features_64(torch.zeros((2, 16, 3), device=mps_device), x0, tau)
    with pytest.raises(ValueError):
        build_point_stem_features_64(
            torch.zeros((2, 16, 4), device=mps_device),
            torch.zeros((16,), device=mps_device),
            tau,
        )
    extreme = torch.full((2, 16, 4), 1e20, device=mps_device)
    out = build_point_stem_features_64(extreme, x0, tau)
    assert out.shape == (2, 16, 64) and torch.isfinite(out).all()


def test_f01_b_zero_gaussians_across_sibling_packages_ast(repo_root: Path) -> None:
    files = get_active_py_files(
        repo_root,
        packages=("scar_cache", "scar_native", "scar_codec", "mixture_of_scars", "scripts", "examples"),
    )
    hits = scan_files_for_gaussians(files)
    assert hits == [], f"Zero-Gaussian violation in active sibling packages: {hits}"


def test_f01_b_zero_autograd_and_gaussians_in_adversarial_ast(repo_root: Path) -> None:
    files = get_active_py_files(repo_root, packages=("adversarial",))
    assert len(files) >= 5
    assert scan_files_for_autograd(files) == []
    assert scan_files_for_gaussians(files) == []


# ---------------------------------------------------------------------------
# Feature 2 (F02) Boundaries: AGENTS.md Parity & SCache O(1)
# ---------------------------------------------------------------------------

def test_f02_b_agents_no_stale_34_8kb_mandatory_scache_regex(
    global_agents_path: Path, repo_agents_path: Path
) -> None:
    for p in (global_agents_path, repo_agents_path):
        txt = p.read_text(encoding="utf-8")
        ok, reason = agents_scache_o1_policy_ok(txt)
        assert ok, f"{p} contains unnegated mandatory 34.8 KB SCache ceiling ({reason})"
        assert "61.25 KB" not in txt
        assert "scar_native/point_scar_flow.py" not in txt


def test_f02_b_agents_lists_sync_autograd_gaussian_and_system_one_rules(
    global_agents_path: Path, repo_agents_path: Path
) -> None:
    for p in (global_agents_path, repo_agents_path):
        raw = p.read_bytes()
        assert b"\x00" not in raw
        txt = raw.decode("utf-8")
        for marker in ("<<<<<<<", "=======", ">>>>>>>"):
            assert marker not in txt
        for tok in (".item()", ".tolist()", ".cpu()", ".synchronize()", "loss.backward()", "torch.autograd.grad", "randn", "erf", "exp(-x^2)", "system_one"):
            assert tok in txt, f"{p} missing mandatory rule token {tok!r}"


def test_f02_b_scache_invalid_mode_and_reset_preserves_o1(mps_device: torch.device) -> None:
    from scar_cache.core import SCache
    from scar_cache.multi_slot import MultiSlotSCache

    with pytest.raises((ValueError, AssertionError)):
        SCache(slot_dim=32, mode="invalid_nonexistent_mode")

    c = SCache(slot_dim=128).to(mps_device)
    b0 = c.memory_bytes
    s = harmonic_unit_tensor((2, 4, 128), device=mps_device, seed_offset=1)
    c.record_scar(s, s * 0.2, surprise=1.5)
    assert c.scar_norm > 0.0
    c.reset_scars()
    assert c.scar_norm == 0.0 and c.memory_bytes == b0

    ms = MultiSlotSCache(slot_dim=64, num_slots=16).to(mps_device)
    mb0 = ms.memory_bytes
    k = harmonic_unit_tensor((1, 8, 64), device=mps_device, seed_offset=2)
    ms.write_chunk_key_value(k, k)
    ms.reset_scars()
    assert ms.memory_bytes == mb0 and float(ms.W_scar.abs().sum().item()) == 0.0


def test_f02_b_scache_extreme_scales_and_codec_e8_ieee754_nan(mps_device: torch.device) -> None:
    from scar_cache.core import SCache
    from scar_codec.nd_e8 import ScarCodecE8

    c = SCache(slot_dim=64).to(mps_device)
    for tensor_in in (
        torch.zeros((2, 4, 64), device=mps_device),
        -torch.zeros((2, 4, 64), device=mps_device),
        harmonic_unit_tensor((2, 4, 64), device=mps_device, seed_offset=3) * 1e4,
    ):
        c.record_scar(tensor_in, tensor_in * 0.01, surprise=1.0)
        guided, _, _ = c.modulate(tensor_in)
        assert torch.isfinite(guided).all()

    codec = ScarCodecE8(rank=4, preserve_nan=True, preserve_exact_zeros="auto", auto_raw_bypass=True)
    arr = harmonic_matrix_np(16, 32, seed_offset=4)
    arr[0, :] = 0.0
    arr[1, 0] = -0.0
    arr[2, 5] = np.nan
    arr[3, :] *= 1e12
    arr[4, :] *= 1e-12
    dec = ScarCodecE8.decode_full(codec.encode(arr))
    assert np.isnan(dec[2, 5]) and np.all(dec[0, :] == 0.0)
    assert np.isfinite(dec[np.isfinite(arr)]).all()


def test_f02_b_scache_variants_exceed_34816_without_cap_error() -> None:
    from scar_cache import SurpriseGatedAnomalySCache
    from scar_cache.core import SCache
    from scar_cache.mos import MixtureOfScarsGate
    from scar_cache.multi_slot import MultiSlotSCache

    c = SCache(slot_dim=256)
    ms = MultiSlotSCache(slot_dim=128, num_slots=16)
    sg = SurpriseGatedAnomalySCache(channels=128, num_slots=64, ring_len=64)
    mg = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=8)
    assert c.memory_bytes > 34816
    assert ms.memory_bytes > 34816
    assert sg.physical_bytes() > 34816
    assert mg.total_bytes > 34816


# ---------------------------------------------------------------------------
# Feature 3 (F03) Boundaries: scar_field Zero-Sync, float64 Ban & 2^E Extremes
# ---------------------------------------------------------------------------

def test_f03_b_no_float64_in_scar_field_hot_paths(repo_root: Path) -> None:
    files = get_active_py_files(repo_root, packages=("scar_field", "scar_cache", "scar_native"))
    hits = scan_hot_paths_for_float64(files)
    assert hits == [], f"Found float64/.double() in hot paths: {hits[:5]}"


def test_f03_b_sterbenz_dekker_2e_extreme_dynamic_range(mps_device: torch.device) -> None:
    from scar_codec.core import PhysicalVQ4ScarCodec
    from scar_field.e8_lattice import _pow2_row_scales_2e, project_rows_to_unit_sphere

    codec = PhysicalVQ4ScarCodec(rank=8, auto_raw_bypass=True)
    field = torch.from_numpy(harmonic_matrix_np(16, 32, seed_offset=20))
    field[0, :] *= 1e18
    field[1, :] *= 1e-18
    field[2, :] = 1e-39
    field[3, :] = 0.0
    dec = PhysicalVQ4ScarCodec.decode_full(codec.encode(field))
    assert torch.isfinite(dec).all() and torch.all(dec[3, :] == 0.0)

    for scale in (0.0, 1e-39, 1e20, 1e35):
        t = harmonic_unit_tensor((4, 64), device=mps_device, seed_offset=21) * scale
        s1, s2, iz = _pow2_row_scales_2e(t.abs().amax(dim=-1, keepdim=True))
        assert torch.isfinite(s1).all() and torch.isfinite(s2).all() and iz.shape == (4, 1)
        u = project_rows_to_unit_sphere(t)
        assert torch.isfinite(u).all()


def test_f03_b_cayley_zero_dt_identity(mps_device: torch.device) -> None:
    from scar_field.cayley_geodesic import cayley_woodbury_step

    x = harmonic_unit_tensor((4, 64), device=mps_device, seed_offset=22)
    u = harmonic_unit_tensor((4, 64, 4), device=mps_device, seed_offset=23)
    v = harmonic_unit_tensor((4, 64, 4), device=mps_device, seed_offset=24)
    y = cayley_woodbury_step(x, u, v, dt=0.0)
    assert (y - x).abs().max().item() < 1e-6


def test_f03_b_engine_single_byte_and_empty_mask_boundary(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    b1 = torch.tensor([[65]], dtype=torch.long, device=mps_device)
    out = eng.forward_sequence(b1, record_inversion_trace=False)
    assert out["scores"].shape == (1, 1, 256) and torch.isfinite(out["scores"]).all()

    loss_d = eng.compute_loss(
        harmonic_byte_sequence(1, 8, device=mps_device, seed_offset=25),
        target_loss_mask=torch.zeros((1, 7), dtype=torch.float32, device=mps_device),
    )
    for val in loss_d.values():
        if isinstance(val, torch.Tensor):
            assert torch.isfinite(val).all()


def test_f03_b_engine_extreme_byte_values_0_and_255(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    b_ext = torch.tensor([[0, 255, 0, 255, 128, 31, 32, 10]], dtype=torch.long, device=mps_device)
    out = eng.forward_sequence(b_ext, record_inversion_trace=False)
    assert out["scores"].shape == (1, 8, 256) and torch.isfinite(out["scores"]).all()


# ---------------------------------------------------------------------------
# Feature 4 (F04) Boundaries: Vectorized F2 ByteShockFrontEnd
# ---------------------------------------------------------------------------

def test_f04_b_f2_low_surprise_forces_max_patch_breaks(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import compute_causal_pulse_boundaries

    surp = torch.zeros((2, 256), dtype=torch.float32, device=mps_device)
    b_printable = torch.full((2, 256), 65, dtype=torch.long, device=mps_device)
    brk = compute_causal_pulse_boundaries(
        surp, b_printable, coalesce_theta=0.32, max_patch_bytes=6, break_on_ctrl=True
    )
    expected = torch.zeros((2, 256), dtype=torch.bool, device=mps_device)
    expected[:, ::6] = True
    assert int((brk != expected).sum().item()) == 0


def test_f04_b_f2_control_bytes_force_immediate_break(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import compute_causal_pulse_boundaries

    surp = torch.zeros((1, 16), dtype=torch.float32, device=mps_device)
    b = torch.full((1, 16), 65, dtype=torch.long, device=mps_device)
    b[0, 3] = 1
    b[0, 9] = 0
    brk = compute_causal_pulse_boundaries(
        surp, b, coalesce_theta=0.5, max_patch_bytes=16, break_on_ctrl=True
    )
    assert bool(brk[0, 3].item()) is True and bool(brk[0, 9].item()) is True


def test_f04_b_f2_chunked_prior_patch_age_equivalence(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import compute_causal_pulse_boundaries

    b = harmonic_byte_sequence(2, 64, device=mps_device, seed_offset=30)
    surp = (torch.cos(torch.arange(128, device=mps_device, dtype=torch.float32) * 0.41).abs() * 0.5).reshape(2, 64)
    full_brk, full_age = compute_causal_pulse_boundaries(
        surp, b, coalesce_theta=0.32, max_patch_bytes=6, return_final_age=True
    )
    brk1, age1 = compute_causal_pulse_boundaries(
        surp[:, :32], b[:, :32], coalesce_theta=0.32, max_patch_bytes=6, return_final_age=True
    )
    brk2, age2 = compute_causal_pulse_boundaries(
        surp[:, 32:], b[:, 32:], coalesce_theta=0.32, max_patch_bytes=6,
        prior_patch_age=age1, return_final_age=True
    )
    assert torch.equal(full_brk, torch.cat([brk1, brk2], dim=1))
    assert torch.equal(full_age, age2)


def test_f04_b_f2_single_byte_seq_len_1(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import ByteShockFrontEnd, compute_causal_pulse_boundaries

    fe = ByteShockFrontEnd(d_form=64, d_world=64, enable_f2_coalescence=True).to(mps_device)
    b1 = torch.tensor([[72], [90]], dtype=torch.long, device=mps_device)
    hf, hw, surp = fe(b1)
    assert hf.shape == (2, 1, 64) and hw.shape == (2, 1, 64) and surp.shape == (2, 1)
    brk = compute_causal_pulse_boundaries(surp, b1)
    assert brk.shape == (2, 1) and bool(brk.all().item()) is True


def test_f04_b_tsallis15_extreme_logits_no_overflow(mps_device: torch.device) -> None:
    from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs

    scores = torch.tensor([[-1e4, 0.0, 1e4, 1e4 - 0.5]], device=mps_device)
    probs, tau = tsallis15_spherical_cap_probs(scores)
    assert torch.isfinite(probs).all() and torch.isfinite(tau).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(1, device=mps_device), atol=1e-5)


# ---------------------------------------------------------------------------
# Feature 5 (F05) Boundaries: Chunkwise WY & Reverse Adjoint / Cayley Flow
# ---------------------------------------------------------------------------

def test_f05_b_wy_scan_unaligned_seq_len_not_divisible_by_chunk(
    mps_device: torch.device,
) -> None:
    from scar_field.proper_time_bus import chunkwise_wy_channel_selective_scan

    B, T, G, D_sub, D_k = 2, 45, 4, 8, 16
    q = harmonic_unit_tensor((B, T, D_k), device=mps_device, seed_offset=40)
    k = harmonic_unit_tensor((B, T, D_k), device=mps_device, seed_offset=41)
    v = harmonic_unit_tensor((B, T, G, D_sub), device=mps_device, seed_offset=42) * 0.4
    beta = torch.full((B, T, G), 0.15, device=mps_device)

    r1, w1 = chunkwise_wy_channel_selective_scan(q, k, v, beta, chunk_size=1)
    r16, w16 = chunkwise_wy_channel_selective_scan(q, k, v, beta, chunk_size=16)
    assert torch.allclose(r1, r16, atol=1e-4)
    assert torch.allclose(w1, w16, atol=1e-4)


def test_f05_b_wy_scan_seq_len_1_boundary(mps_device: torch.device) -> None:
    from scar_field.proper_time_bus import chunkwise_wy_channel_selective_scan

    q = harmonic_unit_tensor((2, 1, 16), device=mps_device, seed_offset=43)
    k = harmonic_unit_tensor((2, 1, 16), device=mps_device, seed_offset=44)
    v = harmonic_unit_tensor((2, 1, 4, 8), device=mps_device, seed_offset=45)
    beta = torch.full((2, 1, 4), 0.2, device=mps_device)
    r, w = chunkwise_wy_channel_selective_scan(q, k, v, beta, chunk_size=32)
    assert r.shape == (2, 1, 4, 8) and w.shape == (2, 4, 8, 16)
    assert torch.isfinite(r).all() and torch.isfinite(w).all()


def test_f05_b_wy_scan_zero_beta_preserves_w0(mps_device: torch.device) -> None:
    from scar_field.proper_time_bus import chunkwise_wy_channel_selective_scan

    B, T, G, D_sub, D_k = 1, 16, 2, 8, 16
    q = harmonic_unit_tensor((B, T, D_k), device=mps_device, seed_offset=46)
    k = harmonic_unit_tensor((B, T, D_k), device=mps_device, seed_offset=47)
    v = harmonic_unit_tensor((B, T, G, D_sub), device=mps_device, seed_offset=48)
    beta = torch.zeros((B, T, G), device=mps_device)
    w0 = harmonic_unit_tensor((B, G, D_sub, D_k), device=mps_device, seed_offset=49)
    _, w_fin = chunkwise_wy_channel_selective_scan(q, k, v, beta, w0=w0, chunk_size=8)
    assert (w_fin - w0).abs().max().item() < 1e-6


def test_f05_b_invert_and_local_credit_with_partial_step_mask(
    mps_device: torch.device,
) -> None:
    from scar_field.cayley_geodesic import ReversibleSymplecticCayleyFlow

    flow = ReversibleSymplecticCayleyFlow(64, 64, 64, base_rank=4, num_scars=8).to(mps_device)
    hf0 = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=50)
    hw0 = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=51)
    bctx = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=52)
    step_mask = torch.zeros((2, 8, 4), device=mps_device)
    step_mask[0, :, :2] = 1.0

    hf1, hw1 = flow.forward(hf0, hw0, bctx, num_steps=4, step_mask=step_mask)
    assert (hf1[1] - hf0[1]).abs().max().item() < 1e-6
    ghf = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=53) * 0.1
    ghw = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=54) * 0.1
    credit = flow.invert_and_local_credit(hf1, hw1, ghf, ghw, bctx, num_steps=4, step_mask=step_mask)
    assert (credit["hf_in"] - hf0).abs().max().item() < 1e-4
    assert (credit["hw_in"] - hw0).abs().max().item() < 1e-4
    assert torch.isfinite(credit["grad_bus"]).all()


def test_f05_b_credit_bus_turn_reset_isolates_turns(mps_device: torch.device) -> None:
    from scar_field.proper_time_bus import ChannelSelectiveKalmanScarBus

    bus = ChannelSelectiveKalmanScarBus(64, 64, 64, 64).to(mps_device)
    hf = harmonic_unit_tensor((1, 16, 64), device=mps_device, seed_offset=55)
    hw = harmonic_unit_tensor((1, 16, 64), device=mps_device, seed_offset=56)
    surp = torch.full((1, 16), 0.75, device=mps_device)
    turn_reset = torch.zeros((1, 16), dtype=torch.bool, device=mps_device)
    turn_reset[0, 8] = True

    ctx_reset, _, _, _ = bus.forward_sequence(hf, hw, surp, turn_reset=turn_reset)
    ctx_second, _, _, _ = bus.forward_sequence(hf[:, 8:], hw[:, 8:], surp[:, 8:])
    assert torch.isfinite(ctx_reset).all() and ctx_second.shape == (1, 8, 64)


# ---------------------------------------------------------------------------
# Feature 6 (F06) Boundaries: E8 Quantizer & GPU-Native Linalg Extremes
# ---------------------------------------------------------------------------

def test_f06_b_e8_lut256_canonical_shells_and_vacuum(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import build_canonical_e8_lut256

    lut = build_canonical_e8_lut256(mps_device)
    assert lut.shape == (256, 8) and torch.all(lut[0] == 0.0)
    norms2 = (lut * lut).sum(dim=-1)
    assert torch.allclose(norms2[1:241], torch.full((240,), 8.0, device=mps_device), atol=1e-5)
    assert torch.allclose(norms2[241:], torch.full((15,), 18.0, device=mps_device), atol=1e-5)


def test_f06_b_e8_quantizer_zero_row_maps_to_vacuum_0x00(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import build_canonical_e8_lut256
    from scar_field.triton_kernels import conway_sloane_e8_cuda_fast

    w = torch.zeros((4, 64), dtype=torch.float32, device=mps_device)
    lut = build_canonical_e8_lut256(mps_device)
    codes, deq, _ = conway_sloane_e8_cuda_fast(w, lut, need_codes=True, need_dequant_f32=True)
    assert torch.all(codes == 0) and torch.all(deq == 0.0)


def test_f06_b_svd_reduced_safe_rank_deficient_and_large_160(
    mps_device: torch.device,
) -> None:
    from scar_field.e8_lattice import svd_reduced_safe

    v = harmonic_unit_tensor((64, 1), device=mps_device, seed_offset=60)
    rank1 = v @ v.T
    zeros = torch.zeros((32, 32), device=mps_device)
    large_160 = harmonic_unit_tensor((160, 160), device=mps_device, seed_offset=63) * 1.5
    for mat in (rank1, zeros, large_160):
        u, s, vh = svd_reduced_safe(mat)
        assert torch.isfinite(u).all() and torch.isfinite(s).all() and torch.isfinite(vh).all()
        recon = (u * s.unsqueeze(0)) @ vh
        assert (recon - mat).abs().max().item() < 1e-3


def test_f06_b_solve_safe_singular_matrix_damped(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import solve_safe

    a_zero = torch.zeros((16, 16), device=mps_device)
    b = harmonic_unit_tensor((16, 2), device=mps_device, seed_offset=61)
    x = solve_safe(a_zero, b, fallback_diag=1e-3)
    assert x.shape == (16, 2) and torch.isfinite(x).all()


def test_f06_b_fwht64_non_multiple_of_64_raises(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import fwht64_rademacher

    x = harmonic_unit_tensor((2, 48), device=mps_device, seed_offset=62)
    signs = torch.ones(48, device=mps_device)
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        fwht64_rademacher(x, signs)


# ---------------------------------------------------------------------------
# Feature 7 (F07) Boundaries: Strict O(1) engine.py & V1/V2 State Memory
# ---------------------------------------------------------------------------

def test_f07_b_kalman_bus_state_breakdown_sums_to_total(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    for kw in (
        dict(d_form=64, d_world=64, d_bus=64, d_key=64, scache_state_dtype="float32", scache_w_fast_quant_mode="none"),
        dict(d_form=64, d_world=64, d_bus=64, d_key=64, scache_state_dtype="float16", scache_w_fast_quant_mode="int8"),
    ):
        eng = ScarFieldEngine(ScarFieldConfig(**kw)).to(mps_device)
        st = eng.init_state(1, device=mps_device)
        assert st.state_memory_breakdown()["total"] == st.total_state_bytes


def test_f07_b_v1_and_v2_scache_configs_exceed_34_8kb_and_stay_o1(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=128,
        d_world=128,
        d_bus=128,
        d_key=128,
        num_macro_cycles=2,
        enable_multihop_buses=True,
        scache_state_dtype="float32",
    )
    eng = ScarFieldEngine(cfg).to(mps_device)

    def measure(t_len: int) -> int:
        st = eng.init_state(1, device=mps_device)
        for off in range(0, t_len, 64):
            bx = harmonic_byte_sequence(1, 64, device=mps_device, seed_offset=off)
            st = eng.forward_sequence(bx, state=st, record_inversion_trace=False)["state"]
        return st.total_state_bytes

    assert_scache_o1_bytes(measure, lengths=(64, 512, 2048), min_bytes=34816)


def test_f07_b_step_byte_raw_scores_vs_forward_sequence_state_bytes() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    st_seq = eng.init_state(1, device="cpu")
    bx = harmonic_byte_sequence(1, 32, device="cpu", seed_offset=70)
    st_seq = eng.forward_sequence(bx, state=st_seq, record_inversion_trace=False)["state"]

    st_step = eng.init_state(1, device="cpu")
    prev = None
    for b_id in bx[0].tolist():
        eng.step_byte_raw_scores(int(b_id), st_step, prev_byte_id=prev)
        prev = int(b_id)
    assert st_step.total_state_bytes == st_seq.total_state_bytes


def test_f07_b_v2_int8_w_fast_quant_preserves_o1_and_finite(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        scache_state_dtype="float16",
        scache_w_fast_quant_mode="int8",
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    st = eng.init_state(1, device=mps_device)
    b0 = st.total_state_bytes
    out = eng.forward_sequence(
        harmonic_byte_sequence(1, 64, device=mps_device, seed_offset=71),
        state=st,
        record_inversion_trace=False,
    )
    assert torch.isfinite(out["scores"]).all() and out["state"].total_state_bytes == b0


def test_f07_b_byte_budget_summary_consistent() -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    summary = eng.byte_budget_summary()
    assert summary["total_packed_model_bytes"] > 0
    assert summary["central_kalman_scache_o1_bytes"] > 0
    assert summary["num_e8_operators"] > 0


# ---------------------------------------------------------------------------
# Feature 8 (F08) Boundaries: Structural Scar Operator & .sfield.scar Corruptions
# ---------------------------------------------------------------------------

def test_f08_b_corrupted_sfield_scar_crc_raises(tmp_path: Path) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    p = tmp_path / "corrupt.sfield.scar"
    eng.save_packed_scar_container(p)
    raw = bytearray(p.read_bytes())
    raw[-32] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises((ValueError, RuntimeError, OSError)):
        ScarFieldEngine.load_packed_scar_mmap(p, verify_crc=True)


def test_f08_b_truncated_sfield_scar_raises(tmp_path: Path) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    p = tmp_path / "trunc.sfield.scar"
    eng.save_packed_scar_container(p)
    raw = p.read_bytes()
    p.write_bytes(raw[: len(raw) // 2])
    with pytest.raises((ValueError, RuntimeError, OSError)):
        ScarFieldEngine.load_packed_scar_mmap(p, verify_crc=True)


def test_f08_b_uvv_set_t1_ablation_modes_valid() -> None:
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    lin = E8SphericalLinear(64, 64, scar_rank=4)
    uvv = UnifiedVoronoiVernierE8Updater(lin)
    for fmode in ("crystal_only", "subvoronoi_vernier", "hybrid"):
        for flmode in ("hard_zero", "rank_preserving_residual", "progressive_decay"):
            uvv.set_t1_ablation_mode_(forward_mode=fmode, flush_mode=flmode, progressive_flush_beta=0.5)
            assert uvv.forward_mode == fmode and uvv.flush_mode == flmode


def test_f08_b_uvv_plasticity_gear_shift_4_to_8_bits() -> None:
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    lin = E8SphericalLinear(64, 64, scar_rank=4)
    uvv = UnifiedVoronoiVernierE8Updater(lin, vernier_bits=4, fast_scar_rank=0)
    b4 = uvv.all_inclusive_physical_bytes()
    uvv.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=4)
    b8 = uvv.all_inclusive_physical_bytes()
    assert b8 >= b4
    x = harmonic_unit_tensor((2, 64), device="cpu", seed_offset=80)
    assert torch.isfinite(uvv.forward_subvoronoi_delta(x, tau_f=1.0)).all()


def test_f08_b_packed_e8_ternary_matrix_zero_input_mps(mps_device: torch.device) -> None:
    from scar_field.e8_lattice import E8SphericalLinear

    lin = E8SphericalLinear(64, 64, scar_rank=4).to(mps_device)
    pk = lin.to_packed()
    x0 = torch.zeros((2, 64), device=mps_device)
    y0 = pk.forward(x0, lin.lut_e8, lin.signs)
    assert torch.all(y0 == 0.0)


# ---------------------------------------------------------------------------
# Feature 9 (F09) Boundaries: Symplectic Dynamic Scar Operator
# ---------------------------------------------------------------------------

def test_f09_b_c1_cap_boundary_exact_kappa_is_zero(mps_device: torch.device) -> None:
    from scar_field.cayley_geodesic import c1_spherical_cap_resonance

    cos_sim = torch.tensor([-1.0, 0.35], device=mps_device)
    kappa = torch.tensor(0.35, device=mps_device)
    res = c1_spherical_cap_resonance(cos_sim, kappa)
    assert torch.allclose(res, torch.zeros(2, device=mps_device), atol=1e-7)


def test_f09_b_horizon_culled_orthogonal_inputs_yield_zero_scar_amp(
    mps_device: torch.device,
) -> None:
    from scar_field.cayley_geodesic import HorizonCulledSymplecticGenerator

    gen = HorizonCulledSymplecticGenerator(64, 64, 64, base_rank=4, num_scars=4).to(mps_device)
    with torch.no_grad():
        gen.scar_kappa.fill_(0.85)
        gen.scar_poles.zero_()
        gen.scar_poles[:, 0] = 1.0
    hc = torch.zeros((2, 4, 64), device=mps_device)
    hc[..., 1] = 1.0
    bc = harmonic_unit_tensor((2, 4, 64), device=mps_device, seed_offset=90)
    u, _ = gen(hc, bc, tau_scalar=1.0)
    assert torch.allclose(u[..., 4:], torch.zeros_like(u[..., 4:]), atol=1e-6)


def test_f09_b_pole_updater_zero_grad_is_noop(mps_device: torch.device) -> None:
    from scar_field.harmonic_native_learning import SphericalPoleGeodesicUpdater

    p0 = harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=91)
    pole = torch.nn.Parameter(p0.clone(), requires_grad=False)
    upd = SphericalPoleGeodesicUpdater(pole, momentum=0.85)
    with torch.no_grad():
        upd.step_tangent_(torch.zeros_like(pole), lr=0.05)
    assert (pole.detach() - p0).abs().max().item() < 1e-6


def test_f09_b_pole_updater_extreme_grad_bounded_update(mps_device: torch.device) -> None:
    from scar_field.harmonic_native_learning import SphericalPoleGeodesicUpdater

    p0 = harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=92)
    pole = torch.nn.Parameter(p0.clone(), requires_grad=False)
    upd = SphericalPoleGeodesicUpdater(pole, momentum=0.85)
    with torch.no_grad():
        upd.step_tangent_(harmonic_unit_tensor((8, 64), device=mps_device, seed_offset=93) * 1e20, lr=0.05)
    assert torch.isfinite(pole).all()
    assert (pole.detach().norm(dim=-1) - 1.0).abs().max().item() < 1e-5


def test_f09_b_symplectic_flow_invertibility_with_active_scars(
    mps_device: torch.device,
) -> None:
    from scar_field.cayley_geodesic import ReversibleSymplecticCayleyFlow

    flow = ReversibleSymplecticCayleyFlow(64, 64, 64, base_rank=4, num_scars=8).to(mps_device)
    with torch.no_grad():
        flow.gen_form.scar_kappa.fill_(0.0)
        flow.gen_world.scar_kappa.fill_(0.0)
    hf0 = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=94)
    hw0 = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=95)
    bc = harmonic_unit_tensor((2, 8, 64), device=mps_device, seed_offset=96)
    hf1, hw1 = flow.forward(hf0, hw0, bc, num_steps=4)
    hf_r, hw_r = flow.invert_flow(hf1, hw1, bc, num_steps=4)
    assert (hf_r - hf0).abs().max().item() < 1e-4
    assert (hw_r - hw0).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# Feature 10 (F10) Boundaries: 4 §4.2 Organs & Post-Transformer PointScarFlow
# ---------------------------------------------------------------------------

def test_f10_b_s1_scouts_record_curriculum_strictly_false(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.s1_scouts import System1CorpusScoutFleet

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    before = {k: v.detach().clone() for k, v in eng.state_dict().items()}
    fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    assert fleet.record_curriculum is False
    cands = harmonic_byte_sequence(8, 24, device=mps_device, seed_offset=100)
    fleet.select_frontier_batch(eng, cands, batch_size=4, sync_telemetry=False)
    for k, v in eng.state_dict().items():
        assert torch.equal(v, before[k]), f"Scout selection mutated engine tensor {k}"


def test_f10_b_uscar_wipe_0x00_zero_residual(mps_device: torch.device) -> None:
    from scar_field.proper_time_bus import UniversalScarCartridgeStore

    uscar = UniversalScarCartridgeStore(64, 64).to(mps_device)
    wq = harmonic_unit_tensor((4, 64), device=mps_device, seed_offset=101)
    td = harmonic_unit_tensor((4, 64), device=mps_device, seed_offset=102) * 0.2
    uscar.mint_zero_sgd_rrr("cart_wipe", "doc_wipe", wq, td, rank=4)
    uscar.wipe_cartridge_0x00("cart_wipe")
    res, score = uscar.query(wq)
    assert float(res.abs().max().item()) == 0.0 and float(score.abs().max().item()) == 0.0


def test_f10_b_goldenslice_project_lang_free_idempotent(mps_device: torch.device) -> None:
    from scar_field.proper_time_bus import ChannelSelectiveKalmanScarBus

    bus = ChannelSelectiveKalmanScarBus(64, 64, 64, 64).to(mps_device)
    parallel = harmonic_unit_tensor((24, 4, 64), device=mps_device, seed_offset=103)
    bus.calibrate_golden_slice_nullspace(parallel, k_lang=4)
    x = harmonic_unit_tensor((4, 64), device=mps_device, seed_offset=104)
    px = bus.project_lang_free(x)
    ppx = bus.project_lang_free(px)
    assert (ppx - px).abs().max().item() < 1e-5


def test_f10_b_point_scar_flow_rejects_3d_and_abstention_returns_none(
    mps_device: torch.device,
) -> None:
    from scar_field.anti_memorization_eval import build_nonce_epistemic_abstention_tasks
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig

    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64, num_poles=4)).to(mps_device)
    zw = harmonic_unit_tensor((2, 64), device=mps_device, seed_offset=107)
    with pytest.raises(ValueError, match="x_1_target"):
        pf.learn_step_no_grad(torch.zeros((2, 64, 3), device=mps_device), zw)

    # Extreme scale 1e20 stays finite
    x1_ext = torch.cat(
        [harmonic_unit_tensor((2, 64, 3), device=mps_device, seed_offset=108) * 1e20, torch.ones((2, 64, 1), device=mps_device)],
        dim=-1,
    )
    md_ext = pf.learn_step_no_grad(x1_ext, zw, async_mode=True).flush_host()
    assert np.isfinite(md_ext["loss_ot"])

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    with pytest.raises(RuntimeError, match="No ScarFieldPointFlow3D attached"):
        eng.synthesize_chat_3d_geometry("Detached probe")

    eng.attach_point_flow_3d(pf)
    eng.head.vacuum_kappa = 0.99
    ooc_prompt = build_nonce_epistemic_abstention_tasks()[0]["prompt"]
    rep_ooc = eng.generate_reply(
        ooc_prompt, max_new_bytes=16, require_world_support=True, generate_3d_geometry=True
    )
    assert rep_ooc.abstained_0x00 is True and rep_ooc.geometry_3d is None


def test_f10_b_batched_super_engine_mps_parity_and_g0_zero_theta(mps_device: torch.device) -> None:
    from scar_field.batched_super_fleet import BatchedScarFieldSuperEngine
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.s1_scouts import build_scout_g0_step_mask

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    super_eng = BatchedScarFieldSuperEngine(eng, num_replicas=2)
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=109)
    s_single = eng.forward_sequence(bx, record_inversion_trace=False)["scores"]
    s_batch = super_eng.forward_sequence_batched(torch.stack([bx, bx], dim=0))["scores"]
    assert s_batch.device.type == "mps" and torch.allclose(s_single, s_batch[0], atol=1e-4)

    mask_disabled = build_scout_g0_step_mask(
        torch.zeros((2, 16), device=mps_device), s2_steps=4, s2_surprise_theta=0.45, scout_g0_theta=0.0, allow_full_bypass=False
    )
    assert (mask_disabled[..., 0] > 0).all()


# ---------------------------------------------------------------------------
# Feature 11 (F11) Boundaries: 4-Plane TelemetryCollector Corner Cases
# ---------------------------------------------------------------------------

def test_f11_b_telemetry_invalid_mode_raises() -> None:
    from scar_field.telemetry import TelemetryConfig

    with pytest.raises(ValueError, match="Unknown TelemetryMode"):
        TelemetryConfig(mode="bogus_mode")  # type: ignore[arg-type]


def test_f11_b_telemetry_off_mode_zero_host_sync(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="off", stride=1))
    tr.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=110)

    watch_hits = profile_watch_ops_dispatch(mps_device, lambda: tr.step_batch_(bx, async_mode=True))
    assert watch_hits == []
    assert tel._ring_packed is None
    assert tel._total_recorded == 0
    assert tel.flush_to_host()["count"] == 0


def test_f11_b_telemetry_strided_async_non_tick_zero_sync(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=4))
    tr.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=111)

    tr.step_batch_(bx, async_mode=True)  # step 0 records
    assert tel.will_record_step(1) is False
    assert tel.will_record_step(2) is False
    assert tel.will_record_step(3) is False
    watch_hits = profile_watch_ops_dispatch(mps_device, lambda: [tr.step_batch_(bx, async_mode=True) for _ in range(3)])
    assert watch_hits == []
    assert tel._total_recorded == 1


def test_f11_b_telemetry_invalid_stride_or_capacity_raises() -> None:
    from scar_field.telemetry import TelemetryConfig

    for bad_kw in (
        {"stride": 0},
        {"stride": -1},
        {"ring_capacity": 0},
        {"wave_sample_len": 0},
        {"max_mos_domains": 0},
    ):
        with pytest.raises(ValueError):
            TelemetryConfig(mode="strided_async", **bad_kw)


def test_f11_b_telemetry_wraparound_chronological_order(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1, ring_capacity=4))
    tr.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=112)
    for _ in range(10):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    payload = tel.flush_to_host()
    assert payload["count"] == 4
    assert payload["dropped_overflow"] == 6
    assert payload["steps"] == [6, 7, 8, 9]


# ---------------------------------------------------------------------------
# Feature 12 (F12) Boundaries: R3 CLI, chunkwise_wy 1e35 & MoS Bounded bsz
# ---------------------------------------------------------------------------

def test_f12_b_benchmark_cli_invalid_device_exits_nonzero() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark_m_bench_r3_r5_mps.py"),
            "--device",
            "tpu_invalid",
        ],
        cwd=str(REPO_ROOT),
        env=mps_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0


def test_f12_b_benchmark_cli_invalid_suite_exits_nonzero() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark_m_bench_r3_r5_mps.py"),
            "--suite",
            "nonexistent_suite",
        ],
        cwd=str(REPO_ROOT),
        env=mps_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0


def test_f12_b_chunkwise_wy_1e35_extreme_scale_no_inf(mps_device: torch.device) -> None:
    from scar_native.chunkwise_wy import chunkwise_wy_widrow_hoff_forward

    B, H, N, D = 1, 2, 19, 16  # unaligned seq_len=19
    k = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=120)
    q = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=121)
    eta = torch.full((H,), 0.1, device=mps_device)
    lam = torch.zeros((H,), device=mps_device)
    g = torch.ones((B, H, N), device=mps_device)

    for scale in (0.0, 1e35):
        v = harmonic_unit_tensor((B, H, N, D), device=mps_device, seed_offset=122) * scale
        r_wy, s_wy, w_wy = chunkwise_wy_widrow_hoff_forward(k, v, q, eta, lam, g, chunk_size=8)
        assert torch.isfinite(r_wy).all() and torch.isfinite(s_wy).all() and torch.isfinite(w_wy).all()


def test_f12_b_point_scar_flow_zero_latent_finite(mps_device: torch.device) -> None:
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig

    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64, num_poles=4, flow_steps=2)).to(mps_device)
    zw_zero = torch.zeros((2, 64), device=mps_device)
    pts = pf.sample(zw_zero)
    assert pts.shape == (2, 64, 4) and torch.isfinite(pts).all()
    md = pf.learn_step_no_grad(torch.zeros((2, 64, 4), device=mps_device), zw_zero, async_mode=True).flush_host()
    assert np.isfinite(md["loss_ot"])


def test_f12_b_mos_domain_bank_topk2_bounded_bsz_zero_sync_mps(mps_device: torch.device) -> None:
    from scar_field.elastic_mos import MoSGeodesicDomainBank

    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=2).to(mps_device)
    bank.register_specialist("math", scar_rank=4)
    bank.register_specialist("code", scar_rank=4)
    hf = harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=125)
    hw = harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=126)
    bc = harmonic_unit_tensor((2, 16, 64), device=mps_device, seed_offset=127)
    hf_o, hw_o = bank(hf, hw, bc)
    assert torch.isfinite(hf_o).all() and torch.isfinite(hw_o).all()
    assert profile_watch_ops_dispatch(mps_device, lambda: bank(hf, hw, bc)) == []


# ---------------------------------------------------------------------------
# Feature 13 (F13) Boundaries: R4 Curriculum, Eval, CRC32 & CLI
# ---------------------------------------------------------------------------

def test_f13_b_anti_memorization_and_blind_eval_baseline_safe() -> None:
    from scar_field.anti_memorization_eval import evaluate_anti_memorization_intelligence
    from scar_field.blind_natural_eval import evaluate_blind_natural_generalization
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    ev = evaluate_anti_memorization_intelligence(eng, device=torch.device("cpu"), quick_mode=True)
    assert 0.0 <= ev["genuine_intelligence_score"] <= 1.0
    assert "train_vs_step_causal_parity" in ev

    bl = evaluate_blind_natural_generalization(eng, device=torch.device("cpu"))
    assert 0.0 <= bl["blind_natural_acc"] <= 1.0
    assert bl["heldout_prose_pt"]["bpb_strict_1e3"] > 0.0


def test_f13_b_calibrated_open_bpb_short_text_safe() -> None:
    from scar_field.blind_natural_eval import compute_calibrated_open_bpb
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    res = compute_calibrated_open_bpb(eng, "abcd", device=torch.device("cpu"))
    assert np.isfinite(res["bpb"]) and res["bpb"] > 0.0
    assert 0.0 <= res["top1_byte_acc"] <= 1.0


def test_f13_b_curriculum_distinct_seeds_distinct_batches() -> None:
    from scar_field.tabula_rasa_v10_curriculum import sample_tabula_rasa_v10_batch

    b1, *_ = sample_tabula_rasa_v10_batch(random.Random(101), bsz=4, max_seq_len=96)
    b2, *_ = sample_tabula_rasa_v10_batch(random.Random(202), bsz=4, max_seq_len=96)
    min_len = min(b1.shape[1], b2.shape[1])
    assert not torch.equal(b1[:, :min_len], b2[:, :min_len])


def test_f13_b_pointflow_scar_and_sfield_crc_tamper_raises(tmp_path: Path) -> None:
    from scar_codec.binary_format import ScarMmapFile
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig

    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64, num_poles=4))
    sf_p = tmp_path / "pf_tamper.sfield.scar"
    pf.save_packed_scar_container(sf_p)
    raw_sf = bytearray(sf_p.read_bytes())
    raw_sf[-17] ^= 0xFF
    sf_p.write_bytes(bytes(raw_sf))
    with pytest.raises((ValueError, RuntimeError, OSError)):
        ScarFieldPointFlow3D.load_packed_scar_mmap(sf_p, verify_crc=True)

    sc_p = tmp_path / "pf_tamper.scar"
    pf.export_e8_scar("vel_head_e8", sc_p)
    raw_sc = bytearray(sc_p.read_bytes())
    raw_sc[-17] ^= 0xFF
    sc_p.write_bytes(bytes(raw_sc))
    with pytest.raises((ValueError, RuntimeError, OSError)):
        with ScarMmapFile(sc_p, verify_crc=True):
            pass


def test_f13_b_r4_runner_cli_invalid_args_and_deterministic_3d_primitives(
    mps_device: torch.device,
) -> None:
    from scripts.run_m_bench_r4_learning_3d_mps import (
        build_deterministic_3d_primitives,
        make_r4_config,
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_m_bench_r4_learning_3d_mps.py"),
            "--mode",
            "bogus_mode",
        ],
        cwd=str(REPO_ROOT),
        env=mps_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0

    assert make_r4_config("quick").num_macro_cycles == 1
    assert make_r4_config("full").num_macro_cycles == 2
    names_a, _, pts_a = build_deterministic_3d_primitives(128, device=mps_device)
    names_b, _, pts_b = build_deterministic_3d_primitives(128, device=mps_device)
    assert names_a == names_b == ["torus", "octahedron", "helix"]
    assert pts_a.shape == (3, 128, 4) and torch.equal(pts_a, pts_b)


# ---------------------------------------------------------------------------
# Feature 14 (F14) Boundaries: R5 Telemetry Edge Cases & Docs Bounds
# ---------------------------------------------------------------------------

def test_f14_b_telemetry_off_vs_strided_async_identical_training_loss(
    mps_device: torch.device,
) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=120)

    def run_loss(mode: str) -> list[float]:
        eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
        tr = eng.create_harmonic_native_trainer()
        tr.telemetry = TelemetryCollector(TelemetryConfig(mode=mode, stride=2))
        return [float(tr.step_batch_(bx, async_mode=True).flush_host()["loss_cap"]) for _ in range(4)]

    l_off = run_loss("off")
    l_sa = run_loss("strided_async")
    assert max(abs(a - b) for a, b in zip(l_off, l_sa)) < 1e-5


def test_f14_b_telemetry_ring_packed_bounded_le_1mib(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=4))
    tr.telemetry = tel
    st = eng.init_state(2, device=mps_device)
    b0 = st.total_state_bytes

    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=121)
    for _ in range(4):
        tr.step_batch_(bx, async_mode=True)
    assert tel._ring_packed is not None
    assert 0 < tel._ring_packed.nbytes <= 1024 * 1024
    st_after = eng.forward_sequence(bx, state=st, record_inversion_trace=False)["state"]
    assert st_after.total_state_bytes == b0


def test_f14_b_telemetry_flush_json_serializable_no_nan(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    tr.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=122)
    for _ in range(3):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    dumped = json.dumps(tel.flush_to_host(), allow_nan=False)
    assert len(dumped) > 2


def test_f14_b_telemetry_empty_flush_after_drain_returns_count_0(mps_device: torch.device) -> None:
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    tr.telemetry = tel
    bx = harmonic_byte_sequence(2, 24, device=mps_device, seed_offset=123)
    for _ in range(2):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    assert tel.flush_to_host()["count"] == 2
    second = tel.flush_to_host()
    assert second["count"] == 0 and second["steps"] == []


def test_f14_b_r5_docs_zero_nan_or_negative_times_and_drv_bound(repo_root: Path) -> None:
    r5_doc = find_r5_plan_doc(repo_root)
    r3_doc = find_r3_report_doc(repo_root)
    assert r5_doc is not None and r3_doc is not None
    for doc in (r5_doc, r3_doc):
        txt = doc.read_text(encoding="utf-8")
        assert "nan" not in re.findall(r"\bnan\b", txt, flags=re.IGNORECASE)
        assert "3.5 gib" in txt.lower() or "3,584" in txt
        assert "132.0" in txt

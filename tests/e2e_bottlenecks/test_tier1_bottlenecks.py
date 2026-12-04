"""Tier 1: Core Feature & Bottleneck Verification Suite (35 tests across B1-B5 & Q)."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import random
import shutil
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

from tests.e2e_bottlenecks.conftest import (
    REPO_ROOT,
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
    scan_all_active_paths_for_syncs,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_facades,
    scan_files_for_metal_compile_shader_active,
)

pytestmark = pytest.mark.tier1

ACTIVE_PKGS = (
    REPO_ROOT / "scar_field",
    REPO_ROOT / "scar_cache",
    REPO_ROOT / "scar_codec",
    REPO_ROOT / "scar_native",
    REPO_ROOT / "mixture_of_scars",
)


def _build_mos_bank_mps(
    dev: torch.device,
    *,
    d_dim: int = 64,
    top_k: int = 1,
    num_specialists: int = 4,
    scar_rank: int | List[int] = 4,
    horizon_kappa: float = 0.15,
    gamma_val: float = 0.35,
):
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank

    bank = MoSGeodesicDomainBank(d_dim, d_dim, d_dim, top_k=top_k).to(dev)
    poles = build_harmonic_unit_frame(num_specialists, d_dim, phase_seed=9101, device=dev)
    for i in range(num_specialists):
        rk = scar_rank[i] if isinstance(scar_rank, list) else scar_rank
        sp = bank.register_specialist(
            domain_name=f"dom_{i}",
            scar_rank=rk,
            horizon_kappa=horizon_kappa,
            seed=2026091 + i * 37,
            init_pole=poles[i],
        ).to(dev)
        with torch.no_grad():
            sp.gamma_form.fill_(gamma_val)
            sp.gamma_world.fill_(gamma_val)
    for p in bank.parameters():
        p.requires_grad_(False)
    return bank


# ===========================================================================
# Feature B1 — Metal MSL & Op-Count Reduction (5 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b1_t1_metal_shader_compilation_and_active_dispatch(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T1-01: `scar_field/metal_kernels.py` compiles real MSL shaders and dispatches Zero-Sync."""
    mk_path = REPO_ROOT / "scar_field" / "metal_kernels.py"
    assert scan_files_for_metal_compile_shader_active(mk_path), (
        "scar_field/metal_kernels.py must define and compile real MSL shaders via torch.mps.compile_shader"
    )
    import scar_field.metal_kernels  # noqa: F401

    assert hasattr(torch.mps, "compile_shader")
    _, _, trainer = make_t1d_config_and_trainer(device=mps_device, vernier_bits=8, fast_scar_rank=16)
    bx = make_structured_utf8_batch(16, 192, step_idx=0, device=mps_device)
    # Warmup shader cache
    trainer.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()

    prof = profile_dispatch_ops(lambda: trainer.step_batch_(bx, async_mode=True), dev=mps_device)
    assert prof.watch_hits == [], f"Unexpected WATCH_OPS during MSL T1_D step: {prof.watch_hits}"
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_b1_t1_t1d_op_count_and_step_latency_dramatic_reduction(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T1-02: `T1_D` op count <= 80,000 (vs 814,692 baseline), >= 5x speedup (<= 2.5 s/step), O(1) SCache."""
    _, eng, trainer = make_t1d_config_and_trainer(device=mps_device, vernier_bits=8, fast_scar_rank=16)
    for wi in range(3):
        trainer.step_batch_(make_structured_utf8_batch(16, 192, step_idx=wi, device=mps_device), async_mode=True)
    torch.mps.synchronize()

    bx_prof = make_structured_utf8_batch(16, 192, step_idx=3, device=mps_device)
    prof = profile_dispatch_ops(
        lambda: trainer.step_batch_(bx_prof, async_mode=True),
        dev=mps_device,
    )
    assert prof.watch_hits == [], f"WATCH_OPS hits: {prof.watch_hits}"
    assert prof.total_ops <= 80_000, f"T1_D op count {prof.total_ops} exceeds 80,000 target (baseline 814,692)"

    step_times: List[float] = []
    for si in range(5):
        bx = make_structured_utf8_batch(16, 192, step_idx=10 + si, device=mps_device)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        trainer.step_batch_(bx, async_mode=True)
        torch.mps.synchronize()
        step_times.append(time.perf_counter() - t0)
    med_s = statistics.median(step_times)
    assert med_s <= 2.5, f"T1_D steady median {med_s:.3f} s/step > 2.5 s/step (baseline 18.3106 s/step)"

    assert_scache_o1_bytes(
        lambda t_len: int(
            eng.forward_sequence(
                make_structured_utf8_batch(1, t_len, step_idx=99, device=mps_device),
                adaptive_depth=True,
                record_inversion_trace=False,
            )["state"].total_state_bytes
        ),
        lengths=(64, 192, 384),
    )
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_b1_t1_qr_svd_eigh_solve_2e_norm_mps_vs_cpu_parity(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T1-03: `svd_reduced_safe`, `solve_safe`, `project_rows_to_unit_sphere` match CPU Zero-Sync."""
    from scar_field.e8_lattice import project_rows_to_unit_sphere, solve_safe, svd_reduced_safe

    # Warmup
    _ = svd_reduced_safe(make_harmonic_tensor((32, 16), device=mps_device, unit_norm=False))

    for rows, cols in ((128, 16), (128, 64), (64, 64)):
        a_cpu = make_harmonic_tensor((rows, cols), seed_phase=0.41 + cols * 0.01, device="cpu", unit_norm=False)
        a_mps = a_cpu.to(mps_device)
        u_m, s_m, vh_m = assert_zero_watch_ops(lambda: svd_reduced_safe(a_mps), label=f"svd_{rows}x{cols}", dev=mps_device)
        rec_m = u_m @ torch.diag(s_m) @ vh_m
        rel_err = float((rec_m - a_mps).norm() / a_mps.norm().clamp(min=1e-8))
        assert rel_err <= 1e-5, f"SVD reconstruction error {rel_err} > 1e-5 for ({rows}, {cols})"
        _, s_c, _ = svd_reduced_safe(a_cpu)
        assert float((s_m.cpu() - s_c).abs().max()) <= 1e-4

        orth_u = float((u_m.T @ u_m - torch.eye(min(rows, cols), device=mps_device)).abs().max())
        assert orth_u <= 1e-5, f"SVD U orthogonality error {orth_u} > 1e-5"

    for m in (16, 64):
        b_cpu = make_harmonic_tensor((m * 2, m), seed_phase=0.53 + m, device="cpu", unit_norm=False)
        s_cpu = b_cpu.T @ b_cpu + 1e-2 * torch.eye(m)
        rhs_cpu = make_harmonic_tensor((m, 128), seed_phase=0.71, device="cpu", unit_norm=False)
        s_mps, rhs_mps = s_cpu.to(mps_device), rhs_cpu.to(mps_device)
        x_m = assert_zero_watch_ops(lambda: solve_safe(s_mps, rhs_mps), label=f"solve_{m}", dev=mps_device)
        res_abs = float((s_mps @ x_m - rhs_mps).abs().max())
        norm_denom = float(s_mps.abs().max()) * float(x_m.abs().max()) + float(rhs_mps.abs().max()) + 1e-12
        res_rel = res_abs / norm_denom
        assert res_rel <= 1e-4, f"solve_safe normalized residual {res_rel} > 1e-4 for m={m}"
        x_ref = torch.linalg.solve(s_cpu.double(), rhs_cpu.double()).float()
        assert float((x_m.cpu() - x_ref).abs().max()) <= 1e-3, f"solve_safe vs linalg.solve parity failed for m={m}"

    w_cpu = make_harmonic_tensor((256, 128), seed_phase=0.89, device="cpu", unit_norm=False) * 17.5
    u_row_m = assert_zero_watch_ops(
        lambda: project_rows_to_unit_sphere(w_cpu.to(mps_device)),
        label="project_rows_to_unit_sphere",
        dev=mps_device,
    )
    u_row_c = project_rows_to_unit_sphere(w_cpu)
    assert float((u_row_m.norm(dim=-1) - 1.0).abs().max()) <= 1e-6
    assert float((u_row_m.cpu() - u_row_c).abs().max()) <= 1e-5


@pytest.mark.mps
@torch.no_grad()
def test_b1_t1_cayley_woodbury_and_riemannian_exp_retract_symplectic_reversibility(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T1-04: Exact symplectic reversibility & unit-sphere norm preservation in Cayley & ExpMap."""
    from scar_field.cayley_geodesic import ReversibleSymplecticCayleyFlow, cayley_woodbury_step
    from scar_field.e8_lattice import riemannian_exp_retract_2d

    flow = ReversibleSymplecticCayleyFlow(d_form=128, d_world=128, d_bus=128, base_rank=4, num_scars=16).to(mps_device)
    for p in flow.parameters():
        p.requires_grad_(False)

    hf = make_harmonic_tensor((16, 128), seed_phase=0.17, device=mps_device)
    hw = make_harmonic_tensor((16, 128), seed_phase=0.29, device=mps_device)
    bc = make_harmonic_tensor((16, 128), seed_phase=0.43, device=mps_device)

    hf_end, hw_end = assert_zero_watch_ops(lambda: flow(hf, hw, bc, num_steps=4), label="cayley_fwd", dev=mps_device)
    hf_rec, hw_rec = assert_zero_watch_ops(
        lambda: flow.invert_flow(hf_end, hw_end, bc, num_steps=4), label="cayley_inv", dev=mps_device
    )
    assert float((hf_rec - hf).abs().max()) <= 2e-5
    assert float((hw_rec - hw).abs().max()) <= 2e-5

    x_m = make_harmonic_tensor((16, 128), seed_phase=0.61, device=mps_device)
    u_m = make_harmonic_tensor((16, 128, 8), seed_phase=0.73, device=mps_device, unit_norm=False) * 0.1
    v_m = make_harmonic_tensor((16, 128, 8), seed_phase=0.83, device=mps_device, unit_norm=False) * 0.1
    y_m = assert_zero_watch_ops(lambda: cayley_woodbury_step(x_m, u_m, v_m, 0.15), label="cw_fwd", dev=mps_device)
    x_cw_rec = assert_zero_watch_ops(lambda: cayley_woodbury_step(y_m, u_m, v_m, -0.15), label="cw_inv", dev=mps_device)
    assert float((y_m.norm(dim=-1) - 1.0).abs().max()) <= 1e-6
    assert float((x_cw_rec - x_m).abs().max()) <= 1e-5

    w0 = make_harmonic_tensor((128, 128), seed_phase=0.91, device=mps_device)
    raw_d = make_harmonic_tensor((128, 128), seed_phase=1.03, device=mps_device, unit_norm=False) * 0.25
    delta = raw_d - (raw_d * w0).sum(dim=-1, keepdim=True) * w0
    w_new_m = assert_zero_watch_ops(lambda: riemannian_exp_retract_2d(w0, delta), label="exp_retract", dev=mps_device)
    w_new_c = riemannian_exp_retract_2d(w0.cpu(), delta.cpu())
    assert float((w_new_m.norm(dim=-1) - 1.0).abs().max()) <= 1e-6
    assert float((w_new_m.cpu() - w_new_c).abs().max()) <= 1e-5


@pytest.mark.static_ast
def test_b1_t1_zero_exemption_static_scan_across_hot_modules() -> None:
    """B1-T1-05: Zero-exemption static AST scans pass across all active packages."""
    assert scan_all_active_paths_for_syncs(ACTIVE_PKGS) == []
    assert scan_files_for_autograd(ACTIVE_PKGS) == []
    assert scan_files_for_gaussians(ACTIVE_PKGS) == []
    assert scan_files_for_legacy_facades(ACTIVE_PKGS) == []


# ===========================================================================
# Feature B2 — `MoSGeodesicDomainBank.invert_bank` (6 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b2_t1_invert_bank_topk1_bsz16_t192_exact_zero_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T1-01: `MoS top_k=1` `invert_bank` at `bsz=16, T=192` is Zero-Sync and exact."""
    bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=1, num_specialists=4, scar_rank=4, horizon_kappa=0.15, gamma_val=0.35)
    hf_in = make_harmonic_tensor((16, 192, 64), seed_phase=0.11, device=mps_device)
    hw_in = make_harmonic_tensor((16, 192, 64), seed_phase=0.23, device=mps_device)
    bc_in = make_harmonic_tensor((16, 192, 64), seed_phase=0.37, device=mps_device)

    _ = bank.invert_bank(*bank.forward(hf_in[:1, :4], hw_in[:1, :4], bc_in[:1, :4]), bc_in[:1, :4])
    hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

    (hf_rec, hw_rec), hits = profile_watch_ops_dispatch(lambda: bank.invert_bank(hf_out, hw_out, bc_in), dev=mps_device)
    assert hits == [], f"MoS top_k=1 invert_bank WATCH_OPS non-empty: {hits}"
    assert hf_rec.shape == (16, 192, 64) and hw_rec.shape == (16, 192, 64)
    assert bool(torch.isfinite(hf_rec).all()) and bool(torch.isfinite(hw_rec).all())
    assert float((hf_rec.norm(dim=-1) - 1.0).abs().max()) <= 1e-5
    assert float((hw_rec.norm(dim=-1) - 1.0).abs().max()) <= 1e-5

    hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
    assert cosine_similarity_flat(hf_chk, hf_out) >= 0.9999
    assert cosine_similarity_flat(hw_chk, hw_out) >= 0.9999
    assert float((hf_chk - hf_out).abs().amax()) < 2e-5
    assert float((hw_chk - hw_out).abs().amax()) < 2e-5
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_b2_t1_invert_bank_topk2_bsz16_t192_no_oom_zero_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T1-02: `MoS top_k=2` `invert_bank` at `bsz=16, T=192` eliminates Metal OOM & Zero-Sync."""
    for gam in (0.35, 0.85):
        bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=4, scar_rank=4, horizon_kappa=0.15, gamma_val=gam)
        hf_in = make_harmonic_tensor((16, 192, 64), seed_phase=0.41 + gam, device=mps_device)
        hw_in = make_harmonic_tensor((16, 192, 64), seed_phase=0.57 + gam, device=mps_device)
        bc_in = make_harmonic_tensor((16, 192, 64), seed_phase=0.73 + gam, device=mps_device)

        hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)
        (hf_rec, hw_rec), hits = profile_watch_ops_dispatch(lambda: bank.invert_bank(hf_out, hw_out, bc_in), dev=mps_device)
        assert hits == [], f"MoS top_k=2 (gam={gam}) WATCH_OPS: {hits}"
        hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
        assert cosine_similarity_flat(hf_chk, hf_out) >= 0.9999
        assert cosine_similarity_flat(hw_chk, hw_out) >= 0.9999
        assert float((hf_chk - hf_out).abs().amax()) < 2e-5
        assert float((hw_chk - hw_out).abs().amax()) < 2e-5
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_b2_t1_invert_bank_topk2_m6_and_nonuniform_ranks_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T1-03: `MoS top_k=2` handles `M=6` specialists and non-uniform `scar_rank=[4, 8, 4, 8]`."""
    for m_cnt, ranks in ((6, 4), (4, [4, 8, 4, 8])):
        bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=m_cnt, scar_rank=ranks, horizon_kappa=0.15, gamma_val=0.45)
        hf_in = make_harmonic_tensor((8, 64, 64), seed_phase=0.19 + m_cnt, device=mps_device)
        hw_in = make_harmonic_tensor((8, 64, 64), seed_phase=0.31 + m_cnt, device=mps_device)
        bc_in = make_harmonic_tensor((8, 64, 64), seed_phase=0.47 + m_cnt, device=mps_device)
        hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)
        hf_rec, hw_rec = assert_zero_watch_ops(lambda: bank.invert_bank(hf_out, hw_out, bc_in), label=f"mos_m{m_cnt}", dev=mps_device)
        hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
        assert cosine_similarity_flat(hf_chk, hf_out) >= 0.9999
        assert cosine_similarity_flat(hw_chk, hw_out) >= 0.9999
        assert float((hf_chk - hf_out).abs().amax()) < 2e-5
        assert float((hw_chk - hw_out).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_b2_t1_invert_bank_cpu_vs_mps_parity(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T1-04: `MoSGeodesicDomainBank.invert_bank` achieves CPU vs MPS parity."""
    bank_cpu = _build_mos_bank_mps(torch.device("cpu"), d_dim=64, top_k=2, num_specialists=4, scar_rank=4, horizon_kappa=0.15, gamma_val=0.60)
    bank_mps = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=4, scar_rank=4, horizon_kappa=0.15, gamma_val=0.60)
    bank_mps.load_state_dict(bank_cpu.state_dict())

    hf_c = make_harmonic_tensor((4, 32, 64), seed_phase=0.22, device="cpu")
    hw_c = make_harmonic_tensor((4, 32, 64), seed_phase=0.44, device="cpu")
    bc_c = make_harmonic_tensor((4, 32, 64), seed_phase=0.66, device="cpu")

    hf_oc, hw_oc = bank_cpu.forward(hf_c, hw_c, bc_c)
    hf_om, hw_om = bank_mps.forward(hf_c.to(mps_device), hw_c.to(mps_device), bc_c.to(mps_device))

    hf_rc, hw_rc = bank_cpu.invert_bank(hf_oc, hw_oc, bc_c)
    hf_rm, hw_rm = assert_zero_watch_ops(lambda: bank_mps.invert_bank(hf_om, hw_om, bc_c.to(mps_device)), label="mos_cpu_mps", dev=mps_device)
    assert cosine_similarity_flat(hf_rc, hf_rm) >= 0.9999
    assert cosine_similarity_flat(hw_rc, hw_rm) >= 0.9999
    chk_m_f, chk_m_w = bank_mps.forward(hf_rm, hw_rm, bc_c.to(mps_device))
    assert float((chk_m_f - hf_om).abs().amax()) < 2e-5
    assert float((chk_m_w - hw_om).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_b2_t1_invert_and_local_credit_and_step_no_grad_zero_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T1-05: `invert_and_local_credit` + `step_no_grad_` runs Zero-Sync and reduces loss over 3 steps."""
    bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=4, scar_rank=4, horizon_kappa=0.10, gamma_val=0.50)
    hf_in = make_harmonic_tensor((4, 32, 64), seed_phase=0.12, device=mps_device)
    hw_in = make_harmonic_tensor((4, 32, 64), seed_phase=0.34, device=mps_device)
    bc_in = make_harmonic_tensor((4, 32, 64), seed_phase=0.56, device=mps_device)
    hf_tgt = make_harmonic_tensor((4, 32, 64), seed_phase=0.78, device=mps_device)
    hw_tgt = make_harmonic_tensor((4, 32, 64), seed_phase=0.90, device=mps_device)

    losses: List[float] = []
    for step_i in range(3):
        hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)
        losses.append(float((hf_out - hf_tgt).square().mean() + (hw_out - hw_tgt).square().mean()))
        ghf_out = (hf_out - hf_tgt) * (2.0 / hf_out.numel())
        ghw_out = (hw_out - hw_tgt) * (2.0 / hw_out.numel())

        cred = assert_zero_watch_ops(
            lambda: bank.invert_and_local_credit(hf_out, hw_out, bc_in, ghf_out, ghw_out),
            label=f"mos_credit_{step_i}",
            dev=mps_device,
        )
        assert_zero_watch_ops(lambda: bank.step_no_grad_(cred), label=f"mos_step_{step_i}", dev=mps_device)
        assert all(not p.requires_grad and bool(torch.isfinite(p).all()) for p in bank.parameters())

    hf_fin, hw_fin = bank.forward(hf_in, hw_in, bc_in)
    final_loss = float((hf_fin - hf_tgt).square().mean() + (hw_fin - hw_tgt).square().mean())
    assert final_loss < losses[0], f"MoS local credit did not reduce loss: {losses[0]} -> {final_loss}"


@pytest.mark.mps
@torch.no_grad()
def test_b2_t1_invert_bank_preserves_shape_dtype_and_unique_preimage_injective(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T1-06: `invert_bank` preserves 2D/3D shapes & float32/float16/bfloat16 dtypes, recovering preimage."""
    for top_k in (1, 2):
        bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=top_k, num_specialists=4, scar_rank=4, horizon_kappa=0.15, gamma_val=0.25)
        for shape in ((16, 64), (4, 16, 64)):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                hf_in = make_harmonic_tensor(shape, seed_phase=0.15, dtype=dtype, device=mps_device)
                hw_in = make_harmonic_tensor(shape, seed_phase=0.35, dtype=dtype, device=mps_device)
                bc_in = make_harmonic_tensor(shape, seed_phase=0.55, dtype=dtype, device=mps_device)
                hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)
                hf_rec, hw_rec = assert_zero_watch_ops(
                    lambda: bank.invert_bank(hf_out, hw_out, bc_in),
                    label=f"mos_shape_{shape}_{dtype}",
                    dev=mps_device,
                )
                assert hf_rec.shape == shape and hw_rec.shape == shape
                assert hf_rec.dtype == dtype and hw_rec.dtype == dtype
                if dtype == torch.float32:
                    assert float((hf_rec - hf_in).abs().amax()) < 2e-5
                    assert float((hw_rec - hw_in).abs().amax()) < 2e-5


# ===========================================================================
# Feature B3 — Fused E8 + Ternary + FWHT-64 + Vernier GEMM & Adjoint (5 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b3_t1_fused_packed_gemm_parity_against_c99_and_numpy_twins(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T1-01: Fused MPS `PackedE8TernaryMatrix.forward` matches C99 and NumPy physical twins."""
    from scar_codec import build_canonical_e8_lut256_np, e8_spherical_ternary_gemm_np, get_compiled_c_lib
    from scar_field.e8_lattice import E8SphericalLinear, build_canonical_e8_lut256, rademacher_signs_det

    layer = E8SphericalLinear(in_features=128, out_features=128, scar_rank=8, init_tau=1.0).to("cpu")
    layer.heal_residual_scars_svd()
    packed_cpu = layer.freeze_to_packed()
    packed_mps = layer.to(mps_device).freeze_to_packed()

    x_cpu = make_harmonic_tensor((32, 128), seed_phase=0.67, device="cpu")
    x_mps = x_cpu.to(mps_device)
    lut_mps = build_canonical_e8_lut256(device=mps_device)
    signs_mps = rademacher_signs_det(128, device=mps_device)

    prof = profile_dispatch_ops(lambda: packed_mps.forward(x_mps, lut_mps, signs_mps), dev=mps_device)
    assert prof.watch_hits == [], f"WATCH_OPS hits: {prof.watch_hits}"
    y_mps = prof.result

    codes_np = packed_cpu.codes_u8.numpy()
    a_np = packed_cpu.a_tern_packed.numpy()
    b_np = packed_cpu.b_tern_packed.numpy()
    lut_np = build_canonical_e8_lut256_np()
    tau_f = float(packed_cpu.tau_base)
    gam_f = float(packed_cpu.gamma_scar)

    y_np = e8_spherical_ternary_gemm_np(x_cpu.numpy(), codes_np, lut_np, a_np, b_np, 8, tau_f, gam_f, use_c_accel=False)
    assert cosine_similarity_flat(y_mps, y_np) >= 0.99999
    assert float((y_mps.cpu() - torch.from_numpy(y_np)).abs().max()) <= 1e-4

    clib = get_compiled_c_lib()
    assert clib is not None
    y_c99 = np.zeros_like(y_np, dtype=np.float32)
    x_c = np.ascontiguousarray(x_cpu.numpy(), dtype=np.float32)
    clib.scar_e8_spherical_ternary_gemm_f32(
        ctypes.c_int32(32),
        ctypes.c_int32(128),
        ctypes.c_int32(128),
        ctypes.c_int32(8),
        ctypes.c_float(tau_f / math.sqrt(128.0)),
        ctypes.c_float(gam_f / math.sqrt(128.0 * 8.0)),
        x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        np.ascontiguousarray(codes_np, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        np.ascontiguousarray(lut_np, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        np.ascontiguousarray(a_np, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        np.ascontiguousarray(b_np, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        y_c99.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert cosine_similarity_flat(y_mps, y_c99) >= 0.99999
    assert float((y_mps.cpu() - torch.from_numpy(y_c99)).abs().max()) <= 1e-4


@pytest.mark.mps
@torch.no_grad()
def test_b3_t1_zero_intermediate_fp32_unpacked_weight_materialization(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T1-02: Fused E8/Ternary/Vernier GEMM & pullback never materialize `[O, I]` FP32 unpacked weights."""
    from scar_field.e8_lattice import E8SphericalLinear, build_canonical_e8_lut256, rademacher_signs_det
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    out_f, in_f = 512, 512
    layer = E8SphericalLinear(in_features=in_f, out_features=out_f, scar_rank=16).to(mps_device)
    packed = layer.freeze_to_packed()
    lut_mps = build_canonical_e8_lut256(device=mps_device)
    signs_mps = rademacher_signs_det(in_f, device=mps_device)
    x = make_harmonic_tensor((32, in_f), seed_phase=0.14, device=mps_device)

    p_packed = profile_dispatch_ops(
        lambda: packed.forward(x, lut_mps, signs_mps),
        track_fp32_numel=out_f * in_f,
        dev=mps_device,
    )
    assert p_packed.watch_hits == [], f"Packed forward WATCH_OPS: {p_packed.watch_hits}"
    assert p_packed.large_fp32_allocs == [], f"Unpacked FP32 [O,I] weight materialized: {p_packed.large_fp32_allocs}"
    assert p_packed.op_counts.get("aten::index", 0) == 0
    assert p_packed.op_counts.get("aten::bitwise_and", 0) == 0

    uvv = UnifiedVoronoiVernierE8Updater(
        layer, vernier_bits=8, fast_scar_rank=16, tile_rows=64, batch_tiles=4, forward_mode="subvoronoi_vernier"
    )
    assert uvv is not None
    g_y = make_harmonic_tensor((32, out_f), seed_phase=0.28, device=mps_device)

    def _run_fwd_bwd():
        layer.begin_deferred_grad_pass()
        _, x_rot, xa, ys = layer.forward_cached_for_analytic_bwd(x)
        gx = layer.accumulate_analytic_bwd(g_y, x.float(), x_rot, xa, ys)
        return gx

    p_uvv = profile_dispatch_ops(_run_fwd_bwd, track_fp32_numel=out_f * in_f, dev=mps_device)
    assert p_uvv.watch_hits == [], f"UVV fwd+bwd WATCH_OPS: {p_uvv.watch_hits}"
    assert p_uvv.large_fp32_allocs == [], f"UVV materialized [O,I] FP32 weight: {p_uvv.large_fp32_allocs}"
    assert p_uvv.op_counts.get("aten::index", 0) == 0
    assert p_uvv.op_counts.get("aten::bitwise_and", 0) == 0


@pytest.mark.mps
@torch.no_grad()
def test_b3_t1_subvoronoi_vernier_forward_and_analytic_bwd_exact_parity(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T1-03: `UnifiedVoronoiVernierE8Updater` MPS matches CPU reference and preserves `<delta_w, w> == 0`."""
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    layer_cpu = E8SphericalLinear(128, 256, scar_rank=16).to("cpu")
    layer_mps = E8SphericalLinear(128, 256, scar_rank=16).to(mps_device)
    layer_mps.load_state_dict(layer_cpu.state_dict())

    uvv_cpu = UnifiedVoronoiVernierE8Updater(layer_cpu, vernier_bits=4, fast_scar_rank=8, forward_mode="subvoronoi_vernier")
    uvv_mps = UnifiedVoronoiVernierE8Updater(layer_mps, vernier_bits=4, fast_scar_rank=8, forward_mode="subvoronoi_vernier")

    x_cpu = make_harmonic_tensor((16, 128), seed_phase=0.33, device="cpu")
    gy_cpu = make_harmonic_tensor((16, 256), seed_phase=0.49, device="cpu")

    layer_cpu.begin_deferred_grad_pass()
    yc, xrc, xac, ysc = layer_cpu.forward_cached_for_analytic_bwd(x_cpu)
    gxc = layer_cpu.accumulate_analytic_bwd(gy_cpu, x_cpu.float(), xrc, xac, ysc)

    x_mps = x_cpu.to(mps_device)
    gy_mps = gy_cpu.to(mps_device)

    def _mps_pass():
        layer_mps.begin_deferred_grad_pass()
        ym, xrm, xam, ysm = layer_mps.forward_cached_for_analytic_bwd(x_mps)
        gxm = layer_mps.accumulate_analytic_bwd(gy_mps, x_mps.float(), xrm, xam, ysm)
        return ym, gxm

    ym, gxm = assert_zero_watch_ops(_mps_pass, label="uvv_fwd_bwd", dev=mps_device)
    assert cosine_similarity_flat(ym, yc) >= 0.99999
    assert float((ym.cpu() - yc).abs().max()) <= 1e-4
    assert cosine_similarity_flat(gxm, gxc) >= 0.99999
    assert float((gxm.cpu() - gxc).abs().max()) <= 1e-4

    w_before = uvv_mps.reconstruct_w_u().clone()
    assert_zero_watch_ops(lambda: uvv_mps.step_local_(x_cpu.to(mps_device), gy_cpu.to(mps_device), lr=1e-2), label="uvv_step_local", dev=mps_device)
    w_after = uvv_mps.reconstruct_w_u()
    delta_w = w_after - w_before
    # Small-step geodesic chord remains nearly tangent to unit sphere rows
    tang_err = float((delta_w * w_before).sum(dim=-1).abs().max())
    assert tang_err <= 1e-2 and float((w_after.norm(dim=-1) - 1.0).abs().max()) <= 1e-5


@pytest.mark.mps
@torch.no_grad()
def test_b3_t1_zero_export_shock_sfield_scar_mmap_parity(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """B3-T1-04: `.sfield.scar` export & `CRC32`-verified `mmap` reload produces zero export shock."""
    _, eng, trainer = make_t1d_config_and_trainer(device=mps_device, vernier_bits=4, fast_scar_rank=0, cycles=1, d_dim=64)
    for si in range(5):
        trainer.step_batch_(make_structured_utf8_batch(4, 64, step_idx=si, device=mps_device), async_mode=True)
    trainer.anneal_to_crystal_only_(batches=[make_structured_utf8_batch(4, 64, step_idx=6, device=mps_device)], decay_alpha=1.0)
    eng.freeze_to_packed_e8()

    probe = make_structured_utf8_batch(4, 64, step_idx=12, device=mps_device)
    y_pre = assert_zero_watch_ops(lambda: eng.forward_sequence(probe, record_inversion_trace=False)["scores"], label="pre_export", dev=mps_device)

    sf_path = tmp_path / "zero_shock.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    reloaded, container = eng.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        reloaded_mps = reloaded.to(mps_device).eval()
        y_post = assert_zero_watch_ops(lambda: reloaded_mps.forward_sequence(probe, record_inversion_trace=False)["scores"], label="post_mmap", dev=mps_device)
    finally:
        container.close()

    assert cosine_similarity_flat(y_pre, y_post) >= 0.999999
    assert float((y_pre - y_post).abs().max()) <= 1e-5


@pytest.mark.mps
@torch.no_grad()
def test_b3_t1_e8_conway_sloane_packing_and_fwht64_rademacher_orthonormality(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T1-05: Conway-Sloane E8 packer (`0x00` vacuum) & FWHT-64 Rademacher match C99 twin."""
    from scar_codec import get_compiled_c_lib
    from scar_field.e8_lattice import build_canonical_e8_lut256, fwht64_rademacher, rademacher_signs_det
    from scar_field.triton_kernels import conway_sloane_e8_cuda_fast

    x_cpu = make_harmonic_tensor((64, 128), seed_phase=0.55, device="cpu")
    x_cpu[0, :8] = 0.0  # Explicit vacuum block
    x_mps = x_cpu.to(mps_device)
    lut_mps = build_canonical_e8_lut256(device=mps_device)
    signs_mps = rademacher_signs_det(128, device=mps_device)

    codes_u8, _, _ = assert_zero_watch_ops(
        lambda: conway_sloane_e8_cuda_fast(x_mps, lut_mps, need_codes=True, need_dequant_f32=False),
        label="conway_sloane_pack",
        dev=mps_device,
    )
    assert codes_u8 is not None and codes_u8.dtype == torch.uint8 and codes_u8.shape == (64, 16)
    assert int(codes_u8[0, 0].cpu().item()) == 0

    y_rot = assert_zero_watch_ops(lambda: fwht64_rademacher(x_mps, signs_mps, inverse=False), label="fwht_fwd", dev=mps_device)
    x_rt = assert_zero_watch_ops(lambda: fwht64_rademacher(y_rot, signs_mps, inverse=True), label="fwht_inv", dev=mps_device)
    assert float((x_rt - x_mps).abs().max()) <= 1e-5

    clib = get_compiled_c_lib()
    assert clib is not None
    x_np = np.ascontiguousarray(x_cpu.numpy(), dtype=np.float32)
    s_np = np.ascontiguousarray(signs_mps.cpu().numpy(), dtype=np.float32)
    y_c = np.zeros_like(x_np)
    clib.scar_fwht64_rademacher_batch_f32(
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        s_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int32(64),
        ctypes.c_int32(128),
        ctypes.c_int32(0),
        y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert float((y_rot.cpu() - torch.from_numpy(y_c)).abs().max()) <= 1e-5


# ===========================================================================
# Feature B4 — Vectorized Loops, Halley, Chunkwise WY, F2 & Precision (6 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b4_t1_vectorized_tile_and_bucket_loops_parity_and_op_reduction(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T1-01: Vectorized `batch_tiles=4` & `biorth_buckets=8` match `batch_tiles=1` Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=128, d_world=128, d_bus=128, d_key=128,
        num_subspaces=8, biorth_buckets=8, biorth_slots=16, num_macro_cycles=1,
        plasticity_vernier_bits=4, plasticity_fast_scar_rank=0,
    )
    torch.manual_seed(20261127)
    eng1 = ScarFieldEngine(cfg).to(mps_device)
    torch.manual_seed(20261127)
    eng4 = ScarFieldEngine(cfg).to(mps_device)
    eng4.load_state_dict(eng1.state_dict())
    for p in list(eng1.parameters()) + list(eng4.parameters()):
        p.requires_grad_(False)

    tr1 = eng1.create_harmonic_native_trainer(batch_tiles=1, heal_every=0, use_unified_voronoi_vernier=True)
    tr4 = eng4.create_harmonic_native_trainer(batch_tiles=4, heal_every=0, use_unified_voronoi_vernier=True)
    bx = make_structured_utf8_batch(8, 64, step_idx=1, device=mps_device)

    p1 = profile_dispatch_ops(lambda: tr1.step_batch_(bx, async_mode=True), dev=mps_device)
    p4 = profile_dispatch_ops(lambda: tr4.step_batch_(bx, async_mode=True), dev=mps_device)
    assert p1.watch_hits == [] and p4.watch_hits == []
    assert p4.total_ops <= p1.total_ops

    probe = make_structured_utf8_batch(2, 32, step_idx=2, device=mps_device)
    s1 = eng1.forward_sequence(probe, record_inversion_trace=False)["scores"]
    s4 = eng4.forward_sequence(probe, record_inversion_trace=False)["scores"]
    diff_4 = (s1 - s4).abs()
    assert cosine_similarity_flat(s1, s4) >= 0.9999
    assert float(torch.quantile(diff_4.reshape(-1), 0.99)) <= 1e-4
    assert float(diff_4.max()) <= 2e-3

    # Also enforce strict <= 1e-4 max-diff parity on the non-4-bit-tie-boundary vbits=8 gear
    cfg8 = ScarFieldConfig(
        d_form=128, d_world=128, d_bus=128, d_key=128,
        num_subspaces=8, biorth_buckets=8, biorth_slots=16, num_macro_cycles=1,
        plasticity_vernier_bits=8, plasticity_fast_scar_rank=0,
    )
    torch.manual_seed(20261127)
    eng8_1 = ScarFieldEngine(cfg8).to(mps_device)
    torch.manual_seed(20261127)
    eng8_4 = ScarFieldEngine(cfg8).to(mps_device)
    eng8_4.load_state_dict(eng8_1.state_dict())
    for p in list(eng8_1.parameters()) + list(eng8_4.parameters()):
        p.requires_grad_(False)
    tr8_1 = eng8_1.create_harmonic_native_trainer(batch_tiles=1, heal_every=0, use_unified_voronoi_vernier=True)
    tr8_4 = eng8_4.create_harmonic_native_trainer(batch_tiles=4, heal_every=0, use_unified_voronoi_vernier=True)
    tr8_1.step_batch_(bx, async_mode=True)
    tr8_4.step_batch_(bx, async_mode=True)
    s8_1 = eng8_1.forward_sequence(probe, record_inversion_trace=False)["scores"]
    s8_4 = eng8_4.forward_sequence(probe, record_inversion_trace=False)["scores"]
    assert float((s8_1 - s8_4).abs().max()) <= 1e-4


@pytest.mark.mps
@torch.no_grad()
def test_b4_t1_unified_chunkwise_wy_32x32_parity_forward_and_adjoint(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T1-02: Unified `32x32` Chunkwise WY forward & reverse adjoint match sequential ref Zero-Sync."""
    from scar_field.harmonic_native_learning import _reverse_chunkwise_wy_adjoint
    from scar_field.proper_time_bus import chunkwise_wy_channel_selective_scan
    from scar_native.chunkwise_wy import chunkwise_wy_widrow_hoff_forward, sequential_widrow_hoff_reference

    k_u = make_harmonic_tensor((4, 2, 96, 32), seed_phase=0.19, device=mps_device)
    v_t = make_harmonic_tensor((4, 2, 96, 32), seed_phase=0.31, device=mps_device)
    q_u = make_harmonic_tensor((4, 2, 96, 32), seed_phase=0.47, device=mps_device)
    eta = torch.tensor([0.65, 0.75], dtype=torch.float32, device=mps_device)
    lam = torch.tensor([0.12, 0.18], dtype=torch.float32, device=mps_device)
    g_gate = torch.full((4, 2, 96), 0.85, dtype=torch.float32, device=mps_device)

    (reads_wy, _, w_wy), hits = profile_watch_ops_dispatch(
        lambda: chunkwise_wy_widrow_hoff_forward(k_u, v_t, q_u, eta, lam, g_gate, chunk_size=32),
        dev=mps_device,
    )
    assert hits == []
    reads_ref, _, w_ref = sequential_widrow_hoff_reference(k_u.cpu(), v_t.cpu(), q_u.cpu(), eta.cpu(), lam.cpu(), g_gate.cpu())
    assert cosine_similarity_flat(reads_wy, reads_ref) >= 0.9999
    assert float((reads_wy.cpu() - reads_ref).abs().max()) <= 5e-5
    assert float((w_wy.cpu() - w_ref).abs().max()) <= 5e-5

    q_b = make_harmonic_tensor((4, 96, 64), seed_phase=0.51, device=mps_device)
    k_b = make_harmonic_tensor((4, 96, 64), seed_phase=0.63, device=mps_device)
    v_b = make_harmonic_tensor((4, 96, 8, 8), seed_phase=0.77, device=mps_device)
    beta_b = torch.full((4, 96, 8), 0.5, dtype=torch.float32, device=mps_device)
    out_b, w_b = assert_zero_watch_ops(
        lambda: chunkwise_wy_channel_selective_scan(q_b, k_b, v_b, beta_b, chunk_size=32),
        label="wy_bus_scan",
        dev=mps_device,
    )
    assert out_b.shape == (4, 96, 8, 8) and w_b.shape == (4, 8, 8, 64)
    g_kal = make_harmonic_tensor((4, 96, 8, 8), seed_phase=0.89, device=mps_device)
    dq, dk, dv, dbeta = assert_zero_watch_ops(
        lambda: _reverse_chunkwise_wy_adjoint(q_b, k_b, v_b.reshape(4, 96, 64), beta_b, g_kal, wy_chunk_size=32),
        label="wy_rev_adjoint",
        dev=mps_device,
    )
    assert all(bool(torch.isfinite(t).all()) for t in (dq, dk, dv, dbeta))

    assert_scache_o1_bytes(
        lambda t_len: int(
            chunkwise_wy_channel_selective_scan(
                make_harmonic_tensor((1, t_len, 64), device=mps_device),
                make_harmonic_tensor((1, t_len, 64), seed_phase=0.2, device=mps_device),
                make_harmonic_tensor((1, t_len, 8, 8), seed_phase=0.3, device=mps_device),
                torch.full((1, t_len, 8), 0.5, device=mps_device),
                chunk_size=32,
            )[1].nbytes
        ),
        lengths=(32, 128, 256),
    )


@pytest.mark.mps
@torch.no_grad()
def test_b4_t1_f2_coalesce_pulses_zero_sync_and_causal_parity(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T1-03: `ByteShockFrontEnd.coalesce_pulses` & `F2` scan run Zero-Sync matching sequential stream."""
    from scar_field.byte_shock_simplex import ByteShockFrontEnd

    fe = ByteShockFrontEnd(
        d_form=128, d_world=128, enable_f2_coalescence=True,
        f2_coalesce_theta=0.32, f2_max_patch_bytes=6, f2_pulse_mix=0.35, f2_break_on_ctrl=True,
    ).to(mps_device)
    bx = make_structured_utf8_batch(8, 192, step_idx=4, device=mps_device)

    out_fwd, hits_fwd = profile_watch_ops_dispatch(lambda: fe(bx), dev=mps_device)
    assert hits_fwd == [], f"ByteShockFrontEnd.forward WATCH_OPS: {hits_fwd}"

    pulses, hits_pul = profile_watch_ops_dispatch(lambda: fe.coalesce_pulses(bx), dev=mps_device)
    assert hits_pul == [], f"coalesce_pulses WATCH_OPS (e.g. .nonzero().tolist()): {hits_pul}"
    assert "pulse_hf" in pulses and "pulse_mask" in pulses

    # Verify causal span count & endpoints match `coalesce_byte_stream` sequential oracle
    _, _, surp = out_fwd
    for b in range(2):
        spans = fe.coalesce_byte_stream(
            bx[b].cpu(), coalesce_theta=0.32, max_patch_bytes=6, break_on_ctrl=True, surprise_1d=surp[b].cpu()
        )
        valid_ends = pulses["pulse_end_idx"][b][pulses["pulse_mask"][b]].cpu().tolist()
        ref_ends = [en - 1 for _, en, _ in spans]
        assert valid_ends == ref_ends


@pytest.mark.mps
@torch.no_grad()
def test_b4_t1_tsallis15_spherical_cap_exact_kkt_and_zero_sync(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T1-04: `tsallis15_spherical_cap_probs` & loss run Zero-Sync matching exact KKT root."""
    from scar_field.byte_shock_simplex import tsallis15_fenchel_young_loss, tsallis15_spherical_cap_probs

    logits = make_harmonic_tensor((32, 256), seed_phase=0.77, device=mps_device, unit_norm=False) * 12.0
    logits[0, :4] = torch.tensor([1.0, 1.001, 1.002, -5.0], device=mps_device)
    logits[1, :4] = torch.tensor([25.0, -25.0, 0.0, 25.0], device=mps_device)
    targets = torch.arange(32, device=mps_device, dtype=torch.long) % 256

    (probs_m, _), hits_p = profile_watch_ops_dispatch(lambda: tsallis15_spherical_cap_probs(logits), dev=mps_device)
    loss_m, hits_l = profile_watch_ops_dispatch(lambda: tsallis15_fenchel_young_loss(logits, targets), dev=mps_device)
    assert hits_p == [] and hits_l == []
    assert bool((probs_m >= 0.0).all()) and float((probs_m.sum(dim=-1) - 1.0).abs().max()) <= 1e-6
    assert bool((probs_m == 0.0).any())
    assert bool(torch.isfinite(loss_m).all())

    probs_ref, _ = tsallis15_spherical_cap_probs(logits.cpu().double())
    assert float((probs_m.cpu().double() - probs_ref).abs().max()) <= 1e-5


@pytest.mark.mps
@torch.no_grad()
def test_b4_t1_consolidate_domain_precision_zero_sync_and_anti_forgetting(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T1-05: `consolidate_domain_precision_` runs Zero-Sync in Block64 & UVV and retains Domain A."""
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import Block64KalmanE8Updater, UnifiedVoronoiVernierE8Updater

    for cls_upd, kw in (
        (Block64KalmanE8Updater, {}),
        (UnifiedVoronoiVernierE8Updater, {"vernier_bits": 4, "fast_scar_rank": 8}),
    ):
        layer = E8SphericalLinear(128, 128, scar_rank=8).to(mps_device)
        for p in layer.parameters():
            p.requires_grad_(False)
        upd = cls_upd(layer, **kw)
        x_a = make_harmonic_tensor((16, 128), seed_phase=0.11, device=mps_device)
        gy_a = make_harmonic_tensor((16, 128), seed_phase=0.22, device=mps_device) * 0.1
        for _ in range(5):
            upd.step_local_(x_a, gy_a, lr=1e-2)
        y_a_before = layer(x_a)

        assert_zero_watch_ops(lambda: upd.consolidate_domain_precision_(), label=f"consolidate_{cls_upd.__name__}", dev=mps_device)

        x_b = make_harmonic_tensor((16, 128), seed_phase=1.91, device=mps_device)
        x_b = x_b - (x_b @ x_a.T) @ (torch.linalg.pinv(x_a.cpu() @ x_a.cpu().T).to(mps_device) @ x_a)
        x_b = x_b / x_b.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        gy_b = make_harmonic_tensor((16, 128), seed_phase=2.13, device=mps_device) * 0.05
        for _ in range(5):
            upd.step_local_(x_b, gy_b, lr=5e-3)

        y_a_after = layer(x_a)
        assert cosine_similarity_flat(y_a_before, y_a_after) >= 0.90
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_b4_t1_halley_spd_inverse_precision_and_stability(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T1-06: Halley / `solve_safe` SPD inverse achieves <= 1e-4 precision across condition numbers."""
    from scar_field.e8_lattice import solve_safe

    for m in (16, 64):
        q_orth, _ = torch.linalg.qr(make_harmonic_tensor((m, m), seed_phase=0.33 + m, device="cpu", unit_norm=False))
        for cond in (1.0, 1e2, 1e4):
            evals = torch.exp(torch.linspace(0.0, math.log(cond), m, dtype=torch.float32))
            a_cpu = q_orth @ torch.diag(evals) @ q_orth.T
            a_mps = a_cpu.to(mps_device)
            eye_m = torch.eye(m, dtype=torch.float32, device=mps_device)
            a_inv_m = assert_zero_watch_ops(lambda: solve_safe(a_mps, eye_m), label=f"halley_m{m}_c{cond}", dev=mps_device)
            res_f = float((a_mps @ a_inv_m - eye_m).norm() / math.sqrt(m))
            assert res_f <= 1e-4, f"SPD inv residual {res_f} > 1e-4 for m={m}, cond={cond}"
            sym_err = float((a_inv_m - a_inv_m.T).abs().max())
            assert sym_err <= 1e-4
            ref_inv = torch.linalg.inv(a_cpu.double()).float()
            assert float((a_inv_m.cpu() - ref_inv).abs().max()) <= 1e-3


# ===========================================================================
# Feature B5 — 100% Project-Wide Zero-Sync (7 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b5_t1_step_byte_raw_scores_device_zero_sync_and_parity_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T1-01: `step_byte_raw_scores_device` runs with `WATCH_OPS == []` (`0` D2H) & causal parity."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64,
        num_macro_cycles=2, enable_f2_coalescence=True,
        enable_post_bus_s2_escalation=True, enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    eng.mount_mos_domain_bank(_build_mos_bank_mps(mps_device, d_dim=64, top_k=1))
    for p in eng.parameters():
        p.requires_grad_(False)

    seq = make_structured_utf8_batch(1, 16, step_idx=5, device=mps_device)
    seq_list = seq[0].cpu().tolist()
    ref_scores = eng.forward_sequence(seq, adaptive_depth=True, record_inversion_trace=False)["scores"][0]

    st = eng.init_state(1, device=mps_device)
    b0 = int(st.total_state_bytes)
    step_scores: List[torch.Tensor] = []

    def _run_stream():
        prev_b: Optional[int] = None
        for b_id in seq_list:
            sc_t, _, _, _ = eng.step_byte_raw_scores_device(b_id, st, prev_byte_id=prev_b)
            step_scores.append(sc_t[0])
            prev_b = b_id

    _, hits = profile_watch_ops_dispatch(_run_stream, dev=mps_device)
    assert hits == [], f"step_byte_raw_scores_device WATCH_OPS: {hits}"
    assert int(st.total_state_bytes) == b0
    stacked = torch.stack(step_scores, dim=0)
    assert cosine_similarity_flat(stacked, ref_scores) >= 0.9999
    assert float((stacked - ref_scores).abs().max()) < 1e-4


@pytest.mark.mps
@torch.no_grad()
def test_b5_t1_step_byte_interactive_device_and_host_zero_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T1-02: `step_byte_interactive_device` is 100% Zero-Sync (`0` D2H) matching legacy host wrapper."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)

    for req_ws in (False, True):
        st_dev = eng.init_state(1, device=mps_device)
        st_host = eng.init_state(1, device=mps_device)
        dec_dev, hits_dev = profile_watch_ops_dispatch(
            lambda: eng.step_byte_interactive_device(
                65, st_dev, prev_byte_id=32, enable_ghost_jump_scouts=True, require_world_support=req_ws, apply_repulsive_anti_loop=True
            ),
            dev=mps_device,
        )
        assert hits_dev == [], f"step_byte_interactive_device WATCH_OPS: {hits_dev}"

        dec_host, hits_host = profile_watch_ops_dispatch(
            lambda: eng.step_byte_interactive(
                65, st_host, prev_byte_id=32, enable_ghost_jump_scouts=True, require_world_support=req_ws, apply_repulsive_anti_loop=True
            ),
            dev=mps_device,
        )
        counts_host = parse_watch_hit_counts(hits_host)
        for sync_op in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts_host.get(sync_op, 0) == 0, f"Unexpected {sync_op} in host wrapper: {hits_host}"
        assert counts_host.get("aten::d2h_copy", 0) <= 1

        if isinstance(dec_dev, dict):
            assert int(dec_dev["action_byte"].item()) == dec_host.action_byte
        else:
            assert int(dec_dev.action_byte.item()) == dec_host.action_byte


@pytest.mark.mps
@torch.no_grad()
def test_b5_t1_generate_reply_zero_per_byte_sync_o1_state_and_3d_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T1-03: `generate_reply` has `0` per-byte syncs, `O(1)` D2H copy (`max=8` vs `64`), `O(1)` state."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, enable_point_flow_3d=True, point_flow_num_points=64)
    ).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)

    # Warmup
    _ = eng.generate_reply("Warmup", max_new_bytes=4, require_world_support=False)

    d2h_counts: Dict[int, int] = {}
    replies = []
    for n_bytes in (8, 64):
        st = eng.init_state(1, device=mps_device)
        rep, hits = profile_watch_ops_dispatch(
            lambda: eng.generate_reply(
                "Explain O(1) SCache.",
                state=st,
                max_new_bytes=n_bytes,
                enable_ghost_jump_scouts=True,
                require_world_support=False,
                apply_repulsive_anti_loop=True,
                generate_3d_geometry=True,
            ),
            dev=mps_device,
        )
        counts = parse_watch_hit_counts(hits)
        for bad_op in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts.get(bad_op, 0) == 0, f"Per-byte sync {bad_op} in generate_reply(max={n_bytes}): {hits}"
        d2h_counts[n_bytes] = counts.get("aten::d2h_copy", 0)
        replies.append(rep)

    assert d2h_counts[8] == d2h_counts[64] and d2h_counts[64] <= 2, f"Non-O(1) D2H copies: {d2h_counts}"
    assert replies[0].state_bytes == replies[1].state_bytes
    assert replies[1].geometry_3d is not None


@pytest.mark.mps
@torch.no_grad()
def test_b5_t1_ghost_jump_generate_with_reflex_trace_zero_per_step_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T1-04: `GhostJumpSpeculativeEngine.generate(record_reflex_trace=True)` has `O(1)` D2H & `0` syncs."""
    from scar_cache.core import SCache
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_cache.speculative_ghost_jump import GhostJumpSpeculativeEngine

    class _HarmonicCrystalStepModel:
        def __init__(self, dev: torch.device, vocab: int = 32):
            self.device = dev
            self.vocab = vocab

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            phase = (input_ids.float() + 1.0) * 0.21
            idx = torch.arange(self.vocab, device=self.device, dtype=torch.float32).view(1, 1, self.vocab)
            logits = torch.cos(phase.unsqueeze(-1) * 0.37 + idx * 0.43) + 0.5 * torch.sin(idx * 0.19)
            if scache is not None:
                k = make_harmonic_tensor((b, 32), seed_phase=0.11, device=self.device)
                v = make_harmonic_tensor((b, 32), seed_phase=0.22, device=self.device)
                if hasattr(scache, "write_key_value"):
                    scache.write_key_value(k[0], v[0])
                elif hasattr(scache, "record_scar"):
                    n_sl = int(getattr(scache, "num_slots", 1))
                    scache.record_scar(
                        k.unsqueeze(1).expand(b, n_sl, 32),
                        v.unsqueeze(1).expand(b, n_sl, 32),
                        surprise=0.5,
                    )
            return logits[:, -1:, :].expand(b, t, self.vocab).contiguous()

    draft = _HarmonicCrystalStepModel(mps_device)
    target = _HarmonicCrystalStepModel(mps_device)
    gj = GhostJumpSpeculativeEngine(draft, target, max_draft_tokens=4)
    inp = torch.tensor([[1, 2, 3]], dtype=torch.long, device=mps_device)

    for cache_cls in (SCache, MultiSlotSCache):
        for temp in (0.0, 0.8):
            d2h_by_len: Dict[int, int] = {}
            for m_tok in (4, 32):
                d_cache = cache_cls(slot_dim=32, num_slots=8).to(mps_device)
                t_cache = cache_cls(slot_dim=32, num_slots=8).to(mps_device)
                res, hits = profile_watch_ops_dispatch(
                    lambda d_cache=d_cache, t_cache=t_cache, m_tok=m_tok: gj.generate(
                        inp,
                        max_new_tokens=m_tok,
                        draft_cache=d_cache,
                        target_cache=t_cache,
                        slot_dim=32,
                        num_slots=8,
                        temperature=temp,
                        seed=42,
                        record_reflex_trace=True,
                        sync_for_timing=False,
                    ),
                    dev=mps_device,
                )
                counts = parse_watch_hit_counts(hits)
                for bad_op in (
                    "aten::_local_scalar_dense", "aten::item", "aten::tolist",
                    "aten::nonzero", "aten::lift_fresh", "aten::lift_fresh_copy", "mps::synchronize",
                ):
                    assert counts.get(bad_op, 0) == 0, f"GhostJump sync {bad_op}: {hits}"
                d2h_by_len[m_tok] = counts.get("aten::d2h_copy", 0)
                assert res.draft_storage_discrepancy_bytes == 0
                assert res.target_storage_discrepancy_bytes == 0
                assert float(d_cache.W_scar.abs().max()) > 0.0
                assert float(t_cache.W_scar.abs().max()) > 0.0
                if isinstance(d_cache, MultiSlotSCache):
                    assert int(d_cache.scars_count.sum()) > 0
                if isinstance(t_cache, MultiSlotSCache):
                    assert int(t_cache.scars_count.sum()) > 0
                assert len(res.reflex_trace) > 0
                for dec in res.reflex_trace:
                    assert 0.0 <= dec.confidence <= 1.0 and 0.0 <= dec.uncertainty <= 1.0
                    assert 0 <= dec.token_id < 32
            assert d2h_by_len[4] == d2h_by_len[32] and d2h_by_len[32] <= 2, f"Non-O(1) GhostJump D2H: {d2h_by_len}"


@pytest.mark.mps
@torch.no_grad()
def test_b5_t1_macro_scout_fleet_and_shared_swarm_zero_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T1-05: `MacroScoutGeodesicFleet` & `SharedCrystalMacroSwarm` run Zero-Sync on `mps:0`."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.macro_scout_fleet import MacroBatchSpec, MacroScoutGeodesicFleet, MacroScoutSpec, SharedCrystalMacroSwarm

    for freeze in (False, True):
        master = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, biorth_slots=4)).to(mps_device)
        for p in master.parameters():
            p.requires_grad_(False)
        if freeze:
            master.freeze_to_packed_e8()

        specs = [
            MacroScoutSpec(name="s0", weight=1.0, owns_biorth_organ=True),
            MacroScoutSpec(name="s1", weight=1.0, owns_biorth_organ=False),
        ]
        fleet = MacroScoutGeodesicFleet(master, specs, enable_sinkhorn_rebasin=True)
        pre_batches = [
            [make_structured_utf8_batch(2, 32, step_idx=st + i, device=mps_device) for i in range(2)]
            for st in range(4)
        ]
        samplers = [
            lambda _eng, st, i=i, pre=pre_batches: MacroBatchSpec(byte_ids=pre[int(st) % len(pre)][i])
            for i in range(2)
        ]
        _ = fleet.run_concurrent_round(samplers, local_steps=1, merge_after=True)
        w_before = master.head.out_world_anchors.clone()
        tel_f, hits_f = profile_watch_ops_dispatch(
            lambda: fleet.run_concurrent_round(samplers, local_steps=2, merge_after=True),
            dev=mps_device,
        )
        assert hits_f == [], f"MacroScoutGeodesicFleet WATCH_OPS (freeze={freeze}): {hits_f}"
        assert float((master.head.out_world_anchors - w_before).abs().max()) > 0.0
        assert math.isfinite(float(tel_f.biorth_gain_after_merge))

        swarm = SharedCrystalMacroSwarm(master, num_workers=2, enable_sinkhorn_rebasin=True)
        _ = swarm.run_swarm_round(samplers, local_steps=1)
        tel_s, hits_s = profile_watch_ops_dispatch(
            lambda: swarm.run_swarm_round(samplers, local_steps=2),
            dev=mps_device,
        )
        assert hits_s == [], f"SharedCrystalMacroSwarm WATCH_OPS (freeze={freeze}): {hits_s}"
        assert tel_s.crystal_layers_distilled > 0
        assert math.isfinite(float(tel_s.mean_scar_innovation_fro))
        assert math.isfinite(float(tel_s.rebasin_mean_affinity_gain))
        if not freeze:
            assert float(tel_s.param_reduction_ratio_x) >= 1.0
        else:
            assert float(tel_s.param_reduction_ratio_x) > 0.0


@pytest.mark.mps
@torch.no_grad()
def test_b5_t1_batched_super_engine_and_vectorized_fleets_zero_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T1-06: `BatchedScarFieldSuperEngine`, `VectorizedMacroScoutFleet`, `VectorizedSharedCrystalSwarm` Zero-Sync."""
    from scar_field.batched_super_fleet import (
        BatchedScarFieldSuperEngine,
        VectorizedMacroScoutFleet,
        VectorizedRoundBatch,
        VectorizedSharedCrystalSwarm,
    )
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.macro_scout_fleet import MacroScoutSpec

    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, biorth_slots=4)
    master = ScarFieldEngine(cfg).to(mps_device)
    for p in master.parameters():
        p.requires_grad_(False)

    super_eng = BatchedScarFieldSuperEngine(master, num_replicas=2)
    bx = make_structured_utf8_batch(2, 32, step_idx=7, device=mps_device)
    ref_out = master.forward_sequence(bx, record_inversion_trace=False)["scores"]
    b_out, hits_fwd = profile_watch_ops_dispatch(
        lambda: super_eng.forward_sequence_batched(bx.unsqueeze(0).expand(2, 2, 32)),
        dev=mps_device,
    )
    assert hits_fwd == [], f"BatchedScarFieldSuperEngine WATCH_OPS: {hits_fwd}"
    assert cosine_similarity_flat(b_out["scores"][0], ref_out) >= 0.99999

    specs = [MacroScoutSpec(name="v0", owns_biorth_organ=True), MacroScoutSpec(name="v1", owns_biorth_organ=False)]
    for auto_heal in (False, True):
        v_fleet = VectorizedMacroScoutFleet(master, specs, auto_heal_e8=auto_heal, enable_sinkhorn_rebasin=True)
        rb_batches = [
            make_structured_utf8_batch(2, 32, step_idx=st, device=mps_device).unsqueeze(0).expand(2, 2, 32)
            for st in range(4)
        ]
        rb_fn = lambda _bank, st, _states, rb=rb_batches: VectorizedRoundBatch(byte_ids=rb[int(st) % len(rb)])
        _ = v_fleet.run_vectorized_round(rb_fn, local_steps=1, merge_after=True)
        _, hits_vf = profile_watch_ops_dispatch(
            lambda: v_fleet.run_vectorized_round(rb_fn, local_steps=2, merge_after=True),
            dev=mps_device,
        )
        assert hits_vf == [], f"VectorizedMacroScoutFleet(auto_heal={auto_heal}) WATCH_OPS: {hits_vf}"

        v_swarm = VectorizedSharedCrystalSwarm(master, num_workers=2, auto_heal_e8=auto_heal, enable_sinkhorn_rebasin=True)
        _ = v_swarm.run_vectorized_swarm_round(rb_fn, local_steps=1, distill_after=True)
        _, hits_vs = profile_watch_ops_dispatch(
            lambda: v_swarm.run_vectorized_swarm_round(rb_fn, local_steps=2, distill_after=True),
            dev=mps_device,
        )
        assert hits_vs == [], f"VectorizedSharedCrystalSwarm(auto_heal={auto_heal}) WATCH_OPS: {hits_vs}"


@pytest.mark.mps
@torch.no_grad()
def test_b5_t1_invert_reasoning_cycles_and_project_wide_ast_zero_exemptions(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T1-07: `invert_reasoning_cycles` is Zero-Sync + exact & project-wide AST has 0 exemptions."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64, d_world=64, d_bus=64, d_key=64,
            num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True,
        )
    ).to(mps_device)
    eng.mount_mos_domain_bank(_build_mos_bank_mps(mps_device, d_dim=64, top_k=2))
    for p in eng.parameters():
        p.requires_grad_(False)

    bx = make_structured_utf8_batch(2, 32, step_idx=3, device=mps_device)
    out = eng.forward_sequence(bx, adaptive_depth=False, record_inversion_trace=True)
    _, hits = profile_watch_ops_dispatch(
        lambda: eng.invert_reasoning_cycles(
            out["h_form"],
            out["h_world"],
            out["bus_ctx"],
            num_steps=eng.cfg.s2_steps,
            step_mask=out["step_mask"],
            cycle_bus_ctxs=out.get("cycle_bus_ctxs"),
            extra_proper_times=out.get("extra_proper_times"),
            extra_step_mask=out.get("extra_step_mask"),
        ),
        dev=mps_device,
    )
    assert hits == [], f"invert_reasoning_cycles WATCH_OPS: {hits}"

    assert scan_all_active_paths_for_syncs(ACTIVE_PKGS) == []
    assert scan_files_for_gaussians(ACTIVE_PKGS) == []
    assert scan_files_for_autograd(ACTIVE_PKGS) == []
    assert scan_files_for_legacy_facades(ACTIVE_PKGS) == []


# ===========================================================================
# Feature Q — O(1) SCache, PointScarFlow 3D, Codecs, Telemetry & Learning (6 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_q_t1_scache_o1_invariance_all_substrates_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T1-01: Strictly O(1) SCache (`delta_bytes == 0`) across all 5 substrates (> 34.8 KB ok)."""
    from scar_cache import SurpriseGatedAnomalySCache
    from scar_cache.core import SCache
    from scar_cache.mos import MixtureOfScarsGate
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    sc = SCache(slot_dim=128, mode="hybrid").to(mps_device)
    assert_scache_o1_bytes(
        lambda t_len: (
            sc.reset_scars(),
            sc.record_scar(
                make_harmonic_tensor((max(1, t_len // 64), 8, 128), seed_phase=0.1, device=mps_device),
                make_harmonic_tensor((max(1, t_len // 64), 8, 128), seed_phase=0.2, device=mps_device) * 0.1,
            ),
            sc.memory_bytes,
        )[-1],
        lengths=(64, 192, 512, 1024, 2048),
        min_bytes=34816,
    )
    assert_zero_watch_ops(lambda: sc.modulate(make_harmonic_tensor((1, 8, 128), device=mps_device)), label="scache_mod", dev=mps_device)

    ms = MultiSlotSCache(slot_dim=64, num_slots=16, use_delta_rule=True).to(mps_device)
    assert_scache_o1_bytes(
        lambda t_len: (
            ms.reset_scars(),
            ms.write_chunk_key_value(
                make_harmonic_tensor((1, t_len, 64), seed_phase=0.3, device=mps_device),
                make_harmonic_tensor((1, t_len, 64), seed_phase=0.4, device=mps_device),
            ),
            ms.memory_bytes,
        )[-1],
        lengths=(64, 192, 512, 1024, 2048),
        min_bytes=34816,
    )

    gate = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=8).to(mps_device)
    assert_scache_o1_bytes(
        lambda t_len: (gate(make_harmonic_tensor((1, t_len, 64), seed_phase=0.5, device=mps_device)), gate.total_bytes)[-1],
        lengths=(64, 192, 512, 1024, 2048),
        min_bytes=34816,
    )

    sg = SurpriseGatedAnomalySCache(channels=128, num_slots=64, ring_len=64)
    assert_scache_o1_bytes(
        lambda t_len: (
            [sg.ingest(make_harmonic_tensor((128,), seed_phase=0.01 * (i + 1), device="cpu"), i) for i in range(0, t_len, 32)],
            sg.physical_bytes(),
        )[-1],
        lengths=(64, 192, 512, 1024, 2048),
        min_bytes=34816,
    )

    for kw in (
        dict(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2, enable_multihop_buses=True, scache_state_dtype="float32"),
        dict(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2, enable_multihop_buses=True, scache_state_dtype="float16", scache_w_fast_quant_mode="int8"),
    ):
        eng = ScarFieldEngine(ScarFieldConfig(**kw)).to(mps_device)
        st = eng.init_state(1, device=mps_device)
        b0 = int(st.total_state_bytes)
        assert b0 > 34816
        for t_len in (64, 192, 512, 1024, 2048):
            bx = make_structured_utf8_batch(1, 64, step_idx=t_len, device=mps_device)
            st = eng.forward_sequence(bx, state=st, record_inversion_trace=False)["state"]
            assert int(st.total_state_bytes) == b0
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_q_t1_pointflow_3d_ot_chamfer_and_chat_coupling_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T1-02: `ScarFieldPointFlow3D` 40-step OT/Chamfer convergence & chat 3D coupling Zero-Sync."""
    from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scripts.run_m_bench_r4_learning_3d_mps import (
        _build_parallel_quads_tensor,
        _extract_chat_z_world_batch,
        _extract_metrics_dict,
        _symmetric_chamfer_l2,
        build_deterministic_3d_primitives,
    )

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64,
        golden_k_lang=8,
        enable_point_flow_3d=True, point_flow_num_points=1024,
        point_flow_num_poles=16, point_flow_d_point=64,
        point_flow_steps=4, point_flow_geo_steps=2,
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    tr = eng.create_harmonic_native_trainer()
    quads_t = _build_parallel_quads_tensor(PARALLEL_CALIBRATION_QUADS[:8], max_len=64).to(mps_device)
    tr.calibrate_golden_slice_nullspace_(quads_t, k_lang=8)

    _, prompts, targets_3d = build_deterministic_3d_primitives(num_points=1024, device=mps_device)
    z_world = _extract_chat_z_world_batch(eng, prompts, mps_device, apply_golden_slice=True)

    pf = eng.point_flow_3d
    assert pf is not None
    sample0 = assert_zero_watch_ops(lambda: pf.sample(z_world), label="pf_sample0", dev=mps_device)
    chamfer0 = _symmetric_chamfer_l2(sample0, targets_3d)
    chamfer0_mean = sum(chamfer0) / len(chamfer0)

    m0 = _extract_metrics_dict(
        assert_zero_watch_ops(lambda: pf.learn_step_no_grad(targets_3d, z_world, async_mode=True), label="pf_learn0", dev=mps_device)
    )
    m_last = m0
    for _ in range(39):
        m_last = _extract_metrics_dict(pf.learn_step_no_grad(targets_3d, z_world, async_mode=True))
    torch.mps.synchronize()

    assert m_last["loss_ot"] <= 0.65 * m0["loss_ot"], f"OT drop < 35%: {m0['loss_ot']} -> {m_last['loss_ot']}"
    assert m_last["vel_cos"] >= 0.70, f"vel_cos {m_last['vel_cos']} < 0.70"

    sample_pre = pf.sample(z_world)
    chamfer_pre = _symmetric_chamfer_l2(sample_pre, targets_3d)
    chamfer_pre_mean = sum(chamfer_pre) / len(chamfer_pre)
    assert chamfer_pre_mean <= 0.75 * chamfer0_mean, f"Pre-anneal Chamfer drop < 25%: {chamfer0_mean} -> {chamfer_pre_mean}"

    pf.anneal_to_crystal_only_(1.0)
    sample_post = pf.sample(z_world)
    chamfer_post = _symmetric_chamfer_l2(sample_post, targets_3d)
    chamfer_post_mean = sum(chamfer_post) / len(chamfer_post)
    assert chamfer_post_mean <= 0.80 * chamfer0_mean, f"Post-anneal Chamfer drop < 20%: {chamfer0_mean} -> {chamfer_post_mean}"

    chat_geo = assert_zero_watch_ops(
        lambda: eng.synthesize_chat_3d_geometry(prompts[0], apply_golden_slice=True),
        label="chat_3d",
        dev=mps_device,
    )
    assert cosine_similarity_flat(chat_geo[0], sample_post[0]) >= 0.9999

    geo_en = eng.synthesize_chat_3d_geometry("A smooth torus ring.", apply_golden_slice=True)
    geo_pt = eng.synthesize_chat_3d_geometry("Um anel toroide suave.", apply_golden_slice=True)
    assert cosine_similarity_flat(geo_en, geo_pt) >= 0.999


@pytest.mark.mps
@torch.no_grad()
def test_q_t1_sfield_scar_and_scar_mmap_parity_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """Q-T1-03: `.sfield.scar` & `.scar` `ScarMmapFile` `read_block_o1` exact parity & <= N*4+64 ceiling."""
    from scar_codec import ScarCodecE8, ScarMmapFile, serialize_scar_bytes
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.point_scar_flow import ScarFieldPointFlow3D

    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64,
        enable_point_flow_3d=True, point_flow_num_points=128,
        plasticity_vernier_bits=8, plasticity_fast_scar_rank=8,
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    tr = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=8)
    for si in range(3):
        tr.step_batch_(make_structured_utf8_batch(4, 32, step_idx=si, device=mps_device), async_mode=True)
    tr.anneal_to_crystal_only_(batches=[make_structured_utf8_batch(4, 32, step_idx=4, device=mps_device)], decay_alpha=1.0)
    assert eng.point_flow_3d is not None
    eng.point_flow_3d.anneal_to_crystal_only_(1.0)

    probe = make_structured_utf8_batch(2, 32, step_idx=8, device=mps_device)
    live_scores = eng.forward_sequence(probe, record_inversion_trace=False)["scores"]
    z_w = make_harmonic_tensor((2, 64), seed_phase=0.5, device=mps_device)
    live_3d = eng.point_flow_3d.sample(z_w)

    sf_path = tmp_path / "model.sfield.scar"
    pf_path = tmp_path / "pf.sfield.scar"
    e8_scar = tmp_path / "cond_pole.scar"
    eng.save_packed_scar_container(sf_path)
    eng.point_flow_3d.save_packed_scar_container(pf_path)
    eng.point_flow_3d.export_e8_scar("cond_pole_e8", e8_scar)

    mm_eng, ct_eng = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
    mm_pf, ct_pf = ScarFieldPointFlow3D.load_packed_scar_mmap(pf_path, verify_crc=True)
    try:
        mm_mps = mm_eng.to(mps_device).eval()
        mm_scores = mm_mps.forward_sequence(probe, record_inversion_trace=False)["scores"]
        assert cosine_similarity_flat(live_scores, mm_scores) >= 0.999
        mm_3d = mm_pf.to(mps_device).sample(z_w)
        assert cosine_similarity_flat(live_3d, mm_3d) >= 0.9999
        assert_scache_o1_bytes(
            lambda t_len: int(
                mm_mps.forward_sequence(make_structured_utf8_batch(1, t_len, device=mps_device), record_inversion_trace=False)[
                    "state"
                ].total_state_bytes
            ),
            lengths=(64, 192, 512),
        )
    finally:
        ct_eng.close()
        ct_pf.close()

    with ScarMmapFile(e8_scar, verify_crc=True) as mf:
        full = mf.read_full()
        r, c = mf.shape
        blk0 = mf.read_block_o1(0, 0)
        assert np.array_equal(blk0, full[0, : min(64, c)], equal_nan=True)

    arr = make_harmonic_tensor((16, 128), device="cpu").numpy()
    pkg = ScarCodecE8(rank=8, abs_tolerance=1e-4, biorthogonal=True).encode(arr)
    blob = serialize_scar_bytes(pkg)
    assert len(blob) == pkg.serialized_scar_bytes() <= arr.size * 4 + 64


@pytest.mark.mps
@torch.no_grad()
def test_q_t1_telemetry_4plane_strided_async_overhead_and_flush_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T1-04: `TelemetryCollector` strided_async (`132.0 KiB`) < 5% overhead, < 2ms flush, Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    bx = make_structured_utf8_batch(4, 96, step_idx=13, device=mps_device)
    eng = ScarFieldEngine(ScarFieldConfig(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=1)).to(mps_device)
    tr = eng.create_harmonic_native_trainer(heal_every=0)
    tel_off = TelemetryCollector(TelemetryConfig(mode="off", stride=8))
    tel_sa = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=256))
    assert tel_off._ring_scalars is None and tel_off._ring_packed is None

    tr.telemetry = tel_off
    for _ in range(4):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()

    tel_sa._ensure_device_buffers(mps_device)
    assert tel_sa._ring_packed is not None and int(tel_sa._ring_packed.nbytes) == 135168
    tr.telemetry = tel_sa
    for wi in range(max(6, len(tr.e8_updaters))):
        tr.step_count = wi * 8
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    _ = tel_sa.flush_to_host()

    def _timed(tel, sc: int) -> float:
        tr.telemetry = tel
        tr.step_count = sc
        torch.mps.synchronize()
        t0 = time.perf_counter()
        tr.step_batch_(bx, async_mode=True)
        torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    perms = (("off", "nt", "tk"), ("nt", "tk", "off"), ("tk", "off", "nt"), ("tk", "nt", "off"), ("nt", "off", "tk"), ("off", "tk", "nt")) * 3
    off_ms, nt_ms, tk_ms = [], [], []
    for order in perms:
        vals: Dict[str, float] = {}
        for arm in order:
            vals[arm] = _timed(tel_off if arm == "off" else tel_sa, 8 if arm == "tk" else 1)
        off_ms.append(vals["off"])
        nt_ms.append(vals["nt"])
        tk_ms.append(vals["tk"])
    nt_r = statistics.median(nt / max(o, 1e-9) for nt, o in zip(nt_ms, off_ms))
    tk_r = statistics.median(tk / max(o, 1e-9) for tk, o in zip(tk_ms, off_ms))
    overhead = ((7.0 * nt_r + tk_r) / 8.0) - 1.0
    assert overhead < 0.05, f"Telemetry overhead {overhead * 100:.2f}% >= 5.0%"

    warm_ms = []
    for _ in range(5):
        tel_sa.mark_event("flush")
        tr.step_batch_(bx, async_mode=True)
        torch.mps.synchronize()
        _ = tel_sa.snapshot_dict(last_n=1)
        t0 = time.perf_counter()
        p = tel_sa.flush_to_host()
        warm_ms.append((time.perf_counter() - t0) * 1000.0)
        assert p["count"] >= 1
    assert statistics.median(warm_ms) < 2.0

    tr.step_count = 8
    assert profile_watch_ops_dispatch(lambda: tr.step_batch_(bx, async_mode=True), dev=mps_device)[1] == []
    tr.step_count = 9
    assert profile_watch_ops_dispatch(lambda: tr.step_batch_(bx, async_mode=True), dev=mps_device)[1] == []

    tel_snap = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1))
    tr.telemetry = tel_snap
    for _ in range(3):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    snap = tel_snap.snapshot_dict(last_n=3)
    flushed = tel_snap.flush_to_host()
    assert snap["count"] == 3 and flushed["count"] == 3 and snap["steps"] == flushed["steps"]
    assert int(flushed["dropped_overflow"]) == 0
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_q_t1_r4_learning_convergence_bpb_multihop_goldenslice_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """Q-T1-05: Compact R4 learning lifecycle hits `loss_cap`, PT/EN BPB, multi-hop, `GoldenSlice`, parity."""
    from scar_field import ScarFieldEngine, TelemetryCollector, TelemetryConfig
    from scar_field.anti_memorization_eval import audit_step_vs_sequence_parity
    from scar_field.blind_natural_eval import HELDOUT_OPEN_PROSE_EN, HELDOUT_OPEN_PROSE_PT, compute_calibrated_open_bpb
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import format_scarfield_chat_turn
    from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta
    from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_
    from scar_field.tabula_rasa_v10_curriculum import (
        sample_raw_pairs_for_audit,
        sample_tabula_rasa_v10_batch,
        sample_tabula_rasa_v10_pretrain_batch,
    )
    from scripts.run_m_bench_r4_learning_3d_mps import (
        _build_heldout_eval_suite,
        _build_sleep_domain_batches,
        _evaluate_golden_slice_heldout,
        _score_answer_span_batch,
        _score_prompt_choice_preference,
        make_r4_config,
    )

    seed = 20261126
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = make_r4_config("quick")
    cfg.enable_point_flow_3d = False
    eng = ScarFieldEngine(cfg).to(mps_device)

    spec_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=300)
    initialize_tabula_rasa_v10_spectral_(
        eng, [format_scarfield_chat_turn(q, a) for _, q, a in spec_pairs[:200]], seed=20261001
    )
    for p in eng.parameters():
        p.requires_grad_(False)

    suite = _build_heldout_eval_suite(seed)
    base_probe = _score_answer_span_batch(eng, mps_device, suite["train_probe_bx"], suite["train_probe_mx"])
    base_pt = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=mps_device)
    base_en = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=mps_device)
    base_ded = _score_answer_span_batch(eng, mps_device, suite["ded_bx"], suite["ded_mx"])

    trainer = eng.create_harmonic_native_trainer(
        e8_lr=1.6e-2, pole_lr=2.2e-2, scalar_lr=4.0e-3, heal_every=5, vernier_bits=4, fast_scar_rank=0, batch_tiles=4
    )
    scout_fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    trainer.telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8))
    trainer._scout_fleet_ref = scout_fleet

    for _ in range(6):
        bx_c, mx_c = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=16, max_seq_len=192)
        bx_d, mx_d, _ = scout_fleet.select_frontier_batch(eng, bx_c.to(mps_device), 8, candidate_loss_mask=mx_c.to(mps_device), sync_telemetry=False)
        trainer.step_batch_(bx_d, target_loss_mask=mx_d, async_mode=True)

    assert trainer.consolidate_continual_domain_(nullspace_eps=0.05) > 0
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
    cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=8, max_seq_len=192)
    assert trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4) >= 1
    assert trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, 192))["minted_cartridges"] == 4
    trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)

    for st_i in range(10):
        bx_c, mx_c, _, _, ooc_c, meta_c = sample_tabula_rasa_v10_batch(rng, bsz=16, max_seq_len=192)
        meta_d = type(meta_c)(
            prompt_span_mask=meta_c.prompt_span_mask.to(mps_device),
            trigger_indices=meta_c.trigger_indices.to(mps_device),
            concept_ids=meta_c.concept_ids.to(mps_device),
            lang_ids=meta_c.lang_ids.to(mps_device),
        )
        chosen, _ = scout_fleet.select_frontier_indices(
            eng, bx_c.to(mps_device), 8, candidate_loss_mask=mx_c.to(mps_device), sync_telemetry=False, pair_concept_ids=meta_d.concept_ids
        )
        bx_d = bx_c.to(mps_device)[chosen]
        mx_d = mx_c.to(mps_device)[chosen]
        ooc_d = ooc_c.to(mps_device)[chosen] if ooc_c is not None else None
        meta_s = slice_p1_meta(meta_d, chosen)
        if st_i == 2:
            assert_zero_watch_ops(
                lambda: trainer.step_batch_(bx_d, out_of_cone_mask=ooc_d, target_loss_mask=mx_d, p1_meta=meta_s, async_mode=True),
                label="r4_foundation",
                dev=mps_device,
            )
        else:
            trainer.step_batch_(bx_d, out_of_cone_mask=ooc_d, target_loss_mask=mx_d, p1_meta=meta_s, async_mode=True)

    mos_bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=1)
    poles = build_harmonic_unit_frame(4, cfg.d_world, phase_seed=9101)
    for idx_d, name_d in enumerate(("prose", "reasoning", "code", "epistemic")):
        mos_bank.register_specialist(name_d, scar_rank=8, horizon_kappa=-0.10, seed=2026091 + idx_d * 97, init_pole=poles[idx_d])
    eng.mount_mos_domain_bank(mos_bank)
    for p in eng.mos_domain_bank.parameters():
        p.requires_grad_(False)

    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
    fb_x, fb_m, _, _, fb_ooc, fb_meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
    trainer.anneal_to_crystal_only_(
        batches=[{
            "byte_ids": fb_x.to(mps_device),
            "out_of_cone_mask": fb_ooc.to(mps_device) if fb_ooc is not None else None,
            "target_loss_mask": fb_m.to(mps_device),
            "p1_meta": type(fb_meta)(
                prompt_span_mask=fb_meta.prompt_span_mask.to(mps_device),
                trigger_indices=fb_meta.trigger_indices.to(mps_device),
                concept_ids=fb_meta.concept_ids.to(mps_device),
                lang_ids=fb_meta.lang_ids.to(mps_device),
            ),
            "async_mode": True,
        }],
        decay_alpha=1.0,
    )
    sf_path = tmp_path / "r4_q_t1.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    mm_eng, ct_mm = ScarFieldEngine.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        mm_mps = mm_eng.to(mps_device).eval()
        post_probe = _score_answer_span_batch(mm_mps, mps_device, suite["train_probe_bx"], suite["train_probe_mx"])
        post_pt = compute_calibrated_open_bpb(mm_mps, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=mps_device)
        post_en = compute_calibrated_open_bpb(mm_mps, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=mps_device)
        post_ded = _score_answer_span_batch(mm_mps, mps_device, suite["ded_bx"], suite["ded_mx"])
        post_pref = _score_prompt_choice_preference(mm_mps, mps_device, suite["ded_tasks"][:8])
        golden = _evaluate_golden_slice_heldout(mm_mps, mps_device, suite["quads_held_t"])

        assert post_probe["loss_cap"] <= 0.65 * base_probe["loss_cap"]
        assert (base_pt["bpb_strict_1e3"] - post_pt["bpb_strict_1e3"]) >= 4.0
        assert (base_en["bpb_strict_1e3"] - post_en["bpb_strict_1e3"]) >= 4.0
        assert post_pt["top1_byte_acc"] >= 4.0 * base_pt["top1_byte_acc"] and post_pt["top1_byte_acc"] >= 0.06
        assert (base_pt["out_of_cap_miss_rate"] - post_pt["out_of_cap_miss_rate"]) >= 0.25
        assert (base_ded["loss_cap"] - post_ded["loss_cap"]) >= 0.30
        assert (base_ded["bpb_strict_1e3"] - post_ded["bpb_strict_1e3"]) >= 2.0
        assert post_pref["preferred_frac"] > 0.50
        assert golden["p_perp_lang_cos"] >= 0.90 and golden["p_perp_lang_cos"] > golden["raw_s_world_cos"]
        parity = audit_step_vs_sequence_parity(mm_eng.to("cpu").eval(), device=torch.device("cpu"))
        assert parity["bytes_128_plus_cosine"] >= 0.999
    finally:
        ct_mm.close()


@pytest.mark.mps
@torch.no_grad()
def test_q_t1_codec_c99_numpy_pytorch_mps_twin_parity(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T1-06: Exact 0-ULP C99 == NumPy == PyTorch codec parity & MPS E8/Chunkwise WY twin parity."""
    from scar_codec import NumPyVQ4ScarCodec, PhysicalVQ4ScarCodec, ScarCodecE8, ScarCodecND
    from scar_native.chunkwise_wy import chunkwise_wy_widrow_hoff_forward, sequential_widrow_hoff_reference

    arr = (make_harmonic_tensor((64, 192), seed_phase=0.61, device="cpu", unit_norm=False) * 10.0).numpy()
    for np_cls in (NumPyVQ4ScarCodec, ScarCodecE8):
        c_inst = np_cls(rank=8, abs_tolerance=1e-45, biorthogonal=True)
        pk = c_inst.encode(arr)
        d_c99 = np_cls.decode_full(pk, use_c_accel=True)
        d_np = np_cls.decode_full(pk, use_c_accel=False)
        assert np.array_equal(d_c99, arr, equal_nan=True)
        assert np.array_equal(d_np, arr, equal_nan=True)

    pk_pt = PhysicalVQ4ScarCodec(rank=8, abs_tolerance=1e-45).encode(torch.from_numpy(arr))
    assert np.array_equal(PhysicalVQ4ScarCodec.decode_full(pk_pt).numpy(), arr, equal_nan=True)

    cube = (make_harmonic_tensor((8, 8, 64), seed_phase=0.73, device="cpu", unit_norm=False) * 5.0).numpy()
    pk_nd = ScarCodecND(spectral_rank=4, spatial_scar_rank=8, abs_tolerance=1e-45, biorthogonal=True).encode(cube)
    full_nd = ScarCodecND.decode_full(pk_nd)
    assert np.array_equal(full_nd, cube, equal_nan=True)
    assert np.array_equal(ScarCodecND.decode_voxel_strip_o1(pk_nd, v_chan=3, spatial_block_idx=1), full_nd[3, 1, :])

    k_u = make_harmonic_tensor((2, 2, 64, 32), seed_phase=0.11, device=mps_device)
    v_t = make_harmonic_tensor((2, 2, 64, 32), seed_phase=0.22, device=mps_device)
    q_u = make_harmonic_tensor((2, 2, 64, 32), seed_phase=0.33, device=mps_device)
    eta = torch.tensor([0.5, 0.7], device=mps_device)
    lam = torch.tensor([0.1, 0.15], device=mps_device)
    g_g = torch.full((2, 2, 64), 0.9, device=mps_device)
    r_wy, _, _ = chunkwise_wy_widrow_hoff_forward(k_u, v_t, q_u, eta, lam, g_g, chunk_size=32)
    r_ref, _, _ = sequential_widrow_hoff_reference(k_u.cpu(), v_t.cpu(), q_u.cpu(), eta.cpu(), lam.cpu(), g_g.cpu())
    assert cosine_similarity_flat(r_wy, r_ref) >= 0.9999

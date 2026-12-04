"""Tier 2: Boundary Value Analysis, IEEE-754 Extremes & Degenerate Edge Cases (37 tests)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import struct
import zlib
from typing import Any, List

import numpy as np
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

pytestmark = pytest.mark.tier2


def _build_mos_bank_mps(
    dev: torch.device,
    *,
    d_dim: int = 64,
    top_k: int = 2,
    num_specialists: int = 4,
    scar_rank: int = 4,
    horizon_kappa: float = 0.15,
    gamma_val: float = 0.35,
    poles: torch.Tensor | None = None,
):
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank

    bank = MoSGeodesicDomainBank(d_dim, d_dim, d_dim, top_k=top_k).to(dev)
    if num_specialists == 0:
        return bank
    if poles is None:
        poles = build_harmonic_unit_frame(num_specialists, d_dim, phase_seed=9101, device=dev)
    for i in range(num_specialists):
        sp = bank.register_specialist(
            domain_name=f"dom_{i}",
            scar_rank=scar_rank,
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
# Feature B1 — Tier 2 IEEE-754 Extremes, FTZ Subnormals & Boundaries (6 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b1_t2_mps_ftz_subnormal_1e40_2e_norm_preservation(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T2-01: Subnormal `1e-40` survives Metal FTZ via `2^E` bit-level scaling."""
    from scar_field.e8_lattice import project_rows_to_unit_sphere, svd_reduced_safe

    signs_cpu = torch.where((torch.arange(64) % 2) == 0, 1.0, -1.0)
    x_sub = (signs_cpu.unsqueeze(0).expand(32, 64) * 1e-40).to(mps_device).contiguous()
    x_mix = x_sub.clone()
    x_mix[1] = (signs_cpu * 1e35).to(mps_device)

    out_sub = assert_zero_watch_ops(lambda: project_rows_to_unit_sphere(x_sub), label="ftz_1e40", dev=mps_device)
    out_mix = assert_zero_watch_ops(lambda: project_rows_to_unit_sphere(x_mix), label="ftz_mix", dev=mps_device)
    for out in (out_sub, out_mix):
        assert bool(torch.isfinite(out).all())
        assert float((out.norm(dim=-1) - 1.0).abs().max()) < 1e-5
    ref_dir = project_rows_to_unit_sphere(x_sub.cpu().double()).float()
    assert cosine_similarity_flat(out_sub, ref_dir) >= 0.99999

    u_s, s_s, vh_s = assert_zero_watch_ops(lambda: svd_reduced_safe(x_sub[:16, :16]), label="svd_1e40", dev=mps_device)
    assert all(bool(torch.isfinite(t).all()) for t in (u_s, s_s, vh_s))


@pytest.mark.mps
@torch.no_grad()
def test_b1_t2_ieee754_giant_overflow_1e20_1e35_flt_max_stability(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T2-02: `1e20`, `1e35`, and `±FLT_MAX` remain finite & normalized across B1 primitives."""
    from scar_field.cayley_geodesic import cayley_woodbury_step
    from scar_field.e8_lattice import project_rows_to_unit_sphere, riemannian_exp_retract_2d, solve_safe

    flt_max = float(torch.finfo(torch.float32).max)
    base = make_harmonic_tensor((16, 128), seed_phase=0.13, device=mps_device)
    x = base.clone()
    x[:4] *= 1e20
    x[4:8] *= 1e35
    x[8:12] = torch.where(base[8:12] >= 0.0, flt_max, -flt_max)

    u_x = assert_zero_watch_ops(lambda: project_rows_to_unit_sphere(x), label="giant_sphere", dev=mps_device)
    assert bool(torch.isfinite(u_x).all()) and float((u_x.norm(dim=-1) - 1.0).abs().max()) <= 1e-5

    w0 = make_harmonic_tensor((16, 128), seed_phase=0.27, device=mps_device)
    d_big = make_harmonic_tensor((16, 128), seed_phase=0.41, device=mps_device) * 1e35
    w_exp = assert_zero_watch_ops(lambda: riemannian_exp_retract_2d(w0, d_big), label="giant_exp", dev=mps_device)
    assert bool(torch.isfinite(w_exp).all()) and float((w_exp.norm(dim=-1) - 1.0).abs().max()) <= 1e-5

    u_cw = make_harmonic_tensor((16, 128, 4), seed_phase=0.55, device=mps_device, unit_norm=False) * 1e20
    v_cw = make_harmonic_tensor((16, 128, 4), seed_phase=0.69, device=mps_device, unit_norm=False) * 1e20
    y_cw = assert_zero_watch_ops(lambda: cayley_woodbury_step(w0, u_cw, v_cw, 0.05), label="giant_cw", dev=mps_device)
    assert bool(torch.isfinite(y_cw).all()) and float((y_cw.norm(dim=-1) - 1.0).abs().max()) <= 1e-5

    s_big = torch.eye(16, device=mps_device, dtype=torch.float32) * 1e20
    rhs = make_harmonic_tensor((16, 16), seed_phase=0.81, device=mps_device, unit_norm=False) * 1e20
    sol = assert_zero_watch_ops(lambda: solve_safe(s_big, rhs), label="giant_solve", dev=mps_device)
    assert bool(torch.isfinite(sol).all())


@pytest.mark.mps
@torch.no_grad()
def test_b1_t2_signed_zeros_and_all_zero_rows_graceful_vacuum(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T2-03: `+0.0`, `-0.0`, zero deltas, and `dt=0.0` behave gracefully without sibling leakage."""
    from scar_field.cayley_geodesic import cayley_woodbury_step
    from scar_field.e8_lattice import project_rows_to_unit_sphere, riemannian_exp_retract_2d

    x = make_harmonic_tensor((8, 128), seed_phase=0.19, device=mps_device)
    x_in = x.clone()
    x_in[0].zero_()
    x_in[1] = -0.0 * torch.ones(128, device=mps_device)

    out = assert_zero_watch_ops(lambda: project_rows_to_unit_sphere(x_in), label="signed_zero_sphere", dev=mps_device)
    assert bool(torch.isfinite(out).all())
    assert float((out[2:] - x[2:]).abs().max()) <= 1e-6

    w_id = assert_zero_watch_ops(
        lambda: riemannian_exp_retract_2d(x, torch.zeros_like(x)), label="zero_delta_exp", dev=mps_device
    )
    assert float((w_id - x).abs().max()) <= 1e-6

    u_z = torch.zeros((8, 128, 4), device=mps_device)
    v_z = torch.zeros((8, 128, 4), device=mps_device)
    y_id = assert_zero_watch_ops(lambda: cayley_woodbury_step(x, u_z, v_z, 0.0), label="dt0_cw", dev=mps_device)
    assert float((y_id - x).abs().max()) <= 1e-7


@pytest.mark.mps
@torch.no_grad()
def test_b1_t2_nan_and_rank_deficient_ill_conditioned_matrices(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T2-04: Rank-deficient SVD/solve and localized NaN probes stay finite & Zero-Sync."""
    from scar_field.e8_lattice import project_rows_to_unit_sphere, solve_safe, svd_reduced_safe

    col = make_harmonic_tensor((64, 1), seed_phase=0.44, device=mps_device, unit_norm=False)
    a_rank1 = col.expand(64, 16).clone()
    u_r, s_r, vh_r = assert_zero_watch_ops(lambda: svd_reduced_safe(a_rank1), label="rank1_svd", dev=mps_device)
    assert all(bool(torch.isfinite(t).all()) for t in (u_r, s_r, vh_r))

    q, _ = torch.linalg.qr(make_harmonic_tensor((64, 64), seed_phase=0.51, device="cpu", unit_norm=False))
    s_ill = (q @ torch.diag(torch.exp(torch.linspace(0.0, math.log(1e6), 64, dtype=torch.float32))) @ q.T).to(mps_device)
    rhs = make_harmonic_tensor((64, 8), seed_phase=0.61, device=mps_device, unit_norm=False)
    sol = assert_zero_watch_ops(lambda: solve_safe(s_ill, rhs), label="ill_cond_solve", dev=mps_device)
    assert bool(torch.isfinite(sol).all())

    x_nan = make_harmonic_tensor((8, 64), seed_phase=0.73, device=mps_device)
    x_clean = x_nan[1:].clone()
    x_nan[0, 3] = float("nan")
    out_nan = assert_zero_watch_ops(lambda: project_rows_to_unit_sphere(x_nan), label="nan_probe_sphere", dev=mps_device)
    assert bool(torch.isfinite(out_nan[1:]).all())
    assert float((out_nan[1:] - x_clean).abs().max()) <= 1e-6


@pytest.mark.mps
@torch.no_grad()
def test_b1_t2_m1_shape_boundaries_odd_dims_t1_and_batch1(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T2-05: Unaligned/odd dimensions (`cols=1,3,17,63,65`, `m=1,3,31,64`, `T=1,bsz=1`) Zero-Sync."""
    from scar_field.e8_lattice import solve_safe, svd_reduced_safe

    for cols in (1, 3, 17, 63, 65):
        a = make_harmonic_tensor((72, cols), seed_phase=0.2 + cols * 0.01, device=mps_device, unit_norm=False)
        u_m, s_m, vh_m = assert_zero_watch_ops(lambda: svd_reduced_safe(a), label=f"svd_c{cols}", dev=mps_device)
        assert u_m.shape == (72, cols) and s_m.shape == (cols,) and vh_m.shape == (cols, cols)
        assert bool(torch.isfinite(u_m).all()) and bool(torch.isfinite(s_m).all())

    for m in (1, 3, 31, 64):
        b = make_harmonic_tensor((m + 8, m), seed_phase=0.3 + m * 0.01, device=mps_device, unit_norm=False)
        spd = b.T @ b + 0.1 * torch.eye(m, device=mps_device)
        rhs = make_harmonic_tensor((m, 4), seed_phase=0.7, device=mps_device, unit_norm=False)
        x_m = assert_zero_watch_ops(lambda: solve_safe(spd, rhs), label=f"solve_m{m}", dev=mps_device)
        assert x_m.shape == (m, 4) and bool(torch.isfinite(x_m).all())

    _, _, trainer = make_t1d_config_and_trainer(device=mps_device, vernier_bits=4, fast_scar_rank=0, cycles=1, d_dim=64)
    for bsz, seq_len in ((1, 1), (1, 256)):
        bx = make_structured_utf8_batch(bsz, seq_len, step_idx=seq_len, device=mps_device)
        _, hits = profile_watch_ops_dispatch(lambda: trainer.step_batch_(bx, async_mode=True), dev=mps_device)
        assert hits == [], f"T={seq_len}, bsz={bsz} WATCH_OPS: {hits}"


@pytest.mark.mps
@torch.no_grad()
def test_b1_t2_long_horizon_driver_memory_bounded_under_3_5gib(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B1-T2-06: 20 consecutive `T1_D` steps at `T=256, bsz=16` stay `<= 3.5 GiB` & `delta_bytes == 0`."""
    _, eng, trainer = make_t1d_config_and_trainer(device=mps_device, vernier_bits=8, fast_scar_rank=16, cycles=3, d_dim=128)
    for si in range(20):
        bx = make_structured_utf8_batch(16, 256, step_idx=si, device=mps_device)
        trainer.step_batch_(bx, async_mode=True)
        if (si + 1) % 4 == 0:
            assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)

    assert_scache_o1_bytes(
        lambda t_len: int(
            eng.forward_sequence(make_structured_utf8_batch(1, t_len, device=mps_device), record_inversion_trace=False)[
                "state"
            ].total_state_bytes
        ),
        lengths=(1, 64, 256),
    )
    assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


# ===========================================================================
# Feature B2 — Tier 2 Boundary & Adversarial Edge Cases (6 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b2_b_collinear_and_identical_specialist_poles_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T2-01: Identical & antipodal specialist poles (`det(J_2x2) == 0`) invert cleanly Zero-Sync."""
    p0 = make_harmonic_tensor((64,), seed_phase=0.25, device=mps_device)
    poles = torch.stack((p0, p0.clone(), -p0.clone()), dim=0)
    for top_k in (1, 2):
        bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=top_k, num_specialists=3, poles=poles, horizon_kappa=0.15, gamma_val=0.55)
        hf_in = make_harmonic_tensor((8, 16, 64), seed_phase=0.31, device=mps_device)
        hw_in = p0.view(1, 1, 64).expand(8, 16, 64).clone()
        bc_in = make_harmonic_tensor((8, 16, 64), seed_phase=0.47, device=mps_device)
        hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)
        hf_rec, hw_rec = assert_zero_watch_ops(lambda: bank.invert_bank(hf_out, hw_out, bc_in), label=f"collinear_k{top_k}", dev=mps_device)
        assert bool(torch.isfinite(hf_rec).all()) and bool(torch.isfinite(hw_rec).all())
        hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
        assert cosine_similarity_flat(hf_chk, hf_out) >= 0.9999
        assert float((hf_chk - hf_out).abs().amax()) < 2e-5
        assert float((hw_chk - hw_out).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_b2_b_zero_and_sparse_gates_out_of_horizon_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T2-02: Rows outside all horizons (`g == 0`) remain identity; sparse active rows invert exactly."""
    from scar_field.e8_lattice import build_harmonic_unit_frame

    poles = build_harmonic_unit_frame(4, 64, phase_seed=404, device=mps_device)
    bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=4, poles=poles, horizon_kappa=0.85, gamma_val=0.45)

    # Half rows strictly outside horizon (`-poles[0]` has cos <= -0.15 < 0.85), half matching `poles[0]`
    hw_in = torch.zeros((16, 64), device=mps_device)
    hw_in[:8] = -poles[0].unsqueeze(0).expand(8, 64)
    hw_in[8:] = poles[0].unsqueeze(0).expand(8, 64)
    hf_in = make_harmonic_tensor((16, 64), seed_phase=0.18, device=mps_device)
    bc_in = make_harmonic_tensor((16, 64), seed_phase=0.29, device=mps_device)

    hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)
    hf_rec, hw_rec = assert_zero_watch_ops(lambda: bank.invert_bank(hf_out, hw_out, bc_in), label="sparse_gate_inv", dev=mps_device)
    assert float((hf_rec[:8] - hf_out[:8]).abs().max()) < 1e-6
    assert float((hw_rec[:8] - hw_out[:8]).abs().max()) < 1e-6
    hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
    assert float((hf_chk - hf_out).abs().amax()) < 2e-5
    assert float((hw_chk - hw_out).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_b2_b_strong_coupling_gam_2_5_and_attach_shock_gam_0_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T2-03: `gam=0.0` exact identity & `gam=2.5` non-contractive Picard regime invert cleanly."""
    bank0 = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=4, horizon_kappa=0.15, gamma_val=0.0)
    hf_in = make_harmonic_tensor((4, 32, 64), seed_phase=0.21, device=mps_device)
    hw_in = make_harmonic_tensor((4, 32, 64), seed_phase=0.42, device=mps_device)
    bc_in = make_harmonic_tensor((4, 32, 64), seed_phase=0.63, device=mps_device)
    hf_o0, hw_o0 = bank0.forward(hf_in, hw_in, bc_in)
    assert float((hf_o0 - hf_in).abs().max()) <= 1e-6
    hf_r0, hw_r0 = assert_zero_watch_ops(lambda: bank0.invert_bank(hf_o0, hw_o0, bc_in), label="gam0", dev=mps_device)
    assert float((hf_r0 - hf_in).abs().max()) <= 1e-6 and float((hw_r0 - hw_in).abs().max()) <= 1e-6

    for m_cnt in (4, 6):
        for tk in (1, 2):
            bank_s = _build_mos_bank_mps(mps_device, d_dim=64, top_k=tk, num_specialists=m_cnt, horizon_kappa=0.15, gamma_val=2.5)
            hf_os, hw_os = bank_s.forward(hf_in, hw_in, bc_in)
            hf_rs, hw_rs = assert_zero_watch_ops(
                lambda: bank_s.invert_bank(hf_os, hw_os, bc_in), label=f"gam25_m{m_cnt}_k{tk}", dev=mps_device
            )
            hf_chk, hw_chk = bank_s.forward(hf_rs, hw_rs, bc_in)
            assert cosine_similarity_flat(hf_chk, hf_os) >= 0.9999
            assert cosine_similarity_flat(hw_chk, hw_os) >= 0.9999
            assert float((hf_chk - hf_os).abs().amax()) < 2e-5
            assert float((hw_chk - hw_os).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_b2_b_knife_edge_topk_tie_ridge_and_degenerate_determinant_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T2-04: Knife-edge `topk` tie (`g_1 - g_2 < 5e-6`) and near-horizon boundary invert accurately."""
    from scar_field.e8_lattice import build_harmonic_unit_frame, project_rows_to_unit_sphere

    poles = build_harmonic_unit_frame(4, 64, phase_seed=509, device=mps_device)
    # Equidistant bisector across poles[0], poles[1], poles[2] with tiny perturbation
    bisector = project_rows_to_unit_sphere((poles[0] + poles[1] + poles[2]).unsqueeze(0)).squeeze(0)
    hw_in = bisector.unsqueeze(0).expand(32, 64).clone()
    hw_in[1::2] = project_rows_to_unit_sphere(hw_in[1::2] + 1e-6 * poles[2].unsqueeze(0))

    bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=4, poles=poles, horizon_kappa=0.15, gamma_val=0.65)
    hf_in = make_harmonic_tensor((32, 64), seed_phase=0.33, device=mps_device)
    bc_in = make_harmonic_tensor((32, 64), seed_phase=0.51, device=mps_device)

    hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)
    hf_rec, hw_rec = assert_zero_watch_ops(lambda: bank.invert_bank(hf_out, hw_out, bc_in), label="knife_edge", dev=mps_device)
    assert bool(torch.isfinite(hf_rec).all()) and bool(torch.isfinite(hw_rec).all())
    hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
    assert cosine_similarity_flat(hf_chk, hf_out) >= 0.9999
    assert float((hf_chk - hf_out).abs().amax()) < 2e-5
    assert float((hw_chk - hw_out).abs().amax()) < 2e-5


@pytest.mark.mps
@torch.no_grad()
def test_b2_b_degenerate_shapes_and_routing_states_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T2-05: `n_rows=0, 1, 4097`, `top_k > M`, `enabled=False`, `M=0`, `pinned=[]` all Zero-Sync."""
    bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=8, num_specialists=2, horizon_kappa=0.15, gamma_val=0.40)

    for n_rows in (0, 1, 4097):
        hf = make_harmonic_tensor((n_rows, 64), seed_phase=0.17, device=mps_device)
        hw = make_harmonic_tensor((n_rows, 64), seed_phase=0.29, device=mps_device)
        bc = make_harmonic_tensor((n_rows, 64), seed_phase=0.41, device=mps_device)
        hf_out, hw_out = bank.forward(hf, hw, bc)
        hf_rec, hw_rec = assert_zero_watch_ops(lambda: bank.invert_bank(hf_out, hw_out, bc), label=f"n_{n_rows}", dev=mps_device)
        assert hf_rec.shape == (n_rows, 64) and hw_rec.shape == (n_rows, 64)
        if n_rows > 0:
            hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc)
            assert float((hf_chk - hf_out).abs().amax()) < 2e-5
            assert float((hw_chk - hw_out).abs().amax()) < 2e-5

    hf_s = make_harmonic_tensor((8, 64), seed_phase=0.5, device=mps_device)
    hw_s = make_harmonic_tensor((8, 64), seed_phase=0.6, device=mps_device)
    bc_s = make_harmonic_tensor((8, 64), seed_phase=0.7, device=mps_device)

    bank.enabled = False
    r_dis_f, r_dis_w = assert_zero_watch_ops(lambda: bank.invert_bank(hf_s, hw_s, bc_s), label="disabled", dev=mps_device)
    assert float((r_dis_f - hf_s).abs().max()) == 0.0 and float((r_dis_w - hw_s).abs().max()) == 0.0
    bank.enabled = True

    bank.set_pinned_domains([])
    r_pin_f, r_pin_w = assert_zero_watch_ops(lambda: bank.invert_bank(hf_s, hw_s, bc_s), label="pinned_empty", dev=mps_device)
    assert float((r_pin_f - hf_s).abs().max()) == 0.0 and float((r_pin_w - hw_s).abs().max()) == 0.0

    empty_bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=0)
    r_emp_f, r_emp_w = assert_zero_watch_ops(lambda: empty_bank.invert_bank(hf_s, hw_s, bc_s), label="empty_bank", dev=mps_device)
    assert float((r_emp_f - hf_s).abs().max()) == 0.0 and float((r_emp_w - hw_s).abs().max()) == 0.0


@pytest.mark.mps
@torch.no_grad()
def test_b2_b_repeated_bsz16_t192_topk2_driver_memory_bounded_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B2-T2-06: 5 consecutive `bsz=16, T=192, top_k=2, M=6, gam=2.5` calls stay `<= 3.5 GiB` & Zero-Sync."""
    bank = _build_mos_bank_mps(mps_device, d_dim=64, top_k=2, num_specialists=6, horizon_kappa=0.15, gamma_val=2.5)
    for it in range(5):
        hf = make_harmonic_tensor((16, 192, 64), seed_phase=0.1 + it * 0.2, device=mps_device)
        hw = make_harmonic_tensor((16, 192, 64), seed_phase=0.3 + it * 0.2, device=mps_device)
        bc = make_harmonic_tensor((16, 192, 64), seed_phase=0.5 + it * 0.2, device=mps_device)
        hf_out, hw_out = bank.forward(hf, hw, bc)
        _, hits = profile_watch_ops_dispatch(lambda: bank.invert_bank(hf_out, hw_out, bc), dev=mps_device)
        assert hits == [], f"iter={it} WATCH_OPS: {hits}"
        assert_driver_memory_bounded(mps_device, MAX_DRIVER_BYTES)


# ===========================================================================
# Feature B3 — Tier 2 IEEE-754 Extremes, Vernier & Bitpack Boundaries (5 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b3_t2_subnormal_1e40_and_1e35_activation_scale_invariance(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T2-01: Subnormal `1e-40` through `1e35` activations preserve direction in fused E8 & UVV."""
    from scar_field.e8_lattice import E8SphericalLinear, build_canonical_e8_lut256, rademacher_signs_det
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    layer = E8SphericalLinear(128, 128, scar_rank=16).to(mps_device)
    packed = layer.freeze_to_packed()
    lut_m = build_canonical_e8_lut256(device=mps_device)
    signs_m = rademacher_signs_det(128, device=mps_device)
    uvv = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=8, fast_scar_rank=16)
    assert uvv is not None

    u = make_harmonic_tensor((16, 128), seed_phase=0.27, device=mps_device)
    u_cpu = u.detach().cpu()
    y_unit_pk = assert_zero_watch_ops(lambda: packed.forward(u, lut_m, signs_m), label="pk_unit", dev=mps_device)
    y_unit_uvv = assert_zero_watch_ops(lambda: layer(u), label="uvv_unit", dev=mps_device)

    for scale in (1e-40, 1e-20, 1e20, 1e35):
        xs = (u_cpu * scale).to(mps_device) if scale < 1e-37 else (u * scale)
        yp = assert_zero_watch_ops(lambda: packed.forward(xs, lut_m, signs_m), label=f"pk_{scale}", dev=mps_device)
        yu = assert_zero_watch_ops(lambda: layer(xs), label=f"uvv_{scale}", dev=mps_device)
        assert bool(torch.isfinite(yp).all()) and bool(torch.isfinite(yu).all())
        assert cosine_similarity_flat(yp, y_unit_pk) >= 0.99999
        assert cosine_similarity_flat(yu, y_unit_uvv) >= 0.99999


@pytest.mark.mps
@torch.no_grad()
def test_b3_t2_signed_zeros_and_flt_max_input_saturation_free(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T2-02: `-0.0` / `+0.0` vacuum rows produce `0.0` without leakage; `±FLT_MAX` stays finite."""
    from scar_field.e8_lattice import E8SphericalLinear, build_canonical_e8_lut256, rademacher_signs_det
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    layer = E8SphericalLinear(128, 128, scar_rank=8).to(mps_device)
    packed = layer.freeze_to_packed()
    lut_m = build_canonical_e8_lut256(device=mps_device)
    signs_m = rademacher_signs_det(128, device=mps_device)
    _ = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=4, fast_scar_rank=8)

    flt_max = float(torch.finfo(torch.float32).max)
    x = make_harmonic_tensor((8, 128), seed_phase=0.45, device=mps_device)
    x[0].zero_()
    x[1] = -0.0 * torch.ones(128, device=mps_device)
    x[2] = torch.where(x[2] >= 0.0, flt_max, -flt_max)

    y_pk = assert_zero_watch_ops(lambda: packed.forward(x, lut_m, signs_m), label="pk_ext", dev=mps_device)
    assert float(y_pk[:2].abs().max()) == 0.0
    assert bool(torch.isfinite(y_pk).all())

    def _bwd_fn():
        layer.begin_deferred_grad_pass()
        _, x_rot, xa, ys = layer.forward_cached_for_analytic_bwd(x)
        return layer.accumulate_analytic_bwd(make_harmonic_tensor((8, 128), seed_phase=0.8, device=mps_device), x.float(), x_rot, xa, ys)

    gx = assert_zero_watch_ops(_bwd_fn, label="uvv_ext_bwd", dev=mps_device)
    assert bool(torch.isfinite(gx).all())


@pytest.mark.mps
@torch.no_grad()
def test_b3_t2_vernier_bits_0_4_8_and_fast_scar_rank_0_16_boundaries(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T2-03: `(vernier_bits, fast_scar_rank)` matrix with non-tile-multiple `O=136` matches CPU."""
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

    x_cpu = make_harmonic_tensor((8, 128), seed_phase=0.22, device="cpu")
    gy_cpu = make_harmonic_tensor((8, 136), seed_phase=0.39, device="cpu")
    x_mps = x_cpu.to(mps_device)
    gy_mps = gy_cpu.to(mps_device)

    # `vernier_bits=0` boundary: crystal-only `E8SphericalLinear` + `PackedE8TernaryMatrix` path (`scar_rank=0`)
    l0_c = E8SphericalLinear(128, 136, scar_rank=0).to("cpu")
    l0_m = E8SphericalLinear(128, 136, scar_rank=0).to(mps_device)
    l0_m.load_state_dict(l0_c.state_dict())
    l0_c.begin_deferred_grad_pass()
    y0c, x0rc, x0ac, y0sc = l0_c.forward_cached_for_analytic_bwd(x_cpu)
    gx0c = l0_c.accumulate_analytic_bwd(gy_cpu, x_cpu.float(), x0rc, x0ac, y0sc)
    pk0_m = l0_m.freeze_to_packed()

    def _mps_v0():
        l0_m.begin_deferred_grad_pass()
        y0m, x0rm, x0am, y0sm = l0_m.forward_cached_for_analytic_bwd(x_mps)
        gx0m = l0_m.accumulate_analytic_bwd(gy_mps, x_mps.float(), x0rm, x0am, y0sm)
        return y0m, gx0m

    p0 = profile_dispatch_ops(_mps_v0, track_fp32_numel=136 * 128, dev=mps_device)
    assert p0.watch_hits == [] and p0.large_fp32_allocs == []
    y0m, gx0m = p0.result
    assert cosine_similarity_flat(y0m, y0c) >= 0.99999 and float((y0m.cpu() - y0c).abs().max()) <= 1e-4
    assert cosine_similarity_flat(gx0m, gx0c) >= 0.99999 and float((gx0m.cpu() - gx0c).abs().max()) <= 1e-4
    assert pk0_m.scar_rank == 0

    for v_bits, f_rk in ((4, 0), (8, 16), (8, 1)):
        for f_mode in ("hard_zero", "progressive_decay"):
            l_c = E8SphericalLinear(128, 136, scar_rank=8).to("cpu")
            l_m = E8SphericalLinear(128, 136, scar_rank=8).to(mps_device)
            l_m.load_state_dict(l_c.state_dict())
            UnifiedVoronoiVernierE8Updater(l_c, vernier_bits=v_bits, fast_scar_rank=f_rk, tile_rows=64, batch_tiles=4, flush_mode=f_mode)
            UnifiedVoronoiVernierE8Updater(l_m, vernier_bits=v_bits, fast_scar_rank=f_rk, tile_rows=64, batch_tiles=4, flush_mode=f_mode)

            l_c.begin_deferred_grad_pass()
            yc, xrc, xac, ysc = l_c.forward_cached_for_analytic_bwd(x_cpu)
            gxc = l_c.accumulate_analytic_bwd(gy_cpu, x_cpu.float(), xrc, xac, ysc)

            def _mps_call():
                l_m.begin_deferred_grad_pass()
                ym, xrm, xam, ysm = l_m.forward_cached_for_analytic_bwd(x_mps)
                gxm = l_m.accumulate_analytic_bwd(gy_mps, x_mps.float(), xrm, xam, ysm)
                return ym, gxm

            prof = profile_dispatch_ops(_mps_call, track_fp32_numel=136 * 128, dev=mps_device)
            assert prof.watch_hits == [] and prof.large_fp32_allocs == []
            ym, gxm = prof.result
            assert cosine_similarity_flat(ym, yc) >= 0.99999 and float((ym.cpu() - yc).abs().max()) <= 1e-4
            assert cosine_similarity_flat(gxm, gxc) >= 0.99999 and float((gxm.cpu() - gxc).abs().max()) <= 1e-4


@pytest.mark.mps
@torch.no_grad()
def test_b3_t2_all_vacuum_0x00_and_all_zero_ternary_scars(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B3-T2-04: All-vacuum `0x00` yields exact `0.0`; zero ternary scars match NumPy crystal GEMM."""
    from scar_codec import build_canonical_e8_lut256_np, e8_spherical_ternary_gemm_np
    from scar_field.e8_lattice import PackedE8TernaryMatrix, build_canonical_e8_lut256, rademacher_signs_det

    lut_m = build_canonical_e8_lut256(device=mps_device)
    signs_m = rademacher_signs_det(128, device=mps_device)
    x_m = make_harmonic_tensor((8, 128), seed_phase=0.51, device=mps_device)

    vac = PackedE8TernaryMatrix(
        out_features=64,
        in_features=128,
        scar_rank=0,
        codes_u8=torch.zeros((64, 16), dtype=torch.uint8, device=mps_device),
        a_tern_packed=torch.empty((0, 32), dtype=torch.uint8, device=mps_device),
        b_tern_packed=torch.empty((64, 0), dtype=torch.uint8, device=mps_device),
        tau_base=1.0,
        gamma_scar=0.0,
    )
    y_vac = assert_zero_watch_ops(lambda: vac.forward(x_m, lut_m, signs_m), label="all_vac", dev=mps_device)
    assert float(y_vac.abs().max()) == 0.0

    codes = torch.zeros((64, 16), dtype=torch.uint8, device=mps_device)
    codes[0, 0] = 17
    cryst = PackedE8TernaryMatrix(
        out_features=64,
        in_features=128,
        scar_rank=8,
        codes_u8=codes,
        a_tern_packed=torch.full((8, 32), 0x55, dtype=torch.uint8, device=mps_device),  # all 0 ternary (01_01_01_01)
        b_tern_packed=torch.full((64, 2), 0x55, dtype=torch.uint8, device=mps_device),
        tau_base=1.25,
        gamma_scar=0.0,
    )
    y_c = assert_zero_watch_ops(lambda: cryst.forward(x_m, lut_m, signs_m), label="zero_tern", dev=mps_device)
    y_np = e8_spherical_ternary_gemm_np(
        x_m.cpu().numpy(),
        codes.cpu().numpy(),
        build_canonical_e8_lut256_np(),
        cryst.a_tern_packed.cpu().numpy(),
        cryst.b_tern_packed.cpu().numpy(),
        8,
        1.25,
        0.0,
        use_c_accel=False,
    )
    assert float((y_c.cpu() - torch.from_numpy(y_np)).abs().max()) <= 1e-5


@pytest.mark.mps
@torch.no_grad()
def test_b3_t2_block64_remainder_padding_and_corrupt_sfield_scar_crc(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """B3-T2-05: Minimum `bsz=1, I=64, O=8` fused GEMM parity & corrupt `.sfield.scar` CRC rejection."""
    from scar_codec import build_canonical_e8_lut256_np, e8_spherical_ternary_gemm_np
    from scar_field.e8_lattice import E8SphericalLinear, build_canonical_e8_lut256, rademacher_signs_det
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    layer = E8SphericalLinear(64, 8, scar_rank=4).to(mps_device)
    pk_m = layer.freeze_to_packed()
    pk_c = layer.to("cpu").freeze_to_packed()
    x_c = make_harmonic_tensor((1, 64), seed_phase=0.11, device="cpu")
    y_m = assert_zero_watch_ops(
        lambda: pk_m.forward(x_c.to(mps_device), build_canonical_e8_lut256(device=mps_device), rademacher_signs_det(64, device=mps_device)),
        label="min_gemm",
        dev=mps_device,
    )
    y_np = e8_spherical_ternary_gemm_np(
        x_c.numpy(),
        pk_c.codes_u8.numpy(),
        build_canonical_e8_lut256_np(),
        pk_c.a_tern_packed.numpy(),
        pk_c.b_tern_packed.numpy(),
        4,
        float(pk_c.tau_base),
        float(pk_c.gamma_scar),
        use_c_accel=False,
    )
    assert float((y_m.cpu() - torch.from_numpy(y_np)).abs().max()) <= 1e-5

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    sf_path = tmp_path / "valid.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    bad_path = tmp_path / "corrupt.sfield.scar"
    shutil.copyfile(sf_path, bad_path)
    raw = bytearray(bad_path.read_bytes())
    raw[-17] ^= 0xFF
    bad_path.write_bytes(bytes(raw))
    with pytest.raises(Exception):
        ScarFieldEngine.load_packed_scar_mmap(bad_path, verify_crc=True)


# ===========================================================================
# Feature B4 — Tier 2 Boundary & Extreme Edge Cases (6 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b4_t2_f2_t256_gt_64_prefix_scan_and_max_patch_bytes(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T2-01: `F2` across `T=256 > 64` chunk boundaries `[63,64,127,191]` matches sequential stream."""
    from scar_field.byte_shock_simplex import ByteShockFrontEnd

    fe = ByteShockFrontEnd(
        128, 128, enable_f2_coalescence=True, f2_coalesce_theta=0.32, f2_max_patch_bytes=6, f2_break_on_ctrl=True
    ).to(mps_device)
    pat = list(b"abcd" * 64)
    for pos in (63, 64, 127, 191):
        pat[pos] = 0x0A
    byte_ids = torch.tensor(pat, dtype=torch.long, device=mps_device).unsqueeze(0).expand(4, 256).contiguous()

    _, _, surp = assert_zero_watch_ops(lambda: fe(byte_ids), label="f2_t256_fwd", dev=mps_device)
    pulses = assert_zero_watch_ops(lambda: fe.coalesce_pulses(byte_ids), label="f2_t256_pulses", dev=mps_device)
    spans = fe.coalesce_byte_stream(
        byte_ids[0].cpu(), coalesce_theta=0.32, max_patch_bytes=6, break_on_ctrl=True, surprise_1d=surp[0].cpu()
    )
    ends = pulses["pulse_end_idx"][0][pulses["pulse_mask"][0]].cpu().tolist()
    assert ends == [en - 1 for _, en, _ in spans]
    assert int(pulses["pulse_lengths"][0][pulses["pulse_mask"][0]].max().cpu().item()) <= 6


@pytest.mark.mps
@torch.no_grad()
def test_b4_t2_f2_t1_single_byte_and_100pct_break_rate_stress(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T2-02: `F2` handles `T=1` single-byte & `T=192` 100% delimiter stress Zero-Sync."""
    from scar_field.byte_shock_simplex import ByteShockFrontEnd

    fe = ByteShockFrontEnd(128, 128, enable_f2_coalescence=True, f2_max_patch_bytes=6, f2_break_on_ctrl=True).to(mps_device)

    b1 = torch.full((4, 1), 65, dtype=torch.long, device=mps_device)
    p1 = assert_zero_watch_ops(lambda: fe.coalesce_pulses(b1), label="f2_t1", dev=mps_device)
    assert p1["pulse_mask"].shape == (4, 1) and bool(p1["pulse_mask"].all())

    b_ctrl = torch.full((4, 192), 0x0A, dtype=torch.long, device=mps_device)
    p_ctrl = assert_zero_watch_ops(lambda: fe.coalesce_pulses(b_ctrl), label="f2_100pct", dev=mps_device)
    assert p_ctrl["pulse_mask"].shape == (4, 192) and bool(p_ctrl["pulse_mask"].all())


@pytest.mark.mps
@torch.no_grad()
def test_b4_t2_chunkwise_wy_t1_non_multiple_32_and_subnormal_1e40_keys(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T2-03: Chunkwise WY handles `T=1, 33, 97`, `1e-40` subnormals, `beta=0.0`, `beta=2.0`."""
    from scar_native.chunkwise_wy import chunkwise_wy_widrow_hoff_forward, sequential_widrow_hoff_reference

    eta = torch.tensor([0.75], device=mps_device)
    lam = torch.tensor([0.10], device=mps_device)
    for t_len in (1, 33, 97):
        k_u = make_harmonic_tensor((2, 1, t_len, 16), seed_phase=0.1, device=mps_device)
        v_t = make_harmonic_tensor((2, 1, t_len, 16), seed_phase=0.2, device=mps_device)
        q_u = make_harmonic_tensor((2, 1, t_len, 16), seed_phase=0.3, device=mps_device)
        g_g = torch.full((2, 1, t_len), 0.8, device=mps_device)
        r_wy, _, w_wy = assert_zero_watch_ops(
            lambda: chunkwise_wy_widrow_hoff_forward(k_u, v_t, q_u, eta, lam, g_g, chunk_size=32),
            label=f"wy_t{t_len}",
            dev=mps_device,
        )
        r_ref, _, w_ref = sequential_widrow_hoff_reference(k_u.cpu(), v_t.cpu(), q_u.cpu(), eta.cpu(), lam.cpu(), g_g.cpu())
        assert float((r_wy.cpu() - r_ref).abs().max()) <= 1e-4
        assert float((w_wy.cpu() - w_ref).abs().max()) <= 1e-4

    # Subnormal 1e-40 & 1e20 keys/values + g_gate=0.0 no-op + beta=2.0 boundary
    k_s = make_harmonic_tensor((1, 1, 33, 16), seed_phase=0.4, device=mps_device) * 1e-40
    v_s = make_harmonic_tensor((1, 1, 33, 16), seed_phase=0.5, device=mps_device) * 1e20
    q_s = make_harmonic_tensor((1, 1, 33, 16), seed_phase=0.6, device=mps_device)
    w_init = make_harmonic_tensor((1, 1, 16, 16), seed_phase=0.7, device=mps_device)
    g_zeros = torch.zeros((1, 1, 33), device=mps_device)
    _, _, w_noop = assert_zero_watch_ops(
        lambda: chunkwise_wy_widrow_hoff_forward(k_s, v_s, q_s, eta, lam, g_zeros, chunk_size=32, w_init=w_init),
        label="wy_noop",
        dev=mps_device,
    )
    assert float((w_noop - w_init).abs().max()) == 0.0

    eta_b2 = torch.tensor([2.0], device=mps_device)
    lam_0 = torch.tensor([0.0], device=mps_device)
    g_ones = torch.ones((1, 1, 33), device=mps_device)
    r_2, _, w_2 = assert_zero_watch_ops(
        lambda: chunkwise_wy_widrow_hoff_forward(
            k_s, v_s, q_s, eta_b2, lam_0, g_ones, chunk_size=32,
        ),
        label="wy_beta2",
        dev=mps_device,
    )
    assert bool(torch.isfinite(r_2).all()) and bool(torch.isfinite(w_2).all())


@pytest.mark.mps
@torch.no_grad()
def test_b4_t2_tsallis15_extreme_logits_flt_max_neg_inf_ties_and_1e40(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T2-04: `tsallis15_spherical_cap_probs` handles `±1e35`, ties, `-inf`, `1e-40`, `C=1` Zero-Sync."""
    from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs

    logits = torch.zeros((8, 64), dtype=torch.float32, device=mps_device)
    logits[0, 0] = 1e20
    logits[0, 1] = -1e20
    logits[1, 0] = 1e35
    logits[1, 1:] = -1e35
    logits[2].fill_(0.0)
    logits[3].fill_(-0.0)
    logits[4].fill_(1e-40)
    logits[5, :63] = float("-inf")
    logits[5, 63] = 2.0
    logits[6] = make_harmonic_tensor((64,), seed_phase=0.9, device=mps_device, unit_norm=False) * 1e-40
    logits[7] = torch.linspace(-10.0, 10.0, 64, device=mps_device)

    probs, _ = assert_zero_watch_ops(lambda: tsallis15_spherical_cap_probs(logits), label="tsallis_ext", dev=mps_device)
    assert bool(torch.isfinite(probs).all()) and bool((probs >= 0.0).all())
    assert float((probs.sum(dim=-1) - 1.0).abs().max()) <= 1e-5
    assert float((probs[2] - 1.0 / 64.0).abs().max()) <= 1e-5
    assert float(probs[5, :63].abs().max()) == 0.0 and abs(float(probs[5, 63].cpu().item()) - 1.0) <= 1e-5

    logits_c1 = torch.tensor([[3.5]], device=mps_device)
    p_c1, _ = assert_zero_watch_ops(
        lambda: tsallis15_spherical_cap_probs(logits_c1), label="tsallis_c1", dev=mps_device
    )
    assert abs(float(p_c1[0, 0].cpu().item()) - 1.0) <= 1e-6


@pytest.mark.mps
@torch.no_grad()
def test_b4_t2_consolidate_domain_precision_with_zero_steps_and_nan_inf_cov(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T2-05: `consolidate_domain_precision_` with 0 steps, `1e-40` subnormals & `Inf/NaN` Zero-Sync."""
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import Block64KalmanE8Updater, UnifiedVoronoiVernierE8Updater

    for cls_upd, kw in (
        (Block64KalmanE8Updater, {}),
        (UnifiedVoronoiVernierE8Updater, {"vernier_bits": 4, "fast_scar_rank": 8}),
    ):
        layer = E8SphericalLinear(64, 64, scar_rank=8).to(mps_device)
        for p in layer.parameters():
            p.requires_grad_(False)
        upd = cls_upd(layer, **kw)
        assert_zero_watch_ops(lambda: upd.consolidate_domain_precision_(), label=f"cons_0step_{cls_upd.__name__}", dev=mps_device)

        x_sub = make_harmonic_tensor((8, 64), seed_phase=0.1, device=mps_device) * 1e-40
        gy_sub = make_harmonic_tensor((8, 64), seed_phase=0.2, device=mps_device) * 1e-40
        upd.step_local_(x_sub, gy_sub, lr=1e-2)
        assert_zero_watch_ops(lambda: upd.consolidate_domain_precision_(), label=f"cons_sub_{cls_upd.__name__}", dev=mps_device)

        x_bad = make_harmonic_tensor((8, 64), seed_phase=0.3, device=mps_device)
        x_bad[0, 0] = float("nan")
        x_bad[1, 1] = float("inf")
        assert_zero_watch_ops(lambda: upd.consolidate_domain_precision_(x_domain=x_bad), label=f"cons_nan_{cls_upd.__name__}", dev=mps_device)
        assert all(bool(torch.isfinite(p).all()) for p in layer.parameters())


@pytest.mark.mps
@torch.no_grad()
def test_b4_t2_dt_zero_and_subnormal_proper_time_bus_invariance(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B4-T2-06: `ChannelSelectiveKalmanScarBus` at `surprise=0.0`, `1e-40` subnormal & `T=1..256` O(1)."""
    from scar_field.proper_time_bus import ChannelSelectiveKalmanScarBus

    bus = ChannelSelectiveKalmanScarBus(128, 128, d_bus=64, d_key=64, wy_chunk_size=32).to(mps_device)
    for p in bus.parameters():
        p.requires_grad_(False)

    st = bus.init_state(2, device=mps_device)
    b0 = int(st.total_state_bytes)
    hf = make_harmonic_tensor((2, 64, 128), seed_phase=0.2, device=mps_device)
    hw = make_harmonic_tensor((2, 64, 128), seed_phase=0.4, device=mps_device)

    _, _, _, st_z = assert_zero_watch_ops(
        lambda: bus.forward_sequence(hf, hw, torch.zeros((2, 64), device=mps_device), state=st),
        label="bus_dt0",
        dev=mps_device,
    )
    assert int(st_z.total_state_bytes) == b0
    assert float(st_z.w_fast.abs().max()) == 0.0

    _, _, _, st_s = assert_zero_watch_ops(
        lambda: bus.forward_sequence(hf * 1e-40, hw, torch.full((2, 64), 1e-40, device=mps_device), state=bus.init_state(2, device=mps_device)),
        label="bus_sub",
        dev=mps_device,
    )
    assert bool(torch.isfinite(st_s.w_fast).all())

    assert_scache_o1_bytes(
        lambda t_len: int(
            bus.forward_sequence(
                make_harmonic_tensor((1, t_len, 128), device=mps_device),
                make_harmonic_tensor((1, t_len, 128), seed_phase=0.3, device=mps_device),
                torch.full((1, t_len), 0.5, device=mps_device),
            )[3].total_state_bytes
        ),
        lengths=(1, 64, 256),
    )


# ===========================================================================
# Feature B5 — Tier 2 Interactive, GhostJump & Fleet Boundaries (7 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_b5_b_ghost_jump_mid_and_end_burst_eos_with_reflex_trace_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T2-01: `GhostJump` mid-burst, end-burst & immediate EOS with `record_reflex_trace=True`."""
    from scar_cache.core import SCache
    from scar_cache.speculative_ghost_jump import GhostJumpSpeculativeEngine

    class _SeqDraft:
        def __init__(self, toks: List[int], dev: torch.device, vocab: int = 64):
            self.toks = list(toks)
            self.device = dev
            self.vocab = vocab
            self.idx = 0

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            out = torch.full((b, t, self.vocab), -20.0, device=self.device)
            if t == 1:
                tok = self.toks[min(self.idx, len(self.toks) - 1)]
                out[:, -1, tok] = 20.0
                self.idx += 1
            else:
                out[:, -1, 0] = 20.0
            if scache is not None:
                k = torch.ones((b, 32), device=self.device)
                v = torch.ones((b, 32), device=self.device)
                if hasattr(scache, "write_key_value"):
                    scache.write_key_value(k[0], v[0])
                elif hasattr(scache, "record_scar"):
                    n_sl = int(getattr(scache, "num_slots", 1))
                    scache.record_scar(
                        k.unsqueeze(1).expand(b, n_sl, 32),
                        v.unsqueeze(1).expand(b, n_sl, 32),
                        surprise=0.5,
                    )
            return out

    class _SeqTarget:
        def __init__(self, first_tok: int, resp: List[int], bonus: int, dev: torch.device, vocab: int = 64):
            self.first_tok = first_tok
            self.resp = list(resp)
            self.bonus = bonus
            self.device = dev
            self.vocab = vocab
            self.calls = 0

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            out = torch.full((b, t, self.vocab), -20.0, device=self.device)
            if self.calls == 0:
                out[:, -1, self.first_tok] = 20.0
            else:
                for i in range(min(t - 1, len(self.resp))):
                    out[:, i, self.resp[i]] = 20.0
                out[:, t - 1, self.bonus] = 20.0
            self.calls += 1
            if scache is not None:
                k = torch.ones((b, 32), device=self.device)
                v = torch.ones((b, 32), device=self.device)
                if hasattr(scache, "write_key_value"):
                    scache.write_key_value(k[0], v[0])
                elif hasattr(scache, "record_scar"):
                    n_sl = int(getattr(scache, "num_slots", 1))
                    scache.record_scar(
                        k.unsqueeze(1).expand(b, n_sl, 32),
                        v.unsqueeze(1).expand(b, n_sl, 32),
                        surprise=0.5,
                    )
            return out

    inp = torch.tensor([[1, 2]], dtype=torch.long, device=mps_device)
    cases = [
        (_SeqDraft([29, 7, 8, 9], mps_device), _SeqTarget(5, [29, 7, 8, 9], 10, mps_device), [5, 29], 1),
        (_SeqDraft([5, 6, 7, 29], mps_device), _SeqTarget(4, [5, 6, 7, 29], 29, mps_device), [4, 5, 6, 7, 29], 4),
        (_SeqDraft([7, 8, 9, 10], mps_device), _SeqTarget(29, [7, 8, 9, 10], 11, mps_device), [29], 0),
    ]
    for d_mod, t_mod, exp_ids, exp_acc in cases:
        gj = GhostJumpSpeculativeEngine(d_mod, t_mod, max_draft_tokens=4)
        d_cache = SCache(slot_dim=32, num_slots=8).to(mps_device)
        t_cache = SCache(slot_dim=32, num_slots=8).to(mps_device)
        res, hits = profile_watch_ops_dispatch(
            lambda d_cache=d_cache, t_cache=t_cache: gj.generate(
                inp,
                max_new_tokens=12,
                draft_cache=d_cache,
                target_cache=t_cache,
                slot_dim=32,
                num_slots=8,
                eos_token_id=29,
                temperature=0.0,
                record_reflex_trace=True,
                audit_storage_bytes=True,
                sync_for_timing=False,
            ),
            dev=mps_device,
        )
        counts = parse_watch_hit_counts(hits)
        for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts.get(bad, 0) == 0, f"Unexpected {bad}: {hits}"
        assert counts.get("aten::d2h_copy", 0) <= 2
        assert res.generated_ids == exp_ids
        assert res.accepted_draft_tokens == exp_acc
        assert res.draft_storage_discrepancy_bytes == 0 and res.target_storage_discrepancy_bytes == 0
        assert float(d_cache.W_scar.abs().max()) > 0.0
        assert float(t_cache.W_scar.abs().max()) > 0.0
        if exp_acc == 0:
            assert res.reflex_trace == [] and res.target_sweeps == 1
        elif exp_ids == [5, 29]:
            assert len(res.reflex_trace) >= 1 and res.reflex_trace[0].token_id == 29
            assert int(d_cache.scars_count.item()) >= 2
            assert int(t_cache.scars_count.item()) >= 2


@pytest.mark.mps
@torch.no_grad()
def test_b5_b_vacuum_0x00_ooc_abstention_interactive_and_3d_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T2-02: `0x00` OOC epistemic abstention sets `geometry_3d is None` & Zero-Sync on `_device`."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, enable_point_flow_3d=True, point_flow_num_points=64)
    ).to(mps_device)
    eng.head.vacuum_kappa = 0.99
    for p in eng.parameters():
        p.requires_grad_(False)

    st_d = eng.init_state(1, device=mps_device)
    dec_d, hits_d = profile_watch_ops_dispatch(
        lambda: eng.step_byte_interactive_device(65, st_d, require_world_support=True),
        dev=mps_device,
    )
    assert hits_d == [], f"OOC step_byte_interactive_device WATCH_OPS: {hits_d}"
    if isinstance(dec_d, dict):
        assert int(dec_d["action_byte"].item()) == 0 and bool(dec_d["is_vacuum_abstain"].item())
    else:
        assert int(dec_d.action_byte.item()) == 0 and bool(dec_d.is_vacuum_abstain.item())

    dec_h = eng.step_byte_interactive(65, eng.init_state(1, device=mps_device), require_world_support=True)
    assert dec_h.action_byte == 0 and dec_h.is_vacuum_abstain is True and dec_h.active_cap_size == 0
    assert dec_h.confidence == 0.0 and dec_h.uncertainty == 1.0 and dec_h.ghost_jump_used is False

    rep, hits_r = profile_watch_ops_dispatch(
        lambda: eng.generate_reply("zqvxk unknown nonce", max_new_bytes=16, require_world_support=True, generate_3d_geometry=True),
        dev=mps_device,
    )
    counts_r = parse_watch_hit_counts(hits_r)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts_r.get(bad, 0) == 0
    assert counts_r.get("aten::d2h_copy", 0) <= 2
    assert rep.abstained_0x00 is True and rep.text == "" and rep.bytes_generated == 0 and rep.geometry_3d is None


@pytest.mark.mps
@torch.no_grad()
def test_b5_b_s1_to_s2_post_bus_margin_escalation_zero_sync_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T2-03: `S1 -> S2` post-bus margin escalation executes `s2_steps` vs `s1_steps` Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    for escalate, exp_steps in ((True, 4), (False, 1)):
        eng = ScarFieldEngine(
            ScarFieldConfig(
                d_form=64, d_world=64, d_bus=64, d_key=64,
                s1_steps=1, s2_steps=4, s2_surprise_theta=1.01,
                enable_post_bus_s2_escalation=escalate, s2_margin_theta=0.99,
            )
        ).to(mps_device)
        for p in eng.parameters():
            p.requires_grad_(False)
        st = eng.init_state(1, device=mps_device)
        res_raw, hits_raw = profile_watch_ops_dispatch(
            lambda: eng.step_byte_raw_scores_device(65, st), dev=mps_device
        )
        assert hits_raw == [], f"step_byte_raw_scores_device WATCH_OPS: {hits_raw}"
        k_steps = res_raw[3]
        assert (int(k_steps.item()) if isinstance(k_steps, torch.Tensor) else int(k_steps)) == exp_steps

        st2 = eng.init_state(1, device=mps_device)
        dec_d, hits_int = profile_watch_ops_dispatch(
            lambda: eng.step_byte_interactive_device(65, st2), dev=mps_device
        )
        assert hits_int == [], f"step_byte_interactive_device WATCH_OPS: {hits_int}"
        steps_val = dec_d["steps_executed"] if isinstance(dec_d, dict) else dec_d.steps_executed
        assert (int(steps_val.item()) if isinstance(steps_val, torch.Tensor) else int(steps_val)) == exp_steps


@pytest.mark.mps
@torch.no_grad()
def test_b5_b_repeat_damper_all_loop_regimes_gpu_resident_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T2-04: GPU-resident 64B `RepeatDamper` handles 3-digit, 12/13-space, `ababab`, phrase loops Zero-Sync."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    torch.manual_seed(20261127)
    eng_cpu = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to("cpu")
    for p in eng_cpu.parameters():
        p.requires_grad_(False)
    tr_c = eng_cpu.create_harmonic_native_trainer(
        e8_lr=5e-2, pole_lr=5e-2, scalar_lr=1e-2, use_unified_voronoi_vernier=False
    )
    pats = [b"7777777777777777", b"                ", b"abababababababab", b"foo_barfoo_barfoo_bar"]
    bx_rep = torch.tensor([list((p * 3)[:32]) for p in pats], dtype=torch.long)
    for _ in range(15):
        tr_c.step_batch_(bx_rep, async_mode=True)

    eng_mps = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    eng_mps.load_state_dict(eng_cpu.state_dict())
    for p in eng_mps.parameters():
        p.requires_grad_(False)

    # Note: `step_byte_*` appends `byte_id` to `recent_bytes` before running `RepeatDamper`.
    cases = [
        (b"7", ord("7"), ord("7"), False),             # ends with b"77" -> NOT penalized
        (b"77", ord("7"), ord("7"), True),             # ends with b"777" -> -6.0 on '7'
        (b" " * 11, 32, 32, False),                    # 12 spaces -> NOT penalized
        (b" " * 12, 32, 32, True),                     # 13 spaces -> -6.0 on space
        (b"ababa", ord("b"), ord("a"), True),          # ends with b"ababab" -> -5.0 on 'a'
        (b"foo_barfoo_ba", ord("r"), ord("f"), True),  # ends with b"foo_barfoo_bar" -> -7.0 on 'f'
    ]
    for prefix, next_b, pen_b, should_penalize in cases:
        st_c = eng_cpu.init_state(1, device="cpu")
        st_m = eng_mps.init_state(1, device=mps_device)
        st_m_no = eng_mps.init_state(1, device=mps_device)
        if prefix:
            buf = torch.tensor(list(prefix), dtype=torch.uint8)
            for st_x, dev_x in ((st_c, "cpu"), (st_m, mps_device), (st_m_no, mps_device)):
                st_x.recent_bytes[0, -len(prefix) :] = buf.to(dev_x)
                st_x.recent_len = len(prefix)

        dec_m_no, hits_no = profile_watch_ops_dispatch(
            lambda: eng_mps.step_byte_interactive_device(next_b, st_m_no, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False),
            dev=mps_device,
        )
        assert hits_no == [], f"RepeatDamper (off) WATCH_OPS for {prefix!r}: {hits_no}"
        act_no = int(dec_m_no["action_byte"].item()) if isinstance(dec_m_no, dict) else int(dec_m_no.action_byte.item())
        conf_no = float(dec_m_no["confidence"].item()) if isinstance(dec_m_no, dict) else float(dec_m_no.confidence.item())
        assert act_no == pen_b, f"Expected pre-damper top byte {pen_b} for {prefix!r}, got {act_no}"

        dec_c = eng_cpu.step_byte_interactive(next_b, st_c, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=True)
        dec_m, hits_m = profile_watch_ops_dispatch(
            lambda: eng_mps.step_byte_interactive_device(next_b, st_m, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=True),
            dev=mps_device,
        )
        assert hits_m == [], f"RepeatDamper WATCH_OPS for {prefix!r}: {hits_m}"
        act_m = int(dec_m["action_byte"].item()) if isinstance(dec_m, dict) else int(dec_m.action_byte.item())
        conf_m = float(dec_m["confidence"].item()) if isinstance(dec_m, dict) else float(dec_m.confidence.item())
        assert act_m == dec_c.action_byte
        assert abs(conf_m - dec_c.confidence) <= 1e-4
        if should_penalize:
            assert act_m != pen_b, f"RepeatDamper failed to suppress loop byte {pen_b} for {prefix!r}"
            assert conf_m < conf_no, f"RepeatDamper failed to drop confidence for {prefix!r}: {conf_m} >= {conf_no}"
        else:
            assert act_m == pen_b, f"RepeatDamper falsely penalized allowed run {prefix!r}"


@pytest.mark.mps
@torch.no_grad()
def test_b5_b_generate_reply_empty_control_prompt_and_max_bytes_bounds_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T2-05: Empty/control prompts & `max_new_bytes in {0, 1, 240}` stay O(1) & sync-free."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)

    st_sizes: List[int] = []
    for prompt in ("", "\x00\x02\x03\x04"):
        for max_b in (0, 1, 240):
            rep, hits = profile_watch_ops_dispatch(
                lambda: eng.generate_reply(prompt, max_new_bytes=max_b, require_world_support=False),
                dev=mps_device,
            )
            counts = parse_watch_hit_counts(hits)
            for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
                assert counts.get(bad, 0) == 0
            assert rep.bytes_generated <= max_b
            st_sizes.append(int(rep.state_bytes))
    assert len(set(st_sizes)) == 1


@pytest.mark.mps
@torch.no_grad()
def test_b5_b_driver_memory_bounded_and_single_row_batch_fleets_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T2-06: `VectorizedMacroScoutFleet` (`M=1, T=1`) & `VectorizedSharedCrystalSwarm` (`W=1,4`) Zero-Sync."""
    from scar_field.batched_super_fleet import VectorizedMacroScoutFleet, VectorizedRoundBatch, VectorizedSharedCrystalSwarm
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.macro_scout_fleet import MacroScoutSpec

    master = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, biorth_slots=4)).to(mps_device)
    for p in master.parameters():
        p.requires_grad_(False)

    for auto_heal in (False, True):
        vf = VectorizedMacroScoutFleet(
            master, [MacroScoutSpec(name="solo", owns_biorth_organ=True)], auto_heal_e8=auto_heal, enable_sinkhorn_rebasin=True
        )
        rb1_batches = [VectorizedRoundBatch(byte_ids=make_structured_utf8_batch(1, 1, step_idx=st, device=mps_device).unsqueeze(0)) for st in range(4)]
        rb_1 = lambda _bank, st, _states, _b=rb1_batches: _b[st % len(_b)]
        _ = vf.run_vectorized_round(rb_1, local_steps=1, merge_after=True)
        _, hits_vf = profile_watch_ops_dispatch(lambda: vf.run_vectorized_round(rb_1, local_steps=1, merge_after=True), dev=mps_device)
        assert hits_vf == []

    for nw in (1, 4):
        vs = VectorizedSharedCrystalSwarm(master, num_workers=nw, auto_heal_e8=True, enable_sinkhorn_rebasin=True)
        rbw_batches = [
            VectorizedRoundBatch(
                byte_ids=make_structured_utf8_batch(1, 16, step_idx=st, device=mps_device).unsqueeze(0).expand(nw, 1, 16)
            )
            for st in range(4)
        ]
        rb_w = lambda _bank, st, _states, _b=rbw_batches: _b[st % len(_b)]
        _ = vs.run_vectorized_swarm_round(rb_w, local_steps=1, distill_after=True)
        _, hits_vs = profile_watch_ops_dispatch(lambda: vs.run_vectorized_swarm_round(rb_w, local_steps=1, distill_after=True), dev=mps_device)
        assert hits_vs == []
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_b5_b_batched_super_engine_empty_and_stateful_chunk_boundary_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """B5-T2-07: `BatchedScarFieldSuperEngine` at `T=1`, `T=19`, & 2-chunk stateful carry-over Zero-Sync."""
    from scar_field.batched_super_fleet import BatchedScarFieldSuperEngine
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, enable_f2_coalescence=True)).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)
    super_eng = BatchedScarFieldSuperEngine(eng, num_replicas=2)

    for t_len in (1, 19):
        bx = make_structured_utf8_batch(2, t_len, step_idx=t_len, device=mps_device)
        out_b, hits_b = profile_watch_ops_dispatch(
            lambda: super_eng.forward_sequence_batched(bx.unsqueeze(0).expand(2, 2, t_len)), dev=mps_device
        )
        assert hits_b == []
        ref_b = eng.forward_sequence(bx, record_inversion_trace=False)["scores"]
        assert cosine_similarity_flat(out_b["scores"][0], ref_b) >= 0.99999

    c1 = make_structured_utf8_batch(2, 32, step_idx=1, device=mps_device)
    c2 = make_structured_utf8_batch(2, 32, step_idx=2, device=mps_device)
    r1_b, h1 = profile_watch_ops_dispatch(lambda: super_eng.forward_sequence_batched(c1.unsqueeze(0).expand(2, 2, 32)), dev=mps_device)
    assert h1 == []
    b_init = int(r1_b["states"][0].total_state_bytes)
    r2_b, h2 = profile_watch_ops_dispatch(
        lambda: super_eng.forward_sequence_batched(c2.unsqueeze(0).expand(2, 2, 32), states=r1_b["states"]), dev=mps_device
    )
    assert h2 == []
    assert int(r2_b["states"][0].total_state_bytes) == b_init

    r1_s = eng.forward_sequence(c1, record_inversion_trace=False)
    r2_s = eng.forward_sequence(c2, state=r1_s["state"], record_inversion_trace=False)
    assert cosine_similarity_flat(r2_b["scores"][0], r2_s["scores"]) >= 0.99999


# ===========================================================================
# Feature Q — Tier 2 Boundary, IEEE-754, Codec & Telemetry Edge Cases (7 tests)
# ===========================================================================


@pytest.mark.mps
@torch.no_grad()
def test_q_t2_ieee754_extremes_1e_40_to_fltmax_nan_negzero_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T2-01: `1e-40`..`±FLT_MAX`, `±0.0`, `NaN` across `PointScarFlow3D`, `SCache`, `MultiSlotSCache`, `_safe_l2_norm`."""
    from scar_cache.core import SCache
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig, build_point_stem_features_64
    from scar_native.chunkwise_wy import _safe_l2_norm

    flt_max = float(torch.finfo(torch.float32).max)
    x0 = torch.zeros((2, 64, 3), dtype=torch.float32, device=mps_device)
    x_tau = torch.zeros((2, 64, 4), dtype=torch.float32, device=mps_device)
    x_tau[0, :16, :3] = 1e-40
    x_tau[0, 16:32, :3] = 1e35
    x_tau[1, :16, :3] = flt_max
    x_tau[1, 16:32, :3] = -0.0
    tau_pf1 = torch.tensor([0.5, 0.5], device=mps_device)
    stem = assert_zero_watch_ops(
        lambda: build_point_stem_features_64(x_tau, x0, tau_pf1),
        label="pf_stem_ext",
        dev=mps_device,
    )
    assert bool(torch.isfinite(stem).all())

    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64, flow_steps=2, geo_steps=1)).to(mps_device)
    z_pf = make_harmonic_tensor((2, 64), device=mps_device)
    tau_pf2 = torch.tensor([0.25, 0.75], device=mps_device)
    vel = assert_zero_watch_ops(
        lambda: pf.forward_velocity(x_tau, z_pf, tau_pf2),
        label="pf_vel_ext",
        dev=mps_device,
    )
    assert bool(torch.isfinite(vel).all())

    sc = SCache(slot_dim=32, num_slots=8, mode="hybrid").to(mps_device)
    slots = make_harmonic_tensor((1, 8, 32), device=mps_device)
    assert_zero_watch_ops(lambda: sc.record_scar(slots * 1e-35, slots * 1e20, surprise=1.0), label="sc_ext", dev=mps_device)
    assert bool(torch.isfinite(sc.modulate(slots)[0]).all())

    ms = MultiSlotSCache(slot_dim=32, num_slots=8).to(mps_device)
    assert_zero_watch_ops(
        lambda: ms.write_chunk_key_value(torch.zeros((1, 4, 32), device=mps_device), torch.full((1, 4, 32), 3.4e38, device=mps_device)),
        label="ms_k0_vflt",
        dev=mps_device,
    )
    ms_out = ms.modulate(slots)[0]
    assert float(ms_out.abs().max()) >= 0.0 and bool(torch.isfinite(ms_out).all())

    norm_t = make_harmonic_tensor((4, 32), device=mps_device, unit_norm=False) * 3.7
    assert float((_safe_l2_norm(norm_t, dim=-1) - norm_t.norm(dim=-1)).abs().max()) == 0.0
    assert bool(torch.isfinite(_safe_l2_norm(norm_t * 1e35, dim=-1)).all())


def test_q_t2_scar_codec_76_decades_0ulp_wide_ints_complex_zero_mask() -> None:
    """Q-T2-02: `±3.39e38` + `1e-38` (`76.5` decades) `0-ULP` across all 4 codecs + `ScarZarrCodec` wide types."""
    from scar_codec import (
        NumPyVQ4ScarCodec,
        PhysicalVQ4ScarCodec,
        ScarCodecE8,
        ScarCodecND,
        ScarZarrCodec,
    )

    near_max = np.zeros((32, 64), dtype=np.float32)
    near_max[0, :] = np.float32(3.39e38)
    near_max[0, 0] = np.float32(-3.39e38)
    near_max[1, :32] = np.float32(-3.39e38)
    near_max[1, 32:] = np.float32(1.0e-38)
    near_max[2, 0] = np.nan
    near_max[2, 1] = np.float32(-0.0)

    for cls_np in (NumPyVQ4ScarCodec, ScarCodecE8):
        pk = cls_np(rank=8, abs_tolerance=1e-45, biorthogonal=True).encode(near_max)
        assert pk.raw_bypass_f32 is None
        assert np.array_equal(cls_np.decode_full(pk, use_c_accel=True), near_max, equal_nan=True)
        assert np.array_equal(cls_np.decode_full(pk, use_c_accel=False), near_max, equal_nan=True)

    pk_pt = PhysicalVQ4ScarCodec(rank=8, abs_tolerance=1e-45).encode(torch.from_numpy(near_max))
    assert pk_pt.raw_bypass_f32 is None
    assert np.array_equal(PhysicalVQ4ScarCodec.decode_full(pk_pt).numpy(), near_max, equal_nan=True)

    cube = np.zeros((4, 8, 64), dtype=np.float32)
    cube[:, 0, 0] = np.float32(2.5e38)
    cube[0, 0, 0] = np.float32(-2.5e38)
    cube[:, 0, 1] = np.float32(1.0e-12)
    cube[:, 1, :] = (make_harmonic_tensor((4, 64), device="cpu", unit_norm=False) * 1e20).numpy()
    pk_nd = ScarCodecND(spectral_rank=4, spatial_scar_rank=8, abs_tolerance=1e-45, biorthogonal=True).encode(cube)
    assert pk_nd.raw_bypass_f32 is None
    assert np.array_equal(ScarCodecND.decode_full(pk_nd), cube, equal_nan=True)

    zc = ScarZarrCodec(rank=8, abs_tolerance=0.5, mode="vq4")
    zc_e8 = ScarZarrCodec(rank=8, abs_tolerance=1e-11, mode="e8")

    i64 = np.zeros((16, 64), dtype=np.int64)
    i64[0, :2] = [(1 << 63) - 1, -(1 << 63)]
    assert np.array_equal(zc.decode(zc.encode(i64)), i64)

    u64 = np.zeros((16, 64), dtype=np.uint64)
    u64[0, :2] = np.array([(1 << 64) - 1, (1 << 64) - 5], dtype=np.uint64)
    assert np.array_equal(zc.decode(zc.encode(u64)), u64)

    b_arr = np.zeros((16, 64), dtype=bool)
    b_arr[1, 5:15] = True
    assert np.array_equal(zc.decode(zc.encode(b_arr)), b_arr)

    be_f64 = np.linspace(-2.0, 2.0, 16 * 64, dtype=np.float64).reshape(16, 64).astype(">f8")
    rec_be = zc_e8.decode(zc_e8.encode(be_f64))
    assert float(np.max(np.abs(be_f64.astype(np.float64) - rec_be.astype(np.float64)))) <= 1e-11

    sub_f64 = np.full((16, 64), 1e-80, dtype=np.float64)
    assert float(np.max(np.abs(sub_f64 - zc_e8.decode(zc_e8.encode(sub_f64))))) <= 1e-11

    t_grid = np.linspace(0.0, 1.0, 16 * 64, dtype=np.float64).reshape(16, 64)
    c128 = (np.cos(4.0 * t_grid) + 1j * np.sin(4.0 * t_grid)).astype(np.complex128)
    assert float(np.max(np.abs(c128 - zc_e8.decode(zc_e8.encode(c128))))) <= 1e-11

    with pytest.raises(TypeError):
        zc.encode(np.array(["bad"], dtype=object))
    with pytest.raises(ValueError):
        NumPyVQ4ScarCodec(rank=8, preserve_nan=False).encode(near_max)
    with pytest.raises(ValueError):
        NumPyVQ4ScarCodec(rank=8, preserve_exact_zeros="invalid_mode")


@pytest.mark.mps
@torch.no_grad()
def test_q_t2_ooc_0x00_vacuum_abstention_geometry_3d_none_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T2-03: OOC `0x00` abstention sets `geometry_3d=None` while in-cone produces finite 3D points."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(
        ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, enable_point_flow_3d=True, point_flow_num_points=64)
    ).to(mps_device)
    st0 = eng.init_state(1, device=mps_device)

    eng.head.vacuum_kappa = 0.99
    rep_ooc = eng.generate_reply(
        "qxzwj unknowable nonce", state=st0, max_new_bytes=24, require_world_support=True, generate_3d_geometry=True
    )
    assert rep_ooc.abstained_0x00 is True and rep_ooc.geometry_3d is None
    assert rep_ooc.text == "" and rep_ooc.bytes_generated == 0
    assert rep_ooc.state_bytes == st0.total_state_bytes

    rep_ok = eng.generate_reply(
        "Harmonic torus", max_new_bytes=12, require_world_support=False, generate_3d_geometry=True
    )
    assert rep_ok.abstained_0x00 is False and rep_ok.geometry_3d is not None
    assert rep_ok.geometry_3d.shape == (1, 64, 4) and bool(torch.isfinite(rep_ok.geometry_3d).all())


def test_q_t2_crc32_tamper_and_malformed_header_rejection(tmp_path: Path) -> None:
    """Q-T2-04: Bit-flipped `.sfield.scar`/`.scar` & crafted malformed headers fail CRC/header validation."""
    from scar_codec import (
        NumPyVQ4ScarCodec,
        ScarFieldMmapContainer,
        ScarMmapFile,
        deserialize_scar_buffer,
        save_scar_file,
        serialize_scar_bytes,
    )
    from scar_codec.binary_format import (
        FLAG_F32_SPIKES,
        FLAG_HAS_TOLERANCE,
        FLAG_HAS_ZERO_MASK,
        FLAG_RAW_BYPASS,
        HEADER_STRUCT,
        SCARFIELD_MAGIC,
        SCAR_MAGIC,
        _SF_HDR,
    )
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig

    # 1. `.sfield.scar` payload bit-flip for Engine & PointFlow3D
    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    sf_path = tmp_path / "eng.sfield.scar"
    eng.save_packed_scar_container(sf_path)
    raw = bytearray(sf_path.read_bytes())
    raw[-17] ^= 0xFF
    bad_sf = tmp_path / "eng_bad.sfield.scar"
    bad_sf.write_bytes(bytes(raw))
    with pytest.raises(Exception):
        ScarFieldEngine.load_packed_scar_mmap(bad_sf, verify_crc=True)

    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64))
    pf_path = tmp_path / "pf.sfield.scar"
    pf.save_packed_scar_container(pf_path)
    raw_pf = bytearray(pf_path.read_bytes())
    raw_pf[4] ^= 0x01
    bad_pf = tmp_path / "pf_bad.sfield.scar"
    bad_pf.write_bytes(bytes(raw_pf))
    with pytest.raises(Exception):
        ScarFieldPointFlow3D.load_packed_scar_mmap(bad_pf, verify_crc=True)

    # 2. `.scar` payload bit-flip & crafted headers
    arr = make_harmonic_tensor((8, 64), device="cpu").numpy()
    pk = NumPyVQ4ScarCodec(rank=8, abs_tolerance=1e-4).encode(arr)
    scar_f = tmp_path / "ok.scar"
    save_scar_file(pk, scar_f)
    b_scar = bytearray(scar_f.read_bytes())
    b_scar[-5] ^= 0xFF
    bad_scar = tmp_path / "bad.scar"
    bad_scar.write_bytes(bytes(b_scar))
    with pytest.raises(ValueError):
        ScarMmapFile(bad_scar, verify_crc=True)
    with pytest.raises(ValueError):
        deserialize_scar_buffer(bytes(b_scar), verify_crc=True)

    def _pack_hdr(flags: int, rows: int, cols: int, pcols: int, tol: float, body: bytes) -> bytes:
        h0 = HEADER_STRUCT.pack(SCAR_MAGIC, 6, flags, rows, cols, pcols, 0, 0, 2, tol, 0, 1.0, 0, 0, 0)
        crc = zlib.crc32(body, zlib.crc32(h0)) & 0xFFFFFFFF
        h1 = HEADER_STRUCT.pack(SCAR_MAGIC, 6, flags, rows, cols, pcols, 0, 0, 2, tol, crc, 1.0, 0, 0, 0)
        return h1 + body

    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_hdr(FLAG_RAW_BYPASS, 1, 64, 0x80000000, -1.0, b"\x00" * 256))
    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_hdr(FLAG_RAW_BYPASS, 1, 64, 64, -1.0, b"\x00" * 320))
    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_hdr(FLAG_RAW_BYPASS | FLAG_HAS_TOLERANCE, 1, 64, 64, float("inf"), b"\x00" * 256))
    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_hdr(FLAG_RAW_BYPASS | FLAG_F32_SPIKES, 1, 64, 64, -1.0, b"\x00" * 256))
    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_hdr(FLAG_RAW_BYPASS | FLAG_HAS_ZERO_MASK, 1, 64, 64, -1.0, b"\x00" * 256))

    # 3. Negative shape in `.sfield.scar`
    bad_man = json.dumps({"config": {}, "tensors": [{"name": "t", "dtype": "<f4", "shape": [-2, -8], "offset": 0, "nbytes": 64}]}).encode("utf-8")
    mpad = (len(bad_man) + 63) & ~63
    sf_body = bad_man + b"\x00" * (mpad - len(bad_man)) + b"\x00" * 64
    h0 = _SF_HDR.pack(SCARFIELD_MAGIC, 8, len(bad_man), mpad, 64, 0, 1, 0) + b"\x00" * 28
    crc = zlib.crc32(sf_body, zlib.crc32(h0)) & 0xFFFFFFFF
    h1 = _SF_HDR.pack(SCARFIELD_MAGIC, 8, len(bad_man), mpad, 64, crc, 1, 0) + b"\x00" * 28
    neg_sf = tmp_path / "neg.sfield.scar"
    neg_sf.write_bytes(h1 + sf_body)
    with pytest.raises(ValueError):
        ScarFieldMmapContainer(neg_sf)


@pytest.mark.mps
@torch.no_grad()
def test_q_t2_scache_o1_delta_bytes_zero_T64_to_2048_and_reset(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T2-05: Strict `delta_bytes == 0` across `T=64..2048` + `surprise=0/NaN` + `reset_scars()` + `T=1`."""
    from scar_cache.core import SCache
    from scar_cache.mos import MixtureOfScarsGate
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    for kw in (
        dict(d_form=64, d_world=64, d_bus=64, d_key=64, scache_state_dtype="float32"),
        dict(d_form=64, d_world=64, d_bus=64, d_key=64, scache_state_dtype="float16", scache_w_fast_quant_mode="int8"),
    ):
        eng = ScarFieldEngine(ScarFieldConfig(**kw)).to(mps_device)
        assert_scache_o1_bytes(
            lambda t_len: int(
                eng.forward_sequence(make_structured_utf8_batch(1, t_len, device=mps_device), record_inversion_trace=False)[
                    "state"
                ].total_state_bytes
            ),
            lengths=(1, 64, 192, 512, 1024, 2048),
        )

    sc = SCache(slot_dim=64, num_slots=8, mode="hybrid").to(mps_device)
    b_sc = sc.memory_bytes
    slots = make_harmonic_tensor((1, 8, 64), device=mps_device)
    sc.record_scar(slots, slots * 0.2, surprise=0.0)
    sc.record_scar(slots, slots * 0.2, surprise=float("nan"))
    assert float((sc.modulate(slots)[0] - slots).abs().max()) <= 1e-6
    sc.record_scar(slots, slots * 0.5, surprise=1.0)
    sc.reset_scars()
    assert sc.scar_norm == 0.0 and sc.memory_bytes == b_sc

    ms = MultiSlotSCache(slot_dim=32, num_slots=8).to(mps_device)
    assert_scache_o1_bytes(
        lambda t_len: (
            ms.reset_scars(),
            ms.write_chunk_key_value(make_harmonic_tensor((1, t_len, 32), device=mps_device), make_harmonic_tensor((1, t_len, 32), device=mps_device)),
            ms.memory_bytes,
        )[-1],
        lengths=(1, 64, 512, 2048),
    )
    gate = MixtureOfScarsGate(64, 64, num_experts=4, top_k=2, rank=4).to(mps_device)
    assert_scache_o1_bytes(
        lambda t_len: (gate(make_harmonic_tensor((1, t_len, 64), device=mps_device)), gate.total_bytes)[-1],
        lengths=(1, 64, 512, 2048),
    )


@pytest.mark.mps
@torch.no_grad()
def test_q_t2_pointflow_bad_shapes_and_zero_point_edges(
    mps_device: torch.device,
    enforce_no_mps_fallback,
    tmp_path: Path,
) -> None:
    """Q-T2-06: `PointScarFlow3D` validates bad target/z shapes, invalid layer names, and `n=0/1` spheres."""
    from scar_field.point_scar_flow import ScarFieldPointFlow3D, ScarFieldPointFlowConfig, build_canonical_fibonacci_sphere

    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64)).to(mps_device)
    z_ok = make_harmonic_tensor((2, 64), device=mps_device)

    with pytest.raises(ValueError):
        pf.learn_step_no_grad(torch.zeros((2, 64, 3), device=mps_device), z_ok)
    with pytest.raises(ValueError):
        pf.learn_step_no_grad(torch.zeros((2, 64, 4), device=mps_device), make_harmonic_tensor((5, 64), device=mps_device))
    with pytest.raises(ValueError):
        pf.learn_step_no_grad(torch.zeros((2, 32, 4), device=mps_device), z_ok, match_chamfer_ot=False)
    with pytest.raises(KeyError):
        pf.export_e8_scar("nonexistent_layer", tmp_path / "bad.scar")

    s0 = build_canonical_fibonacci_sphere(0, device=mps_device)
    s1 = build_canonical_fibonacci_sphere(1, device=mps_device)
    assert s0.shape == (0, 3) and s1.shape == (1, 3)
    assert abs(float(s1.norm(dim=-1).cpu().item()) - 1.0) <= 1e-6


@pytest.mark.mps
@torch.no_grad()
def test_q_t2_telemetry_wraparound_invalid_config_and_zero_sync(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Q-T2-07: `TelemetryCollector` validates invalid config/stage, chronological wraparound & zero-op non-ticks."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.telemetry import TelemetryCollector, TelemetryConfig

    with pytest.raises(ValueError):
        TelemetryCollector(TelemetryConfig(mode="bad"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TelemetryCollector(TelemetryConfig(mode="strided_async", stride=0))
    with pytest.raises(ValueError):
        TelemetryCollector(TelemetryConfig(mode="strided_async", ring_capacity=0))
    tel_bad = TelemetryCollector(TelemetryConfig(mode="strided_async"))
    with pytest.raises(ValueError):
        tel_bad.set_stage("unknown_stage")

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64)).to(mps_device)
    tr = eng.create_harmonic_native_trainer(heal_every=0)
    bx = make_structured_utf8_batch(2, 32, device=mps_device)

    tel_wrap = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1, ring_capacity=4))
    tr.telemetry = tel_wrap
    for _ in range(10):
        tr.step_batch_(bx, async_mode=True)
    torch.mps.synchronize()
    fl = tel_wrap.flush_to_host()
    assert fl["count"] == 4 and fl["dropped_overflow"] == 6
    assert fl["steps"][-1] - fl["steps"][0] == 3
    assert tel_wrap.flush_to_host()["count"] == 0

    tel_st = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=16))
    tel_st.set_stage("foundation")
    tel_st._ensure_device_buffers(mps_device)
    assert tel_st.will_record_step(1) is False
    assert tel_st.prepare_step_(1, eng) is False
    did_rec = tel_st.record_step_(1, tr, tr._last_metrics_lazy, {})
    assert did_rec is False
    tr.telemetry = tel_st
    tr.step_count = 1
    assert profile_watch_ops_dispatch(lambda: tr.step_batch_(bx, async_mode=True), dev=mps_device)[1] == []

"""Unit & Integration Tests for Milestone `M_scar_op_organs` / `SM2_pointflow_telemetry` (Features #10b & #11)."""

from __future__ import annotations

import ast
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import List, Set

import numpy as np
import pytest
import torch

from scar_codec.binary_format import ScarFieldMmapContainer, ScarMmapFile
from scar_field import (
    MoSGeodesicDomainBank,
    ScarFieldConfig,
    ScarFieldEngine,
    ScarFieldPointFlow3D,
    ScarFieldPointFlowConfig,
    System1CorpusScoutFleet,
    TelemetryCollector,
    TelemetryConfig,
    build_canonical_fibonacci_sphere,
    build_harmonic_unit_frame,
)
from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs
from scar_field.cayley_geodesic import _invert_and_cayley_adjoint_halfstep, cayley_woodbury_step
from scar_field.e8_lattice import project_rows_to_unit_sphere

REPO_ROOT = Path(__file__).resolve().parents[1]
MPS_AVAILABLE = bool(torch.backends.mps.is_available())
WATCH_OP_KEYS: Set[str] = {
    "aten::_local_scalar_dense",
    "aten::item",
    "aten::nonzero",
    "aten::quantile",
    "aten::_linalg_svd",
    "aten::linalg_svd",
    "aten::linalg_eigh",
    "aten::linalg_qr",
    "aten::linalg_solve",
    "mps::synchronize",
}


def _mps_cleanup() -> None:
    gc.collect()
    if MPS_AVAILABLE:
        torch.mps.empty_cache()


def _profile_watch_ops(fn) -> List[str]:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn()
    found: List[str] = []
    for evt in prof.key_averages():
        if evt.key in WATCH_OP_KEYS and int(evt.count) > 0:
            found.append(f"{evt.key}({evt.count})")
    return found


def _make_canonical_3d_target(kind: str, num_points: int = 128, device: torch.device | str = "cpu") -> torch.Tensor:
    x0 = build_canonical_fibonacci_sphere(num_points, device=device)  # [N, 3]
    if kind == "torus":
        u = torch.atan2(x0[:, 2], x0[:, 0])
        v = torch.asin(x0[:, 1].clamp(-1.0, 1.0)) * 2.0
        r_maj, r_min = 0.70, 0.28
        px = (r_maj + r_min * torch.cos(v)) * torch.cos(u)
        py = r_min * torch.sin(v)
        pz = (r_maj + r_min * torch.cos(v)) * torch.sin(u)
        pos = torch.stack((px, py, pz), dim=-1)
    elif kind == "cube":
        amax = x0.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        pos = 0.65 * (x0 / amax)
    else:
        pos = 0.85 * x0
    sal = torch.full((num_points, 1), 0.90, dtype=torch.float32, device=device)
    return torch.cat((pos, sal), dim=-1)


def _make_small_engine(
    device: torch.device,
    *,
    enable_point_flow_3d: bool = False,
    num_points: int = 64,
    golden_k_lang: int = 0,
    enable_mos: bool = False,
    num_macro_cycles: int = 2,
) -> ScarFieldEngine:
    cfg = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_subspaces=4,
        ring_len=16,
        repulsive_len=8,
        base_rank=4,
        num_scars=8,
        s1_steps=1,
        s2_steps=2,
        biorth_slots=16,
        biorth_buckets=2,
        num_macro_cycles=num_macro_cycles,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
        scout_g0_theta=0.20,
        antiloop_weight=0.05,
        golden_k_lang=golden_k_lang,
        enable_point_flow_3d=enable_point_flow_3d,
        point_flow_num_points=num_points,
        point_flow_num_poles=16,
        point_flow_d_point=64,
        point_flow_steps=3,
        point_flow_geo_steps=2,
        point_flow_scar_rank=8,
    )
    eng = ScarFieldEngine(cfg).to(device)
    if enable_mos:
        bank = MoSGeodesicDomainBank(64, 64, 64, top_k=1)
        poles = build_harmonic_unit_frame(4, 64, phase_seed=9101)
        for idx, dname in enumerate(("prose", "reasoning", "code", "epistemic")):
            bank.register_specialist(dname, scar_rank=4, horizon_kappa=-0.10, seed=701 + idx * 31, init_pole=poles[idx])
        eng.mount_mos_domain_bank(bank)
    for p in eng.parameters():
        p.requires_grad_(False)
    return eng


# ---------------------------------------------------------------------------
# Feature #10b Tests: ScarFieldPointFlow3D + ScarFieldEngine 3D Coupling
# ---------------------------------------------------------------------------


def test_pointflow_ast_zero_sync_zero_gaussian_zero_backprop() -> None:
    """Verifies zero `.item()`/`.cpu()`, zero Gaussians, and zero `autograd` in `point_scar_flow.py` & `telemetry.py`."""
    forbidden_calls = {"randn", "normal_", "erf", "backward", "quantile"}
    hot_forbidden_methods = {"item", "tolist", "cpu", "numpy", "synchronize"}

    for rel in ("scar_field/point_scar_flow.py", "scar_field/telemetry.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_calls:
                raise AssertionError(f"Forbidden call `{node.attr}` found in {rel}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id in ("autograd",):
                raise AssertionError(f"Forbidden `{node.id}` reference in {rel}:{node.lineno}")

        # Hot methods MUST contain zero .item()/.tolist()/.cpu()/.numpy()/.synchronize() and zero torch.tensor()
        hot_methods = (
            {"forward_velocity", "sample", "learn_step_no_grad", "_pair_chamfer_ot_chunked"}
            if rel.endswith("point_scar_flow.py")
            else {"record_step_", "prepare_step_", "clear_step_"}
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in hot_methods:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in hot_forbidden_methods:
                        raise AssertionError(
                            f"Forbidden sync method `.{sub.attr}()` in {rel}:{node.name}:{sub.lineno}"
                        )
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "torch"
                        and sub.func.attr == "tensor"
                    ):
                        raise AssertionError(
                            f"Forbidden `torch.tensor(...)` allocation in {rel}:{node.name}:{sub.lineno}"
                        )


@torch.no_grad()
def test_pointflow_forward_sample_poles_and_ieee754_extremes() -> None:
    """Tests forward_velocity, sample, R3 part_poles_3d (zero dead rows), and IEEE-754 extremes."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    cfg = ScarFieldPointFlowConfig(d_world=64, num_points=256, num_poles=16, d_point=64, flow_steps=4, geo_steps=2)
    pf = ScarFieldPointFlow3D(cfg).to(dev)
    assert pf.cond_pole_e8.out_features == cfg.num_poles * 2 * cfg.d_point

    z_world = build_harmonic_unit_frame(2, 64, phase_seed=101, device=dev)
    pts, poles = pf.sample(z_world, return_part_poles=True)
    assert pts.shape == (2, 256, 4)
    assert poles.shape == (2, 16, 4)
    assert torch.isfinite(pts).all() and torch.isfinite(poles).all()

    # IEEE-754 extreme inputs: +-FLT_MAX, 1e20, 1e-25, +-0.0, NaN
    fmax = float(torch.finfo(torch.float32).max)
    for bad_val in (fmax, -fmax, 1e20, 1e-25, 0.0, -0.0, float("nan")):
        x_ext = torch.full((1, 256, 4), bad_val, dtype=torch.float32, device=dev)
        z_ext = torch.full((1, 64), bad_val, dtype=torch.float32, device=dev)
        tau_ext = torch.tensor([bad_val], dtype=torch.float32, device=dev)
        v_ext = pf.forward_velocity(x_ext, z_ext, tau_ext)
        assert torch.isfinite(v_ext).all(), f"Non-finite velocity on extreme input {bad_val}"

    _mps_cleanup()


@torch.no_grad()
def test_pointflow_tsallis_pullback_and_cayley_reversal_exactness() -> None:
    """Verifies closed-form Tsallis-1.5 pullback vs finite differences (rel_err < 1e-3) & R1 K_geo Cayley reversal."""
    dev = torch.device("cpu")  # high-precision FD probe on CPU; mathematical formulas identical on MPS
    cfg = ScarFieldPointFlowConfig(d_world=64, num_points=32, num_poles=16, d_point=64, geo_steps=3)
    pf = ScarFieldPointFlow3D(cfg).to(dev)

    # 1. Tsallis-1.5 closed-form pullback vs central finite differences
    raw_sim = build_harmonic_unit_frame(4, 16, phase_seed=511, device=dev) * 0.6
    cap_t = torch.tensor(6.0, dtype=torch.float32, device=dev)
    alpha, _ = tsallis15_spherical_cap_probs(raw_sim * cap_t)
    g_alpha = build_harmonic_unit_frame(4, 16, phase_seed=613, device=dev)

    u_cap = torch.sqrt(alpha.clamp(min=0.0))
    s_u = u_cap / u_cap.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    g_sim = u_cap * (g_alpha - (g_alpha * s_u).sum(dim=-1, keepdim=True))
    g_cap_analytic = float((g_sim * raw_sim).sum().item())

    eps = 1e-3
    sim_base = raw_sim * cap_t
    fd_sim = torch.zeros_like(raw_sim)
    for i in range(raw_sim.shape[0]):
        for j in range(raw_sim.shape[1]):
            sp = sim_base.clone()
            sm = sim_base.clone()
            sp[i, j] += eps
            sm[i, j] -= eps
            ap, _ = tsallis15_spherical_cap_probs(sp)
            am, _ = tsallis15_spherical_cap_probs(sm)
            fd_sim[i, j] = ((ap - am) * g_alpha).sum() / (2.0 * eps)
    rel_err_sim = float((g_sim - fd_sim).abs().max() / fd_sim.abs().max().clamp(min=1e-6))
    assert rel_err_sim < 1e-3, f"Tsallis-1.5 g_sim FD mismatch: rel_err={rel_err_sim}"

    eps_cap = 1e-2
    ap_c, _ = tsallis15_spherical_cap_probs(raw_sim * (float(cap_t) + eps_cap))
    am_c, _ = tsallis15_spherical_cap_probs(raw_sim * (float(cap_t) - eps_cap))
    fd_cap = float((((ap_c - am_c) * g_alpha).sum() / (2.0 * eps_cap)).item())
    rel_err_cap = abs(g_cap_analytic - fd_cap) / max(1e-6, abs(fd_cap))
    assert rel_err_cap < 1e-3, f"Tsallis-1.5 g_cap_temp FD mismatch: rel_err={rel_err_cap}"

    # 2. R1: Non-autonomous invariant (h_pt0, z_ctx_rep, tau_k) exact K_geo Cayley-Woodbury reversal
    h_pt0 = build_harmonic_unit_frame(32, 64, phase_seed=719, device=dev)
    z_ctx = build_harmonic_unit_frame(32, 64, phase_seed=727, device=dev)
    dt_geo = 1.0 / float(cfg.geo_steps)
    h_cur = h_pt0.clone()
    for k in range(cfg.geo_steps):
        u_k, v_k = pf.geo_gen(h_pt0, z_ctx, float(k) * dt_geo)
        h_cur = cayley_woodbury_step(h_cur, u_k, v_k, dt_geo)

    eye_2r = torch.eye(2 * pf.geo_gen.total_rank, dtype=torch.float32, device=dev)
    g_h = build_harmonic_unit_frame(32, 64, phase_seed=733, device=dev)
    for k in range(cfg.geo_steps - 1, -1, -1):
        u_k, v_k, _ = pf.geo_gen.forward_and_cache_for_bwd(h_pt0, z_ctx, float(k) * dt_geo)
        h_cur, g_h, _, _ = _invert_and_cayley_adjoint_halfstep(h_cur, u_k, v_k, dt_geo, g_h, eye_2r)
    max_rev_err = float((h_cur - h_pt0).abs().max().item())
    assert max_rev_err < 1e-5, f"K_geo Cayley reversal error too high: {max_rev_err}"

    # Bi-orthogonal scar_u / scar_v gauge (enforced by _biorth_uv_gauge_fwd & SphericalPoleGeodesicUpdater)
    from scar_field.cayley_geodesic import _biorth_uv_gauge_fwd
    su_eff, sv_eff = _biorth_uv_gauge_fwd(
        pf.geo_gen.scar_u, pf.geo_gen.scar_v, pf.geo_gen._biorth_fb_a, pf.geo_gen._biorth_fb_b
    )
    uv_dot = float((su_eff * sv_eff).sum(dim=-1).abs().max().item())
    assert uv_dot <= 1e-6, f"scar_u/scar_v orthogonality violated: {uv_dot}"


@torch.no_grad()
def test_pointflow_learn_step_ot_chamfer_watch_ops_and_persistence(tmp_path: Path) -> None:
    """Tests MPS learn_step_no_grad convergence, Chamfer-OT, R2 scaling, WATCH_OPS==[], and .sfield.scar/.scar."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    n_pts = 128
    cfg = ScarFieldPointFlowConfig(d_world=64, num_points=n_pts, num_poles=16, d_point=64, flow_steps=4, geo_steps=2)
    pf = ScarFieldPointFlow3D(cfg).to(dev)

    z_b = build_harmonic_unit_frame(2, 64, phase_seed=211, device=dev)
    t_torus = _make_canonical_3d_target("torus", num_points=n_pts, device=dev)
    t_cube = _make_canonical_3d_target("cube", num_points=n_pts, device=dev)
    x1_batch = torch.stack((t_torus, t_cube), dim=0)  # [2, N, 4]

    # Profile WATCH_OPS == [] on MPS during sample and learn_step_no_grad
    _ = pf.sample(z_b)
    _ = pf.learn_step_no_grad(x1_batch, z_b, match_chamfer_ot=True, async_mode=True)
    if MPS_AVAILABLE:
        watch_sample = _profile_watch_ops(lambda: pf.sample(z_b))
        watch_learn = _profile_watch_ops(
            lambda: pf.learn_step_no_grad(x1_batch, z_b, match_chamfer_ot=True, async_mode=True)
        )
        assert watch_sample == [], f"MPS sync/fallback WATCH_OPS in sample: {watch_sample}"
        assert watch_learn == [], f"MPS sync/fallback WATCH_OPS in learn_step_no_grad: {watch_learn}"

    # Train 20 steps with direct pairing & verify OT loss reduction and vel_cos rise
    m0 = pf.learn_step_no_grad(x1_batch, z_b, e8_lr=2.5e-2, pole_lr=2.5e-2, match_chamfer_ot=False, async_mode=False)
    for _ in range(18):
        pf.learn_step_no_grad(x1_batch, z_b, e8_lr=2.5e-2, pole_lr=2.5e-2, match_chamfer_ot=False, async_mode=True)
    m_end = pf.learn_step_no_grad(x1_batch, z_b, e8_lr=2.5e-2, pole_lr=2.5e-2, match_chamfer_ot=False, async_mode=False)
    assert m_end["loss_ot"] < m0["loss_ot"], f"Expected OT loss drop: {m0['loss_ot']} -> {m_end['loss_ot']}"
    assert m_end["vel_cos"] > m0["vel_cos"], f"Expected vel_cos rise: {m0['vel_cos']} -> {m_end['vel_cos']}"

    # R2 check: doubling batch/points does NOT collapse velocity update magnitude
    pf_small = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64, num_poles=8, d_point=64)).to(dev)
    pf_big = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=256, num_poles=8, d_point=64)).to(dev)
    z1 = build_harmonic_unit_frame(1, 64, phase_seed=307, device=dev)
    z4 = build_harmonic_unit_frame(4, 64, phase_seed=307, device=dev)
    x_small = _make_canonical_3d_target("torus", 64, dev).unsqueeze(0)
    x_big = _make_canonical_3d_target("torus", 256, dev).unsqueeze(0).expand(4, 256, 4)
    m_s0 = pf_small.learn_step_no_grad(x_small, z1, e8_lr=3e-2, match_chamfer_ot=False, async_mode=False)
    m_s1 = pf_small.learn_step_no_grad(x_small, z1, e8_lr=3e-2, match_chamfer_ot=False, async_mode=False)
    m_b0 = pf_big.learn_step_no_grad(x_big, z4, e8_lr=3e-2, match_chamfer_ot=False, async_mode=False)
    m_b1 = pf_big.learn_step_no_grad(x_big, z4, e8_lr=3e-2, match_chamfer_ot=False, async_mode=False)
    assert (m_b0["loss_ot"] - m_b1["loss_ot"]) > 0.05 * (m_s0["loss_ot"] - m_s1["loss_ot"])

    # Anneal to crystal_only & verify .sfield.scar mmap roundtrip + .scar export (R4)
    pf.anneal_to_crystal_only_(decay_alpha=1.0)
    ref_pts = pf.sample(z_b).cpu()
    ref_vel = pf.forward_velocity(
        torch.cat((pf.x0_s2.unsqueeze(0).expand(2, n_pts, 3).cpu(), torch.full((2, n_pts, 1), 0.5)), dim=-1).to(dev),
        z_b,
        torch.tensor([0.25, 0.75], device=dev),
    ).cpu()

    sf_path = tmp_path / "pf_test.sfield.scar"
    pf.save_packed_scar_container(sf_path)
    pf_loaded, ct = ScarFieldPointFlow3D.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        loaded_pts = pf_loaded.sample(z_b.cpu())
        loaded_vel = pf_loaded.forward_velocity(
            torch.cat((pf_loaded.x0_s2.unsqueeze(0).expand(2, n_pts, 3), torch.full((2, n_pts, 1), 0.5)), dim=-1),
            z_b.cpu(),
            torch.tensor([0.25, 0.75]),
        )
        vel_cos = float(torch.nn.functional.cosine_similarity(ref_vel.reshape(-1, 4), loaded_vel.reshape(-1, 4), dim=-1).mean())
        max_pt_diff = float((ref_pts - loaded_pts).abs().max())
        assert vel_cos >= 0.999, f"Expected export vel_cos >= 0.999, got {vel_cos}"
        assert max_pt_diff < 1e-4, f"Expected .sfield.scar sample max_diff < 1e-4, got {max_pt_diff}"
    finally:
        ct.close()

    for lname in ("cond_pole_e8", "vel_head_e8"):
        scar_p = tmp_path / f"{lname.replace('.', '_')}.scar"
        n_b = pf.export_e8_scar(lname, scar_p)
        assert n_b > 64
        with ScarMmapFile(scar_p, verify_crc=True) as mf:
            dec = mf.read_full()
            assert dec.ndim == 2 and np.isfinite(dec).all()

    _mps_cleanup()


@torch.no_grad()
def test_engine_chat_3d_coupling_golden_slice_o1_and_backward_compat(tmp_path: Path) -> None:
    """Tests ScarFieldEngine 3D chat synthesis, P_perp_lang invariance, abstained=None, O(1) state, & mmap compat."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")

    # 1. Backward compatibility: container WITHOUT point_flow_3d loads cleanly with point_flow_3d=None
    eng_no_pf = _make_small_engine(dev, enable_point_flow_3d=False, num_points=64)
    old_path = tmp_path / "legacy_no_pf.sfield.scar"
    eng_no_pf.save_packed_scar_container(old_path)
    eng_old_loaded, ct_old = ScarFieldEngine.load_packed_scar_mmap(old_path, verify_crc=True)
    try:
        assert eng_old_loaded.point_flow_3d is None
        assert eng_old_loaded.cfg.enable_point_flow_3d is False
    finally:
        ct_old.close()

    # 2. Attach PointFlow3D & verify assert_zero_legacy_modules + trainer updater reuse (R4)
    eng = _make_small_engine(dev, enable_point_flow_3d=False, num_points=64, golden_k_lang=4)
    pf = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64, num_poles=16, d_point=64, flow_steps=3))
    eng.attach_point_flow_3d(pf)
    eng.assert_zero_legacy_modules()

    trainer = eng.create_harmonic_native_trainer()
    pf._ensure_updaters()
    assert pf._e8_upds is not None
    assert pf._e8_upds["vel_head_e8"] is trainer.e8_updaters[id(pf.vel_head_e8)]
    del trainer

    # 3. GoldenSlice P_perp_lang cross-lingual invariance on synthesize_chat_3d_geometry
    u_lang = build_harmonic_unit_frame(4, 64, phase_seed=809, device=dev).T  # [64, 4] orthonormal cols? QR to be exact
    q_lang, _ = torch.linalg.qr(u_lang.cpu())
    eng.bus.register_buffer("golden_u_lang", q_lang[:, :4].to(dev), persistent=True)

    st_a = eng.init_state(batch_size=1, device=dev)
    st_b = eng.init_state(batch_size=1, device=dev)
    base_sem = build_harmonic_unit_frame(1, 64, phase_seed=911, device=dev)
    lang_shift = (q_lang[:, 0] * 0.45 - q_lang[:, 1] * 0.30).to(dev).unsqueeze(0)
    st_a.h_origin.copy_(project_rows_to_unit_sphere(base_sem))
    st_b.h_origin.copy_(project_rows_to_unit_sphere(base_sem + lang_shift))
    st_a.has_origin.fill_(True)
    st_b.has_origin.fill_(True)
    geom_a = eng.synthesize_chat_3d_geometry(st_a, apply_golden_slice=True)
    geom_b = eng.synthesize_chat_3d_geometry(st_b, apply_golden_slice=True)
    assert geom_a.shape == (1, 64, 4) and torch.isfinite(geom_a).all()
    assert float((geom_a - geom_b).abs().max()) < 1e-5, "Expected GoldenSlice P_perp_lang 3D invariance!"

    # 4. Live chat generate_reply(..., generate_3d_geometry=True) + O(1) KalmanBusState + abstention skip
    st_chat = eng.init_state(batch_size=1, device=dev)
    b0 = st_chat.total_state_bytes
    rep1 = eng.generate_reply("sphere", state=st_chat, max_new_bytes=4, require_world_support=False, generate_3d_geometry=True)
    assert rep1.state_bytes == b0
    assert rep1.abstained_0x00 is False
    assert rep1.geometry_3d is not None and rep1.geometry_3d.shape == (1, 64, 4)
    rep2 = eng.generate_reply("torus", state=st_chat, max_new_bytes=4, require_world_support=False, generate_3d_geometry=True)
    assert rep2.state_bytes == b0  # Strict O(1) delta_bytes == 0

    # Force abstained_0x00=True via high vacuum_kappa & zero world support
    eng.head.vacuum_kappa = 0.99
    rep_abs = eng.generate_reply("unknown xyzzy", max_new_bytes=4, require_world_support=True, generate_3d_geometry=True)
    assert rep_abs.abstained_0x00 is True
    assert rep_abs.geometry_3d is None
    eng.head.vacuum_kappa = 0.18

    # 5. Save & mmap-load engine WITH point_flow_3d
    pf_path = tmp_path / "engine_with_pf.sfield.scar"
    eng.save_packed_scar_container(pf_path)
    eng_loaded, ct_pf = ScarFieldEngine.load_packed_scar_mmap(pf_path, verify_crc=True)
    try:
        assert eng_loaded.point_flow_3d is not None
        g_orig = eng.synthesize_chat_3d_geometry(st_a).cpu()
        st_cpu = eng_loaded.init_state(batch_size=1, device="cpu")
        st_cpu.h_origin.copy_(st_a.h_origin.cpu())
        st_cpu.has_origin.fill_(True)
        g_load_same = eng_loaded.synthesize_chat_3d_geometry(st_cpu)
        assert g_load_same.shape == (1, 64, 4) and torch.isfinite(g_load_same).all()
        assert float((g_orig - g_load_same).abs().max()) < 1e-5
    finally:
        ct_pf.close()

    _mps_cleanup()


# ---------------------------------------------------------------------------
# Feature #11 Tests: Zero-Sync TelemetryCollector & Colab CLI Wiring
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_telemetry_modes_and_mps_watch_ops() -> None:
    """Tests off/strided_async/per_step_full recording schedules, flag cleanup, and MPS WATCH_OPS==[]."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    eng = _make_small_engine(dev, enable_mos=True, num_macro_cycles=1)
    trainer = eng.create_harmonic_native_trainer(vernier_bits=4, fast_scar_rank=0)
    bx = torch.randint(32, 122, (2, 24), dtype=torch.long, device=dev)

    # Mode: off
    tel_off = TelemetryCollector(TelemetryConfig(mode="off"))
    trainer.telemetry = tel_off
    for _ in range(2):
        trainer.step_batch_(bx, async_mode=True)
    assert tel_off.flush_to_host()["count"] == 0
    assert eng.bus.collect_telemetry is False and eng.frontend.collect_telemetry is False

    # Mode: strided_async(stride=2) over 5 steps (0..4 -> [0, 2, 4])
    trainer.step_count = 0
    tel_str = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=2, ring_capacity=32))
    trainer.telemetry = tel_str
    for _ in range(5):
        trainer.step_batch_(bx, async_mode=True)
    fl = tel_str.flush_to_host()
    assert fl["steps"] == [0, 2, 4], f"Expected [0, 2, 4], got {fl['steps']}"
    assert eng.bus.collect_telemetry is False

    # Mode: per_step_full over 2 steps -> [0, 1]
    trainer.step_count = 0
    tel_full = TelemetryCollector(TelemetryConfig(mode="per_step_full", ring_capacity=32))
    trainer.telemetry = tel_full
    for _ in range(2):
        trainer.step_batch_(bx, async_mode=True)
    assert tel_full.flush_to_host()["steps"] == [0, 1]

    # MPS profiler WATCH_OPS == [] check inside step_batch_ with active full telemetry
    if MPS_AVAILABLE:
        trainer.step_count = 0
        trainer.telemetry = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1, ring_capacity=16))
        trainer.step_batch_(bx, async_mode=True)  # warmup lazy ring allocation
        watch = _profile_watch_ops(lambda: trainer.step_batch_(bx, async_mode=True))
        assert watch == [], f"MPS sync/fallback WATCH_OPS in step_batch_ (per_step_full): {watch}"

    _mps_cleanup()


@torch.no_grad()
def test_telemetry_ring_wrap_around_overflow_and_snapshot() -> None:
    """Tests chronological wrap-around, dropped_overflow accounting, and non-destructive snapshot_dict."""
    dev = torch.device("cpu")
    eng = _make_small_engine(dev)
    trainer = eng.create_harmonic_native_trainer()
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", ring_capacity=4))
    trainer.telemetry = tel
    bx = torch.randint(32, 122, (2, 24), dtype=torch.long, device=dev)

    # 0, 1, 2 -> partial flush
    for _ in range(3):
        trainer.step_batch_(bx, async_mode=True)
    f1 = tel.flush_to_host()
    assert f1["steps"] == [0, 1, 2] and f1["dropped_overflow"] == 0

    # 3, 4, 5 -> wraps around slot 3 -> 0 -> 1
    for _ in range(3):
        trainer.step_batch_(bx, async_mode=True)
    snap = tel.snapshot_dict(last_n=3)
    assert snap["steps"] == [3, 4, 5]
    f2 = tel.flush_to_host()  # snapshot_dict must be non-destructive!
    assert f2["steps"] == [3, 4, 5] and f2["dropped_overflow"] == 0

    # 6..11 (6 steps > capacity 4) -> keeps [8, 9, 10, 11], dropped_overflow == 2
    for _ in range(6):
        trainer.step_batch_(bx, async_mode=True)
    f3 = tel.flush_to_host()
    assert f3["steps"] == [8, 9, 10, 11]
    assert f3["dropped_overflow"] == 2
    assert tel.flush_to_host()["count"] == 0


@torch.no_grad()
def test_telemetry_four_planes_finite_and_stage_transitions() -> None:
    """Tests all 4 telemetry planes across phase0 -> upshift(8,4) -> crystal_only anneal with MoS & Scouts & uscar."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    eng = _make_small_engine(dev, enable_mos=True)
    eng.bus.uscar_store.mint_zero_sgd_rrr(
        "doc1",
        "d1",
        build_harmonic_unit_frame(4, 64, phase_seed=401, device=dev),
        build_harmonic_unit_frame(4, 64, phase_seed=409, device=dev),
        rank=4,
    )
    trainer = eng.create_harmonic_native_trainer(vernier_bits=4, fast_scar_rank=0)
    scouts = System1CorpusScoutFleet(oversample_factor=2)
    tel = TelemetryCollector(TelemetryConfig(mode="per_step_full", ring_capacity=32))
    trainer.telemetry = tel
    trainer._scout_fleet_ref = scouts

    cand = torch.randint(32, 122, (4, 32), dtype=torch.long, device=dev)
    bx, _, _ = scouts.select_frontier_batch(eng, cand, 2, sync_telemetry=False)

    tel.set_stage("phase0_pretrain")
    trainer.step_batch_(bx, async_mode=True)

    tel.set_stage("foundation")
    trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=4)
    trainer.step_batch_(bx, async_mode=True)

    tel.set_stage("crystal_only")
    tel.mark_event("flush")
    trainer.anneal_to_crystal_only_(batches=[bx], decay_alpha=1.0)

    out = tel.flush_to_host()
    assert out["steps"] == [0, 1, 2]
    p1 = out["planes"]["model_reflex"]
    p2 = out["planes"]["crystals_scars"]
    p3 = out["planes"]["waves_bus"]
    p4 = out["planes"]["annealing"]

    for pname, pdict in (("p1", p1), ("p2", p2), ("p3", p3), ("p4", p4)):
        for k, vals in pdict.items():
            arr = np.asarray(vals, dtype=np.float32)
            assert np.isfinite(arr).all(), f"Non-finite telemetry in {pname}.{k}: {vals}"

    # E8 histogram sums to 1.0, hypersphere norm error < 1e-4, stage & gear transitions tracked
    for h_row in p2["e8_hist"]:
        assert abs(sum(h_row) - 1.0) < 1e-4, f"E8 histogram sum != 1.0: {h_row}"
    assert max(p3["h_form_norm_err"]) < 1e-4
    assert max(p3["h_world_norm_err"]) < 1e-4
    assert p4["anneal_stage"] == [0.0, 1.0, 3.0]
    assert p4["vernier_bits"] == [4.0, 8.0, 4.0]
    assert p4["fast_scar_rank"] == [0.0, 4.0, 0.0]
    assert int(p4["event_flags"][2]) & 2 == 2
    assert len(out["mos_domain_names"]) == 4

    _mps_cleanup()


def test_colab_train_dry_run_with_telemetry_cli(tmp_path: Path) -> None:
    """Runs colab_train --dry-run with strided_async telemetry & JSONL output on MPS/CPU."""
    out_dir = tmp_path / "colab_out"
    res_json = tmp_path / "report.json"
    jsonl_path = tmp_path / "telemetry.jsonl"
    dev_flag = "mps" if MPS_AVAILABLE else "cpu"

    _mps_cleanup()
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "colab_train_scar_field_v11_harmonic_tabula_rasa.py"),
        "--dry-run",
        "--device",
        dev_flag,
        "--skip-wikimedia",
        "--out-dir",
        str(out_dir),
        "--results-json",
        str(res_json),
        "--telemetry-mode",
        "strided_async",
        "--telemetry-stride",
        "1",
        "--telemetry-jsonl",
        str(jsonl_path),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"colab_train failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "DONE.flag").exists()

    status = json.loads((out_dir / "status_v11_1.json").read_text(encoding="utf-8"))
    assert "telemetry" in status and "model_reflex" in status["telemetry"]

    lines = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 2
    assert any(ln["phase"] == "phase0_pretrain" for ln in lines)

    report = json.loads(res_json.read_text(encoding="utf-8"))
    assert "telemetry_snapshot" in report and report["telemetry_snapshot"]["count"] >= 1
    assert any(3.0 in ln["planes"]["annealing"]["anneal_stage"] for ln in lines), (
        f"Expected crystal_only stage=3.0 in telemetry.jsonl: {lines}"
    )
    snap_ann = report["telemetry_snapshot"]["planes"]["annealing"]
    assert 3.0 in snap_ann["anneal_stage"], f"Expected crystal_only stage=3.0 in snapshot: {snap_ann}"
    idx_co = snap_ann["anneal_stage"].index(3.0)
    assert snap_ann["vernier_bits"][idx_co] == 4.0
    assert snap_ann["fast_scar_rank"][idx_co] == 0.0
    assert (int(snap_ann["event_flags"][idx_co]) & 2) == 2

    _mps_cleanup()


@torch.no_grad()
def test_pointflow_custom_attach_roundtrip_and_order2_updater_sharing(tmp_path: Path) -> None:
    """Regression test for Fix 1 (custom attach_point_flow_3d mmap roundtrip) & Fix 3 (Order 2 updater sharing)."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")

    # Fix 1: Default engine (num_points=1024, num_poles=16, scar_rank=8) + custom PointFlow (64, 8, 4)
    eng = ScarFieldEngine(ScarFieldConfig(d_world=64, enable_point_flow_3d=False)).to(dev)
    pf_custom = ScarFieldPointFlow3D(
        ScarFieldPointFlowConfig(d_world=64, num_points=64, num_poles=8, scar_rank=4, flow_steps=3)
    )
    eng.attach_point_flow_3d(pf_custom)
    assert eng.cfg.point_flow_num_points == 64
    assert eng.cfg.point_flow_num_poles == 8
    assert eng.cfg.point_flow_scar_rank == 4

    p1 = tmp_path / "custom_pf.sfield.scar"
    eng.save_packed_scar_container(p1)
    eng_l, ct1 = ScarFieldEngine.load_packed_scar_mmap(p1, verify_crc=True)
    try:
        assert eng_l.point_flow_3d is not None
        assert eng_l.point_flow_3d.cfg == pf_custom.cfg
        st_d = eng.init_state(1, dev)
        st_d.h_origin.copy_(build_harmonic_unit_frame(1, 64, phase_seed=11, device=dev))
        st_d.has_origin.fill_(True)
        g_orig = eng.synthesize_chat_3d_geometry(st_d).cpu()

        st_c = eng_l.init_state(1, "cpu")
        st_c.h_origin.copy_(st_d.h_origin.cpu())
        st_c.has_origin.fill_(True)
        g_load = eng_l.synthesize_chat_3d_geometry(st_c)
        assert g_load.shape == (1, 64, 4) and torch.isfinite(g_load).all()
        assert float((g_orig - g_load).abs().max()) < 1e-4
    finally:
        ct1.close()

    # Fix 3: Order 2 (pf.learn_step_no_grad -> Trainer(eng) -> pf.learn_step_no_grad -> anneal -> save/load)
    eng2 = _make_small_engine(dev, enable_point_flow_3d=False, num_points=64)
    pf2 = ScarFieldPointFlow3D(ScarFieldPointFlowConfig(d_world=64, num_points=64, num_poles=8, d_point=64))
    eng2.attach_point_flow_3d(pf2)
    x1 = _make_canonical_3d_target("torus", num_points=64, device=dev).unsqueeze(0)
    zw = build_harmonic_unit_frame(1, 64, phase_seed=29, device=dev)

    pf2.learn_step_no_grad(x1, zw, match_chamfer_ot=False, async_mode=True)
    trainer = eng2.create_harmonic_native_trainer()
    assert pf2._e8_upds is not None and pf2._pole_upds is not None
    for k, lyr in pf2._named_e8_layers().items():
        assert pf2._e8_upds[k] is trainer.e8_updaters[id(lyr)]
    for pname, pparam in (
        ("scar_poles", pf2.geo_gen.scar_poles),
        ("scar_u", pf2.geo_gen.scar_u),
        ("scar_v", pf2.geo_gen.scar_v),
    ):
        assert pf2._pole_upds[pname] is trainer.pole_updaters[id(pparam)]

    pf2.learn_step_no_grad(x1, zw, match_chamfer_ot=False, async_mode=True)
    trainer.anneal_to_crystal_only_(decay_alpha=1.0)
    for k in pf2._named_e8_layers():
        assert pf2._e8_upds[k].forward_mode == "crystal_only"

    ref_pts = pf2.sample(zw).cpu()
    p2 = tmp_path / "order2_pf.sfield.scar"
    eng2.save_packed_scar_container(p2)
    eng2_l, ct2 = ScarFieldEngine.load_packed_scar_mmap(p2, verify_crc=True)
    try:
        assert eng2_l.point_flow_3d is not None
        got_pts = eng2_l.point_flow_3d.sample(zw.cpu())
        assert float((ref_pts - got_pts).abs().max()) < 1e-4
    finally:
        ct2.close()

    _mps_cleanup()


@torch.no_grad()
def test_pointflow_learn_step_extreme_x1_targets_finite() -> None:
    """Regression test for Fix 2: +-FLT_MAX / +-1e20 x_1_target must keep metrics & cap_temp finite."""
    fmax = float(torch.finfo(torch.float32).max)
    devs = [torch.device("cpu")] + ([torch.device("mps")] if MPS_AVAILABLE else [])
    for dev in devs:
        for match_ot in (False, True):
            for val in (fmax, -fmax, 1e20, -1e20):
                pf = ScarFieldPointFlow3D(
                    ScarFieldPointFlowConfig(d_world=64, num_points=32, num_poles=8, d_point=64)
                ).to(dev)
                x1 = torch.full((1, 32, 4), val, dtype=torch.float32, device=dev)
                zw = build_harmonic_unit_frame(1, 64, phase_seed=41, device=dev)
                m = pf.learn_step_no_grad(x1, zw, match_chamfer_ot=match_ot, async_mode=False)
                for mk, mv in m.items():
                    assert math.isfinite(float(mv)), f"Non-finite {mk}={mv} on {dev} val={val} ot={match_ot}"
                for pname, pval in pf.named_parameters():
                    assert torch.isfinite(pval).all(), f"Non-finite param {pname} on {dev} val={val} ot={match_ot}"
    _mps_cleanup()


@torch.no_grad()
def test_telemetry_e8_hist_shared_crystal_and_block64_layers() -> None:
    """Regression test for Fix 4: e8_hist sums to 1.0 on shared-crystal & Block64KalmanE8Updater layers."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    bx = torch.randint(32, 122, (2, 24), dtype=torch.long, device=dev)

    # 1. Mixed UVV + shared-crystal layer in strided_async round-robin
    eng_mix = _make_small_engine(dev, num_macro_cycles=2)
    assert eng_mix.extra_flows is not None
    eng_mix.extra_flows[0].gen_form.base_e8.bind_shared_e8_crystal(eng_mix.flow_percept.gen_form.base_e8)
    tr_mix = eng_mix.create_harmonic_native_trainer()
    tel_mix = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=1, ring_capacity=64))
    tr_mix.telemetry = tel_mix
    for _ in range(len(tr_mix.e8_updaters)):
        tr_mix.step_batch_(bx, async_mode=True)
    fl_mix = tel_mix.flush_to_host()
    for idx, row in enumerate(fl_mix["planes"]["crystals_scars"]["e8_hist"]):
        assert abs(sum(row) - 1.0) < 1e-3, f"Shared-crystal round-robin e8_hist[{idx}] != 1.0: {row}"

    # 2. Pure Block64KalmanE8Updater engine (unfrozen layers) + MPS WATCH_OPS == []
    eng_b64 = _make_small_engine(dev, num_macro_cycles=1)
    tr_b64 = eng_b64.create_harmonic_native_trainer(use_unified_voronoi_vernier=False)
    tel_b64 = TelemetryCollector(TelemetryConfig(mode="per_step_full", ring_capacity=16))
    tr_b64.telemetry = tel_b64
    tr_b64.step_batch_(bx, async_mode=True)
    if MPS_AVAILABLE:
        watch_b64 = _profile_watch_ops(lambda: tr_b64.step_batch_(bx, async_mode=True))
        assert watch_b64 == [], f"MPS sync/fallback WATCH_OPS in Block64+telemetry: {watch_b64}"
    fl_b64 = tel_b64.flush_to_host()
    for idx, row in enumerate(fl_b64["planes"]["crystals_scars"]["e8_hist"]):
        assert abs(sum(row) - 1.0) < 1e-3, f"Block64-only e8_hist[{idx}] != 1.0: {row}"

    _mps_cleanup()

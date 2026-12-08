"""Unit and invariant test suite for `scar_lean/` (Zero-Autograd, Zero-Sync, Zero-Gaussian, O(1) SCache)."""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from scar_lean import (
    LeanMoSCayleyFlow,
    LeanPoleGeodesicUpdater,
    LeanSCacheBus,
    LeanSCacheState,
    LeanScarConfig,
    LeanScarEngine,
    LeanScarTrainer,
    build_canonical_e8_lut256,
    build_harmonic_unit_frame,
    cayley_woodbury_step,
    chunkwise_wy_forward,
    initialize_lean_spectral_,
    invert_and_cayley_adjoint_halfstep,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    rational_c1_ternary_riemannian_pullback,
    tsallis15_fy_and_probs,
)
from tests.e2e_bottlenecks.conftest import (
    profile_watch_ops_dispatch,
    scan_all_active_paths_for_syncs,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_facades,
)


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_harmonic_tensor(shape: tuple[int, ...], seed_phase: float = 0.37, device: str | torch.device = "cpu") -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    idx = torch.arange(n, dtype=torch.float32, device=device)
    vals = torch.cos(idx * 1.6180339887 + seed_phase) + 0.5 * torch.sin(idx * 0.7548776662 - seed_phase)
    return vals.reshape(shape)


def _make_utf8_batch(bsz: int, seq_len: int, device: str | torch.device = "cpu") -> torch.Tensor:
    phrases = [
        b"\x02User: What is 2+2?\n\x03Assistant: 4\x04\n",
        b"\x02User: Qual a capital de Portugal?\n\x03Assistant: Lisboa\x04\n",
    ]
    rows = []
    for b in range(bsz):
        src = phrases[b % len(phrases)]
        rep = (src * ((seq_len // len(src)) + 2))[:seq_len]
        rows.append(list(rep))
    return torch.tensor(rows, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# 1. Config, Package & Static-AST Invariants
# ---------------------------------------------------------------------------

def test_config_validation_rejects_invalid_dims_and_ranks() -> None:
    with pytest.raises(ValueError):
        LeanScarConfig(d_model=65)
    with pytest.raises(ValueError):
        LeanScarConfig(d_bus=64, num_heads=3)
    with pytest.raises(ValueError):
        LeanScarConfig(num_cycles=0)
    with pytest.raises(ValueError):
        LeanScarConfig(wy_chunk_size=24)
    with pytest.raises(ValueError):
        LeanScarConfig(base_rank=6, top_k_experts=1, expert_scar_rank=4)


def test_engine_zero_legacy_modules_and_requires_grad_false() -> None:
    eng = LeanScarEngine(LeanScarConfig(), device="cpu")
    eng.assert_zero_legacy_modules()
    params = list(eng.parameters())
    assert len(params) > 0
    assert all(not p.requires_grad for p in params)

    eng.add_module("_illegal_probe", nn.Linear(8, 8))
    with pytest.raises(AssertionError, match="Forbidden pre-scar legacy module"):
        eng.assert_zero_legacy_modules()


def test_static_ast_zero_sync_autograd_gaussian_legacy() -> None:
    root = Path(__file__).resolve().parents[1]
    lean_dir = root / "scar_lean"
    this_file = Path(__file__).resolve()
    assert scan_all_active_paths_for_syncs([lean_dir]) == []
    assert scan_files_for_autograd([lean_dir, this_file]) == []
    assert scan_files_for_gaussians([lean_dir, this_file]) == []
    assert scan_files_for_legacy_facades([lean_dir]) == []


# ---------------------------------------------------------------------------
# 2. Sterbenz-Dekker 2^E, Gosset E8 & C^1 Rational Ternary Pullback
# ---------------------------------------------------------------------------

def test_sterbenz_2e_extremes_and_zero_preservation() -> None:
    x_hi = _make_harmonic_tensor((2, 64), seed_phase=0.19) * 1e20
    x_lo = _make_harmonic_tensor((2, 64), seed_phase=0.41) * 1e-20
    x_sub = torch.full((2, 64), 1e-40, dtype=torch.float32)
    x_zero = torch.zeros((2, 64), dtype=torch.float32)
    x_nzero = -torch.zeros((2, 64), dtype=torch.float32)

    for lbl, t in (("1e20", x_hi), ("1e-20", x_lo), ("1e-40", x_sub)):
        u = project_rows_to_unit_sphere(t)
        assert bool(torch.isfinite(u).all()), f"Non-finite output for {lbl}"
        assert float((u.norm(dim=-1) - 1.0).abs().amax()) < 1e-5
    for z in (x_zero, x_nzero):
        uz = project_rows_to_unit_sphere(z)
        assert float(uz.abs().amax()) == 0.0


def test_e8_lut256_and_c1_rational_ternary_tangent_orthogonality() -> None:
    lut = build_canonical_e8_lut256("cpu")
    assert lut.shape == (256, 8)
    assert float(lut[0].abs().amax()) == 0.0

    w = build_harmonic_unit_frame(8, 64, phase_seed=77, device="cpu")
    wq, wi8 = quantize_ternary_pure(w)
    assert wi8.dtype == torch.int8
    assert set(int(v) for v in wi8.unique().tolist()).issubset({-1, 0, 1})

    grad_q = _make_harmonic_tensor((8, 64), seed_phase=0.91)
    g_w = rational_c1_ternary_riemannian_pullback(grad_q, w)
    assert bool(torch.isfinite(g_w).all())
    dot = (g_w * w).sum(dim=-1)
    assert float(dot.abs().amax()) < 1e-5


# ---------------------------------------------------------------------------
# 3. SCache O(1) Memory Invariance & Chunkwise WY Parity
# ---------------------------------------------------------------------------

def test_scache_o1_bytes_and_sequential_parity() -> None:
    eng = LeanScarEngine(LeanScarConfig(d_model=64, d_bus=64, d_key=64, wy_chunk_size=16), device="cpu")
    byte_sizes = []
    for seq_t in (1, 32, 64, 128, 512, 2048):
        bx = _make_utf8_batch(1, seq_t, device="cpu")
        with torch.no_grad():
            sc, st, aux = eng.forward_sequence(bx, state=eng.init_state(1))
        assert sc.shape == (1, seq_t, 256)
        assert bool(torch.isfinite(sc).all())
        assert "max_w_cos" in aux and aux["max_w_cos"].shape == (1, seq_t)
        assert isinstance(st.total_state_bytes, int)
        byte_sizes.append(st.total_state_bytes)
    assert len(set(byte_sizes)) == 1 and byte_sizes[0] > 64

    # Verify Chunkwise WY matches sequential Widrow-Hoff recurrence
    bsz, seq_t, g_cnt, d_sub, d_key = 2, 25, 4, 16, 64
    q = project_rows_to_unit_sphere(_make_harmonic_tensor((bsz, seq_t, d_key), seed_phase=0.1))
    k = project_rows_to_unit_sphere(_make_harmonic_tensor((bsz, seq_t, d_key), seed_phase=0.2))
    v = project_rows_to_unit_sphere(_make_harmonic_tensor((bsz, seq_t, g_cnt, d_sub), seed_phase=0.3))
    beta = (_make_harmonic_tensor((bsz, seq_t, g_cnt), seed_phase=0.4).abs() * 0.4).clamp(0.0, 0.95)
    out_wy, w_wy = chunkwise_wy_forward(q, k, v, beta, chunk_size=16)

    w_seq = torch.zeros(bsz, g_cnt, d_sub, d_key, dtype=torch.float32)
    outs = []
    for t in range(seq_t):
        q_t = q[:, t, :].unsqueeze(1).unsqueeze(2)
        k_t = k[:, t, :].unsqueeze(1).unsqueeze(2)
        o_t = torch.matmul(q_t, w_seq.transpose(-2, -1)).squeeze(2)
        outs.append(o_t)
        pred_t = torch.matmul(k_t, w_seq.transpose(-2, -1)).squeeze(2)
        err_t = v[:, t, :, :] - pred_t
        u_t = beta[:, t, :].unsqueeze(-1) * err_t
        w_seq = w_seq + torch.matmul(u_t.unsqueeze(-1), k_t)
    out_seq = torch.stack(outs, dim=1)
    assert float((out_wy - out_seq).abs().amax()) < 1e-5
    assert float((w_wy - w_seq).abs().amax()) < 1e-5


def test_scache_causal_state_persists_across_t2048_prefix() -> None:
    eng = LeanScarEngine(LeanScarConfig(), device="cpu")
    bx_long = _make_utf8_batch(1, 2048, device="cpu")
    bx_probe = _make_utf8_batch(1, 32, device="cpu")
    with torch.no_grad():
        _, st2048, _ = eng.forward_sequence(bx_long, state=eng.init_state(1))
        sc_none, _, _ = eng.forward_sequence(bx_probe, state=None)
        sc_state, st_next, _ = eng.forward_sequence(bx_probe, state=st2048)
    assert st2048.total_state_bytes == st_next.total_state_bytes
    assert float((sc_state - sc_none).abs().amax()) > 1e-5


# ---------------------------------------------------------------------------
# 4. Reversible MoS Cayley Flow Exact 1x -dt Inversion
# ---------------------------------------------------------------------------

def test_mos_cayley_flow_reversibility_2d_and_pair() -> None:
    flow = LeanMoSCayleyFlow(64, num_experts=4, top_k_experts=1)
    u = project_rows_to_unit_sphere(_make_harmonic_tensor((4, 64), seed_phase=0.51))
    with torch.no_grad():
        y = flow(u)
        x_rec = flow.invert(y)
    assert float((x_rec - u).abs().amax()) < 1e-5

    hf = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 16, 64), seed_phase=0.61))
    hw = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 16, 64), seed_phase=0.71))
    bc = _make_harmonic_tensor((2, 16, 64), seed_phase=0.81) * 0.25
    ghf = _make_harmonic_tensor((2, 16, 64), seed_phase=0.91) * 0.1
    ghw = _make_harmonic_tensor((2, 16, 64), seed_phase=1.01) * 0.1
    with torch.no_grad():
        hf_out, hw_out = flow.forward_pair(hf, hw, bc)
        assert float((hf_out.norm(dim=-1) - 1.0).abs().amax()) < 1e-5
        assert float((hw_out.norm(dim=-1) - 1.0).abs().amax()) < 1e-5
        cred = flow.invert_and_local_credit(hf_out, hw_out, ghf, ghw, bc)
    assert float((cred["hf_in"] - hf).abs().amax()) < 1e-5
    assert float((cred["hw_in"] - hw).abs().amax()) < 1e-5


# ---------------------------------------------------------------------------
# 5. Active Learning from T=0, OOC 0x00 Separation & Edge Cases
# ---------------------------------------------------------------------------

def test_t0_active_learning_ooc_separation_and_param_updates() -> None:
    eng = LeanScarEngine(LeanScarConfig(), device="cpu")
    trn = LeanScarTrainer(eng)

    in_cone_b = b"\x02User: Todo Zirvon brilha azul. Cor?\n\x03Assistant: azul\x04\n"
    ooc_b = b"\x02User: Senha secreta offline Zqxwvkjhgf?\n\x03\x00"
    seq_t = 64
    bx = torch.full((2, seq_t), 32, dtype=torch.long)
    bx[0, : len(in_cone_b)] = torch.tensor(list(in_cone_b), dtype=torch.long)
    bx[1, : len(ooc_b)] = torch.tensor(list(ooc_b), dtype=torch.long)
    mx = torch.zeros((2, seq_t - 1), dtype=torch.float32)
    mx[0, : len(in_cone_b) - 1] = 1.0
    ooc_m = torch.zeros((2, seq_t), dtype=torch.float32)
    ooc_m[1, len(ooc_b) - 1] = 1.0

    named_before = {n: p.detach().clone() for n, p in eng.named_parameters()}
    cap_losses = []
    ooc_losses = []
    with torch.no_grad():
        for _ in range(18):
            m = trn.step_batch_(bx, target_loss_mask=mx, out_of_cone_mask=ooc_m)
            cap_losses.append(float(m["loss_cap"]))
            ooc_losses.append(float(m["loss_ooc"]))
            assert float(m["nan_inf_count"]) == 0.0
            assert float(m["max_norm_err"]) < 1e-4

        scores, _, aux = eng.forward_sequence(bx, state=eng.init_state(2))

    assert cap_losses[-1] < cap_losses[0]
    assert ooc_losses[-1] <= ooc_losses[0] + 1e-5
    changed = [n for n, p in eng.named_parameters() if float((p - named_before[n]).abs().amax()) > 0.0]
    assert len(changed) >= max(1, len(named_before) // 2)

    mw = aux["max_w_cos"]
    assert float(mw[0, : len(in_cone_b) - 1].mean()) > float(mw[1, len(ooc_b) - 1])
    _, probs, _ = tsallis15_fy_and_probs(scores[:, :-1, :], bx[:, 1:])
    assert bool(torch.isfinite(probs).all())


def test_t0_edge_cases_empty_single_clamped_and_zero_mask() -> None:
    eng = LeanScarEngine(LeanScarConfig(), device="cpu")
    trn = LeanScarTrainer(eng)

    bx0 = torch.zeros((2, 0), dtype=torch.long)
    s0, st0, _ = eng.forward_sequence(bx0, state=eng.init_state(2))
    assert s0.shape == (2, 0, 256) and isinstance(st0.total_state_bytes, int)

    bx1 = torch.full((2, 1), 65, dtype=torch.long)
    s1, _, _ = eng.forward_sequence(bx1, state=eng.init_state(2))
    assert s1.shape == (2, 1, 256) and bool(torch.isfinite(s1).all())

    bx_bad = torch.tensor([[-5, 0, 255, 300] * 4], dtype=torch.long)
    s_bad, _, _ = eng.forward_sequence(bx_bad, state=eng.init_state(1))
    assert s_bad.shape == (1, 16, 256) and bool(torch.isfinite(s_bad).all())

    bx = _make_utf8_batch(2, 32, device="cpu")
    mx_zero = torch.zeros((2, 31), dtype=torch.float32)
    m_z = trn.step_batch_(bx, target_loss_mask=mx_zero)
    assert float(m_z["loss_cap"]) == 0.0 and float(m_z["nan_inf_count"]) == 0.0

    # Verify spectral initialization hook works cleanly without errors
    initialize_lean_spectral_(eng, [bytes(_make_utf8_batch(1, 64, device="cpu")[0].tolist())])
    health = eng.numerical_health_check()
    assert float(health["nan_inf_count"]) == 0.0


# ---------------------------------------------------------------------------
# 6. MPS & CUDA Hardware Execution & Zero-Sync Verification
# ---------------------------------------------------------------------------

@pytest.mark.mps
def test_mps_zero_watch_ops_reversibility_and_learning() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    dev = torch.device("mps:0")
    try:
        eng = LeanScarEngine(LeanScarConfig(), device=dev)
        trn = LeanScarTrainer(eng)
        bx = _make_utf8_batch(2, 48, device=dev)
        st = eng.init_state(2)

        with torch.no_grad():
            _, hits_fwd = profile_watch_ops_dispatch(lambda: eng.forward_sequence(bx, state=st), dev=dev)
            assert hits_fwd == [], f"MPS forward WATCH_OPS: {hits_fwd}"

            losses = []
            for _ in range(12):
                m, hits_trn = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx), dev=dev)
                assert hits_trn == [], f"MPS trainer WATCH_OPS: {hits_trn}"
                losses.append(float(m["loss_cap"].detach().cpu()))
                assert float(m["nan_inf_count"].detach().cpu()) == 0.0
                assert float(m["max_norm_err"].detach().cpu()) < 1e-4
        assert losses[-1] < losses[0]

        u = project_rows_to_unit_sphere(_make_harmonic_tensor((4, 64), seed_phase=0.41, device=dev) * 1e20)
        assert float((u.norm(dim=-1) - 1.0).abs().amax()) < 1e-4
        flow = LeanMoSCayleyFlow(64, device=dev)
        with torch.no_grad():
            y = flow(u)
            x_rec = flow.invert(y)
        assert float((x_rec - u).abs().amax()) < 1e-5
    finally:
        del eng, trn, bx, st
        _cleanup_device(dev)


def test_cuda_zero_watch_ops_and_learning_when_available() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    dev = torch.device("cuda:0")
    eng = trn = bx = st = None
    eng_128 = trn_128 = bx_128 = st_128 = None
    eng_bf = trn_bf = bx_bf = st_bf = None
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    try:
        eng = LeanScarEngine(LeanScarConfig(), device=dev)
        trn = LeanScarTrainer(eng)
        bx = _make_utf8_batch(2, 48, device=dev)
        st = eng.init_state(2)
        with torch.no_grad():
            _, hits_fwd = profile_watch_ops_dispatch(lambda: eng.forward_sequence(bx, state=st), dev=dev)
            assert hits_fwd == [], f"CUDA forward WATCH_OPS: {hits_fwd}"
            losses = []
            for _ in range(12):
                m, hits_trn = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx), dev=dev)
                assert hits_trn == [], f"CUDA trainer WATCH_OPS: {hits_trn}"
                losses.append(float(m["loss_cap"].detach().cpu()))
                assert float(m["nan_inf_count"].detach().cpu()) == 0.0
                assert float(m["max_norm_err"].detach().cpu()) < 1e-4
        assert losses[-1] < losses[0]

        # Compact d_model=128, bsz=16 (num_heads=8, SINGLE_D_TILE=False Triton Cayley, TF32=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cfg_128 = LeanScarConfig(d_model=128, d_bus=128, d_key=128, num_heads=8)
        eng_128 = LeanScarEngine(cfg_128, device=dev)
        trn_128 = LeanScarTrainer(eng_128)
        bx_128 = _make_utf8_batch(16, 64, device=dev)
        st_128 = eng_128.init_state(16)
        with torch.no_grad():
            _, hits_128_fwd = profile_watch_ops_dispatch(
                lambda: eng_128.forward_sequence(bx_128, state=st_128), dev=dev
            )
            assert hits_128_fwd == [], f"CUDA d=128 forward WATCH_OPS: {hits_128_fwd}"
            losses_128 = []
            for _ in range(8):
                m128, hits_128 = profile_watch_ops_dispatch(lambda: trn_128.step_batch_(bx_128), dev=dev)
                assert hits_128 == [], f"CUDA d=128 trainer WATCH_OPS: {hits_128}"
                losses_128.append(float(m128["loss_cap"].detach().cpu()))
                assert float(m128["nan_inf_count"].detach().cpu()) == 0.0
                nerr_128 = float(m128["max_norm_err"].detach().cpu())
                assert math.isfinite(nerr_128) and nerr_128 < 1e-4
        assert losses_128[-1] < losses_128[0], f"CUDA d=128 loss failed to descend: {losses_128}"

        # bfloat16 d_model=128, bsz=16 step_batch_
        eng_bf = LeanScarEngine(cfg_128, device=dev).to(device=dev, dtype=torch.bfloat16)
        trn_bf = LeanScarTrainer(eng_bf)
        bx_bf = _make_utf8_batch(16, 64, device=dev)
        st_bf = eng_bf.init_state(16)
        with torch.no_grad():
            _, hits_bf_fwd = profile_watch_ops_dispatch(
                lambda: eng_bf.forward_sequence(bx_bf, state=st_bf), dev=dev
            )
            assert hits_bf_fwd == [], f"CUDA d=128 bfloat16 forward WATCH_OPS: {hits_bf_fwd}"
            losses_bf = []
            for _ in range(4):
                mbf, hits_bf = profile_watch_ops_dispatch(lambda: trn_bf.step_batch_(bx_bf), dev=dev)
                assert hits_bf == [], f"CUDA d=128 bfloat16 trainer WATCH_OPS: {hits_bf}"
                losses_bf.append(float(mbf["loss_cap"].detach().cpu()))
                assert float(mbf["nan_inf_count"].detach().cpu()) == 0.0
                nerr_bf = float(mbf["max_norm_err"].detach().cpu())
                assert math.isfinite(nerr_bf) and nerr_bf < 5e-2
        assert losses_bf[-1] < losses_bf[0], f"CUDA d=128 bfloat16 loss failed to descend: {losses_bf}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        del eng, trn, bx, st, eng_128, trn_128, bx_128, st_128, eng_bf, trn_bf, bx_bf, st_bf
        _cleanup_device(dev)


# ---------------------------------------------------------------------------
# 7. Iteration 2 Regression Tests (MoS Manifold, Adjoint FD, 2^E, 3D Mask)
# ---------------------------------------------------------------------------

def test_regression_mos_expert_uv_norm_invariance_and_single_param_descent() -> None:
    eng = LeanScarEngine(LeanScarConfig(num_experts=4, top_k_experts=1), device="cpu")
    trn = LeanScarTrainer(eng)
    bx = _make_utf8_batch(2, 48, device="cpu")
    with torch.no_grad():
        for _ in range(5):
            m = trn.step_batch_(bx)
            assert float(m["nan_inf_count"]) == 0.0
            assert float(m["max_norm_err"]) < 1e-5
        for gen in (eng.flow.gen_form, eng.flow.gen_world):
            for bank in (gen.expert_u_raw, gen.expert_a_raw, gen.expert_b_raw, gen.expert_poles):
                nrm = bank.norm(dim=-1)
                assert float((nrm - 1.0).abs().amax()) < 1e-5

        # Isolated single-parameter expert_u_raw descent check
        eng2 = LeanScarEngine(LeanScarConfig(num_experts=4, top_k_experts=1), device="cpu")
        trn2 = LeanScarTrainer(eng2)
        scores0, _, aux0 = eng2.forward_sequence(bx, state=None, adaptive_depth=True, cache_for_bwd=True)
        l0, probs0, _ = tsallis15_fy_and_probs(scores0[:, :-1, :], bx[:, 1:])
        surp_w = 1.0 + 3.0 * aux0["surprise"][:, 1:]
        loss0 = float((l0 * surp_w).sum() / surp_w.sum().clamp(min=1e-6))
        bwd = aux0["_bwd"]
        hc = bwd["head_cache"]
        n_pred = int(bx.shape[0] * (bx.shape[1] - 1))
        y_oh = torch.nn.functional.one_hot(bx[:, 1:], num_classes=256).float()
        tok_w = (surp_w / surp_w.mean().clamp(min=1e-6)).unsqueeze(-1)
        ds = ((probs0 - y_oh) * tok_w).reshape(n_pred, 256) * hc["temp"]
        mw = hc["mw_hat"]
        ghf_eff = torch.zeros_like(hc["hf_eff"])
        ghw_eff = torch.zeros_like(hc["hw_eff"])
        ghf_eff[:, :-1, :] = (ds @ hc["wf"]).reshape(bx.shape[0], bx.shape[1] - 1, 64) * mw[0]
        ghw_eff[:, :-1, :] = (ds @ hc["ww"]).reshape(bx.shape[0], bx.shape[1] - 1, 64) * mw[1]
        from scar_lean.model import equalize_state_bwd_2e

        ghf = equalize_state_bwd_2e(ghf_eff, hc["hf_eff"], hc["hf_inv_r"])
        ghw = equalize_state_bwd_2e(ghw_eff, hc["hw_eff"], hc["hw_inv_r"])
        ghf = ghf - (ghf * bwd["hf_cur"].float()).sum(dim=-1, keepdim=True) * bwd["hf_cur"].float()
        ghw = ghw - (ghw * bwd["hw_cur"].float()).sum(dim=-1, keepdim=True) * bwd["hw_cur"].float()
        f_cred = eng2.flow.invert_and_local_credit(
            bwd["hf_cur"], bwd["hw_cur"], ghf, ghw, bwd["bus_ctx"], step_mask=bwd["step_mask"]
        )
        g_u = f_cred["gen_form_grads"]["g_u_raw"]
        trn2.pole_updaters[id(eng2.flow.gen_form.expert_u_raw)].step_tangent_(g_u, lr=0.5)
        scores1, _, aux1 = eng2.forward_sequence(bx, state=None, adaptive_depth=True, cache_for_bwd=False)
        l1, _, _ = tsallis15_fy_and_probs(scores1[:, :-1, :], bx[:, 1:])
        sw1 = 1.0 + 3.0 * aux1["surprise"][:, 1:]
        loss1 = float((l1 * sw1).sum() / sw1.sum().clamp(min=1e-6))
        assert loss1 < loss0, f"expert_u_raw single-param step failed to descend: {loss0:.6f} -> {loss1:.6f}"


def test_regression_mos_expert_gamma_fd_parity_and_topk2_invert() -> None:
    for top_k in (1, 2):
        flow = LeanMoSCayleyFlow(64, num_experts=4, top_k_experts=top_k, expert_scar_rank=2, base_rank=4)
        hf = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 8, 64), seed_phase=0.13))
        hw = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 8, 64), seed_phase=0.29))
        bc = _make_harmonic_tensor((2, 8, 64), seed_phase=0.47) * 0.25
        ghf = _make_harmonic_tensor((2, 8, 64), seed_phase=0.61) * 0.2
        ghw = _make_harmonic_tensor((2, 8, 64), seed_phase=0.79) * 0.2

        with torch.no_grad():
            hf_out, hw_out = flow.forward_pair(hf, hw, bc)
            cred = flow.invert_and_local_credit(hf_out, hw_out, ghf, ghw, bc)
            assert float((cred["hf_in"] - hf).abs().amax()) < 1e-5
            assert float((cred["hw_in"] - hw).abs().amax()) < 1e-5

            eps = 3e-3
            for gen, key in ((flow.gen_form, "gen_form_grads"), (flow.gen_world, "gen_world_grads")):
                an_gam = cred[key]["g_gam"].clone()
                fd_gam = torch.zeros_like(an_gam)
                for idx in range(gen.expert_gamma.numel()):
                    orig = float(gen.expert_gamma[idx])
                    gen.expert_gamma[idx] = orig + eps
                    hp, wp = flow.forward_pair(hf, hw, bc)
                    gen.expert_gamma[idx] = orig - eps
                    hm, wm = flow.forward_pair(hf, hw, bc)
                    gen.expert_gamma[idx] = orig
                    fd_gam[idx] = float((((hp - hm) * ghf + (wp - wm) * ghw) / (2.0 * eps)).sum())
                abs_err = float((an_gam - fd_gam).abs().amax())
                rel_err = float((an_gam - fd_gam).abs().sum() / fd_gam.abs().sum().clamp(min=1e-6))
                assert float(fd_gam.abs().amax()) > 1e-6, f"Expected non-zero FD wrt expert_gamma (top_k={top_k})"
                assert abs_err < 2e-5 and rel_err < 2.5e-2, (
                    f"expert_gamma FD parity failed (top_k={top_k}, {key}): abs_err={abs_err}, rel_err={rel_err}"
                )


def test_regression_scache_reverse_wy_adjoint_with_has_prev_key() -> None:
    bus = LeanSCacheBus(64, 64, 64, 64, num_heads=4, wy_chunk_size=4, e8_scar_rank=4, device="cpu")
    st0 = bus.init_state(2)
    hf_pre = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 6, 64), seed_phase=0.11))
    hw_pre = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 6, 64), seed_phase=0.22))
    sur_pre = (_make_harmonic_tensor((2, 6), seed_phase=0.33).abs() * 0.7 + 0.25).clamp(0.0, 1.0)

    hf = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 10, 64), seed_phase=0.44))
    hw = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 10, 64), seed_phase=0.55))
    sur = (_make_harmonic_tensor((2, 10), seed_phase=0.66).abs() * 0.7 + 0.25).clamp(0.0, 1.0)
    gbus = _make_harmonic_tensor((2, 10, 64), seed_phase=0.77) * 0.2

    with torch.no_grad():
        _, st_carried, _, _ = bus.forward_sequence(hf_pre, hw_pre, sur_pre, state=st0, cache_for_bwd=False)
        assert bool(st_carried.has_prev_key.all())
        _, _, _, bwd_cache = bus.forward_sequence(hf, hw, sur, state=st_carried, cache_for_bwd=True)
        ghf_an, ghw_an, qkv_grads = bus.analytic_bwd(gbus, bwd_cache)

        eps = 1e-3

        def _obj(hf_in: torch.Tensor, hw_in: torch.Tensor) -> float:
            b_out, _, _, _ = bus.forward_sequence(hf_in, hw_in, sur, state=st_carried, cache_for_bwd=False)
            return float((b_out * gbus).sum())

        # Check hf[:, 0, :4], hw[:, 0, :4] (explicitly exercising t=0) and tau_base / gamma_scar
        for name, ref_t, an_t, coords in (
            ("hf", hf, ghf_an, [(0, 0, 0), (0, 0, 7), (1, 3, 12), (0, 9, 5)]),
            ("hw", hw, ghw_an, [(0, 0, 1), (1, 0, 9), (0, 4, 15), (1, 9, 3)]),
        ):
            fd_vals = []
            an_vals = []
            for b, t, d in coords:
                orig = float(ref_t[b, t, d])
                ref_t[b, t, d] = orig + eps
                lp = _obj(hf, hw)
                ref_t[b, t, d] = orig - eps
                lm = _obj(hf, hw)
                ref_t[b, t, d] = orig
                fd_vals.append((lp - lm) / (2.0 * eps))
                an_vals.append(float(an_t[b, t, d]))
            fd_vec = torch.tensor(fd_vals)
            an_vec = torch.tensor(an_vals)
            rel = float((fd_vec - an_vec).abs().sum() / fd_vec.abs().sum().clamp(min=1e-6))
            assert rel < 1e-2, f"SCache carried-state FD failed for {name}: rel={rel}"

        for pname, param, g_key in (
            ("tau_base", bus.qkv_e8.tau_base, "grad_tau"),
            ("gamma_scar", bus.qkv_e8.gamma_scar, "grad_gamma"),
        ):
            orig = float(param.data)
            param.data.fill_(orig + eps)
            lp = _obj(hf, hw)
            param.data.fill_(orig - eps)
            lm = _obj(hf, hw)
            param.data.fill_(orig)
            fd_s = (lp - lm) / (2.0 * eps)
            an_s = float(qkv_grads[g_key])
            rel_s = abs(fd_s - an_s) / max(1e-6, abs(fd_s))
            assert rel_s < 1e-2, f"SCache carried-state FD failed for {pname}: fd={fd_s}, an={an_s}, rel={rel_s}"


def test_regression_b_scar_pullback_axis_and_step_tangent_1e20() -> None:
    # (d) b_scar pullback orthogonality along dim=-1
    eng = LeanScarEngine(LeanScarConfig(), device="cpu")
    trn = LeanScarTrainer(eng)
    layer = eng.bus.qkv_e8
    assert layer.b_scar is not None
    grad_b = _make_harmonic_tensor(tuple(layer.b_scar.shape), seed_phase=0.53)
    g_b_raw = rational_c1_ternary_riemannian_pullback(grad_b, layer.b_scar.detach().float())
    dot_b = (g_b_raw * layer.b_scar.detach().float()).sum(dim=-1)
    assert float(dot_b.abs().amax()) < 1e-5
    upd = trn.e8_updaters[id(layer)]
    gn = upd.step_({"grad_b_t": grad_b})
    assert float(gn) > 0.0
    assert float((layer.b_scar.norm(dim=-1) - 1.0).abs().amax()) < 1e-5

    # (e) step_tangent_(1e20) non-zero unit-bounded update
    p = nn.Parameter(build_harmonic_unit_frame(4, 64, phase_seed=88, device="cpu"), requires_grad=False)
    pole_upd = LeanPoleGeodesicUpdater(p)
    g_huge = _make_harmonic_tensor((4, 64), seed_phase=0.37) * 1e20
    gn_huge = pole_upd.step_tangent_(g_huge, lr=0.05)
    assert math.isfinite(float(gn_huge)) and 0.0 < float(gn_huge) <= math.sqrt(4.0) + 1e-4
    assert float((p.norm(dim=-1) - 1.0).abs().amax()) < 1e-5


def test_regression_3d_cayley_step_mask_and_configs() -> None:
    # (f) 3D LeanMoSCayleyFlow with [B, T] step_mask
    flow = LeanMoSCayleyFlow(64)
    x3 = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 8, 64), seed_phase=0.27))
    sm = torch.ones((2, 8), dtype=torch.float32)
    sm[0, :3] = 0.0
    sm[1, 5:] = 0.0
    with torch.no_grad():
        y3 = flow(x3, step_mask=sm)
        x3_rec = flow.invert(y3, step_mask=sm)
    assert y3.shape == (2, 8, 64)
    assert float((x3_rec - x3).abs().amax()) < 1e-5
    assert float((y3[0, :3] - x3[0, :3]).abs().amax()) < 1e-6

    # (g) d_model=128, float16/bfloat16 step_batch_, enable_proper_time_phase=True, num_cycles=2, scar_rank=4
    for cfg in (
        LeanScarConfig(d_model=128, d_bus=128, d_key=128, enable_proper_time_phase=True),
        LeanScarConfig(num_cycles=2, scar_rank=4),
    ):
        eng = LeanScarEngine(cfg, device="cpu")
        assert eng.flow.total_rank == cfg.scar_rank
        assert len(eng.flows) == cfg.num_cycles
        trn = LeanScarTrainer(eng)
        bx = _make_utf8_batch(2, 32, device="cpu")
        with torch.no_grad():
            m0 = trn.step_batch_(bx)
            m1 = trn.step_batch_(bx)
            assert float(m0["nan_inf_count"]) == 0.0 and float(m1["nan_inf_count"]) == 0.0
            assert float(m1["max_norm_err"]) < 1e-4
            assert float(m1["loss_cap"]) < float(m0["loss_cap"])

    for dt in (torch.float16, torch.bfloat16):
        eng_dt = LeanScarEngine(LeanScarConfig(), device="cpu").to(dtype=dt)
        trn_dt = LeanScarTrainer(eng_dt)
        bx = _make_utf8_batch(2, 32, device="cpu")
        with torch.no_grad():
            m_dt = trn_dt.step_batch_(bx)
        assert float(m_dt["nan_inf_count"]) == 0.0
        assert float(m_dt["max_norm_err"]) < 5e-2


def test_regression_tsallis15_fy_pos_inf_and_extremes() -> None:
    devs: list[torch.device] = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps:0"))
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))

    for dev in devs:
        sc = None
        tgt = None
        sc_v1 = None
        tgt_v1 = None
        sc_dt = None
        tgt_dt = None
        try:
            sc = torch.zeros((10, 256), dtype=torch.float32, device=dev)
            tgt_vals = [5, 11, 3, 0, 10, 7, 3, 42, 9, 12]
            # 0: k=1 +inf at target
            sc[0, 5] = float("inf")
            # 1: k=4 +inf including target
            for idx in (2, 5, 11, 19):
                sc[1, idx] = float("inf")
            # 2: k=2 +inf, finite target
            sc[2, 1] = float("inf")
            sc[2, 9] = float("inf")
            # 3: k=1 +inf, all else -inf, -inf target
            sc[3, :] = float("-inf")
            sc[3, 4] = float("inf")
            # 4: all -inf
            sc[4, :] = float("-inf")
            # 5: NaN + +inf row
            sc[5, 7] = float("nan")
            sc[5, 8] = float("inf")
            # 6: all 1e20
            sc[6, :] = 1e20
            # 7: 1e20 at target, -1e20 elsewhere
            sc[7, :] = -1e20
            sc[7, 42] = 1e20
            # 8: all -1e20
            sc[8, :] = -1e20
            # 9: all 1e-40 subnormals
            sc[9, :] = 1e-40

            tgt = torch.tensor(tgt_vals, dtype=torch.long, device=dev)
            with torch.no_grad():
                if dev.type in ("mps", "cuda"):
                    (loss, probs, lam), hits = profile_watch_ops_dispatch(
                        lambda: tsallis15_fy_and_probs(sc, tgt), dev=dev
                    )
                    assert hits == [], f"tsallis15_fy_and_probs WATCH_OPS on {dev}: {hits}"
                else:
                    loss, probs, lam = tsallis15_fy_and_probs(sc, tgt)

            l_cpu = loss.detach().cpu()
            p_cpu = probs.detach().cpu()
            lam_cpu = lam.detach().cpu()

            # Case 0
            assert float(l_cpu[0]) == 0.0
            assert float(p_cpu[0, 5]) == 1.0
            assert bool(torch.isposinf(lam_cpu[0, 0]))
            # Case 1
            expected_k4 = (4.0 / 3.0) * (1.0 - 1.0 / math.sqrt(4.0))
            assert abs(float(l_cpu[1]) - expected_k4) < 1e-5
            for idx in (2, 5, 11, 19):
                assert abs(float(p_cpu[1, idx]) - 0.25) < 1e-6
            assert bool(torch.isposinf(lam_cpu[1, 0]))
            # Case 2
            assert abs(float(p_cpu[2, 1]) - 0.5) < 1e-6 and abs(float(p_cpu[2, 9]) - 0.5) < 1e-6
            assert float(p_cpu[2, 3]) == 0.0
            assert bool(torch.isposinf(lam_cpu[2, 0]))
            assert (not bool(torch.isnan(l_cpu[2]))) and bool(torch.isposinf(l_cpu[2]))
            # Case 3
            assert float(p_cpu[3, 4]) == 1.0
            assert bool(torch.isposinf(lam_cpu[3, 0]))
            assert (not bool(torch.isnan(l_cpu[3]))) and bool(torch.isposinf(l_cpu[3]))
            # Case 4
            assert abs(float(p_cpu[4].mean()) - (1.0 / 256.0)) < 1e-6
            assert abs(float(p_cpu[4].amax()) - (1.0 / 256.0)) < 1e-6
            assert abs(float(lam_cpu[4, 0]) + 2.0 / 16.0) < 1e-5
            assert abs(float(l_cpu[4]) - 1.25) < 1e-5
            # Case 5
            assert bool(torch.isnan(l_cpu[5]))
            assert bool(torch.isnan(p_cpu[5]).all())
            assert bool(torch.isnan(lam_cpu[5, 0]))
            # Case 6
            assert bool(torch.isfinite(l_cpu[6])) and abs(float(l_cpu[6]) - 1.25) < 1e-5
            assert abs(float(p_cpu[6].amax()) - (1.0 / 256.0)) < 1e-6
            # Case 7
            assert float(p_cpu[7, 42]) == 1.0
            assert abs(float(l_cpu[7]) - 0.0) < 1e-5
            # Case 8
            assert bool(torch.isfinite(l_cpu[8])) and abs(float(l_cpu[8]) - 1.25) < 1e-5
            # Case 9
            assert bool(torch.isfinite(l_cpu[9])) and bool(torch.isfinite(p_cpu[9]).all())
            assert abs(float(l_cpu[9]) - 1.25) < 1e-5

            # V=1 edge cases
            sc_v1 = torch.tensor([[float("inf")], [1e20], [float("-inf")]], dtype=torch.float32, device=dev)
            tgt_v1 = torch.zeros((3,), dtype=torch.long, device=dev)
            with torch.no_grad():
                l_v1, p_v1, _ = tsallis15_fy_and_probs(sc_v1, tgt_v1)
            assert float(l_v1.detach().cpu().abs().amax()) < 1e-6
            assert float((p_v1.detach().cpu() - 1.0).abs().amax()) < 1e-6

            # float16 and bfloat16
            base_fin = (_make_harmonic_tensor((256,), seed_phase=0.23, device=dev) * 1.5).float()
            for dt in (torch.float16, torch.bfloat16):
                sc_dt = torch.zeros((2, 256), dtype=dt, device=dev)
                sc_dt[0, 5] = float("inf")
                sc_dt[1, :] = base_fin.to(dt)
                tgt_dt = torch.tensor([5, 10], dtype=torch.long, device=dev)
                with torch.no_grad():
                    if dev.type in ("mps", "cuda"):
                        (l_dt, p_dt, _), hits_dt = profile_watch_ops_dispatch(
                            lambda: tsallis15_fy_and_probs(sc_dt, tgt_dt), dev=dev
                        )
                        assert hits_dt == [], f"tsallis15 {dt} WATCH_OPS on {dev}: {hits_dt}"
                    else:
                        l_dt, p_dt, _ = tsallis15_fy_and_probs(sc_dt, tgt_dt)
                assert float(l_dt[0].detach().cpu()) == 0.0
                assert float(p_dt[0, 5].detach().cpu()) == 1.0
                assert bool(torch.isfinite(l_dt[1].detach().cpu()))
                assert abs(float(p_dt[1].detach().cpu().sum()) - 1.0) < 1e-4
        finally:
            del sc, tgt, sc_v1, tgt_v1, sc_dt, tgt_dt
            _cleanup_device(dev)


# ---------------------------------------------------------------------------
# 8. Tier-5 Adversarial Gap Remediations & Boundary Matrix (G1-G6)
# ---------------------------------------------------------------------------

def _active_devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps:0"))
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    return devs


def test_tier5_g1_config_topk_autosplit_and_validation() -> None:
    cfg_k2 = LeanScarConfig(top_k_experts=2)
    assert cfg_k2.scar_rank == 8
    assert cfg_k2.base_rank == 4
    assert cfg_k2.expert_scar_rank == 2

    cfg_r4_k2 = LeanScarConfig(scar_rank=4, top_k_experts=2)
    assert cfg_r4_k2.scar_rank == 4
    assert cfg_r4_k2.base_rank == 2
    assert cfg_r4_k2.expert_scar_rank == 1

    cfg_r6_k2 = LeanScarConfig(scar_rank=6, top_k_experts=2)
    assert cfg_r6_k2.scar_rank == 6
    assert cfg_r6_k2.base_rank == 4
    assert cfg_r6_k2.expert_scar_rank == 1

    cfg_custom = LeanScarConfig(base_rank=2, expert_scar_rank=2, top_k_experts=1)
    assert cfg_custom.scar_rank == 4

    with pytest.raises(ValueError):
        LeanScarConfig(base_rank=6, expert_scar_rank=2, top_k_experts=2)
    with pytest.raises(ValueError):
        LeanScarConfig(scar_rank=2, top_k_experts=2)
    with pytest.raises(ValueError):
        LeanScarConfig(scar_rank=4, base_rank=3, expert_scar_rank=1, top_k_experts=2)


def test_tier5_g2_batch_zero_cpu_and_accelerator() -> None:
    for dev in _active_devices():
        eng = trn = bx0 = sc = st0 = st_out = m = None
        try:
            eng = LeanScarEngine(LeanScarConfig(), device=dev)
            trn = LeanScarTrainer(eng)
            st0 = eng.init_state(0, device=dev)
            assert st0.w_fast.shape == (0, 4, 16, 64)
            assert st0.k_prev.shape == (0, 64)
            assert st0.total_state_bytes == 0

            bx0 = torch.zeros((0, 32), dtype=torch.long, device=dev)
            if dev.type in ("mps", "cuda"):
                (sc, st_out, aux), hits_f = profile_watch_ops_dispatch(
                    lambda: eng.forward_sequence(bx0), dev=dev
                )
                assert hits_f == [], f"B=0 forward WATCH_OPS on {dev}: {hits_f}"
                m, hits_t = profile_watch_ops_dispatch(
                    lambda: trn.step_batch_(bx0), dev=dev
                )
                assert hits_t == [], f"B=0 trainer WATCH_OPS on {dev}: {hits_t}"
            else:
                sc, st_out, aux = eng.forward_sequence(bx0)
                m = trn.step_batch_(bx0)

            assert sc.shape == (0, 32, 256)
            assert aux["max_w_cos"].shape == (0, 32)
            assert aux["surprise"].shape == (0, 32)
            assert st_out.w_fast.shape == (0, 4, 16, 64)
            assert st_out.total_state_bytes == 0
            assert float(m["nan_inf_count"].detach().cpu()) == 0.0
            assert float(m["loss_cap"].detach().cpu()) == 0.0
        finally:
            del eng, trn, bx0, sc, st0, st_out, m
            _cleanup_device(dev)


def test_tier5_g4_cayley_1d_mask_and_adjoint_extremes() -> None:
    # G4a: 1D [B*T] step_mask on 3D [B, T, D] tensor across CPU & MPS/CUDA
    x3_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 8, 64), seed_phase=0.17))
    u3_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 8, 64, 2), seed_phase=0.29))
    v3_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 8, 64, 2), seed_phase=0.43))
    sm_1d_c = torch.tensor([(i % 2) for i in range(16)], dtype=torch.float32)
    y3_cpu = cayley_woodbury_step(x3_c, u3_c, v3_c, 0.25, step_mask=sm_1d_c)
    assert y3_cpu.shape == (2, 8, 64)
    assert float((y3_cpu.reshape(16, 64)[0::2] - x3_c.reshape(16, 64)[0::2]).abs().amax()) < 1e-6
    assert float((y3_cpu.norm(dim=-1) - 1.0).abs().amax()) < 1e-5

    # G4b: invert_and_cayley_adjoint_halfstep across subnormal 1e-40..1e38, 0.0, NaN, inf
    y_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 64), seed_phase=0.21))
    u_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 64, 2), seed_phase=0.33))
    v_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 64, 2), seed_phase=0.57))
    gy_base = _make_harmonic_tensor((2, 64), seed_phase=0.71)
    eye_c = torch.eye(4, dtype=torch.float32)

    idx_flat = torch.arange(128).reshape(2, 64)
    extremes = [
        ("normal", gy_base),
        ("1e-40", gy_base * 1e-40),
        ("1e-20", gy_base * 1e-20),
        ("1e20", gy_base * 1e20),
        ("1e38", (gy_base / gy_base.abs().amax()) * 1e38),
        ("0.0", torch.zeros_like(gy_base)),
        ("nan", torch.where(idx_flat == 0, float("nan"), gy_base)),
        ("inf", torch.where(idx_flat == 0, float("inf"), gy_base)),
    ]

    cpu_ref = {}
    for name, gy_in in extremes:
        xp_c, gx_c, gu_c, gv_c = invert_and_cayley_adjoint_halfstep(y_c, u_c, v_c, 0.25, gy_in, eye_c)
        assert bool(torch.isfinite(xp_c).all())
        assert bool(torch.isfinite(gx_c).all())
        assert bool(torch.isfinite(gu_c).all())
        assert bool(torch.isfinite(gv_c).all())
        if name == "1e-40":
            assert float(gx_c.abs().amax()) > 1e-42
            assert float(gu_c.abs().amax()) > 1e-44
        elif name == "0.0":
            assert float(gx_c.abs().amax()) == 0.0
            assert float(gu_c.abs().amax()) == 0.0
        cpu_ref[name] = (xp_c, gx_c, gu_c, gv_c)

    for dev in _active_devices():
        if dev.type == "cpu":
            continue
        x3_d = u3_d = v3_d = sm_d = y3_d = None
        y_d = u_d = v_d = eye_d = gy_d = None
        try:
            x3_d, u3_d, v3_d, sm_d = x3_c.to(dev), u3_c.to(dev), v3_c.to(dev), sm_1d_c.to(dev)
            y3_d, hits_3 = profile_watch_ops_dispatch(
                lambda: cayley_woodbury_step(x3_d, u3_d, v3_d, 0.25, step_mask=sm_d), dev=dev
            )
            assert hits_3 == [], f"cayley 1D mask WATCH_OPS on {dev}: {hits_3}"
            assert float((y3_d.detach().cpu() - y3_cpu).abs().amax()) < 1e-5

            y_d, u_d, v_d, eye_d = y_c.to(dev), u_c.to(dev), v_c.to(dev), eye_c.to(dev)
            for name, gy_in in extremes:
                gy_d = gy_in.to(dev)
                (xp_m, gx_m, gu_m, gv_m), hits_a = profile_watch_ops_dispatch(
                    lambda: invert_and_cayley_adjoint_halfstep(y_d, u_d, v_d, 0.25, gy_d, eye_d), dev=dev
                )
                assert hits_a == [], f"adjoint {name} WATCH_OPS on {dev}: {hits_a}"
                gx_mc, gu_mc, gv_mc = gx_m.detach().cpu(), gu_m.detach().cpu(), gv_m.detach().cpu()
                assert bool(torch.isfinite(xp_m.detach().cpu()).all())
                assert bool(torch.isfinite(gx_mc).all())
                assert bool(torch.isfinite(gu_mc).all())
                assert bool(torch.isfinite(gv_mc).all())

                _, gx_c, gu_c, gv_c = cpu_ref[name]
                if name == "0.0":
                    assert float(gx_mc.abs().amax()) == 0.0
                    assert float(gu_mc.abs().amax()) == 0.0
                    assert float(gv_mc.abs().amax()) == 0.0
                else:
                    if name == "1e-40":
                        assert float(gx_mc.abs().amax()) > 1e-42
                        assert float(gu_mc.abs().amax()) > 1e-44
                    rel_gx = float((gx_c - gx_mc).abs().amax() / gx_c.abs().amax().clamp(min=1e-45))
                    rel_gu = float((gu_c - gu_mc).abs().amax() / gu_c.abs().amax().clamp(min=1e-45))
                    rel_gv = float((gv_c - gv_mc).abs().amax() / gv_c.abs().amax().clamp(min=1e-45))
                    assert rel_gx < 1e-4, f"{dev} {name} rel_gx={rel_gx}"
                    tol_uv = 5e-3 if name == "1e-40" else 1e-4
                    assert rel_gu < tol_uv and rel_gv < tol_uv, f"{dev} {name} rel_gu={rel_gu} rel_gv={rel_gv}"
        finally:
            del x3_d, u3_d, v3_d, sm_d, y3_d, y_d, u_d, v_d, eye_d, gy_d
            _cleanup_device(dev)


def test_tier5_tsallis15_partial_neginf_fltmax_and_vocab_dims() -> None:
    fmax = float(torch.finfo(torch.float32).max)
    for dev in _active_devices():
        sc = tgt = sc_1d = tgt_1d = sc_v = tgt_v = None
        try:
            # Row 0: partial -inf + finite, finite target
            # Row 1: partial -inf + finite, target pointing at -inf
            # Row 2: +FLT_MAX and -FLT_MAX in the same row, target at +FLT_MAX
            # Row 3: +FLT_MAX and -FLT_MAX in the same row, target at -FLT_MAX
            sc = torch.full((4, 32), float("-inf"), dtype=torch.float32, device=dev)
            sc[0, :4] = torch.tensor([1.0, 0.5, -0.2, 0.1], dtype=torch.float32, device=dev)
            sc[1, :4] = torch.tensor([1.0, 0.5, -0.2, 0.1], dtype=torch.float32, device=dev)
            sc[2, :] = -fmax
            sc[2, 5] = fmax
            sc[3, :] = -fmax
            sc[3, 5] = fmax
            tgt = torch.tensor([0, 10, 5, 2], dtype=torch.long, device=dev)

            if dev.type in ("mps", "cuda"):
                (loss, probs, lam), hits = profile_watch_ops_dispatch(
                    lambda: tsallis15_fy_and_probs(sc, tgt), dev=dev
                )
                assert hits == [], f"tsallis15 partial -inf/FLT_MAX WATCH_OPS on {dev}: {hits}"
            else:
                loss, probs, lam = tsallis15_fy_and_probs(sc, tgt)

            l_c, p_c, lam_c = loss.detach().cpu(), probs.detach().cpu(), lam.detach().cpu()
            assert bool(torch.isfinite(p_c).all()) and bool(torch.isfinite(lam_c).all())
            assert bool((p_c >= 0.0).all())
            assert float((p_c.sum(dim=-1) - 1.0).abs().amax()) < 1e-5
            assert bool(torch.isfinite(l_c[0])) and float(p_c[0, 10]) == 0.0
            assert bool(torch.isposinf(l_c[1])) and (not bool(torch.isnan(l_c[1])))
            assert float(p_c[2, 5]) == 1.0 and abs(float(l_c[2])) < 1e-5
            assert float(p_c[3, 5]) == 1.0 and bool(torch.isposinf(l_c[3]))

            # 1D tensor input
            sc_1d = _make_harmonic_tensor((17,), seed_phase=0.31, device=dev)
            tgt_1d = torch.tensor(3, dtype=torch.long, device=dev)
            l1, p1, lam1 = tsallis15_fy_and_probs(sc_1d, tgt_1d)
            assert l1.shape == () and p1.shape == (17,) and lam1.shape == (1,)
            assert bool(torch.isfinite(l1.detach().cpu())) and abs(float(p1.detach().cpu().sum()) - 1.0) < 1e-5

            # Varied V in (2, 3, 17, 64, 512)
            for v_dim in (2, 3, 17, 64, 512):
                sc_v = _make_harmonic_tensor((3, v_dim), seed_phase=0.11 * v_dim, device=dev)
                tgt_v = torch.tensor([0, min(1, v_dim - 1), v_dim - 1], dtype=torch.long, device=dev)
                lv, pv, _ = tsallis15_fy_and_probs(sc_v, tgt_v)
                assert bool(torch.isfinite(lv.detach().cpu()).all())
                assert float((pv.detach().cpu().sum(dim=-1) - 1.0).abs().amax()) < 1e-5
        finally:
            del sc, tgt, sc_1d, tgt_1d, sc_v, tgt_v
            _cleanup_device(dev)


def test_tier5_scache_wy_chunks_carried_state_and_t1_bwd() -> None:
    # Parity across wy_chunk_size in (1, 16, 64) and T in (1, 5, 16, 17, 33) + carried state T=17->1->33
    for dev in _active_devices():
        eng = bus = st = bx = hf_pre = hw_pre = sur_pre = hf_1 = hw_1 = sur_1 = gbus_1 = None
        q = k = v = beta = None
        try:
            q = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 33, 64), seed_phase=0.1, device=dev))
            k = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 33, 64), seed_phase=0.2, device=dev))
            v = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 33, 4, 16), seed_phase=0.3, device=dev))
            beta = (_make_harmonic_tensor((2, 33, 4), seed_phase=0.4, device=dev).abs() * 0.4).clamp(0.0, 0.95)
            for seq_t in (1, 5, 16, 17, 33):
                o1, w1 = chunkwise_wy_forward(q[:, :seq_t], k[:, :seq_t], v[:, :seq_t], beta[:, :seq_t], chunk_size=1)
                for chk in (16, 64):
                    oc, wc = chunkwise_wy_forward(
                        q[:, :seq_t], k[:, :seq_t], v[:, :seq_t], beta[:, :seq_t], chunk_size=chk
                    )
                    assert float((oc - o1).abs().amax().detach().cpu()) < 1e-5
                    assert float((wc - w1).abs().amax().detach().cpu()) < 1e-5

            # Engine O(1) across chunk sizes and carried state T=17 -> T=1 -> T=33
            for chk in (1, 16, 64):
                eng = LeanScarEngine(LeanScarConfig(wy_chunk_size=chk), device=dev)
                st = eng.init_state(2, device=dev)
                byte_sizes = []
                for t_seg in (17, 1, 33):
                    bx = _make_utf8_batch(2, t_seg, device=dev)
                    sc, st, _ = eng.forward_sequence(bx, state=st)
                    assert sc.shape == (2, t_seg, 256)
                    assert bool(torch.isfinite(sc.detach().cpu()).all())
                    byte_sizes.append(st.total_state_bytes)
                assert len(set(byte_sizes)) == 1
                del eng, st, bx
                eng = st = bx = None

            # T=1 carried-state LeanSCacheBus.analytic_bwd (FD parity on CPU, WATCH_OPS==[] on MPS/CUDA)
            bus = LeanSCacheBus(64, 64, 64, 64, num_heads=4, wy_chunk_size=16, e8_scar_rank=4, device=dev)
            st0 = bus.init_state(2, device=dev)
            hf_pre = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 6, 64), seed_phase=0.11, device=dev))
            hw_pre = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 6, 64), seed_phase=0.22, device=dev))
            sur_pre = (_make_harmonic_tensor((2, 6), seed_phase=0.33, device=dev).abs() * 0.6 + 0.3).clamp(0.0, 1.0)
            hf_1 = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 1, 64), seed_phase=0.44, device=dev))
            hw_1 = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 1, 64), seed_phase=0.55, device=dev))
            sur_1 = (_make_harmonic_tensor((2, 1), seed_phase=0.66, device=dev).abs() * 0.6 + 0.3).clamp(0.0, 1.0)
            gbus_1 = _make_harmonic_tensor((2, 1, 64), seed_phase=0.77, device=dev) * 0.2

            _, st_c, _, _ = bus.forward_sequence(hf_pre, hw_pre, sur_pre, state=st0, cache_for_bwd=False)
            if dev.type in ("mps", "cuda"):
                (_, _, _, bwd_c), hits_f = profile_watch_ops_dispatch(
                    lambda: bus.forward_sequence(hf_1, hw_1, sur_1, state=st_c, cache_for_bwd=True), dev=dev
                )
                (ghf_1, ghw_1, _), hits_b = profile_watch_ops_dispatch(
                    lambda: bus.analytic_bwd(gbus_1, bwd_c), dev=dev
                )
                assert hits_f == [] and hits_b == []
                assert bool(torch.isfinite(ghf_1.detach().cpu()).all())
                assert bool(torch.isfinite(ghw_1.detach().cpu()).all())
            else:
                _, _, _, bwd_c = bus.forward_sequence(hf_1, hw_1, sur_1, state=st_c, cache_for_bwd=True)
                ghf_1, ghw_1, qkv_g = bus.analytic_bwd(gbus_1, bwd_c)
                eps = 1e-3

                def _obj_t1(hfi: torch.Tensor, hwi: torch.Tensor) -> float:
                    bo, _, _, _ = bus.forward_sequence(hfi, hwi, sur_1, state=st_c, cache_for_bwd=False)
                    return float((bo * gbus_1).sum())

                for name, ref_t, an_t, coords in (
                    ("hf_t1", hf_1, ghf_1, [(0, 0, 0), (1, 0, 13), (0, 0, 41)]),
                    ("hw_t1", hw_1, ghw_1, [(0, 0, 3), (1, 0, 19), (0, 0, 52)]),
                ):
                    fd_v, an_v = [], []
                    for b, t, d in coords:
                        orig = float(ref_t[b, t, d])
                        ref_t[b, t, d] = orig + eps
                        lp = _obj_t1(hf_1, hw_1)
                        ref_t[b, t, d] = orig - eps
                        lm = _obj_t1(hf_1, hw_1)
                        ref_t[b, t, d] = orig
                        fd_v.append((lp - lm) / (2.0 * eps))
                        an_v.append(float(an_t[b, t, d]))
                    fd_t, an_tv = torch.tensor(fd_v), torch.tensor(an_v)
                    rel = float((fd_t - an_tv).abs().sum() / fd_t.abs().sum().clamp(min=1e-6))
                    assert rel < 1e-2, f"T=1 carried-state FD failed for {name}: rel={rel}"
                assert qkv_g["grad_tau"] is not None and bool(torch.isfinite(qkv_g["grad_tau"]))
        finally:
            del eng, bus, st, bx, hf_pre, hw_pre, sur_pre, hf_1, hw_1, sur_1, gbus_1, q, k, v, beta
            _cleanup_device(dev)


def test_tier5_config_variants_asymmetric_d192_d320_and_mps_half_dtypes() -> None:
    cfgs = (
        LeanScarConfig(num_experts=1),
        LeanScarConfig(top_k_experts=2),
        LeanScarConfig(e8_scar_rank=0),
        LeanScarConfig(scout_g0_theta=2.0),
        LeanScarConfig(d_model=64, d_bus=128, d_key=128, num_heads=8),
        LeanScarConfig(d_model=192, d_bus=192, d_key=192, num_heads=6),
    )
    for dev in _active_devices():
        eng = trn = bx = eng_320 = eng_dt = trn_dt = None
        try:
            for cfg in cfgs:
                eng = LeanScarEngine(cfg, device=dev)
                trn = LeanScarTrainer(eng)
                bx = _make_utf8_batch(2, 32, device=dev)
                if dev.type in ("mps", "cuda"):
                    (_, _, aux), hits_f = profile_watch_ops_dispatch(
                        lambda: eng.forward_sequence(bx), dev=dev
                    )
                    m, hits_t = profile_watch_ops_dispatch(lambda: trn.step_batch_(bx), dev=dev)
                    assert hits_f == [] and hits_t == [], f"WATCH_OPS for {cfg} on {dev}: {hits_f} {hits_t}"
                else:
                    _, _, aux = eng.forward_sequence(bx)
                    m = trn.step_batch_(bx)
                assert float(m["nan_inf_count"].detach().cpu()) == 0.0
                assert float(m["max_norm_err"].detach().cpu()) < 1e-4
                if cfg.scout_g0_theta > 1.0:
                    assert float(aux["step_mask"].abs().amax().detach().cpu()) == 0.0
                del eng, trn, bx
                eng = trn = bx = None

            # d_model=320 (> 256) + empty/short chunks for initialize_lean_spectral_
            eng_320 = LeanScarEngine(LeanScarConfig(d_model=320, d_bus=320, d_key=320, num_heads=5), device=dev)
            initialize_lean_spectral_(eng_320, [b"", b"ab", b"\x02User: ok\n\x03done\x04"])
            h320 = eng_320.numerical_health_check()
            assert float(h320["nan_inf_count"].detach().cpu()) == 0.0
            assert float(h320["max_norm_err"].detach().cpu()) < 1e-4

            # MPS/CUDA float16 and bfloat16 step_batch_ with WATCH_OPS == []
            if dev.type in ("mps", "cuda"):
                bx = _make_utf8_batch(2, 32, device=dev)
                for dt in (torch.float16, torch.bfloat16):
                    eng_dt = LeanScarEngine(LeanScarConfig(), device=dev).to(device=dev, dtype=dt)
                    trn_dt = LeanScarTrainer(eng_dt)
                    m_dt, hits_dt = profile_watch_ops_dispatch(lambda: trn_dt.step_batch_(bx), dev=dev)
                    assert hits_dt == [], f"{dev} {dt} step_batch_ WATCH_OPS: {hits_dt}"
                    assert float(m_dt["nan_inf_count"].detach().cpu()) == 0.0
                    assert float(m_dt["max_norm_err"].detach().cpu()) < 5e-2
                    assert math.isfinite(float(m_dt["loss_cap"].detach().cpu()))
                    del eng_dt, trn_dt
                    eng_dt = trn_dt = None
        finally:
            del eng, trn, bx, eng_320, eng_dt, trn_dt
            _cleanup_device(dev)


def test_tier5_degenerate_bytes_and_mask_shapes() -> None:
    for dev in _active_devices():
        eng = trn = bx = bx_t1 = tm_full = tm_pred = tm_false = ooc_true = ooc_false = ooc_1d = ooc_m1 = None
        try:
            eng = LeanScarEngine(LeanScarConfig(), device=dev)
            trn = LeanScarTrainer(eng)

            # All-0x00, 0x02..0x04 control bytes, all-0x41
            ctrl_row = ([0x02, 0x03, 0x04] * 11)[:32]
            batches = [
                torch.zeros((2, 32), dtype=torch.long, device=dev),
                torch.tensor([ctrl_row, ctrl_row], dtype=torch.long, device=dev),
                torch.full((2, 32), 0x41, dtype=torch.long, device=dev),
            ]
            for b_deg in batches:
                if dev.type in ("mps", "cuda"):
                    m_b, hits_b = profile_watch_ops_dispatch(lambda: trn.step_batch_(b_deg), dev=dev)
                    assert hits_b == []
                else:
                    m_b = trn.step_batch_(b_deg)
                assert float(m_b["nan_inf_count"].detach().cpu()) == 0.0
                assert math.isfinite(float(m_b["loss_cap"].detach().cpu()))

            # Mask shape & combination matrix
            bx = _make_utf8_batch(2, 32, device=dev)
            tm_full = torch.ones((2, 32), dtype=torch.float32, device=dev)
            tm_pred = torch.ones((2, 31), dtype=torch.float32, device=dev)
            tm_false = torch.zeros((2, 31), dtype=torch.bool, device=dev)
            ooc_true = torch.ones((2, 32), dtype=torch.bool, device=dev)
            ooc_false = torch.zeros((2, 32), dtype=torch.bool, device=dev)
            ooc_1d = torch.tensor([1.0, 0.0], dtype=torch.float32, device=dev)
            ooc_m1 = torch.ones((2, 31), dtype=torch.float32, device=dev)

            for tm_i, ooc_i in (
                (tm_full, ooc_false),
                (tm_pred, ooc_true),
                (tm_pred, ooc_1d),
                (tm_pred, ooc_m1),
                (tm_false, ooc_true),
            ):
                if dev.type in ("mps", "cuda"):
                    m_i, hits_i = profile_watch_ops_dispatch(
                        lambda: trn.step_batch_(bx, target_loss_mask=tm_i, out_of_cone_mask=ooc_i), dev=dev
                    )
                    assert hits_i == []
                else:
                    m_i = trn.step_batch_(bx, target_loss_mask=tm_i, out_of_cone_mask=ooc_i)
                assert float(m_i["nan_inf_count"].detach().cpu()) == 0.0
                assert math.isfinite(float(m_i["loss_cap"].detach().cpu()))
                assert math.isfinite(float(m_i["loss_ooc"].detach().cpu()))
                if tm_i is tm_false:
                    assert float(m_i["loss_cap"].detach().cpu()) == 0.0

            # B=1, T=1
            bx_t1 = torch.full((1, 1), 0x41, dtype=torch.long, device=dev)
            m_t1 = trn.step_batch_(bx_t1)
            assert float(m_t1["nan_inf_count"].detach().cpu()) == 0.0
        finally:
            del eng, trn, bx, bx_t1, tm_full, tm_pred, tm_false, ooc_true, ooc_false, ooc_1d, ooc_m1
            _cleanup_device(dev)


def test_tier5_g3_cli_n_steps_1_and_2_steady_timing(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)

    bench_json = tmp_path / "bench_n1.json"
    res_b = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "benchmark_lean_vs_v11_2.py"),
            "--device",
            "cpu",
            "--mode",
            "quick",
            "--n-steps",
            "1",
            "--out-json",
            str(bench_json),
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_b.returncode == 0
    b_data = json.loads(bench_json.read_text(encoding="utf-8"))
    for arm_k in ("v11_2", "scar_lean"):
        assert b_data[arm_k]["s_per_step_steady"] > 0.0
        assert 0.0 < b_data[arm_k]["throughput_tok_s"] < 1e7

    ablate_json = tmp_path / "ablate_n2.json"
    res_a = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "ablate_t0_components.py"),
            "--device",
            "cpu",
            "--mode",
            "quick",
            "--arms",
            "A0_full_v11_2",
            "--n-steps",
            "2",
            "--out-json",
            str(ablate_json),
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_a.returncode == 0
    a_data = json.loads(ablate_json.read_text(encoding="utf-8"))
    ps = a_data["arms"]["A0_full_v11_2"]["performance_and_sync"]
    assert ps["s_per_step_steady"] > 0.0
    assert 0.0 < ps["bytes_per_sec"] < 1e7

    bad_b = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "benchmark_lean_vs_v11_2.py"),
            "--device",
            "cpu",
            "--mode",
            "quick",
            "--n-steps",
            "-1",
            "--out-json",
            str(tmp_path / "bad.json"),
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_b.returncode != 0


# ---------------------------------------------------------------------------
# 9. Tier-5 Iteration 2 Regression Tests (G7-G9)
# ---------------------------------------------------------------------------

def test_tier5_g7_cayley_adjoint_ycur_extremes_and_cpu_mps_parity() -> None:
    from scar_lean.harmonic import unit_rows_with_2e_cache

    fmax = float(torch.finfo(torch.float32).max)
    by_raw = _make_harmonic_tensor((2, 64), seed_phase=0.37)
    bg_raw = _make_harmonic_tensor((2, 64), seed_phase=0.73)
    by_u = by_raw / by_raw.abs().amax(dim=-1, keepdim=True)
    bg_u = bg_raw / bg_raw.abs().amax(dim=-1, keepdim=True)
    u_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 64, 2), seed_phase=0.11).transpose(-2, -1)).transpose(-2, -1)
    v_c = project_rows_to_unit_sphere(_make_harmonic_tensor((2, 64, 2), seed_phase=0.17).transpose(-2, -1)).transpose(-2, -1)
    eye_c = torch.eye(4, dtype=torch.float32)
    idx_flat = torch.arange(128).reshape(2, 64)

    y_cases = {
        "1.0": by_u,
        "1e38": by_u * 1e38,
        "0.5_fltmax": by_u * (0.5 * fmax),
        "fltmax": by_u * fmax,
        "-fltmax": -by_u * fmax,
        "1e-40": by_u * 1e-40,
        "0.0": torch.zeros_like(by_u),
        "inf": torch.where(idx_flat == 0, float("inf"), by_u),
        "nan": torch.where(idx_flat == 0, float("nan"), by_u),
    }
    gy_cases = {
        "1.0": bg_u,
        "1e-40": bg_u * 1e-40,
        "1e38": bg_u * 1e38,
        "fltmax": bg_u * fmax,
        "0.0": torch.zeros_like(bg_u),
    }

    cpu_ref = {}
    with torch.no_grad():
        for yn, yc in y_cases.items():
            for gn, gyc in gy_cases.items():
                xpc, gxc, guc, gvc = invert_and_cayley_adjoint_halfstep(yc, u_c, v_c, 0.25, gyc, eye_c)
                assert bool(torch.isfinite(xpc).all())
                assert bool(torch.isfinite(gxc).all())
                assert bool(torch.isfinite(guc).all())
                assert bool(torch.isfinite(gvc).all())
                if yn in ("1.0", "1e38", "1e-40") and gn == "1.0":
                    y_rec = cayley_woodbury_step(xpc, u_c, v_c, 0.25)
                    rel_rt = float((y_rec.double() - yc.double()).abs().amax() / yc.double().abs().amax().clamp(min=1e-45))
                    assert rel_rt < (5e-5 if yn == "1e-40" else 1e-5)
                cpu_ref[(yn, gn)] = (xpc, gxc, guc, gvc)

    for dev in _active_devices():
        if dev.type == "cpu":
            continue
        u_d = v_d = eye_d = yc_d = gy_d = y9 = u9 = v9 = gy9 = eye18 = None
        try:
            u_d, v_d, eye_d = u_c.to(dev), v_c.to(dev), eye_c.to(dev)
            with torch.no_grad():
                for yn, yc in y_cases.items():
                    yc_d = yc.to(dev)
                    for gn, gyc in gy_cases.items():
                        gy_d = gyc.to(dev)
                        (xpd, gxd, gud, gvd), hits = profile_watch_ops_dispatch(
                            lambda: invert_and_cayley_adjoint_halfstep(yc_d, u_d, v_d, 0.25, gy_d, eye_d),
                            dev=dev,
                        )
                        assert hits == [], f"G7 WATCH_OPS ({yn}, {gn}) on {dev}: {hits}"
                        xpd_c, gxd_c, gud_c, gvd_c = xpd.detach().cpu(), gxd.detach().cpu(), gud.detach().cpu(), gvd.detach().cpu()
                        assert bool(torch.isfinite(xpd_c).all())
                        assert bool(torch.isfinite(gxd_c).all())
                        assert bool(torch.isfinite(gud_c).all())
                        assert bool(torch.isfinite(gvd_c).all())
                        if yn in ("1.0", "1e38", "0.5_fltmax", "fltmax", "-fltmax", "1e-40") and gn in ("1.0", "1e-40", "1e38"):
                            xpc, gxc, guc, _ = cpu_ref[(yn, gn)]
                            rel_xp = float((xpc.double() - xpd_c.double()).abs().amax() / xpc.double().abs().amax().clamp(min=1e-45))
                            rel_gx = float((gxc.double() - gxd_c.double()).abs().amax() / gxc.double().abs().amax().clamp(min=1e-45))
                            rel_gu = float((guc.double() - gud_c.double()).abs().amax() / guc.double().abs().amax().clamp(min=1e-45))
                            assert rel_xp < 1e-4 and rel_gx < 1e-4 and rel_gu < 5e-3, (dev, yn, gn, rel_xp, rel_gx, rel_gu)

                # Exercise r=9 PyTorch fallback path on accelerator with 1e38 y_cur
                y9 = (by_u * 1e38).to(dev)
                u9_raw = _make_harmonic_tensor((2, 64, 9), seed_phase=0.23, device=dev)
                v9_raw = _make_harmonic_tensor((2, 64, 9), seed_phase=0.47, device=dev)
                u9, _ = unit_rows_with_2e_cache(u9_raw.transpose(-2, -1))
                v9, _ = unit_rows_with_2e_cache(v9_raw.transpose(-2, -1))
                u9 = u9.transpose(-2, -1) * 0.25
                v9 = v9.transpose(-2, -1) * 0.25
                gy9 = bg_u.to(dev)
                eye18 = torch.eye(18, dtype=torch.float32, device=dev)
                (xp9, gx9, gu9, gv9), hits9 = profile_watch_ops_dispatch(
                    lambda: invert_and_cayley_adjoint_halfstep(y9, u9, v9, 0.25, gy9, eye18),
                    dev=dev,
                )
                assert hits9 == [], f"G7 r=9 fallback WATCH_OPS on {dev}: {hits9}"
                assert bool(torch.isfinite(xp9.detach().cpu()).all())
                assert bool(torch.isfinite(gx9.detach().cpu()).all())
                assert bool(torch.isfinite(gu9.detach().cpu()).all())
                assert bool(torch.isfinite(gv9.detach().cpu()).all())
        finally:
            del u_d, v_d, eye_d, yc_d, gy_d, y9, u9, v9, gy9, eye18
            _cleanup_device(dev)


def test_tier5_g8_mps_subnormal_ftz_unit_rows_and_equalize_state() -> None:
    from scar_lean.harmonic import unit_rows_bwd_2e, unit_rows_with_2e_cache
    from scar_lean.model import equalize_state_2e

    fmax = float(torch.finfo(torch.float32).max)
    base_raw = _make_harmonic_tensor((2, 64), seed_phase=0.37)
    base_u = base_raw / base_raw.abs().amax(dim=-1, keepdim=True)
    scales = (1e-44, 1e-40, 1e-38, 1.0, 1e38, fmax)

    cpu_eq = {}
    with torch.no_grad():
        for sc in scales:
            xc = base_u * sc
            uc, cc = unit_rows_with_2e_cache(xc)
            assert float((uc.norm(dim=-1) - 1.0).abs().amax()) < 1e-5
            bc, ic = equalize_state_2e(xc, 0.04)
            assert bool(torch.isfinite(bc).all()) and bool(torch.isfinite(ic).all())
            cpu_eq[sc] = bc

    for dev in _active_devices():
        if dev.type == "cpu":
            continue
        xd = ud = gd = gxd = bd = ird = x1 = x3 = x0 = None
        try:
            with torch.no_grad():
                for sc in scales:
                    xd = (base_u * sc).to(dev)
                    (ud, cd), hits_u = profile_watch_ops_dispatch(
                        lambda: unit_rows_with_2e_cache(xd), dev=dev
                    )
                    assert hits_u == [], f"G8 unit_rows_with_2e_cache WATCH_OPS ({sc}) on {dev}: {hits_u}"
                    assert float((ud.detach().cpu().norm(dim=-1) - 1.0).abs().amax()) < 1e-5, (dev, sc)

                    gd = torch.ones_like(ud)
                    gxd, hits_b = profile_watch_ops_dispatch(
                        lambda: unit_rows_bwd_2e(gd, ud, cd), dev=dev
                    )
                    assert hits_b == [] and bool(torch.isfinite(gxd.detach().cpu()).all())

                    (bd, ird), hits_e = profile_watch_ops_dispatch(
                        lambda: equalize_state_2e(xd, 0.04), dev=dev
                    )
                    assert hits_e == [], f"G8 equalize_state_2e WATCH_OPS ({sc}) on {dev}: {hits_e}"
                    bd_c = bd.detach().cpu()
                    assert bool(torch.isfinite(bd_c).all()) and bool(torch.isfinite(ird.detach().cpu()).all())
                    rel_b = float((cpu_eq[sc].double() - bd_c.double()).abs().amax() / cpu_eq[sc].double().abs().amax().clamp(min=1e-45))
                    assert rel_b < 1e-4, (dev, sc, rel_b)
                    if sc == 1e-38:
                        assert float(bd_c.abs().amax()) > 2e-37

                # Verify 1D, 3D, and empty shapes on subnormals
                for shp in ((64,), (2, 4, 64), (0, 64)):
                    x_shp = torch.full(shp, 1e-40, dtype=torch.float32, device=dev)
                    u_s, _ = unit_rows_with_2e_cache(x_shp)
                    b_s, ir_s = equalize_state_2e(x_shp, 0.04)
                    assert u_s.shape == shp and b_s.shape == shp
                    assert bool(torch.isfinite(u_s.detach().cpu()).all())
                    assert bool(torch.isfinite(b_s.detach().cpu()).all())
                    assert bool(torch.isfinite(ir_s.detach().cpu()).all())
                    if x_shp.numel() > 0:
                        assert float((u_s.detach().cpu().norm(dim=-1) - 1.0).abs().amax()) < 1e-5
                        assert float(b_s.detach().cpu().abs().amax()) > 2e-40
        finally:
            del xd, ud, gd, gxd, bd, ird, x1, x3, x0
            _cleanup_device(dev)


def test_tier5_g9_mos_cayley_pair_and_credit_scalar_step_mask() -> None:
    for dev in _active_devices():
        flow = x = sm1 = sm0 = hf1 = hw1 = hf0 = hw0 = ghf = ghw = None
        try:
            flow = LeanMoSCayleyFlow(dim=64, device=dev)
            x = project_rows_to_unit_sphere(_make_harmonic_tensor((4, 64), seed_phase=0.29, device=dev))
            ghf = _make_harmonic_tensor((4, 64), seed_phase=0.53, device=dev) * 0.1
            ghw = _make_harmonic_tensor((4, 64), seed_phase=0.67, device=dev) * 0.1
            sm1 = torch.tensor(1.0, dtype=torch.float32, device=dev)
            sm0 = torch.tensor(0.0, dtype=torch.float32, device=dev)

            with torch.no_grad():
                if dev.type in ("mps", "cuda"):
                    (hf1, hw1), hits_f = profile_watch_ops_dispatch(
                        lambda: flow.forward_pair(x, x, step_mask=sm1), dev=dev
                    )
                    cred1, hits_c = profile_watch_ops_dispatch(
                        lambda: flow.invert_and_local_credit(hf1, hw1, ghf, ghw, step_mask=sm1), dev=dev
                    )
                    assert hits_f == [] and hits_c == [], f"G9 WATCH_OPS on {dev}: {hits_f} {hits_c}"
                else:
                    hf1, hw1 = flow.forward_pair(x, x, step_mask=sm1)
                    cred1 = flow.invert_and_local_credit(hf1, hw1, ghf, ghw, step_mask=sm1)

                assert float((cred1["hf_in"] - x).abs().amax().detach().cpu()) < 1e-5
                assert float((cred1["hw_in"] - x).abs().amax().detach().cpu()) < 1e-5

                hf0, hw0 = flow.forward_pair(x, x, step_mask=sm0)
                assert float((hf0 - x).abs().amax().detach().cpu()) < 1e-6
                assert float((hw0 - x).abs().amax().detach().cpu()) < 1e-6
                cred0 = flow.invert_and_local_credit(hf0, hw0, ghf, ghw, step_mask=sm0)
                assert float((cred0["ghf_in"] - ghf).abs().amax().detach().cpu()) < 1e-6
                assert float((cred0["ghw_in"] - ghw).abs().amax().detach().cpu()) < 1e-6
                assert float(cred0["gen_form_grads"]["g_u_raw"].abs().amax().detach().cpu()) == 0.0
        finally:
            del flow, x, sm1, sm0, hf1, hw1, hf0, hw0, ghf, ghw
            _cleanup_device(dev)

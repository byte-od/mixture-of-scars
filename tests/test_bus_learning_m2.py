"""Milestone M2 (`Bus_Learning_F2_Vectorization`) unit, parity, Zero-Sync, and AST purity tests."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import List, Tuple

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tests.e2e_bottlenecks import conftest as eb
from tests.e2e_r1_r5 import conftest as er


@pytest.fixture
def mps_device() -> torch.device:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS device not available")
    return torch.device("mps:0")


@pytest.fixture
def enforce_no_mps_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")


M2_FILES: List[Path] = [
    Path("scar_field/harmonic_native_learning.py"),
    Path("scar_field/proper_time_bus.py"),
    Path("scar_native/chunkwise_wy.py"),
    Path("scar_field/byte_shock_simplex.py"),
]


class _AllocWatchDispatchMode(TorchDispatchMode):
    """Tracks ATen op counts, WATCH_OPS syncs, and oversized FP32 `[O, I]` allocations."""

    def __init__(self, forbidden_shape: Tuple[int, int] | None = None) -> None:
        super().__init__()
        self.total_ops: int = 0
        self.watch_hits: List[str] = []
        self.oversized_f32_allocs: List[str] = []
        self.forbidden_shape = forbidden_shape

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.total_ops += 1
        op_name = str(func)
        if op_name.split(".")[0] in eb.WATCH_OP_SET or op_name in eb.WATCH_OP_SET:
            self.watch_hits.append(op_name)
        out = func(*args, **kwargs)
        if self.forbidden_shape is not None:
            o_dim, i_dim = self.forbidden_shape
            stack = [out] if isinstance(out, torch.Tensor) else (list(out) if isinstance(out, (tuple, list)) else [])
            for t in stack:
                if isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.ndim == 2:
                    if tuple(t.shape) == (o_dim, i_dim) or tuple(t.shape) == (i_dim, o_dim):
                        self.oversized_f32_allocs.append(f"{op_name}:{tuple(t.shape)}")
        return out


def test_m2_zero_exemption_ast_purity_and_cycle_free_imports() -> None:
    """AST purity across all 4 M2 files: 0 syncs, 0 autograd, 0 Gaussians, 0 facades, 0 float64, 0 F2 batch loops."""
    assert eb.scan_all_active_paths_for_syncs(M2_FILES) == []
    assert eb.scan_files_for_autograd(M2_FILES) == []
    assert eb.scan_files_for_gaussians(M2_FILES) == []
    assert eb.scan_files_for_legacy_facades(M2_FILES) == []

    file_pairs = [(p.as_posix(), (eb.REPO_ROOT / p).resolve()) for p in M2_FILES]
    assert er.scan_hot_paths_for_float64(file_pairs) == []

    p_bss = eb.REPO_ROOT / "scar_field/byte_shock_simplex.py"
    assert er.function_has_sequential_token_or_batch_loops(p_bss, "ByteShockFrontEnd.coalesce_pulses") == []

    # Verify cycle-free dependency boundary: proper_time_bus never imports scar_native; chunkwise_wy never imports proper_time_bus
    ptb_src = (eb.REPO_ROOT / "scar_field/proper_time_bus.py").read_text(encoding="utf-8")
    wy_src = (eb.REPO_ROOT / "scar_native/chunkwise_wy.py").read_text(encoding="utf-8")
    assert "scar_native" not in ptb_src
    assert "proper_time_bus" not in wy_src


@torch.no_grad()
def test_m2_p0_qr_and_svd_mps_parity_and_boundaries(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """P0 QR & Jacobi SVD on MPS match CPU across rows>=cols, rows<cols, rank-deficient, and extreme scales."""
    from scar_field.harmonic_native_learning import _qr_orthonormal_cols_safe, _top_r_svd_small_safe

    for rows, cols in ((64, 16), (128, 36), (64, 64), (128, 72), (16, 32), (32, 48)):
        mat_normal = eb.make_harmonic_tensor((rows, cols), seed_phase=0.23 + 0.01 * rows, device="cpu", unit_norm=False)
        mat_zero = torch.zeros((rows, cols), dtype=torch.float32, device="cpu")
        mat_nan = torch.full((rows, cols), float("nan"), dtype=torch.float32, device="cpu")
        mat_rank_def = torch.zeros((rows, cols), dtype=torch.float32, device="cpu")
        mat_rank_def[:, 0] = mat_normal[:, 0]
        if cols > 1:
            mat_rank_def[:, 1] = mat_normal[:, 0] * 2.0
        for kind, mat_cpu in (
            ("normal", mat_normal),
            ("zero", mat_zero),
            ("nan", mat_nan),
            ("rank_def", mat_rank_def),
        ):
            q_cpu = _qr_orthonormal_cols_safe(mat_cpu)
            q_mps = eb.assert_zero_watch_ops(
                lambda m=mat_cpu.to(mps_device): _qr_orthonormal_cols_safe(m),
                label=f"qr_{kind}_{rows}x{cols}",
                dev=mps_device,
            )
            assert q_cpu.shape == q_mps.shape == (rows, cols), f"{kind} {rows}x{cols}: {q_cpu.shape} vs {q_mps.shape}"
            assert bool(torch.isfinite(q_mps).all()) and float(q_mps.abs().max()) > 0.0
            k_lead = min(rows, cols)
            for label_q, q_t in (("cpu", q_cpu), ("mps", q_mps)):
                q_lead = q_t[:, :k_lead]
                gram = q_lead.T @ q_lead
                eye_k = torch.eye(k_lead, device=q_t.device)
                assert float((gram - eye_k).abs().max()) <= 1e-4, f"{label_q} {kind} {rows}x{cols}"
                if rows < cols:
                    assert float(q_t[:, rows:].abs().max()) == 0.0, f"{label_q} {kind} {rows}x{cols} nonzero tail"

    # Zero / rank-deficient QR & SVD
    z_mps = torch.zeros((64, 16), dtype=torch.float32, device=mps_device)
    qz = eb.assert_zero_watch_ops(lambda: _qr_orthonormal_cols_safe(z_mps), label="qr_zero", dev=mps_device)
    assert float((qz.T @ qz - torch.eye(16, device=mps_device)).abs().max()) <= 1e-4

    uz, sz, vhz = eb.assert_zero_watch_ops(lambda: _top_r_svd_small_safe(z_mps, 8), label="svd_zero", dev=mps_device)
    assert uz.shape == (64, 8) and sz.shape == (8,) and vhz.shape == (8, 16)
    assert float(sz.abs().max()) == 0.0

    # Full-rank SVD reconstruction parity (cols=1, cols=24, cols=40) + extreme 1e-30 scale
    for cols in (1, 24, 40):
        m_cpu = eb.make_harmonic_tensor((96, cols), seed_phase=0.41 + 0.1 * cols, device="cpu", unit_norm=False)
        if cols == 24:
            m_cpu = m_cpu * 1e-30
        r_req = min(8, cols)
        u_c, s_c, vh_c = _top_r_svd_small_safe(m_cpu, r_req)
        u_m, s_m, vh_m = eb.assert_zero_watch_ops(
            lambda: _top_r_svd_small_safe(m_cpu.to(mps_device), r_req),
            label=f"svd_c{cols}",
            dev=mps_device,
        )
        tol_s = 1e-4 * max(1.0, float(s_c.max())) if cols != 24 else 1e-4 * float(s_c.max())
        assert float((s_m.cpu() - s_c).abs().max()) <= tol_s
        rec_c = (u_c * s_c.unsqueeze(0)) @ vh_c
        rec_m = ((u_m * s_m.unsqueeze(0)) @ vh_m).cpu()
        assert eb.cosine_similarity_flat(rec_m, rec_c) >= 0.9999


@torch.no_grad()
def test_m2_bottleneck3_uvv_4_0_and_8_16_zero_fp32_unpack_and_e8_assign(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Bottleneck #3: UVV(4,0) and UVV(8,16) forward/cached/bwd match CPU with ZERO [O,I] FP32 DRAM unpack."""
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater, _assign_e8_chunk_fast

    O, I = 256, 128
    for v_bits, fast_r, s_rank in ((4, 0, 0), (8, 16, 16)):
        layer_cpu = E8SphericalLinear(I, O, scar_rank=s_rank).to("cpu")
        layer_mps = E8SphericalLinear(I, O, scar_rank=s_rank).to(mps_device)
        layer_mps.load_state_dict(layer_cpu.state_dict())

        uvv_cpu = UnifiedVoronoiVernierE8Updater(layer_cpu, vernier_bits=v_bits, fast_scar_rank=fast_r, forward_mode="subvoronoi_vernier")
        uvv_mps = UnifiedVoronoiVernierE8Updater(layer_mps, vernier_bits=v_bits, fast_scar_rank=fast_r, forward_mode="subvoronoi_vernier")
        uvv_cpu.vor_u8_or_i8.copy_(uvv_mps.vor_u8_or_i8.cpu())
        if layer_cpu._frozen_packed is not None and layer_mps._frozen_packed is not None:
            layer_cpu._frozen_packed.codes_u8.copy_(layer_mps._frozen_packed.codes_u8.cpu())
            if layer_cpu._frozen_packed.a_tern_packed.numel() > 0:
                layer_cpu._frozen_packed.a_tern_packed.copy_(layer_mps._frozen_packed.a_tern_packed.cpu())
                layer_cpu._frozen_packed.b_tern_packed.copy_(layer_mps._frozen_packed.b_tern_packed.cpu())
            uvv_cpu._invalidate_ternary_cache_()

        x_cpu = eb.make_harmonic_tensor((16, I), seed_phase=0.27 + v_bits, device="cpu")
        gy_cpu = eb.make_harmonic_tensor((16, O), seed_phase=0.53 + v_bits, device="cpu")
        x_mps = x_cpu.to(mps_device)
        gy_mps = gy_cpu.to(mps_device)

        y_ref = layer_cpu(x_cpu)
        layer_cpu.begin_deferred_grad_pass()
        yc, xrc, xac, ysc = layer_cpu.forward_cached_for_analytic_bwd(x_cpu)
        gxc = layer_cpu.accumulate_analytic_bwd(gy_cpu, x_cpu.float(), xrc, xac, ysc)

        with _AllocWatchDispatchMode(forbidden_shape=(O, I)) as mode:
            y_m = layer_mps(x_mps)
            layer_mps.begin_deferred_grad_pass()
            ym_c, xrm_c, xam_c, ysm_c = layer_mps.forward_cached_for_analytic_bwd(x_mps)
            gxm = layer_mps.accumulate_analytic_bwd(gy_mps, x_mps.float(), xrm_c, xam_c, ysm_c)
            torch.mps.synchronize()

        assert mode.watch_hits == [], f"UVV({v_bits},{fast_r}) WATCH_OPS: {mode.watch_hits}"
        assert mode.oversized_f32_allocs == [], f"Unexpected FP32 [O,I] unpack on MPS: {mode.oversized_f32_allocs}"
        assert eb.cosine_similarity_flat(y_m, y_ref) >= 0.99999
        assert float((y_m.cpu() - y_ref).abs().max()) <= 1e-4
        assert eb.cosine_similarity_flat(ym_c, yc) >= 0.99999
        assert float((xrm_c.cpu() - xrc).abs().max()) <= 1e-4
        assert eb.cosine_similarity_flat(gxm, gxc) >= 0.99999
        assert float((gxm.cpu() - gxc).abs().max()) <= 1e-4

    # _assign_e8_chunk_fast bit-exact parity vs CPU C99
    w_rot = eb.make_harmonic_tensor((32, 128), seed_phase=0.61, device="cpu", unit_norm=False) * 1.5
    c_cpu, d_cpu = _assign_e8_chunk_fast(layer_cpu, w_rot)
    c_mps, d_mps = eb.assert_zero_watch_ops(
        lambda: _assign_e8_chunk_fast(layer_mps, w_rot.to(mps_device)),
        label="assign_e8_chunk",
        dev=mps_device,
    )
    assert torch.equal(c_mps.cpu(), c_cpu)
    assert float((d_mps.cpu() - d_cpu).abs().max()) <= 1e-5


@torch.no_grad()
def test_m2_t1_d_and_t1_c_dispatch_reduction_zero_watch_ops(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T1_C UVV(4,0) and T1_D UVV(8,16) step_batch_ execute with WATCH_OPS == [] and drastically reduced op count."""
    from tests.e2e_bottlenecks.conftest import make_structured_utf8_batch, make_t1d_config_and_trainer

    for label, v_bits, fast_r in (("T1_C", 4, 0), ("T1_D", 8, 16)):
        _, _, trainer = make_t1d_config_and_trainer(
            device=mps_device,
            vernier_bits=v_bits,
            fast_scar_rank=fast_r,
            cycles=1,
            d_dim=128,
        )
        bx = make_structured_utf8_batch(4, 64, step_idx=1, device=mps_device)
        # Warmup once so lazy MSL shader compilation isn't counted
        trainer.step_batch_(bx, async_mode=True)
        torch.mps.synchronize()

        bx2 = make_structured_utf8_batch(4, 64, step_idx=2, device=mps_device)
        prof = eb.profile_dispatch_ops(lambda: trainer.step_batch_(bx2, async_mode=True), dev=mps_device)
        assert prof.watch_hits == [], f"{label} WATCH_OPS: {prof.watch_hits}"
        # Baseline T1_D was 814,692 ops; after M1+M2 fusion, single cycle d=128 should be well under 80,000 ops!
        assert prof.total_ops < 80_000, f"{label} dispatched {prof.total_ops} ops (expected < 80,000)"
    eb.assert_driver_memory_bounded(mps_device)


@torch.no_grad()
def test_m2_unified_chunkwise_wy_all_sizes_and_extremes(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Unified block unit-tril inv & Chunkwise WY parity across n in (1,10,32,33,64,96,128), non-contig & 1e-40..1e35."""
    from scar_field.proper_time_bus import _fast_block_unit_tril_inv, chunkwise_wy_channel_selective_scan
    from scar_native.chunkwise_wy import (
        _safe_l2_norm,
        chunkwise_wy_widrow_hoff_forward,
        invert_unit_lower_triangular_pow2,
        sequential_widrow_hoff_reference,
    )

    for n in (1, 10, 32, 33, 64, 96, 128):
        # Strictly contractive unit lower-triangular matrix `L`
        a = eb.make_harmonic_tensor((3, n, n), seed_phase=0.17 + 0.01 * n, device="cpu")
        l_cpu = torch.tril(a, diagonal=-1) * 0.15
        eye_n = torch.eye(n, dtype=torch.float32)
        t_ref = torch.linalg.solve_triangular(eye_n + l_cpu, eye_n.expand_as(l_cpu), upper=False, unitriangular=True)

        l_mps = l_cpu.to(mps_device)
        t_mps = eb.assert_zero_watch_ops(lambda: _fast_block_unit_tril_inv(l_mps), label=f"tril_{n}", dev=mps_device)
        assert float((t_mps.cpu() - t_ref).abs().max()) <= 1e-4

        # Non-contiguous transposed view test
        l_nc = l_cpu.transpose(-2, -1).to(mps_device).transpose(-2, -1)
        t_nc = eb.assert_zero_watch_ops(lambda: _fast_block_unit_tril_inv(l_nc), label=f"tril_nc_{n}", dev=mps_device)
        assert float((t_nc.cpu() - t_ref).abs().max()) <= 1e-4

        if (n & (n - 1)) == 0:
            t_wy = eb.assert_zero_watch_ops(
                lambda: invert_unit_lower_triangular_pow2(l_mps), label=f"wy_tril_{n}", dev=mps_device
            )
            assert float((t_wy.cpu() - t_ref).abs().max()) <= 1e-4

    # Exact 0.0 diff for _safe_l2_norm vs .norm()
    v_norm_test = eb.make_harmonic_tensor((16, 64), seed_phase=0.31, device=mps_device)
    assert float((_safe_l2_norm(v_norm_test, dim=-1) - v_norm_test.norm(dim=-1)).abs().max()) == 0.0

    # Extreme 1e-40 and 1e35 _safe_l2_norm
    assert bool(torch.isfinite(_safe_l2_norm(v_norm_test * 1e-40, dim=-1)).all())
    assert bool(torch.isfinite(_safe_l2_norm(v_norm_test * 1e35, dim=-1)).all())

    # Batched multi-chunk + tail Chunkwise WY forward parity
    k_u = eb.make_harmonic_tensor((2, 2, 75, 16), seed_phase=0.22, device=mps_device)
    v_t = eb.make_harmonic_tensor((2, 2, 75, 16), seed_phase=0.33, device=mps_device)
    q_u = eb.make_harmonic_tensor((2, 2, 75, 16), seed_phase=0.44, device=mps_device)
    eta = torch.tensor([0.55, 0.75], dtype=torch.float32, device=mps_device)
    lam = torch.tensor([0.08, 0.15], dtype=torch.float32, device=mps_device)
    g_g = torch.full((2, 2, 75), 0.7, dtype=torch.float32, device=mps_device)
    r_wy, s_wy, w_wy = eb.assert_zero_watch_ops(
        lambda: chunkwise_wy_widrow_hoff_forward(k_u, v_t, q_u, eta, lam, g_g, chunk_size=32),
        label="wy_75_batched",
        dev=mps_device,
    )
    r_ref, s_ref, w_ref = sequential_widrow_hoff_reference(k_u.cpu(), v_t.cpu(), q_u.cpu(), eta.cpu(), lam.cpu(), g_g.cpu())
    assert float((r_wy.cpu() - r_ref).abs().max()) <= 5e-5
    assert float((s_wy.cpu() - s_ref).abs().max()) <= 5e-5
    assert float((w_wy.cpu() - w_ref).abs().max()) <= 5e-5


@torch.no_grad()
def test_m2_f2_hooked_coalesce_tsallis_and_decide_device(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """F2 boundaries, coalesce_pulses, hooked_coalesce, Tsallis-1.5, and decide_device Zero-Sync parity."""
    from scar_field.byte_shock_simplex import (
        ByteShockFrontEnd,
        SphericalCapSimplexHead,
        compute_causal_pulse_boundaries,
        tsallis15_spherical_cap_probs,
    )

    fe_cpu = ByteShockFrontEnd(
        d_form=64, d_world=64, enable_f2_coalescence=True, f2_coalesce_theta=0.32, f2_max_patch_bytes=6, f2_pulse_mix=0.35
    ).to("cpu")
    fe_mps = ByteShockFrontEnd(
        d_form=64, d_world=64, enable_f2_coalescence=True, f2_coalesce_theta=0.32, f2_max_patch_bytes=6, f2_pulse_mix=0.35
    ).to(mps_device)
    fe_mps.load_state_dict(fe_cpu.state_dict())

    ids_cpu = eb.make_structured_utf8_batch(4, 192, step_idx=3, device="cpu")
    ids_mps = ids_cpu.to(mps_device)
    hf_c, hw_c, s_c = fe_cpu(ids_cpu)
    hf_m, hw_m, s_m = eb.assert_zero_watch_ops(lambda: fe_mps(ids_mps), label="fe_fwd", dev=mps_device)
    assert float((hf_m.cpu() - hf_c).abs().max()) <= 1e-4
    assert float((hw_m.cpu() - hw_c).abs().max()) <= 1e-4

    brk_c = compute_causal_pulse_boundaries(s_c, byte_ids=ids_cpu, coalesce_theta=0.32, max_patch_bytes=6, break_on_ctrl=True)
    brk_m = eb.assert_zero_watch_ops(
        lambda: compute_causal_pulse_boundaries(s_m, byte_ids=ids_mps, coalesce_theta=0.32, max_patch_bytes=6, break_on_ctrl=True),
        label="f2_brk",
        dev=mps_device,
    )
    assert torch.equal(brk_m.cpu(), brk_c)

    pul_c = fe_cpu.coalesce_pulses(ids_cpu)
    pul_m = eb.assert_zero_watch_ops(lambda: fe_mps.coalesce_pulses(ids_mps), label="f2_pulses", dev=mps_device)
    for b in range(4):
        m_c = pul_c["pulse_mask"][b]
        m_m = pul_m["pulse_mask"][b].cpu()
        assert torch.equal(pul_m["pulse_end_idx"][b].cpu()[m_m], pul_c["pulse_end_idx"][b][m_c])
        assert torch.equal(pul_m["pulse_lengths"][b].cpu()[m_m], pul_c["pulse_lengths"][b][m_c])
        assert float((pul_m["pulse_surprise"][b].cpu()[m_m] - pul_c["pulse_surprise"][b][m_c]).abs().max()) <= 1e-5

    # Verify hooked_coalesce remains live on a coalescing stream (theta=2.0 -> multi-byte spans unless spy forces 1-byte)
    fe_hook = ByteShockFrontEnd(
        d_form=64, d_world=64, enable_f2_coalescence=True, f2_coalesce_theta=2.0, f2_max_patch_bytes=6, f2_pulse_mix=0.35
    ).to(mps_device)
    filler_ids = torch.full((4, 32), 97, dtype=torch.long, device=mps_device)
    hf_base, _, _ = fe_hook(filler_ids)
    orig_fn = fe_hook.coalesce_byte_stream
    called = {"n": 0}
    def _spy(b1d, **kw):
        called["n"] += 1
        return [(i, i + 1, 1.0) for i in range(int(b1d.shape[-1]))]
    fe_hook.coalesce_byte_stream = _spy  # type: ignore[method-assign]
    try:
        hf_hooked, _, _ = fe_hook(filler_ids)
        assert called["n"] == 4
        assert float((hf_hooked - hf_base).abs().max()) > 1e-4
    finally:
        del fe_hook.__dict__["coalesce_byte_stream"]
        assert fe_hook.coalesce_byte_stream.__func__ is orig_fn.__func__

    # SphericalCapSimplexHead.decide_device Zero-Sync + decide parity
    head = SphericalCapSimplexHead(64, 64, d_bus=64).to(mps_device)
    hf_1d = eb.make_harmonic_tensor((64,), seed_phase=0.11, device=mps_device)
    hw_1d = eb.make_harmonic_tensor((64,), seed_phase=0.22, device=mps_device)
    dec_t = eb.assert_zero_watch_ops(
        lambda: head.decide_device(hf_1d, hw_1d, require_world_support=True),
        label="decide_device",
        dev=mps_device,
    )
    dec_host = head.decide(hf_1d, hw_1d, require_world_support=True)
    assert int(dec_t[0].cpu().item()) == dec_host.action_byte
    assert abs(float(dec_t[1].cpu().item()) - dec_host.confidence) <= 1e-6
    assert (float(dec_t[7].cpu().item()) >= 0.5) == dec_host.is_vacuum_abstain

    # Tsallis-1.5 V=256 and V=130 parity + NaN propagation parity across V in (1, 256, 513)
    from scar_field.byte_shock_simplex import tsallis15_fenchel_young_loss

    for v_dim in (256, 130):
        z = eb.make_harmonic_tensor((8, v_dim), seed_phase=0.67, device=mps_device, unit_norm=False) * 10.0
        p_m, l_m = eb.assert_zero_watch_ops(lambda: tsallis15_spherical_cap_probs(z), label=f"tsallis_{v_dim}", dev=mps_device)
        p_c, l_c = tsallis15_spherical_cap_probs(z.cpu().double())
        assert float((p_m.cpu().double() - p_c).abs().max()) <= 1e-5
        assert float((l_m.cpu().double() - l_c).abs().max()) <= 1e-4

    for v_dim in (1, 256, 513):
        z_nan = torch.zeros((2, v_dim), dtype=torch.float32, device="cpu")
        z_nan[0, 0] = float("nan")
        if v_dim > 1:
            z_nan[1, 0] = float("nan")
            z_nan[1, 1] = float("inf")
        else:
            z_nan[1, 0] = 0.5
        p_c, l_c = tsallis15_spherical_cap_probs(z_nan)
        p_m, l_m = eb.assert_zero_watch_ops(
            lambda z_t=z_nan.to(mps_device): tsallis15_spherical_cap_probs(z_t),
            label=f"tsallis_nan_{v_dim}",
            dev=mps_device,
        )
        assert torch.equal(torch.isnan(p_m.cpu()), torch.isnan(p_c))
        assert torch.equal(torch.isnan(l_m.cpu()), torch.isnan(l_c))
        tgt = torch.zeros((2,), dtype=torch.long, device="cpu")
        loss_c = tsallis15_fenchel_young_loss(z_nan, tgt)
        loss_m = eb.assert_zero_watch_ops(
            lambda z_t=z_nan.to(mps_device), t_t=tgt.to(mps_device): tsallis15_fenchel_young_loss(z_t, t_t),
            label=f"tsallis_loss_nan_{v_dim}",
            dev=mps_device,
        )
        assert torch.equal(torch.isnan(loss_m.cpu()), torch.isnan(loss_c))


@torch.no_grad()
def test_m2_bus_biorth_stride1_and_uscar_vectorized_parity(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """ChannelSelectiveKalmanScarBus biorth_sync_stride=1 matches step_pulse and vectorized uscar_store.query Zero-Sync."""
    from scar_field.proper_time_bus import ChannelSelectiveKalmanScarBus

    bus = ChannelSelectiveKalmanScarBus(
        64, 64, d_bus=64, d_key=64, num_subspaces=4, biorth_slots=16, biorth_buckets=4, biorth_sync_stride=1
    ).to(mps_device)
    for p in bus.parameters():
        p.requires_grad_(False)

    # Mint 3 same-scale cartridges so vectorized UniversalScarCartridgeStore.query runs
    for idx_c in range(3):
        q_w = eb.make_harmonic_tensor((8, 64), seed_phase=0.15 + 0.3 * idx_c, device=mps_device)
        t_b = eb.make_harmonic_tensor((8, 64), seed_phase=0.45 + 0.3 * idx_c, device=mps_device)
        bus.uscar_store.mint_zero_sgd_rrr(f"c{idx_c}", f"d{idx_c}", q_w, t_b, rank=4)

    hf = eb.make_harmonic_tensor((2, 16, 64), seed_phase=0.12, device=mps_device)
    hw = eb.make_harmonic_tensor((2, 16, 64), seed_phase=0.34, device=mps_device)
    surp = torch.full((2, 16), 0.75, dtype=torch.float32, device=mps_device)

    _, bc_seq, res_seq, st_seq = eb.assert_zero_watch_ops(
        lambda: bus.forward_sequence(hf, hw, surp, state=bus.init_state(2, mps_device), chunk_size=8),
        label="bus_stride1_seq",
        dev=mps_device,
    )

    st_step = bus.init_state(2, mps_device)
    bc_steps = []
    for t in range(16):
        _, bt, _, _ = bus.step_pulse(hf[:, t, :], hw[:, t, :], surp[:, t], state=st_step, mutate_state=True)
        bc_steps.append(bt)
    bc_step_cat = torch.stack(bc_steps, dim=1)
    assert eb.cosine_similarity_flat(bc_seq, bc_step_cat) >= 0.9999
    assert float((st_seq.w_fast - st_step.w_fast).abs().max()) <= 1e-4
    assert bool(torch.isfinite(res_seq).all())


@torch.no_grad()
def test_m2_block64_consolidate_zero_sync_nan_inf(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """Block64KalmanE8Updater.consolidate_domain_precision_ handles NaN/Inf and 0 steps with WATCH_OPS == []."""
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import Block64KalmanE8Updater

    layer = E8SphericalLinear(128, 128, scar_rank=8).to(mps_device)
    for p in layer.parameters():
        p.requires_grad_(False)
    upd = Block64KalmanE8Updater(layer)

    eb.assert_zero_watch_ops(lambda: upd.consolidate_domain_precision_(), label="b64_cons_0", dev=mps_device)
    x_bad = eb.make_harmonic_tensor((8, 128), seed_phase=0.33, device=mps_device)
    x_bad[0, 0] = float("nan")
    x_bad[1, 1] = float("inf")
    eb.assert_zero_watch_ops(
        lambda: upd.consolidate_domain_precision_(x_domain=x_bad),
        label="b64_cons_nan",
        dev=mps_device,
    )
    assert upd.cum_cov_blocks is not None and bool(torch.isfinite(upd.cum_cov_blocks).all())


@torch.no_grad()
def test_m2_dual_wheel_credit_o1_and_uscar_cross_scale_zero_watch_ops(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """BiorthogonalDualWheelAssociativeBus.forward_and_credit_o1 & lazy cross-scale uscar query emit 0 WATCH_OPS."""
    from scar_field.harmonic_native_learning import BiorthogonalDualWheelAssociativeBus
    from scar_field.proper_time_bus import UniversalScarCartridgeStore

    for use_biorth in (True, False):
        for n_bkt in (1, 4):
            dw = BiorthogonalDualWheelAssociativeBus(128, 64, 64, 16, n_bkt).to(mps_device)
            for p in dw.parameters():
                p.requires_grad_(False)
            z = eb.make_harmonic_tensor((2, 16, 128), seed_phase=0.17, device=mps_device)
            s = eb.make_harmonic_tensor((2, 16), seed_phase=0.31, device=mps_device, unit_norm=False).abs().clamp(0.1, 0.99)
            qt = eb.make_harmonic_tensor((2, 64), seed_phase=0.59, device=mps_device)
            out_dw = eb.assert_zero_watch_ops(
                lambda: dw.forward_and_credit_o1(z, s, query_target_bus=qt, use_biorthogonal_dual=use_biorth),
                label=f"dw_credit_b{n_bkt}_{use_biorth}",
                dev=mps_device,
            )
            assert out_dw.shape == (2, 64) and bool(torch.isfinite(out_dw).all())

    # Lazy cross-scale bridge construction inside UniversalScarCartridgeStore.query + mixed same_scale/cross_scale
    store_cs = UniversalScarCartridgeStore(64, 64).to(mps_device)
    store_sm = UniversalScarCartridgeStore(32, 32).to(mps_device)
    store_cs.cartridges["x0"] = store_sm.mint_zero_sgd_rrr(
        "x0",
        "dx",
        eb.make_harmonic_tensor((8, 32), seed_phase=0.7, device=mps_device),
        eb.make_harmonic_tensor((8, 32), seed_phase=0.8, device=mps_device),
        rank=4,
    )
    hw = eb.make_harmonic_tensor((2, 8, 64), seed_phase=0.52, device=mps_device)
    out_lazy, res_lazy = eb.assert_zero_watch_ops(
        lambda: store_cs.query(hw),
        label="uscar_cross_scale_lazy",
        dev=mps_device,
    )
    out_cached, res_cached = eb.assert_zero_watch_ops(
        lambda: store_cs.query(hw),
        label="uscar_cross_scale_cached",
        dev=mps_device,
    )
    assert out_lazy.shape == (2, 8, 64) and bool(torch.isfinite(out_lazy).all())
    assert float((out_lazy - out_cached).abs().max()) <= 1e-6
    assert float((res_lazy - res_cached).abs().max()) <= 1e-6

    # Coexisting same_scale (>= 2) + cross_scale cartridges both contribute cleanly with 0 WATCH_OPS
    for idx_s in range(2):
        store_cs.mint_zero_sgd_rrr(
            f"s{idx_s}",
            f"ds{idx_s}",
            eb.make_harmonic_tensor((8, 64), seed_phase=0.19 + 0.25 * idx_s, device=mps_device),
            eb.make_harmonic_tensor((8, 64), seed_phase=0.41 + 0.25 * idx_s, device=mps_device),
            rank=4,
        )
    out_mix, res_mix = eb.assert_zero_watch_ops(
        lambda: store_cs.query(hw),
        label="uscar_mixed_same_and_cross",
        dev=mps_device,
    )
    assert out_mix.shape == (2, 8, 64) and bool(torch.isfinite(out_mix).all()) and bool(torch.isfinite(res_mix).all())

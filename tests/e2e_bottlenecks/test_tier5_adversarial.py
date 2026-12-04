"""Tier 5 Adversarial Hardening & §6 Peer-Review Gate E2E Tests (MPS / Zero-Sync / IEEE-754).

Covers all 10 Tier 5 adversarial paths identified by Challengers 1 & 2 and Victory Audit:
  1. `test_t5_01`: `spd_cholesky_inv_k64_kernel` barrier determinism (`m=33..64`) + `1e-40` subnormal FTZ
  2. `test_t5_02`: `SurpriseGatedAnomalySCache.ingest` & `PhysicalVQ4ScarCodec.encode` MPS Zero-Sync
  3. `test_t5_03`: `cayley_*` & `msl_e8_fwht64_ternary_vernier_bwd_x(e_x=None)` CPU-created `1e-40` FTZ
  4. `test_t5_04`: `msl_solve_linear_k64` & `_mps_safe_solve_spd_or_linear` CPU/MPS `cond=1e4` & extremes
  5. `test_t5_05`: `UnifiedVoronoiVernierE8Updater` chunking + `chunked_delta_rule_update` + `_fast_block_unit_tril_inv` + `_get_e8_lut_on_dev`
  6. `test_t5_06`: `GhostJumpSpeculativeEngine` partial & zero acceptance cache advance (`SCache` & `MultiSlotSCache`)
  7. `test_t5_07`: `scar_field/triton_kernels.py` `_get_device_e8_luts`, `_get_device_e8_aux`, E8 & `Tsallis-1.5` MPS parity
  8. `test_t5_08`: `MoSGeodesicDomainBank` `k_eff>=3`, heuristic `C(M,k)>32`, `r_max>8`, collinear ties & `NaN` isolation
  9. `test_t5_09`: Combined `ScarFieldEngine.generate_reply(3D=True)` + `MoS(top_k=2)` + `multihop` + `GhostJump` + `0x00` OOC
 10. `test_t5_10`: `KalmanBusState` (single/multi-hop, `compute_causal_origin_sequence`, `generate_reply`) & `SCache`/`MultiSlotSCache` physical `untyped_storage().nbytes()` `O(1)` across `T=64..4096`
"""

from __future__ import annotations

import math
from typing import Any, List

import numpy as np
import pytest
import torch

from tests.e2e_bottlenecks.conftest import (
    assert_driver_memory_bounded,
    assert_zero_watch_ops,
    cosine_similarity_flat,
    make_harmonic_tensor,
    parse_watch_hit_counts,
    profile_watch_ops_dispatch,
)

pytestmark = [pytest.mark.tier5]


def _make_harmonic_spd(batch: int, m: int, cond: float, dev: torch.device, seed: float = 0.7) -> torch.Tensor:
    """Deterministic harmonic SPD matrix `[batch, m, m]` with exact condition number `cond` (0 Gaussian)."""
    from scar_field.e8_lattice import build_harmonic_unit_frame

    q = build_harmonic_unit_frame(m, m, phase_seed=int(round(seed * 1000)) + m, device="cpu").float()
    q_orth, _ = torch.linalg.qr(q)
    exps = torch.linspace(0.0, 1.0, m, dtype=torch.float32)
    s_vals = torch.pow(torch.full((m,), float(cond), dtype=torch.float32), -exps)
    g = (q_orth * s_vals.unsqueeze(0)) @ q_orth.T
    g = 0.5 * (g + g.T)
    return g.unsqueeze(0).expand(batch, m, m).contiguous().to(dev)


@pytest.mark.mps
@torch.no_grad()
def test_t5_01_spd_cholesky_inv_m33_to_m64_determinism_and_subnormal_1e40_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-01: `spd_cholesky_inv_k64_kernel` 2-warp barrier determinism (`m=33..64`) + `1e-40` FTZ."""
    from scar_field.metal_kernels import msl_halley_spd_inv

    for m in (33, 40, 48, 56, 64):
        g_mps = _make_harmonic_spd(8, m, 1e4, mps_device, seed=0.31 * m)
        eye_m = torch.eye(m, dtype=torch.float32, device=mps_device)
        outs: List[torch.Tensor] = []

        def _run_once() -> torch.Tensor:
            return msl_halley_spd_inv(g_mps, n_steps=7)

        for rep_i in range(20):
            if rep_i == 0:
                inv = assert_zero_watch_ops(_run_once, label=f"t5_01_m{m}", dev=mps_device)
            else:
                inv = _run_once()
            outs.append(inv)

        ref0 = outs[0]
        nondet = max(float((o - ref0).abs().amax()) for o in outs[1:])
        batch_spread = float((ref0 - ref0[0:1]).abs().amax())
        sym_err = float((ref0 - ref0.transpose(-2, -1)).abs().amax())
        res_err = float((torch.matmul(g_mps[0], ref0[0]) - eye_m).abs().amax())
        assert nondet == 0.0, f"m={m} nondet={nondet}"
        assert batch_spread == 0.0, f"m={m} batch_spread={batch_spread}"
        assert sym_err == 0.0, f"m={m} sym_err={sym_err}"
        assert res_err < 1e-3, f"m={m} ||G@inv-I||_inf={res_err}"

    # CPU-created 1e-40 subnormal SPD must not FTZ-flush to 1.0
    sub_eye = (torch.eye(8, dtype=torch.float32) * 1e-40).to(mps_device)
    inv_sub = assert_zero_watch_ops(lambda: msl_halley_spd_inv(sub_eye, n_steps=7), label="t5_01_sub", dev=mps_device)
    assert torch.isfinite(inv_sub).all()
    diag_min = float(torch.diagonal(inv_sub).amin())
    off_max = float((inv_sub - torch.diag(torch.diagonal(inv_sub))).abs().amax())
    assert diag_min >= 1e38, f"1e-40 SPD inv flushed to {diag_min}"
    assert off_max == 0.0
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_02_scache_ingest_and_vq4_encode_mps_zero_sync(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-02: `SurpriseGatedAnomalySCache.ingest` & `PhysicalVQ4ScarCodec.encode` on MPS have `WATCH_OPS == []`."""
    from scar_codec.core import PhysicalVQ4ScarCodec, SurpriseGatedAnomalySCache

    scache = SurpriseGatedAnomalySCache(channels=16, num_slots=8, ring_len=16, device=mps_device)
    b0 = scache.physical_bytes()

    frames: List[torch.Tensor] = []
    for t in range(45):
        f = make_harmonic_tensor((16,), seed_phase=0.17 * (t + 1), device=mps_device)
        if t in (34, 35, 36, 37, 38):
            f = f * 25.0  # trigger surprise slot writes + _refresh_orthonormal_keys
        elif t == 40:
            f = torch.full((16,), float("nan"), device=mps_device)
        elif t == 41:
            f = torch.full((16,), float("inf"), device=mps_device)
        frames.append(f)

    def _run_ingest_seq() -> List[torch.Tensor]:
        surp_list: List[torch.Tensor] = []
        for t, fr in enumerate(frames):
            surp_list.append(scache.ingest(fr, t))
        return surp_list

    surps = assert_zero_watch_ops(_run_ingest_seq, label="t5_02_scache_ingest", dev=mps_device)
    assert scache.physical_bytes() == b0
    assert torch.isfinite(surps[34]) and torch.isnan(surps[40]) and torch.isnan(surps[41])
    q_ans = assert_zero_watch_ops(
        lambda: scache.query_associative(make_harmonic_tensor((16,), seed_phase=0.55, device=mps_device)),
        label="t5_02_scache_query",
        dev=mps_device,
    )
    assert torch.isfinite(q_ans).all() and scache.physical_bytes() == b0

    codec = PhysicalVQ4ScarCodec(
        rank=8,
        max_point_spikes=16,
        preserve_nan=True,
        preserve_exact_zeros=True,
    )
    x_mat = make_harmonic_tensor((16, 128), seed_phase=0.41, device=mps_device) * 4.0
    x_mat[0, 5] = 45.0
    x_mat[1, :64] = 0.0
    x_mat[2, 10] = float("nan")
    pkg = assert_zero_watch_ops(lambda: codec.encode(x_mat), label="t5_02_vq4_encode", dev=mps_device)
    dec = codec.decode_full(pkg).to(mps_device)
    assert dec.shape == x_mat.shape
    assert bool(torch.isnan(dec[2, 10]))
    assert float(dec[1, :64].abs().amax()) == 0.0
    assert cosine_similarity_flat(dec[3:], x_mat[3:]) >= 0.95
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_03_cayley_and_e8_bwd_subnormal_1e40_cpu_created_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-03: CPU-created `1e-40` subnormals `.to('mps')` do not FTZ-flush in Cayley fwd/bwd or E8 `bwd_x`."""
    from scar_field.cayley_geodesic import cayley_woodbury_step
    from scar_field.e8_lattice import build_canonical_e8_lut256, fwht64_rademacher, rademacher_signs_det
    from scar_field.metal_kernels import (
        msl_cayley_adjoint_halfstep,
        msl_cayley_woodbury_step,
        msl_conway_sloane_e8_encode,
        msl_e8_fwht64_ternary_vernier_bwd_x,
    )

    for d_dim in (128, 256):
        n_rows = 8
        r_rank = 4
        x_cpu = make_harmonic_tensor((n_rows, d_dim), seed_phase=0.23, device="cpu") * 1e-40
        u_cpu = make_harmonic_tensor((n_rows, d_dim, r_rank), seed_phase=0.41, device="cpu")
        v_cpu = make_harmonic_tensor((n_rows, d_dim, r_rank), seed_phase=0.67, device="cpu")
        gy_cpu = make_harmonic_tensor((n_rows, d_dim), seed_phase=0.83, device="cpu") * 1e-40

        y_cpu = cayley_woodbury_step(x_cpu, u_cpu, v_cpu, 0.5)
        y_mps = assert_zero_watch_ops(
            lambda: msl_cayley_woodbury_step(x_cpu.to(mps_device), u_cpu.to(mps_device), v_cpu.to(mps_device), 0.5),
            label=f"t5_03_cayley_fwd_d{d_dim}",
            dev=mps_device,
        )
        assert y_mps is not None
        assert float(y_mps.abs().amax()) > 0.0
        rel_fwd = float((y_mps.cpu() - y_cpu).abs().amax() / y_cpu.abs().amax().clamp(min=1e-45))
        assert rel_fwd < 1e-3, f"D={d_dim} cayley fwd 1e-40 rel={rel_fwd}"

        res_adj = assert_zero_watch_ops(
            lambda: msl_cayley_adjoint_halfstep(
                y_cpu.to(mps_device), u_cpu.to(mps_device), v_cpu.to(mps_device), 0.5, gy_cpu.to(mps_device)
            ),
            label=f"t5_03_cayley_bwd_d{d_dim}",
            dev=mps_device,
        )
        assert res_adj is not None
        xp_m, gx_m, gu_m, gv_m = res_adj
        assert float(xp_m.abs().amax()) > 0.0 and float(gx_m.abs().amax()) > 0.0
        rel_xp = float((xp_m.cpu() - x_cpu).abs().amax() / x_cpu.abs().amax().clamp(min=1e-45))
        assert rel_xp < 1e-3, f"D={d_dim} cayley bwd xp 1e-40 rel={rel_xp}"

        # Reverse-check gx against CPU reference via forward linearity
        y_rev_cpu = cayley_woodbury_step(gy_cpu, u_cpu, v_cpu, -0.5)
        rel_gx = float((gx_m.cpu() - y_rev_cpu).abs().amax() / y_rev_cpu.abs().amax().clamp(min=1e-45))
        assert rel_gx < 1e-3, f"D={d_dim} cayley bwd gx 1e-40 rel={rel_gx}"
        assert torch.isfinite(gu_m).all() and torch.isfinite(gv_m).all()

    # E8 bwd_x with e_x=None and CPU-created 1e-40 gy
    out_f, in_f = 64, 128
    w_rot = fwht64_rademacher(
        make_harmonic_tensor((out_f, in_f), seed_phase=0.19, device="cpu", unit_norm=False) * 2.5,
        rademacher_signs_det(in_f, "cpu"),
        inverse=False,
    )
    codes_cpu, _, _ = msl_conway_sloane_e8_encode(
        w_rot, build_canonical_e8_lut256("cpu"), need_codes=True, need_dequant_f32=False
    )
    assert codes_cpu is not None
    gy_e8_cpu = make_harmonic_tensor((6, out_f), seed_phase=0.51, device="cpu") * 1e-40
    gx_cpu = msl_e8_fwht64_ternary_vernier_bwd_x(
        gy_e8_cpu, codes_cpu, None, None, 1.0, 0.0, e_x=None
    )
    gx_mps = assert_zero_watch_ops(
        lambda: msl_e8_fwht64_ternary_vernier_bwd_x(
            gy_e8_cpu.to(mps_device), codes_cpu.to(mps_device), None, None, 1.0, 0.0, e_x=None
        ),
        label="t5_03_e8_bwd_1e40",
        dev=mps_device,
    )
    assert float(gx_mps.abs().amax()) > 0.0
    rel_e8 = float((gx_mps.cpu() - gx_cpu).abs().amax() / gx_cpu.abs().amax().clamp(min=1e-45))
    assert rel_e8 < 1e-3, f"E8 bwd_x 1e-40 rel={rel_e8}"
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_04_solve_linear_k64_n1_n64_m96_cond1e4_singular_extremes(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-04: `msl_solve_linear_k64` (`n=1..64, m=96, cond=1e4`, extremes) + CPU/MPS `_mps_safe_solve_spd_or_linear`."""
    from scar_codec.core import _mps_safe_solve_spd_or_linear
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.metal_kernels import msl_solve_linear_k64

    # 1. cond=1e4 across n in (1, 48, 64), m=96 > 64
    for n in (1, 48, 64):
        m = 96
        if n == 1:
            a_cpu = torch.tensor([[3.5]], dtype=torch.float32)
        else:
            q1, _ = torch.linalg.qr(build_harmonic_unit_frame(n, n, phase_seed=100 + n, device="cpu").float())
            q2, _ = torch.linalg.qr(build_harmonic_unit_frame(n, n, phase_seed=300 + n, device="cpu").float())
            s = torch.pow(torch.full((n,), 1e4, dtype=torch.float32), -torch.linspace(0.0, 1.0, n))
            a_cpu = (q1 * s.unsqueeze(0)) @ q2
        b_cpu = make_harmonic_tensor((n, m), seed_phase=0.29 * n + 0.1, device="cpu", unit_norm=False)
        x_ref = torch.linalg.solve(a_cpu.double(), b_cpu.double()).float()

        a_m, b_m = a_cpu.to(mps_device), b_cpu.to(mps_device)
        x_msl = assert_zero_watch_ops(lambda: msl_solve_linear_k64(a_m, b_m), label=f"t5_04_k64_n{n}", dev=mps_device)
        x_msl2 = msl_solve_linear_k64(a_m, b_m)
        assert float((x_msl - x_msl2).abs().amax()) == 0.0
        denom_ref = float(x_ref.abs().amax().clamp(min=1e-12))
        rel_msl = float((x_msl.cpu() - x_ref).abs().amax()) / denom_ref
        assert rel_msl <= 1e-5, f"n={n} m={m} msl rel_err={rel_msl}"

        if n == 48:
            x_cpu_safe = _mps_safe_solve_spd_or_linear(a_cpu, b_cpu)
            x_mps_safe = assert_zero_watch_ops(
                lambda: _mps_safe_solve_spd_or_linear(a_m, b_m), label="t5_04_safe_n48", dev=mps_device
            )
            rel_cpu = float((x_cpu_safe - x_ref).abs().amax()) / denom_ref
            rel_mps = float((x_mps_safe.cpu() - x_ref).abs().amax()) / denom_ref
            assert rel_cpu <= 1e-5, f"CPU safe solve cond=1e4 rel_err={rel_cpu}"
            assert rel_mps <= 1e-5, f"MPS safe solve cond=1e4 rel_err={rel_mps}"

    # 2. Extreme dynamic range diag(1e-40, 1e35, ...), singular rank-1, zero A, NaN/Inf, float16
    diag_vals = torch.tensor([1e-40, 1e35, 1.0, 1e-20], dtype=torch.float32)
    a_ext = torch.diag(diag_vals)
    b_ext = torch.tensor([[2e-40], [3e35], [4.0], [5e-20]], dtype=torch.float32)
    x_ext = assert_zero_watch_ops(
        lambda: msl_solve_linear_k64(a_ext.to(mps_device), b_ext.to(mps_device)),
        label="t5_04_diag_ext",
        dev=mps_device,
    )
    assert torch.isfinite(x_ext).all()
    assert float((x_ext.cpu().squeeze(-1) - torch.tensor([2.0, 3.0, 4.0, 5.0])).abs().amax()) <= 1e-4

    a_sing = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float32, device=mps_device)
    b_sing = torch.tensor([[1.0], [2.0]], dtype=torch.float32, device=mps_device)
    x_sing = msl_solve_linear_k64(a_sing, b_sing)
    assert torch.isfinite(x_sing).all()

    a_zero = torch.zeros((4, 4), dtype=torch.float32, device=mps_device)
    x_zero = msl_solve_linear_k64(a_zero, b_ext.to(mps_device))
    assert float(x_zero.abs().amax()) == 0.0

    a_nan = torch.eye(4, dtype=torch.float32, device=mps_device)
    a_nan[0, 1] = float("nan")
    x_nan = msl_solve_linear_k64(a_nan, b_ext.to(mps_device))
    assert torch.isfinite(x_nan).all()

    a_f16 = torch.eye(8, dtype=torch.float16, device=mps_device) * 2.0
    b_f16 = make_harmonic_tensor((8, 4), dtype=torch.float16, device=mps_device, unit_norm=False)
    x_f16 = msl_solve_linear_k64(a_f16, b_f16)
    assert x_f16.dtype == torch.float16 and torch.isfinite(x_f16).all()
    assert float((x_f16.float() - 0.5 * b_f16.float()).abs().amax()) <= 2e-3
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_05_uvv_effective_chunk_rows_and_delta_rule_tril_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-05: `UVV._effective_chunk_rows`, `chunked_delta_rule_update`, `_fast_block_unit_tril_inv`, `_get_e8_lut_on_dev`."""
    from scar_cache.projections import chunked_delta_rule_update
    from scar_codec.nd_e8 import build_canonical_e8_lut256_np
    from scar_field.e8_lattice import E8SphericalLinear
    from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater
    from scar_field.metal_kernels import _get_e8_lut_on_dev
    from scar_field.proper_time_bus import _fast_block_unit_tril_inv

    # 1. UVV single_chunk_fp32 vs multi-chunk for O=64 and non-multiple O=40
    for out_f, flush_mode, heal_ev in ((64, "hard_zero", 5), (40, "progressive_decay", 2)):
        torch.manual_seed(20261128 + out_f)
        l_single = E8SphericalLinear(128, out_f, scar_rank=8).to(mps_device)
        l_multi = E8SphericalLinear(128, out_f, scar_rank=8).to(mps_device)
        l_multi.load_state_dict(l_single.state_dict())

        u_single = UnifiedVoronoiVernierE8Updater(
            l_single, vernier_bits=8, fast_scar_rank=8, batch_tiles=4, tile_rows=64, flush_mode=flush_mode
        )
        u_multi = UnifiedVoronoiVernierE8Updater(
            l_multi, vernier_bits=8, fast_scar_rank=8, batch_tiles=1, tile_rows=32, flush_mode=flush_mode
        )
        assert u_single._effective_chunk_rows() >= out_f
        assert u_multi._effective_chunk_rows() < out_f

        x_in = make_harmonic_tensor((8, 128), seed_phase=0.33, device=mps_device)
        dy_in = make_harmonic_tensor((8, out_f), seed_phase=0.71, device=mps_device)
        assert_zero_watch_ops(
            lambda: [u_single.step_local_batch_([(x_in, dy_in)], lr=2e-2, heal_every=heal_ev) for _ in range(4)],
            label=f"t5_05_uvv_single_o{out_f}",
            dev=mps_device,
        )
        for _ in range(4):
            u_multi.step_local_batch_([(x_in, dy_in)], lr=2e-2, heal_every=heal_ev)

        y_s = l_single(x_in)
        y_m = l_multi(x_in)
        assert torch.isfinite(y_s).all() and torch.isfinite(y_m).all()
        assert cosine_similarity_flat(y_s, y_m) >= 0.990
        assert float((y_s - y_m).abs().amax()) < 0.05

    # 2. chunked_delta_rule_update across T in (1, 32, 64, 96) + 1e-40 + FLT_MAX
    d_slot = 16
    for t_len in (1, 32, 64, 96):
        w0 = torch.zeros((d_slot, d_slot), dtype=torch.float32, device="cpu")
        k_seq = make_harmonic_tensor((t_len, d_slot), seed_phase=0.19, device="cpu")
        v_seq = make_harmonic_tensor((t_len, d_slot), seed_phase=0.53, device="cpu")
        w_cpu, e_cpu = chunked_delta_rule_update(w0, k_seq, v_seq, decay=0.98, learning_rate=0.5)
        w_mps, e_mps = assert_zero_watch_ops(
            lambda: chunked_delta_rule_update(
                w0.to(mps_device), k_seq.to(mps_device), v_seq.to(mps_device), decay=0.98, learning_rate=0.5
            ),
            label=f"t5_05_delta_t{t_len}",
            dev=mps_device,
        )
        assert float((w_mps.cpu() - w_cpu).abs().amax()) <= 1e-4
        assert float((e_mps.cpu() - e_cpu).abs().amax()) <= 1e-4

    w_sub = torch.zeros((d_slot, d_slot), dtype=torch.float32, device=mps_device)
    k_sub = make_harmonic_tensor((16, d_slot), seed_phase=0.22, device="cpu").to(mps_device) * 1e-40
    v_sub = make_harmonic_tensor((16, d_slot), seed_phase=0.44, device="cpu").to(mps_device) * 1e-40
    w_s, e_s = chunked_delta_rule_update(w_sub, k_sub, v_sub, decay=0.99, learning_rate=0.5)
    assert torch.isfinite(w_s).all() and torch.isfinite(e_s).all()

    fmax = float(torch.finfo(torch.float32).max)
    k_big = make_harmonic_tensor((16, d_slot), seed_phase=0.22, device=mps_device) * (fmax * 0.5)
    v_big = make_harmonic_tensor((16, d_slot), seed_phase=0.44, device=mps_device) * (fmax * 0.5)
    w_b, e_b = chunked_delta_rule_update(w_sub, k_big, v_big, decay=0.99, learning_rate=0.5)
    assert torch.isfinite(w_b).all() and torch.isfinite(e_b).all()

    # 3. _fast_block_unit_tril_inv for n in (1, 32, 64, 65, 128)
    for n in (1, 32, 64, 65, 128):
        raw = make_harmonic_tensor((2, n, n), seed_phase=0.11 * n, device=mps_device, unit_norm=False) * 0.05
        l_strict = torch.tril(raw, diagonal=-1)
        inv_l = assert_zero_watch_ops(
            lambda: _fast_block_unit_tril_inv(l_strict), label=f"t5_05_tril_n{n}", dev=mps_device
        )
        eye_n = torch.eye(n, dtype=torch.float32, device=mps_device)
        err_l = float((torch.matmul(eye_n + l_strict, inv_l) - eye_n).abs().amax())
        assert err_l < 1e-4, f"n={n} tril inv err={err_l}"

    # 4. _get_e8_lut_on_dev uint32 bit-exact parity vs NumPy
    lut_np = build_canonical_e8_lut256_np()
    lut_u32_np = np.ascontiguousarray(lut_np, dtype=np.float32).view(np.uint32)
    for dev in (torch.device("cpu"), mps_device):
        lut_t = _get_e8_lut_on_dev(dev, None).cpu().contiguous().numpy().view(np.uint32)
        assert np.array_equal(lut_t, lut_u32_np)
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_06_ghost_jump_partial_acceptance_advances_scache_and_multislot_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-06: Partial (`0 < acc < K`), zero (`acc == 0`), & full (`acc == K` multi-burst) `GhostJump` cache advance."""
    from scar_cache.core import SCache
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_cache.speculative_ghost_jump import GhostJumpSpeculativeEngine

    class _TokenByTokenDraftModel:
        def __init__(self, script: List[int], dev: torch.device, vocab: int = 32):
            self.script = list(script)
            self.device = dev
            self.vocab = vocab

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            out = torch.full((b, t, self.vocab), -20.0, device=self.device)
            for ti in range(t):
                tok = int(input_ids[0, ti].item()) if input_ids.device.type == "cpu" else None
                # Deterministic lookup via device arithmetic (0 host sync on MPS!)
                tok_f = input_ids[:, ti].float()
                nxt = ((input_ids[:, ti] + 1) % self.vocab).long()
                row_oh = torch.zeros((b, self.vocab), device=self.device)
                row_oh.scatter_(1, nxt.unsqueeze(1), 40.0)
                out[:, ti, :] = out[:, ti, :] + row_oh
                if scache is not None:
                    ph = (tok_f + 1.0).view(b, 1) * 0.23
                    idx = torch.arange(32, device=self.device, dtype=torch.float32).view(1, 32)
                    k = torch.cos(ph + idx * 0.17)
                    v = torch.sin(ph * 1.3 + idx * 0.29)
                    k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    if hasattr(scache, "write_key_value"):
                        scache.write_key_value(k[0], v[0])
                    elif hasattr(scache, "record_scar"):
                        n_sl = int(getattr(scache, "num_slots", 1))
                        scache.record_scar(
                            k.unsqueeze(1).expand(b, n_sl, 32),
                            v.unsqueeze(1).expand(b, n_sl, 32),
                            surprise=0.5,
                        )
                del tok
            return out

    class _TokenByTokenTargetModel:
        def __init__(self, mode: str, dev: torch.device, vocab: int = 32):
            self.mode = mode  # "partial" accepts 2 of 4; "zero" accepts 0 of 4; "full" accepts K of K
            self.device = dev
            self.vocab = vocab

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            out = torch.full((b, t, self.vocab), -20.0, device=self.device)
            for ti in range(t):
                cur = input_ids[:, ti]
                # Partial: match draft (+1) when cur % 3 != 0, else jump (+2)
                # Zero: always jump (+2) so 0 draft tokens match
                # Full: always match draft (+1) so 100% of K draft tokens match across bursts
                if self.mode == "zero":
                    nxt = ((cur + 2) % self.vocab).long()
                elif self.mode == "full":
                    nxt = ((cur + 1) % self.vocab).long()
                else:
                    nxt = torch.where((cur % 3) != 0, (cur + 1) % self.vocab, (cur + 2) % self.vocab).long()
                row_oh = torch.zeros((b, self.vocab), device=self.device)
                row_oh.scatter_(1, nxt.unsqueeze(1), 40.0)
                out[:, ti, :] = out[:, ti, :] + row_oh
                if scache is not None:
                    ph = (cur.float() + 1.0).view(b, 1) * 0.23
                    idx = torch.arange(32, device=self.device, dtype=torch.float32).view(1, 32)
                    k = torch.cos(ph + idx * 0.17)
                    v = torch.sin(ph * 1.3 + idx * 0.29)
                    k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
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

    inp = torch.tensor([[1]], dtype=torch.long, device=mps_device)
    for cache_cls in (SCache, MultiSlotSCache):
        for mode, max_k, max_new in (("partial", 4, 9), ("zero", 4, 9), ("full", 2, 7)):
            d_mod = _TokenByTokenDraftModel([], mps_device)
            t_mod = _TokenByTokenTargetModel(mode, mps_device)
            gj = GhostJumpSpeculativeEngine(d_mod, t_mod, max_draft_tokens=max_k)
            d_cache = cache_cls(slot_dim=32, num_slots=8).to(mps_device)
            t_cache = cache_cls(slot_dim=32, num_slots=8).to(mps_device)

            res, hits = profile_watch_ops_dispatch(
                lambda d_cache=d_cache, t_cache=t_cache, max_new=max_new: gj.generate(
                    inp,
                    max_new_tokens=max_new,
                    draft_cache=d_cache,
                    target_cache=t_cache,
                    slot_dim=32,
                    num_slots=8,
                    temperature=0.0,
                    record_reflex_trace=True,
                    audit_storage_bytes=True,
                    sync_for_timing=False,
                ),
                dev=mps_device,
            )
            counts = parse_watch_hit_counts(hits)
            non_d2h = {k: v for k, v in counts.items() if k != "aten::d2h_copy"}
            assert non_d2h == {}, f"mode={mode} Unexpected sync/watch ops: {hits}"
            assert counts.get("aten::d2h_copy", 0) <= 2
            assert res.draft_storage_discrepancy_bytes == 0
            assert res.target_storage_discrepancy_bytes == 0
            if mode == "partial":
                assert 0 < res.accepted_draft_tokens < res.total_drafted_tokens
            elif mode == "full":
                assert res.accepted_draft_tokens == res.total_drafted_tokens
                assert res.accepted_draft_tokens > max_k
                assert res.target_sweeps >= 3
            else:
                assert res.accepted_draft_tokens == 0

            # Exact sequential step-by-step reference on CPU/MPS
            seq_d_cache = cache_cls(slot_dim=32, num_slots=8).to(mps_device)
            seq_t_cache = cache_cls(slot_dim=32, num_slots=8).to(mps_device)
            seq_d_mod = _TokenByTokenDraftModel([], mps_device)
            seq_t_mod = _TokenByTokenTargetModel(mode, mps_device)
            seq_t_mod(inp, scache=seq_t_cache)
            seq_d_mod(inp, scache=seq_d_cache)
            for tok_id in res.generated_ids[:-1]:
                tok_t = torch.tensor([[tok_id]], dtype=torch.long, device=mps_device)
                seq_t_mod(tok_t, scache=seq_t_cache)
                seq_d_mod(tok_t, scache=seq_d_cache)

            assert int(t_cache.scars_count.sum().item()) > 1
            assert int(d_cache.scars_count.sum().item()) > 1
            assert torch.equal(t_cache.scars_count, seq_t_cache.scars_count)
            assert torch.equal(d_cache.scars_count, seq_d_cache.scars_count)
            assert float((t_cache.W_scar - seq_t_cache.W_scar).abs().amax()) <= 1e-5
            assert float((t_cache.g_target - seq_t_cache.g_target).abs().amax()) <= 1e-5
            assert float((t_cache.z_target - seq_t_cache.z_target).abs().amax()) <= 1e-5
            assert float((d_cache.W_scar - seq_d_cache.W_scar).abs().amax()) <= 1e-5
            assert float((d_cache.g_target - seq_d_cache.g_target).abs().amax()) <= 1e-5
            assert float((d_cache.z_target - seq_d_cache.z_target).abs().amax()) <= 1e-5
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_07_triton_kernels_pure_e8_luts_parity_and_mps_kernels(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-07: `scar_field/triton_kernels.py` `_get_device_e8_luts`, `_get_device_e8_aux`, E8 & `Tsallis-1.5` parity."""
    from scar_codec.nd_e8 import _conway_sloane_e8_assign_np
    from scar_field.triton_kernels import (
        _D8_PAIR_NP,
        _SPINOR_EVEN_NP,
        _get_device_e8_aux,
        _get_device_e8_luts,
        conway_sloane_e8_cuda_fast,
        tsallis15_spherical_cap_probs_fast,
    )

    for dev in (torch.device("cpu"), mps_device):
        d8_t, sp_t = _get_device_e8_luts(dev)
        assert np.array_equal(d8_t.cpu().numpy(), _D8_PAIR_NP.reshape(-1))
        assert np.array_equal(sp_t.cpu().numpy(), _SPINOR_EVEN_NP)
        h8_t, idx8, shifts, h_r_base = _get_device_e8_aux(dev)
        assert h8_t.shape == (8, 8) and torch.isfinite(h8_t).all()
        assert float((h8_t @ h8_t.T - 8.0 * torch.eye(8, device=dev)).abs().amax()) == 0.0
        assert idx8.shape == (1, 8) and shifts.shape == (8,) and h_r_base.shape == (7,)

    harm_rows = make_harmonic_tensor((1024, 8), seed_phase=0.37, device="cpu", unit_norm=False) * 2.5
    edge_rows = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
            [1e-40] * 8,
            [0.0] * 8,
            [-0.0] * 8,
            [1.5, -1.5, 1.5, -1.5, 1.5, -1.5, 1.5, -1.5],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    all_rows = torch.cat([harm_rows, edge_rows], dim=0)
    lut_zeros = torch.zeros((256, 8), dtype=torch.float32)  # only codes are tested here
    zero_blk = np.zeros((all_rows.shape[0] // 8,), dtype=bool)
    codes_np = _conway_sloane_e8_assign_np(all_rows.numpy(), zero_blk)

    codes_cpu, _, _ = conway_sloane_e8_cuda_fast(all_rows, lut_zeros, need_codes=True, need_dequant_f32=False)
    codes_mps, _, _ = assert_zero_watch_ops(
        lambda: conway_sloane_e8_cuda_fast(
            all_rows.to(mps_device), lut_zeros.to(mps_device), need_codes=True, need_dequant_f32=False
        ),
        label="t5_07_conway_mps",
        dev=mps_device,
    )
    assert codes_cpu is not None and codes_mps is not None
    assert np.array_equal(codes_cpu.reshape(-1).numpy(), codes_np)
    assert np.array_equal(codes_mps.reshape(-1).cpu().numpy(), codes_np)

    from scar_cache.core import _tsallis15_spherical_cap_no_ftz
    from scar_field.metal_kernels import msl_tsallis15_cap

    logits_fin = torch.tensor(
        [
            [1.2, -0.3, 0.7, 0.7, -2.0, 0.1, 0.4, -0.9],
            [1e-40, 1e-40, 0.0, -1e-40, 1e-40, 0.0, 0.0, 0.0],
            [1e35, 1e35, -1e35, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        ],
        dtype=torch.float32,
        device=mps_device,
    )
    probs_ts, _ = assert_zero_watch_ops(
        lambda: tsallis15_spherical_cap_probs_fast(logits_fin),
        label="t5_07_tsallis15",
        dev=mps_device,
    )
    assert torch.isfinite(probs_ts).all()
    assert float(probs_ts.amin()) >= 0.0
    assert float((probs_ts.sum(dim=-1) - 1.0).abs().amax()) < 1e-5

    probs_msl_fin, _ = assert_zero_watch_ops(
        lambda: msl_tsallis15_cap(logits_fin),
        label="t5_07_msl_tsallis15_fin",
        dev=mps_device,
    )
    assert torch.isfinite(probs_msl_fin).all()
    assert float((probs_msl_fin.sum(dim=-1) - 1.0).abs().amax()) < 1e-5

    logits_ext = torch.tensor(
        [
            [1.2, -0.3, 0.7, 0.7, -2.0, 0.1, 0.4, -0.9],
            [1e-40, 1e-40, 0.0, -1e-40, 1e-40, 0.0, 0.0, 0.0],
            [1e35, 1e35, -1e35, 0.0, 0.0, 0.0, 0.0, 0.0],
            [float("nan"), 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [float("inf"), 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [float("-inf")] * 8,
        ],
        dtype=torch.float32,
        device=mps_device,
    )
    probs_msl, _ = assert_zero_watch_ops(
        lambda: msl_tsallis15_cap(logits_ext),
        label="t5_07_msl_tsallis15_ext",
        dev=mps_device,
    )
    assert torch.isfinite(probs_msl).all() and float(probs_msl.amin()) >= 0.0
    probs_cap = assert_zero_watch_ops(
        lambda: _tsallis15_spherical_cap_no_ftz(logits_ext, dim=-1),
        label="t5_07_cap_ext",
        dev=mps_device,
    )
    assert torch.isfinite(probs_cap).all()
    assert float(probs_cap.amin()) >= 0.0
    assert float((probs_cap.sum(dim=-1) - 1.0).abs().amax()) < 1e-5
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_08_mos_high_k_heuristic_nonuniform_rank_collinear_and_nan_isolation_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-08: `MoSGeodesicDomainBank` `k_eff>=3`, `C(M,k)>32`, `r_max>8`, collinear ties & `NaN` isolation."""
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank

    d_dim = 64

    def _build_bank(num_exp: int, top_k: int, ranks: tuple[int, ...], *, collinear: bool = False) -> MoSGeodesicDomainBank:
        bank = MoSGeodesicDomainBank(d_dim, d_dim, d_dim, top_k=top_k).to(mps_device)
        poles = build_harmonic_unit_frame(num_exp, d_dim, phase_seed=5150 + num_exp, device=mps_device)
        if collinear and num_exp >= 3:
            poles[1] = poles[0]
            poles[2] = poles[0]
        for idx in range(num_exp):
            sp = bank.register_specialist(
                f"sp_{idx}",
                scar_rank=ranks[idx],
                horizon_kappa=0.0,
                seed=8800 + idx * 19,
                init_pole=poles[idx],
            ).to(mps_device)
            sp.gamma_form.fill_(2.5)
            sp.gamma_world.fill_(2.5)
        for p in bank.parameters():
            p.requires_grad_(False)
        return bank

    hf = make_harmonic_tensor((16, d_dim), seed_phase=0.17, device=mps_device)
    hw = make_harmonic_tensor((16, d_dim), seed_phase=0.43, device=mps_device)
    bc = make_harmonic_tensor((16, d_dim), seed_phase=0.69, device=mps_device)

    # 1. k_eff in (3, 4), collinear poles, heuristic C(9, 2)=36, C(7, 3)=35, and non-uniform r_max=12 > 8
    configs = (
        ("m6_k3_collinear", 6, 3, (4,) * 6, True),
        ("m6_k4", 6, 4, (4,) * 6, False),
        ("m9_k2_heur36", 9, 2, (4,) * 9, False),
        ("m7_k3_heur35", 7, 3, (4,) * 7, False),
        ("m4_k2_nonunif_r12", 4, 2, (4, 8, 12, 4), False),
    )
    for tag, m_exp, k_top, ranks, col in configs:
        bank = _build_bank(m_exp, k_top, ranks, collinear=col)
        yo_f, yo_w = assert_zero_watch_ops(lambda: bank.forward(hf, hw, bc), label=f"t5_08_fwd_{tag}", dev=mps_device)
        ri_f, ri_w = assert_zero_watch_ops(
            lambda: bank.invert_bank(yo_f, yo_w, bc), label=f"t5_08_inv_{tag}", dev=mps_device
        )
        cf, cw = bank.forward(ri_f, ri_w, bc)
        err_f = float((cf - yo_f).abs().amax())
        err_w = float((cw - yo_w).abs().amax())
        assert err_f <= 2e-5 and err_w <= 2e-5, f"{tag} inv err=({err_f}, {err_w})"
        assert cosine_similarity_flat(cf, yo_f) >= 0.9999 and cosine_similarity_flat(cw, yo_w) >= 0.9999

    # 2. NaN row isolation: clean rows must match clean-only baseline
    bank_nan = _build_bank(6, 2, (4,) * 6, collinear=False)
    yo_f_clean, yo_w_clean = bank_nan.forward(hf, hw, bc)
    ri_f_clean, ri_w_clean = bank_nan.invert_bank(yo_f_clean, yo_w_clean, bc)

    hf_mix = hf.clone()
    hw_mix = hw.clone()
    bc_mix = bc.clone()
    hf_mix[3, 7] = float("nan")
    hw_mix[9, 11] = float("nan")
    bc_mix[12, 5] = float("nan")
    yf_mix, yw_mix = assert_zero_watch_ops(
        lambda: bank_nan.forward(hf_mix, hw_mix, bc_mix), label="t5_08_nan_fwd", dev=mps_device
    )
    rf_mix, rw_mix = assert_zero_watch_ops(
        lambda: bank_nan.invert_bank(yf_mix, yw_mix, bc_mix), label="t5_08_nan_inv", dev=mps_device
    )
    clean_idx = [i for i in range(16) if i not in (3, 9, 12)]
    assert float((yf_mix[clean_idx] - yo_f_clean[clean_idx]).abs().amax()) == 0.0
    assert float((yw_mix[clean_idx] - yo_w_clean[clean_idx]).abs().amax()) == 0.0
    assert float((rf_mix[clean_idx] - ri_f_clean[clean_idx]).abs().amax()) <= 1e-6
    assert float((rw_mix[clean_idx] - ri_w_clean[clean_idx]).abs().amax()) <= 1e-6
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_t5_09_engine_generate_reply_3d_mos_topk2_multihop_ghost_jump_ooc_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-09: Combined `generate_reply(3D=True)` + `MoS(top_k=2)` + `multihop` + `GhostJump` + `RepeatDamper` + `0x00` OOC."""
    from scar_field.e8_lattice import build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    torch.manual_seed(20261128)
    d_dim = 64
    cfg = ScarFieldConfig(
        d_form=d_dim,
        d_world=d_dim,
        d_bus=d_dim,
        d_key=d_dim,
        num_macro_cycles=2,
        enable_multihop_buses=True,
        enable_point_flow_3d=True,
        point_flow_num_points=64,
        enable_post_bus_s2_escalation=True,
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    bank = MoSGeodesicDomainBank(d_dim, d_dim, d_dim, top_k=2).to(mps_device)
    poles = build_harmonic_unit_frame(4, d_dim, phase_seed=9101, device=mps_device)
    for idx, name in enumerate(("prose", "reasoning", "code", "epistemic")):
        sp = bank.register_specialist(
            name, scar_rank=4, horizon_kappa=0.10, seed=2026091 + idx * 37, init_pole=poles[idx]
        ).to(mps_device)
        sp.gamma_form.fill_(0.40)
        sp.gamma_world.fill_(0.40)
    eng.mount_mos_domain_bank(bank)
    for p in eng.parameters():
        p.requires_grad_(False)

    st = eng.init_state(1, device=mps_device)
    b0 = int(st.total_state_bytes)
    rep, hits = profile_watch_ops_dispatch(
        lambda: eng.generate_reply(
            "Crystal O(1) MoS+3D",
            state=st,
            max_new_bytes=16,
            enable_ghost_jump_scouts=True,
            apply_repulsive_anti_loop=True,
            require_world_support=False,
            generate_3d_geometry=True,
        ),
        dev=mps_device,
    )
    counts = parse_watch_hit_counts(hits)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts.get(bad, 0) == 0, f"In-cone sync {bad}: {hits}"
    assert counts.get("aten::d2h_copy", 0) <= 2
    assert rep.state_bytes == b0 and int(st.total_state_bytes) == b0
    assert rep.abstained_0x00 is False and rep.bytes_generated > 0 and len(rep.text) > 0
    assert rep.geometry_3d is not None and tuple(rep.geometry_3d.shape) == (1, 64, 4)
    assert bool(torch.isfinite(rep.geometry_3d).all())

    # 0x00 OOC epistemic abstention
    eng.head.vacuum_kappa = 0.99
    rep_ooc, hits_ooc = profile_watch_ops_dispatch(
        lambda: eng.generate_reply(
            "zqvxk unknown",
            max_new_bytes=16,
            enable_ghost_jump_scouts=True,
            apply_repulsive_anti_loop=True,
            require_world_support=True,
            generate_3d_geometry=True,
        ),
        dev=mps_device,
    )
    counts_ooc = parse_watch_hit_counts(hits_ooc)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts_ooc.get(bad, 0) == 0, f"OOC sync {bad}: {hits_ooc}"
    assert counts_ooc.get("aten::d2h_copy", 0) <= 2
    assert rep_ooc.abstained_0x00 is True and rep_ooc.geometry_3d is None
    assert_driver_memory_bounded(mps_device)


def _assert_o1_physical_storage(st: Any, *, label: str) -> None:
    """Recursively verifies that every `KalmanBusState` tensor owns exact `O(1)` physical storage."""
    for name, val in vars(st).items():
        if isinstance(val, torch.Tensor):
            logical_b = int(val.numel() * val.element_size())
            phys_b = int(val.untyped_storage().nbytes())
            assert phys_b == logical_b, (
                f"{label}.{name}: physical untyped_storage={phys_b}B != logical={logical_b}B "
                f"(shape={tuple(val.shape)}, dtype={val.dtype})"
            )
    if getattr(st, "extra_states", None):
        for idx, es in enumerate(st.extra_states):
            _assert_o1_physical_storage(es, label=f"{label}.extra_states[{idx}]")
    assert st.state_memory_breakdown()["total"] == st.total_state_bytes, (
        f"{label}: state_memory_breakdown()['total']={st.state_memory_breakdown()['total']} "
        f"!= total_state_bytes={st.total_state_bytes}"
    )


@pytest.mark.mps
@torch.no_grad()
def test_t5_10_kalman_bus_and_scache_physical_storage_o1_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """T5-10: `KalmanBusState` & `SCache`/`MultiSlotSCache` physical `untyped_storage().nbytes()` `O(1)` across `T=64..4096`."""
    from scar_cache.core import SCache
    from scar_cache.multi_slot import MultiSlotSCache
    from scar_cache.speculative_ghost_jump import recursive_scache_storage_bytes
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from tests.e2e_bottlenecks.conftest import make_structured_utf8_batch

    lengths = (64, 1024, 4096)

    # (a) Single-hop ScarFieldEngine (B=4, d=128, num_macro_cycles=1, enable_multihop_buses=False)
    torch.manual_seed(20261128)
    eng_single = ScarFieldEngine(
        ScarFieldConfig(
            d_form=128,
            d_world=128,
            d_bus=128,
            d_key=128,
            num_macro_cycles=1,
            enable_multihop_buses=False,
            biorth_slots=16,
        )
    ).to(mps_device)
    for p in eng_single.parameters():
        p.requires_grad_(False)

    single_sizes: List[int] = []
    for t_len in lengths:
        x_s = make_structured_utf8_batch(4, t_len, step_idx=t_len, device=mps_device)
        out_s = assert_zero_watch_ops(
            lambda: eng_single.forward_sequence(x_s, adaptive_depth=True, record_inversion_trace=False),
            label=f"t5_10_single_T{t_len}",
            dev=mps_device,
        )
        st_s = out_s["state"]
        _assert_o1_physical_storage(st_s, label=f"single_T{t_len}")
        single_sizes.append(int(st_s.total_state_bytes))
    assert len(set(single_sizes)) == 1, f"Single-hop KalmanBusState not O(1) across T={lengths}: {single_sizes}"

    # (b) Multi-hop ScarFieldEngine (B=2, d=128, num_macro_cycles=2, enable_multihop_buses=True, int8 w_fast)
    eng_multi = ScarFieldEngine(
        ScarFieldConfig(
            d_form=128,
            d_world=128,
            d_bus=128,
            d_key=128,
            num_macro_cycles=2,
            enable_multihop_buses=True,
            biorth_slots=16,
            scache_w_fast_quant_mode="int8",
        )
    ).to(mps_device)
    for p in eng_multi.parameters():
        p.requires_grad_(False)

    multi_sizes: List[int] = []
    for t_len in lengths:
        x_m = make_structured_utf8_batch(2, t_len, step_idx=t_len + 1, device=mps_device)
        out_m = assert_zero_watch_ops(
            lambda: eng_multi.forward_sequence(x_m, adaptive_depth=True, record_inversion_trace=False),
            label=f"t5_10_multi_T{t_len}",
            dev=mps_device,
        )
        st_m = out_m["state"]
        assert st_m.extra_states is not None and len(st_m.extra_states) == 1
        _assert_o1_physical_storage(st_m, label=f"multi_T{t_len}")
        multi_sizes.append(int(st_m.total_state_bytes))
    assert len(set(multi_sizes)) == 1, f"Multi-hop KalmanBusState not O(1) across T={lengths}: {multi_sizes}"

    # (c) Direct ChannelSelectiveKalmanScarBus.compute_causal_origin_sequence with 0x02/0x03 markers at T=64 & T=1024 (B=4)
    bus = eng_single.bus
    for t_len in (64, 1024):
        h_w = make_harmonic_tensor((4, t_len, 128), seed_phase=0.17 * t_len, device=mps_device)
        b_ids = make_structured_utf8_batch(4, t_len, step_idx=t_len, device=mps_device)
        b_ids[:, 7] = 0x02
        b_ids[:, 23] = 0x03
        b_ids[:, t_len - 5] = 0x02
        st0 = eng_single.init_state(4, device=mps_device)
        _, final_h_orig, final_norm, final_cnt, final_frozen = assert_zero_watch_ops(
            lambda: bus.compute_causal_origin_sequence(h_w, st=st0, byte_ids=b_ids),
            label=f"t5_10_origin_T{t_len}",
            dev=mps_device,
        )
        assert int(final_cnt.untyped_storage().nbytes()) == 16
        assert int(final_frozen.untyped_storage().nbytes()) == 4
        assert int(final_norm.untyped_storage().nbytes()) == 16
        assert int(final_h_orig.untyped_storage().nbytes()) == 4 * 128 * 4

    # seq_len == 0 boundary check on compute_causal_origin_sequence
    h_w0 = torch.empty((4, 0, 128), dtype=torch.float32, device=mps_device)
    _, fh0, fn0, fc0, ff0 = bus.compute_causal_origin_sequence(h_w0, st=eng_single.init_state(4, device=mps_device))
    assert int(fc0.untyped_storage().nbytes()) == 16 and int(ff0.untyped_storage().nbytes()) == 4
    assert int(fn0.untyped_storage().nbytes()) == 16 and int(fh0.untyped_storage().nbytes()) == 4 * 128 * 4

    # (d) ScarFieldEngine.generate_reply(..., enable_ghost_jump_scouts=True) with enable_multihop_buses=True
    rep, hits = profile_watch_ops_dispatch(
        lambda: eng_multi.generate_reply(
            "Crystal O(1) physical storage verification prompt",
            max_new_bytes=12,
            enable_ghost_jump_scouts=True,
            apply_repulsive_anti_loop=True,
            require_world_support=False,
        ),
        dev=mps_device,
    )
    counts = parse_watch_hit_counts(hits)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert counts.get(bad, 0) == 0, f"generate_reply sync {bad}: {hits}"
    assert counts.get("aten::d2h_copy", 0) <= 2
    _assert_o1_physical_storage(rep.state, label="generate_reply_multihop")

    # (e) SCache and MultiSlotSCache across T in (64, 1024, 4096)
    sc = SCache(slot_dim=32, num_slots=8).to(mps_device)
    sc_bytes: List[int] = []
    surp_t = torch.full((), 0.5, dtype=torch.float32, device=mps_device)
    for t_len in lengths:
        slots = make_harmonic_tensor((1, t_len, 8, 32), seed_phase=0.11 * t_len, device=mps_device)
        grads = make_harmonic_tensor((1, t_len, 8, 32), seed_phase=0.29 * t_len, device=mps_device)
        assert_zero_watch_ops(
            lambda: sc.record_scar(slots, grads, surprise=surp_t),
            label=f"t5_10_scache_T{t_len}",
            dev=mps_device,
        )
        for buf_name, buf in sc.named_buffers():
            assert int(buf.untyped_storage().nbytes()) == int(buf.numel() * buf.element_size()), (
                f"SCache.{buf_name}: physical={buf.untyped_storage().nbytes()} != logical={buf.numel() * buf.element_size()}"
            )
        sc_bytes.append(recursive_scache_storage_bytes(sc))
    assert len(set(sc_bytes)) == 1, f"SCache physical storage varied across T={lengths}: {sc_bytes}"

    msc = MultiSlotSCache(slot_dim=32, num_slots=8).to(mps_device)
    msc_bytes: List[int] = []
    for t_len in lengths:
        k_seq = make_harmonic_tensor((t_len, 32), seed_phase=0.19 * t_len, device=mps_device)
        v_seq = make_harmonic_tensor((t_len, 32), seed_phase=0.41 * t_len, device=mps_device)
        slots_ms = make_harmonic_tensor((1, t_len, 8, 32), seed_phase=0.13 * t_len, device=mps_device)
        grads_ms = make_harmonic_tensor((1, t_len, 8, 32), seed_phase=0.37 * t_len, device=mps_device)
        assert_zero_watch_ops(
            lambda: (
                msc.write_chunk_key_value(k_seq, v_seq),
                msc.record_gradient_scar(slots_ms, grads_ms, surprise=surp_t),
            ),
            label=f"t5_10_mscache_T{t_len}",
            dev=mps_device,
        )
        for buf_name, buf in msc.named_buffers():
            assert int(buf.untyped_storage().nbytes()) == int(buf.numel() * buf.element_size()), (
                f"MultiSlotSCache.{buf_name}: physical={buf.untyped_storage().nbytes()} != logical={buf.numel() * buf.element_size()}"
            )
        msc_bytes.append(recursive_scache_storage_bytes(msc))
    assert len(set(msc_bytes)) == 1, f"MultiSlotSCache physical storage varied across T={lengths}: {msc_bytes}"

    assert_driver_memory_bounded(mps_device)

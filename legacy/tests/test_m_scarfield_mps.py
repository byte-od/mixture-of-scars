from __future__ import annotations

import gc
import math
import warnings
from typing import List, Tuple

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from scar_cache.projections import chunked_delta_rule_update, delta_rule_update
from scar_cache.sinkhorn_rebasin import project_sinkhorn_bijection
from scar_field.batched_super_fleet import (
    BatchedRiemannianMuon,
    BatchedScarFieldSuperEngine,
    VectorizedMacroScoutFleet,
    VectorizedRoundBatch,
    VectorizedSharedCrystalSwarm,
)
from scar_field.byte_shock_simplex import ByteShockFrontEnd, compute_causal_pulse_boundaries
from scar_field.cayley_geodesic import _unit_rows_with_2e_cache
from scar_field.e8_lattice import (
    E8SphericalLinear,
    build_canonical_e8_lut256,
    project_rows_to_unit_sphere,
    solve_safe,
    svd_reduced_safe,
)
from scar_field.elastic_mos import MoSGeodesicDomainBank
from scar_field.engine import ScarFieldConfig, ScarFieldEngine
from scar_field.harmonic_native_learning import (
    StreamingE8Accum,
    UnifiedVoronoiVernierE8Updater,
    _reverse_chunkwise_wy_adjoint,
    _reverse_chunkwise_wy_adjoint_into_dy_,
)
from scar_field.macro_scout_fleet import MacroScoutSpec
from scar_field.proper_time_bus import (
    ChannelSelectiveKalmanScarBus,
    c1_spherical_cap_resonance,
    chunkwise_wy_channel_selective_scan,
)
from scar_field.triton_kernels import conway_sloane_e8_cuda_fast


def _mps_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _cleanup_mps() -> None:
    gc.collect()
    if _mps_available():
        torch.mps.empty_cache()


def _harmonic_tensor(shape: Tuple[int, ...], device: torch.device, seed: int = 1337) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    idx = torch.arange(n, dtype=torch.float32, device=device)
    vals = torch.cos(0.37 * idx + float(seed) * 0.13) + 0.5 * torch.sin(0.61 * idx - float(seed) * 0.07)
    return vals.reshape(shape)


def _harmonic_bytes(bsz: int, seq_len: int, device: torch.device, offset: int = 0) -> torch.Tensor:
    t = torch.arange(bsz * seq_len, dtype=torch.long, device=device)
    vals = ((t * 73 + 41 + int(offset) * 19) % 251) + 1
    return vals.reshape(bsz, seq_len).to(torch.uint8)


class _MPSWatchMode(TorchDispatchMode):
    """Detects host syncs, nonzero allocations, lift_fresh, CPU linalg, and MPS<->CPU copies."""

    _FORBIDDEN = {
        "aten._local_scalar_dense.default",
        "aten.nonzero.default",
        "aten.nonzero_static.default",
        "aten.is_nonzero.default",
        "aten.lift_fresh.default",
        "aten.lift_fresh_copy.default",
        "aten._linalg_svd.default",
        "aten.linalg_svd.default",
        "aten._linalg_eigh.default",
        "aten.linalg_eigh.default",
        "aten.linalg_qr.default",
        "aten.linalg_lstsq.default",
        "aten._linalg_solve_ex.default",
        "aten._linalg_check_errors.default",
        "aten.linalg_solve.default",
    }

    def __init__(self, track_peak_mps: bool = False) -> None:
        super().__init__()
        self.watch_ops: List[str] = []
        self._track_peak_mps = bool(track_peak_mps)
        self.peak_mps_bytes: int = int(torch.mps.current_allocated_memory()) if (self._track_peak_mps and _mps_available()) else 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        kwargs = kwargs or {}
        name = str(func)
        arg_devs = set()

        def _collect_devs(obj) -> None:
            if isinstance(obj, torch.Tensor):
                arg_devs.add(obj.device.type)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    _collect_devs(item)

        _collect_devs(args)
        _collect_devs(kwargs)

        res = func(*args, **kwargs)

        res_devs = set()

        def _collect_res_devs(obj) -> None:
            if isinstance(obj, torch.Tensor):
                res_devs.add(obj.device.type)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    _collect_res_devs(item)

        _collect_res_devs(res)

        if name in self._FORBIDDEN:
            if "mps" in arg_devs or "mps" in res_devs or "lift_fresh" in name:
                self.watch_ops.append(f"{name}(args={sorted(arg_devs)}, res={sorted(res_devs)})")
        elif ("to_copy" in name or "copy_" in name) and arg_devs != res_devs and ("mps" in arg_devs or "mps" in res_devs):
            self.watch_ops.append(f"{name}(args={sorted(arg_devs)}->res={sorted(res_devs)})")
        if self._track_peak_mps and _mps_available():
            cur = int(torch.mps.current_allocated_memory())
            if cur > self.peak_mps_bytes:
                self.peak_mps_bytes = cur
        return res


def _assert_no_mps_fallback_warnings(caught: List[warnings.WarningMessage]) -> None:
    bad = [
        str(w.message)
        for w in caught
        if ("LinearAlgebra.mm" in str(w.message) or "MPS" in str(w.message) or "fallback" in str(w.message).lower())
    ]
    assert bad == [], f"Unexpected MPS CPU fallback warnings: {bad}"


def _small_cfg(biorth_slots: int = 8) -> ScarFieldConfig:
    return ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_subspaces=4,
        ring_len=8,
        repulsive_len=4,
        base_rank=2,
        num_scars=4,
        s1_steps=1,
        s2_steps=2,
        biorth_slots=biorth_slots,
        biorth_buckets=2,
        biorth_sync_stride=0,
        enable_kalman_fast=True,
        enable_f2_coalescence=True,
        enable_post_bus_s2_escalation=True,
        wy_chunk_size=16,
    )


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_mps_watch_ops_empty_on_active_hot_paths() -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    cfg = _small_cfg(biorth_slots=8)
    eng = ScarFieldEngine(cfg).to(dev)
    trainer = eng.create_harmonic_native_trainer(e8_lr=1e-3, pole_lr=1e-3, scalar_lr=1e-3, heal_every=0)
    b_ids = _harmonic_bytes(2, 32, dev, offset=3)
    ooc = torch.zeros(2, 31, dtype=torch.bool, device=dev)
    ooc[:, 0] = True
    tmask = torch.ones(2, 31, dtype=torch.float32, device=dev)

    # Warmup lazy caches once
    _ = eng.forward_sequence(b_ids, adaptive_depth=True)
    _ = eng.compute_loss(b_ids, out_of_cone_mask=ooc, target_loss_mask=tmask)
    _ = trainer.step_batch_(b_ids, out_of_cone_mask=ooc, target_loss_mask=tmask)

    batched = BatchedScarFieldSuperEngine(eng, num_replicas=2, shared_crystal=False).to(dev)
    opt = BatchedRiemannianMuon(list(batched.parameters()), num_replicas=2, lr=1e-3, scalar_lr=1e-3)
    b_rep = b_ids.unsqueeze(0).expand(2, 2, 32).contiguous()
    _ = batched.forward_sequence_batched(b_rep, adaptive_depth=True)

    fleet = VectorizedMacroScoutFleet(
        eng,
        scout_specs=[
            MacroScoutSpec(name="code", weight=1.0, lr_scale=1.0, owns_biorth_organ=True),
            MacroScoutSpec(name="prose", weight=1.0, lr_scale=1.0, owns_biorth_organ=False),
        ],
        auto_heal_e8=False,
        enable_sinkhorn_rebasin=True,
    )
    # Warmup fleet merge once
    _ = fleet.merge_bank_into_master(local_steps=1)

    lut = build_canonical_e8_lut256(device=dev)
    w_e8 = _harmonic_tensor((64, 64), dev, seed=77)
    _ = conway_sloane_e8_cuda_fast(w_e8, lut, need_codes=True, need_dequant_f32=True)

    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=1).to(dev)
    bank.register_specialist("dom0", scar_rank=4, seed=11)
    bank.register_specialist("dom1", scar_rank=4, seed=29)
    hf_in = torch.nn.functional.normalize(_harmonic_tensor((16, 64), dev, seed=1), dim=-1)
    hw_in = torch.nn.functional.normalize(_harmonic_tensor((16, 64), dev, seed=2), dim=-1)
    bc_in = torch.nn.functional.normalize(_harmonic_tensor((16, 64), dev, seed=3), dim=-1)
    hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm:
            _ = eng.forward_sequence(b_ids, adaptive_depth=True)
            _ = eng.compute_loss(b_ids, out_of_cone_mask=ooc, target_loss_mask=tmask)
            _ = trainer.step_batch_(b_ids, out_of_cone_mask=ooc, target_loss_mask=tmask)
            _ = batched.forward_sequence_batched(b_rep, adaptive_depth=True)
            for p in batched.parameters():
                p.grad = _harmonic_tensor(tuple(p.shape), dev, seed=9) * 1e-2
            opt.step()
            _ = conway_sloane_e8_cuda_fast(w_e8, lut, need_codes=True, need_dequant_f32=True)
            _ = fleet.merge_bank_into_master(local_steps=1)
            _ = bank.forward(hf_in, hw_in, bc_in)
            _ = bank.invert_bank(hf_out, hw_out, bc_in, max_iters=3)

    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"Forbidden MPS sync/copy/linalg ops detected: {wm.watch_ops}"
    _cleanup_mps()


def _sequential_pulse_boundaries_ref(
    fe: ByteShockFrontEnd,
    surprise: torch.Tensor,
    byte_ids: torch.Tensor,
    coalesce_theta: float,
    max_patch_bytes: int,
    break_on_ctrl: bool,
    prior_patch_age: torch.Tensor | None,
    hist_len: int,
) -> torch.Tensor:
    bsz, seq_len = surprise.shape
    is_new = torch.zeros(bsz, seq_len, dtype=torch.bool, device="cpu")
    s_cpu = surprise.detach().cpu()
    b_cpu = byte_ids.detach().cpu()
    pa_cpu = prior_patch_age.detach().cpu().tolist() if prior_patch_age is not None else [None] * bsz
    for b in range(bsz):
        spans = fe.coalesce_byte_stream(
            b_cpu[b],
            coalesce_theta=coalesce_theta,
            max_patch_bytes=max_patch_bytes,
            break_on_ctrl=break_on_ctrl,
            surprise_1d=s_cpu[b],
            prior_patch_age=int(pa_cpu[b]) if pa_cpu[b] is not None else None,
            hist_len=hist_len,
        )
        for st, _, _ in spans:
            is_new[b, st] = True
    return is_new


@pytest.mark.parametrize("max_patch_bytes", [1, 4, 6])
@pytest.mark.parametrize("break_on_ctrl", [False, True])
def test_f2_vectorized_vs_sequential_parity_cpu_and_mps(max_patch_bytes: int, break_on_ctrl: bool) -> None:
    fe_cpu = ByteShockFrontEnd(d_form=64, d_world=64, enable_f2_coalescence=True)
    devices = [torch.device("cpu")]
    if _mps_available():
        devices.append(torch.device("mps:0"))
    for dev in devices:
        surp = (0.5 + 0.5 * torch.cos(torch.arange(3 * 47, dtype=torch.float32, device=dev) * 0.43)).reshape(3, 47)
        b_ids = _harmonic_bytes(3, 47, dev, offset=5)
        b_ids[0, 5] = 0x02
        b_ids[1, 12] = 0x04
        b_ids[2, 0] = 0x03
        pa = torch.tensor([0, 2, 5], dtype=torch.int32, device=dev)

        for hist_len in (0, 8):
            is_new, p_age = compute_causal_pulse_boundaries(
                surp,
                byte_ids=b_ids,
                coalesce_theta=0.45,
                max_patch_bytes=max_patch_bytes,
                break_on_ctrl=break_on_ctrl,
                prior_patch_age=pa if hist_len > 0 else None,
                hist_len=hist_len,
                return_final_age=True,
            )
            ref_new = _sequential_pulse_boundaries_ref(
                fe_cpu,
                surp,
                b_ids,
                0.45,
                max_patch_bytes,
                break_on_ctrl,
                pa if hist_len > 0 else None,
                hist_len,
            )
            assert int((is_new.cpu() != ref_new).sum().item()) == 0
            assert p_age.shape == (3,)

    if _mps_available():
        fe_mps = ByteShockFrontEnd(d_form=64, d_world=64, enable_f2_coalescence=True).to("mps:0")
        fe_mps.load_state_dict(fe_cpu.state_dict())
        b_cpu = _harmonic_bytes(2, 48, torch.device("cpu"), offset=11)
        hf_c, hw_c, su_c = fe_cpu(b_cpu)
        hf_m, hw_m, su_m = fe_mps(b_cpu.to("mps:0"))
        for tc, tm in ((hf_c, hf_m), (hw_c, hw_m), (su_c, su_m)):
            assert torch.allclose(tc, tm.cpu(), atol=2e-4, rtol=2e-4)
        _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_reverse_chunkwise_wy_adjoint_parity_and_workspace_bound() -> None:
    _cleanup_mps()
    cfg = _small_cfg(biorth_slots=4)
    eng_cpu = ScarFieldEngine(cfg)
    eng_mps = ScarFieldEngine(cfg).to("mps:0")
    eng_mps.load_state_dict(eng_cpu.state_dict())

    tr_cpu = eng_cpu.create_harmonic_native_trainer(e8_lr=1e-3, pole_lr=1e-3, scalar_lr=1e-3, heal_every=0)
    tr_mps = eng_mps.create_harmonic_native_trainer(e8_lr=1e-3, pole_lr=1e-3, scalar_lr=1e-3, heal_every=0)

    b_cpu = _harmonic_bytes(2, 64, torch.device("cpu"), offset=17)
    b_mps = b_cpu.to("mps:0")
    init_bus_params = [p.detach().clone() for p in eng_cpu.bus.parameters()]

    # Compare exact per-bus parameter update deltas & propagated grads after 1 joint O(1) credit pass
    out_c = eng_cpu.forward_sequence(b_cpu, adaptive_depth=True)
    out_m = eng_mps.forward_sequence(b_mps, adaptive_depth=True)
    g_bus_c = _harmonic_tensor(tuple(out_c["bus_ctx"].shape), torch.device("cpu"), seed=31) * 0.25
    ghf_c, ghw_c = tr_cpu._credit_bus_joint_o1_(
        eng_cpu.bus,
        out_c["h_form"],
        out_c["h_world"],
        out_c["surprise"],
        out_c["bus_ctx"],
        g_bus_c,
        byte_ids=b_cpu,
    )
    ghf_m, ghw_m = tr_mps._credit_bus_joint_o1_(
        eng_mps.bus,
        out_m["h_form"],
        out_m["h_world"],
        out_m["surprise"],
        out_m["bus_ctx"],
        g_bus_c.to("mps:0"),
        byte_ids=b_mps,
    )
    for gc_t, gm_t in ((ghf_c, ghf_m), (ghw_c, ghw_m)):
        cos_g = float(
            torch.nn.functional.cosine_similarity(
                gc_t.reshape(1, -1), gm_t.cpu().reshape(1, -1)
            ).item()
        )
        assert cos_g >= 0.9999, f"WY Adjoint input grad CPU vs MPS mismatch: cos={cos_g}"

    checked_params = 0
    for p0, p_c, p_m in zip(init_bus_params, eng_cpu.bus.parameters(), eng_mps.bus.parameters()):
        dc = (p_c.detach() - p0).float().reshape(-1)
        dm = (p_m.detach().cpu() - p0).float().reshape(-1)
        if dc.norm() > 1e-7 and dm.norm() > 1e-7:
            cos_p = float(torch.nn.functional.cosine_similarity(dc.unsqueeze(0), dm.unsqueeze(0)).item())
            assert cos_p >= 0.9999, f"WY Adjoint param update CPU vs MPS mismatch: cos={cos_p}"
            checked_params += 1
    assert checked_params >= 1

    # Verify T=4096 runs with Metal temporary workspace <= 64 MB
    _cleanup_mps()
    b_long = _harmonic_bytes(2, 4096, torch.device("mps:0"), offset=23)
    mem_before = int(torch.mps.current_allocated_memory())
    out_long = eng_mps.forward_sequence(b_long, adaptive_depth=True)
    g_bus_l = _harmonic_tensor(tuple(out_long["bus_ctx"].shape), torch.device("mps:0"), seed=41) * 1e-3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = tr_mps._credit_bus_joint_o1_(
            eng_mps.bus,
            out_long["h_form"],
            out_long["h_world"],
            out_long["surprise"],
            out_long["bus_ctx"],
            g_bus_l,
            byte_ids=b_long,
        )
    mem_after = int(torch.mps.current_allocated_memory())
    _assert_no_mps_fallback_warnings(caught)
    assert (mem_after - mem_before) <= 64 * 1024 * 1024
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_mps_e8_quantization_zero_code_diffs_vs_cpu() -> None:
    _cleanup_mps()
    rows, cols = 4112, 64
    idx = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    jdx = torch.arange(cols, dtype=torch.float32).unsqueeze(0)
    w_cpu = torch.cos(0.17 * idx + 0.31 * jdx) + 0.5 * torch.sin(0.29 * idx - 0.11 * jdx)
    # Inject exact tie-heavy Gosset E8 lattice boundary cases on first 256 rows
    tie_pattern = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5], dtype=torch.float32).repeat(1, 8)
    w_cpu[:128] = tie_pattern
    w_cpu[128:256] = tie_pattern * 1.0000001

    lut_cpu = build_canonical_e8_lut256(device=torch.device("cpu"))
    lut_mps = lut_cpu.to("mps:0")

    codes_cpu, dq_cpu, _ = conway_sloane_e8_cuda_fast(w_cpu, lut_cpu, need_codes=True, need_dequant_f32=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        codes_mps, dq_mps, _ = conway_sloane_e8_cuda_fast(
            w_cpu.to("mps:0"), lut_mps, need_codes=True, need_dequant_f32=True
        )
    _assert_no_mps_fallback_warnings(caught)
    assert codes_cpu is not None and codes_mps is not None
    diffs = int((codes_cpu != codes_mps.cpu()).sum().item())
    assert diffs == 0, f"Expected 0 E8 code diffs between CPU and MPS, got {diffs}"
    assert dq_cpu is not None and dq_mps is not None
    assert torch.allclose(dq_cpu, dq_mps.cpu(), atol=1e-5, rtol=1e-5)
    _cleanup_mps()


def test_o1_runtime_memory_invariance_and_default_no_inversion_trace() -> None:
    dev = torch.device("mps:0") if _mps_available() else torch.device("cpu")
    eng = ScarFieldEngine(_small_cfg(biorth_slots=8)).to(dev)
    state = eng.bus.init_state(batch_size=1, device=dev)
    base_bytes = state.total_state_bytes
    for t_len in (512, 1024, 2048, 4096):
        b_ids = _harmonic_bytes(1, t_len, dev, offset=t_len)
        out = eng.forward_sequence(b_ids, state=state, adaptive_depth=True)
        state = out["state"]
        assert eng._last_cycle_inversion_trace is None
        assert state.total_state_bytes - base_bytes == 0
    _cleanup_mps()


def test_delta_rule_update_zero_keys_extreme_values_finite() -> None:
    devices = [torch.device("cpu")]
    if _mps_available():
        devices.append(torch.device("mps:0"))
    for dev in devices:
        w0 = _harmonic_tensor((2, 16, 16), dev, seed=5)
        keys = torch.zeros((2, 8, 16), dtype=torch.float32, device=dev)
        vals = torch.full((2, 8, 16), 1e38, dtype=torch.float32, device=dev)
        dw1, err1 = delta_rule_update(w0, keys[:, 0], vals[:, 0], learning_rate=1.0)
        assert torch.isfinite(dw1).all() and torch.isfinite(err1).all()
        w2, err = chunked_delta_rule_update(w0, keys, vals, decay=0.99, learning_rate=1.0)
        assert torch.isfinite(w2).all() and torch.isfinite(err).all()
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_native_mps_linalg_zero_cpu_fallback_warnings() -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    mat = _harmonic_tensor((48, 32), dev, seed=101)
    spd = mat.T @ mat + torch.eye(32, dtype=torch.float32, device=dev)
    rhs = _harmonic_tensor((32, 4), dev, seed=103)

    e8 = E8SphericalLinear(64, 64, scar_rank=4).to(dev)
    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=2).to(dev)
    bank.register_specialist("d0", scar_rank=4, seed=13)
    bank.register_specialist("d1", scar_rank=4, seed=17)
    bank.register_specialist("d2", scar_rank=4, seed=19)
    hf = torch.nn.functional.normalize(_harmonic_tensor((12, 64), dev, seed=21), dim=-1)
    hw = torch.nn.functional.normalize(_harmonic_tensor((12, 64), dev, seed=22), dim=-1)
    bc = torch.nn.functional.normalize(_harmonic_tensor((12, 64), dev, seed=23), dim=-1)
    hf_o, hw_o = bank.forward(hf, hw, bc)

    aff = _harmonic_tensor((24, 24), dev, seed=55)
    eng = ScarFieldEngine(_small_cfg(biorth_slots=4)).to(dev)
    par_hw = torch.nn.functional.normalize(_harmonic_tensor((16, 4, 64), dev, seed=67), dim=-1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        u, s, vh = svd_reduced_safe(mat)
        sol = solve_safe(spd, rhs)
        e8.heal_residual_scars_svd()
        hf_inv, hw_inv = bank.invert_bank(hf_o, hw_o, bc, max_iters=4)
        perm = project_sinkhorn_bijection(aff, sinkhorn_iters=6, refine_swaps=True)
        u_lang = eng.bus.calibrate_golden_slice_nullspace(par_hw, k_lang=4)

    _assert_no_mps_fallback_warnings(caught)
    assert torch.isfinite(u).all() and torch.isfinite(s).all() and torch.isfinite(vh).all()
    assert torch.isfinite(sol).all()
    assert torch.isfinite(hf_inv).all() and torch.isfinite(hw_inv).all()
    assert perm.shape == (24,) and u_lang.shape == (64, 4)
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_mos_invert_bank_topk2_zero_sync_and_exact_on_mps() -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    configs = [
        ("picard", 4, 2, [4, 4, 4, 4], 0.35, 32),
        ("forced_lm_1", 4, 2, [4, 4, 4, 4], 2.5, 1),
        ("forced_lm_2", 4, 2, [4, 4, 4, 4], 2.5, 2),
        ("non_uniform_rank", 4, 2, [4, 8, 4, 8], 2.5, 1),
        ("m6_topk2", 6, 2, [4, 4, 4, 4, 4, 4], 2.5, 1),
    ]
    for label, m_cnt, top_k, ranks, gam_val, max_iters in configs:
        bank = MoSGeodesicDomainBank(64, 64, 64, top_k=top_k).to(dev)
        for d_idx in range(m_cnt):
            sp = bank.register_specialist(f"dom{d_idx}", scar_rank=ranks[d_idx], horizon_kappa=0.15, seed=101 + 37 * d_idx)
            sp.gamma_form.fill_(gam_val)
            sp.gamma_world.fill_(gam_val)
        hf_in = project_rows_to_unit_sphere(_harmonic_tensor((24, 64), dev, seed=11 + m_cnt))
        hw_in = project_rows_to_unit_sphere(_harmonic_tensor((24, 64), dev, seed=23 + m_cnt))
        bc_in = project_rows_to_unit_sphere(_harmonic_tensor((24, 64), dev, seed=37 + m_cnt))
        hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

        # Warmup _MOS_COMBS_CACHE once before watching
        if label == "picard":
            _ = bank.invert_bank(hf_out, hw_out, bc_in, max_iters=1)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _MPSWatchMode() as wm:
                hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc_in, max_iters=max_iters, tol=1e-6)
        _assert_no_mps_fallback_warnings(caught)
        assert wm.watch_ops == [], f"{label}: Forbidden MPS ops detected: {wm.watch_ops}"

        hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
        cos_f = float(torch.nn.functional.cosine_similarity(hf_chk.reshape(1, -1), hf_out.reshape(1, -1)).item())
        cos_w = float(torch.nn.functional.cosine_similarity(hw_chk.reshape(1, -1), hw_out.reshape(1, -1)).item())
        assert cos_f >= 0.9999, f"{label}: hf cosine={cos_f}"
        assert cos_w >= 0.9999, f"{label}: hw cosine={cos_w}"
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
@pytest.mark.parametrize("use_uvv,fast_r", [(False, 0), (True, 0), (True, 4)])
def test_trainer_heal_every_1_zero_sync_on_mps(use_uvv: bool, fast_r: int) -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    cfg = _small_cfg(biorth_slots=8)
    eng = ScarFieldEngine(cfg).to(dev)
    if use_uvv:
        eng.freeze_to_packed_e8()
    trainer = eng.create_harmonic_native_trainer(
        e8_lr=1e-3,
        pole_lr=1e-3,
        scalar_lr=1e-3,
        heal_every=1,
        use_unified_voronoi_vernier=use_uvv,
        fast_scar_rank=fast_r,
    )
    b_ids = _harmonic_bytes(2, 32, dev, offset=7)
    ooc = torch.zeros(2, 31, dtype=torch.bool, device=dev)
    tmask = torch.ones(2, 31, dtype=torch.float32, device=dev)

    # Warmup one-time pole/hadamard caches
    _ = trainer.step_batch_(b_ids, out_of_cone_mask=ooc, target_loss_mask=tmask, async_mode=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm:
            _ = trainer.step_batch_(b_ids, out_of_cone_mask=ooc, target_loss_mask=tmask, async_mode=True)
            _ = trainer.step_batch_(b_ids, out_of_cone_mask=ooc, target_loss_mask=tmask, async_mode=True)
    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"(uvv={use_uvv}, fast_r={fast_r}) heal_every=1 ops: {wm.watch_ops}"
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
@pytest.mark.parametrize("auto_heal", [False, True])
def test_frozen_macro_scout_fleet_and_shared_swarm_zero_sync_on_mps(auto_heal: bool) -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    cfg = _small_cfg(biorth_slots=4)
    eng = ScarFieldEngine(cfg).to(dev)
    eng.freeze_to_packed_e8()

    fleet = VectorizedMacroScoutFleet(
        eng,
        scout_specs=[
            MacroScoutSpec(name="code", weight=1.0, lr_scale=1.0, owns_biorth_organ=True),
            MacroScoutSpec(name="prose", weight=1.0, lr_scale=1.0, owns_biorth_organ=False),
        ],
        auto_heal_e8=auto_heal,
        enable_sinkhorn_rebasin=True,
    )
    b_rep = _harmonic_bytes(2, 32, dev, offset=13).unsqueeze(0).expand(2, 2, 32).contiguous()

    def _round_fn(bank, h_step: int, states):
        return VectorizedRoundBatch(byte_ids=b_rep, state_in=states)

    # Warmup lazy caches once
    _ = fleet.run_vectorized_round(_round_fn, local_steps=1, merge_after=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm:
            _ = fleet.run_vectorized_round(_round_fn, local_steps=2, merge_after=True)
    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"Frozen MacroScoutFleet (auto_heal={auto_heal}) ops: {wm.watch_ops}"

    swarm = VectorizedSharedCrystalSwarm(eng, num_workers=2, auto_heal_e8=auto_heal, enable_sinkhorn_rebasin=True)
    _ = swarm.run_vectorized_swarm_round(_round_fn, local_steps=1, distill_after=True)
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm2:
            _ = swarm.run_vectorized_swarm_round(_round_fn, local_steps=1, distill_after=True)
    _assert_no_mps_fallback_warnings(caught2)
    assert wm2.watch_ops == [], f"Frozen SharedCrystalSwarm (auto_heal={auto_heal}) ops: {wm2.watch_ops}"
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
@pytest.mark.parametrize("d_world", [128, 256])
def test_golden_slice_nullspace_zero_sync_on_mps(d_world: int) -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    bus = ChannelSelectiveKalmanScarBus(d_form=d_world, d_world=d_world, d_bus=d_world, d_key=d_world).to(dev)
    par_ok = torch.nn.functional.normalize(_harmonic_tensor((4, 3, d_world), dev, seed=17), dim=-1)
    par_zero = par_ok[:, :1, :].expand(4, 3, d_world).contiguous()
    par_nan = par_ok.clone()
    par_nan[0, 0, 0] = float("nan")
    u_in = _harmonic_tensor((d_world, 8), dev, seed=29)
    u_nan = u_in.clone()
    u_nan[0, 0] = float("nan")

    # Warmup
    _ = bus.calibrate_golden_slice_nullspace(par_ok, k_lang=8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm:
            u_cal = bus.calibrate_golden_slice_nullspace(par_ok, k_lang=8)
            u_z = bus.calibrate_golden_slice_nullspace(par_zero, k_lang=8)
            u_n = bus.calibrate_golden_slice_nullspace(par_nan, k_lang=8)
            u_att = bus.attach_language_nullspace(u_in)
            u_att_n = bus.attach_language_nullspace(u_nan)
    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"GoldenSlice nullspace d_world={d_world} ops: {wm.watch_ops}"

    for mat in (u_cal, u_att):
        nrm_cols = torch.linalg.vector_norm(mat, ord=2, dim=0)
        act = nrm_cols > 0.5
        assert int(act.sum().item()) > 0
        u_act = mat[:, act]
        orth_err = float((u_act.T @ u_act - torch.eye(u_act.shape[1], device=dev)).abs().max().item())
        assert orth_err < 1e-4, f"orth_err={orth_err}"
    assert float(u_z.abs().max().item()) == 0.0
    assert float(u_n.abs().max().item()) == 0.0
    assert float(u_att_n.abs().max().item()) == 0.0
    _cleanup_mps()


@pytest.mark.parametrize("seq_len,dim,g_cnt", [(17, 128, 8), (73, 128, 8), (192, 384, 16), (256, 384, 16)])
def test_reverse_chunkwise_wy_adjoint_matches_autograd_oracle_cpu_and_mps(seq_len: int, dim: int, g_cnt: int) -> None:
    devices = [torch.device("cpu")]
    if _mps_available():
        devices.append(torch.device("mps:0"))
    d_sub = dim // g_cnt
    for dev in devices:
        bsz = 2
        q = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, dim), dev, seed=11))
        k_ctx = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, dim), dev, seed=23))
        v_unit = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, dim), dev, seed=37))
        beta = (0.15 + 0.65 * (0.5 + 0.5 * torch.cos(torch.arange(bsz * seq_len * g_cnt, dtype=torch.float32, device=dev) * 0.19))).reshape(bsz, seq_len, g_cnt)
        g_kal = _harmonic_tensor((bsz, seq_len, g_cnt, d_sub), dev, seed=51) * 0.25

        # Autograd oracle on exact pre-write recurrence (`o_t = W_{t-1} q_t`, `W_t = W_{t-1} + b_t (v_t - W_{t-1} k_t) k_t^T`)
        with torch.enable_grad():
            q_o = q.detach().clone().requires_grad_(True)
            k_o = k_ctx.detach().clone().requires_grad_(True)
            v_o = v_unit.detach().clone().requires_grad_(True)
            b_o = beta.detach().clone().requires_grad_(True)
            w_cur = torch.zeros(bsz, g_cnt, d_sub, dim, dtype=torch.float32, device=dev)
            loss = torch.zeros((), dtype=torch.float32, device=dev)
            vg_o = v_o.reshape(bsz, seq_len, g_cnt, d_sub)
            for t in range(1, seq_len):
                o_t = torch.matmul(q_o[:, t : t + 1, :].unsqueeze(1), w_cur.transpose(-2, -1)).squeeze(2)
                loss = loss + (o_t * g_kal[:, t, :, :]).sum()
                kw = torch.matmul(k_o[:, t - 1 : t, :].unsqueeze(1), w_cur.transpose(-2, -1)).squeeze(2)
                u_t = b_o[:, t, :].unsqueeze(-1) * (vg_o[:, t, :, :] - kw)
                w_cur = w_cur + torch.matmul(u_t.unsqueeze(-1), k_o[:, t - 1, :].unsqueeze(1).unsqueeze(-2))
            ref_q, ref_k, ref_v, ref_b = torch.autograd.grad(loss, (q_o, k_o, v_o, b_o))

        if dev.type == "mps":
            with _MPSWatchMode() as wm:
                dq, dk, dv, db = _reverse_chunkwise_wy_adjoint(q, k_ctx, v_unit, beta, g_kal, wy_chunk_size=32)
            assert wm.watch_ops == [], f"Reverse WY Adjoint MPS ops: {wm.watch_ops}"
        else:
            dq, dk, dv, db = _reverse_chunkwise_wy_adjoint(q, k_ctx, v_unit, beta, g_kal, wy_chunk_size=32)

        assert float(dv[:, -1, :].abs().max().item()) <= 1e-6
        assert float(db[:, -1, :].abs().max().item()) <= 1e-6
        for name, got, ref in (("q", dq, ref_q), ("k", dk, ref_k), ("v", dv, ref_v), ("b", db, ref_b)):
            cos_v = float(torch.nn.functional.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item())
            assert cos_v >= 0.9999, f"({dev.type}, T={seq_len}, D={dim}) {name} cos={cos_v}"
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_credit_bus_joint_o1_t4096_memory_bound_and_zero_sync() -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    cfg = ScarFieldConfig(
        d_form=128,
        d_world=384,
        d_bus=384,
        d_key=384,
        num_subspaces=16,
        ring_len=16,
        repulsive_len=4,
        base_rank=2,
        num_scars=4,
        s1_steps=1,
        s2_steps=2,
        biorth_slots=0,
        biorth_buckets=1,
        biorth_sync_stride=0,
        enable_kalman_fast=True,
        enable_f2_coalescence=True,
        enable_post_bus_s2_escalation=True,
        wy_chunk_size=32,
    )
    eng = ScarFieldEngine(cfg).to(dev)
    trainer = eng.create_harmonic_native_trainer(e8_lr=1e-3, pole_lr=1e-3, scalar_lr=1e-3, heal_every=0)
    bsz, seq_len = 16, 4096
    hf_in = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, 128), dev, seed=1))
    hw_in = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, 384), dev, seed=2))
    surp = (0.5 + 0.5 * torch.cos(torch.arange(bsz * seq_len, dtype=torch.float32, device=dev) * 0.13)).reshape(bsz, seq_len)
    bus_ctx = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, 384), dev, seed=3)) * 0.5
    grad_bus = _harmonic_tensor((bsz, seq_len, 384), dev, seed=4) * 1e-3
    b_ids = _harmonic_bytes(bsz, seq_len, dev, offset=5)

    # Warmup small call
    _ = trainer._credit_bus_joint_o1_(
        eng.bus, hf_in[:, :64], hw_in[:, :64], surp[:, :64], bus_ctx[:, :64], grad_bus[:, :64], byte_ids=b_ids[:, :64]
    )
    _cleanup_mps()
    mem_before = int(torch.mps.current_allocated_memory())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode(track_peak_mps=True) as wm:
            ghf, ghw = trainer._credit_bus_joint_o1_(
                eng.bus, hf_in, hw_in, surp, bus_ctx, grad_bus, byte_ids=b_ids
            )
    mem_after = int(torch.mps.current_allocated_memory())
    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"T=4096 _credit_bus_joint_o1_ ops: {wm.watch_ops}"
    assert torch.isfinite(ghf).all() and torch.isfinite(ghw).all()
    # Output tensors alone are ~134 MB (`[16, 4096, 128+384]`); peak intra-call & retained delta <= 256 MB
    assert (wm.peak_mps_bytes - mem_before) <= 256 * 1024 * 1024, (
        f"Peak delta={(wm.peak_mps_bytes - mem_before) / (1024**2):.2f} MB"
    )
    assert (mem_after - mem_before) <= 256 * 1024 * 1024, f"Retained delta={(mem_after - mem_before) / (1024**2):.2f} MB"
    del ghf, ghw
    _cleanup_mps()


@pytest.mark.parametrize("seq_len,dim,g_cnt", [(17, 128, 8), (73, 128, 8), (192, 384, 16), (256, 384, 16)])
def test_credit_bus_joint_o1_matches_autograd_oracle_cpu_and_mps(seq_len: int, dim: int, g_cnt: int) -> None:
    devices = [torch.device("cpu")]
    if _mps_available():
        devices.append(torch.device("mps:0"))
    for dev in devices:
        _cleanup_mps()
        cfg = ScarFieldConfig(
            d_form=dim // 2,
            d_world=dim,
            d_bus=dim,
            d_key=dim,
            num_subspaces=g_cnt,
            ring_len=0,
            repulsive_len=4,
            base_rank=2,
            num_scars=4,
            s1_steps=1,
            s2_steps=2,
            biorth_slots=0,
            enable_kalman_fast=True,
            wy_chunk_size=32,
        )
        bsz = 2
        hf_in = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, dim // 2), dev, seed=1))
        hw_in = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, dim), dev, seed=2))
        surp = (
            0.5 + 0.5 * torch.cos(torch.arange(bsz * seq_len, dtype=torch.float32, device=dev) * 0.13)
        ).reshape(bsz, seq_len)
        bus_ctx = project_rows_to_unit_sphere(_harmonic_tensor((bsz, seq_len, dim), dev, seed=3)) * 0.5
        grad_bus = _harmonic_tensor((bsz, seq_len, dim), dev, seed=4) * 1e-3

        eng_w = ScarFieldEngine(cfg).to(dev)
        eng_w.bus.tier_mix.data.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev))
        tr_w = eng_w.create_harmonic_native_trainer(e8_lr=1e-3, pole_lr=1e-3, scalar_lr=1e-3, heal_every=0)
        _ = tr_w._credit_bus_joint_o1_(
            eng_w.bus, hf_in[:, :16], hw_in[:, :16], surp[:, :16], bus_ctx[:, :16], grad_bus[:, :16]
        )

        eng = ScarFieldEngine(cfg).to(dev)
        eng.bus.tier_mix.data.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev))
        tr = eng.create_harmonic_native_trainer(e8_lr=1e-3, pole_lr=1e-3, scalar_lr=1e-3, heal_every=0)

        j_dim = eng.bus.d_form + eng.bus.d_world
        w_qkv = eng.bus.qkv_e8(torch.eye(j_dim, device=dev)).T.detach()
        b_nrm2 = (bus_ctx * bus_ctx).sum(dim=-1, keepdim=True).clamp(max=0.98)
        inv_1m = torch.sqrt((1.0 - b_nrm2).clamp(min=0.02))
        g_raw_b = inv_1m * (grad_bus - (bus_ctx * grad_bus).sum(dim=-1, keepdim=True) * bus_ctx)
        d_sub = dim // g_cnt
        g_kal_g = (1.0 / math.sqrt(float(g_cnt))) * g_raw_b.reshape(bsz, seq_len, g_cnt, d_sub)

        with torch.enable_grad():
            hf_o = hf_in.detach().clone().requires_grad_(True)
            hw_o = hw_in.detach().clone().requires_grad_(True)
            j_o = project_rows_to_unit_sphere(torch.cat((hf_o, hw_o), dim=-1))
            p_o = j_o @ w_qkv.T
            q_o = project_rows_to_unit_sphere(p_o[..., :dim])
            kr_o = project_rows_to_unit_sphere(p_o[..., dim : 2 * dim])
            kc_o = project_rows_to_unit_sphere(0.65 * q_o + 0.35 * kr_o)
            vu_o = project_rows_to_unit_sphere(p_o[..., 2 * dim : 3 * dim])
            rg_o = p_o[..., 3 * dim :]
            cg_o = 0.65 + 0.35 * (rg_o * torch.rsqrt(1.0 + rg_o * rg_o))
            so_o = (
                2.0 * c1_spherical_cap_resonance(surp.unsqueeze(-1), float(eng.bus.shock_write_theta))
            ).clamp(0.0, 1.0)
            beta_o = (so_o * cg_o).clamp(0.0, 0.98)
            w_cur = torch.zeros(bsz, g_cnt, d_sub, dim, dtype=torch.float32, device=dev)
            loss_f = torch.zeros((), dtype=torch.float32, device=dev)
            vg_o = vu_o.reshape(bsz, seq_len, g_cnt, d_sub)
            for t in range(1, seq_len):
                o_t = torch.matmul(q_o[:, t : t + 1, :].unsqueeze(1), w_cur.transpose(-2, -1)).squeeze(2)
                loss_f = loss_f + (o_t * g_kal_g[:, t, :, :]).sum()
                kw = torch.matmul(kc_o[:, t - 1 : t, :].unsqueeze(1), w_cur.transpose(-2, -1)).squeeze(2)
                u_t = beta_o[:, t, :].unsqueeze(-1) * (vg_o[:, t, :, :] - kw)
                w_cur = w_cur + torch.matmul(u_t.unsqueeze(-1), kc_o[:, t - 1, :].unsqueeze(1).unsqueeze(-2))
            ref_p, ref_hf, ref_hw = torch.autograd.grad(loss_f, (p_o, hf_o, hw_o))

        joint_b = project_rows_to_unit_sphere(torch.cat((hf_in, hw_in), dim=-1))
        proj_b = eng.bus.qkv_e8(joint_b)
        q, q_2e = _unit_rows_with_2e_cache(proj_b[..., :dim])
        k_raw, k_2e = _unit_rows_with_2e_cache(proj_b[..., dim : 2 * dim])
        k_ctx, kmix_2e = _unit_rows_with_2e_cache(0.65 * q + 0.35 * k_raw)
        v_unit, v_2e = _unit_rows_with_2e_cache(proj_b[..., 2 * dim : 3 * dim])
        raw_g = proj_b[..., 3 * dim :]
        chan_gate = 0.65 + 0.35 * (raw_g * torch.rsqrt(1.0 + raw_g * raw_g))
        shock_open = (
            2.0 * c1_spherical_cap_resonance(surp.unsqueeze(-1), float(eng.bus.shock_write_theta))
        ).clamp(0.0, 1.0)
        beta = (shock_open * chan_gate).clamp(0.0, 0.98)
        dy_got = torch.zeros_like(proj_b)
        _reverse_chunkwise_wy_adjoint_into_dy_(
            q=q,
            k_ctx=k_ctx,
            k_raw=k_raw,
            v_unit=v_unit,
            raw_g=raw_g,
            shock_open=shock_open,
            beta=beta,
            g_kal_g=g_kal_g,
            dy_qkv=dy_got,
            wy_chunk_size=32,
            q_2e=q_2e,
            k_2e=k_2e,
            kmix_2e=kmix_2e,
            v_2e=v_2e,
        )

        if dev.type == "mps":
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with _MPSWatchMode() as wm:
                    ghf_got, ghw_got = tr._credit_bus_joint_o1_(eng.bus, hf_in, hw_in, surp, bus_ctx, grad_bus)
            _assert_no_mps_fallback_warnings(caught)
            assert wm.watch_ops == [], f"({dev.type}, T={seq_len}) ops: {wm.watch_ops}"
        else:
            ghf_got, ghw_got = tr._credit_bus_joint_o1_(eng.bus, hf_in, hw_in, surp, bus_ctx, grad_bus)

        cos_wy = float(torch.nn.functional.cosine_similarity(dy_got.reshape(1, -1), ref_p.reshape(1, -1)).item())
        q_cos = float(
            torch.nn.functional.cosine_similarity(dy_got[..., :dim].reshape(1, -1), ref_p[..., :dim].reshape(1, -1)).item()
        )
        hf_cos = float(torch.nn.functional.cosine_similarity(ghf_got.reshape(1, -1), ref_hf.reshape(1, -1)).item())
        hw_cos = float(torch.nn.functional.cosine_similarity(ghw_got.reshape(1, -1), ref_hw.reshape(1, -1)).item())
        assert cos_wy >= 0.9999, f"({dev.type}, T={seq_len}, D={dim}) cos_wy={cos_wy}"
        assert q_cos >= 0.9999, f"({dev.type}, T={seq_len}, D={dim}) q_cos={q_cos}"
        assert hf_cos >= 0.9999 and hw_cos >= 0.9999, (
            f"({dev.type}, T={seq_len}, D={dim}) end_cos=({hf_cos}, {hw_cos})"
        )
        assert float(dy_got[:, -1, 2 * dim : 3 * dim].abs().max().item()) <= 1e-6
        assert float(dy_got[:, -1, 3 * dim :].abs().max().item()) <= 1e-6
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_broadcast_master_to_bank_syncs_frozen_gamma_scar_dev() -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    cfg = _small_cfg(biorth_slots=4)
    eng = ScarFieldEngine(cfg).to(dev)
    eng.freeze_to_packed_e8()
    specs = [
        MacroScoutSpec(name="s0", weight=1.0, lr_scale=1.0, owns_biorth_organ=True),
        MacroScoutSpec(name="s1", weight=1.0, lr_scale=1.0, owns_biorth_organ=False),
    ]
    fleet = VectorizedMacroScoutFleet(eng, specs, auto_heal_e8=False)
    for mod in eng.modules():
        if isinstance(mod, E8SphericalLinear) and mod._frozen_packed is not None and mod._frozen_packed.scar_rank > 0:
            mod._frozen_packed._gamma_dev_override = torch.tensor(0.42, dtype=torch.float32, device=dev)
    fleet.broadcast_master_to_bank()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm:
            fleet.broadcast_master_to_bank()
    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"broadcast_master_to_bank ops: {wm.watch_ops}"
    synced = 0
    for r_eng, r_tr in zip(fleet._replica_engines, fleet._replica_trainers):
        for r_mod in r_eng.modules():
            if isinstance(r_mod, E8SphericalLinear) and r_mod._frozen_packed is not None and r_mod._frozen_packed.scar_rank > 0:
                upd = r_tr.e8_updaters.get(id(r_mod))
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    assert abs(float(upd._gamma_scar_dev.item()) - 0.42) <= 1e-5
                    synced += 1
    assert synced > 0
    _cleanup_mps()


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
def test_streaming_e8_accum_fast_scar_preserves_gamma_grad() -> None:
    _cleanup_mps()
    dev = torch.device("mps:0")
    layer_a = E8SphericalLinear(128, 128, scar_rank=4, init_tau=1.0).to(dev)
    layer_b = E8SphericalLinear(128, 128, scar_rank=4, init_tau=1.0).to(dev)
    layer_b.load_state_dict(layer_a.state_dict())
    layer_a.freeze_to_packed()
    layer_b.freeze_to_packed()

    upd_a = UnifiedVoronoiVernierE8Updater(layer_a, fast_scar_rank=4)
    upd_b = UnifiedVoronoiVernierE8Updater(layer_b, fast_scar_rank=4)
    x = project_rows_to_unit_sphere(_harmonic_tensor((16, 128), dev, seed=7))
    dy = _harmonic_tensor((16, 128), dev, seed=19) * 0.1

    upd_a.step_local_(x, dy, lr=2e-2, heal_every=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm:
            acc = StreamingE8Accum(upd_b, dev, need_gam=True)
            acc.add_tile_(x[:7], dy[:7])
            acc.add_tile_(x[7:], dy[7:])
            acc.apply_(lr=2e-2, heal_every=0)
    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"StreamingE8Accum fast_scar ops: {wm.watch_ops}"
    gam_a = float(upd_a._gamma_scar_dev.item())
    gam_b = float(upd_b._gamma_scar_dev.item())
    assert abs(gam_a) > 1e-6
    assert abs(gam_a - gam_b) <= 1e-5, f"gam_a={gam_a} vs gam_b={gam_b}"
    _cleanup_mps()

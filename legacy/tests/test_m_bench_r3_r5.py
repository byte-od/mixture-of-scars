"""Clean behavioral & invariant tests for R3 MPS benchmarks and R5 Zero-Sync Telemetry (`SM1_r3_r5_benchmarks`)."""

from __future__ import annotations

import ast
import gc
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_cache import MixtureOfScarsGate, MultiSlotSCache, SCache  # noqa: E402
from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS  # noqa: E402
from scar_field import (  # noqa: E402
    ScarFieldConfig,
    ScarFieldEngine,
    ScarFieldPointFlow3D,
    ScarFieldPointFlowConfig,
    TelemetryCollector,
    TelemetryConfig,
)
from scar_field.e8_lattice import build_harmonic_unit_frame  # noqa: E402
from scripts.benchmark_m_bench_r3_r5_mps import WATCH_OP_SET, make_parallel_quads_tensor  # noqa: E402


def _active_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def test_smoke_benchmark_cli_and_schema(tmp_path: Path) -> None:
    """Runs `scripts/benchmark_m_bench_r3_r5_mps.py --suite smoke` end-to-end and validates JSON schema."""
    out_json = tmp_path / "smoke_bench.json"
    dev_flag = "mps" if torch.backends.mps.is_available() else "cpu"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "benchmark_m_bench_r3_r5_mps.py"),
        "--device",
        dev_flag,
        "--suite",
        "smoke",
        "--out-json",
        str(out_json),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    for key in (
        "meta",
        "smoke_tier1",
        "smoke_tier2",
        "smoke_pointflow",
        "smoke_substrate",
        "smoke_unexplored",
        "smoke_r5",
    ):
        assert key in data, f"Missing top-level key {key}"

    assert data["meta"]["device"] == dev_flag
    for arm_name, arm in data["smoke_tier1"].items():
        assert arm["watch_ops"] == [], f"Non-empty WATCH_OPS in {arm_name}"
        assert arm["loss_cap_end"] < arm["loss_cap_start"]

    assert data["smoke_tier2"]["E4_scache_v1_vs_v2_o1"]["V1_fp32_none"]["delta_bytes"] == 0
    assert data["smoke_tier2"]["E4_scache_v1_vs_v2_o1"]["V2_fp16_int8"]["delta_bytes"] == 0
    assert data["smoke_substrate"]["SUB1_o1_containers"]["SCache_delta_bytes"] == 0
    assert data["smoke_substrate"]["SUB1_o1_containers"]["MultiSlot_delta_bytes"] == 0
    assert data["smoke_substrate"]["SUB1_o1_containers"]["MoS_delta_bytes"] == 0
    assert data["smoke_pointflow"]["PF2_chat3d_golden_roundtrip"]["post_reload_sample_cos"] >= 0.999

    r5_grp = data["smoke_r5"]["D64_cycles1_steps4"]
    assert r5_grp["A_off"]["total_recorded"] == 0
    assert r5_grp["A_off"]["ring_gpu_kib"] == 0.0
    assert r5_grp["B1_strided_async_8"]["scache_delta_bytes"] == 0
    assert r5_grp["B1_strided_async_8"]["watch_ops"] == []
    assert r5_grp["C_per_step_full"]["watch_ops"] == []
    if dev_flag == "mps":
        assert r5_grp["B1_strided_async_8"]["warm_flush_ms"] < 2.0
        assert r5_grp["B1_strided_async_8"]["cur_delta_vs_off_mb"] <= 1.0


@torch.no_grad()
def test_pointflow_4d_contract_roundtrip_and_goldenslice_chat(tmp_path: Path) -> None:
    """Verifies PointScarFlow [B, N1, 4] contract, .sfield.scar mmap roundtrip, and S_world vs P_perp_lang coupling."""
    dev = _active_device()
    pf = ScarFieldPointFlow3D(
        ScarFieldPointFlowConfig(d_world=64, num_points=128, num_poles=8, d_point=64, flow_steps=2, geo_steps=1)
    ).to(dev)
    z = build_harmonic_unit_frame(2, 64, phase_seed=19, device=dev)

    bad_3d = torch.zeros((2, 128, 3), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="4"):
        pf.learn_step_no_grad(bad_3d, z, async_mode=True)

    good_4d = torch.zeros((2, 128, 4), dtype=torch.float32, device=dev)
    good_4d[..., :3] = pf.x0_s2.to(dev).unsqueeze(0).expand(2, 128, 3) * 0.75
    good_4d[..., 3] = 0.9
    m = pf.learn_step_no_grad(good_4d, z, async_mode=True).flush_host()
    assert m["loss_ot"] >= 0.0 and torch.isfinite(torch.tensor(m["loss_ot"]))

    pf.anneal_to_crystal_only_()
    ref = pf.sample(z)
    sf_path = tmp_path / "pf.sfield.scar"
    pf.save_packed_scar_container(sf_path)
    pf_rel, container = ScarFieldPointFlow3D.load_packed_scar_mmap(sf_path, verify_crc=True)
    try:
        pf_rel = pf_rel.to(dev)
        rel = pf_rel.sample(z)
        cos = float(torch.nn.functional.cosine_similarity(ref.reshape(1, -1), rel.reshape(1, -1), dim=-1).cpu().item())
        assert cos >= 0.99999
    finally:
        container.close()

    # GoldenSlice S_world vs P_perp_lang chat 3D coupling
    cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=1,
        enable_point_flow_3d=True, point_flow_num_points=128, point_flow_steps=2, point_flow_geo_steps=1,
    )
    eng = ScarFieldEngine(cfg).to(dev)
    tr = eng.create_harmonic_native_trainer()
    tr.calibrate_golden_slice_nullspace_(make_parallel_quads_tensor(48), k_lang=12)
    b0 = eng.init_state(1, dev).total_state_bytes
    g_sw = eng.synthesize_chat_3d_geometry(PARALLEL_CALIBRATION_QUADS[0][0], apply_golden_slice=False)
    g_gs = eng.synthesize_chat_3d_geometry(PARALLEL_CALIBRATION_QUADS[0][0], apply_golden_slice=True)
    assert g_sw.shape == (1, 128, 4) and g_gs.shape == (1, 128, 4)
    assert torch.isfinite(g_sw).all() and torch.isfinite(g_gs).all()
    assert eng.init_state(1, dev).total_state_bytes == b0
    del pf, pf_rel, eng, tr
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def test_o1_containers_invariant_across_sequence_lengths() -> None:
    """Confirms SCache, MultiSlotSCache, and MixtureOfScarsGate stay strictly O(1) (delta_bytes == 0)."""
    dev = _active_device()
    sc = SCache(slot_dim=64, num_slots=8, mode="hybrid").to(dev)
    ms = MultiSlotSCache(slot_dim=64, num_slots=8).to(dev)
    mos = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=8, device=dev)

    sc_sizes, ms_sizes, mos_sizes = [], [], []
    for t_len in (64, 256, 1024):
        s_t = build_harmonic_unit_frame(t_len * 8, 64, phase_seed=3, device=dev).reshape(1, t_len, 8, 64)
        g_t = build_harmonic_unit_frame(t_len * 8, 64, phase_seed=7, device=dev).reshape(1, t_len, 8, 64)
        sc.record_scar(s_t, g_t, surprise=torch.tensor(0.9, device=dev))
        ms.record_gradient_scar(s_t, g_t, surprise=torch.tensor(0.9, device=dev))
        _ = mos(build_harmonic_unit_frame(t_len, 64, phase_seed=11, device=dev))
        sc_sizes.append(sc.memory_bytes)
        ms_sizes.append(ms.memory_bytes)
        mos_sizes.append(mos.total_bytes)

    assert len(set(sc_sizes)) == 1
    assert len(set(ms_sizes)) == 1
    assert len(set(mos_sizes)) == 1


@torch.no_grad()
def test_telemetry_collector_r5_invariants_and_wraparound() -> None:
    """Verifies TelemetryCollector off/strided_async/wrap-around chronological ordering and warm flush < 2.0 ms."""
    dev = _active_device()
    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=1)
    eng = ScarFieldEngine(cfg).to(dev)
    tr = eng.create_harmonic_native_trainer()
    bx = ((torch.arange(4 * 32, device=dev) * 37 + 11) % 88 + 32).reshape(4, 32)

    # 1. mode="off"
    tel_off = TelemetryCollector(TelemetryConfig(mode="off"))
    tr.telemetry = tel_off
    for _ in range(4):
        tr.step_batch_(bx, async_mode=True)
    assert tel_off._total_recorded == 0
    assert tel_off._ring_scalars is None
    assert tel_off.flush_to_host()["count"] == 0

    # 2. Wrap-around chronological ordering with ring_capacity=4 over 10 steps (stride=1)
    tel_wrap = TelemetryCollector(TelemetryConfig(mode="per_step_full", stride=1, ring_capacity=4))
    tr.telemetry = tel_wrap
    for _ in range(10):
        tr.step_batch_(bx, async_mode=True)
    if dev.type == "mps":
        torch.mps.synchronize()
    payload = tel_wrap.flush_to_host()
    assert payload["count"] == 4
    assert payload["dropped_overflow"] == 6
    assert payload["steps"] == sorted(payload["steps"])
    assert payload["steps"][-1] - payload["steps"][0] == 3

    # 3. Warm steady-state flush_to_host() < 2.0 ms on mps:0 (and WATCH_OPS == [])
    tel_str = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=256))
    tr.telemetry = tel_str
    tel_str.mark_event("flush")
    tr.step_batch_(bx, async_mode=True)
    if dev.type == "mps":
        torch.mps.synchronize()
    _ = tel_str.flush_to_host()  # cold staging allocation warmup

    warm_times_ms = []
    p_warm = None
    for _ in range(5):
        tel_str.mark_event("flush")
        tr.step_batch_(bx, async_mode=True)
        if dev.type == "mps":
            torch.mps.synchronize()
        # Prime Metal->CPU coherency barrier before timing steady-state flush_to_host()
        _ = tel_str.snapshot_dict(last_n=1)
        t0 = time.perf_counter()
        p_warm = tel_str.flush_to_host()
        warm_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert p_warm["count"] >= 1
    warm_ms = statistics.median(warm_times_ms)
    if dev.type == "mps":
        assert warm_ms < 2.0, f"Median warm flush_to_host took {warm_ms:.3f} ms (>= 2.0 ms), samples={warm_times_ms}"
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=False) as prof:
            tr.step_batch_(bx, async_mode=True)
            torch.mps.synchronize()
        hits = [ev.key for ev in prof.key_averages() if ev.key in WATCH_OP_SET and int(ev.count) > 0]
        assert hits == []

    del eng, tr, bx
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()


def test_benchmark_and_telemetry_zero_gaussian_zero_autograd_ast() -> None:
    """Static AST check: zero Gaussians, zero autograd/backward, zero requires_grad=True in new/modified files."""
    forbidden_attrs = {"randn", "randn_like", "normal_", "standard_normal", "erf", "backward", "grad"}
    for rel in (
        "scripts/benchmark_m_bench_r3_r5_mps.py",
        "scar_field/telemetry.py",
        "tests/test_m_bench_r3_r5.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                if node.attr == "grad" and not (
                    isinstance(node.value, ast.Attribute) and node.value.attr == "autograd"
                ):
                    continue
                raise AssertionError(f"Forbidden attribute `{node.attr}` in {rel}:{node.lineno}")
            if isinstance(node, ast.keyword) and node.arg == "requires_grad":
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    raise AssertionError(f"Forbidden requires_grad=True in {rel}:{node.lineno}")

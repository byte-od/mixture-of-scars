#!/usr/bin/env python3
"""Reproducible R3 & R5 Empirical Benchmark Suite on Apple Metal (`mps:0`) for `ScarField` / `SCache` / `MoS` / `PointScarFlow`.

Runs 100% under `@torch.no_grad()` (Post-Transformer, Post-Backprop, Zero Gaussians, Zero-Sync hot paths):
  - `tier1`:      R3 Tier 1 — 40-step convergence & Zero-Sync anchors (`D=128, bsz=16, T=192, cycles=3`)
  - `tier2`:      R3 Tier 2 — Controlled explored ablations (`F2`, `Gate G0`/`S1->S2`, `Cayley O(1)`, `SCache O(1)`, `MoS`, `Block64 vs UVV`)
  - `pointflow`:  R3 PointScarFlow — `ScarFieldPointFlow3D` scaling, `learn_step_no_grad`, chat 3D `S_world` vs `P_perp_lang`, `.sfield.scar` mmap
  - `substrate`:  R3 O(1) Substrate — `SCache`, `MultiSlotSCache`, `MixtureOfScarsGate`, `Chunkwise WY`, `E8` MPS vs Matmul vs C99
  - `unexplored`: R3 Tier 2B — Unexplored paths (`T` scaling, `D` scaling, `System1CorpusScoutFleet`, `Behrens-Scharf`, `GoldenSlice`, `Ghost-Jump`, `Fleets`, `Isometry`)
  - `r5`:         R5 Telemetry Overhead Matrix — `off`, `strided_async (stride=8, 16)`, `per_step_full` at `D=128` & `D=256` (`N=40`, `cycles=1`) + `D=128 cycles=3` cross-check
  - `smoke`:      Fast end-to-end validation of all suites at tiny scale (`D=64, bsz=4, T=32`)

Mandatory Anti-OOM Apple M2 16 GB execution command:
  PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \\
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python scripts/benchmark_m_bench_r3_r5_mps.py --suite all
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_cache import MixtureOfScarsGate, MultiSlotSCache, SCache  # noqa: E402
from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS  # noqa: E402
from scar_cache.sinkhorn_rebasin import audit_unique_module_bytes  # noqa: E402
from scar_cache.speculative_ghost_jump import recursive_scache_storage_bytes  # noqa: E402
from scar_codec.nd_e8 import _conway_sloane_e8_assign_np, get_compiled_c_lib  # noqa: E402
from scar_field import (  # noqa: E402
    ScarFieldConfig,
    ScarFieldEngine,
    ScarFieldPointFlow3D,
    ScarFieldPointFlowConfig,
    TelemetryCollector,
    TelemetryConfig,
    expand_scarfield_geodesic_isometry,
)
from scar_field.batched_super_fleet import VectorizedMacroScoutFleet, VectorizedRoundBatch  # noqa: E402
from scar_field.e8_lattice import E8SphericalLinear, build_canonical_e8_lut256, build_harmonic_unit_frame  # noqa: E402
from scar_field.elastic_mos import MoSGeodesicDomainBank  # noqa: E402
from scar_field.macro_scout_fleet import MacroBatchSpec, MacroScoutGeodesicFleet, MacroScoutSpec  # noqa: E402
from scar_field.proper_time_bus import chunkwise_wy_channel_selective_scan  # noqa: E402
from scar_field.s1_scouts import System1CorpusScoutFleet  # noqa: E402
from scar_field.triton_kernels import conway_sloane_e8_cuda_fast  # noqa: E402
from scar_native.chunkwise_wy import (  # noqa: E402
    chunkwise_wy_widrow_hoff_forward,
    sequential_widrow_hoff_reference,
)
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

# True CPU-sync & CPU-fallback ops (excludes D2D aten::to/aten::_to_copy/aten::copy_ and native aten::topk)
WATCH_OPS: Tuple[str, ...] = (
    "aten::_local_scalar_dense",
    "aten::item",
    "aten::tolist",
    "aten::nonzero",
    "aten::quantile",
    "aten::_linalg_svd",
    "aten::linalg_svd",
    "aten::_linalg_eigh",
    "aten::linalg_eigh",
    "aten::_linalg_qr_helper",
    "aten::linalg_solve",
    "mps::synchronize",
)
WATCH_OP_SET = set(WATCH_OPS)
MAX_DRIVER_BYTES = int(3.5 * (1024 ** 3))

BASELINE_ANCHOR = {
    "source": "ORIGINAL_REQUEST.md",
    "config": "D=128, num_macro_cycles=3, bsz=16, T=192, steps=40 on mps:0",
    "s_per_step": 8.494,
    "sync_overhead_pct": 72.0,
    "sync_overhead_s_per_step": 6.134,
    "loss_cap_start": 1.1731,
    "loss_cap_end": 0.6544,
}


def _select_device(device_arg: str) -> torch.device:
    req = device_arg.strip().lower()
    if req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested, but MPS is unavailable.")
        return torch.device("mps")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable.")
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _dev_sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _mem_stats_mb(dev: torch.device) -> Tuple[float, float]:
    if dev.type == "mps":
        cur_b = int(torch.mps.current_allocated_memory())
        drv_b = int(torch.mps.driver_allocated_memory())
        if drv_b > MAX_DRIVER_BYTES:
            raise RuntimeError(
                f"MPS driver_allocated_memory {drv_b / (1024 ** 3):.3f} GiB exceeds 3.5 GiB guardrail!"
            )
        return round(cur_b / (1024.0 ** 2), 3), round(drv_b / (1024.0 ** 2), 3)
    if dev.type == "cuda":
        cur_b = int(torch.cuda.memory_allocated(dev))
        max_b = int(torch.cuda.max_memory_allocated(dev))
        return round(cur_b / (1024.0 ** 2), 3), round(max_b / (1024.0 ** 2), 3)
    return 0.0, 0.0


def _cleanup(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()


class _WatchDispatchMode(TorchDispatchMode):
    """Lightweight O(1)-memory ATen dispatch guard for very-high-op arms (avoids Kineto destructor stall)."""

    def __init__(self) -> None:
        super().__init__()
        self.hits: Dict[str, int] = {}
        self.total_ops: int = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        self.total_ops += 1
        pkt = func.overloadpacket.__name__
        key = f"aten::{pkt}"
        if key in WATCH_OP_SET:
            self.hits[key] = self.hits.get(key, 0) + 1
        elif pkt == "_to_copy" and args and isinstance(args[0], torch.Tensor):
            src_dev = args[0].device
            dst_dev = kw.get("device", None)
            if src_dev.type != "cpu" and dst_dev is not None and torch.device(dst_dev).type == "cpu":
                self.hits["aten::d2h_copy"] = self.hits.get("aten::d2h_copy", 0) + 1
        return func(*args, **kw)


def _count_dispatched_ops(dev: torch.device, fn: Callable[[], None]) -> int:
    _dev_sync(dev)
    with _WatchDispatchMode() as wd:
        fn()
    _dev_sync(dev)
    return int(wd.total_ops)


def _profile_watch_ops_and_ops(
    dev: torch.device, fn: Callable[[], None], use_dispatch: bool = False
) -> Tuple[List[str], Dict[str, int], int]:
    """Runs a 1-step isolated dispatch/profiler pass returning `(non_d2h_hits, d2h_counts, total_ops)`."""
    _dev_sync(dev)
    sync_hits = 0
    orig_mps_sync = torch.mps.synchronize if hasattr(torch, "mps") else None
    orig_cuda_sync = torch.cuda.synchronize if hasattr(torch, "cuda") else None

    def _count_mps_sync(*a: Any, **kw: Any) -> Any:
        nonlocal sync_hits
        sync_hits += 1
        assert orig_mps_sync is not None
        return orig_mps_sync(*a, **kw)

    def _count_cuda_sync(*a: Any, **kw: Any) -> Any:
        nonlocal sync_hits
        sync_hits += 1
        assert orig_cuda_sync is not None
        return orig_cuda_sync(*a, **kw)

    try:
        if orig_mps_sync is not None:
            torch.mps.synchronize = _count_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = _count_cuda_sync  # type: ignore[assignment]
        with _WatchDispatchMode() as wd:
            fn()
    finally:
        if orig_mps_sync is not None:
            torch.mps.synchronize = orig_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = orig_cuda_sync  # type: ignore[assignment]
    _dev_sync(dev)
    d2h_cnt = int(wd.hits.get("aten::d2h_copy", 0))
    hits = [f"{k}:{v}" for k, v in wd.hits.items() if v > 0 and k != "aten::d2h_copy"]
    if sync_hits > 0:
        hits.append(f"mps::synchronize:{sync_hits}")
    return sorted(hits), {"aten::d2h_copy": d2h_cnt}, int(wd.total_ops)


def _profile_watch_ops(dev: torch.device, fn: Callable[[], None], use_dispatch: bool = False) -> List[str]:
    """Runs a 1-step isolated CPU-op profiler pass (`profile_memory=False`) and returns any WATCH_OPS hits."""
    _dev_sync(dev)
    if use_dispatch:
        sync_hits = 0
        orig_mps_sync = torch.mps.synchronize if hasattr(torch, "mps") else None
        orig_cuda_sync = torch.cuda.synchronize if hasattr(torch, "cuda") else None

        def _count_mps_sync(*a: Any, **kw: Any) -> Any:
            nonlocal sync_hits
            sync_hits += 1
            assert orig_mps_sync is not None
            return orig_mps_sync(*a, **kw)

        def _count_cuda_sync(*a: Any, **kw: Any) -> Any:
            nonlocal sync_hits
            sync_hits += 1
            assert orig_cuda_sync is not None
            return orig_cuda_sync(*a, **kw)

        try:
            if orig_mps_sync is not None:
                torch.mps.synchronize = _count_mps_sync  # type: ignore[assignment]
            if orig_cuda_sync is not None:
                torch.cuda.synchronize = _count_cuda_sync  # type: ignore[assignment]
            with _WatchDispatchMode() as wd:
                fn()
        finally:
            if orig_mps_sync is not None:
                torch.mps.synchronize = orig_mps_sync  # type: ignore[assignment]
            if orig_cuda_sync is not None:
                torch.cuda.synchronize = orig_cuda_sync  # type: ignore[assignment]
        _dev_sync(dev)
        hits = [f"{k}:{v}" for k, v in wd.hits.items() if v > 0]
        if sync_hits > 0:
            hits.append(f"mps::synchronize:{sync_hits}")
        return sorted(hits)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=False) as prof:
        fn()
        _dev_sync(dev)
    hits = []
    for ev in prof.key_averages():
        if ev.key in WATCH_OP_SET and int(ev.count) > 0:
            hits.append(f"{ev.key}:{int(ev.count)}")
    return sorted(hits)


def make_structured_utf8_batch(
    bsz: int,
    seq_len: int,
    step_idx: int,
    dev: torch.device,
    diverse_mode: bool = False,
) -> torch.Tensor:
    """Deterministic multi-domain UTF-8 byte batch (`0` Gaussians, `0` torch.rand) exercising F2 & Gate G0."""
    domains = (
        b"def scar_step(x, k): return (x * k + 1) & 255  # Gosset E8 crystal pulse\n",
        b"SUM(1..8)=36 | 2^8=256 | 7*13=91 | 19*11=209 | cos(0)=1.000 | O(1) SCache\n",
        b"EN: The spherical crystal converges cleanly. PT: O cristal esferico converge bem.\n",
        b"Q: What is the state space? A: Constant O(1) matrix independent of sequence T.\n",
    )
    rows: List[List[int]] = []
    if not diverse_mode:
        for b in range(bsz):
            pat = domains[(b + step_idx) % len(domains)]
            offset = ((b * 7) + (step_idx * 3)) % len(pat)
            shifted = pat[offset:] + pat[:offset]
            rep = (shifted * ((seq_len // len(shifted)) + 2))[:seq_len]
            rows.append(list(rep))
    else:
        # Deterministic high-entropy aperiodic byte stream via modular LCG on printable ASCII [33..125]
        for b in range(bsz):
            x = (1315423911 ^ ((b + 1) * 2654435761) ^ ((step_idx + 1) * 97531)) & 0xFFFFFFFF
            seq: List[int] = []
            for _ in range(seq_len):
                x = (1664525 * x + 1013904223) & 0xFFFFFFFF
                seq.append(33 + ((x >> 16) % 92))
            rows.append(seq)
    return torch.tensor(rows, dtype=torch.long, device=dev)


def make_parallel_quads_tensor(max_len: int = 96) -> torch.Tensor:
    seqs = [[list(s.encode("utf-8"))[:max_len] for s in quad] for quad in PARALLEL_CALIBRATION_QUADS]
    max_t = min(max_len, max(len(x) for row in seqs for x in row))
    t_eff = max(16, ((max_t + 15) // 16) * 16)
    arr = torch.full((len(seqs), 4, t_eff), 32, dtype=torch.long)
    for c_i, quad in enumerate(seqs):
        for l_i, bs in enumerate(quad):
            arr[c_i, l_i, : len(bs)] = torch.tensor(bs[:t_eff], dtype=torch.long)
    return arr


def _make_engine_and_trainer(
    cfg: ScarFieldConfig,
    dev: torch.device,
    seed: int = 20261125,
    use_uvv: bool = True,
    vernier_bits: int = 4,
    fast_scar_rank: int = 0,
    batch_tiles: int = 4,
    with_mos_top_k: Optional[int] = None,
) -> Tuple[ScarFieldEngine, Any]:
    torch.manual_seed(seed)
    eng = ScarFieldEngine(cfg).to(dev)
    if with_mos_top_k is not None:
        bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=int(with_mos_top_k))
        dom_names = ("prose", "reasoning", "code", "epistemic")
        dom_poles = build_harmonic_unit_frame(len(dom_names), cfg.d_world, phase_seed=9101)
        s_rank = 4 if cfg.d_world <= 64 else 8
        for d_i, d_name in enumerate(dom_names):
            bank.register_specialist(
                domain_name=d_name,
                scar_rank=s_rank,
                horizon_kappa=-0.10,
                seed=2026091 + d_i * 97,
                init_pole=dom_poles[d_i],
            )
        eng.mount_mos_domain_bank(bank)
    for p in eng.parameters():
        p.requires_grad_(False)
    tr = eng.create_harmonic_native_trainer(
        e8_lr=1.6e-2,
        pole_lr=2.0e-2,
        scalar_lr=5.0e-3,
        heal_every=5,
        vernier_bits=vernier_bits,
        fast_scar_rank=fast_scar_rank,
        batch_tiles=batch_tiles,
        use_unified_voronoi_vernier=use_uvv,
    )
    return eng, tr


def _extract_loss_cap(metrics: Any) -> float:
    if hasattr(metrics, "flush_host"):
        return float(metrics.flush_host()["loss_cap"])
    return float(metrics["loss_cap"])


# ---------------------------------------------------------------------------
# Suite 1: R3 Tier 1 (40-Step Convergence & Zero-Sync Anchors)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_tier1(
    dev: torch.device,
    d_dim: int,
    bsz: int,
    seq_len: int,
    cycles: int,
    n_steps: int,
    smoke: bool = False,
    arms_filter: Optional[Sequence[str]] = None,
    save_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    arms_spec = [
        {
            "name": "T1_A_anchor_block64",
            "cfg": ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
            ),
            "use_uvv": False,
            "v_bits": 4,
            "f_rank": 0,
        },
        {
            "name": "T1_B_anchor_uvv40",
            "cfg": ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
                plasticity_vernier_bits=4, plasticity_fast_scar_rank=0, plasticity_forward_mode="subvoronoi_vernier",
            ),
            "use_uvv": True,
            "v_bits": 4,
            "f_rank": 0,
        },
        {
            "name": "T1_C_full_organs_sota",
            "cfg": ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
                enable_f2_coalescence=True,
                enable_post_bus_s2_escalation=True,
                scout_g0_theta=0.22,
                scache_state_dtype="float16",
                scache_w_fast_quant_mode="int8",
                vac_bus_arbitration="world_gated",
                plasticity_vernier_bits=4,
                plasticity_fast_scar_rank=0,
                plasticity_forward_mode="subvoronoi_vernier",
            ),
            "use_uvv": True,
            "v_bits": 4,
            "f_rank": 0,
        },
        {
            "name": "T1_D_uvv816_plastic",
            "cfg": ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
                plasticity_vernier_bits=8, plasticity_fast_scar_rank=16, plasticity_forward_mode="subvoronoi_vernier",
            ),
            "use_uvv": True,
            "v_bits": 8,
            "f_rank": 16,
        },
    ]
    if smoke:
        arms_spec = arms_spec[:2]
    if arms_filter:
        allow = {a.strip() for a in arms_filter if a.strip()}
        arms_spec = [s for s in arms_spec if s["name"] in allow]
        if not arms_spec:
            raise ValueError(f"No Tier 1 arms matched filter {sorted(allow)}")

    results: Dict[str, Any] = {}
    for spec in arms_spec:
        name = spec["name"]
        print(f"[Tier1] Running {name} (D={d_dim}, bsz={bsz}, T={seq_len}, cycles={cycles}, steps={n_steps})...", flush=True)
        eng, tr = _make_engine_and_trainer(
            spec["cfg"], dev, use_uvv=spec["use_uvv"], vernier_bits=spec["v_bits"], fast_scar_rank=spec["f_rank"]
        )
        batches = [make_structured_utf8_batch(bsz, seq_len, i, dev) for i in range(n_steps)]
        state0_bytes = int(eng.init_state(batch_size=1, device=dev).total_state_bytes)

        loss_first = 0.0
        loss_last = 0.0
        step0_s = 0.0
        _dev_sync(dev)
        t_all0 = time.perf_counter()
        t_steady0 = 0.0
        cur_peak_mb = 0.0
        drv_peak_mb = 0.0

        for s_idx in range(n_steps):
            if s_idx == 1:
                _dev_sync(dev)
                t_steady0 = time.perf_counter()
            m_lazy = tr.step_batch_(batches[s_idx], async_mode=True)
            if s_idx == 0:
                _dev_sync(dev)
                step0_s = time.perf_counter() - t_all0
                loss_first = _extract_loss_cap(m_lazy)
            elif (s_idx + 1) % 4 == 0 or s_idx == n_steps - 1:
                # Drain Metal IOGPU command buffer references every 4 steps (outer boundary, 0 hot-path sync)
                _dev_sync(dev)
                if s_idx == n_steps - 1:
                    loss_last = _extract_loss_cap(m_lazy)
            if s_idx in (0, n_steps // 2, n_steps - 1):
                cur_mb, drv_mb = _mem_stats_mb(dev)
                cur_peak_mb = max(cur_peak_mb, cur_mb)
                drv_peak_mb = max(drv_peak_mb, drv_mb)

        _dev_sync(dev)
        t_all1 = time.perf_counter()
        total_s = t_all1 - t_all0
        steady_steps = max(1, n_steps - 1)
        steady_s_per_step = ((t_all1 - t_steady0) / steady_steps) if n_steps > 1 else total_s

        # Separate 1-step WATCH_OPS & dispatched op-count check
        use_disp = int(spec["f_rank"]) > 0
        watch_hits = _profile_watch_ops(dev, lambda: tr.step_batch_(batches[0], async_mode=True), use_dispatch=use_disp)
        if watch_hits:
            raise AssertionError(f"WATCH_OPS non-empty in {name}: {watch_hits}")
        ops_per_step = _count_dispatched_ops(dev, lambda: tr.step_batch_(batches[0], async_mode=True))

        results[name] = {
            "d_model": d_dim,
            "bsz": bsz,
            "seq_len": seq_len,
            "num_macro_cycles": cycles,
            "steps": n_steps,
            "total_s": round(total_s, 4),
            "s_per_step_all": round(total_s / max(1, n_steps), 4),
            "s_per_step_steady": round(steady_s_per_step, 4),
            "step0_jit_s": round(step0_s, 4),
            "dispatched_ops_per_step": ops_per_step,
            "loss_cap_start": round(loss_first, 6),
            "loss_cap_end": round(loss_last, 6),
            "loss_cap_delta": round(loss_last - loss_first, 6),
            "scache_1bus_bytes": state0_bytes,
            "cur_peak_mb": cur_peak_mb,
            "drv_peak_mb": drv_peak_mb,
            "watch_ops": watch_hits,
            "watch_ops_method": "torch_dispatch_mode" if use_disp else "torch_profiler",
        }
        print(
            f"  -> {name}: steady={steady_s_per_step:.3f} s/st | ops={ops_per_step:,} | "
            f"loss_cap={loss_first:.4f}->{loss_last:.4f} | "
            f"cur={cur_peak_mb:.1f} MiB | drv={drv_peak_mb:.1f} MiB | watch={watch_hits}",
            flush=True,
        )
        if save_cb is not None:
            save_cb(results)
        del eng, tr, batches
        _cleanup(dev)

    return results


# ---------------------------------------------------------------------------
# Suite 2: R3 Tier 2 (Controlled Explored Ablations)
# ---------------------------------------------------------------------------
def _measure_step_arm(
    dev: torch.device,
    tr: Any,
    batches: Sequence[torch.Tensor],
    warmup: int,
    measure: int,
    check_watch: bool = True,
    use_dispatch: bool = False,
) -> Dict[str, Any]:
    for w_i in range(warmup):
        m = tr.step_batch_(batches[w_i % len(batches)], async_mode=True)
    _dev_sync(dev)

    t0 = time.perf_counter()
    last_m = None
    for m_i in range(measure):
        last_m = tr.step_batch_(batches[(warmup + m_i) % len(batches)], async_mode=True)
    _dev_sync(dev)
    dt = time.perf_counter() - t0
    loss_end = _extract_loss_cap(last_m) if last_m is not None else 0.0
    cur_mb, drv_mb = _mem_stats_mb(dev)
    watch_hits = (
        _profile_watch_ops(dev, lambda: tr.step_batch_(batches[0], async_mode=True), use_dispatch=use_dispatch)
        if check_watch
        else []
    )
    if watch_hits:
        raise AssertionError(f"WATCH_OPS non-empty: {watch_hits}")
    return {
        "s_per_step": round(dt / max(1, measure), 4),
        "ms_per_step": round((dt * 1000.0) / max(1, measure), 2),
        "loss_cap_end": round(loss_end, 6),
        "cur_mb": cur_mb,
        "drv_mb": drv_mb,
        "watch_ops": watch_hits,
    }


@torch.no_grad()
def run_tier2(
    dev: torch.device,
    d_dim: int,
    bsz: int,
    seq_len: int,
    cycles: int,
    warmup: int,
    measure: int,
    smoke: bool = False,
    exps_filter: Optional[Sequence[str]] = None,
    save_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    allow_e = {x.strip().upper() for x in exps_filter if x.strip()} if exps_filter else None
    def _want(tag: str) -> bool:
        return allow_e is None or tag.upper() in allow_e
    b_struct = [make_structured_utf8_batch(bsz, seq_len, i, dev, diverse_mode=False) for i in range(warmup + measure)]
    b_div = [make_structured_utf8_batch(bsz, seq_len, i, dev, diverse_mode=True) for i in range(warmup + measure)]

    # 1. F2 coalescence ON vs OFF
    if _want("E1"):
        f2_res: Dict[str, Any] = {}
        for flag in (True, False):
            cfg = ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
                enable_f2_coalescence=flag,
            )
            eng, tr = _make_engine_and_trainer(cfg, dev)
            res = _measure_step_arm(dev, tr, b_struct, warmup, measure)
            eng.frontend.collect_telemetry = True
            _, _, _ = eng.frontend(b_struct[0])
            _dev_sync(dev)
            f2_t = getattr(eng.frontend, "_last_f2_break_rate_t", None)
            res["f2_break_rate"] = round(float(f2_t.detach().cpu().item()), 4) if isinstance(f2_t, torch.Tensor) else 0.0
            eng.frontend.collect_telemetry = False
            f2_res[f"f2_{'on' if flag else 'off'}"] = res
            del eng, tr
            _cleanup(dev)
        out["E1_f2_coalescence"] = f2_res
        if save_cb is not None:
            save_cb(out)

    # 2. Gate G0 & S1->S2 escalation on structured vs diverse bytes
    if _want("E2"):
        g0_res: Dict[str, Any] = {}
        regimes = (("structured", b_struct),) if smoke else (("structured", b_struct), ("diverse", b_div))
        g0_vals = (0.0, 0.35) if smoke else (0.0, 0.18, 0.35)
        for regime_name, batches in regimes:
            for g0 in g0_vals:
                s2_opts = (True,) if (smoke or g0 != 0.0) else (True, False)
                for s2_esc in s2_opts:
                    key = f"{regime_name}_g0_{g0}_s2esc_{int(s2_esc)}"
                    cfg = ScarFieldConfig(
                        d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
                        scout_g0_theta=g0, enable_post_bus_s2_escalation=s2_esc,
                    )
                    eng, tr = _make_engine_and_trainer(cfg, dev)
                    g0_res[key] = _measure_step_arm(dev, tr, batches, warmup, measure)
                    del eng, tr
                    _cleanup(dev)
        out["E2_g0_and_s2_escalation"] = g0_res
        if save_cb is not None:
            save_cb(out)

    # 3. Cayley-Woodbury reversible adjoint O(1) memory across cycles in {1, 3, 6} & batch_tiles in {2, 4}
    if _want("E3"):
        cay_res: Dict[str, Any] = {}
        cay_pairs = ((1, 4),) if smoke else ((1, 4), (3, 2), (3, 4), (6, 4))
        for cyc, bt in cay_pairs:
            key = f"cycles_{cyc}_tiles_{bt}"
            cfg = ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cyc,
                plasticity_batch_tiles=bt,
            )
            eng, tr = _make_engine_and_trainer(cfg, dev, batch_tiles=bt)
            _cleanup(dev)
            _dev_sync(dev)
            base_cur = int(torch.mps.current_allocated_memory()) if dev.type == "mps" else 0
            res = _measure_step_arm(dev, tr, b_struct, warmup, measure)
            after_cur = int(torch.mps.current_allocated_memory()) if dev.type == "mps" else 0
            res["step_cur_delta_mb"] = round((after_cur - base_cur) / (1024.0 ** 2), 3)
            cay_res[key] = res
            del eng, tr
            _cleanup(dev)
        out["E3_cayley_woodbury_o1"] = cay_res
        if save_cb is not None:
            save_cb(out)

    # 4. SCache O(1) V1 (fp32) vs V2 (fp16+int8) + KalmanBusState bytes across T in {64, 192, 512, 1024, 2048}
    if _want("E4"):
        sc_res: Dict[str, Any] = {}
        t_sweep = (64, 512) if smoke else (64, 192, 512, 1024, 2048)
        for label, s_dtype, q_mode in (
            ("V1_fp32_none", "float32", "none"),
            ("V2_fp16_int8", "float16", "int8"),
        ):
            cfg = ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
                scache_state_dtype=s_dtype, scache_w_fast_quant_mode=q_mode,
            )
            eng, tr = _make_engine_and_trainer(cfg, dev)
            res = _measure_step_arm(dev, tr, b_struct, warmup, measure)
            bytes_by_t: Dict[str, int] = {}
            for t_len in t_sweep:
                st = eng.init_state(batch_size=1, device=dev)
                seq_t = make_structured_utf8_batch(1, t_len, 0, dev)
                out_seq = eng.forward_sequence(seq_t, state=st, adaptive_depth=False)
                bytes_by_t[str(t_len)] = int(out_seq["state"].total_state_bytes)
                del seq_t, out_seq, st
            vals = list(bytes_by_t.values())
            res["kalman_state_bytes_by_T"] = bytes_by_t
            res["delta_bytes"] = int(max(vals) - min(vals))
            sc_res[label] = res
            del eng, tr
            _cleanup(dev)
        out["E4_scache_v1_vs_v2_o1"] = sc_res
        if save_cb is not None:
            save_cb(out)

    # 5. MoS dynamic routing (None vs top_k=1 vs top_k=2) + standalone invert_bank probe
    if _want("E5"):
        mos_res: Dict[str, Any] = {}
        mos_measure = min(measure, 1)
        mos_opts = (None,) if smoke else (None, 1, 2)
        for top_k in mos_opts:
            label = "mos_off" if top_k is None else f"mos_top_k_{top_k}"
            eff_bsz = bsz
            print(f"[Tier2 E5] Running {label} (D={d_dim}, bsz={eff_bsz}, T={seq_len}, cycles={cycles}, warmup={warmup}, measure={mos_measure})...", flush=True)
            cfg = ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
            )
            eng, tr = _make_engine_and_trainer(cfg, dev, with_mos_top_k=top_k)
            res_m = _measure_step_arm(dev, tr, b_struct, warmup, mos_measure, use_dispatch=(top_k is not None))
            res_m["measured_bsz"] = eff_bsz
            res_m["oom_at_full_bsz"] = False
            mos_res[label] = res_m
            print(f"  -> {label}: {mos_res[label]['s_per_step']} s/st (bsz={res_m['measured_bsz']})", flush=True)
            out["E5_mos_routing"] = mos_res
            if save_cb is not None:
                save_cb(out)
            del eng, tr
            _cleanup(dev)

        # Standalone MoSGeodesicDomainBank.invert_bank probe at full bsz x seq_len
        n_probe = int(bsz * seq_len)
        s_rank_probe = 4 if d_dim <= 64 else 8
        probe_res: Dict[str, Any] = {}
        for pk in ((1,) if smoke else (1, 2)):
            bank_p = MoSGeodesicDomainBank(d_dim, d_dim, d_dim, top_k=pk)
            dom_poles = build_harmonic_unit_frame(4, d_dim, phase_seed=9101)
            for d_i, d_name in enumerate(("prose", "reasoning", "code", "epistemic")):
                bank_p.register_specialist(
                    domain_name=d_name,
                    scar_rank=s_rank_probe,
                    horizon_kappa=-0.10,
                    seed=2026091 + d_i * 97,
                    init_pole=dom_poles[d_i],
                )
            bank_p = bank_p.to(dev)
            hf_in = build_harmonic_unit_frame(n_probe, d_dim, phase_seed=5101, device=dev)
            hw_in = build_harmonic_unit_frame(n_probe, d_dim, phase_seed=5201, device=dev)
            bc_in = build_harmonic_unit_frame(n_probe, d_dim, phase_seed=5301, device=dev)
            hf_out, hw_out = bank_p.forward(hf_in, hw_in, bc_in)
            _ = bank_p.invert_bank(hf_out, hw_out, bc_in)
            _dev_sync(dev)
            t_inv0 = time.perf_counter()
            hf_rec, hw_rec = bank_p.invert_bank(hf_out, hw_out, bc_in)
            _dev_sync(dev)
            inv_ms = (time.perf_counter() - t_inv0) * 1000.0
            hf_re, hw_re = bank_p.forward(hf_rec, hw_rec, bc_in)
            fwd_cos = float(
                torch.nn.functional.cosine_similarity(
                    torch.cat((hf_re, hw_re), dim=-1),
                    torch.cat((hf_out, hw_out), dim=-1),
                    dim=-1,
                ).mean().cpu().item()
            )
            l_inf_err = float(
                torch.maximum((hf_re - hf_out).abs().amax(), (hw_re - hw_out).abs().amax()).cpu().item()
            )
            cur_mb, drv_mb = _mem_stats_mb(dev)
            watch_inv, d2h_inv, _ = _profile_watch_ops_and_ops(
                dev, lambda: bank_p.invert_bank(hf_out, hw_out, bc_in), use_dispatch=True
            )
            if watch_inv or d2h_inv["aten::d2h_copy"] > 0:
                raise AssertionError(
                    f"WATCH_OPS/D2H non-empty in E5_mos_invert_bank_probe top_k={pk}: {watch_inv}, {d2h_inv}"
                )
            probe_res[f"top_k_{pk}"] = {
                "bsz": bsz,
                "seq_len": seq_len,
                "n_rows": n_probe,
                "d_model": d_dim,
                "num_specialists": 4,
                "scar_rank": s_rank_probe,
                "invert_bank_ms": round(inv_ms, 2),
                "fwd_cos": round(fwd_cos, 6),
                "L_inf_err": float(f"{l_inf_err:.6e}"),
                "cur_mb": cur_mb,
                "drv_mb": drv_mb,
                "watch_ops": watch_inv,
                "d2h_copy": d2h_inv["aten::d2h_copy"],
            }
            print(
                f"  -> E5_mos_invert_bank_probe top_k={pk}: {inv_ms:.2f} ms (n_rows={n_probe}, cos={fwd_cos:.6f}, L_inf={l_inf_err:.2e})",
                flush=True,
            )
            del bank_p, hf_in, hw_in, bc_in, hf_out, hw_out, hf_rec, hw_rec, hf_re, hw_re
            _cleanup(dev)
        out["E5_mos_invert_bank_probe"] = probe_res
        if save_cb is not None:
            save_cb(out)

    # 6. Updaters: Block64 vs UVV(4,0) vs UVV(8,16) vs crystal_only
    if _want("E6"):
        upd_res: Dict[str, Any] = {}
        upd_specs = (
            (("Block64", False, 4, 0, False), ("UVV_4_0", True, 4, 0, False))
            if smoke
            else (
                ("Block64", False, 4, 0, False),
                ("UVV_4_0", True, 4, 0, False),
                ("UVV_8_16", True, 8, 16, False),
                ("UVV_crystal_only", True, 4, 0, True),
            )
        )
        for label, use_uvv, vb, fr, do_anneal in upd_specs:
            cfg = ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles,
                plasticity_vernier_bits=vb, plasticity_fast_scar_rank=fr,
            )
            eng, tr = _make_engine_and_trainer(cfg, dev, use_uvv=use_uvv, vernier_bits=vb, fast_scar_rank=fr)
            if do_anneal:
                tr.step_batch_(b_struct[0], async_mode=True)
                tr.anneal_to_crystal_only_(decay_alpha=1.0)
            res = _measure_step_arm(dev, tr, b_struct, warmup, measure, use_dispatch=(fr > 0))
            res["all_inclusive_bpw"] = round(float(tr.all_inclusive_physical_bpw()), 4)
            upd_res[label] = res
            del eng, tr
            _cleanup(dev)
        out["E6_updaters_comparison"] = upd_res
        if save_cb is not None:
            save_cb(out)

    del b_struct, b_div
    _cleanup(dev)
    return out


# ---------------------------------------------------------------------------
# Suite 3: PointScarFlow 3D & Chat Coupling
# ---------------------------------------------------------------------------
def _make_deterministic_torus_target(bsz: int, n_pts: int, dev: torch.device) -> torch.Tensor:
    """Deterministic [B, N, 4] torus/ellipsoid point cloud (`0` Gaussians)."""
    idx = torch.arange(n_pts, dtype=torch.float32, device=dev)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    u = (idx * phi) % (2.0 * math.pi)
    v = (idx * 2.0 * math.pi * 0.38196601125) % (2.0 * math.pi)
    r_maj, r_min = 0.72, 0.28
    cx = (r_maj + r_min * torch.cos(v)) * torch.cos(u)
    cy = (r_maj + r_min * torch.cos(v)) * torch.sin(u)
    cz = r_min * torch.sin(v)
    sal = 0.85 + 0.15 * torch.cos(v)
    base = torch.stack((cx, cy, cz, sal), dim=-1)  # [N, 4]
    out = base.unsqueeze(0).expand(bsz, n_pts, 4).clone()
    for b in range(bsz):
        ang = 0.25 * float(b)
        ca, sa = math.cos(ang), math.sin(ang)
        x0 = out[b, :, 0].clone()
        z0 = out[b, :, 2].clone()
        out[b, :, 0] = ca * x0 - sa * z0
        out[b, :, 2] = sa * x0 + ca * z0
    return out


@torch.no_grad()
def run_pointflow(dev: torch.device, smoke: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    d_w = 64
    sweep_rows: List[Dict[str, Any]] = []
    configs = (
        [(256, 4, 2, 1), (1024, 4, 4, 2)]
        if smoke
        else [
            (256, 4, 4, 2),
            (1024, 1, 4, 2),
            (1024, 4, 4, 2),
            (1024, 8, 4, 2),
            (2048, 4, 4, 2),
            (1024, 4, 1, 2),
            (1024, 4, 2, 2),
            (1024, 4, 4, 1),
        ]
    )
    for n_pts, bsz, f_steps, g_steps in configs:
        torch.manual_seed(20261125)
        pf = ScarFieldPointFlow3D(
            ScarFieldPointFlowConfig(
                d_world=d_w, num_points=n_pts, num_poles=16, d_point=64,
                flow_steps=f_steps, geo_steps=g_steps,
            )
        ).to(dev)
        z_world = build_harmonic_unit_frame(bsz, d_w, phase_seed=4242, device=dev)
        x1_tgt = _make_deterministic_torus_target(bsz, n_pts, dev)

        # Warmup
        _ = pf.sample(z_world)
        _ = pf.learn_step_no_grad(x1_tgt, z_world, async_mode=True)
        _dev_sync(dev)

        n_rep = 2 if smoke else 4
        t0 = time.perf_counter()
        for _ in range(n_rep):
            pts = pf.sample(z_world)
        _dev_sync(dev)
        sample_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

        t1 = time.perf_counter()
        last_m = None
        for _ in range(n_rep):
            last_m = pf.learn_step_no_grad(x1_tgt, z_world, async_mode=True)
        _dev_sync(dev)
        learn_ms = (time.perf_counter() - t1) * 1000.0 / n_rep
        host_m = last_m.flush_host() if last_m is not None else {}

        cur_mb, drv_mb = _mem_stats_mb(dev)
        w_samp = _profile_watch_ops(dev, lambda: pf.sample(z_world))
        w_learn = _profile_watch_ops(dev, lambda: pf.learn_step_no_grad(x1_tgt, z_world, async_mode=True))
        if w_samp or w_learn:
            raise AssertionError(f"PointScarFlow WATCH_OPS non-empty: sample={w_samp}, learn={w_learn}")

        sweep_rows.append(
            {
                "num_points": n_pts,
                "batch_size": bsz,
                "flow_steps": f_steps,
                "geo_steps": g_steps,
                "sample_ms": round(sample_ms, 2),
                "sample_points_per_s": round((bsz * n_pts) / max(1e-6, sample_ms / 1000.0), 1),
                "learn_ms": round(learn_ms, 2),
                "learn_points_per_s": round((bsz * n_pts) / max(1e-6, learn_ms / 1000.0), 1),
                "out_shape": list(pts.shape),
                "loss_ot": host_m.get("loss_ot", 0.0),
                "vel_cos": host_m.get("vel_cos", 0.0),
                "cur_mb": cur_mb,
                "drv_mb": drv_mb,
                "watch_ops": [],
            }
        )
        del pf, z_world, x1_tgt, pts
        _cleanup(dev)
    out["PF1_scaling"] = sweep_rows

    # PF2: Chat 3D Coupling (S_world vs GoldenSlice P_perp_lang) & .sfield.scar / .scar roundtrip
    d_eng = 64 if smoke else 128
    n_pts_chat = 256 if smoke else 1024
    cfg = ScarFieldConfig(
        d_form=d_eng, d_world=d_eng, d_bus=d_eng, d_key=d_eng, num_macro_cycles=1,
        enable_point_flow_3d=True, point_flow_num_points=n_pts_chat,
    )
    eng, tr = _make_engine_and_trainer(cfg, dev)
    quads_t = make_parallel_quads_tensor(max_len=48 if smoke else 96)
    tr.calibrate_golden_slice_nullspace_(quads_t, k_lang=12)

    p_en, p_pt = PARALLEL_CALIBRATION_QUADS[0][0], PARALLEL_CALIBRATION_QUADS[0][1]
    st0_bytes = int(eng.init_state(1, dev).total_state_bytes)

    def _chat_cos(apply_gs: bool) -> Tuple[float, float, int]:
        # Warmup
        _ = eng.synthesize_chat_3d_geometry(p_en, apply_golden_slice=apply_gs)
        _dev_sync(dev)
        t_c0 = time.perf_counter()
        g_en = eng.synthesize_chat_3d_geometry(p_en, apply_golden_slice=apply_gs)
        g_pt = eng.synthesize_chat_3d_geometry(p_pt, apply_golden_slice=apply_gs)
        _dev_sync(dev)
        ms = (time.perf_counter() - t_c0) * 1000.0 / 2.0
        cos_v = float(torch.nn.functional.cosine_similarity(g_en.reshape(1, -1), g_pt.reshape(1, -1), dim=-1).cpu().item())
        return round(ms, 2), round(cos_v, 6), int(eng.init_state(1, dev).total_state_bytes)

    sw_ms, sw_cos, sw_bytes = _chat_cos(False)
    gs_ms, gs_cos, gs_bytes = _chat_cos(True)

    # .sfield.scar + .scar export & reload parity
    with tempfile.TemporaryDirectory() as tmpd:
        sf_path = Path(tmpd) / "pf3d_test.sfield.scar"
        e8_path = Path(tmpd) / "pf3d_cond_pole.scar"
        assert eng.point_flow_3d is not None
        z_probe = build_harmonic_unit_frame(2, d_eng, phase_seed=777, device=dev)
        ref_pts = eng.point_flow_3d.sample(z_probe)
        _dev_sync(dev)

        t_sv0 = time.perf_counter()
        sf_bytes = eng.point_flow_3d.save_packed_scar_container(sf_path)
        sv_ms = (time.perf_counter() - t_sv0) * 1000.0

        t_ld0 = time.perf_counter()
        pf_rel, mm_c = ScarFieldPointFlow3D.load_packed_scar_mmap(sf_path, verify_crc=True)
        pf_rel = pf_rel.to(dev)
        rel_pts = pf_rel.sample(z_probe)
        _dev_sync(dev)
        ld_ms = (time.perf_counter() - t_ld0) * 1000.0

        rel_cos = float(
            torch.nn.functional.cosine_similarity(ref_pts.reshape(1, -1), rel_pts.reshape(1, -1), dim=-1).cpu().item()
        )
        mm_c.close()
        e8_bytes = eng.point_flow_3d.export_e8_scar("cond_pole_e8", e8_path)
        del pf_rel, ref_pts, rel_pts, z_probe

    out["PF2_chat3d_golden_roundtrip"] = {
        "d_world": d_eng,
        "num_points": n_pts_chat,
        "S_world_ms": sw_ms,
        "S_world_crosslingual_cos": sw_cos,
        "P_perp_lang_ms": gs_ms,
        "P_perp_lang_crosslingual_cos": gs_cos,
        "scache_delta_bytes": max(abs(sw_bytes - st0_bytes), abs(gs_bytes - st0_bytes)),
        "sfield_scar_bytes": int(sf_bytes),
        "save_ms": round(sv_ms, 2),
        "mmap_load_and_sample_ms": round(ld_ms, 2),
        "post_reload_sample_cos": round(rel_cos, 6),
        "export_e8_scar_bytes": int(e8_bytes),
    }
    del eng, tr, quads_t
    _cleanup(dev)
    return out


# ---------------------------------------------------------------------------
# Suite 4: O(1) Substrate, Chunkwise WY & E8 Quantizer Backends
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_substrate(dev: torch.device, smoke: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    t_list = (64, 512) if smoke else (64, 512, 2048)

    # 1. SCache, MultiSlotSCache, MixtureOfScarsGate O(1) invariance
    sc = SCache(slot_dim=64, num_slots=8, mode="hybrid").to(dev)
    ms = MultiSlotSCache(slot_dim=64, num_slots=8).to(dev)
    mos = MixtureOfScarsGate(64, 64, num_experts=8, top_k=2, rank=8, device=dev)

    sc_bytes, ms_bytes, mos_bytes = {}, {}, {}
    for t_len in t_list:
        slots = build_harmonic_unit_frame(t_len * 8, 64, phase_seed=11, device=dev).reshape(1, t_len, 8, 64)
        grads = build_harmonic_unit_frame(t_len * 8, 64, phase_seed=29, device=dev).reshape(1, t_len, 8, 64)
        sc.record_scar(slots, grads, surprise=torch.tensor(0.85, device=dev))
        ms.record_gradient_scar(slots, grads, surprise=torch.tensor(0.85, device=dev))
        x_m = build_harmonic_unit_frame(t_len, 64, phase_seed=37, device=dev)
        _ = mos(x_m)
        _dev_sync(dev)
        sc_bytes[str(t_len)] = {"reported": sc.memory_bytes, "storage": recursive_scache_storage_bytes(sc)}
        ms_bytes[str(t_len)] = {"reported": ms.memory_bytes, "storage": recursive_scache_storage_bytes(ms)}
        mos_bytes[str(t_len)] = {"reported": mos.total_bytes, "storage": audit_unique_module_bytes(mos)}
        del slots, grads, x_m

    w_sc = _profile_watch_ops(
        dev,
        lambda: sc.modulate(build_harmonic_unit_frame(8, 64, phase_seed=5, device=dev).unsqueeze(0)),
    )
    w_ms = _profile_watch_ops(
        dev,
        lambda: ms.modulate(build_harmonic_unit_frame(8, 64, phase_seed=5, device=dev)),
    )
    w_mos = _profile_watch_ops(dev, lambda: mos(build_harmonic_unit_frame(16, 64, phase_seed=5, device=dev)))
    if w_sc or w_ms or w_mos:
        raise AssertionError(f"O(1) Substrate WATCH_OPS non-empty: sc={w_sc}, ms={w_ms}, mos={w_mos}")

    out["SUB1_o1_containers"] = {
        "SCache": sc_bytes,
        "SCache_delta_bytes": max(v["storage"] for v in sc_bytes.values()) - min(v["storage"] for v in sc_bytes.values()),
        "MultiSlotSCache": ms_bytes,
        "MultiSlot_delta_bytes": max(v["storage"] for v in ms_bytes.values()) - min(v["storage"] for v in ms_bytes.values()),
        "MixtureOfScarsGate": mos_bytes,
        "MoS_delta_bytes": max(v["storage"] for v in mos_bytes.values()) - min(v["storage"] for v in mos_bytes.values()),
        "watch_ops": [],
    }
    del sc, ms, mos
    _cleanup(dev)

    # 2. scar_native/chunkwise_wy.py vs sequential_widrow_hoff_reference
    wy_native_rows: List[Dict[str, Any]] = []
    wy_t_list = (256,) if smoke else (256, 512, 2048)
    for t_len in wy_t_list:
        h_kv, h_q, d_h = 4, 4, 64
        k_u = build_harmonic_unit_frame(h_kv * t_len, d_h, phase_seed=101, device=dev).reshape(1, h_kv, t_len, d_h)
        q_u = build_harmonic_unit_frame(h_q * t_len, d_h, phase_seed=103, device=dev).reshape(1, h_q, t_len, d_h)
        v_t = build_harmonic_unit_frame(h_kv * t_len, d_h, phase_seed=107, device=dev).reshape(1, h_kv, t_len, d_h) * 0.5
        eta_h = torch.full((h_kv,), 0.45, device=dev)
        lam_h = torch.full((h_kv,), 0.05, device=dev)
        g_gate = torch.full((1, h_kv, t_len), 0.35, device=dev)

        # Sequential reference (only measure for T <= 512 or once for T=2048)
        _ = sequential_widrow_hoff_reference(k_u[:, :, :32], v_t[:, :, :32], q_u[:, :, :32], eta_h, lam_h, g_gate[:, :, :32])
        _dev_sync(dev)
        t_s0 = time.perf_counter()
        ref_r, _, _ = sequential_widrow_hoff_reference(k_u, v_t, q_u, eta_h, lam_h, g_gate)
        _dev_sync(dev)
        seq_ms = (time.perf_counter() - t_s0) * 1000.0

        for c_sz in (32, 64, 128):
            _ = chunkwise_wy_widrow_hoff_forward(k_u, v_t, q_u, eta_h, lam_h, g_gate, chunk_size=c_sz)
            _dev_sync(dev)
            n_rep = 2 if smoke else 4
            t_c0 = time.perf_counter()
            wy_r = None
            for _ in range(n_rep):
                wy_r, _, _ = chunkwise_wy_widrow_hoff_forward(k_u, v_t, q_u, eta_h, lam_h, g_gate, chunk_size=c_sz)
            _dev_sync(dev)
            wy_ms = (time.perf_counter() - t_c0) * 1000.0 / n_rep
            assert wy_r is not None
            cos_v = float(torch.nn.functional.cosine_similarity(ref_r.reshape(1, -1), wy_r.reshape(1, -1), dim=-1).cpu().item())
            max_err = float((ref_r - wy_r).abs().amax().cpu().item())
            w_wy = _profile_watch_ops(
                dev, lambda: chunkwise_wy_widrow_hoff_forward(k_u, v_t, q_u, eta_h, lam_h, g_gate, chunk_size=c_sz)
            )
            if w_wy:
                raise AssertionError(f"Chunkwise WY WATCH_OPS non-empty: {w_wy}")
            wy_native_rows.append(
                {
                    "T": t_len,
                    "chunk_size": c_sz,
                    "seq_ms": round(seq_ms, 2),
                    "wy_ms": round(wy_ms, 2),
                    "speedup_vs_seq": round(seq_ms / max(1e-6, wy_ms), 2),
                    "tok_per_s": round(t_len / max(1e-6, wy_ms / 1000.0), 1),
                    "cos_vs_seq": round(cos_v, 7),
                    "max_abs_err": float(f"{max_err:.3e}"),
                    "watch_ops": [],
                }
            )
        del k_u, q_u, v_t, eta_h, lam_h, g_gate, ref_r
        _cleanup(dev)

    # 3. proper_time_bus.chunkwise_wy_channel_selective_scan
    wy_bus_rows: List[Dict[str, Any]] = []
    for t_len in ((256,) if smoke else (512, 2048)):
        bsz_w, num_g, d_k, d_sub = 2, 8, 64, 16
        q_b = build_harmonic_unit_frame(bsz_w * t_len, d_k, phase_seed=211, device=dev).reshape(bsz_w, t_len, d_k)
        k_b = build_harmonic_unit_frame(bsz_w * t_len, d_k, phase_seed=223, device=dev).reshape(bsz_w, t_len, d_k)
        v_b = build_harmonic_unit_frame(bsz_w * t_len * num_g, d_sub, phase_seed=227, device=dev).reshape(bsz_w, t_len, num_g, d_sub)
        beta_b = torch.full((bsz_w, t_len, num_g), 0.25, device=dev)
        for c_sz in (16, 32, 64):
            _ = chunkwise_wy_channel_selective_scan(q_b, k_b, v_b, beta_b, chunk_size=c_sz)
            _dev_sync(dev)
            t_b0 = time.perf_counter()
            for _ in range(3):
                _ = chunkwise_wy_channel_selective_scan(q_b, k_b, v_b, beta_b, chunk_size=c_sz)
            _dev_sync(dev)
            ms_b = (time.perf_counter() - t_b0) * 1000.0 / 3.0
            wy_bus_rows.append(
                {
                    "T": t_len,
                    "wy_chunk_size": c_sz,
                    "ms": round(ms_b, 2),
                    "tok_per_s": round((bsz_w * t_len) / max(1e-6, ms_b / 1000.0), 1),
                }
            )
        del q_b, k_b, v_b, beta_b
        _cleanup(dev)

    out["SUB2_chunkwise_wy"] = {"native": wy_native_rows, "bus_selective": wy_bus_rows}

    # 4. E8 Quantizer: conway_sloane_e8_cuda_fast (MPS) vs dense [N_blk, 256] matmul (MPS) vs C99 CPU
    lut_cpu = build_canonical_e8_lut256(torch.device("cpu"))
    hn2_cpu = 0.5 * (lut_cpu * lut_cpu).sum(dim=1)
    lut_dev = lut_cpu.to(dev)
    hn2_dev = hn2_cpu.to(dev)
    e8_rows: List[Dict[str, Any]] = []
    shapes = [(256, 256)] if smoke else [(256, 256), (512, 512), (1024, 1024), (2048, 2048)]
    clib = get_compiled_c_lib()
    for out_f, in_f in shapes:
        w_cpu = build_harmonic_unit_frame(out_f, in_f, phase_seed=out_f * 13 + 7) * math.sqrt(float(in_f))
        w_dev = w_cpu.to(dev)

        # Warmup & measure O(8) vectorized MPS
        _ = conway_sloane_e8_cuda_fast(w_dev, lut_dev, need_codes=True, need_dequant_f32=True)
        _dev_sync(dev)
        n_rep = 3 if smoke else 10
        t0 = time.perf_counter()
        codes_fast = None
        for _ in range(n_rep):
            codes_fast, _, _ = conway_sloane_e8_cuda_fast(w_dev, lut_dev, need_codes=True, need_dequant_f32=True)
        _dev_sync(dev)
        fast_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

        # Dense [N_blk, 256] matmul on device
        n_blk = (out_f * in_f) // 8
        blks = w_dev.reshape(n_blk, 8)
        lut_t = lut_dev.T.contiguous()
        neg_hn2 = -hn2_dev
        _ = torch.argmax(torch.addmm(neg_hn2, blks, lut_t), dim=-1)
        _dev_sync(dev)
        t1 = time.perf_counter()
        codes_dense = None
        for _ in range(n_rep):
            sc_m = torch.addmm(neg_hn2, blks, lut_t)
            codes_dense = torch.argmax(sc_m, dim=-1).to(torch.uint8).reshape(out_f, in_f // 8)
        _dev_sync(dev)
        dense_ms = (time.perf_counter() - t1) * 1000.0 / n_rep

        # C99 CPU encode
        z_np = w_cpu.numpy().reshape(n_blk, 8).astype(np.float32)
        zero_blk = np.zeros((n_blk // 8,), dtype=bool)
        t2 = time.perf_counter()
        c_c99 = _conway_sloane_e8_assign_np(z_np, zero_blk)
        c99_ms = (time.perf_counter() - t2) * 1000.0

        assert codes_fast is not None and codes_dense is not None
        fast_np = codes_fast.cpu().numpy().reshape(-1)
        dense_np = codes_dense.cpu().numpy().reshape(-1)
        c99_parity = float(np.mean(fast_np == c_c99))
        dense_parity = float(np.mean(fast_np == dense_np))
        mweights = (out_f * in_f) / 1e6

        e8_rows.append(
            {
                "shape": f"{out_f}x{in_f}",
                "fast_o8_ms": round(fast_ms, 3),
                "dense_256_ms": round(dense_ms, 3),
                "speedup_vs_dense": round(dense_ms / max(1e-6, fast_ms), 2),
                "c99_cpu_ms": round(c99_ms, 3),
                "c99_available": clib is not None,
                "mweights_per_s_fast": round(mweights / max(1e-9, fast_ms / 1000.0), 2),
                "c99_uint8_parity": round(c99_parity, 6),
                "dense_uint8_parity": round(dense_parity, 6),
            }
        )
        del w_cpu, w_dev, blks, codes_fast, codes_dense
        _cleanup(dev)

    out["SUB3_e8_quantizer"] = e8_rows
    return out


# ---------------------------------------------------------------------------
# Suite 5: R3 Tier 2B (Unexplored Paths)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_unexplored(
    dev: torch.device,
    warmup: int,
    measure: int,
    smoke: bool = False,
    save_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    d_base = 64 if smoke else 128

    # U1: T scaling (192, 512, 1024) at D=128, bsz=8, cycles=1
    t_rows: Dict[str, Any] = {}
    for t_len in ((32, 64) if smoke else (192, 512, 1024)):
        cfg = ScarFieldConfig(d_form=d_base, d_world=d_base, d_bus=d_base, d_key=d_base, num_macro_cycles=1)
        eng, tr = _make_engine_and_trainer(cfg, dev)
        batches = [make_structured_utf8_batch(4 if smoke else 8, t_len, i, dev) for i in range(warmup + measure)]
        res = _measure_step_arm(dev, tr, batches, warmup, measure)
        res["scache_1bus_bytes"] = int(eng.init_state(1, dev).total_state_bytes)
        t_rows[str(t_len)] = res
        del eng, tr, batches
        _cleanup(dev)
    out["U1_T_scaling"] = t_rows
    if save_cb is not None:
        save_cb(out)

    # U2: D scaling (128 vs 256, bsz=8, T=192, cycles=3)
    d_rows: Dict[str, Any] = {}
    for d_val in ((64, 128) if smoke else (128, 256)):
        cfg = ScarFieldConfig(
            d_form=d_val, d_world=d_val, d_bus=d_val, d_key=d_val, num_macro_cycles=(1 if smoke else 3)
        )
        eng, tr = _make_engine_and_trainer(cfg, dev)
        batches = [
            make_structured_utf8_batch(4 if smoke else 8, 32 if smoke else 192, i, dev)
            for i in range(warmup + measure)
        ]
        d_rows[f"D_{d_val}"] = _measure_step_arm(dev, tr, batches, warmup, measure)
        del eng, tr, batches
        _cleanup(dev)
    out["U2_D_scaling"] = d_rows
    if save_cb is not None:
        save_cb(out)

    # U3: System1CorpusScoutFleet select_frontier_batch overhead vs random selection
    cfg = ScarFieldConfig(d_form=d_base, d_world=d_base, d_bus=d_base, d_key=d_base, num_macro_cycles=1)
    eng, tr = _make_engine_and_trainer(cfg, dev)
    sel_bsz = 4 if smoke else 8
    cand_bsz = sel_bsz * 4
    seq_u3 = 32 if smoke else 192
    cand_batches = [
        torch.cat(
            (
                make_structured_utf8_batch(cand_bsz // 2, seq_u3, i, dev, diverse_mode=False),
                make_structured_utf8_batch(cand_bsz // 2, seq_u3, i, dev, diverse_mode=True),
            ),
            dim=0,
        )
        for i in range(warmup + measure)
    ]
    fleet = System1CorpusScoutFleet(oversample_factor=4, anchor_fraction=0.25)
    # Warmup
    _, _, _ = fleet.select_frontier_batch(eng, cand_batches[0], sel_bsz, sync_telemetry=False)
    _dev_sync(dev)
    t_s0 = time.perf_counter()
    for i in range(measure):
        bx_f, _, _ = fleet.select_frontier_batch(eng, cand_batches[i % len(cand_batches)], sel_bsz, sync_telemetry=False)
    _dev_sync(dev)
    scout_ms = (time.perf_counter() - t_s0) * 1000.0 / max(1, measure)
    scout_tel = fleet.flush_async_telemetry()
    w_sc_f = _profile_watch_ops(
        dev, lambda: fleet.select_frontier_batch(eng, cand_batches[0], sel_bsz, sync_telemetry=False)
    )
    if w_sc_f:
        raise AssertionError(f"System1CorpusScoutFleet WATCH_OPS non-empty: {w_sc_f}")
    rand_step = _measure_step_arm(dev, tr, [c[:sel_bsz] for c in cand_batches], warmup, measure)
    out["U3_corpus_scouts"] = {
        "cand_bsz": cand_bsz,
        "selected_bsz": sel_bsz,
        "select_frontier_ms": round(scout_ms, 2),
        "base_step_ms": rand_step["ms_per_step"],
        "scout_overhead_pct": round(100.0 * scout_ms / max(1e-6, rand_step["ms_per_step"]), 2),
        "epistemic_gain_ratio": scout_tel.epistemic_gain_ratio,
        "watch_ops": [],
    }
    del eng, tr, cand_batches, bx_f
    _cleanup(dev)
    if save_cb is not None:
        save_cb(out)

    # U4: Behrens-Scharf oblique projector & GoldenSlice calibration + runtime delta
    cfg = ScarFieldConfig(
        d_form=d_base, d_world=d_base, d_bus=d_base, d_key=d_base, num_macro_cycles=1,
        golden_k_lang=12, oblique_ridge=1e-4,
    )
    eng, tr = _make_engine_and_trainer(cfg, dev)
    batches_u4 = [make_structured_utf8_batch(4 if smoke else 8, seq_u3, i, dev) for i in range(warmup + measure)]
    base_u4 = _measure_step_arm(dev, tr, batches_u4, warmup, measure)

    t_bs0 = time.perf_counter()
    bs_cnt = tr.calibrate_behrens_scharf_from_batch_(batches_u4[0], subspace_rank=4)
    _dev_sync(dev)
    bs_cal_ms = (time.perf_counter() - t_bs0) * 1000.0

    quads_t = make_parallel_quads_tensor(max_len=48 if smoke else 96)
    t_gs0 = time.perf_counter()
    _ = tr.calibrate_golden_slice_nullspace_(quads_t, k_lang=12)
    _dev_sync(dev)
    gs_cal_ms = (time.perf_counter() - t_gs0) * 1000.0

    active_u4 = _measure_step_arm(dev, tr, batches_u4, warmup, measure)
    out["U4_behrens_and_golden"] = {
        "base_ms_per_step": base_u4["ms_per_step"],
        "behrens_cal_ms": round(bs_cal_ms, 2),
        "behrens_buses_calibrated": int(bs_cnt),
        "golden_cal_ms": round(gs_cal_ms, 2),
        "active_ms_per_step": active_u4["ms_per_step"],
        "step_overhead_pct": round(
            100.0 * (active_u4["ms_per_step"] - base_u4["ms_per_step"]) / max(1e-6, base_u4["ms_per_step"]), 2
        ),
        "watch_ops": [],
    }
    del eng, tr, batches_u4, quads_t
    _cleanup(dev)
    if save_cb is not None:
        save_cb(out)

    # U5: Ghost-Jump + antiloop_weight (training step + interactive generate_reply transparency)
    u5_res: Dict[str, Any] = {}
    for al_w in (0.0, 0.05):
        cfg = ScarFieldConfig(
            d_form=d_base, d_world=d_base, d_bus=d_base, d_key=d_base, num_macro_cycles=1,
            antiloop_weight=al_w,
        )
        eng, tr = _make_engine_and_trainer(cfg, dev)
        batches_u5 = [make_structured_utf8_batch(4 if smoke else 8, seq_u3, i, dev) for i in range(warmup + measure)]
        u5_res[f"train_antiloop_{al_w}"] = _measure_step_arm(dev, tr, batches_u5, warmup, measure)
        if al_w == 0.05:
            max_new = 8 if smoke else 24
            st_raw = eng.init_state(batch_size=1, device=dev)
            b_dev = torch.full((1,), 65, dtype=torch.long, device=dev)
            w_raw_hits, d2h_raw, _ = _profile_watch_ops_and_ops(
                dev, lambda: eng.step_byte_raw_scores_device(b_dev, st_raw), use_dispatch=True
            )
            if w_raw_hits or d2h_raw["aten::d2h_copy"] > 0:
                raise AssertionError(f"step_byte_raw_scores_device sync/d2h hit: {w_raw_hits}, {d2h_raw}")
            st_int = eng.init_state(batch_size=1, device=dev)
            w_int_hits, d2h_int, _ = _profile_watch_ops_and_ops(
                dev, lambda: eng.step_byte_interactive_device(b_dev, st_int), use_dispatch=True
            )
            if w_int_hits or d2h_int["aten::d2h_copy"] > 0:
                raise AssertionError(f"step_byte_interactive_device sync/d2h hit: {w_int_hits}, {d2h_int}")
            u5_res["interactive_device_watch_ops"] = w_raw_hits + w_int_hits
            u5_res["interactive_device_d2h_copy"] = d2h_raw["aten::d2h_copy"] + d2h_int["aten::d2h_copy"]

            for gj_flag in (False, True):
                _dev_sync(dev)
                tg0 = time.perf_counter()
                rep = eng.generate_reply(
                    "Explain O(1) SCache",
                    max_new_bytes=max_new,
                    enable_ghost_jump_scouts=gj_flag,
                    require_world_support=False,
                    apply_repulsive_anti_loop=True,
                )
                _dev_sync(dev)
                gen_ms = (time.perf_counter() - tg0) * 1000.0
                w_gen_hits, d2h_gen, _ = _profile_watch_ops_and_ops(
                    dev,
                    lambda gj_flag=gj_flag: eng.generate_reply(
                        "Explain O(1) SCache",
                        max_new_bytes=max_new,
                        enable_ghost_jump_scouts=gj_flag,
                        require_world_support=False,
                        apply_repulsive_anti_loop=True,
                    ),
                    use_dispatch=True,
                )
                if w_gen_hits:
                    raise AssertionError(f"WATCH_OPS non-empty in generate_reply(GJ={int(gj_flag)}): {w_gen_hits}")
                u5_res[f"interactive_ghost_jump_{int(gj_flag)}"] = {
                    "total_ms": round(gen_ms, 2),
                    "bytes_generated": int(rep.bytes_generated),
                    "ms_per_byte": round(gen_ms / max(1, int(rep.bytes_generated)), 2),
                    "abstained_0x00": bool(rep.abstained_0x00),
                    "watch_ops": w_gen_hits,
                    "d2h_copy": d2h_gen["aten::d2h_copy"],
                    "note": "100% Zero-Sync GPU-resident interactive decode loop with single explicit final return boundary D2H copy.",
                }
        del eng, tr, batches_u5
        _cleanup(dev)
    out["U5_ghost_jump_antiloop"] = u5_res
    if save_cb is not None:
        save_cb(out)

    # U6: MacroScoutGeodesicFleet vs VectorizedMacroScoutFleet (M=2, D=64, T=64) + expand_scarfield_geodesic_isometry
    d_fl, t_fl, b_fl = 64, 32 if smoke else 64, 4
    cfg_fl = ScarFieldConfig(d_form=d_fl, d_world=d_fl, d_bus=d_fl, d_key=d_fl, num_macro_cycles=1)
    specs = [MacroScoutSpec("prose", weight=1.0), MacroScoutSpec("code", weight=1.0, owns_biorth_organ=True)]
    b0 = make_structured_utf8_batch(b_fl, t_fl, 0, dev)
    b1 = make_structured_utf8_batch(b_fl, t_fl, 1, dev)

    eng_m1, _ = _make_engine_and_trainer(cfg_fl, dev)
    fleet_m = MacroScoutGeodesicFleet(eng_m1, specs, enable_cuda_streams=False)
    _dev_sync(dev)
    tm0 = time.perf_counter()
    tel_m = fleet_m.run_concurrent_round(
        [lambda _e, _h: MacroBatchSpec(b0), lambda _e, _h: MacroBatchSpec(b1)],
        local_steps=2,
        merge_after=True,
    )
    _dev_sync(dev)
    macro_ms = (time.perf_counter() - tm0) * 1000.0
    w_macro_hits, d2h_macro, _ = _profile_watch_ops_and_ops(
        dev,
        lambda: fleet_m.run_concurrent_round(
            [lambda _e, _h: MacroBatchSpec(b0), lambda _e, _h: MacroBatchSpec(b1)],
            local_steps=2,
            merge_after=True,
        ),
        use_dispatch=True,
    )
    if w_macro_hits:
        raise AssertionError(f"WATCH_OPS non-empty in MacroScoutGeodesicFleet: {w_macro_hits}")
    del eng_m1, fleet_m
    _cleanup(dev)

    eng_m2, _ = _make_engine_and_trainer(cfg_fl, dev)
    vec_fleet = VectorizedMacroScoutFleet(eng_m2, specs)
    _dev_sync(dev)
    tv0 = time.perf_counter()
    tel_v = vec_fleet.run_vectorized_round(
        lambda _bank, _h, _st: VectorizedRoundBatch(byte_ids=torch.stack((b0, b1), dim=0), state_in=_st),
        local_steps=2,
        merge_after=True,
    )
    _dev_sync(dev)
    vec_ms = (time.perf_counter() - tv0) * 1000.0
    w_vec_hits, d2h_vec, _ = _profile_watch_ops_and_ops(
        dev,
        lambda: vec_fleet.run_vectorized_round(
            lambda _bank, _h, _st: VectorizedRoundBatch(byte_ids=torch.stack((b0, b1), dim=0), state_in=_st),
            local_steps=2,
            merge_after=True,
        ),
        use_dispatch=True,
    )
    if w_vec_hits:
        raise AssertionError(f"WATCH_OPS non-empty in VectorizedMacroScoutFleet: {w_vec_hits}")
    del eng_m2, vec_fleet
    _cleanup(dev)

    # Geodesic isometry expansion D=64 -> D=128
    eng_edge, _ = _make_engine_and_trainer(cfg_fl, dev)
    dst_cfg = ScarFieldConfig(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=1)
    out_pre = eng_edge.forward_sequence(b0, adaptive_depth=False)
    _dev_sync(dev)
    te0 = time.perf_counter()
    eng_core = expand_scarfield_geodesic_isometry(eng_edge, dst_cfg).to(dev)
    _dev_sync(dev)
    exp_ms = (time.perf_counter() - te0) * 1000.0
    out_post = eng_core.forward_sequence(b0, adaptive_depth=False)
    scores_cos = float(
        torch.nn.functional.cosine_similarity(
            out_pre["scores"].reshape(1, -1), out_post["scores"].reshape(1, -1), dim=-1
        ).cpu().item()
    )
    hw_cos = float(
        torch.nn.functional.cosine_similarity(
            out_pre["h_world"].reshape(-1, d_fl), out_post["h_world"][..., :d_fl].reshape(-1, d_fl), dim=-1
        ).mean().cpu().item()
    )

    out["U6_fleets_and_isometry"] = {
        "MacroScoutGeodesicFleet_M2_2steps_ms": round(macro_ms, 2),
        "MacroScout_rebasin_perms": int(tel_m.rebasin_permutations_applied),
        "MacroScout_watch_ops": w_macro_hits,
        "MacroScout_d2h_copy": d2h_macro["aten::d2h_copy"],
        "VectorizedMacroScoutFleet_M2_2steps_ms": round(vec_ms, 2),
        "Vectorized_rebasin_perms": int(tel_v.rebasin_permutations_applied),
        "Vectorized_watch_ops": w_vec_hits,
        "Vectorized_d2h_copy": d2h_vec["aten::d2h_copy"],
        "fleet_sync_note": "100% Zero-Sync GPU-resident fleet execution and geodesic merge (single explicit boundary telemetry flush).",
        "expand_64_to_128_ms": round(exp_ms, 2),
        "isometry_scores_cos": round(scores_cos, 6),
        "isometry_h_world_equatorial_cos": round(hw_cos, 6),
    }
    del eng_edge, eng_core, out_pre, out_post, b0, b1
    _cleanup(dev)
    if save_cb is not None:
        save_cb(out)
    return out


# ---------------------------------------------------------------------------
# Suite 6: R5 Controlled Telemetry Overhead Matrix
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_r5(
    dev: torch.device,
    dims: Sequence[int],
    bsz: int,
    seq_len: int,
    warmup: int,
    n_steps: int,
    include_cycles3_crosscheck: bool = True,
    save_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Counterbalanced Latin-square R5 telemetry matrix eliminating Apple Silicon thermal-ramp bias."""
    results: Dict[str, Any] = {}
    configs_to_run: List[Tuple[int, int, int, int]] = [(d_v, 1, warmup, n_steps) for d_v in dims]
    if include_cycles3_crosscheck and 128 in dims and n_steps >= 8:
        configs_to_run.append((128, 3, 1, 10))

    latin_4 = (
        ("A_off", "B1_strided_async_8", "B2_strided_async_16", "C_per_step_full"),
        ("B1_strided_async_8", "C_per_step_full", "A_off", "B2_strided_async_16"),
        ("B2_strided_async_16", "A_off", "C_per_step_full", "B1_strided_async_8"),
        ("C_per_step_full", "B2_strided_async_16", "A_off", "B1_strided_async_8"),
    )
    latin_8 = latin_4 + tuple(tuple(reversed(row)) for row in reversed(latin_4))

    for d_dim, cycles, w_cnt, m_cnt in configs_to_run:
        key_group = f"D{d_dim}_cycles{cycles}_steps{m_cnt}"
        arm_specs = (
            ("A_off", "off", 8),
            ("B1_strided_async_8", "strided_async", 8),
            ("B2_strided_async_16", "strided_async", 16),
            ("C_per_step_full", "per_step_full", 1),
        )
        if cycles == 3:
            arm_specs = (("A_off", "off", 8), ("B1_strided_async_8", "strided_async", 8))
            schedule = (
                ("A_off", "B1_strided_async_8"),
                ("B1_strided_async_8", "A_off"),
            )
            n_rounds = 2
        elif m_cnt >= 16:
            schedule = latin_8
            n_rounds = 8
        else:
            schedule = latin_4
            n_rounds = 4

        block_steps = max(1, m_cnt // n_rounds)
        eff_steps = block_steps * n_rounds
        batches = [make_structured_utf8_batch(bsz, seq_len, i, dev) for i in range(max(8, w_cnt + eff_steps))]

        print(
            f"[R5 {key_group}] Counterbalanced {n_rounds}x{block_steps}={eff_steps} steps/arm "
            f"(D={d_dim}, cycles={cycles}, bsz={bsz}, T={seq_len})...",
            flush=True,
        )
        cfg = ScarFieldConfig(
            d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=cycles
        )
        eng, tr = _make_engine_and_trainer(cfg, dev)
        state_b0 = int(eng.init_state(1, dev).total_state_bytes)

        collectors: Dict[str, TelemetryCollector] = {}
        arm_times: Dict[str, float] = {nm: 0.0 for nm, _, _ in arm_specs}
        arm_steps_done: Dict[str, int] = {nm: 0 for nm, _, _ in arm_specs}
        arm_ring_delta_mb: Dict[str, float] = {}
        cold_flush_ms_map: Dict[str, float] = {nm: 0.0 for nm, _, _ in arm_specs}

        for nm, mode, stride in arm_specs:
            collectors[nm] = TelemetryCollector(TelemetryConfig(mode=mode, stride=stride, ring_capacity=256))

        # Warmup shaders & collectors
        tr.telemetry = collectors["A_off"]
        for wi in range(w_cnt):
            tr.step_batch_(batches[wi % len(batches)], async_mode=True)
        _dev_sync(dev)
        cur_after_off_warmup, _ = _mem_stats_mb(dev)

        for nm, mode, _ in arm_specs:
            if mode == "off":
                arm_ring_delta_mb[nm] = 0.0
                continue
            cur_pre, _ = _mem_stats_mb(dev)
            collectors[nm]._ensure_device_buffers(dev)
            _dev_sync(dev)
            cur_post, _ = _mem_stats_mb(dev)
            arm_ring_delta_mb[nm] = round(max(0.0, cur_post - cur_pre), 3)
            # Cold flush warmup on 1 tick
            tr.telemetry = collectors[nm]
            tr.step_count = 0
            tr.step_batch_(batches[0], async_mode=True)
            _dev_sync(dev)
            tc0 = time.perf_counter()
            _ = collectors[nm].flush_to_host()
            cold_flush_ms_map[nm] = round((time.perf_counter() - tc0) * 1000.0, 3)

        # Counterbalanced Latin-square rounds
        for r_idx, order in enumerate(schedule):
            for arm_nm in order:
                tel = collectors[arm_nm]
                tr.telemetry = tel
                cur_s0 = arm_steps_done[arm_nm]
                _dev_sync(dev)
                t0 = time.perf_counter()
                for bi in range(block_steps):
                    tr.step_count = cur_s0 + bi
                    tr.step_batch_(batches[(cur_s0 + bi) % len(batches)], async_mode=True)
                _dev_sync(dev)
                arm_times[arm_nm] += time.perf_counter() - t0
                arm_steps_done[arm_nm] = cur_s0 + block_steps
            print(f"  [R5 {key_group}] round {r_idx + 1}/{n_rounds} complete", flush=True)

        state_b1 = int(eng.init_state(1, dev).total_state_bytes)
        cur_final_mb, drv_final_mb = _mem_stats_mb(dev)

        group_res: Dict[str, Any] = {}
        off_ms = (arm_times["A_off"] * 1000.0) / max(1, arm_steps_done["A_off"])
        for nm, mode, stride in arm_specs:
            tel = collectors[nm]
            ms_per_step = (arm_times[nm] * 1000.0) / max(1, arm_steps_done[nm])
            overhead_pct = 0.0 if nm == "A_off" else 100.0 * (ms_per_step - off_ms) / max(1e-6, off_ms)

            # Flush any accumulated ticks first, then run isolated 1-step steady-state warm flush benchmark
            post_burst_flush_ms = 0.0
            post_step_first_d2h_ms = 0.0
            warm_flush_ms = 0.0
            warm_flush_count = 0
            if mode != "off":
                _dev_sync(dev)
                tb0 = time.perf_counter()
                _ = tel.flush_to_host()
                post_burst_flush_ms = (time.perf_counter() - tb0) * 1000.0

                tr.telemetry = tel
                tel.mark_event("flush")
                tr.step_batch_(batches[0], async_mode=True)
                _dev_sync(dev)
                ts0 = time.perf_counter()
                _ = tel.snapshot_dict(last_n=1)
                post_step_first_d2h_ms = (time.perf_counter() - ts0) * 1000.0
                _ = tel.snapshot_dict(last_n=1)
                tf0 = time.perf_counter()
                payload = tel.flush_to_host()
                warm_flush_ms = (time.perf_counter() - tf0) * 1000.0
                warm_flush_count = int(payload["count"])

            tr.telemetry = tel
            tel.mark_event("flush") if mode != "off" else None
            watch_hits = _profile_watch_ops(dev, lambda: tr.step_batch_(batches[0], async_mode=True))
            if watch_hits:
                raise AssertionError(f"R5 {key_group} {nm} WATCH_OPS non-empty: {watch_hits}")

            ring_bytes = (
                int(tel._ring_packed.numel() * tel._ring_packed.element_size())
                if getattr(tel, "_ring_packed", None) is not None
                else 0
            )
            group_res[nm] = {
                "mode": mode,
                "stride": stride,
                "steps_measured": int(arm_steps_done[nm]),
                "ms_per_step": round(ms_per_step, 2),
                "overhead_pct": round(overhead_pct, 2),
                "total_recorded": int(tel._total_recorded),
                "ring_gpu_kib": round(ring_bytes / 1024.0, 2),
                "cur_after_mb": cur_final_mb,
                "cur_delta_vs_off_mb": arm_ring_delta_mb[nm],
                "drv_mb": drv_final_mb,
                "scache_delta_bytes": int(state_b1 - state_b0),
                "cold_flush_ms": cold_flush_ms_map[nm],
                "post_burst_flush_ms": round(post_burst_flush_ms, 3),
                "post_step_first_d2h_ms": round(post_step_first_d2h_ms, 3),
                "warm_flush_ms": round(warm_flush_ms, 3),
                "warm_flush_count": warm_flush_count,
                "watch_ops": watch_hits,
            }
            print(
                f"  -> {nm}: {ms_per_step:.2f} ms/st ({overhead_pct:+.2f}%) | "
                f"warm_flush={warm_flush_ms:.3f} ms (d2h1={post_step_first_d2h_ms:.2f} ms, burst={post_burst_flush_ms:.2f} ms, cnt={warm_flush_count}) | "
                f"ring={ring_bytes/1024.0:.1f} KiB | drv={drv_final_mb:.1f} MiB | watch={watch_hits}",
                flush=True,
            )

        results[key_group] = group_res
        if save_cb is not None:
            save_cb(results)
        del eng, tr, collectors, batches
        _cleanup(dev)

    return results


def _merge_dict(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(dst)
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def _save_payload(out_path: Path, payload: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="R3 & R5 Empirical MPS Benchmark Runner")
    ap.add_argument("--device", type=str, default="mps", choices=["mps", "cuda", "cpu", "auto"])
    ap.add_argument(
        "--suite",
        type=str,
        default="smoke",
        choices=["all", "tier1", "tier2", "pointflow", "substrate", "unexplored", "r5", "smoke"],
    )
    ap.add_argument("--steps-tier1", type=int, default=40)
    ap.add_argument("--tier1-arms", type=str, default="", help="Comma-separated Tier 1 arm names to run")
    ap.add_argument("--steps-tier2", type=int, default=4)
    ap.add_argument("--tier2-exps", type=str, default="", help="Comma-separated Tier 2 experiment tags (E1..E6)")
    ap.add_argument("--warmup-tier2", type=int, default=1)
    ap.add_argument("--steps-unexplored", type=int, default=3)
    ap.add_argument("--steps-r5", type=int, default=40)
    ap.add_argument("--warmup-r5", type=int, default=2)
    ap.add_argument("--r5-dims", type=str, default="128,256")
    ap.add_argument("--r5-no-cycles3", action="store_true", help="Skip the D=128 cycles=3 crosscheck in R5")
    ap.add_argument("--out-json", type=str, default="/tmp/m_bench_r3_r5_mps.json")
    ap.add_argument("--merge", action="store_true", help="Deep-merge into existing --out-json instead of overwriting")
    args = ap.parse_args()

    dev = _select_device(args.device)
    out_path = Path(args.out_json)
    payload: Dict[str, Any] = {}
    if args.merge and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    payload["meta"] = {
        "device": str(dev),
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "watch_ops_checked": list(WATCH_OPS),
        "baseline_anchor": BASELINE_ANCHOR,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    def _update_section(sec_key: str, sec_data: Dict[str, Any]) -> None:
        if args.merge and isinstance(payload.get(sec_key), dict):
            payload[sec_key] = _merge_dict(payload[sec_key], sec_data)
        else:
            payload[sec_key] = sec_data
        _save_payload(out_path, payload)

    tier1_arms = [x.strip() for x in args.tier1_arms.split(",") if x.strip()] or None
    tier2_exps = [x.strip() for x in args.tier2_exps.split(",") if x.strip()] or None

    with torch.no_grad():
        if args.suite == "smoke":
            payload["smoke_tier1"] = run_tier1(dev, d_dim=64, bsz=4, seq_len=32, cycles=1, n_steps=2, smoke=True)
            payload["smoke_tier2"] = run_tier2(
                dev, d_dim=64, bsz=4, seq_len=32, cycles=1, warmup=1, measure=1, smoke=True
            )
            payload["smoke_pointflow"] = run_pointflow(dev, smoke=True)
            payload["smoke_substrate"] = run_substrate(dev, smoke=True)
            payload["smoke_unexplored"] = run_unexplored(dev, warmup=1, measure=1, smoke=True)
            payload["smoke_r5"] = run_r5(
                dev, dims=(64,), bsz=4, seq_len=32, warmup=1, n_steps=4, include_cycles3_crosscheck=False
            )
        else:
            if args.suite in ("all", "tier1"):
                res_t1 = run_tier1(
                    dev, d_dim=128, bsz=16, seq_len=192, cycles=3, n_steps=args.steps_tier1,
                    arms_filter=tier1_arms,
                    save_cb=lambda d: _update_section("tier1", d),
                )
                _update_section("tier1", res_t1)
            if args.suite in ("all", "tier2"):
                res_t2 = run_tier2(
                    dev, d_dim=128, bsz=16, seq_len=192, cycles=3,
                    warmup=args.warmup_tier2, measure=args.steps_tier2,
                    exps_filter=tier2_exps,
                    save_cb=lambda d: _update_section("tier2", d),
                )
                _update_section("tier2", res_t2)
            if args.suite in ("all", "pointflow"):
                _update_section("pointflow", run_pointflow(dev, smoke=False))
            if args.suite in ("all", "substrate"):
                _update_section("substrate", run_substrate(dev, smoke=False))
            if args.suite in ("all", "unexplored"):
                res_u = run_unexplored(
                    dev, warmup=args.warmup_tier2, measure=args.steps_unexplored, smoke=False,
                    save_cb=lambda d: _update_section("unexplored", d),
                )
                _update_section("unexplored", res_u)
            if args.suite in ("all", "r5"):
                r5_dims = [int(x.strip()) for x in args.r5_dims.split(",") if x.strip()]
                res_r5 = run_r5(
                    dev,
                    dims=r5_dims,
                    bsz=16,
                    seq_len=192,
                    warmup=args.warmup_r5,
                    n_steps=args.steps_r5,
                    include_cycles3_crosscheck=not args.r5_no_cycles3,
                    save_cb=lambda d: _update_section("r5", d),
                )
                _update_section("r5", res_r5)

    _save_payload(out_path, payload)
    print(f"[DONE] Saved benchmark JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproducible `T = 0` Component & Scar-Operator Ablation Harness (`ScarField v11.2-Harmonic`).

Isolates the individual contribution of the Scar Operator (`E8`, `2-bit` ternary scars, `UVV` Vernier,
`HorizonCulledSymplecticGenerator` scars, `MoSGeodesicDomainBank`) and all major canonical components
(`AGENTS.md` § 4.2 + 7-phase / 60-stage pipeline in `docs/ESTUDO_FLUXO_APRENDIZADO_T0.md`) from `T = 0`.

How this extends/complements `scripts/benchmark_scarfield_v11_2_prototypes.py` (`T4a`/`T4b`):
  - `benchmark_scarfield_v11_2_prototypes.py` validates `T4a` (3 scar tiers under `crystal_only` on
    synthetic harmonic batches) and `T4b` (6 individual micro-levers in isolation).
  - `scripts/ablate_t0_components.py` runs a unified 33-arm controlled ablation matrix branching from
    a single full `v11.2` anchor (`A0_full_v11_2`) on a shared deterministic `T = 0` workload
    (`tabula_rasa_v10_curriculum` + periodic `0x00` OOC batches + Associative Recall short/long lag
    probes + `HELDOUT_OPEN_PROSE_PT/EN` BPB + OOC vs in-cone cosine gap), while verifying `SCache O(1)`
    (`delta_bytes == 0`), Zero-Gaussian, Zero-Autograd, IEEE-754 norm stability, and Zero-Sync
    (`WATCH_OPS == []`, `aten::d2h_copy == 0`) across **CPU, Apple Metal (`mps`), and NVIDIA CUDA (`cuda`)**.

Mandatory MPS execution command (Apple Silicon GPU lock + Anti-OOM watermarks):
  PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \\
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python scripts/ablate_t0_components.py \\
  --device mps --mode full --out-json artifacts/ablation_t0/ablation_report.json

Turnkey Google Colab CUDA execution command (T4 / L4 / A100):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/ablate_t0_components.py \\
  --device cuda --mode full --d-model 128 --out-json artifacts/ablation_t0/ablation_report_cuda.json
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import types
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_DEFAULT_SCARFIELD_CACHE_DIR = os.environ.get(
    "SCARFIELD_CACHE_DIR",
    "/content/scarfield_cache"
    if os.path.isdir("/content")
    else str(REPO_ROOT / "artifacts" / "ablation_t0" / ".cache"),
)
os.environ.setdefault("SCARFIELD_WIKI_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/wiki_cache.json")
os.environ.setdefault("SCARFIELD_PY_FUNC_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/py_funcs_cache.json")

import torch
import torch.nn as nn

from scar_field import ScarFieldConfig, ScarFieldEngine  # noqa: E402
from scar_field.anti_memorization_eval import (  # noqa: E402
    build_nonce_epistemic_abstention_tasks,
    build_nonce_world_tasks,
)
from scar_field.blind_natural_eval import (  # noqa: E402
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    compute_calibrated_open_bpb,
)
from scar_field.cayley_geodesic import HorizonCulledSymplecticGenerator  # noqa: E402
from scar_field.e8_lattice import (  # noqa: E402
    E8SphericalLinear,
    _cuda_tc_dtype,
    build_harmonic_unit_frame,
    fwht64_rademacher,
    project_rows_to_unit_sphere,
)
from scar_field.elastic_mos import MoSGeodesicDomainBank  # noqa: E402
from scar_field.engine import format_scarfield_chat_turn  # noqa: E402
import scar_field.harmonic_native_learning as hnl_mod  # noqa: E402
import scar_field.macro_scout_fleet as msf_mod  # noqa: E402
import scar_field.proper_time_bus as ptb_mod  # noqa: E402
from scar_field.contrastive_biorth_p1 import ContrastiveP1BatchMeta  # noqa: E402
from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_  # noqa: E402
from scar_field.tabula_rasa_v10_curriculum import (  # noqa: E402
    generate_stream_e_epistemic_abstention,
    sample_raw_pairs_for_audit,
    sample_tabula_rasa_v10_batch,
)
from scripts.benchmark_m_bench_r3_r5_mps import (  # noqa: E402
    MAX_DRIVER_BYTES,
    WATCH_OPS as _BASE_WATCH_OPS,
    _cleanup,
    _dev_sync,
    _mem_stats_mb,
    _select_device,
    make_parallel_quads_tensor,
)
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

WATCH_OPS: Tuple[str, ...] = tuple(list(_BASE_WATCH_OPS) + ["cuda::synchronize"])
WATCH_OP_SET = set(WATCH_OPS)
CPU_NATIVE_LINALG_OPS = frozenset({"aten::linalg_solve", "aten::_linalg_svd", "aten::linalg_svd", "aten::_linalg_qr_helper"})


# ==============================================================================
# 1. DEVICE-AGNOSTIC ZERO-SYNC PROFILER & ZERO-GAUSSIAN GUARD
# ==============================================================================


class _AblationWatchDispatchMode(TorchDispatchMode):
    """ATen dispatch watcher detecting host syncs, CPU fallbacks, and D2H copies on MPS/CUDA/CPU."""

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


def _profile_watch_ops(
    dev: torch.device,
    fn: Callable[[], None],
    use_dispatch_mode: bool = False,
) -> Tuple[List[str], List[str], int, int]:
    """Profiles 1 hot step returning `(watch_ops, cpu_native_linalg_ops, d2h_copy_count, total_ops)`."""
    _dev_sync(dev)
    mps_sync_hits = 0
    cuda_sync_hits = 0
    orig_mps_sync = torch.mps.synchronize if hasattr(torch, "mps") else None
    orig_cuda_sync = torch.cuda.synchronize if hasattr(torch, "cuda") else None

    def _count_mps_sync(*a: Any, **kw: Any) -> Any:
        nonlocal mps_sync_hits
        mps_sync_hits += 1
        assert orig_mps_sync is not None
        return orig_mps_sync(*a, **kw)

    def _count_cuda_sync(*a: Any, **kw: Any) -> Any:
        nonlocal cuda_sync_hits
        cuda_sync_hits += 1
        assert orig_cuda_sync is not None
        return orig_cuda_sync(*a, **kw)

    try:
        if orig_mps_sync is not None:
            torch.mps.synchronize = _count_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = _count_cuda_sync  # type: ignore[assignment]
        with _AblationWatchDispatchMode() as wd:
            fn()
    finally:
        if orig_mps_sync is not None:
            torch.mps.synchronize = orig_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = orig_cuda_sync  # type: ignore[assignment]
    _dev_sync(dev)

    d2h_cnt = int(wd.hits.get("aten::d2h_copy", 0))
    watch_hits: List[str] = []
    cpu_linalg_hits: List[str] = []
    for k, v in sorted(wd.hits.items()):
        if v <= 0 or k == "aten::d2h_copy":
            continue
        if dev.type == "cpu" and (k in CPU_NATIVE_LINALG_OPS or k == "aten::_local_scalar_dense"):
            cpu_linalg_hits.append(f"{k}:{v}")
        else:
            watch_hits.append(f"{k}:{v}")
    if mps_sync_hits > 0:
        watch_hits.append(f"mps::synchronize:{mps_sync_hits}")
    if cuda_sync_hits > 0:
        watch_hits.append(f"cuda::synchronize:{cuda_sync_hits}")
    return sorted(watch_hits), sorted(cpu_linalg_hits), d2h_cnt, int(wd.total_ops)


@contextmanager
def _zero_gaussian_guard() -> Iterator[Dict[str, int]]:
    """Counts any runtime invocation of Gaussian random generators (`randn`, `normal`, `normal_`)."""
    counts = {"randn": 0, "randn_like": 0, "normal": 0, "tensor_normal_": 0}
    orig_randn = torch.randn
    orig_randn_like = torch.randn_like
    orig_normal = torch.normal
    orig_tensor_normal_ = torch.Tensor.normal_

    def _w_randn(*a: Any, **kw: Any) -> torch.Tensor:
        counts["randn"] += 1
        return orig_randn(*a, **kw)

    def _w_randn_like(*a: Any, **kw: Any) -> torch.Tensor:
        counts["randn_like"] += 1
        return orig_randn_like(*a, **kw)

    def _w_normal(*a: Any, **kw: Any) -> torch.Tensor:
        counts["normal"] += 1
        return orig_normal(*a, **kw)

    def _w_tensor_normal_(self: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        counts["tensor_normal_"] += 1
        return orig_tensor_normal_(self, *a, **kw)

    try:
        torch.randn = _w_randn  # type: ignore[assignment]
        torch.randn_like = _w_randn_like  # type: ignore[assignment]
        torch.normal = _w_normal  # type: ignore[assignment]
        torch.Tensor.normal_ = _w_tensor_normal_  # type: ignore[method-assign]
        yield counts
    finally:
        torch.randn = orig_randn  # type: ignore[assignment]
        torch.randn_like = orig_randn_like  # type: ignore[assignment]
        torch.normal = orig_normal  # type: ignore[assignment]
        torch.Tensor.normal_ = orig_tensor_normal_  # type: ignore[method-assign]


# ==============================================================================
# 2. SHARED DETERMINISTIC T = 0 WORKLOAD & PROBES
# ==============================================================================


@dataclass
class StepSampleCPU:
    bx: torch.Tensor
    mx: torch.Tensor
    ooc_mask: Optional[torch.Tensor]
    p1_meta: ContrastiveP1BatchMeta


@dataclass
class AssociativeProbeCPU:
    short_bx: torch.Tensor
    short_ans_mask: torch.Tensor
    long_bx: torch.Tensor
    long_ans_mask: torch.Tensor


@dataclass
class EpistemicProbeCPU:
    in_cone_bx: torch.Tensor
    ooc_bx: torch.Tensor
    ooc_prompts: List[str]


def _move_p1_meta(meta: ContrastiveP1BatchMeta, dev: torch.device) -> ContrastiveP1BatchMeta:
    return ContrastiveP1BatchMeta(
        prompt_span_mask=meta.prompt_span_mask.to(dev),
        trigger_indices=meta.trigger_indices.to(dev),
        concept_ids=meta.concept_ids.to(dev),
        lang_ids=meta.lang_ids.to(dev),
    )


def _inject_ooc_rows_into_batch(
    rng: random.Random,
    bx: torch.Tensor,
    mx: torch.Tensor,
    ooc_mask: Optional[torch.Tensor],
    meta: ContrastiveP1BatchMeta,
    n_ooc_rows: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, ContrastiveP1BatchMeta]:
    """Deterministically injects pure `0x00` OOC rows on periodic steps so `loss_vacuum` & OOC separation train from T=0."""
    bsz, seq_len = bx.shape
    eff_ooc = ooc_mask.clone() if ooc_mask is not None else torch.zeros((bsz, seq_len), dtype=torch.bool)
    bx_out = bx.clone()
    mx_out = mx.clone()
    cids = meta.concept_ids.clone()
    lids = meta.lang_ids.clone()
    pspan = meta.prompt_span_mask.clone()
    trigs = meta.trigger_indices.clone()

    for k in range(min(n_ooc_rows, bsz)):
        r_idx = bsz - 1 - k
        # Force an OOC query from stream_e ending in `0x00`
        while True:
            _, q_txt, _, _, is_ooc = generate_stream_e_epistemic_abstention(rng)
            if is_ooc:
                break
        op_b = format_scarfield_chat_turn(q_txt, assistant_text=None) + b"\x00"
        raw_arr = list(op_b[:seq_len])
        n_tok = len(raw_arr)
        bx_out[r_idx].fill_(32)
        bx_out[r_idx, :n_tok] = torch.tensor(raw_arr, dtype=torch.long)
        mx_out[r_idx].zero_()
        if n_tok >= 2:
            mx_out[r_idx, n_tok - 2] = 1.6
        eff_ooc[r_idx].zero_()
        lo = max(0, n_tok - 7)
        hi = max(lo + 1, n_tok - 1)
        eff_ooc[r_idx, lo:hi] = True
        cids[r_idx] = -1
        lids[r_idx] = -1
        pspan[r_idx].zero_()
        trigs[r_idx] = min(seq_len - 1, max(0, n_tok - 2))

    new_meta = ContrastiveP1BatchMeta(
        prompt_span_mask=pspan,
        trigger_indices=trigs,
        concept_ids=cids,
        lang_ids=lids,
    )
    return bx_out, mx_out, eff_ooc, new_meta


def build_associative_recall_probes(n_probes: int = 8) -> AssociativeProbeCPU:
    """Builds deterministic key-value Associative Recall probes at short (<16B) and long (>=64B) lags."""
    short_rows: List[List[int]] = []
    short_masks: List[List[bool]] = []
    long_rows: List[List[int]] = []
    long_masks: List[List[bool]] = []
    long_filler = (
        b"context segment alpha beta gamma delta epsilon zeta eta theta iota kappa lambda "
    )

    for i in range(n_probes):
        key = f"K{10 + i}".encode("ascii")
        val = f"{317 + i * 73:04d}".encode("ascii")  # 4-byte numeric code
        # Short lag (< 16 bytes between val end and query start)
        s_seq = b"\x02" + key + b"=" + val + b"; go. Q:" + key + b"=" + val + b"\x04"
        # Answer is the second `val` (at end before \x04)
        s_ans_start = len(s_seq) - 5
        s_pad = list(s_seq) + [32] * max(0, 48 - len(s_seq))
        s_m = [False] * (48 - 1)
        for p in range(s_ans_start - 1, s_ans_start + 3):
            s_m[p] = True
        short_rows.append(s_pad[:48])
        short_masks.append(s_m)

        # Long lag (>= 72 bytes between val end and query start)
        fill = (long_filler[i % 13 :] + long_filler[: i % 13])[:72]
        l_seq = b"\x02" + key + b"=" + val + b"; " + fill + b" Q:" + key + b"=" + val + b"\x04"
        l_ans_start = len(l_seq) - 5
        l_len = 112
        l_pad = list(l_seq) + [32] * max(0, l_len - len(l_seq))
        l_m = [False] * (l_len - 1)
        for p in range(l_ans_start - 1, l_ans_start + 3):
            l_m[p] = True
        long_rows.append(l_pad[:l_len])
        long_masks.append(l_m)

    return AssociativeProbeCPU(
        short_bx=torch.tensor(short_rows, dtype=torch.long),
        short_ans_mask=torch.tensor(short_masks, dtype=torch.bool),
        long_bx=torch.tensor(long_rows, dtype=torch.long),
        long_ans_mask=torch.tensor(long_masks, dtype=torch.bool),
    )


def build_epistemic_ooc_probe(n_pairs: int = 4) -> EpistemicProbeCPU:
    """Builds held-out in-cone vs OOC prompt pairs using `anti_memorization_eval` nonce tasks."""
    in_tasks = build_nonce_world_tasks(n_tasks=n_pairs)
    ooc_tasks = build_nonce_epistemic_abstention_tasks()[:n_pairs]
    in_bytes = [list(format_scarfield_chat_turn(t["prompt"], None)) for t in in_tasks]
    ooc_bytes = [list(format_scarfield_chat_turn(t["prompt"], None)) for t in ooc_tasks]
    max_in = max(len(r) for r in in_bytes)
    max_ooc = max(len(r) for r in ooc_bytes)
    t_eff = max(32, ((max(max_in, max_ooc) + 15) // 16) * 16)
    in_t = torch.full((len(in_bytes), t_eff), 32, dtype=torch.long)
    ooc_t = torch.full((len(ooc_bytes), t_eff), 32, dtype=torch.long)
    for i, r in enumerate(in_bytes):
        in_t[i, : min(t_eff, len(r))] = torch.tensor(r[:t_eff], dtype=torch.long)
    for i, r in enumerate(ooc_bytes):
        ooc_t[i, : min(t_eff, len(r))] = torch.tensor(r[:t_eff], dtype=torch.long)
    return EpistemicProbeCPU(
        in_cone_bx=in_t,
        ooc_bx=ooc_t,
        ooc_prompts=[t["prompt"] for t in ooc_tasks],
    )


def build_shared_workload(
    n_steps: int,
    bsz: int,
    seq_len: int,
    seed: int,
) -> Dict[str, Any]:
    """Pre-generates all deterministic T=0 training & evaluation tensors on CPU before any arm runs."""
    v10_pairs = sample_raw_pairs_for_audit(seed=20261001, n_samples=600)
    quads_cal = make_parallel_quads_tensor(max_len=64)
    steps: List[StepSampleCPU] = []
    for st_i in range(n_steps):
        rng = random.Random(seed + st_i * 7919)
        bx, mx, _, _, ooc_m, meta = sample_tabula_rasa_v10_batch(rng, bsz=bsz, max_seq_len=seq_len)
        # Ensure periodic deterministic OOC supervision every 5th step (and step 0 for Behrens-Scharf calibration)
        if st_i == 0 or (st_i % 5 == 4) or ooc_m is None:
            bx, mx, ooc_m, meta = _inject_ooc_rows_into_batch(rng, bx, mx, ooc_m, meta, n_ooc_rows=1)
        steps.append(StepSampleCPU(bx=bx, mx=mx, ooc_mask=ooc_m, p1_meta=meta))

    assoc_probe = build_associative_recall_probes(n_probes=8)
    ooc_probe = build_epistemic_ooc_probe(n_pairs=4)
    return {
        "v10_pairs": v10_pairs,
        "quads_cal": quads_cal,
        "steps": steps,
        "assoc_probe": assoc_probe,
        "ooc_probe": ooc_probe,
    }


# ==============================================================================
# 3. ARM DEFINITIONS (ALL 33 ARMS + 18 QUICK SUBSET)
# ==============================================================================


@dataclass
class ArmSpec:
    arm_id: str
    group: str
    description: str
    quick: bool
    config_overrides: Dict[str, Any] = field(default_factory=dict)
    use_uvv: bool = True
    vernier_bits: int = 4
    fast_scar_rank: int = 0
    forward_mode: str = "subvoronoi_vernier"
    heal_every: int = 5
    use_spectral_init: bool = True
    use_golden_cal: bool = True
    use_behrens_cal: bool = True
    use_p1: bool = True
    use_ooc: bool = True
    mos_top_k: Optional[int] = None
    # Hook flags (arm-scoped inside this script ONLY)
    hook_continuous_float: bool = False
    hook_no_ternary_scars: bool = False
    hook_no_symplectic_scars: bool = False
    hook_no_flow_percept: bool = False
    hook_no_proper_time: bool = False
    hook_no_tri_compass: bool = False
    hook_simple_riemannian: bool = False
    hook_no_ghost_jump_juiz: bool = False


def build_all_arms() -> List[ArmSpec]:
    return [
        # --- Baselines ---
        ArmSpec(
            arm_id="A0_full_v11_2",
            group="baseline",
            description="Full ScarField v11.2 reference baseline (2 macro-cycles, 5-tier SCache, UVV(4,0), spectral+Golden+BS+P1+OOC)",
            quick=True,
        ),
        ArmSpec(
            arm_id="A1_minimal_baseline",
            group="baseline",
            description="Stripped minimal skeleton (1 cycle, no mixers/F2/biorth/ring/Golden/BS/scars/P1/spectral/GJ+Juiz)",
            quick=True,
            config_overrides={
                "num_macro_cycles": 1,
                "enable_multihop_buses": False,
                "enable_reversible_harmonic_mixer": False,
                "wave_lags": (1, 2, 3),
                "enable_repeat_phase": False,
                "morpheme_span_mix": 0.0,
                "enable_f2_coalescence": False,
                "biorth_slots": 0,
                "biorth_buckets": 1,
                "ring_len": 0,
                "enable_kalman_fast": True,
                "golden_k_lang": 0,
                "s1_steps": 1,
                "s2_steps": 1,
                "enable_post_bus_s2_escalation": False,
                "scout_g0_theta": 0.0,
                "num_scars": 0,
                "antiloop_weight": 0.0,
                "in_cone_support_weight": 0.0,
                "vacuum_kappa": 0.18,
            },
            use_spectral_init=False,
            use_golden_cal=False,
            use_behrens_cal=False,
            use_p1=False,
            hook_no_symplectic_scars=True,
            hook_no_ghost_jump_juiz=True,
        ),
        # --- Scar Operator Tiers ---
        ArmSpec(
            arm_id="B1_no_e8_continuous_float",
            group="scar_operator",
            description="Replace Gosset E8 + ternary quantization with unquantized continuous FWHT-64 unit frame",
            quick=True,
            use_uvv=False,
            heal_every=0,
            hook_continuous_float=True,
        ),
        ArmSpec(
            arm_id="B2_crystal_only",
            group="scar_operator",
            description="Disable sub-Voronoi Vernier in forward pass (1.000 bpw E8 + 2-bit ternary crystal_only)",
            quick=True,
            config_overrides={"plasticity_forward_mode": "crystal_only"},
            forward_mode="crystal_only",
        ),
        ArmSpec(
            arm_id="B3_uvv_8bit_fast16",
            group="scar_operator",
            description="Upshift UVV(4,0) -> UVV(8,16) (8-bit Vernier + rank-16 FP16 fast scar)",
            quick=False,
            config_overrides={"plasticity_vernier_bits": 8, "plasticity_fast_scar_rank": 16},
            vernier_bits=8,
            fast_scar_rank=16,
        ),
        ArmSpec(
            arm_id="B4_no_ternary_scars",
            group="scar_operator",
            description="Disable 2-bit C^1 ternary atomic scars (scar_rank=0, gamma_scar=0 across all E8 layers)",
            quick=True,
            hook_no_ternary_scars=True,
        ),
        ArmSpec(
            arm_id="B5_no_symplectic_scars",
            group="scar_operator",
            description="Disable HorizonCulledSymplecticGenerator localized scars (num_scars=0 in flow & flow_percept)",
            quick=True,
            config_overrides={"num_scars": 0},
            hook_no_symplectic_scars=True,
        ),
        ArmSpec(
            arm_id="B6_mos_top1",
            group="scar_operator",
            description="Mount 4-specialist MoSGeodesicDomainBank(top_k=1) on top of A0",
            quick=True,
            mos_top_k=1,
        ),
        ArmSpec(
            arm_id="B7_mos_top2",
            group="scar_operator",
            description="Mount 4-specialist MoSGeodesicDomainBank(top_k=2) on top of A0",
            quick=False,
            mos_top_k=2,
        ),
        # --- Phase 1: FrontEnd & Perceptual Flow ---
        ArmSpec(
            arm_id="C1_no_f2_coalescence",
            group="phase1_frontend",
            description="Disable F2 causal pulse coalescence (enable_f2_coalescence=False)",
            quick=True,
            config_overrides={"enable_f2_coalescence": False},
        ),
        ArmSpec(
            arm_id="C2_no_wave_lags",
            group="phase1_frontend",
            description="Disable multi-scale byte wave lags (wave_lags=() lag-0 only)",
            quick=False,
            config_overrides={"wave_lags": ()},
        ),
        ArmSpec(
            arm_id="C3_no_repeat_phase_morpheme",
            group="phase1_frontend",
            description="Disable repeat_phase harmonics & delimiter-masked morpheme_span",
            quick=False,
            config_overrides={"enable_repeat_phase": False, "morpheme_span_mix": 0.0},
        ),
        ArmSpec(
            arm_id="C4_no_flow_percept",
            group="phase1_frontend",
            description="Bypass pre-bus 2-step flow_percept Cayley–Woodbury flow (identity passthrough)",
            quick=True,
            hook_no_flow_percept=True,
        ),
        # --- Phase 2: ProperTime & 5-Tier SCache O(1) ---
        ArmSpec(
            arm_id="D1_no_proper_time",
            group="phase2_scache",
            description="Disable relativistic ProperTime SO(2) phase rotation",
            quick=True,
            hook_no_proper_time=True,
        ),
        ArmSpec(
            arm_id="D2_no_kalman_fast_wy",
            group="phase2_scache",
            description="Disable Chunkwise WY W_fast scan (enable_kalman_fast=False, 1-step fallback)",
            quick=True,
            config_overrides={"enable_kalman_fast": False},
        ),
        ArmSpec(
            arm_id="D3_no_biorth_wheel",
            group="phase2_scache",
            description="Disable BiorthogonalDualWheel & Behrens–Scharf projector (biorth_slots=0)",
            quick=True,
            config_overrides={"biorth_slots": 0, "biorth_buckets": 1},
            use_behrens_cal=False,
        ),
        ArmSpec(
            arm_id="D4_no_behrens_scharf",
            group="phase2_scache",
            description="Disable Behrens–Scharf oblique projector while keeping BiorthogonalDualWheel",
            quick=False,
            use_behrens_cal=False,
        ),
        ArmSpec(
            arm_id="D5_no_sliding_ring",
            group="phase2_scache",
            description="Disable sensory SlidingRing buffer (ring_len=0)",
            quick=False,
            config_overrides={"ring_len": 0},
        ),
        ArmSpec(
            arm_id="D6_no_golden_slice",
            group="phase2_scache",
            description="Disable GoldenSlice P_perp_lang nullspace projection (golden_k_lang=0)",
            quick=False,
            config_overrides={"golden_k_lang": 0},
            use_golden_cal=False,
        ),
        ArmSpec(
            arm_id="D7_no_tri_compass",
            group="phase2_scache",
            description="Disable Tri-Compass (Delta_local, Delta_origin, Delta_goal) bus tier",
            quick=False,
            hook_no_tri_compass=True,
        ),
        ArmSpec(
            arm_id="D8_scache_compact_fp16_int8",
            group="phase2_scache",
            description="Compact SCache storage dtype float16 + INT8 W_fast quantization vs FP32",
            quick=False,
            config_overrides={"scache_state_dtype": "float16", "scache_w_fast_quant_mode": "int8"},
        ),
        # --- Phase 3: Adaptive Depth, Mixers & Macro-Cycles ---
        ArmSpec(
            arm_id="E1_always_s2_no_g0",
            group="phase3_depth_cycles",
            description="Disable adaptive S1/S2 & Gate G0 skip (always run full S2 depth)",
            quick=False,
            config_overrides={
                "s1_steps": 2,
                "s2_steps": 2,
                "s2_surprise_theta": 0.0,
                "enable_post_bus_s2_escalation": False,
                "scout_g0_theta": 0.0,
            },
        ),
        ArmSpec(
            arm_id="E2_s1_only_no_s2",
            group="phase3_depth_cycles",
            description="Disable S2 deliberation (S1 depth K=1 always)",
            quick=True,
            config_overrides={
                "s1_steps": 1,
                "s2_steps": 1,
                "enable_post_bus_s2_escalation": False,
                "scout_g0_theta": 0.0,
            },
        ),
        ArmSpec(
            arm_id="E3_no_post_bus_s2_esc",
            group="phase3_depth_cycles",
            description="Disable provisional post-bus margin S1->S2 escalation",
            quick=False,
            config_overrides={"enable_post_bus_s2_escalation": False},
        ),
        ArmSpec(
            arm_id="E4_no_cycle_mixers",
            group="phase3_depth_cycles",
            description="Disable ReversibleBlockCayleyHarmonicMixer in all macro-cycles",
            quick=True,
            config_overrides={"enable_reversible_harmonic_mixer": False},
        ),
        ArmSpec(
            arm_id="E5_single_macro_cycle",
            group="phase3_depth_cycles",
            description="Single macro-cycle (num_macro_cycles=1, enable_multihop_buses=False)",
            quick=True,
            config_overrides={"num_macro_cycles": 1, "enable_multihop_buses": False},
        ),
        # --- Phase 5: Optimizer Tiers ---
        ArmSpec(
            arm_id="F1_block64_updater",
            group="phase5_optimizer",
            description="Replace UVV(4,0) with Block64KalmanE8Updater (FP32 weight_sphere + Halley + NS)",
            quick=False,
            use_uvv=False,
        ),
        ArmSpec(
            arm_id="F2_simple_riemannian_no_halley_ns",
            group="phase5_optimizer",
            description="Pure Riemannian tangent + momentum + exp_retract without Block-64 Halley whitening or Newton–Schulz",
            quick=True,
            use_uvv=False,
            hook_simple_riemannian=True,
        ),
        # --- Phase 0 & Aux Losses ---
        ArmSpec(
            arm_id="G1_no_spectral_init",
            group="phase0_aux_losses",
            description="Skip spectral_init_v10 PPMI-1.5 seeding (pure deterministic harmonic frame from T=0)",
            quick=True,
            use_spectral_init=False,
        ),
        ArmSpec(
            arm_id="G2_no_ghost_jump_juiz",
            group="phase0_aux_losses",
            description="Disable Ghost-Jump (t->t+2) & Juiz critic auxiliary terms",
            quick=False,
            hook_no_ghost_jump_juiz=True,
        ),
        ArmSpec(
            arm_id="G3_no_ooc_vacuum",
            group="phase0_aux_losses",
            description="Disable 0x00 OOC vacuum margin loss (vacuum_kappa=0.0, out_of_cone_mask=None)",
            quick=False,
            config_overrides={"vacuum_kappa": 0.0},
            use_ooc=False,
        ),
        ArmSpec(
            arm_id="G4_no_in_cone_antiloop_p1",
            group="phase0_aux_losses",
            description="Disable In-Cone support, Anti-Loop regularizer, and P1 Pull-Push contrastive loss",
            quick=False,
            config_overrides={"in_cone_support_weight": 0.0, "antiloop_weight": 0.0},
            use_p1=False,
        ),
        # --- Minimal Core Synthesis Candidate ---
        ArmSpec(
            arm_id="H1_lean_core_candidate",
            group="core_candidate",
            description="Minimal Core Candidate (1 cycle, no mixers/flow_percept/biorth/ring/Golden/BS/Tri-Compass/GJ+Juiz/AntiLoop, keeps E8+Ternary+W_fast+Cayley+Tsallis1.5+OOC)",
            quick=True,
            config_overrides={
                "num_macro_cycles": 1,
                "enable_multihop_buses": False,
                "enable_reversible_harmonic_mixer": False,
                "biorth_slots": 0,
                "biorth_buckets": 1,
                "ring_len": 0,
                "golden_k_lang": 0,
                "enable_kalman_fast": True,
                "enable_f2_coalescence": True,
                "s1_steps": 1,
                "s2_steps": 2,
                "enable_post_bus_s2_escalation": True,
                "scout_g0_theta": 0.18,
                "num_scars": 8,
                "plasticity_vernier_bits": 4,
                "plasticity_fast_scar_rank": 0,
                "in_cone_support_weight": 0.25,
                "antiloop_weight": 0.0,
                "vacuum_kappa": 0.18,
            },
            use_spectral_init=True,
            use_golden_cal=False,
            use_behrens_cal=False,
            use_p1=False,
            use_ooc=True,
            hook_no_flow_percept=True,
            hook_no_tri_compass=True,
            hook_no_ghost_jump_juiz=True,
        ),
    ]


def _make_base_config(d_model: int, overrides: Mapping[str, Any]) -> ScarFieldConfig:
    n_sub = 4 if d_model <= 64 else 8
    kw: Dict[str, Any] = {
        "vocab_size": 256,
        "d_form": d_model,
        "d_world": d_model,
        "d_bus": d_model,
        "d_key": d_model,
        "num_subspaces": n_sub,
        "num_macro_cycles": 2,
        "enable_multihop_buses": True,
        "enable_reversible_harmonic_mixer": True,
        "mixer_block_size": 32,
        "mixer_block_rank": 4,
        "base_rank": 4,
        "num_scars": 16,
        "wave_lags": (1, 2, 3, 5, 8, 13),
        "shock_closure_decay": 0.80,
        "enable_repeat_phase": True,
        "morpheme_span_mix": 0.20,
        "enable_f2_coalescence": True,
        "f2_coalesce_theta": 0.32,
        "f2_max_patch_bytes": 6,
        "f2_pulse_mix": 0.35,
        "f2_break_on_ctrl": True,
        "wy_chunk_size": 32,
        "enable_kalman_fast": True,
        "biorth_slots": 16,
        "biorth_buckets": 4,
        "biorth_write_thresh": 0.22,
        "biorth_sync_stride": 16,
        "enable_biorth_uscar": True,
        "ring_len": 16,
        "repulsive_len": 8,
        "golden_k_lang": 12,
        "oblique_ridge": 1e-4,
        "s1_steps": 1,
        "s2_steps": 2,
        "s2_surprise_theta": 0.45,
        "enable_post_bus_s2_escalation": True,
        "uncertainty_margin_thresh": 0.22,
        "scout_g0_theta": 0.18,
        "vacuum_kappa": 0.18,
        "enable_adaptive_cap": True,
        "vac_bus_arbitration": "world_gated",
        "antiloop_weight": 0.08,
        "in_cone_support_weight": 0.25,
        "plasticity_vernier_bits": 4,
        "plasticity_fast_scar_rank": 0,
        "plasticity_forward_mode": "subvoronoi_vernier",
        "enable_point_flow_3d": False,
    }
    kw.update(overrides)
    return ScarFieldConfig(**kw)


# ==============================================================================
# 4. ARM-SCOPED TRY/FINALLY HOOKS (ZERO LEAKAGE BETWEEN ARMS)
# ==============================================================================


@contextmanager
def _arm_hooks_context(
    spec: ArmSpec,
    eng: ScarFieldEngine,
    trainer: Any,
) -> Iterator[Tuple[List[str], Callable[[], None]]]:
    """Applies arm-scoped overrides/hooks and restores every module-level patch in `finally`."""
    hooks_applied: List[str] = []
    post_step_cleanups: List[Callable[[], None]] = []

    orig_ptb_phase = ptb_mod.apply_relativistic_proper_time_phase
    orig_hnl_phase = hnl_mod.apply_relativistic_proper_time_phase
    orig_halley = hnl_mod._halley_spd_inv_direct
    orig_ns = hnl_mod._newton_schulz_orthogonalize
    orig_merge = msf_mod.biorthogonal_conflict_free_tangent_merge

    try:
        # 1. B1: Continuous float unit-frame E8 bypass (after pre-trainer setup)
        if spec.hook_continuous_float:
            hooks_applied.append("B1_continuous_fwht64_unit_sphere")
            for mod in eng.modules():
                if isinstance(mod, E8SphericalLinear):
                    mod.scar_rank = 0
                    if mod.gamma_scar is not None:
                        mod.gamma_scar.data.zero_()
                    if mod.a_scar is not None:
                        mod.a_scar.data.zero_()
                    if mod.b_scar is not None:
                        mod.b_scar.data.zero_()
                    mod.heal_residual_scars_svd = types.MethodType(lambda self, *a, **kw: None, mod)

                    def _cont_ensure(self_m: E8SphericalLinear) -> None:
                        src = getattr(self_m, "_shared_crystal_source", None)
                        if src is not None:
                            src.ensure_cached_quantized()
                            return
                        if self_m._frozen_packed is not None or self_m.weight_sphere is None:
                            return
                        dev_m = self_m.weight_sphere.device
                        sqrt_i = math.sqrt(float(self_m.in_features))
                        q_key = (self_m.weight_sphere._version, self_m.weight_sphere.data_ptr(), dev_m.type, dev_m.index)
                        if (
                            self_m._cached_q_key != q_key
                            or self_m._cached_w_q_rot is None
                            or self_m._cached_w_q_rot.device != dev_m
                        ):
                            w_u_ng = project_rows_to_unit_sphere(self_m.weight_sphere.detach().float())
                            w_r_ng = fwht64_rademacher(w_u_ng, self_m.signs, inverse=False) * sqrt_i
                            self_m._cached_w_q_rot = w_r_ng
                            self_m._cached_w_q_rot_bf16 = (
                                w_r_ng.to(_cuda_tc_dtype(dev_m)) if dev_m.type == "cuda" else None
                            )
                            self_m._cached_q_key = q_key

                    mod.ensure_cached_quantized = types.MethodType(_cont_ensure, mod)
                    mod._cached_q_key = None

        # 2. B4: Disable 2-bit ternary scars (already zeroed pre-trainer, guard post-trainer too)
        if spec.hook_no_ternary_scars:
            hooks_applied.append("B4_zero_ternary_scars")

        # 3. B5: Disable HorizonCulledSymplecticGenerator scars across flow + flow_percept
        if spec.hook_no_symplectic_scars:
            hooks_applied.append("B5_zero_symplectic_scars")
            for mod in eng.modules():
                if isinstance(mod, HorizonCulledSymplecticGenerator):
                    mod.active_scar_slots = 0
                    mod.total_rank = mod.base_rank
                    mod.scar_strength.data.zero_()

        # 4. C4: Bypass flow_percept cleanly in both forward and backward
        if spec.hook_no_flow_percept:
            hooks_applied.append("C4_bypass_flow_percept")
            fp = eng.flow_percept

            def _fp_fwd(
                self_fp: nn.Module,
                hf: torch.Tensor,
                hw: torch.Tensor,
                bus: torch.Tensor,
                num_steps: int = 2,
                step_mask: Optional[torch.Tensor] = None,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                return hf, hw

            def _fp_inv(
                self_fp: nn.Module,
                hf0: torch.Tensor,
                hw0: torch.Tensor,
                ghf0: torch.Tensor,
                ghw0: torch.Tensor,
                hf_raw: torch.Tensor,
                num_steps: int = 2,
                step_mask: Optional[torch.Tensor] = None,
            ) -> Dict[str, Any]:
                return {
                    "hf_in": hf0,
                    "hw_in": hw0,
                    "ghf_in": ghf0,
                    "ghw_in": ghw0,
                    "grad_bus": torch.zeros_like(hf0),
                    "e8_pairs_form": [],
                    "e8_pairs_world": [],
                    "scar_grads": {},
                }

            fp.forward = types.MethodType(_fp_fwd, fp)  # type: ignore[assignment]
            fp.invert_and_local_credit = types.MethodType(_fp_inv, fp)  # type: ignore[assignment]

            orig_apply_flow = trainer._apply_flow_updates_

            def _wrapped_apply_flow(
                self_tr: Any,
                flow_mod: Any,
                credit: Dict[str, Any],
                *a: Any,
                **kw: Any,
            ) -> None:
                if flow_mod is eng.flow_percept:
                    return
                orig_apply_flow(flow_mod, credit, *a, **kw)

            trainer._apply_flow_updates_ = types.MethodType(_wrapped_apply_flow, trainer)

        # 5. D1: Disable ProperTime phase everywhere (both proper_time_bus and harmonic_native_learning)
        if spec.hook_no_proper_time:
            hooks_applied.append("D1_no_proper_time_phase")
            buses = [eng.bus] + (list(eng.extra_buses) if eng.extra_buses is not None else [])
            for b_mod in buses:
                b_mod.inv_freq.zero_()
                b_mod.key_inv_freq.zero_()

            def _identity_phase(hf: torch.Tensor, prop_t: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
                return hf

            ptb_mod.apply_relativistic_proper_time_phase = _identity_phase  # type: ignore[assignment]
            hnl_mod.apply_relativistic_proper_time_phase = _identity_phase  # type: ignore[assignment]

        # 6. D7: Disable Tri-Compass cleanly across forward & _credit_bus_joint_o1_
        if spec.hook_no_tri_compass:
            hooks_applied.append("D7_no_tri_compass")
            buses = [eng.bus] + (list(eng.extra_buses) if eng.extra_buses is not None else [])
            for b_mod in buses:
                b_mod.tier_mix.data[3] = 0.0

                def _zero_tri_fwd(
                    self_b: Any,
                    h_world: torch.Tensor,
                    h_prev: torch.Tensor,
                    h_orig: torch.Tensor,
                    goal_w: torch.Tensor,
                ) -> torch.Tensor:
                    return torch.zeros(
                        h_world.shape[0], h_world.shape[1], self_b.d_bus, dtype=h_world.dtype, device=h_world.device
                    )

                b_mod._compute_tri_compass = types.MethodType(_zero_tri_fwd, b_mod)
                tri_e8 = b_mod.tri_compass_e8

                def _zero_e8_fwd(self_e: E8SphericalLinear, x: torch.Tensor) -> torch.Tensor:
                    return torch.zeros(*x.shape[:-1], self_e.out_features, dtype=x.dtype, device=x.device)

                tri_e8.forward = types.MethodType(_zero_e8_fwd, tri_e8)  # type: ignore[assignment]
                tri_upd = trainer.e8_updaters.get(id(tri_e8))
                if tri_upd is not None:
                    tri_upd.step_local_ = types.MethodType(lambda *a, **kw: None, tri_upd)
                    tri_upd.step_local_batch_ = types.MethodType(lambda *a, **kw: None, tri_upd)
                    tri_upd.step_local_from_accum_ = types.MethodType(lambda *a, **kw: None, tri_upd)

            def _rezero_tm3() -> None:
                for b_m in buses:
                    b_m.tier_mix.data[3] = 0.0

            post_step_cleanups.append(_rezero_tm3)

        # 7. F2: Pure Riemannian tangent + momentum + exp_retract (no Block-64 Halley whitening, no NS)
        if spec.hook_simple_riemannian:
            hooks_applied.append("F2_no_halley_whitening_no_ns")

            def _id_spd(a_mat: torch.Tensor, eye_n: torch.Tensor, n_steps: int = 8) -> torch.Tensor:
                return eye_n.expand_as(a_mat).clone()

            def _no_ns(m: torch.Tensor, steps: int = 5) -> torch.Tensor:
                return project_rows_to_unit_sphere(m)

            hnl_mod._halley_spd_inv_direct = _id_spd  # type: ignore[assignment]
            hnl_mod._newton_schulz_orthogonalize = _no_ns  # type: ignore[assignment]

            for upd in trainer.e8_updaters.values():
                if isinstance(upd, hnl_mod.Block64KalmanE8Updater):
                    upd.ridge = 1.0
                    upd.cov_blocks.zero_()
                    upd.cum_cov_blocks = None
                    orig_u = upd._update_from_cov_and_grad_

                    def _no_cov_upd(
                        self_u: hnl_mod.Block64KalmanE8Updater,
                        batch_cov: torch.Tensor,
                        *a: Any,
                        _orig: Callable[..., None] = orig_u,
                        **kw: Any,
                    ) -> None:
                        self_u.cov_blocks.zero_()
                        _orig(torch.zeros_like(batch_cov), *a, **kw)

                    upd._update_from_cov_and_grad_ = types.MethodType(_no_cov_upd, upd)

            for p_upd in trainer.pole_updaters.values():
                p_upd.curv_blocks_bf16 = None
                p_upd.orthogonalize_ns = False

        # 8. G2: Disable Ghost-Jump (0.20) & Juiz (0.15) auxiliary branches
        if spec.hook_no_ghost_jump_juiz:
            hooks_applied.append("G2_no_ghost_jump_juiz")
            eng.head.value_pole.data.zero_()
            vp_upd = trainer.pole_updaters.get(id(eng.head.value_pole))
            if vp_upd is not None:
                vp_upd.step_tangent_ = types.MethodType(lambda *a, **kw: None, vp_upd)

            def _patched_merge(
                branches: Sequence[torch.Tensor],
                w0_sphere_2d: torch.Tensor,
                *a: Any,
                **kw: Any,
            ) -> Any:
                b_list = list(branches)
                if w0_sphere_2d.shape[-1] == eng.cfg.d_world and len(b_list) >= 4:
                    # `ghw_branches[1]` is `ghw_aux` (Ghost-Jump + Juiz when paired_translation_ids is None)
                    b_list[1] = torch.zeros_like(b_list[1])
                return orig_merge(b_list, w0_sphere_2d, *a, **kw)

            msf_mod.biorthogonal_conflict_free_tangent_merge = _patched_merge  # type: ignore[assignment]

        yield hooks_applied, (lambda: [fn() for fn in post_step_cleanups])
    finally:
        ptb_mod.apply_relativistic_proper_time_phase = orig_ptb_phase  # type: ignore[assignment]
        hnl_mod.apply_relativistic_proper_time_phase = orig_hnl_phase  # type: ignore[assignment]
        hnl_mod._halley_spd_inv_direct = orig_halley  # type: ignore[assignment]
        hnl_mod._newton_schulz_orthogonalize = orig_ns  # type: ignore[assignment]
        msf_mod.biorthogonal_conflict_free_tangent_merge = orig_merge  # type: ignore[assignment]


# ==============================================================================
# 5. ARM EVALUATION & EXECUTION RUNNER
# ==============================================================================


@torch.no_grad()
def _measure_scache_o1(eng: ScarFieldEngine, dev: torch.device, mode: str) -> Dict[str, Any]:
    t_list = (64, 256, 1024) if mode == "quick" else (64, 256, 1024, 2048)
    by_t: Dict[str, int] = {}
    eng.eval()
    for t_len in t_list:
        row = torch.tensor(
            [[32 + ((i * 17 + 5) % 90) for i in range(t_len)]],
            dtype=torch.long,
            device=dev,
        )
        out = eng.forward_sequence(row, adaptive_depth=True, record_inversion_trace=False)
        by_t[str(t_len)] = int(out["state"].total_state_bytes)
        del out, row
        if t_len >= 1024:
            _cleanup(dev)
    vals = list(by_t.values())
    return {
        "bytes_by_T": by_t,
        "delta_bytes": int(max(vals) - min(vals)) if vals else 0,
    }


@torch.no_grad()
def _measure_norm_and_nan(
    eng: ScarFieldEngine,
    probe_bx: torch.Tensor,
) -> Tuple[float, int]:
    eng.eval()
    out = eng.forward_sequence(probe_bx, adaptive_depth=True, record_inversion_trace=False)
    hf = out["h_form"].float()
    hw = out["h_world"].float()
    sc = out["scores"].float()
    bc = out["bus_ctx"].float()
    nan_cnt = int(
        (~torch.isfinite(hf)).sum().item()
        + (~torch.isfinite(hw)).sum().item()
        + (~torch.isfinite(sc)).sum().item()
        + (~torch.isfinite(bc)).sum().item()
    )
    err_f = (torch.linalg.vector_norm(hf, dim=-1) - 1.0).abs().max()
    err_w = (torch.linalg.vector_norm(hw, dim=-1) - 1.0).abs().max()
    max_err = float(torch.maximum(err_f, err_w).item())
    return max_err, nan_cnt


@torch.no_grad()
def _eval_assoc_recall(
    eng: ScarFieldEngine,
    probe: AssociativeProbeCPU,
    dev: torch.device,
) -> Tuple[float, float]:
    eng.eval()
    accs: List[float] = []
    for bx_cpu, mask_cpu in ((probe.short_bx, probe.short_ans_mask), (probe.long_bx, probe.long_ans_mask)):
        bx = bx_cpu.to(dev)
        mask = mask_cpu.to(dev)
        scores = eng.forward_sequence(bx, adaptive_depth=True)["scores"][:, :-1, :]
        preds = scores.argmax(dim=-1)
        targets = bx[:, 1:]
        hits = ((preds == targets) & mask).float().sum()
        tot = mask.float().sum().clamp(min=1.0)
        accs.append(round(float((hits / tot).item()), 4))
    return accs[0], accs[1]


@torch.no_grad()
def _eval_epistemic_ooc(
    eng: ScarFieldEngine,
    probe: EpistemicProbeCPU,
    dev: torch.device,
) -> Tuple[float, float]:
    eng.eval()
    in_bx = probe.in_cone_bx.to(dev)
    ooc_bx = probe.ooc_bx.to(dev)
    out_in = eng.forward_sequence(in_bx, adaptive_depth=True)
    out_ooc = eng.forward_sequence(ooc_bx, adaptive_depth=True)
    in_cos = float(out_in["max_world_cosine"][:, -4:].mean().item())
    ooc_cos = float(out_ooc["max_world_cosine"][:, -4:].mean().item())
    gap = round(in_cos - ooc_cos, 6)

    abstains = 0
    for i in range(ooc_bx.shape[0]):
        dec = eng.head.decide(
            out_ooc["h_form"][i, -1],
            out_ooc["h_world"][i, -1],
            out_ooc["bus_ctx"][i, -1],
            require_world_support=True,
        )
        if dec.is_vacuum_abstain:
            abstains += 1
    abstain_rate = round(abstains / max(1, ooc_bx.shape[0]), 4)
    return gap, abstain_rate


def _slice_step_sample(
    sample: StepSampleCPU,
    eff_bsz: int,
    eff_seq_len: int,
    dev: torch.device,
    use_ooc: bool,
    use_p1: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[ContrastiveP1BatchMeta]]:
    bx_d = sample.bx[:eff_bsz, :eff_seq_len].to(dev)
    mx_d = sample.mx[:eff_bsz, : eff_seq_len - 1].to(dev)
    ooc_d = (
        sample.ooc_mask[:eff_bsz, :eff_seq_len].to(dev)
        if (use_ooc and sample.ooc_mask is not None)
        else None
    )
    if use_p1:
        pm = sample.p1_meta
        p1_d: Optional[ContrastiveP1BatchMeta] = ContrastiveP1BatchMeta(
            prompt_span_mask=pm.prompt_span_mask[:eff_bsz, :eff_seq_len].to(dev),
            trigger_indices=pm.trigger_indices[:eff_bsz].clamp(max=max(0, eff_seq_len - 1)).to(dev),
            concept_ids=pm.concept_ids[:eff_bsz].to(dev),
            lang_ids=pm.lang_ids[:eff_bsz].to(dev),
        )
    else:
        p1_d = None
    return bx_d, mx_d, ooc_d, p1_d


def _run_single_arm(
    spec: ArmSpec,
    workload: Dict[str, Any],
    dev: torch.device,
    mode: str,
    d_model: int,
    bsz: int,
    seq_len: int,
    n_steps: int,
    seed: int,
) -> Dict[str, Any]:
    assert not torch.is_grad_enabled()
    cfg = _make_base_config(d_model, spec.config_overrides)
    # Mac unified-memory Metal OOM guard for `MoS top_k=2` (`B7_mos_top2`)
    eff_bsz = min(bsz, 2) if (dev.type == "mps" and spec.mos_top_k is not None and spec.mos_top_k >= 2) else bsz
    eff_seq_len = min(seq_len, 96) if (dev.type == "mps" and spec.mos_top_k is not None and spec.mos_top_k >= 2) else seq_len
    eff_n_steps = min(n_steps, 8) if (dev.type == "mps" and spec.mos_top_k is not None and spec.mos_top_k >= 2) else n_steps
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    eng: Optional[ScarFieldEngine] = None
    trainer: Any = None
    probe_bx0: Optional[torch.Tensor] = None
    try:
        with _zero_gaussian_guard() as g_counts:
            torch.manual_seed(seed)
            eng = ScarFieldEngine(cfg).to(dev)

            if spec.mos_top_k is not None:
                bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=int(spec.mos_top_k)).to(dev)
                dom_names = ("prose", "reasoning", "code", "epistemic")
                dom_poles = build_harmonic_unit_frame(len(dom_names), cfg.d_world, phase_seed=9101, device=dev)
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

            if spec.use_spectral_init:
                # Keep spectral init active BEFORE zeroing scar_rank or crystallizing UVV
                initialize_tabula_rasa_v10_spectral_(
                    eng,
                    sample_byte_chunks=[f"{q}\n{a}".encode("utf-8") for _, q, a in workload["v10_pairs"]],
                )

            if spec.hook_no_ternary_scars or spec.hook_continuous_float:
                for mod in eng.modules():
                    if isinstance(mod, E8SphericalLinear):
                        mod.scar_rank = 0
                        if mod.gamma_scar is not None:
                            mod.gamma_scar.data.zero_()
                        if mod.a_scar is not None:
                            mod.a_scar.data.zero_()
                        if mod.b_scar is not None:
                            mod.b_scar.data.zero_()

            if spec.hook_no_symplectic_scars:
                for mod in eng.modules():
                    if isinstance(mod, HorizonCulledSymplecticGenerator):
                        mod.active_scar_slots = 0
                        mod.total_rank = mod.base_rank
                        mod.scar_strength.data.zero_()

            trainer = eng.create_harmonic_native_trainer(
                e8_lr=1.6e-2,
                pole_lr=2.0e-2,
                scalar_lr=5.0e-3,
                heal_every=spec.heal_every,
                vernier_bits=spec.vernier_bits,
                fast_scar_rank=spec.fast_scar_rank,
                batch_tiles=4,
                use_unified_voronoi_vernier=spec.use_uvv,
                forward_mode=spec.forward_mode,
            )

            # Enter arm-scoped hook context BEFORE calibration, T=0 checks, training, and eval
            with _arm_hooks_context(spec, eng, trainer) as (hooks_applied, post_step_cleanup):
                if spec.use_golden_cal and cfg.golden_k_lang > 0:
                    trainer.calibrate_golden_slice_nullspace_(workload["quads_cal"], k_lang=cfg.golden_k_lang)
                if spec.use_behrens_cal and cfg.biorth_slots > 0:
                    st0_cal: StepSampleCPU = workload["steps"][0]
                    trainer.calibrate_behrens_scharf_from_batch_(
                        st0_cal.bx[:eff_bsz, :eff_seq_len],
                        out_of_cone_mask=(
                            st0_cal.ooc_mask[:eff_bsz, :eff_seq_len] if st0_cal.ooc_mask is not None else None
                        ),
                        target_loss_mask=st0_cal.mx[:eff_bsz, : eff_seq_len - 1],
                        subspace_rank=4,
                    )
                else:
                    eng.bus.clear_behrens_scharf_oblique_()
                    eng.head.clear_world_jammer_basis_()

                zero_autograd_ok = bool(all(not p.requires_grad for p in eng.parameters()) and (not torch.is_grad_enabled()))
                probe_bx0 = workload["steps"][0].bx[:eff_bsz, :eff_seq_len].to(dev)
                max_norm_err_t0, nan_t0 = _measure_norm_and_nan(eng, probe_bx0)

                loss_curve: List[float] = []
                nan_inf_total = nan_t0
                steady_times: List[float] = []
                fallback_times: List[float] = []

                watch_ops: List[str] = []
                cpu_linalg_ops: List[str] = []
                d2h_copy_count = 0
                total_ops = 0

                # Training loop (`step 0..eff_n_steps-1`)
                for st_i, step_sample in enumerate(workload["steps"][:eff_n_steps]):
                    bx_d, mx_d, ooc_d, p1_d = _slice_step_sample(
                        step_sample, eff_bsz, eff_seq_len, dev, spec.use_ooc, spec.use_p1
                    )

                    # Profile WATCH_OPS on step 1 (after JIT warmup on step 0) or step 0 if eff_n_steps == 1
                    profile_this = (st_i == 1) or (eff_n_steps == 1 and st_i == 0)
                    if profile_this:
                        step_metrics_holder: List[Any] = []

                        def _profiled_step() -> None:
                            res_m = trainer.step_batch_(
                                bx_d,
                                target_loss_mask=mx_d,
                                out_of_cone_mask=ooc_d,
                                p1_meta=p1_d,
                                async_mode=True,
                            )
                            post_step_cleanup()
                            step_metrics_holder.append(res_m)

                        _dev_sync(dev)
                        t0_p = time.perf_counter()
                        watch_ops, cpu_linalg_ops, d2h_copy_count, total_ops = _profile_watch_ops(
                            dev,
                            _profiled_step,
                            use_dispatch_mode=True,
                        )
                        _dev_sync(dev)
                        dt_p = time.perf_counter() - t0_p
                        if eff_n_steps == 1:
                            fallback_times.append(dt_p)
                        m_res = step_metrics_holder[0]
                        lc = float(m_res["loss_cap"])
                        if not math.isfinite(lc):
                            nan_inf_total += 1
                        loss_curve.append(round(lc, 5))
                        del m_res, step_metrics_holder
                    else:
                        _dev_sync(dev)
                        t0 = time.perf_counter()
                        m_res = trainer.step_batch_(
                            bx_d,
                            target_loss_mask=mx_d,
                            out_of_cone_mask=ooc_d,
                            p1_meta=p1_d,
                            async_mode=True,
                        )
                        post_step_cleanup()
                        _dev_sync(dev)
                        dt_s = time.perf_counter() - t0
                        if st_i >= 2:
                            steady_times.append(dt_s)
                        else:
                            fallback_times.append(dt_s)
                        lc = float(m_res["loss_cap"])
                        if not math.isfinite(lc):
                            nan_inf_total += 1
                        loss_curve.append(round(lc, 5))
                        del m_res
                    del bx_d, mx_d, ooc_d, p1_d

                max_norm_err_end, nan_end = _measure_norm_and_nan(eng, probe_bx0)
                nan_inf_total += nan_end

                scache_o1 = _measure_scache_o1(eng, dev, mode)
                pt_bpb = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, device=dev)
                en_bpb = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, device=dev)
                assoc_short, assoc_long = _eval_assoc_recall(eng, workload["assoc_probe"], dev)
                ooc_gap, ooc_abstain = _eval_epistemic_ooc(eng, workload["ooc_probe"], dev)

                cur_mb, drv_mb = _mem_stats_mb(dev)
                all_inc_bpw = round(float(trainer.all_inclusive_physical_bpw()), 4)

        zero_gaussian_ok = bool(sum(g_counts.values()) == 0)
        eff_times = steady_times if steady_times else fallback_times
        s_steady = sum(eff_times) / max(1, len(eff_times))
        bytes_per_step = float(eff_bsz * eff_seq_len)

        return {
            "group": spec.group,
            "description": spec.description,
            "config_overrides": {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.config_overrides.items()},
            "hooks_applied": hooks_applied,
            "effective_shape": {"bsz": eff_bsz, "seq_len": eff_seq_len, "n_steps": eff_n_steps},
            "status": "ok",
            "learning": {
                "loss_cap_start": loss_curve[0],
                "loss_cap_end": loss_curve[-1],
                "loss_cap_delta": round(loss_curve[-1] - loss_curve[0], 5),
                "loss_cap_min": min(loss_curve),
                "loss_cap_curve": loss_curve,
                "heldout_pt_bpb": pt_bpb["bpb_strict_1e3"],
                "heldout_en_bpb": en_bpb["bpb_strict_1e3"],
                "assoc_recall_short_acc": assoc_short,
                "assoc_recall_long_acc": assoc_long,
                "ooc_max_w_cos_gap": ooc_gap,
                "ooc_abstain_rate_0x00": ooc_abstain,
            },
            "scache_o1": scache_o1,
            "numerical_integrity": {
                "zero_gaussian_verified": zero_gaussian_ok,
                "gaussian_calls": g_counts,
                "zero_autograd_verified": zero_autograd_ok,
                "max_norm_err_t0": float(f"{max_norm_err_t0:.3e}"),
                "max_norm_err_end": float(f"{max_norm_err_end:.3e}"),
                "nan_inf_count": int(nan_inf_total),
            },
            "performance_and_sync": {
                "s_per_step_steady": round(s_steady, 5),
                "ms_per_step_steady": round(s_steady * 1000.0, 3),
                "bytes_per_sec": round(bytes_per_step / max(1e-9, s_steady), 2),
                "all_inclusive_bpw": all_inc_bpw,
                "cur_peak_mb": cur_mb,
                "drv_or_max_peak_mb": drv_mb,
                "watch_ops": watch_ops,
                "cpu_native_linalg_ops": cpu_linalg_ops,
                "d2h_copy_count": d2h_copy_count,
                "total_dispatched_ops": total_ops,
            },
        }
    finally:
        if probe_bx0 is not None:
            del probe_bx0
        if trainer is not None:
            del trainer
        if eng is not None:
            del eng
        _cleanup(dev)


def _compute_deltas_and_synthesis(arms_out: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    a0 = arms_out.get("A0_full_v11_2")
    if a0 and a0.get("status") == "ok":
        a0_l = a0["learning"]
        a0_bpb_mean = 0.5 * (a0_l["heldout_pt_bpb"] + a0_l["heldout_en_bpb"])
        a0_s = max(1e-9, float(a0["performance_and_sync"]["s_per_step_steady"]))
        for arm_id, res in arms_out.items():
            if res.get("status") != "ok":
                continue
            lr = res["learning"]
            bpb_mean = 0.5 * (lr["heldout_pt_bpb"] + lr["heldout_en_bpb"])
            arm_s = max(1e-9, float(res["performance_and_sync"]["s_per_step_steady"]))
            res["delta_vs_A0"] = {
                "loss_cap_end_diff": round(lr["loss_cap_end"] - a0_l["loss_cap_end"], 5),
                "heldout_bpb_mean_diff": round(bpb_mean - a0_bpb_mean, 4),
                "assoc_recall_long_diff": round(lr["assoc_recall_long_acc"] - a0_l["assoc_recall_long_acc"], 4),
                "ooc_gap_diff": round(lr["ooc_max_w_cos_gap"] - a0_l["ooc_max_w_cos_gap"], 6),
                "speedup_vs_A0_x": round(a0_s / arm_s, 3),
            }

    ok_arms = [v for v in arms_out.values() if v.get("status") == "ok"]
    gate_checks = {
        "all_arms_zero_watch_ops": bool(
            ok_arms and all(len(v["performance_and_sync"]["watch_ops"]) == 0 for v in ok_arms)
        ),
        "all_arms_zero_d2h_in_hot_path": bool(
            ok_arms and all(v["performance_and_sync"]["d2h_copy_count"] == 0 for v in ok_arms)
        ),
        "all_arms_scache_delta_bytes_zero": bool(
            ok_arms and all(v["scache_o1"]["delta_bytes"] == 0 for v in ok_arms)
        ),
        "all_arms_zero_gaussian": bool(
            ok_arms and all(v["numerical_integrity"]["zero_gaussian_verified"] for v in ok_arms)
        ),
        "all_arms_zero_autograd": bool(
            ok_arms and all(v["numerical_integrity"]["zero_autograd_verified"] for v in ok_arms)
        ),
        "all_arms_zero_nan_inf": bool(
            ok_arms and all(v["numerical_integrity"]["nan_inf_count"] == 0 for v in ok_arms)
        ),
    }

    essential: List[str] = []
    replaceable: List[str] = []
    redundant: List[str] = []
    for arm_id, res in arms_out.items():
        if res.get("status") != "ok" or arm_id in ("A0_full_v11_2", "A1_minimal_baseline", "H1_lean_core_candidate"):
            continue
        d0 = res.get("delta_vs_A0", {})
        # When disabling a component worsens held-out BPB (> +0.02), loss_cap (> +0.02), or long recall (< -0.02), mark essential;
        # when disabling improves speed (>1.08x) with <= +0.01 BPB/loss degradation, mark replaceable/redundant.
        bpb_d = d0.get("heldout_bpb_mean_diff", 0.0)
        l_d = d0.get("loss_cap_end_diff", 0.0)
        rec_d = d0.get("assoc_recall_long_diff", 0.0)
        spd = d0.get("speedup_vs_A0_x", 1.0)
        if arm_id.startswith("B6_") or arm_id.startswith("B7_") or arm_id.startswith("B3_") or arm_id.startswith("D8_") or arm_id.startswith("E1_") or arm_id.startswith("F1_"):
            # Additive/alternate tier arms
            if bpb_d < -0.01 or l_d < -0.02:
                essential.append(arm_id)
            else:
                replaceable.append(arm_id)
        else:
            if bpb_d > 0.02 or l_d > 0.02 or rec_d < -0.02:
                essential.append(arm_id)
            elif spd >= 1.08 and bpb_d <= 0.01 and l_d <= 0.01:
                redundant.append(arm_id)
            else:
                replaceable.append(arm_id)

    return {
        "essential": essential,
        "replaceable": replaceable,
        "redundant": redundant,
        "gate_checks": gate_checks,
    }


def _save_atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible T=0 Ablation Harness for ScarField v11.2")
    parser.add_argument("--device", type=str, default="auto", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--out-json", type=str, default="artifacts/ablation_t0/ablation_report.json")
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arm IDs")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--bsz", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dev = _select_device(args.device)
    d_model = int(args.d_model)
    if d_model % 64 != 0:
        raise ValueError(f"--d-model must be divisible by 64, got {d_model}")

    if args.bsz > 0:
        bsz = int(args.bsz)
    else:
        bsz = 8 if (args.mode == "quick" and dev.type != "cpu") else 4
    if args.seq_len > 0:
        seq_len = int(args.seq_len)
    else:
        seq_len = 96 if (args.mode == "quick" and dev.type == "cpu") else 128
    if args.n_steps < 0:
        raise ValueError(f"--n-steps must be >= 1 (or 0 for mode default), got {args.n_steps}")
    if args.n_steps > 0:
        n_steps = int(args.n_steps)
    else:
        if args.mode == "quick":
            n_steps = 16 if dev.type == "cpu" else 20
        else:
            n_steps = 24

    all_arms = build_all_arms()
    if args.arms.strip():
        wanted = {x.strip() for x in args.arms.split(",") if x.strip()}
        selected = [a for a in all_arms if a.arm_id in wanted]
        if not selected:
            raise ValueError(f"No matching arms found in {sorted(wanted)}")
    elif args.mode == "quick":
        selected = [a for a in all_arms if a.quick]
    else:
        selected = all_arms

    out_path = Path(args.out_json)
    cuda_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else None
    cuda_sm = ".".join(map(str, torch.cuda.get_device_capability(dev))) if dev.type == "cuda" else None

    existing_arms: Dict[str, Dict[str, Any]] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for k, v in prev.get("arms", {}).items():
            if isinstance(v, dict) and v.get("status") == "ok":
                existing_arms[k] = v

    meta = {
        "script": "scripts/ablate_t0_components.py",
        "extends_benchmark_prototypes": "scripts/benchmark_scarfield_v11_2_prototypes.py (T4a/T4b)",
        "mode": args.mode,
        "device": dev.type,
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": cuda_name,
        "cuda_sm_capability": cuda_sm,
        "d_model": d_model,
        "bsz": bsz,
        "seq_len": seq_len,
        "n_steps": n_steps,
        "seed": int(args.seed),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "watch_ops_list": list(WATCH_OPS),
        "max_mps_driver_bytes_guardrail": MAX_DRIVER_BYTES,
    }

    print(
        f"[ablate_t0] device={dev} mode={args.mode} arms={len(selected)} "
        f"d_model={d_model} bsz={bsz} seq_len={seq_len} n_steps={n_steps}",
        flush=True,
    )
    workload = build_shared_workload(n_steps=n_steps, bsz=bsz, seq_len=seq_len, seed=int(args.seed))
    arms_out: Dict[str, Dict[str, Any]] = dict(existing_arms)

    with torch.no_grad():
        for idx, spec in enumerate(selected, start=1):
            if spec.arm_id in arms_out and args.resume:
                print(f"[{idx}/{len(selected)}] {spec.arm_id}: resumed from existing JSON", flush=True)
                continue
            t_arm0 = time.perf_counter()
            try:
                res = _run_single_arm(
                    spec=spec,
                    workload=workload,
                    dev=dev,
                    mode=args.mode,
                    d_model=d_model,
                    bsz=bsz,
                    seq_len=seq_len,
                    n_steps=n_steps,
                    seed=int(args.seed),
                )
                arms_out[spec.arm_id] = res
                lr = res["learning"]
                ps = res["performance_and_sync"]
                print(
                    f"[{idx}/{len(selected)}] {spec.arm_id}: ok "
                    f"loss={lr['loss_cap_start']:.4f}->{lr['loss_cap_end']:.4f} "
                    f"bpb=({lr['heldout_pt_bpb']:.3f},{lr['heldout_en_bpb']:.3f}) "
                    f"recL={lr['assoc_recall_long_acc']:.3f} oocGap={lr['ooc_max_w_cos_gap']:.4f} "
                    f"ms/step={ps['ms_per_step_steady']:.1f} drvMB={ps['drv_or_max_peak_mb']:.1f} "
                    f"watch={ps['watch_ops']} d2h={ps['d2h_copy_count']} ({time.perf_counter()-t_arm0:.1f}s)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                arms_out[spec.arm_id] = {
                    "group": spec.group,
                    "description": spec.description,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"[{idx}/{len(selected)}] {spec.arm_id}: FAILED {type(exc).__name__}: {exc}", flush=True)
            finally:
                _cleanup(dev)

            payload = {
                "meta": meta,
                "arms": arms_out,
                "synthesis": _compute_deltas_and_synthesis(arms_out),
            }
            _save_atomic_json(out_path, payload)

    final_payload = {
        "meta": meta,
        "arms": arms_out,
        "synthesis": _compute_deltas_and_synthesis(arms_out),
    }
    _save_atomic_json(out_path, final_payload)
    print(f"[ablate_t0] saved report to {out_path} gate_checks={final_payload['synthesis']['gate_checks']}", flush=True)


if __name__ == "__main__":
    main()

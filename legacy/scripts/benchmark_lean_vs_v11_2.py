#!/usr/bin/env python3
"""Reproducible `T = 0` Comparative Benchmark: `scar_lean` (8 stages) vs `ScarField v11.2` (60 stages).

Runs side-by-side on the exact identical deterministic `T = 0` active-learning workload from
`scripts/ablate_t0_components.py` across CPU, Apple Metal (`mps`), and NVIDIA CUDA (`cuda`):
  1. `v11_2` (`A0_full_v11_2`, 60 stages, 2 macro-cycles, 5-tier SCache, UVV(4,0))
  2. `h1_lean_core_candidate` (`H1_lean_core_candidate`, 60-stage legacy wiring with pruned organs)
  3. `scar_lean` (`LeanScarEngine` + `LeanScarTrainer`, 8 stages, `enable_proper_time_phase=False`)

All execution operates strictly under `@torch.no_grad()` (Zero-Autograd, Zero-Gaussian,
Zero-Sync GPU/MPS/CUDA, `O(1)` `SCache` with `scache_delta_bytes == 0`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
_DEFAULT_BENCH_CACHE_DIR = os.environ.get(
    "SCARFIELD_CACHE_DIR",
    "/content/scarfield_cache"
    if os.path.isdir("/content")
    else str(REPO_ROOT / "artifacts" / "lean_benchmark" / ".cache"),
)
os.environ.setdefault("SCARFIELD_WIKI_CACHE", f"{_DEFAULT_BENCH_CACHE_DIR}/wiki_cache.json")
os.environ.setdefault("SCARFIELD_PY_FUNC_CACHE", f"{_DEFAULT_BENCH_CACHE_DIR}/py_funcs_cache.json")

import torch

from scar_field import ScarFieldEngine  # noqa: E402
from scar_field.blind_natural_eval import (  # noqa: E402
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    compute_calibrated_open_bpb,
)
from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_  # noqa: E402
from scar_lean import (  # noqa: E402
    LeanScarConfig,
    LeanScarEngine,
    LeanScarTrainer,
    initialize_lean_spectral_,
    tsallis15_fy_and_probs,
)
from scar_lean.harmonic import safe_l2_norm_2e  # noqa: E402
from scripts.ablate_t0_components import (  # noqa: E402
    AssociativeProbeCPU,
    EpistemicProbeCPU,
    StepSampleCPU,
    WATCH_OPS,
    _arm_hooks_context,
    _eval_assoc_recall,
    _eval_epistemic_ooc,
    _make_base_config,
    _measure_norm_and_nan,
    _profile_watch_ops,
    _save_atomic_json,
    _slice_step_sample,
    _zero_gaussian_guard,
    build_all_arms,
    build_shared_workload,
)
from scripts.benchmark_m_bench_r3_r5_mps import (  # noqa: E402
    MAX_DRIVER_BYTES,
    _cleanup,
    _dev_sync,
    _mem_stats_mb,
    _select_device,
)


_SCACHE_T_SWEEP_FULL: Tuple[int, ...] = (32, 64, 128, 512, 2048)
_SCACHE_T_SWEEP_QUICK: Tuple[int, ...] = (32, 64, 128)


@torch.no_grad()
def _measure_scache_o1_sweep(
    eng: Any,
    dev: torch.device,
    is_lean: bool,
    mode: str = "full",
) -> Dict[str, Any]:
    """Measures `total_state_bytes` across T=(32..2048 in full, 32..128 in quick) verifying O(1) invariance."""
    t_sweep = _SCACHE_T_SWEEP_QUICK if mode == "quick" else _SCACHE_T_SWEEP_FULL
    by_t: Dict[str, int] = {}
    eng.eval()
    for t_len in t_sweep:
        row = torch.tensor(
            [[32 + ((i * 17 + 5) % 90) for i in range(t_len)]],
            dtype=torch.long,
            device=dev,
        )
        if is_lean:
            _, st_out, _ = eng.forward_sequence(row, state=None, adaptive_depth=True, cache_for_bwd=False)
            by_t[str(t_len)] = int(st_out.total_state_bytes)
            del st_out, row
        else:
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
def _eval_bpb_lean_strict_1e3(
    eng: LeanScarEngine,
    text: str,
    dev: torch.device,
) -> Dict[str, float]:
    """Computes `bpb_strict_1e3` for `LeanScarEngine` matching `compute_calibrated_open_bpb`."""
    eng.eval()
    raw = list(text.encode("utf-8"))
    x = torch.tensor([raw], dtype=torch.long, device=dev)
    scores, _, _ = eng.forward_sequence(x, state=None, adaptive_depth=True, cache_for_bwd=False)
    sc_pred = scores[0, :-1, :].float()
    targets = x[0, 1:]
    fy_loss_t, probs, _ = tsallis15_fy_and_probs(sc_pred, targets)
    fy_loss = float(fy_loss_t.mean())
    raw_cap_p = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    out_of_cap_miss = float((raw_cap_p <= 1e-12).float().mean())
    p_strict_1e3 = ((1.0 - 1e-3) * probs + (1e-3 / 256.0)).gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12)
    bpb_strict_1e3 = float((-torch.log2(p_strict_1e3)).mean())
    top1 = float((probs.argmax(dim=-1) == targets).float().mean())
    top5_idx = torch.topk(sc_pred, k=5, dim=-1).indices
    top5 = float((top5_idx == targets.unsqueeze(-1)).any(dim=-1).float().mean())
    return {
        "bpb_strict_1e3": round(bpb_strict_1e3, 4),
        "tsallis_fenchel_young_loss": round(fy_loss, 5),
        "out_of_cap_miss_rate": round(out_of_cap_miss, 4),
        "top1_byte_acc": round(top1, 4),
        "top5_byte_acc": round(top5, 4),
    }


@torch.no_grad()
def _eval_assoc_recall_lean(
    eng: LeanScarEngine,
    probe: AssociativeProbeCPU,
    dev: torch.device,
) -> Tuple[float, float]:
    eng.eval()
    accs: List[float] = []
    for bx_cpu, mask_cpu in ((probe.short_bx, probe.short_ans_mask), (probe.long_bx, probe.long_ans_mask)):
        bx = bx_cpu.to(dev)
        mask = mask_cpu.to(dev)
        scores, _, _ = eng.forward_sequence(bx, state=None, adaptive_depth=True, cache_for_bwd=False)
        preds = scores[:, :-1, :].argmax(dim=-1)
        targets = bx[:, 1:]
        hits = ((preds == targets) & mask).float().sum()
        tot = mask.float().sum().clamp(min=1.0)
        accs.append(round(float(hits / tot), 4))
    return accs[0], accs[1]


@torch.no_grad()
def _eval_epistemic_ooc_lean(
    eng: LeanScarEngine,
    probe: EpistemicProbeCPU,
    dev: torch.device,
) -> Tuple[float, float]:
    eng.eval()
    in_bx = probe.in_cone_bx.to(dev)
    ooc_bx = probe.ooc_bx.to(dev)
    _, _, aux_in = eng.forward_sequence(in_bx, state=None, adaptive_depth=True, cache_for_bwd=False)
    _, _, aux_ooc = eng.forward_sequence(ooc_bx, state=None, adaptive_depth=True, cache_for_bwd=False)
    in_cos = float(aux_in["max_w_cos"][:, -4:].float().mean())
    ooc_cos = float(aux_ooc["max_w_cos"][:, -4:].float().mean())
    gap = round(in_cos - ooc_cos, 6)

    d_eff = float(max(256, min(int(eng.cfg.d_model), int(eng.cfg.d_bus))))
    eff_vk = max(float(eng.cfg.vacuum_kappa), 4.25 / math.sqrt(d_eff)) if eng.cfg.vacuum_kappa > 0.0 else 0.0
    last_cos = aux_ooc["max_w_cos"][:, -1].float()
    abstains = int((last_cos <= eff_vk).sum())
    abstain_rate = round(abstains / max(1, int(ooc_bx.shape[0])), 4)
    return gap, abstain_rate


@torch.no_grad()
def _measure_norm_and_nan_lean(
    eng: LeanScarEngine,
    probe_bx: torch.Tensor,
) -> Tuple[float, int]:
    eng.eval()
    sc, _, aux = eng.forward_sequence(probe_bx, state=None, adaptive_depth=True, cache_for_bwd=False)
    health = eng.numerical_health_check(
        {
            "scores": sc,
            "h_form": aux["h_form"],
            "h_world": aux["h_world"],
            "bus_ctx": aux["bus_ctx"],
            "max_w_cos": aux["max_w_cos"],
        }
    )
    err_f = (safe_l2_norm_2e(aux["h_form"].float(), dim=-1) - 1.0).abs().amax()
    err_w = (safe_l2_norm_2e(aux["h_world"].float(), dim=-1) - 1.0).abs().amax()
    max_err = float(torch.maximum(health["max_norm_err"], torch.maximum(err_f, err_w)))
    nan_cnt = int(health["nan_inf_count"])
    return max_err, nan_cnt


def _lean_physical_bpw(eng: LeanScarEngine) -> float:
    from scar_lean.harmonic import LeanE8TernaryLinear

    total_bits = 0
    total_weights = 0
    seen_ids: set[int] = set()
    for mod in eng.modules():
        if isinstance(mod, LeanE8TernaryLinear):
            total_weights += int(mod.in_features * mod.out_features)
            total_bits += int(mod.codes_u8.numel() * 8)
            seen_ids.add(id(mod.codes_u8))
            seen_ids.add(id(mod.lut_e8))
            seen_ids.add(id(mod.signs))
            for p_name in ("tau_base", "a_scar", "b_scar", "gamma_scar"):
                p = getattr(mod, p_name, None)
                if isinstance(p, torch.Tensor):
                    seen_ids.add(id(p))
                    total_bits += int(p.numel() * p.element_size() * 8)
    for p in eng.parameters():
        if id(p) not in seen_ids:
            total_weights += int(p.numel())
            total_bits += int(p.numel() * p.element_size() * 8)
    return round(float(total_bits) / float(max(1, total_weights)), 4)


def _format_arm_payload(
    *,
    arm_id: str,
    stage_count: int,
    description: str,
    dev: torch.device,
    bsz: int,
    seq_len: int,
    n_steps: int,
    loss_curve: List[float],
    loss_ooc_end: float,
    pt_bpb: Dict[str, float],
    en_bpb: Dict[str, float],
    assoc_short: float,
    assoc_long: float,
    ooc_gap: float,
    ooc_abstain: float,
    scache_o1: Dict[str, Any],
    s_steady: float,
    watch_ops: List[str],
    cpu_linalg_ops: List[str],
    d2h_copy_count: int,
    total_ops: int,
    zero_gaussian_ok: bool,
    g_counts: Dict[str, int],
    zero_autograd_ok: bool,
    max_norm_err_t0: float,
    max_norm_err_end: float,
    nan_inf_total: int,
    cur_mb: float,
    drv_mb: float,
    all_inc_bpw: float,
    hooks_applied: Optional[List[str]] = None,
) -> Dict[str, Any]:
    bytes_per_step = float(bsz * seq_len)
    throughput = round(bytes_per_step / max(1e-9, s_steady), 2)
    bpb_mean = round(0.5 * (float(pt_bpb["bpb_strict_1e3"]) + float(en_bpb["bpb_strict_1e3"])), 4)
    drv_bytes = int(round(drv_mb * 1024.0 * 1024.0)) if dev.type in ("mps", "cuda") else 0
    max_norm_err = max(max_norm_err_t0, max_norm_err_end)
    return {
        "arm_id": arm_id,
        "description": description,
        "stage_count": int(stage_count),
        "hooks_applied": list(hooks_applied or []),
        "effective_shape": {"bsz": bsz, "seq_len": seq_len, "n_steps": n_steps},
        "loss_start": loss_curve[0],
        "loss_end": loss_curve[-1],
        "loss_delta": round(loss_curve[-1] - loss_curve[0], 5),
        "loss_min": min(loss_curve),
        "loss_curve": loss_curve,
        "loss_ooc_end": round(loss_ooc_end, 5),
        "heldout_pt_bpb": pt_bpb["bpb_strict_1e3"],
        "heldout_en_bpb": en_bpb["bpb_strict_1e3"],
        "heldout_bpb_mean": bpb_mean,
        "bpb": bpb_mean,
        "assoc_recall_short_acc": assoc_short,
        "assoc_recall_long_acc": assoc_long,
        "ooc_max_w_cos_gap": ooc_gap,
        "ooc_gap": ooc_gap,
        "ooc_abstain_rate_0x00": ooc_abstain,
        "scache_bytes": scache_o1["bytes_by_T"],
        "scache_bytes_by_t": scache_o1["bytes_by_T"],
        "scache_delta_bytes": int(scache_o1["delta_bytes"]),
        "s_per_step_steady": round(s_steady, 5),
        "ms_per_step_steady": round(s_steady * 1000.0, 3),
        "throughput_tok_s": throughput,
        "bytes_per_sec": throughput,
        "all_inclusive_bpw": all_inc_bpw,
        "watch_ops": watch_ops,
        "cpu_native_linalg_ops": cpu_linalg_ops,
        "d2h_copy_count": int(d2h_copy_count),
        "total_dispatched_ops": int(total_ops),
        "zero_gaussian_verified": bool(zero_gaussian_ok),
        "gaussian_calls": g_counts,
        "zero_autograd_verified": bool(zero_autograd_ok),
        "max_norm_err": float(f"{max_norm_err:.3e}"),
        "max_norm_err_t0": float(f"{max_norm_err_t0:.3e}"),
        "max_norm_err_end": float(f"{max_norm_err_end:.3e}"),
        "nan_inf_count": int(nan_inf_total),
        "cur_peak_mb": cur_mb,
        "drv_or_max_peak_mb": drv_mb,
        "driver_allocated_bytes": drv_bytes,
    }


def _run_v11_reference_arm(
    arm_id: str,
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
    arm_map = {a.arm_id: a for a in build_all_arms()}
    spec = arm_map[arm_id]
    cfg = _make_base_config(d_model, spec.config_overrides)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    eng: Optional[ScarFieldEngine] = None
    trainer: Any = None
    probe_bx0: Optional[torch.Tensor] = None
    try:
        with _zero_gaussian_guard() as g_counts:
            torch.manual_seed(seed)
            eng = ScarFieldEngine(cfg).to(dev)
            for p in eng.parameters():
                p.requires_grad_(False)

            if spec.use_spectral_init:
                initialize_tabula_rasa_v10_spectral_(
                    eng,
                    sample_byte_chunks=[f"{q}\n{a}".encode("utf-8") for _, q, a in workload["v10_pairs"]],
                )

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

            with _arm_hooks_context(spec, eng, trainer) as (hooks_applied, post_step_cleanup):
                if mode == "full" and spec.use_golden_cal and cfg.golden_k_lang > 0:
                    trainer.calibrate_golden_slice_nullspace_(workload["quads_cal"], k_lang=cfg.golden_k_lang)
                if mode == "full" and spec.use_behrens_cal and cfg.biorth_slots > 0:
                    st0_cal: StepSampleCPU = workload["steps"][0]
                    trainer.calibrate_behrens_scharf_from_batch_(
                        st0_cal.bx[:bsz, :seq_len],
                        out_of_cone_mask=(st0_cal.ooc_mask[:bsz, :seq_len] if st0_cal.ooc_mask is not None else None),
                        target_loss_mask=st0_cal.mx[:bsz, : seq_len - 1],
                        subspace_rank=4,
                    )
                else:
                    eng.bus.clear_behrens_scharf_oblique_()
                    eng.head.clear_world_jammer_basis_()

                zero_autograd_ok = bool(
                    all(not p.requires_grad for p in eng.parameters()) and (not torch.is_grad_enabled())
                )
                probe_bx0 = workload["steps"][0].bx[:bsz, :seq_len].to(dev)
                max_norm_err_t0, nan_t0 = _measure_norm_and_nan(eng, probe_bx0)

                loss_curve: List[float] = []
                loss_ooc_end = 0.0
                nan_inf_total = nan_t0
                steady_times: List[float] = []
                fallback_times: List[float] = []
                watch_ops: List[str] = []
                cpu_linalg_ops: List[str] = []
                d2h_copy_count = 0
                total_ops = 0

                for st_i, step_sample in enumerate(workload["steps"][:n_steps]):
                    bx_d, mx_d, ooc_d, p1_d = _slice_step_sample(
                        step_sample, bsz, seq_len, dev, spec.use_ooc, spec.use_p1
                    )
                    profile_this = (st_i == 1) or (n_steps == 1 and st_i == 0)
                    if profile_this:
                        holder: List[Any] = []

                        def _profiled_step() -> None:
                            res_m = trainer.step_batch_(
                                bx_d,
                                target_loss_mask=mx_d,
                                out_of_cone_mask=ooc_d,
                                p1_meta=p1_d,
                                async_mode=True,
                            )
                            post_step_cleanup()
                            holder.append(res_m)

                        _dev_sync(dev)
                        t0_p = time.perf_counter()
                        watch_ops, cpu_linalg_ops, d2h_copy_count, total_ops = _profile_watch_ops(
                            dev, _profiled_step, use_dispatch_mode=True
                        )
                        _dev_sync(dev)
                        dt_p = time.perf_counter() - t0_p
                        if n_steps == 1:
                            fallback_times.append(dt_p)
                        m_res = holder[0]
                        lc = float(m_res["loss_cap"])
                        loss_ooc_end = float(m_res.get("loss_vac", 0.0))
                        if not math.isfinite(lc):
                            nan_inf_total += 1
                        loss_curve.append(round(lc, 5))
                        del m_res, holder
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
                        loss_ooc_end = float(m_res.get("loss_vac", 0.0))
                        if not math.isfinite(lc):
                            nan_inf_total += 1
                        loss_curve.append(round(lc, 5))
                        del m_res
                    del bx_d, mx_d, ooc_d, p1_d

                max_norm_err_end, nan_end = _measure_norm_and_nan(eng, probe_bx0)
                nan_inf_total += nan_end

                scache_o1 = _measure_scache_o1_sweep(eng, dev, is_lean=False, mode=mode)
                pt_txt = HELDOUT_OPEN_PROSE_PT if mode == "full" else HELDOUT_OPEN_PROSE_PT[:160]
                en_txt = HELDOUT_OPEN_PROSE_EN if mode == "full" else HELDOUT_OPEN_PROSE_EN[:160]
                pt_bpb = compute_calibrated_open_bpb(eng, pt_txt, device=dev)
                en_bpb = compute_calibrated_open_bpb(eng, en_txt, device=dev)
                assoc_short, assoc_long = _eval_assoc_recall(eng, workload["assoc_probe"], dev)
                ooc_gap, ooc_abstain = _eval_epistemic_ooc(eng, workload["ooc_probe"], dev)
                cur_mb, drv_mb = _mem_stats_mb(dev)
                all_inc_bpw = round(float(trainer.all_inclusive_physical_bpw()), 4)

        zero_gaussian_ok = bool(sum(g_counts.values()) == 0)
        eff_times = steady_times if steady_times else fallback_times
        s_steady = sum(eff_times) / max(1, len(eff_times))
        return _format_arm_payload(
            arm_id=arm_id,
            stage_count=60,
            description=spec.description,
            dev=dev,
            bsz=bsz,
            seq_len=seq_len,
            n_steps=n_steps,
            loss_curve=loss_curve,
            loss_ooc_end=loss_ooc_end,
            pt_bpb=pt_bpb,
            en_bpb=en_bpb,
            assoc_short=assoc_short,
            assoc_long=assoc_long,
            ooc_gap=ooc_gap,
            ooc_abstain=ooc_abstain,
            scache_o1=scache_o1,
            s_steady=s_steady,
            watch_ops=watch_ops,
            cpu_linalg_ops=cpu_linalg_ops,
            d2h_copy_count=d2h_copy_count,
            total_ops=total_ops,
            zero_gaussian_ok=zero_gaussian_ok,
            g_counts=g_counts,
            zero_autograd_ok=zero_autograd_ok,
            max_norm_err_t0=max_norm_err_t0,
            max_norm_err_end=max_norm_err_end,
            nan_inf_total=nan_inf_total,
            cur_mb=cur_mb,
            drv_mb=drv_mb,
            all_inc_bpw=all_inc_bpw,
            hooks_applied=hooks_applied,
        )
    finally:
        if probe_bx0 is not None:
            del probe_bx0
        if trainer is not None:
            del trainer
        if eng is not None:
            del eng
        _cleanup(dev)


def _run_lean_arm(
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
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    n_heads = 4 if d_model <= 64 else 8
    cfg = LeanScarConfig(
        d_model=d_model,
        d_bus=d_model,
        d_key=d_model,
        num_heads=n_heads,
        num_cycles=1,
        scar_rank=8,
        num_experts=4,
        top_k_experts=1,
        wy_chunk_size=16,
        enable_proper_time_phase=False,
    )

    eng: Optional[LeanScarEngine] = None
    trainer: Optional[LeanScarTrainer] = None
    probe_bx0: Optional[torch.Tensor] = None
    try:
        with _zero_gaussian_guard() as g_counts:
            torch.manual_seed(seed)
            eng = LeanScarEngine(cfg, device=dev)
            eng.assert_zero_legacy_modules()
            initialize_lean_spectral_(
                eng,
                sample_byte_chunks=[f"{q}\n{a}".encode("utf-8") for _, q, a in workload["v10_pairs"]],
            )
            trainer = LeanScarTrainer(eng)

            zero_autograd_ok = bool(
                all(not p.requires_grad for p in eng.parameters()) and (not torch.is_grad_enabled())
            )
            probe_bx0 = workload["steps"][0].bx[:bsz, :seq_len].to(dev)
            max_norm_err_t0, nan_t0 = _measure_norm_and_nan_lean(eng, probe_bx0)

            loss_curve: List[float] = []
            loss_ooc_end = 0.0
            nan_inf_total = nan_t0
            steady_times: List[float] = []
            fallback_times: List[float] = []
            watch_ops: List[str] = []
            cpu_linalg_ops: List[str] = []
            d2h_copy_count = 0
            total_ops = 0

            for st_i, step_sample in enumerate(workload["steps"][:n_steps]):
                bx_d, mx_d, ooc_d, _ = _slice_step_sample(
                    step_sample, bsz, seq_len, dev, use_ooc=True, use_p1=False
                )
                profile_this = (st_i == 1) or (n_steps == 1 and st_i == 0)
                if profile_this:
                    holder: List[Dict[str, torch.Tensor]] = []

                    def _profiled_step() -> None:
                        res_m = trainer.step_batch_(
                            bx_d,
                            target_loss_mask=mx_d,
                            out_of_cone_mask=ooc_d,
                        )
                        holder.append(res_m)

                    _dev_sync(dev)
                    t0_p = time.perf_counter()
                    watch_ops, cpu_linalg_ops, d2h_copy_count, total_ops = _profile_watch_ops(
                        dev, _profiled_step, use_dispatch_mode=True
                    )
                    _dev_sync(dev)
                    dt_p = time.perf_counter() - t0_p
                    if n_steps == 1:
                        fallback_times.append(dt_p)
                    m_res = holder[0]
                    lc = float(m_res["loss_cap"])
                    loss_ooc_end = float(m_res["loss_ooc"])
                    nan_step = int(m_res["nan_inf_count"])
                    if (not math.isfinite(lc)) or nan_step > 0:
                        nan_inf_total += max(1, nan_step)
                    loss_curve.append(round(lc, 5))
                    del m_res, holder
                else:
                    _dev_sync(dev)
                    t0 = time.perf_counter()
                    m_res = trainer.step_batch_(
                        bx_d,
                        target_loss_mask=mx_d,
                        out_of_cone_mask=ooc_d,
                    )
                    _dev_sync(dev)
                    dt_s = time.perf_counter() - t0
                    if st_i >= 2:
                        steady_times.append(dt_s)
                    else:
                        fallback_times.append(dt_s)
                    lc = float(m_res["loss_cap"])
                    loss_ooc_end = float(m_res["loss_ooc"])
                    nan_step = int(m_res["nan_inf_count"])
                    if (not math.isfinite(lc)) or nan_step > 0:
                        nan_inf_total += max(1, nan_step)
                    loss_curve.append(round(lc, 5))
                    del m_res
                del bx_d, mx_d, ooc_d

            max_norm_err_end, nan_end = _measure_norm_and_nan_lean(eng, probe_bx0)
            nan_inf_total += nan_end

            scache_o1 = _measure_scache_o1_sweep(eng, dev, is_lean=True, mode=mode)
            pt_txt = HELDOUT_OPEN_PROSE_PT if mode == "full" else HELDOUT_OPEN_PROSE_PT[:160]
            en_txt = HELDOUT_OPEN_PROSE_EN if mode == "full" else HELDOUT_OPEN_PROSE_EN[:160]
            pt_bpb = _eval_bpb_lean_strict_1e3(eng, pt_txt, dev)
            en_bpb = _eval_bpb_lean_strict_1e3(eng, en_txt, dev)
            assoc_short, assoc_long = _eval_assoc_recall_lean(eng, workload["assoc_probe"], dev)
            ooc_gap, ooc_abstain = _eval_epistemic_ooc_lean(eng, workload["ooc_probe"], dev)
            cur_mb, drv_mb = _mem_stats_mb(dev)
            all_inc_bpw = _lean_physical_bpw(eng)

        zero_gaussian_ok = bool(sum(g_counts.values()) == 0)
        eff_times = steady_times if steady_times else fallback_times
        s_steady = sum(eff_times) / max(1, len(eff_times))
        return _format_arm_payload(
            arm_id="scar_lean",
            stage_count=8,
            description=(
                "Lean 8-stage parallel prototype (E8 + C^1 ternary, O(1) Chunkwise WY SCache, "
                "enable_proper_time_phase=False, conditional Top-K MoS inside Cayley-Woodbury, Tsallis-1.5 + 0x00)"
            ),
            dev=dev,
            bsz=bsz,
            seq_len=seq_len,
            n_steps=n_steps,
            loss_curve=loss_curve,
            loss_ooc_end=loss_ooc_end,
            pt_bpb=pt_bpb,
            en_bpb=en_bpb,
            assoc_short=assoc_short,
            assoc_long=assoc_long,
            ooc_gap=ooc_gap,
            ooc_abstain=ooc_abstain,
            scache_o1=scache_o1,
            s_steady=s_steady,
            watch_ops=watch_ops,
            cpu_linalg_ops=cpu_linalg_ops,
            d2h_copy_count=d2h_copy_count,
            total_ops=total_ops,
            zero_gaussian_ok=zero_gaussian_ok,
            g_counts=g_counts,
            zero_autograd_ok=zero_autograd_ok,
            max_norm_err_t0=max_norm_err_t0,
            max_norm_err_end=max_norm_err_end,
            nan_inf_total=nan_inf_total,
            cur_mb=cur_mb,
            drv_mb=drv_mb,
            all_inc_bpw=all_inc_bpw,
            hooks_applied=["enable_proper_time_phase=False", "conditional_mos_cayley_1x_inv"],
        )
    finally:
        if probe_bx0 is not None:
            del probe_bx0
        if trainer is not None:
            del trainer
        if eng is not None:
            del eng
        _cleanup(dev)


def _compute_comparison(
    v11_2: Dict[str, Any],
    h1: Optional[Dict[str, Any]],
    lean: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, bool]]:
    v_s = max(1e-9, float(v11_2["s_per_step_steady"]))
    h_s = max(1e-9, float(h1["s_per_step_steady"])) if h1 is not None else v_s
    l_s = max(1e-9, float(lean["s_per_step_steady"]))
    t_ref_key = sorted(v11_2["scache_bytes"].keys(), key=int)[-1]

    comparison: Dict[str, Any] = {
        "stage_reduction": f"{v11_2['stage_count']} -> {lean['stage_count']}",
        "stage_reduction_ratio_x": round(float(v11_2["stage_count"]) / float(lean["stage_count"]), 2),
        "speedup_lean_vs_v11_2_x": round(v_s / l_s, 3),
        "ops_reduction_lean_vs_v11_2_x": round(
            float(v11_2["total_dispatched_ops"]) / float(max(1, lean["total_dispatched_ops"])), 3
        ),
        "scache_bytes_v11_2": int(v11_2["scache_bytes"][t_ref_key]),
        "scache_bytes_lean": int(lean["scache_bytes"][t_ref_key]),
        "scache_ratio_v11_2_over_lean_x": round(
            float(v11_2["scache_bytes"][t_ref_key]) / float(max(1, lean["scache_bytes"][t_ref_key])), 3
        ),
        "loss_end_diff_lean_minus_v11_2": round(float(lean["loss_end"]) - float(v11_2["loss_end"]), 5),
        "bpb_mean_diff_lean_minus_v11_2": round(
            float(lean["heldout_bpb_mean"]) - float(v11_2["heldout_bpb_mean"]), 4
        ),
        "assoc_recall_short_diff_lean_minus_v11_2": round(
            float(lean["assoc_recall_short_acc"]) - float(v11_2["assoc_recall_short_acc"]), 4
        ),
        "assoc_recall_long_diff_lean_minus_v11_2": round(
            float(lean["assoc_recall_long_acc"]) - float(v11_2["assoc_recall_long_acc"]), 4
        ),
        "ooc_gap_diff_lean_minus_v11_2": round(
            float(lean["ooc_max_w_cos_gap"]) - float(v11_2["ooc_max_w_cos_gap"]), 6
        ),
    }
    if h1 is not None:
        comparison["speedup_lean_vs_h1_x"] = round(h_s / l_s, 3)
        comparison["scache_bytes_h1"] = int(h1["scache_bytes"][t_ref_key])

    arms = tuple(a for a in (v11_2, h1, lean) if a is not None)
    gate_checks = {
        "all_arms_learning_descended": all(float(a["loss_end"]) < float(a["loss_start"]) for a in arms),
        "all_arms_scache_delta_bytes_zero": all(int(a["scache_delta_bytes"]) == 0 for a in arms),
        "all_arms_zero_watch_ops": all(len(a["watch_ops"]) == 0 for a in arms),
        "all_arms_zero_d2h_copy": all(int(a["d2h_copy_count"]) == 0 for a in arms),
        "all_arms_zero_gaussian": all(bool(a["zero_gaussian_verified"]) for a in arms),
        "all_arms_zero_autograd": all(bool(a["zero_autograd_verified"]) for a in arms),
        "all_arms_zero_nan_inf": all(int(a["nan_inf_count"]) == 0 for a in arms),
        "lean_fewer_stages_than_v11_2": int(lean["stage_count"]) < int(v11_2["stage_count"]),
    }
    return comparison, gate_checks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible T=0 Comparative Benchmark: scar_lean (8 stages) vs ScarField v11.2 (60 stages)"
    )
    parser.add_argument("--device", type=str, default="auto", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--out-json", type=str, default="artifacts/lean_benchmark/comparison_report.json")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--bsz", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    dev = _select_device(args.device)
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    d_model = int(args.d_model)
    if d_model < 64 or d_model % 64 != 0:
        raise ValueError(f"--d-model must be >= 64 and divisible by 64, got {d_model}")

    bsz = int(args.bsz) if args.bsz > 0 else (2 if args.mode == "quick" else 4)
    seq_len = int(args.seq_len) if args.seq_len > 0 else (48 if args.mode == "quick" else 128)
    if args.n_steps < 0:
        raise ValueError(f"--n-steps must be >= 1 (or 0 for mode default), got {args.n_steps}")
    if args.n_steps > 0:
        n_steps = int(args.n_steps)
    else:
        n_steps = 3 if args.mode == "quick" else 24

    cuda_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else None
    cuda_sm = ".".join(map(str, torch.cuda.get_device_capability(dev))) if dev.type == "cuda" else None

    print(
        f"[benchmark_lean_vs_v11_2] device={dev} mode={args.mode} "
        f"d_model={d_model} bsz={bsz} seq_len={seq_len} n_steps={n_steps}",
        flush=True,
    )

    with torch.no_grad():
        workload = build_shared_workload(n_steps=n_steps, bsz=bsz, seq_len=seq_len, seed=int(args.seed))
        res_v11_2 = _run_v11_reference_arm(
            "A0_full_v11_2", workload, dev, args.mode, d_model, bsz, seq_len, n_steps, int(args.seed)
        )
        print(
            f"  [v11_2] loss={res_v11_2['loss_start']:.4f}->{res_v11_2['loss_end']:.4f} "
            f"bpb={res_v11_2['heldout_bpb_mean']:.4f} recL={res_v11_2['assoc_recall_long_acc']:.4f} "
            f"ms/st={res_v11_2['ms_per_step_steady']:.2f} watch={res_v11_2['watch_ops']}",
            flush=True,
        )
        res_h1: Optional[Dict[str, Any]] = None
        if args.mode == "full":
            res_h1 = _run_v11_reference_arm(
                "H1_lean_core_candidate", workload, dev, args.mode, d_model, bsz, seq_len, n_steps, int(args.seed)
            )
            print(
                f"  [h1_lean_core_candidate] loss={res_h1['loss_start']:.4f}->{res_h1['loss_end']:.4f} "
                f"bpb={res_h1['heldout_bpb_mean']:.4f} recL={res_h1['assoc_recall_long_acc']:.4f} "
                f"ms/st={res_h1['ms_per_step_steady']:.2f} watch={res_h1['watch_ops']}",
                flush=True,
            )
        res_lean = _run_lean_arm(
            workload, dev, args.mode, d_model, bsz, seq_len, n_steps, int(args.seed)
        )
        print(
            f"  [scar_lean] loss={res_lean['loss_start']:.4f}->{res_lean['loss_end']:.4f} "
            f"bpb={res_lean['heldout_bpb_mean']:.4f} recL={res_lean['assoc_recall_long_acc']:.4f} "
            f"ms/st={res_lean['ms_per_step_steady']:.2f} watch={res_lean['watch_ops']}",
            flush=True,
        )

    comparison, gate_checks = _compute_comparison(res_v11_2, res_h1, res_lean)
    payload: Dict[str, Any] = {
        "meta": {
            "script": "scripts/benchmark_lean_vs_v11_2.py",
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
        },
        "lean_stage_count": int(res_lean["stage_count"]),
        "baseline_stage_count": int(res_v11_2["stage_count"]),
        "v11_2": res_v11_2,
        "scar_lean": res_lean,
        "comparison": comparison,
        "gate_checks": gate_checks,
    }
    if res_h1 is not None:
        payload["h1_lean_core_candidate"] = res_h1
    out_path = Path(args.out_json)
    _save_atomic_json(out_path, payload)
    print(f"[benchmark_lean_vs_v11_2] Saved {out_path} | gate_checks={gate_checks}", flush=True)


if __name__ == "__main__":
    main()

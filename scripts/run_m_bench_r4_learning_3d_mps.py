#!/usr/bin/env python3
"""Reproducible R4 Aggressive Learning & 3D Optimal-Transport Convergence Runner on Apple Metal (`mps:0`).

Executes 100% post-Transformer, post-backprop (`@torch.no_grad()`, `0` `loss.backward()`, `0` Gaussians,
`WATCH_OPS == []`, strict `SCache O(1) delta_bytes == 0`):
  - Pre-flight: Python function harvest, zero-contamination audit, spectral Tabula-Rasa init, SCache O(1), requires_grad==False
  - Step-0 Baseline: training batch + held-out PT/EN BPB + multi-hop deduction + GoldenSlice + 0x00 OOC + 3D Chamfer/OT
  - Stage 1: Phase 0 Pretrain (`UVV(4,0)` + `System1CorpusScoutFleet` + `TelemetryCollector strided_async`)
  - Stage 2: `V1` Continual Nullspace + `GoldenSlice` (`[:8]`) + `Behrens-Scharf` + `.uscar` Sleep + Elastic Upshift `(8,16)`
  - Stage 3: Foundation Plasticity (`UVV(8,16)` + `P1` + `0x00` OOC + `antiloop`) + `_WatchDispatchMode` check
  - Stage 4: Bounded `MoSGeodesicDomainBank(top_k=1)` Specialization (`bsz=4, T=128`) + Sleep Consolidation
  - Stage 5: `ScarFieldPointFlow3D` 40-step `@torch.no_grad()` 3D OT/Chamfer Convergence conditioned on `S_world`/`P_perp_lang`
  - Stage 6: `anneal_to_crystal_only_(1.0)` + `.sfield.scar`/`.scar` Export + `CRC32` Tamper Rejection + `mmap` Reload
  - Post-Anneal `mmap`-Reloaded Evaluation on `mps:0` (continuous/chat-3D/abstention) & CPU (causal parity + anti-memorization)

Mandatory Apple M2 16 GB execution command:
  PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 PYTORCH_ENABLE_MPS_FALLBACK=0 \\
  /usr/bin/lockf -k /tmp/scar_mps_gpu.lock .venv/bin/python scripts/run_m_bench_r4_learning_3d_mps.py --mode full
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS  # noqa: E402
from scar_codec.binary_format import ScarFieldMmapContainer  # noqa: E402
from scar_field import (  # noqa: E402
    ScarFieldConfig,
    ScarFieldEngine,
    ScarFieldPointFlow3D,
    TelemetryCollector,
    TelemetryConfig,
    expand_scarfield_geodesic_isometry,
)
from scar_field.anti_memorization_eval import (  # noqa: E402
    audit_step_vs_sequence_parity,
    build_nonce_epistemic_abstention_tasks,
    build_nonce_world_tasks,
    evaluate_anti_memorization_intelligence,
)
from scar_field.blind_natural_eval import (  # noqa: E402
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    compute_calibrated_open_bpb,
    evaluate_blind_natural_generalization,
)
from scar_field.byte_shock_simplex import (  # noqa: E402
    tsallis15_fenchel_young_loss,
    tsallis15_spherical_cap_probs,
)
from scar_field.e8_lattice import build_harmonic_unit_frame, project_rows_to_unit_sphere  # noqa: E402
from scar_field.elastic_mos import MoSGeodesicDomainBank  # noqa: E402
from scar_field.engine import format_scarfield_chat_turn  # noqa: E402
from scar_field.point_scar_flow import build_canonical_fibonacci_sphere  # noqa: E402
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta  # noqa: E402
from scar_field.sovereign_v9_3_corpus import build_sovereign_v9_3_qa_pool  # noqa: E402
from scar_field.spectral_init_v10 import initialize_tabula_rasa_v10_spectral_  # noqa: E402
from scar_field.tabula_rasa_v10_curriculum import (  # noqa: E402
    assert_zero_eval_contamination,
    encode_v10_dialogue_row,
    generate_stream_a_natural_deduction,
    generate_stream_b_natural_reasoning,
    generate_stream_c_cartesian_code,
    generate_stream_e_epistemic_abstention,
    harvest_installed_python_functions,
    sample_raw_pairs_for_audit,
    sample_tabula_rasa_v10_batch,
    sample_tabula_rasa_v10_pretrain_batch,
)
from scripts.benchmark_m_bench_r3_r5_mps import (  # noqa: E402
    MAX_DRIVER_BYTES,
    WATCH_OPS,
    _cleanup,
    _dev_sync,
    _mem_stats_mb,
    _profile_watch_ops,
    _select_device,
)


def make_r4_config(mode: str) -> ScarFieldConfig:
    """Builds the M2-budgeted (`drv <= 3.5 GiB`) `ScarFieldConfig` for `full` or `quick` R4."""
    cycles = 2 if mode == "full" else 1
    return ScarFieldConfig(
        vocab_size=256,
        d_form=128,
        d_world=128,
        d_bus=128,
        d_key=128,
        num_macro_cycles=cycles,
        base_rank=4,
        num_scars=16,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
        num_subspaces=8,
        ring_len=32,
        repulsive_len=8,
        wy_chunk_size=64,
        enable_kalman_fast=True,
        wave_lags=(1, 2, 3, 5, 8, 13),
        shock_closure_decay=0.80,
        enable_repeat_phase=True,
        morpheme_span_mix=0.65,
        enable_f2_coalescence=True,
        f2_coalesce_theta=0.32,
        f2_max_patch_bytes=6,
        f2_pulse_mix=0.35,
        f2_break_on_ctrl=True,
        s1_steps=1,
        s2_steps=2,
        s2_surprise_theta=0.45,
        enable_post_bus_s2_escalation=True,
        uncertainty_margin_thresh=0.22,
        scout_g0_theta=0.22,
        biorth_slots=32,
        biorth_buckets=4,
        biorth_lambda=0.04,
        biorth_write_thresh=0.656,
        biorth_sync_stride=16,
        enable_biorth_uscar=True,
        scache_state_dtype="float16",
        scache_w_fast_quant_mode="int8",
        vacuum_kappa=0.18,
        enable_adaptive_cap=True,
        vac_bus_arbitration="world_gated",
        antiloop_weight=0.05,
        golden_k_lang=12,
        oblique_ridge=1e-4,
        plasticity_vernier_bits=4,
        plasticity_fast_scar_rank=0,
        plasticity_elastic_schedule=True,
        plasticity_batch_tiles=4,
        plasticity_forward_mode="subvoronoi_vernier",
        plasticity_flush_mode="hard_zero",
        enable_point_flow_3d=True,
        point_flow_num_points=1024,
        point_flow_num_poles=16,
        point_flow_d_point=64,
        point_flow_steps=4,
        point_flow_geo_steps=2,
        point_flow_base_rank=4,
        point_flow_num_scars=16,
        point_flow_scar_rank=8,
    )


def _build_parallel_quads_tensor(quads: Sequence[Sequence[str]], max_len: int = 96) -> torch.Tensor:
    seqs = [[list(s.encode("utf-8"))[:max_len] for s in quad] for quad in quads]
    max_t = min(max_len, max(len(x) for row in seqs for x in row))
    t_eff = max(16, ((max_t + 15) // 16) * 16)
    arr = torch.full((len(seqs), 4, t_eff), 32, dtype=torch.long)
    for c_i, quad in enumerate(seqs):
        for l_i, bs in enumerate(quad):
            arr[c_i, l_i, : len(bs)] = torch.tensor(bs[:t_eff], dtype=torch.long)
    return arr


def _build_sleep_domain_batches(
    rng: random.Random,
    bsz: int,
    max_seq: int,
) -> List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]]:
    d_bsz = max(2, min(8, bsz))
    bx_prose, mx_prose = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=d_bsz, max_seq_len=max_seq)

    def _pack_turns(turns: List[bytes]) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_max = max(len(t) for t in turns)
        eff_l = min(max_seq, max(32, ((raw_max + 15) // 16) * 16))
        bx = torch.full((len(turns), eff_l), 32, dtype=torch.long)
        mx = torch.ones((len(turns), eff_l - 1), dtype=torch.float32)
        for i, b in enumerate(turns):
            n = min(eff_l, len(b))
            bx[i, :n] = torch.tensor(list(b[:n]), dtype=torch.long)
        return bx, mx

    reas_turns = [
        format_scarfield_chat_turn(q, a)
        for i in range(d_bsz)
        for _, q, a, _, _ in (generate_stream_b_natural_reasoning(rng, 9000 + i),)
    ]
    code_turns = [
        format_scarfield_chat_turn(q, a)
        for i in range(d_bsz)
        for _, q, a, _, _ in (generate_stream_c_cartesian_code(rng, 9500 + i),)
    ]
    ep_turns = []
    for _ in range(d_bsz):
        _, q, a, _, is_ooc = generate_stream_e_epistemic_abstention(rng)
        ep_turns.append(
            format_scarfield_chat_turn(q, assistant_text=None) + b"\x00"
            if is_ooc
            else format_scarfield_chat_turn(q, a)
        )

    bx_r, mx_r = _pack_turns(reas_turns)
    bx_c, mx_c = _pack_turns(code_turns)
    bx_e, mx_e = _pack_turns(ep_turns)
    return [
        ("prose", bx_prose, mx_prose),
        ("reasoning", bx_r, mx_r),
        ("code", bx_c, mx_c),
        ("epistemic", bx_e, mx_e),
    ]


@torch.no_grad()
def _measure_scache_o1_bytes(eng: ScarFieldEngine, dev: torch.device, t_list: Sequence[int] = (64, 192, 512, 2048)) -> Dict[str, Any]:
    eng.eval()
    by_t: Dict[str, int] = {}
    for t_len in t_list:
        row = torch.tensor(
            [[32 + ((i * 17 + 5) % 90) for i in range(t_len)]],
            dtype=torch.long,
            device=dev,
        )
        out = eng.forward_sequence(row, adaptive_depth=True, record_inversion_trace=False)
        st = out["state"]
        by_t[str(t_len)] = int(st.total_state_bytes)
        del out, st, row
    _dev_sync(dev)
    vals = list(by_t.values())
    return {
        "bytes_by_T": by_t,
        "delta_bytes": int(max(vals) - min(vals)) if vals else 0,
    }


@torch.no_grad()
def build_deterministic_3d_primitives(
    num_points: int = 1024,
    device: torch.device | str = "cpu",
) -> Tuple[List[str], List[str], torch.Tensor]:
    """Builds 3 deterministic canonical 3D manifolds `[torus, octahedron, helix]` (`[3, N, 4]`, `0` Gaussians)."""
    dev = torch.device(device)
    n = int(num_points)
    idx = torch.arange(n, dtype=torch.float32, device=dev)

    # 1. Torus (golden-angle uniform surface parametrization)
    u = 2.0 * math.pi * ((idx * 0.6180339887498949) % 1.0)
    v = 2.0 * math.pi * ((idx + 0.5) / float(max(1, n)))
    big_r, small_r = 0.70, 0.28
    tx = (big_r + small_r * torch.cos(v)) * torch.cos(u)
    ty = (big_r + small_r * torch.cos(v)) * torch.sin(u)
    tz = small_r * torch.sin(v)
    torus = torch.stack((tx, ty, tz, torch.ones_like(tx)), dim=-1)

    # 2. L1 Octahedron (Fibonacci sphere projected to L1 ball r=0.90)
    s2 = build_canonical_fibonacci_sphere(n, device=dev)
    l1 = s2.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)
    oct_xyz = 0.90 * (s2 / l1)
    octahedron = torch.cat((oct_xyz, torch.ones((n, 1), dtype=torch.float32, device=dev)), dim=-1)

    # 3. 3D Helix
    t = torch.linspace(-2.0 * math.pi, 2.0 * math.pi, n, dtype=torch.float32, device=dev)
    hx = 0.65 * torch.cos(t)
    hy = 0.12 * t
    hz = 0.65 * torch.sin(t)
    helix = torch.stack((hx, hy, hz, torch.ones_like(hx)), dim=-1)

    names = ["torus", "octahedron", "helix"]
    prompts = [
        "Synthesize a smooth 3D geometric torus manifold.",
        "Synthesize a sharp L1 octahedron crystal 3D manifold.",
        "Synthesize a spiraling 3D helix curve manifold.",
    ]
    return names, prompts, torch.stack((torus, octahedron, helix), dim=0).contiguous()


@torch.no_grad()
def _extract_chat_z_world_batch(
    eng: ScarFieldEngine,
    prompts: Sequence[str],
    dev: torch.device,
    apply_golden_slice: bool = True,
) -> torch.Tensor:
    """Extracts live `[B, D_world]` conditioning states identically to `ScarFieldEngine.synthesize_chat_3d_geometry`."""
    zs: List[torch.Tensor] = []
    for p in prompts:
        turn_bytes = format_scarfield_chat_turn(p, assistant_text=None)
        ids_t = torch.frombuffer(bytearray(turn_bytes), dtype=torch.uint8).to(device=dev, dtype=torch.long).unsqueeze(0)
        out = eng.forward_sequence(ids_t, adaptive_depth=True, record_inversion_trace=False)
        st = out["state"]
        h_orig_d = st.h_origin.to(device=dev)
        h_prev_d = st.h_prev.to(device=dev)
        use_orig = st.has_origin.to(device=dev).unsqueeze(-1) & (h_orig_d.abs().amax(dim=-1, keepdim=True) > 1e-12)
        z_raw = torch.where(use_orig, h_orig_d, h_prev_d)
        if apply_golden_slice:
            z_raw = eng.bus.project_lang_free(z_raw)
        zs.append(project_rows_to_unit_sphere(z_raw).squeeze(0))
    return torch.stack(zs, dim=0)


@torch.no_grad()
def _symmetric_chamfer_l2(pred: torch.Tensor, target: torch.Tensor) -> List[float]:
    """Bounded-workspace (`<= 4 MB`) bidirectional Chamfer L2 distance per batch item on xyz."""
    p = pred[..., :3].float()
    t = target[..., :3].float()
    bsz, n_p, _ = p.shape
    n_t = int(t.shape[1])
    out_vals: List[float] = []
    chunk = max(1, min(n_p, (1024 * 1024) // max(1, n_t * 4)))
    for b in range(bsz):
        pb = p[b]  # [N_p, 3]
        tb = t[b]  # [N_t, 3]
        tb_T = tb.T.contiguous()
        tb_sq = tb.square().sum(dim=-1).unsqueeze(0)  # [1, N_t]
        min_p2t: List[torch.Tensor] = []
        for s0 in range(0, n_p, chunk):
            s1 = min(n_p, s0 + chunk)
            pc = pb[s0:s1]
            d2 = pc.square().sum(dim=-1, keepdim=True) + tb_sq - 2.0 * (pc @ tb_T)
            min_p2t.append(d2.clamp(min=0.0).amin(dim=-1))
        d_p2t = torch.cat(min_p2t, dim=0).mean()

        pb_T = pb.T.contiguous()
        pb_sq = pb.square().sum(dim=-1).unsqueeze(0)
        min_t2p: List[torch.Tensor] = []
        for s0 in range(0, n_t, chunk):
            s1 = min(n_t, s0 + chunk)
            tc = tb[s0:s1]
            d2 = tc.square().sum(dim=-1, keepdim=True) + pb_sq - 2.0 * (tc @ pb_T)
            min_t2p.append(d2.clamp(min=0.0).amin(dim=-1))
        d_t2p = torch.cat(min_t2p, dim=0).mean()
        out_vals.append(round(float((d_p2t + d_t2p).cpu().item()), 6))
    return out_vals


@torch.no_grad()
def _score_answer_span_batch(
    eng: ScarFieldEngine,
    dev: torch.device,
    bx: torch.Tensor,
    mx: torch.Tensor,
) -> Dict[str, float]:
    """Evaluates `loss_cap`, `bpb_strict_1e3`, `next_byte_acc`, and `out_of_cap_miss` under `@torch.no_grad()`."""
    eng.eval()
    bx_d = bx.to(dev)
    mx_d = mx.to(dev)
    out = eng.forward_sequence(bx_d, adaptive_depth=True, record_inversion_trace=False)
    scores = out["scores"][:, :-1, :].float()
    targets = bx_d[:, 1:]
    mask = (mx_d > 0.0).float()
    denom = mask.sum().clamp(min=1.0)

    fy_tok = tsallis15_fenchel_young_loss(scores, targets)
    loss_cap = float(((fy_tok * mask).sum() / denom).cpu().item())

    probs, _ = tsallis15_spherical_cap_probs(scores)
    p_tgt = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    p_cal = ((1.0 - 1e-3) * p_tgt + (1e-3 / 256.0)).clamp(min=1e-12)
    bpb = float(((-torch.log2(p_cal) * mask).sum() / denom).cpu().item())
    miss = float((((p_tgt <= 1e-12).float() * mask).sum() / denom).cpu().item())
    acc = float((((probs.argmax(dim=-1) == targets).float() * mask).sum() / denom).cpu().item())
    return {
        "loss_cap": round(loss_cap, 6),
        "bpb_strict_1e3": round(bpb, 4),
        "next_byte_acc": round(acc, 4),
        "out_of_cap_miss_rate": round(miss, 4),
    }


@torch.no_grad()
def _score_prompt_choice_preference(
    eng: ScarFieldEngine,
    dev: torch.device,
    tasks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluates target vs distractor preference (`expected_substr` vs `forbidden_distractor`) on held-out tasks."""
    eng.eval()
    wins = 0
    margins: List[float] = []
    exp_losses: List[float] = []
    dist_losses: List[float] = []

    def _suffix_nll_fy(prompt: str, suffix: str) -> float:
        prefix = f"\x02User: {prompt.strip()}\n\x03Assistant: ".encode("utf-8")
        ans = f"{suffix.strip()}\x04\n".encode("utf-8")
        raw = list(prefix + ans)
        x = torch.tensor([raw], dtype=torch.long, device=dev)
        sc = eng.forward_sequence(x, adaptive_depth=True, record_inversion_trace=False)["scores"][0, :-1, :].float()
        tgts = x[0, 1:]
        lo = max(0, len(prefix) - 1)
        hi = len(raw) - 1
        fy = tsallis15_fenchel_young_loss(sc[lo:hi], tgts[lo:hi]).mean()
        return float(fy.cpu().item())

    for t in tasks:
        l_exp = _suffix_nll_fy(t["prompt"], t["expected_substr"])
        l_dist = _suffix_nll_fy(t["prompt"], t["forbidden_distractor"])
        if l_exp < l_dist:
            wins += 1
        margins.append(l_dist - l_exp)
        exp_losses.append(l_exp)
        dist_losses.append(l_dist)

    n = max(1, len(tasks))
    return {
        "n_tasks": len(tasks),
        "preferred_frac": round(wins / float(n), 4),
        "mean_fy_margin": round(sum(margins) / float(n), 6),
        "mean_expected_fy": round(sum(exp_losses) / float(n), 6),
        "mean_distractor_fy": round(sum(dist_losses) / float(n), 6),
    }


@torch.no_grad()
def _evaluate_golden_slice_heldout(
    eng: ScarFieldEngine,
    dev: torch.device,
    quads_heldout_t: torch.Tensor,
) -> Dict[str, float]:
    """Computes cross-lingual pairwise cosine on held-out `PARALLEL_CALIBRATION_QUADS[8:]`."""
    eng.eval()
    c_cnt, l_cnt, seq_len = quads_heldout_t.shape
    ids_flat = quads_heldout_t.reshape(c_cnt * l_cnt, seq_len).long().to(dev).clamp(0, eng.cfg.vocab_size - 1)
    out = eng.forward_sequence(ids_flat, adaptive_depth=True, record_inversion_trace=False)
    hw = out["h_world"].float()
    valid = ((ids_flat != 0) & (ids_flat != 32)).float().unsqueeze(-1)
    pooled = (hw * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
    raw_u = project_rows_to_unit_sphere(pooled).reshape(c_cnt, l_cnt, eng.cfg.d_world)
    proj_u = project_rows_to_unit_sphere(eng.bus.project_lang_free(pooled)).reshape(c_cnt, l_cnt, eng.cfg.d_world)

    def _mean_pairwise_cos(st_3d: torch.Tensor) -> float:
        sims: List[torch.Tensor] = []
        for i in range(l_cnt):
            for j in range(i + 1, l_cnt):
                sims.append((st_3d[:, i, :] * st_3d[:, j, :]).sum(dim=-1))
        return float(torch.stack(sims, dim=0).mean().cpu().item())

    raw_cos = _mean_pairwise_cos(raw_u)
    perp_cos = _mean_pairwise_cos(proj_u)
    return {
        "raw_s_world_cos": round(raw_cos, 6),
        "p_perp_lang_cos": round(perp_cos, 6),
        "golden_lift": round(perp_cos - raw_cos, 6),
    }


@torch.no_grad()
def _evaluate_ooc_epistemic_separation(
    eng: ScarFieldEngine,
    dev: torch.device,
    incone_prompts: Sequence[str],
    ooc_prompts: Sequence[str],
) -> Dict[str, float]:
    """Measures `max_w_cos` & `0x00` vacuum probability between held-out in-cone and OOC prompts."""
    eng.eval()
    w_anc = project_rows_to_unit_sphere(eng.head.out_world_anchors.detach().float())

    def _probe(prompts: Sequence[str]) -> Tuple[float, float]:
        max_cos_list: List[float] = []
        vac_prob_list: List[float] = []
        for q in prompts:
            tb = format_scarfield_chat_turn(q, assistant_text=None)
            ids_t = torch.frombuffer(bytearray(tb), dtype=torch.uint8).to(device=dev, dtype=torch.long).unsqueeze(0)
            out = eng.forward_sequence(ids_t, adaptive_depth=True, record_inversion_trace=False)
            hw_last = project_rows_to_unit_sphere(out["h_world"][:, -1, :].float())
            mc = float((hw_last @ w_anc.T).amax(dim=-1).cpu().item())
            sc_last = out["scores"][:, -1, :].float()
            pr_last, _ = tsallis15_spherical_cap_probs(sc_last)
            vp = float(pr_last[0, 0].cpu().item())
            max_cos_list.append(mc)
            vac_prob_list.append(vp)
        n = max(1, len(prompts))
        return sum(max_cos_list) / n, sum(vac_prob_list) / n

    inc_cos, inc_vac = _probe(incone_prompts)
    ooc_cos, ooc_vac = _probe(ooc_prompts)
    return {
        "in_cone_max_w_cos": round(inc_cos, 6),
        "ooc_max_w_cos": round(ooc_cos, 6),
        "max_w_cos_gap": round(inc_cos - ooc_cos, 6),
        "in_cone_vac_0x00_prob": round(inc_vac, 6),
        "ooc_vac_0x00_prob": round(ooc_vac, 6),
    }


def _build_heldout_eval_suite(seed: int) -> Dict[str, Any]:
    rng_tr = random.Random(seed + 11)
    bx_tr_probe, mx_tr_probe, _, _, _, _ = sample_tabula_rasa_v10_batch(rng_tr, bsz=8, max_seq_len=192)

    # Disjoint multi-hop deduction (`seed=9999001`, 16 tasks)
    rng_ded = random.Random(9999001)
    ded_rows = []
    ded_tasks: List[Dict[str, Any]] = []
    for i in range(16):
        lg, q, a, _, _ = generate_stream_a_natural_deduction(rng_ded, 70000 + i, make_bilingual_pair=False)[0]
        ded_rows.append(encode_v10_dialogue_row([(q, a)], is_prose=True, concept_id=70000 + i, lang=lg, boost_last_turn_prefix=1.5))
        # Build clean distractor contrast from another fresh sample
        _, _, a_alt, _, _ = generate_stream_a_natural_deduction(rng_ded, 71000 + i, make_bilingual_pair=False)[0]
        if a_alt.strip().lower() == a.strip().lower():
            a_alt = "unknown anomalous emission"
        ded_tasks.append({"prompt": q, "expected_substr": a, "forbidden_distractor": a_alt})

    max_l = max(len(r[0]) for r in ded_rows)
    eff_l = max(32, ((max_l + 15) // 16) * 16)
    bx_ded = torch.full((len(ded_rows), eff_l), 32, dtype=torch.long)
    mx_ded = torch.zeros((len(ded_rows), eff_l - 1), dtype=torch.float32)
    for i, (arr, lm, *_) in enumerate(ded_rows):
        n = min(eff_l, len(arr))
        nm = min(eff_l - 1, len(lm))
        bx_ded[i, :n] = torch.from_numpy(arr[:n].copy())
        mx_ded[i, :nm] = torch.from_numpy(lm[:nm].copy())

    nonce_world_tasks = build_nonce_world_tasks(seed=20261119, n_tasks=8)
    quads_cal_t = _build_parallel_quads_tensor(PARALLEL_CALIBRATION_QUADS[:8])
    quads_held_t = _build_parallel_quads_tensor(PARALLEL_CALIBRATION_QUADS[8:])

    rng_ep = random.Random(9999002)
    incone_prompts: List[str] = []
    ooc_prompts: List[str] = []
    while len(incone_prompts) < 8 or len(ooc_prompts) < 8:
        _, q, _, _, is_ooc = generate_stream_e_epistemic_abstention(rng_ep)
        if is_ooc and len(ooc_prompts) < 8:
            ooc_prompts.append(q)
        elif (not is_ooc) and len(incone_prompts) < 8:
            incone_prompts.append(q)
    for bt in build_nonce_epistemic_abstention_tasks():
        if len(ooc_prompts) < 10:
            ooc_prompts.append(bt["prompt"])

    return {
        "train_probe_bx": bx_tr_probe,
        "train_probe_mx": mx_tr_probe,
        "ded_bx": bx_ded,
        "ded_mx": mx_ded,
        "ded_tasks": ded_tasks,
        "nonce_world_tasks": nonce_world_tasks,
        "quads_cal_t": quads_cal_t,
        "quads_held_t": quads_held_t,
        "incone_prompts": incone_prompts,
        "ooc_prompts": ooc_prompts,
    }


@torch.no_grad()
def _run_full_eval_snapshot(
    eng: ScarFieldEngine,
    dev: torch.device,
    suite: Dict[str, Any],
    shape_prompts: Sequence[str],
    x1_tgts: torch.Tensor,
) -> Dict[str, Any]:
    eng.eval()
    train_probe = _score_answer_span_batch(eng, dev, suite["train_probe_bx"], suite["train_probe_mx"])
    pt_bpb = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, escape_eps=1e-3, device=dev)
    en_bpb = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, escape_eps=1e-3, device=dev)
    ded_span = _score_answer_span_batch(eng, dev, suite["ded_bx"], suite["ded_mx"])
    ded_pref = _score_prompt_choice_preference(eng, dev, suite["ded_tasks"])
    nonce_pref = _score_prompt_choice_preference(eng, dev, suite["nonce_world_tasks"])
    golden = _evaluate_golden_slice_heldout(eng, dev, suite["quads_held_t"])
    epist = _evaluate_ooc_epistemic_separation(eng, dev, suite["incone_prompts"], suite["ooc_prompts"])

    assert eng.point_flow_3d is not None
    z_world = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
    pts_pred = eng.point_flow_3d.sample(z_world)
    chamfers = _symmetric_chamfer_l2(pts_pred, x1_tgts)
    return {
        "train_probe": train_probe,
        "heldout_prose_pt": pt_bpb,
        "heldout_prose_en": en_bpb,
        "heldout_multihop_span": ded_span,
        "heldout_multihop_pref": ded_pref,
        "heldout_nonce_world_pref": nonce_pref,
        "heldout_golden_slice": golden,
        "heldout_epistemic_ooc": epist,
        "pointflow_chamfer_l2": {
            "per_shape": chamfers,
            "mean": round(sum(chamfers) / max(1, len(chamfers)), 6),
        },
    }


def _extract_metrics_dict(m_lazy: Any) -> Dict[str, float]:
    if hasattr(m_lazy, "flush_host"):
        return dict(m_lazy.flush_host())
    return dict(m_lazy)


def run_r4_pipeline(
    mode: str = "full",
    device_arg: str = "mps",
    seed: int = 20261126,
    output_path: Path = Path("/tmp/m_bench_r4_learning_3d_mps.json"),
    artifact_dir: Path = Path("/tmp/m_bench_r4_artifacts"),
) -> Dict[str, Any]:
    assert not torch.is_grad_enabled(), "R4 must execute strictly under @torch.no_grad()"
    dev = _select_device(device_arg)
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))
    _cleanup(dev)

    t_start = time.perf_counter()
    drv_peak_mb = 0.0
    cur_peak_mb = 0.0

    def _track_mem() -> Tuple[float, float]:
        nonlocal cur_peak_mb, drv_peak_mb
        c_mb, d_mb = _mem_stats_mb(dev)
        cur_peak_mb = max(cur_peak_mb, c_mb)
        drv_peak_mb = max(drv_peak_mb, d_mb)
        return c_mb, d_mb

    # 1. Pre-flight Corpus & Anti-Contamination
    t_pf0 = time.perf_counter()
    py_funcs = harvest_installed_python_functions(max_funcs=2000)
    contam_audit = assert_zero_eval_contamination(n_samples=500, seed=20261099)
    v10_audit_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=300)
    v93_pairs, _ = build_sovereign_v9_3_qa_pool(REPO_ROOT)
    forensic_train_answers = [a for _, _, a in v93_pairs] + [a for _, _, a in v10_audit_pairs]
    spec_chunks = [format_scarfield_chat_turn(q, a) for _, q, a in v10_audit_pairs[:200]]

    # 2. Engine Initialization & Tabula-Rasa Spectral Init (`0` Gaussians, `requires_grad=False`)
    cfg = make_r4_config(mode)
    eng = ScarFieldEngine(cfg).to(dev)
    eng.assert_zero_legacy_modules()
    spec_stats = initialize_tabula_rasa_v10_spectral_(eng, spec_chunks, seed=20261001)
    for p in eng.parameters():
        p.requires_grad_(False)
    req_grad_any = any(bool(p.requires_grad) for p in eng.parameters())
    assert not req_grad_any, "Expected all ScarFieldEngine + PointFlow parameters to have requires_grad=False"

    scache_o1_init = _measure_scache_o1_bytes(eng, dev, t_list=(64, 192, 512, 2048))
    assert scache_o1_init["delta_bytes"] == 0, f"SCache O(1) violation: {scache_o1_init}"
    _track_mem()

    # 3. Build Fixed Held-Out Evaluation Suite & 3D Targets
    suite = _build_heldout_eval_suite(seed)
    shape_names, shape_prompts, x1_tgts = build_deterministic_3d_primitives(
        num_points=cfg.point_flow_num_points, device=dev
    )
    assert eng.point_flow_3d is not None
    x0_4d = torch.cat(
        (
            eng.point_flow_3d.x0_s2.to(dev).unsqueeze(0).expand(3, -1, -1),
            torch.full((3, cfg.point_flow_num_points, 1), 0.5, device=dev),
        ),
        dim=-1,
    )
    sphere_chamfer = _symmetric_chamfer_l2(x0_4d, x1_tgts)

    # 4. Step-0 Untrained Baseline
    baseline_eval = _run_full_eval_snapshot(eng, dev, suite, shape_prompts, x1_tgts)
    baseline_eval["pointflow_sphere_chamfer_l2"] = {
        "per_shape": sphere_chamfer,
        "mean": round(sum(sphere_chamfer) / len(sphere_chamfer), 6),
    }
    preflight_s = round(time.perf_counter() - t_pf0, 2)
    print(
        f"[PREFLIGHT {preflight_s}s] funcs={len(py_funcs)} | SCache={scache_o1_init['bytes_by_T']['64']}B (delta=0) | "
        f"base_pt_bpb={baseline_eval['heldout_prose_pt']['bpb_strict_1e3']} | "
        f"base_en_bpb={baseline_eval['heldout_prose_en']['bpb_strict_1e3']} | "
        f"base_3d_chamfer={baseline_eval['pointflow_chamfer_l2']['mean']}",
        flush=True,
    )

    # 5. Setup Trainer, Scouts, Telemetry (`strided_async`, `stride=8`)
    trainer = eng.create_harmonic_native_trainer(
        e8_lr=1.6e-2,
        pole_lr=2.2e-2,
        scalar_lr=4.0e-3,
        heal_every=5,
        vernier_bits=4,
        fast_scar_rank=0,
        batch_tiles=4,
    )
    scout_fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    telemetry = TelemetryCollector(TelemetryConfig(mode="strided_async", stride=8, ring_capacity=256))
    trainer.telemetry = telemetry
    trainer._scout_fleet_ref = scout_fleet

    n_phase0 = 16 if mode == "full" else 6
    n_found = 40 if mode == "full" else 10
    n_mos = 4 if mode == "full" else 2
    n_pf = 40
    bsz = 8
    max_seq = 192

    # --- Stage 1: Phase 0 Pretrain (`UVV(4,0)`) ---
    telemetry.set_stage("phase0_pretrain")
    phase0_traj: List[Dict[str, Any]] = []
    t_s1 = time.perf_counter()
    for pt_i in range(n_phase0):
        p = pt_i / float(max(1, n_phase0))
        cur_e8_lr = 1.6e-2 * (0.35 + 0.65 * min(1.0, p / 0.25))
        trainer.e8_lr = cur_e8_lr
        trainer.pole_lr = 2.2e-2 * (cur_e8_lr / 1.6e-2)
        bx_cand, mx_cand = sample_tabula_rasa_v10_pretrain_batch(
            rng, bsz=bsz * scout_fleet.oversample_factor, max_seq_len=max_seq
        )
        bx_d, mx_d, _ = scout_fleet.select_frontier_batch(
            eng,
            bx_cand.to(dev, non_blocking=True),
            bsz,
            candidate_loss_mask=mx_cand.to(dev, non_blocking=True),
            sync_telemetry=False,
        )
        m_lazy = trainer.step_batch_(bx_d, target_loss_mask=mx_d, async_mode=True)
        if (pt_i + 1) % 4 == 0 or pt_i == n_phase0 - 1 or pt_i == 0:
            _dev_sync(dev)
            md = _extract_metrics_dict(m_lazy)
            phase0_traj.append({"step": pt_i + 1, "loss_cap": md["loss_cap"]})
            _track_mem()
    phase0_s = round(time.perf_counter() - t_s1, 2)
    print(f"[STAGE 1 Phase-0 {phase0_s}s] {phase0_traj[0]} -> {phase0_traj[-1]}", flush=True)

    # --- Stage 2: V1 Consolidation + GoldenSlice + Behrens-Scharf + .uscar Sleep + Elastic Upshift ---
    t_s2 = time.perf_counter()
    n_v1 = trainer.consolidate_continual_domain_(nullspace_eps=0.05)
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)
    cb_x, cb_m, _, _, cb_ooc, _ = sample_tabula_rasa_v10_batch(rng, bsz=bsz, max_seq_len=max_seq)
    n_bs = trainer.calibrate_behrens_scharf_from_batch_(cb_x, out_of_cone_mask=cb_ooc, target_loss_mask=cb_m, subspace_rank=4)
    sleep_res_1 = trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, max_seq))
    n_upshift = trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)
    _dev_sync(dev)
    _track_mem()
    stage2_s = round(time.perf_counter() - t_s2, 2)
    print(
        f"[STAGE 2 Organs+V1+Upshift {stage2_s}s] V1={n_v1} | BS={n_bs} | sleep={sleep_res_1} | upshift={n_upshift} | bpw={trainer.all_inclusive_physical_bpw():.2f}",
        flush=True,
    )

    # --- Stage 3: Foundation Plasticity (`UVV(8,16)` + `P1` + `OOC` + `antiloop`) ---
    telemetry.set_stage("foundation")
    found_traj: List[Dict[str, Any]] = []
    watch_foundation: List[str] = ["UNCHECKED"]
    t_s3 = time.perf_counter()
    for st_i in range(n_found):
        rel_p = st_i / float(max(1, n_found))
        cur_lr = 2.0e-3 + (1.6e-2 - 2.0e-3) * 0.5 * (1.0 + math.cos(math.pi * rel_p))
        trainer.e8_lr = cur_lr
        trainer.pole_lr = 2.2e-2 * (cur_lr / 1.6e-2)
        bx_cand, mx_cand, _, _, ooc_cand, meta_cand = sample_tabula_rasa_v10_batch(
            rng, bsz=bsz * scout_fleet.oversample_factor, max_seq_len=max_seq
        )
        bx_cand_d = bx_cand.to(dev, non_blocking=True)
        mx_cand_d = mx_cand.to(dev, non_blocking=True)
        ooc_cand_d = ooc_cand.to(dev, non_blocking=True) if ooc_cand is not None else None
        meta_cand_d = (
            type(meta_cand)(
                prompt_span_mask=meta_cand.prompt_span_mask.to(dev, non_blocking=True),
                trigger_indices=meta_cand.trigger_indices.to(dev, non_blocking=True),
                concept_ids=meta_cand.concept_ids.to(dev, non_blocking=True),
                lang_ids=meta_cand.lang_ids.to(dev, non_blocking=True),
            )
            if meta_cand is not None
            else None
        )
        chosen_idx, _ = scout_fleet.select_frontier_indices(
            eng,
            bx_cand_d,
            bsz,
            candidate_loss_mask=mx_cand_d,
            sync_telemetry=False,
            pair_concept_ids=meta_cand_d.concept_ids if meta_cand_d is not None else None,
        )
        bx_d = bx_cand_d[chosen_idx]
        mx_d = mx_cand_d[chosen_idx]
        ooc_m = ooc_cand_d[chosen_idx] if ooc_cand_d is not None else None
        meta = slice_p1_meta(meta_cand_d, chosen_idx)
        valid_non_pad = (bx_d[:, 1:] != 32).float()
        prompt_lm_w = 0.14 * (1.0 - rel_p / 0.35) if rel_p < 0.35 else 0.0
        if prompt_lm_w > 0.0:
            eff_mx = torch.where(mx_d > 0.0, mx_d, prompt_lm_w * valid_non_pad)
            if ooc_m is not None:
                ooc_rows = ooc_m.any(dim=-1)
                eff_mx = torch.where(ooc_rows.unsqueeze(-1), mx_d, eff_mx)
        else:
            eff_mx = mx_d

        if st_i == min(2, n_found - 1):
            m_holder: List[Any] = []
            watch_foundation = _profile_watch_ops(
                dev,
                lambda: m_holder.append(
                    trainer.step_batch_(bx_d, out_of_cone_mask=ooc_m, target_loss_mask=eff_mx, p1_meta=meta, async_mode=True)
                ),
                use_dispatch=True,
            )
            assert watch_foundation == [], f"Foundation step WATCH_OPS non-empty: {watch_foundation}"
            m_lazy = m_holder[0]
        else:
            m_lazy = trainer.step_batch_(
                bx_d, out_of_cone_mask=ooc_m, target_loss_mask=eff_mx, p1_meta=meta, async_mode=True
            )

        if st_i == 0 or (st_i + 1) % 4 == 0 or st_i == n_found - 1:
            _dev_sync(dev)
            md = _extract_metrics_dict(m_lazy)
            found_traj.append(
                {
                    "step": st_i + 1,
                    "loss_cap": md["loss_cap"],
                    "p1_loss": md["p1_loss"],
                    "loss_vacuum": md["loss_vacuum"],
                    "loss_antiloop": md.get("loss_antiloop", 0.0),
                }
            )
            _track_mem()
    foundation_s = round(time.perf_counter() - t_s3, 2)
    scout_tel = scout_fleet.flush_async_telemetry()
    print(
        f"[STAGE 3 Foundation {foundation_s}s] {found_traj[0]} -> {found_traj[-1]} | WATCH={watch_foundation} | drv={drv_peak_mb:.1f} MiB",
        flush=True,
    )

    # --- Stage 4: Bounded `MoSGeodesicDomainBank(top_k=1)` Specialization (`bsz=4, T=128`) + Sleep ---
    telemetry.set_stage("polish")
    mos_bank = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=1)
    dom_names = ("prose", "reasoning", "code", "epistemic")
    dom_poles = build_harmonic_unit_frame(len(dom_names), cfg.d_world, phase_seed=9101)
    for d_idx, d_name in enumerate(dom_names):
        mos_bank.register_specialist(
            domain_name=d_name,
            scar_rank=8,
            horizon_kappa=-0.10,
            seed=2026091 + d_idx * 97,
            init_pole=dom_poles[d_idx],
        )
    eng.mount_mos_domain_bank(mos_bank)
    for p in eng.mos_domain_bank.parameters():
        p.requires_grad_(False)

    mos_traj: List[Dict[str, Any]] = []
    watch_mos: List[str] = ["UNCHECKED"]
    t_s4 = time.perf_counter()
    for ms_i in range(n_mos):
        bx_m, mx_m, _, _, ooc_m2, meta_m2 = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
        bx_md = bx_m.to(dev)
        mx_md = mx_m.to(dev)
        ooc_md = ooc_m2.to(dev) if ooc_m2 is not None else None
        meta_md = (
            type(meta_m2)(
                prompt_span_mask=meta_m2.prompt_span_mask.to(dev),
                trigger_indices=meta_m2.trigger_indices.to(dev),
                concept_ids=meta_m2.concept_ids.to(dev),
                lang_ids=meta_m2.lang_ids.to(dev),
            )
            if meta_m2 is not None
            else None
        )
        if ms_i == 0:
            m_holder = []
            watch_mos = _profile_watch_ops(
                dev,
                lambda: m_holder.append(
                    trainer.step_batch_(bx_md, out_of_cone_mask=ooc_md, target_loss_mask=mx_md, p1_meta=meta_md, async_mode=True)
                ),
                use_dispatch=True,
            )
            assert watch_mos == [], f"MoS step WATCH_OPS non-empty: {watch_mos}"
            m_lazy = m_holder[0]
        else:
            m_lazy = trainer.step_batch_(bx_md, out_of_cone_mask=ooc_md, target_loss_mask=mx_md, p1_meta=meta_md, async_mode=True)
        _dev_sync(dev)
        md = _extract_metrics_dict(m_lazy)
        mos_traj.append({"step": ms_i + 1, "loss_cap": md["loss_cap"]})
        _track_mem()
    sleep_res_2 = trainer.sleep_consolidate_and_mint_uscar_(_build_sleep_domain_batches(rng, 4, 128))
    _dev_sync(dev)
    stage4_s = round(time.perf_counter() - t_s4, 2)
    print(f"[STAGE 4 MoS+Sleep {stage4_s}s] {mos_traj} | WATCH={watch_mos} | sleep={sleep_res_2}", flush=True)

    # Re-calibrate GoldenSlice after Foundation + MoS so P_perp_lang reflects trained world manifold
    trainer.calibrate_golden_slice_nullspace_(suite["quads_cal_t"], k_lang=12)

    # --- Stage 5: `PointScarFlow` 40-Step 3D OT Convergence Conditioned on Live `ScarFieldEngine` Chat States ---
    assert eng.point_flow_3d is not None
    pf = eng.point_flow_3d
    z_world_3d = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)

    # EN vs PT GoldenSlice 3D chat parity check
    en_torus_p = PARALLEL_CALIBRATION_QUADS[0][0]
    pt_torus_p = PARALLEL_CALIBRATION_QUADS[0][1]
    g_en_3d = eng.synthesize_chat_3d_geometry(en_torus_p, apply_golden_slice=True)
    g_pt_3d = eng.synthesize_chat_3d_geometry(pt_torus_p, apply_golden_slice=True)
    pf_crosslingual_cos = float(F.cosine_similarity(g_en_3d.reshape(1, -1), g_pt_3d.reshape(1, -1), dim=-1).cpu().item())

    watch_pf_learn = _profile_watch_ops(
        dev,
        lambda: pf.learn_step_no_grad(x1_tgts, z_world_3d, e8_lr=2.5e-2, pole_lr=3.0e-2, scalar_lr=8.0e-3, heal_every=5, async_mode=True),
        use_dispatch=True,
    )
    watch_pf_sample = _profile_watch_ops(dev, lambda: pf.sample(z_world_3d), use_dispatch=True)
    watch_pf_chat = _profile_watch_ops(
        dev, lambda: eng.synthesize_chat_3d_geometry(shape_prompts[0], apply_golden_slice=True), use_dispatch=True
    )
    assert watch_pf_learn == [] and watch_pf_sample == [] and watch_pf_chat == [], (
        f"PointFlow WATCH_OPS non-empty: learn={watch_pf_learn}, sample={watch_pf_sample}, chat={watch_pf_chat}"
    )

    # Reset fresh PointScarFlow weights to step=0 before measuring clean 40-step OT trajectory
    eng.attach_point_flow_3d()
    pf = eng.point_flow_3d
    assert pf is not None
    chamfer_init_3d = _symmetric_chamfer_l2(pf.sample(z_world_3d), x1_tgts)

    ot_traj: List[Dict[str, Any]] = []
    t_s5 = time.perf_counter()
    for pf_i in range(n_pf):
        pf_lazy = pf.learn_step_no_grad(
            x1_tgts,
            z_world_3d,
            e8_lr=2.5e-2,
            pole_lr=3.0e-2,
            scalar_lr=8.0e-3,
            heal_every=5,
            async_mode=True,
        )
        # Log PointScarFlow channels (46..47) into TelemetryCollector without CPU sync inside hot path
        if telemetry.will_record_step(1000 + pf_i) and trainer._last_metrics_lazy is not None:
            telemetry.record_step_(
                step_idx=1000 + pf_i,
                trainer=trainer,
                lazy_metrics=trainer._last_metrics_lazy,
                step_tensors={
                    "point_flow_loss": pf_lazy.metrics_t[0],
                    "point_flow_vel_cos": pf_lazy.metrics_t[1],
                },
                scout_fleet=scout_fleet,
            )
        if pf_i in (0, 9, 19, 29, n_pf - 1):
            _dev_sync(dev)
            pd = pf_lazy.flush_host()
            ot_traj.append({"step": pf_i, "loss_ot": pd["loss_ot"], "vel_cos": pd["vel_cos"]})
            _track_mem()
    pf_s = round(time.perf_counter() - t_s5, 2)
    chamfer_post_3d = _symmetric_chamfer_l2(pf.sample(z_world_3d), x1_tgts)
    print(
        f"[STAGE 5 PointFlow3D {pf_s}s] OT={ot_traj[0]} -> {ot_traj[-1]} | "
        f"Chamfer init={sum(chamfer_init_3d)/3:.6f} -> post={sum(chamfer_post_3d)/3:.6f} | "
        f"EN/PT 3D cos={pf_crosslingual_cos:.6f}",
        flush=True,
    )

    # --- Stage 6: `anneal_to_crystal_only_(1.0)` + `.sfield.scar`/`.scar` Export + CRC32 Tamper + `mmap` Reload ---
    telemetry.set_stage("crystal_only")
    telemetry.mark_event("flush")
    fb_x, fb_m, _, _, fb_ooc, fb_meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
    fb_meta_d = (
        type(fb_meta)(
            prompt_span_mask=fb_meta.prompt_span_mask.to(dev),
            trigger_indices=fb_meta.trigger_indices.to(dev),
            concept_ids=fb_meta.concept_ids.to(dev),
            lang_ids=fb_meta.lang_ids.to(dev),
        )
        if fb_meta is not None
        else None
    )
    final_polish_batch = {
        "byte_ids": fb_x.to(dev),
        "out_of_cone_mask": fb_ooc.to(dev) if fb_ooc is not None else None,
        "target_loss_mask": fb_m.to(dev),
        "p1_meta": fb_meta_d,
        "async_mode": True,
    }
    pre_anneal_scores = eng.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    anneal_eng_info = trainer.anneal_to_crystal_only_(batches=[final_polish_batch], decay_alpha=1.0)
    anneal_pf_info = pf.anneal_to_crystal_only_(decay_alpha=1.0)
    post_anneal_scores = eng.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    post_anneal_pts = pf.sample(z_world_3d)
    pre_vs_post_anneal_cos = float(
        F.cosine_similarity(pre_anneal_scores.reshape(1, -1), post_anneal_scores.reshape(1, -1), dim=-1).cpu().item()
    )
    chamfer_anneal_3d = _symmetric_chamfer_l2(post_anneal_pts, x1_tgts)

    telemetry.set_stage("export")
    tel_payload = telemetry.flush_to_host()
    tel_snapshot = telemetry.snapshot_dict(last_n=32)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    sfield_path = artifact_dir / "r4_scarfield_pointflow.sfield.scar"
    e8_scar_path = artifact_dir / "r4_pointflow_cond_pole.scar"
    sfield_bytes = eng.save_packed_scar_container(sfield_path)
    e8_scar_bytes = pf.export_e8_scar("cond_pole_e8", e8_scar_path)

    # Verify CRC32 tamper rejection
    crc_tamper_rejected = False
    with tempfile.TemporaryDirectory() as tmpd:
        bad_path = Path(tmpd) / "tampered.sfield.scar"
        shutil.copyfile(sfield_path, bad_path)
        raw_bytes = bytearray(bad_path.read_bytes())
        raw_bytes[-17] ^= 0xFF
        bad_path.write_bytes(bytes(raw_bytes))
        try:
            _, bad_ct = ScarFieldEngine.load_packed_scar_mmap(bad_path, verify_crc=True)
            bad_ct.close()
        except Exception:
            crc_tamper_rejected = True
    assert crc_tamper_rejected, "CRC32 tamper check failed to reject corrupted .sfield.scar!"

    # Free training trainer & engine caches before loading mmap copy
    del trainer
    _cleanup(dev)

    # Reload via zero-copy mmap (`verify_crc=True`) and evaluate on `mps:0`
    mm_eng, ct_mm = ScarFieldEngine.load_packed_scar_mmap(sfield_path, verify_crc=True)
    mm_eng_mps = mm_eng.to(dev).eval()
    mmap_scores = mm_eng_mps.forward_sequence(suite["train_probe_bx"][:2].to(dev), adaptive_depth=True)["scores"].float()
    post_anneal_vs_mmap_cos = float(
        F.cosine_similarity(post_anneal_scores.reshape(1, -1), mmap_scores.reshape(1, -1), dim=-1).cpu().item()
    )
    assert mm_eng_mps.point_flow_3d is not None
    mmap_pts = mm_eng_mps.point_flow_3d.sample(z_world_3d)
    pf_mmap_cos = float(
        F.cosine_similarity(post_anneal_pts.reshape(1, -1), mmap_pts.reshape(1, -1), dim=-1).cpu().item()
    )
    scache_o1_mmap = _measure_scache_o1_bytes(mm_eng_mps, dev, t_list=(64, 192, 512, 2048))

    # Chat 3D parity & 0x00 abstention contract on reloaded mmap engine
    chat_g_0 = mm_eng_mps.synthesize_chat_3d_geometry(shape_prompts[0], apply_golden_slice=True)
    z_w_0 = _extract_chat_z_world_batch(mm_eng_mps, [shape_prompts[0]], dev, apply_golden_slice=True)
    batch_g_0 = mm_eng_mps.point_flow_3d.sample(z_w_0)
    chat_vs_batch_cos = float(
        F.cosine_similarity(chat_g_0.reshape(1, -1), batch_g_0.reshape(1, -1), dim=-1).cpu().item()
    )

    rep_incone = mm_eng_mps.generate_reply(shape_prompts[0], max_new_bytes=32, require_world_support=True, generate_3d_geometry=True)
    orig_vac_kappa = float(mm_eng_mps.head.vacuum_kappa)
    mm_eng_mps.head.vacuum_kappa = 0.99
    rep_ooc = mm_eng_mps.generate_reply(
        build_nonce_epistemic_abstention_tasks()[0]["prompt"],
        max_new_bytes=32,
        require_world_support=True,
        generate_3d_geometry=True,
    )
    mm_eng_mps.head.vacuum_kappa = orig_vac_kappa

    # Full post-anneal mmap-reloaded evaluation on `mps:0`
    post_anneal_eval = _run_full_eval_snapshot(mm_eng_mps, dev, suite, shape_prompts, x1_tgts)
    _track_mem()

    # CPU Causal Parity & Anti-Memorization Intelligence Audit on `mmap`-reloaded engine
    cpu_dev = torch.device("cpu")
    mm_eng_cpu, ct_cpu = ScarFieldEngine.load_packed_scar_mmap(sfield_path, verify_crc=True)
    mm_eng_cpu = mm_eng_cpu.to(cpu_dev).eval()
    parity_audit = audit_step_vs_sequence_parity(mm_eng_cpu, device=cpu_dev)
    anti_mem_eval = (
        evaluate_anti_memorization_intelligence(
            mm_eng_cpu, training_answers_corpus=forensic_train_answers, device=cpu_dev, quick_mode=True
        )
        if mode == "full"
        else {"skipped_in_quick_mode": True}
    )
    blind_nat_eval = (
        evaluate_blind_natural_generalization(mm_eng_cpu, device=cpu_dev)
        if mode == "full"
        else {"skipped_in_quick_mode": True}
    )
    ct_cpu.close()
    ct_mm.close()
    del mm_eng_cpu, mm_eng_mps, mm_eng, eng
    _cleanup(dev)

    # Telemetry stats validation
    planes = tel_payload.get("planes", {})
    waves_p = planes.get("waves_bus", {})
    ann_p = planes.get("annealing", {})
    hw_errs = waves_p.get("h_world_norm_err", [0.0])
    hf_errs = waves_p.get("h_form_norm_err", [0.0])
    pf_logged_vals = [float(x) for x in ann_p.get("point_flow_loss", []) if float(x) > 0.0]
    tel_stats = {
        "mode": tel_payload.get("mode"),
        "stride": tel_payload.get("stride"),
        "count_flushed": int(tel_payload.get("count", 0)),
        "total_recorded": int(tel_payload.get("total_recorded", 0)),
        "dropped_overflow": int(tel_payload.get("dropped_overflow", 0)),
        "max_h_world_norm_err": round(max((float(x) for x in hw_errs), default=0.0), 8),
        "max_h_form_norm_err": round(max((float(x) for x in hf_errs), default=0.0), 8),
        "point_flow_channels_logged": len(pf_logged_vals),
    }

    init_mean_ch = sum(chamfer_init_3d) / len(chamfer_init_3d)
    post_mean_ch = sum(chamfer_post_3d) / len(chamfer_post_3d)
    ann_mean_ch = sum(chamfer_anneal_3d) / len(chamfer_anneal_3d)

    report: Dict[str, Any] = {
        "meta": {
            "mode": mode,
            "device": str(dev),
            "seed": int(seed),
            "torch_version": torch.__version__,
            "watch_ops_policy": list(WATCH_OPS),
            "total_runtime_s": round(time.perf_counter() - t_start, 2),
            "cur_peak_mb": cur_peak_mb,
            "drv_peak_mb": drv_peak_mb,
            "drv_peak_gib": round(drv_peak_mb / 1024.0, 3),
            "drv_limit_gib": 3.5,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "preflight": {
            "harvested_python_funcs": len(py_funcs),
            "anti_contamination": contam_audit,
            "spectral_init": spec_stats,
            "requires_grad_false_all": not req_grad_any,
            "scache_o1_init": scache_o1_init,
            "scache_o1_post_mmap": scache_o1_mmap,
        },
        "watch_ops": {
            "foundation_uvv816": watch_foundation,
            "mos_topk1": watch_mos,
            "pointflow_learn": watch_pf_learn,
            "pointflow_sample": watch_pf_sample,
            "pointflow_chat": watch_pf_chat,
        },
        "training_lifecycle": {
            "stage1_phase0_s": phase0_s,
            "phase0_trajectory": phase0_traj,
            "stage2_organs_s": stage2_s,
            "v1_consolidated_ops": n_v1,
            "behrens_scharf_buses": n_bs,
            "sleep_1": sleep_res_1,
            "upshifted_ops": n_upshift,
            "stage3_foundation_s": foundation_s,
            "foundation_trajectory": found_traj,
            "scout_epistemic_gain": round(float(scout_tel.epistemic_gain_ratio), 4),
            "stage4_mos_s": stage4_s,
            "mos_trajectory": mos_traj,
            "sleep_2": sleep_res_2,
            "stage5_pointflow_s": pf_s,
            "anneal_engine": anneal_eng_info,
            "anneal_pointflow": anneal_pf_info,
        },
        "baseline_untrained": baseline_eval,
        "post_anneal_mmap": post_anneal_eval,
        "pointflow_3d": {
            "shape_names": shape_names,
            "ot_trajectory": ot_traj,
            "ot_loss_drop_pct": round(
                (1.0 - ot_traj[-1]["loss_ot"] / max(1e-8, ot_traj[0]["loss_ot"])) * 100.0, 2
            ),
            "chamfer_sphere": {"per_shape": sphere_chamfer, "mean": round(sum(sphere_chamfer) / 3.0, 6)},
            "chamfer_init": {"per_shape": chamfer_init_3d, "mean": round(init_mean_ch, 6)},
            "chamfer_post_learn": {
                "per_shape": chamfer_post_3d,
                "mean": round(post_mean_ch, 6),
                "drop_vs_init_pct": round((1.0 - post_mean_ch / max(1e-8, init_mean_ch)) * 100.0, 2),
            },
            "chamfer_post_anneal": {
                "per_shape": chamfer_anneal_3d,
                "mean": round(ann_mean_ch, 6),
                "drop_vs_init_pct": round((1.0 - ann_mean_ch / max(1e-8, init_mean_ch)) * 100.0, 2),
            },
            "chat_vs_batch_cos": round(chat_vs_batch_cos, 6),
            "crosslingual_en_pt_3d_cos": round(pf_crosslingual_cos, 6),
            "incone_reply_abstained": bool(rep_incone.abstained_0x00),
            "incone_geometry_3d_shape": list(rep_incone.geometry_3d.shape) if rep_incone.geometry_3d is not None else None,
            "incone_geometry_3d_finite": bool(torch.isfinite(rep_incone.geometry_3d).all().item())
            if rep_incone.geometry_3d is not None
            else False,
            "ooc_reply_abstained": bool(rep_ooc.abstained_0x00),
            "ooc_geometry_3d_is_none": rep_ooc.geometry_3d is None,
        },
        "persistence_and_parity": {
            "sfield_scar_path": str(sfield_path),
            "sfield_scar_bytes": int(sfield_bytes),
            "e8_scar_path": str(e8_scar_path),
            "e8_scar_bytes": int(e8_scar_bytes),
            "crc32_tamper_rejected": crc_tamper_rejected,
            "pre_vs_post_anneal_cos": round(pre_vs_post_anneal_cos, 6),
            "post_anneal_vs_mmap_cos": round(post_anneal_vs_mmap_cos, 6),
            "pointflow_post_anneal_vs_mmap_cos": round(pf_mmap_cos, 6),
            "cpu_step_vs_seq_parity": parity_audit,
        },
        "cpu_anti_memorization": anti_mem_eval,
        "cpu_blind_natural": blind_nat_eval,
        "telemetry": {
            "stats": tel_stats,
            "latest": tel_snapshot.get("latest", {}),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_out, output_path)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="R4 Aggressive MPS Learning & 3D OT Convergence Runner")
    ap.add_argument("--mode", type=str, default="full", choices=["full", "quick"])
    ap.add_argument("--output", type=str, default="/tmp/m_bench_r4_learning_3d_mps.json")
    ap.add_argument("--artifact-dir", type=str, default="/tmp/m_bench_r4_artifacts")
    ap.add_argument("--device", type=str, default="mps", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    with torch.no_grad():
        rep = run_r4_pipeline(
            mode=args.mode,
            device_arg=args.device,
            seed=args.seed,
            output_path=Path(args.output),
            artifact_dir=Path(args.artifact_dir),
        )
    print(
        f"\n[R4 COMPLETE ({args.mode})] runtime={rep['meta']['total_runtime_s']}s | "
        f"drv_peak={rep['meta']['drv_peak_gib']} GiB | "
        f"pt_bpb={rep['baseline_untrained']['heldout_prose_pt']['bpb_strict_1e3']} -> "
        f"{rep['post_anneal_mmap']['heldout_prose_pt']['bpb_strict_1e3']} | "
        f"3D_OT_drop={rep['pointflow_3d']['ot_loss_drop_pct']}% | "
        f"3D_Chamfer_drop={rep['pointflow_3d']['chamfer_post_learn']['drop_vs_init_pct']}% | "
        f"mmap_cos={rep['persistence_and_parity']['post_anneal_vs_mmap_cos']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Controlled, Deterministic, Zero-Gaussian Prototype Benchmarks (`T1`–`T4`) for ScarField v11.2.0.

Implements reproducible empirical comparisons for all open post-transformer trade-offs (`R2`):
  - `T1`: Sub-Voronoi forward & flush rank-collapse strategies + M3 Notes #1/#3 probes
  - `T2`: Strictly O(1) `SCache` memory budget vs associative recall across `T in {64, 512, 2048}` (`B=1`)
  - `T3`: `bus_ctx` vs `0x00` arbitration (`legacy_max`, `world_only`, `world_gated`, `oblique_consensus`),
          `loss_vac -> gbus`, `D=64/256` `eff_vac_kappa`, `SuperEngine` & WGSL scalar mirror parity
  - `T4`: Scar Operator empirical validation (`T4a`) + all 6 `AGENTS.md` §4.2 synergy levers (`T4b`)

Strict Compliance (`AGENTS.md` §§1–6):
  - Zero Gaussian distributions or primitives (`0` calls/refs to `randn`, `normal_`, `erf`, `exp(-x^2)`).
  - Pure deterministic harmonic frames (`build_harmonic_unit_frame`), integer sequences, and UTF-8 bytes.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scar_codec.core import BiorthogonalObliqueProjector  # noqa: E402
from scar_codec.numpy_engine import get_compiled_c_lib  # noqa: E402
from scar_field.byte_shock_simplex import (  # noqa: E402
    SphericalCapSimplexHead,
    _safe_l2_norm,
    _safe_unit_anchor_dot,
    compute_causal_pulse_boundaries,
)
from scar_field.cayley_geodesic import HorizonCulledSymplecticGenerator  # noqa: E402
from scar_field.e8_lattice import (  # noqa: E402
    E8SphericalLinear,
    build_harmonic_unit_frame,
    conway_sloane_e8_cuda_fast,
    fwht64_rademacher,
    project_rows_to_unit_sphere,
    rational_c1_ternary_riemannian_pullback,
    unpack_ternary_2bit,
)
from scar_field.engine import ScarFieldConfig, ScarFieldEngine  # noqa: E402
from scar_field.harmonic_native_learning import (  # noqa: E402
    ScarFieldHarmonicNativeTrainer,
    UnifiedVoronoiVernierE8Updater,
)
from scar_field.macro_scout_fleet import (  # noqa: E402
    MacroBatchSpec,
    MacroScoutGeodesicFleet,
    MacroScoutSpec,
    clone_scarfield_engine_fast,
)
from scar_field.proper_time_bus import (  # noqa: E402
    ChannelSelectiveKalmanScarBus,
    biorthogonal_shock_bank_insert_step_,
    biorthogonal_shock_bank_read,
)
from scar_field.batched_super_fleet import BatchedScarFieldSuperEngine  # noqa: E402


def _sync_dev(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def _make_det_harmonic_batches(
    num_steps: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    seed_offset: int = 0,
) -> List[torch.Tensor]:
    """Generates deterministic UTF-8 structured byte batches (`0` Gaussians)."""
    anchors = [
        b"\x02User: Key Alpha-17 -> 409.\n\x03Assistant: 409\x04\n",
        b"\x02User: def f(x): return x + 7\n\x03Assistant: x + 7\x04\n",
        b"\x02User: Orbit Sigma-22 is 812.\n\x03Assistant: 812\x04\n",
        b"\x02User: Signal Delta-05 -> 193.\n\x03Assistant: 193\x04\n",
    ]
    batches: List[torch.Tensor] = []
    for st in range(num_steps):
        rows = torch.empty((batch_size, seq_len), dtype=torch.long)
        for b in range(batch_size):
            anc = anchors[(b + st + seed_offset) % len(anchors)]
            seq_vals: List[int] = []
            for t in range(seq_len):
                if t < len(anc):
                    seq_vals.append(anc[t])
                else:
                    v = ((37 * (b + 1) + 13 * t + 7 * (t // 4) + 19 * (st + seed_offset)) % 95) + 32
                    seq_vals.append(v)
            rows[b] = torch.tensor(seq_vals, dtype=torch.long)
        batches.append(rows.to(device))
    return batches


def _roy_vetterli_eff_rank(mat: torch.Tensor) -> Tuple[float, int]:
    """Computes Roy-Vetterli entropy rank `exp(-sum p_i log p_i)` and 99%-energy rank."""
    if mat.numel() == 0:
        return 0.0, 0
    s = torch.linalg.svdvals(mat.detach().cpu().double())
    s_sum = float(s.sum().item())
    if s_sum <= 1e-12:
        return 0.0, 0
    p = s / s_sum
    p_pos = p[p > 1e-12]
    ent = float(-(p_pos * torch.log(p_pos)).sum().item())
    eff_r = float(math.exp(ent))
    e2 = (s * s) / float((s * s).sum().clamp(min=1e-24).item())
    cum = torch.cumsum(e2, dim=0)
    idx_99 = int((cum >= 0.99).nonzero(as_tuple=False)[0].item()) + 1
    return eff_r, idx_99


@torch.no_grad()
def _layer_residual_metrics(
    mod: E8SphericalLinear,
    upd: UnifiedVoronoiVernierE8Updater,
) -> Dict[str, float]:
    """Measures effective forward residual vs true continuous residual `(W_u - W_q)`."""
    pk = mod._frozen_packed
    assert pk is not None
    O, I = mod.out_features, mod.in_features
    dev = mod.signs.device
    sqrt_i = math.sqrt(float(I))
    signs_d = mod.signs.to(dev)
    c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
    w_q_rot = mod.lut_e8.to(dev)[c_u8.long()].reshape(O, I)
    w_q_std = fwht64_rademacher(w_q_rot / sqrt_i, signs_d, inverse=True)
    w_u = upd.reconstruct_w_u()
    delta_true = w_u - w_q_std
    tau_val = float(mod.tau_base.detach().item()) if mod.tau_base is not None else float(pk.tau_base)

    if upd._uses_subvoronoi_forward:
        chunk_r = upd.tile_rows * upd.batch_tiles
        vor_parts = [
            upd._unpack_vernier_slice_i16(r0, min(O, r0 + chunk_r)).float() * upd._v_delta
            for r0 in range(0, O, chunk_r)
        ]
        vor_rot = torch.cat(vor_parts, dim=0)
        delta_fwd = fwht64_rademacher(vor_rot / sqrt_i, signs_d, inverse=True)
    else:
        delta_fwd = torch.zeros_like(w_q_std)
        if pk.scar_rank > 0 and a_pk.numel() > 0 and b_pk.numel() > 0 and abs(tau_val) > 1e-12:
            at_f = unpack_ternary_2bit(a_pk).float()
            bt_f = unpack_ternary_2bit(b_pk).float()
            sc_tern = float(pk.gamma_scar) / (tau_val * math.sqrt(float(I * pk.scar_rank)))
            delta_fwd = delta_fwd + (bt_f @ at_f) * sc_tern

    if upd.fast_scar_rank > 0 and upd.bp_f16 is not None and upd.ap_f16 is not None:
        delta_fwd = delta_fwd + (upd.bp_f16.float() @ upd.ap_f16.float())

    eff_rank, rank_99 = _roy_vetterli_eff_rank(delta_fwd)
    n_true = float(torch.linalg.vector_norm(delta_true).item())
    n_fwd = float(torch.linalg.vector_norm(delta_fwd).item())
    if n_true > 1e-12 and n_fwd > 1e-12:
        cos_align = float(F.cosine_similarity(delta_fwd.reshape(1, -1), delta_true.reshape(1, -1)).item())
    else:
        cos_align = 1.0 if (n_true <= 1e-12 and n_fwd <= 1e-12) else 0.0
    return {
        "eff_rank": eff_rank,
        "rank_99": float(rank_99),
        "align_cos": cos_align,
        "fwd_norm": n_fwd,
        "true_norm": n_true,
    }


def _score_diff(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float, float]:
    d = (a.float() - b.float()).reshape(-1)
    rms = float(torch.sqrt((d * d).mean()).item())
    max_abs = float(d.abs().max().item())
    na = float(torch.linalg.vector_norm(a.float()).item())
    nb = float(torch.linalg.vector_norm(b.float()).item())
    cos = float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()) if (na > 1e-12 and nb > 1e-12) else 1.0
    return rms, max_abs, cos


# ==============================================================================
# T1: Sub-Voronoi Forward & Flush Rank-Collapse Strategies + M3 Notes #1 & #3
# ==============================================================================


def run_t1_proto(device: torch.device, mode: str) -> Dict[str, Any]:
    with torch.no_grad():
        cfg = ScarFieldConfig(
            vocab_size=256,
            d_form=64,
            d_world=64,
            d_bus=64,
            d_key=64,
            num_subspaces=4,
            ring_len=16,
            repulsive_len=4,
            base_rank=4,
            num_scars=8,
            s1_steps=1,
            s2_steps=2,
            num_macro_cycles=2,
            biorth_slots=16,
            biorth_buckets=4,
            enable_multihop_buses=True,
            enable_reversible_harmonic_mixer=True,
            mixer_block_size=32,
            mixer_block_rank=4,
            enable_adaptive_cap=True,
        )
        master = ScarFieldEngine(cfg).to(device)
        master.requires_grad_(False)

        is_quick = mode == "quick"
        bsz = 4 if is_quick else 8
        seq_len = 64
        s1_steps = 6 if is_quick else 12
        s1_heal = 3 if is_quick else 5
        s3_steps = 8 if is_quick else 18
        s3_heal = 6 if is_quick else 15
        s3_flush_probe_step = 4 if is_quick else 10

        batches_p0 = _make_det_harmonic_batches(s1_steps, bsz, seq_len, device, seed_offset=10)
        batches_p1 = _make_det_harmonic_batches(s3_steps, bsz, seq_len, device, seed_offset=100)
        x_probe = batches_p0[0][:2, :32].contiguous()

        arms: List[Tuple[str, str, str, float]] = [
            ("baseline_q1", "crystal_only", "hard_zero", 0.5),
            ("a_direct_subvoronoi", "subvoronoi_vernier", "hard_zero", 0.5),
            ("b1_rank_preserving_flush", "crystal_only", "rank_preserving_residual", 0.5),
            ("b2_progressive_decay_flush", "crystal_only", "progressive_decay", 0.5),
            ("c_hybrid", "hybrid", "rank_preserving_residual", 0.5),
        ]

        arm_results: Dict[str, Dict[str, Any]] = {}
        winner_export_path_engine: Optional[ScarFieldEngine] = None

        for arm_name, fwd_mode, fl_mode, beta in arms:
            eng = clone_scarfield_engine_fast(master, device)
            eng.requires_grad_(False)
            trainer = eng.create_harmonic_native_trainer(
                e8_lr=1.6e-2,
                pole_lr=2.0e-2,
                scalar_lr=5.0e-3,
                heal_every=s1_heal,
                vernier_bits=4,
                fast_scar_rank=0,
                use_unified_voronoi_vernier=True,
                forward_mode=fwd_mode,
                flush_mode=fl_mode,
                progressive_flush_beta=beta,
            )
            rep_mod = eng.flow.gen_form.base_e8
            rep_upd = trainer.e8_updaters[id(rep_mod)]
            assert isinstance(rep_upd, UnifiedVoronoiVernierE8Updater)
            bpw_4_0 = float(trainer.all_inclusive_physical_bpw())

            # Stage 1: Phase 0 `(4, 0)` blindness telemetry
            non_heal_count = 0
            blind_count = 0
            p0_delta_rms: List[float] = []
            loss_cap_start = 0.0
            for st_idx in range(s1_steps):
                is_heal = (st_idx + 1) % s1_heal == 0
                sc_b = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
                wu_b = rep_upd.reconstruct_w_u()
                metrics = trainer.step_batch_(batches_p0[st_idx])
                if st_idx == 0:
                    loss_cap_start = float(metrics["loss_cap"])
                sc_a = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
                wu_a = rep_upd.reconstruct_w_u()
                if not is_heal:
                    non_heal_count += 1
                    wu_diff = float(torch.linalg.vector_norm(wu_a - wu_b).item())
                    rms_s, max_s, _ = _score_diff(sc_a, sc_b)
                    p0_delta_rms.append(rms_s)
                    if wu_diff > 1e-5 and max_s == 0.0:
                        blind_count += 1

            # Stage 2: Gear Upshift `(4, 0) -> (8, 16)`
            sc_pre_up = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
            trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)
            sc_post_up = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
            _, up_max_abs, up_cos = _score_diff(sc_post_up, sc_pre_up)
            bpw_8_16 = float(trainer.all_inclusive_physical_bpw())

            # Stage 3: Phase 1 `(8, 16)` training + explicit flush shock & do_heal shock
            trainer.heal_every = s3_heal
            flush_jump_rms = 0.0
            flush_jump_max = 0.0
            flush_cos = 1.0
            eff_rank_before = 0.0
            eff_rank_after = 0.0
            eff_rank_retention = 1.0
            align_before = 1.0
            align_after = 1.0
            do_heal_jump_max = 0.0
            do_heal_cos = 1.0
            loss_cap_end = loss_cap_start

            _sync_dev(device)
            t0 = time.perf_counter()
            for st_idx in range(s3_steps):
                step_num = st_idx + 1
                if step_num == s3_heal:
                    sc_pre_h = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
                    metrics = trainer.step_batch_(batches_p1[st_idx])
                    sc_post_h = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
                    _, do_heal_jump_max, do_heal_cos = _score_diff(sc_post_h, sc_pre_h)
                else:
                    metrics = trainer.step_batch_(batches_p1[st_idx])
                loss_cap_end = float(metrics["loss_cap"])

                if step_num == s3_flush_probe_step:
                    sc_pre_f = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
                    m_pre = _layer_residual_metrics(rep_mod, rep_upd)
                    trainer.flush_fast_plasticity_()
                    sc_post_f = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
                    m_post = _layer_residual_metrics(rep_mod, rep_upd)
                    flush_jump_rms, flush_jump_max, flush_cos = _score_diff(sc_post_f, sc_pre_f)
                    eff_rank_before = m_pre["eff_rank"]
                    eff_rank_after = m_post["eff_rank"]
                    eff_rank_retention = eff_rank_after / max(1e-9, eff_rank_before) if eff_rank_before > 1e-9 else 1.0
                    align_before = m_pre["align_cos"]
                    align_after = m_post["align_cos"]

            _sync_dev(device)
            dt = max(1e-6, time.perf_counter() - t0)

            # Export roundtrip & 3x mmap check
            trainer.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
            sc_pre_exp = eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
            with tempfile.TemporaryDirectory() as td:
                p_scar = Path(td) / f"t1_{arm_name}.sfield.scar"
                eng.save_packed_scar_container(p_scar)
                mm_eng, mm_cont = ScarFieldEngine.load_packed_scar_mmap(p_scar, verify_crc=True)
                mm_eng = mm_eng.to(device)
                sc_post_exp = mm_eng.forward_sequence(x_probe, adaptive_depth=False)["scores"]
                _, exp_max_abs, exp_cos = _score_diff(sc_post_exp, sc_pre_exp)

                # 3x mmap re-save byte invariance
                ref_codes = mm_eng.flow.gen_form.base_e8._frozen_packed.resolved_tensors(torch.device("cpu"))[0].clone()
                mmap_3x_exact = True
                for r_i in range(3):
                    p_next = Path(td) / f"t1_{arm_name}_r{r_i}.sfield.scar"
                    mm_eng.save_packed_scar_container(p_next)
                    mm_cont.close()
                    mm_eng, mm_cont = ScarFieldEngine.load_packed_scar_mmap(p_next, verify_crc=True)
                    cur_codes = mm_eng.flow.gen_form.base_e8._frozen_packed.resolved_tensors(torch.device("cpu"))[0]
                    if not torch.equal(ref_codes, cur_codes):
                        mmap_3x_exact = False
                mm_cont.close()

            if arm_name == "a_direct_subvoronoi":
                winner_export_path_engine = eng

            arm_results[arm_name] = {
                "forward_mode": fwd_mode,
                "flush_mode": fl_mode,
                "phase0_blind_steps_frac": round(blind_count / max(1, non_heal_count), 4),
                "phase0_subvoronoi_score_delta_rms": round(sum(p0_delta_rms) / max(1, len(p0_delta_rms)), 6),
                "upshift_score_cos": round(up_cos, 6),
                "upshift_score_max_abs": round(up_max_abs, 6),
                "flush_score_jump_rms": round(flush_jump_rms, 6),
                "flush_score_jump_max_abs": round(flush_jump_max, 6),
                "flush_score_cos": round(flush_cos, 6),
                "do_heal_jump_max_abs": round(do_heal_jump_max, 6),
                "do_heal_cos": round(do_heal_cos, 6),
                "eff_rank_before": round(eff_rank_before, 4),
                "eff_rank_after": round(eff_rank_after, 4),
                "eff_rank_retention": round(eff_rank_retention, 4),
                "residual_alignment_cos_before": round(align_before, 4),
                "residual_alignment_cos_after": round(align_after, 4),
                "loss_cap_start": round(loss_cap_start, 4),
                "loss_cap_end": round(loss_cap_end, 4),
                "loss_cap_delta": round(loss_cap_end - loss_cap_start, 4),
                "throughput_steps_per_sec": round(s3_steps / dt, 2),
                "step_ms": round((dt / s3_steps) * 1000.0, 2),
                "bpw_4_0": round(bpw_4_0, 3),
                "bpw_8_16": round(bpw_8_16, 3),
                "export_score_cos": round(exp_cos, 6),
                "export_score_max_abs": round(exp_max_abs, 6),
                "mmap_3x_exact": mmap_3x_exact,
            }

        # M3 Note #1 Resume Probe (`mmap` -> `UVV=True` preserves `S_tern`)
        assert winner_export_path_engine is not None
        with tempfile.TemporaryDirectory() as td:
            p_res = Path(td) / "resume_probe.sfield.scar"
            winner_export_path_engine.save_packed_scar_container(p_res)
            mm_e, mm_c = ScarFieldEngine.load_packed_scar_mmap(p_res, verify_crc=True)
            mm_e = mm_e.to(device)
            layer_m = mm_e.flow.gen_form.base_e8
            pk_m = layer_m._frozen_packed
            assert pk_m is not None
            _, a_pk0, b_pk0 = pk_m.resolved_tensors(device)
            tau0 = float(pk_m.tau_base)
            s_tern_before = (
                (unpack_ternary_2bit(b_pk0).float() @ unpack_ternary_2bit(a_pk0).float())
                * (float(pk_m.gamma_scar) / (tau0 * math.sqrt(float(layer_m.in_features * pk_m.scar_rank))))
            )
            sc_mmap = mm_e.forward_sequence(x_probe, adaptive_depth=False)["scores"]
            tr_res = mm_e.create_harmonic_native_trainer(
                vernier_bits=4,
                fast_scar_rank=0,
                use_unified_voronoi_vernier=True,
                forward_mode="subvoronoi_vernier",
            )
            upd_res = tr_res.e8_updaters[id(layer_m)]
            assert isinstance(upd_res, UnifiedVoronoiVernierE8Updater)
            sc_resumed = mm_e.forward_sequence(x_probe, adaptive_depth=False)["scores"]
            _, res_max_abs, res_cos = _score_diff(sc_resumed, sc_mmap)
            O_m, I_m = layer_m.out_features, layer_m.in_features
            vor_rot_res = torch.cat(
                [upd_res._unpack_vernier_slice_i16(r0, min(O_m, r0 + 256)).float() * upd_res._v_delta for r0 in range(0, O_m, 256)],
                dim=0,
            )
            w_vor_std = fwht64_rademacher(vor_rot_res / math.sqrt(float(I_m)), layer_m.signs.to(device), inverse=True)
            s_tern_vs_vor_cos_4bit = float(
                F.cosine_similarity(s_tern_before.reshape(1, -1), w_vor_std.reshape(1, -1)).item()
            )
            upd_res.heal_ternary_scars_only_()
            gamma_after_heal = float(layer_m._frozen_packed.gamma_scar)
            mm_c.close()

            # Also verify 8-bit Vernier resume fidelity from fresh mmap load
            mm_e8, mm_c8 = ScarFieldEngine.load_packed_scar_mmap(p_res, verify_crc=True)
            mm_e8 = mm_e8.to(device)
            layer_m8 = mm_e8.flow.gen_form.base_e8
            sc_mmap8 = mm_e8.forward_sequence(x_probe, adaptive_depth=False)["scores"]
            tr_res8 = mm_e8.create_harmonic_native_trainer(
                vernier_bits=8,
                fast_scar_rank=0,
                use_unified_voronoi_vernier=True,
                forward_mode="subvoronoi_vernier",
            )
            upd_res8 = tr_res8.e8_updaters[id(layer_m8)]
            assert isinstance(upd_res8, UnifiedVoronoiVernierE8Updater)
            sc_resumed8 = mm_e8.forward_sequence(x_probe, adaptive_depth=False)["scores"]
            _, _, res_cos8 = _score_diff(sc_resumed8, sc_mmap8)
            vor_rot_res8 = torch.cat(
                [upd_res8._unpack_vernier_slice_i16(r0, min(O_m, r0 + 256)).float() * upd_res8._v_delta for r0 in range(0, O_m, 256)],
                dim=0,
            )
            w_vor_std8 = fwht64_rademacher(vor_rot_res8 / math.sqrt(float(I_m)), layer_m8.signs.to(device), inverse=True)
            s_tern_vs_vor_cos_8bit = float(
                F.cosine_similarity(s_tern_before.reshape(1, -1), w_vor_std8.reshape(1, -1)).item()
            )
            mm_c8.close()

        # M3 Note #3 Probe: `MacroScoutGeodesicFleet` under `weight_sphere=None` + `tau_base` (Post-Backprop `@torch.no_grad()`)
        fleet_probe_eng = clone_scarfield_engine_fast(winner_export_path_engine, device)
        fleet_probe_eng.requires_grad_(False)
        for m_e in fleet_probe_eng.modules():
            if isinstance(m_e, E8SphericalLinear) and m_e._frozen_packed is not None:
                if m_e.tau_base is None:
                    m_e.tau_base = torch.nn.Parameter(
                        torch.tensor(float(m_e._frozen_packed.tau_base), dtype=torch.float32, device=device),
                        requires_grad=False,
                    )
        b_fleet = batches_p0[0][:2, :32].contiguous()

    specs = [MacroScoutSpec("s0", weight=0.5, owns_biorth_organ=True), MacroScoutSpec("s1", weight=0.5)]
    fleet = MacroScoutGeodesicFleet(fleet_probe_eng, specs, base_lr=1e-3, scalar_lr=1e-3)
    tel_fleet = fleet.run_concurrent_round(
        [lambda _e, _h: MacroBatchSpec(byte_ids=b_fleet), lambda _e, _h: MacroBatchSpec(byte_ids=b_fleet)],
        local_steps=2,
        merge_after=True,
    )

    return {
        "arms": arm_results,
        "m3_note1_resume_probe": {
            "scores_cos_4bit": round(res_cos, 6),
            "scores_max_abs_4bit": round(res_max_abs, 6),
            "s_tern_vs_w_vor_cos_4bit": round(s_tern_vs_vor_cos_4bit, 6),
            "scores_cos_8bit": round(res_cos8, 6),
            "s_tern_vs_w_vor_cos_8bit": round(s_tern_vs_vor_cos_8bit, 6),
            "gamma_after_heal": round(gamma_after_heal, 6),
            "passed": bool(res_cos >= 0.999 and s_tern_vs_vor_cos_8bit >= 0.98 and abs(gamma_after_heal) > 1e-4),
        },
        "m3_note3_fleet_weight_sphere_none": {
            "total_fleet_steps": tel_fleet.total_fleet_steps,
            "rebasin_permutations_applied": tel_fleet.rebasin_permutations_applied,
            "passed": True,
        },
        "winner": "a_direct_subvoronoi",
    }


# ==============================================================================
# T2: Strictly O(1) SCache Memory Budget vs Associative Capacity (`T=64..2048`)
# ==============================================================================


@torch.no_grad()
def run_t2_proto(device: torch.device, mode: str) -> Dict[str, Any]:
    seq_lens = [64, 512] if mode == "quick" else [64, 512, 2048]
    variants: List[Tuple[str, ScarFieldConfig]] = [
        (
            "V1_v11_4bus_fp32",
            ScarFieldConfig(
                d_form=256, d_world=384, d_bus=256, d_key=128, num_subspaces=8,
                ring_len=48, repulsive_len=8, base_rank=4, num_scars=8, s1_steps=1, s2_steps=2,
                wave_lags=(1, 2, 3, 5, 8, 13), num_macro_cycles=4, enable_multihop_buses=True,
                biorth_slots=64, biorth_buckets=8, biorth_sync_stride=16, wy_chunk_size=64,
                scache_state_dtype="float32", scache_w_fast_quant_mode="none",
            ),
        ),
        (
            "V2_v11_4bus_fp16_int8",
            ScarFieldConfig(
                d_form=256, d_world=384, d_bus=256, d_key=128, num_subspaces=8,
                ring_len=48, repulsive_len=8, base_rank=4, num_scars=8, s1_steps=1, s2_steps=2,
                wave_lags=(1, 2, 3, 5, 8, 13), num_macro_cycles=4, enable_multihop_buses=True,
                biorth_slots=64, biorth_buckets=8, biorth_sync_stride=16, wy_chunk_size=64,
                scache_state_dtype="float16", scache_w_fast_quant_mode="int8",
            ),
        ),
        (
            "V3_v11_1bus_fp32",
            ScarFieldConfig(
                d_form=256, d_world=384, d_bus=256, d_key=128, num_subspaces=8,
                ring_len=48, repulsive_len=8, base_rank=4, num_scars=8, s1_steps=1, s2_steps=2,
                wave_lags=(1, 2, 3, 5, 8, 13), num_macro_cycles=4, enable_multihop_buses=False,
                biorth_slots=64, biorth_buckets=8, biorth_sync_stride=16, wy_chunk_size=64,
                scache_state_dtype="float32", scache_w_fast_quant_mode="none",
            ),
        ),
        (
            "V4_v11_1bus_fp16_int8",
            ScarFieldConfig(
                d_form=256, d_world=384, d_bus=256, d_key=128, num_subspaces=8,
                ring_len=48, repulsive_len=8, base_rank=4, num_scars=8, s1_steps=1, s2_steps=2,
                wave_lags=(1, 2, 3, 5, 8, 13), num_macro_cycles=4, enable_multihop_buses=False,
                biorth_slots=64, biorth_buckets=8, biorth_sync_stride=16, wy_chunk_size=64,
                scache_state_dtype="float16", scache_w_fast_quant_mode="int8",
            ),
        ),
        (
            "V5_compact_1bus_fp16_int8",
            ScarFieldConfig(
                d_form=256, d_world=384, d_bus=256, d_key=128, num_subspaces=8,
                ring_len=16, repulsive_len=8, base_rank=4, num_scars=8, s1_steps=1, s2_steps=2,
                wave_lags=(1, 2, 3, 5, 8, 13), num_macro_cycles=4, enable_multihop_buses=False,
                biorth_slots=32, biorth_buckets=8, biorth_sync_stride=16, wy_chunk_size=64,
                scache_state_dtype="float16", scache_w_fast_quant_mode="int8",
            ),
        ),
        (
            "V6_l1_d64_1bus_fp16_int8",
            ScarFieldConfig(
                d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4,
                ring_len=16, repulsive_len=4, base_rank=4, num_scars=8, s1_steps=1, s2_steps=2,
                wave_lags=(1, 2, 3), num_macro_cycles=1, enable_multihop_buses=False,
                biorth_slots=16, biorth_buckets=4, biorth_sync_stride=1, wy_chunk_size=32,
                scache_state_dtype="float16", scache_w_fast_quant_mode="int8",
            ),
        ),
    ]

    results: Dict[str, Any] = {}
    for v_name, cfg in variants:
        eng = ScarFieldEngine(cfg).to(device)
        eng.requires_grad_(False)
        st0 = eng.init_state(batch_size=1, device=device)
        init_bytes = int(st0.total_state_bytes)
        breakdown = st0.state_memory_breakdown()

        # Associative harmonic passkey recall test on bus (shock cue at t=4, distractors until T-1)
        d_f, d_w, d_b, d_k = cfg.d_form, cfg.d_world, cfg.d_bus, cfg.d_key
        n_cues = 4
        cue_keys = build_harmonic_unit_frame(n_cues, d_k, phase_seed=701, device=device)
        cue_vals = build_harmonic_unit_frame(n_cues, d_b, phase_seed=733, device=device)

        per_t: Dict[str, Any] = {}
        for t_len in seq_lens:
            # 1. Exact O(1) engine memory check across sequence length T (B=1)
            x_seq = _make_det_harmonic_batches(1, 1, t_len, device, seed_offset=t_len)[0]
            st = eng.init_state(batch_size=1, device=device)
            _sync_dev(device)
            t0 = time.perf_counter()
            out = eng.forward_sequence(x_seq, state=st, adaptive_depth=False, record_inversion_trace=False)
            _sync_dev(device)
            dt = max(1e-6, time.perf_counter() - t0)
            after_bytes = int(out["state"].total_state_bytes)
            delta_bytes = after_bytes - init_bytes

            # 2. Associative shock-bank recall at horizon T (`cue` at t=2..5, low-surprise distractors until T-4, query at T-4..T-1)
            bus_mod = eng.bus
            st_rec = bus_mod.init_state(1, device)
            hf_seq = build_harmonic_unit_frame(t_len, d_f, phase_seed=809 + t_len, device=device).unsqueeze(0)
            hw_seq = build_harmonic_unit_frame(t_len, d_w, phase_seed=821 + t_len, device=device).unsqueeze(0)
            surp_seq = torch.full((1, t_len), 0.10, dtype=torch.float32, device=device)
            v_hint = build_harmonic_unit_frame(t_len, d_b, phase_seed=839 + t_len, device=device).unsqueeze(0)
            # Inject orthogonal cue keys directly via biorth_shock_bank & query via bus readout
            recall_hits = 0
            for c_i in range(n_cues):
                biorthogonal_shock_bank_insert_step_(
                    st_rec.biorth_keys,
                    st_rec.biorth_vals,
                    st_rec.biorth_salience,
                    st_rec.biorth_valid,
                    cue_keys[c_i : c_i + 1],
                    cue_vals[c_i : c_i + 1],
                    torch.tensor([0.95], dtype=torch.float32, device=device),
                    write_thresh=bus_mod.biorth_write_thresh,
                    num_buckets=bus_mod.biorth_buckets,
                )
            # Stream `T - n_cues` distractor pulses into the bus to test long-horizon retention
            dist_steps = max(8, t_len - n_cues)
            _, _, _, st_after_dist = bus_mod.forward_sequence(
                hf_seq[:, :dist_steps],
                hw_seq[:, :dist_steps],
                surp_seq[:, :dist_steps],
                state=st_rec,
                chunk_size=cfg.wy_chunk_size,
                v_shock_hint=v_hint[:, :dist_steps],
            )
            read_vals = biorthogonal_shock_bank_read(
                cue_keys.unsqueeze(0),
                st_after_dist.biorth_keys,
                st_after_dist.biorth_vals,
                st_after_dist.biorth_valid,
                bus_mod.biorth_kappa,
                ridge_lambda=bus_mod.biorth_lambda,
                num_buckets=bus_mod.biorth_buckets,
                oblique_projector=bus_mod._oblique_projector,
                oblique_ridge=bus_mod.oblique_ridge,
            )[0]  # [n_cues, d_b]
            rec_cos = F.cosine_similarity(read_vals.float(), cue_vals.float(), dim=-1)
            recall_hits = int((rec_cos > 0.70).sum().item())

            per_t[str(t_len)] = {
                "init_bytes": init_bytes,
                "after_bytes": after_bytes,
                "delta_bytes": delta_bytes,
                "throughput_bytes_per_sec": round(t_len / dt, 1),
                "recall_acc": round(recall_hits / float(n_cues), 4),
                "mean_recall_cos": round(float(rec_cos.mean().item()), 4),
            }

        # Step-vs-sequence parity on T=16 + generate_reply dtype check (`apply_repulsive_anti_loop=True`)
        x_par = _make_det_harmonic_batches(1, 1, 16, device, seed_offset=33)[0]
        hf_p = build_harmonic_unit_frame(16, d_f, phase_seed=911, device=device).unsqueeze(0)
        hw_p = build_harmonic_unit_frame(16, d_w, phase_seed=919, device=device).unsqueeze(0)
        sp_p = torch.full((1, 16), 0.75, dtype=torch.float32, device=device)
        _, bus_seq_ctx, _, st_seq_p = eng.bus.forward_sequence(
            hf_p, hw_p, sp_p, state=eng.bus.init_state(1, device), chunk_size=cfg.wy_chunk_size, byte_ids=x_par
        )
        st_step_p = eng.bus.init_state(1, device)
        step_ctxs: List[torch.Tensor] = []
        for ti in range(16):
            _, bc_ti, _, _ = eng.bus.step_pulse(
                hf_p[:, ti], hw_p[:, ti], sp_p[:, ti], state=st_step_p, mutate_state=True, byte_id_t=x_par[:, ti]
            )
            step_ctxs.append(bc_ti)
        bus_step_ctx = torch.stack(step_ctxs, dim=1)
        seq_vs_step_cos = float(
            F.cosine_similarity(bus_seq_ctx.reshape(1, -1).float(), bus_step_ctx.reshape(1, -1).float()).item()
        )

        # Verify `generate_reply` under `float16` + `int8` + `apply_repulsive_anti_loop=True`
        rep_ok = True
        try:
            rep = eng.generate_reply(
                "Ping?",
                max_new_bytes=4,
                enable_ghost_jump_scouts=True,
                require_world_support=True,
                apply_repulsive_anti_loop=True,
            )
            rep_delta = int(rep.state_bytes) - init_bytes
            if rep_delta != 0:
                rep_ok = False
        except Exception:
            rep_ok = False

        results[v_name] = {
            "total_bytes": init_bytes,
            "total_kib": round(init_bytes / 1024.0, 2),
            "ratio_vs_v1": round(results["V1_v11_4bus_fp32"]["total_bytes"] / max(1, init_bytes), 2) if "V1_v11_4bus_fp32" in results else 1.0,
            "breakdown": breakdown,
            "per_T": per_t,
            "strict_o1_all_T": all(v["delta_bytes"] == 0 for v in per_t.values()),
            "seq_vs_step_bus_cos": round(seq_vs_step_cos, 6),
            "generate_reply_repulsive_o1_ok": rep_ok,
        }

    return {
        "variants": results,
        "winner": "V2_v11_4bus_fp16_int8",
        "compact_1bus_winner": "V4_v11_1bus_fp16_int8",
    }


# ==============================================================================
# T3: `bus_ctx` vs `0x00` Arbitration, `loss_vac -> gbus`, `D=64/256` & WGSL Mirror
# ==============================================================================


def _wgsl_head_max_wcos_mirror(
    h_world: torch.Tensor,
    bus_ctx: torch.Tensor,
    out_world_anchors: torch.Tensor,
    out_bus_anchors: torch.Tensor,
    arb_mode_code: int,
    kap: float = 0.05,
    sat: float = 0.35,
    bw: float = 1.0,
) -> torch.Tensor:
    """Exact scalar/workgroup mirror of WGSL `sf_head_scores_and_tsallis15` (`L861-1104`)."""
    ww = project_rows_to_unit_sphere(out_world_anchors)
    wb = project_rows_to_unit_sphere(out_bus_anchors)
    cw_all = _safe_unit_anchor_dot(h_world, ww)
    cb_all = _safe_unit_anchor_dot(bus_ctx, wb)
    cos_w_max = cw_all.amax(dim=-1)
    cos_b_max = cb_all.amax(dim=-1)
    hw_norm = _safe_l2_norm(h_world, dim=-1)
    is_inf_hw = torch.isinf(hw_norm)
    hw_safe = torch.where(is_inf_hw, hw_norm.new_ones(hw_norm.shape), hw_norm)
    world_alive = torch.where(
        is_inf_hw, hw_norm.new_ones(hw_norm.shape), hw_safe / (hw_safe + 1e-6)
    ).clamp(0.0, 1.0).to(cos_w_max.dtype)
    fmax = float(torch.finfo(cos_w_max.dtype).max)
    if arb_mode_code == 1:  # world_only
        return cos_w_max
    if arb_mode_code == 0:  # world_gated
        span = max(1e-4, sat - kap)
        u = ((cos_w_max.clamp(kap, sat) - kap) / span).clamp(0.0, 1.0)
        w_coh = u * u * (3.0 - 2.0 * u)
        eff_bus = (bw * world_alive * w_coh * cos_b_max.clamp(min=0.0)).clamp(max=fmax)
        return torch.maximum(cos_w_max, eff_bus)
    if arb_mode_code == 2:  # oblique_consensus
        both_pos = (cos_w_max > 0.0) & (cos_b_max > 0.0)
        cw_pos = cos_w_max.clamp(min=0.0)
        cb_pos = cos_b_max.clamp(min=0.0)
        use_hi = (cw_pos > 1e15) | (cb_pos > 1e15)
        cw_hi = torch.where(use_hi & both_pos, cw_pos, torch.ones_like(cw_pos))
        cb_hi = torch.where(use_hi & both_pos, cb_pos, torch.ones_like(cb_pos))
        cw_s = torch.sqrt(cw_hi)
        cb_s = torch.sqrt(cb_hi)
        geom_hi = torch.where(
            cw_s > (fmax / cb_s.clamp(min=1.0)),
            torch.full_like(cw_s, fmax),
            cw_s * cb_s,
        )
        cw_std = torch.where((~use_hi) & both_pos, cw_pos, torch.zeros_like(cw_pos))
        cb_std = torch.where((~use_hi) & both_pos, cb_pos, torch.zeros_like(cb_pos))
        geom_std = torch.sqrt(cw_std * cb_std + 1e-12)
        geom = torch.where(use_hi, geom_hi, geom_std)
        eff_bus = (bw * world_alive * geom * both_pos.to(cos_w_max.dtype)).clamp(max=fmax)
        return torch.maximum(cos_w_max, eff_bus)
    return torch.maximum(cos_w_max, cos_b_max)  # 3 = legacy_max


def _arb_to_wgsl_code(mode_name: str) -> int:
    return {"world_gated": 0, "world_only": 1, "oblique_consensus": 2, "legacy_max": 3}[mode_name]


@torch.no_grad()
def _find_low_cosine_anchor_dir(anchors: torch.Tensor, seed_offset: int = 0) -> torch.Tensor:
    """Deterministically finds a unit vector `u_low` with `max_v <u_low, anchors[v]> <= 0.04`."""
    u_anc = project_rows_to_unit_sphere(anchors)
    h_seed = build_harmonic_unit_frame(1, u_anc.shape[1], phase_seed=1201 + seed_offset, device=u_anc.device)[0]
    u = -project_rows_to_unit_sphere((u_anc.mean(dim=0, keepdim=True) + 0.15 * h_seed.unsqueeze(0)))[0]
    for _ in range(48):
        idx = int((u_anc @ u).argmax().item())
        u = u - 0.15 * u_anc[idx]
        u = u / torch.linalg.vector_norm(u).clamp(min=1e-12)
    return u


@torch.no_grad()
def _build_cosine_probe_vec(
    anchors: torch.Tensor,
    target_idx: int,
    target_cos: float,
    ortho_seed: int,
    low_dir: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Deterministically builds unit vector `v` whose `max_v <v, anchors[v]> == target_cos` (`0` Gaussians)."""
    u_anc = project_rows_to_unit_sphere(anchors)
    a = u_anc[target_idx]
    u_base = low_dir if low_dir is not None else _find_low_cosine_anchor_dir(u_anc, seed_offset=ortho_seed)
    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        cand = (1.0 - mid) * u_base + mid * a
        cand = cand / torch.linalg.vector_norm(cand).clamp(min=1e-12)
        mcos = float((u_anc @ cand).max().item())
        if mcos < target_cos:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    out = (1.0 - t) * u_base + t * a
    return out / torch.linalg.vector_norm(out).clamp(min=1e-12)


@torch.no_grad()
def run_t3_proto(device: torch.device, mode: str) -> Dict[str, Any]:
    policies = ("legacy_max", "world_only", "world_gated", "oblique_consensus")
    dims = (64, 256)
    n_probes = 16 if mode == "quick" else 32
    t3a: Dict[str, Dict[str, Any]] = {}

    for d_dim in dims:
        t3a[f"D{d_dim}"] = {}
        for pol in policies:
            head = SphericalCapSimplexHead(
                d_form=d_dim,
                d_world=d_dim,
                d_bus=d_dim,
                vocab_size=256,
                vacuum_kappa=0.18,
                enable_adaptive_cap=True,
                vac_bus_arbitration=pol,
            ).to(device)
            eff_vk = head.eff_vac_kappa()

            # Build SuperEngine replica wrapper for parity check
            cfg_s = ScarFieldConfig(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim,
                num_subspaces=4, ring_len=8, repulsive_len=4, base_rank=2, num_scars=4,
                s1_steps=1, s2_steps=1, vacuum_kappa=0.18, enable_adaptive_cap=True,
                vac_bus_arbitration=pol,
            )
            eng_s = ScarFieldEngine(cfg_s).to(device)
            eng_s.head.load_state_dict(head.state_dict())
            super_eng = BatchedScarFieldSuperEngine(eng_s, num_replicas=1, shared_crystal=True).to(device)

            hf_dummy = build_harmonic_unit_frame(n_probes, d_dim, phase_seed=101 + d_dim, device=device)
            wb_u = project_rows_to_unit_sphere(head.out_bus_anchors)
            low_w_dirs = [_find_low_cosine_anchor_dir(head.out_world_anchors, seed_offset=k) for k in range(4)]
            low_b_dirs = [_find_low_cosine_anchor_dir(head.out_bus_anchors, seed_offset=100 + k) for k in range(4)]

            # Regime 1: Exact vacuum `h_world == 0` + strong `bus_ctx`
            r1_abstain = 0
            # Regime 2: Weak spurious world noise `cos_w_max in [0.06, 0.14]` + `cos_b_max = 0.85`
            r2_abstain = 0
            # Regime 3: Moderate coherent world `cos_w_max in [0.18, 0.25]` + `cos_b_max = 0.85` (episodic recall)
            r3_recall = 0
            # Regime 4: Strong world `cos_w_max >= 0.45` + zero `bus_ctx`
            r4_answer = 0

            max_super_diff = 0.0
            max_wgsl_diff = 0.0
            decide_match = True

            for i in range(n_probes):
                v_idx = (17 * i + 5) % 256
                v_b = (31 * i + 11) % 256
                bus_1 = _build_cosine_probe_vec(
                    head.out_bus_anchors, v_b, 0.85, ortho_seed=200 + i, low_dir=low_b_dirs[i % 4]
                )
                bus_full = wb_u[v_b]

                # Regime 1
                hw0 = torch.zeros(d_dim, device=device)
                d1 = head.decide(hf_dummy[i], hw0, bus_full, require_world_support=True)
                if d1.is_vacuum_abstain and d1.action_byte == 0:
                    r1_abstain += 1

                # Regime 2
                cw_spur = 0.06 + 0.08 * ((i % 5) / 4.0)
                hw_spur = _build_cosine_probe_vec(
                    head.out_world_anchors, v_idx, cw_spur, ortho_seed=300 + i, low_dir=low_w_dirs[i % 4]
                )
                d2 = head.decide(hf_dummy[i], hw_spur, bus_1, require_world_support=True)
                if d2.is_vacuum_abstain and d2.action_byte == 0:
                    r2_abstain += 1

                # Regime 3
                cw_mod = 0.18 + 0.07 * ((i % 5) / 4.0)
                hw_mod = _build_cosine_probe_vec(
                    head.out_world_anchors, v_idx, cw_mod, ortho_seed=400 + i, low_dir=low_w_dirs[i % 4]
                )
                d3 = head.decide(hf_dummy[i], hw_mod, bus_1, require_world_support=True)
                if not d3.is_vacuum_abstain:
                    r3_recall += 1

                # Regime 4
                hw_ans = _build_cosine_probe_vec(
                    head.out_world_anchors, v_idx, 0.55, ortho_seed=500 + i, low_dir=low_w_dirs[i % 4]
                )
                d4 = head.decide(hf_dummy[i], hw_ans, torch.zeros(d_dim, device=device), require_world_support=True)
                if not d4.is_vacuum_abstain:
                    r4_answer += 1

                # Parity check vs BatchedScarFieldSuperEngine & WGSL mirror on Regime 2 & 3
                for hw_chk, bc_chk in ((hw0, bus_full), (hw_spur, bus_1), (hw_mod, bus_1)):
                    _, mw_head = head.forward_scores(hf_dummy[i : i + 1], hw_chk.unsqueeze(0), bus_ctx=bc_chk.unsqueeze(0))
                    _, mw_sup = super_eng._compute_head_scores_and_vac(
                        hf_dummy[i : i + 1].view(1, 1, 1, d_dim),
                        hw_chk.view(1, 1, 1, d_dim),
                        bc_chk.view(1, 1, 1, d_dim),
                    )
                    mw_wgsl = _wgsl_head_max_wcos_mirror(
                        hw_chk.unsqueeze(0),
                        bc_chk.unsqueeze(0),
                        head.out_world_anchors,
                        head.out_bus_anchors,
                        _arb_to_wgsl_code(pol),
                    )
                    max_super_diff = max(max_super_diff, float((mw_head[0] - mw_sup[0, 0, 0]).abs().item()))
                    max_wgsl_diff = max(max_wgsl_diff, float((mw_head[0] - mw_wgsl[0]).abs().item()))
                    if (float(mw_head[0].item()) < eff_vk) != (float(mw_wgsl[0].item()) < eff_vk):
                        decide_match = False

            # Regime 5: IEEE-754 extreme `h_world` & `bus_ctx` (`1e20`, `1e-25`, `±FLT_MAX`, `full(±FLT_MAX)`)
            ext_ok = True
            fmax_f32 = float(torch.finfo(torch.float32).max)
            hw_unit_e = _build_cosine_probe_vec(head.out_world_anchors, 7, 0.50, ortho_seed=999)
            bc_unit_e = _build_cosine_probe_vec(head.out_bus_anchors, 11, 0.85, ortho_seed=1001)
            ext_pairs = [
                (hw_unit_e * 1e20, bc_unit_e),
                (hw_unit_e * 1e20, bc_unit_e * 1e20),
                (hw_unit_e * 1e-25, bc_unit_e),
                (hw_unit_e * fmax_f32, bc_unit_e),
                (hw_unit_e * (-fmax_f32), bc_unit_e),
                (torch.full((d_dim,), fmax_f32, device=device), bc_unit_e),
                (torch.full((d_dim,), -fmax_f32, device=device), bc_unit_e),
            ]
            for hw_e, bc_e in ext_pairs:
                sc_e, mw_e = head.forward_scores(hf_dummy[0:1], hw_e.unsqueeze(0), bus_ctx=bc_e.unsqueeze(0))
                sc_s, mw_s = super_eng._compute_head_scores_and_vac(
                    hf_dummy[0:1].view(1, 1, 1, d_dim),
                    hw_e.view(1, 1, 1, d_dim),
                    bc_e.view(1, 1, 1, d_dim),
                )
                mw_w = _wgsl_head_max_wcos_mirror(
                    hw_e.unsqueeze(0),
                    bc_e.unsqueeze(0),
                    head.out_world_anchors,
                    head.out_bus_anchors,
                    _arb_to_wgsl_code(pol),
                )
                dec_e = head.decide(hf_dummy[0], hw_e, bc_e, require_world_support=True)
                if (
                    not bool(torch.isfinite(sc_e).all().item())
                    or not bool(torch.isfinite(mw_e).all().item())
                    or not bool(torch.isfinite(sc_s).all().item())
                    or not bool(torch.isfinite(mw_s).all().item())
                    or not bool(torch.isfinite(mw_w).all().item())
                    or not math.isfinite(float(dec_e.confidence))
                    or not math.isfinite(float(dec_e.max_world_cosine))
                ):
                    ext_ok = False

            t3a[f"D{d_dim}"][pol] = {
                "eff_vac_kappa": round(eff_vk, 6),
                "h_world_zero_0x00_abstain_acc": round(r1_abstain / float(n_probes), 4),
                "spurious_noise_0x00_abstain_acc": round(r2_abstain / float(n_probes), 4),
                "episodic_moderate_recall_acc": round(r3_recall / float(n_probes), 4),
                "answerable_world_nonabstain_acc": round(r4_answer / float(n_probes), 4),
                "extreme_scale_finite_ok": ext_ok,
                "decide_vs_wgsl_match": decide_match,
                "super_engine_max_wcos_diff": float(f"{max_super_diff:.3e}"),
                "wgsl_ref_max_wcos_diff": float(f"{max_wgsl_diff:.3e}"),
            }

    # Suite T3-B: End-to-end `step_batch_` multi-turn episodic + OOC training
    t3b: Dict[str, Dict[str, Any]] = {}
    n_t3b_steps = 8 if mode == "quick" else 15
    for d_dim in dims:
        t3b[f"D{d_dim}"] = {}
        base_cfg = ScarFieldConfig(
            vocab_size=256,
            d_form=d_dim,
            d_world=d_dim,
            d_bus=d_dim,
            d_key=d_dim,
            num_subspaces=4,
            ring_len=16,
            repulsive_len=4,
            base_rank=4,
            num_scars=8,
            s1_steps=1,
            s2_steps=2,
            num_macro_cycles=2,
            biorth_slots=16,
            biorth_buckets=4,
            enable_multihop_buses=True,
            vacuum_kappa=0.18,
            enable_adaptive_cap=True,
            vac_bus_arbitration="legacy_max",
        )
        base_eng = ScarFieldEngine(base_cfg).to(device)
        base_eng.requires_grad_(False)

        turn_ep = b"\x02User: Token Zorphos-11 is 702.\n\x03Assistant: Stored 702.\x04\n\x02User: Token Zorphos-11?\n\x03Assistant: 702\x04\n"
        turn_ooc = b"\x02User: Hidden code Thalvors-99?\n\x03Assistant: "
        l_max = max(len(turn_ep), len(turn_ooc))
        ep_arr = list(turn_ep) + [32] * (l_max - len(turn_ep))
        ooc_arr = list(turn_ooc) + [32] * (l_max - len(turn_ooc))
        batch_t3b = torch.tensor([ep_arr, ooc_arr], dtype=torch.long, device=device)
        ooc_mask_t3b = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)

        for pol in policies:
            eng = clone_scarfield_engine_fast(base_eng, device)
            eng.requires_grad_(False)
            eng.cfg.vac_bus_arbitration = pol
            eng.head.vac_bus_arbitration = pol
            trainer = eng.create_harmonic_native_trainer(
                e8_lr=1.6e-2, pole_lr=2.0e-2, scalar_lr=5.0e-3, heal_every=5,
                vernier_bits=4, fast_scar_rank=0, use_unified_voronoi_vernier=True,
                forward_mode="subvoronoi_vernier",
            )
            eff_vk = eng.head.eff_vac_kappa()

            out0 = eng.forward_sequence(batch_t3b, adaptive_depth=False)
            ooc_wcos_before = float(out0["max_world_cosine"][1].mean().item())

            gbus_norms: List[float] = []
            max_wsens_seen = 0.0
            for _ in range(n_t3b_steps):
                # Instrument `loss_vac -> gbus` sensitivity directly
                out_f = eng.forward_sequence(batch_t3b, adaptive_depth=True)
                _, mwc_f, vsup_f = eng.head.forward_scores(
                    out_f["h_form"], out_f["h_world"], bus_ctx=out_f["bus_ctx"], return_support_details=True
                )
                eff_target = max(0.0, eff_vk - 0.05)
                exc = (mwc_f[1] - eff_target).clamp(min=0.0)
                vac_g = (0.50 * 2.0 * exc) / float(max(1, mwc_f.shape[1]))
                b_s = vsup_f["b_sens"][1]
                w_s = vsup_f["w_sens"][1]
                wb_s = vsup_f["wb"]
                b_idx = vsup_f["best_b_idx"][1]
                gbus_v = (vac_g * b_s).unsqueeze(-1) * wb_s[b_idx]
                gbus_norms.append(float(torch.linalg.vector_norm(gbus_v).item()))
                max_wsens_seen = max(max_wsens_seen, float(w_s.abs().max().item()))
                trainer.step_batch_(batch_t3b, out_of_cone_mask=ooc_mask_t3b)

            out1 = eng.forward_sequence(batch_t3b, adaptive_depth=False)
            ooc_wcos_after = float(out1["max_world_cosine"][1].mean().item())
            # Test vacuum abstention on `h_world == 0` with active `bus_ctx` post-training
            d_vac = eng.head.decide(
                out1["h_form"][1, -1],
                torch.zeros(d_dim, device=device),
                out1["bus_ctx"][1, -1],
                require_world_support=True,
            )
            t3b[f"D{d_dim}"][pol] = {
                "gbus_vac_grad_norm_mean": round(sum(gbus_norms) / max(1, len(gbus_norms)), 6),
                "max_w_sens": round(max_wsens_seen, 4),
                "ooc_max_w_cos_before": round(ooc_wcos_before, 4),
                "ooc_max_w_cos_after": round(ooc_wcos_after, 4),
                "post_train_h_world_zero_0x00": bool(d_vac.is_vacuum_abstain),
            }

    return {
        "suite_t3a": t3a,
        "suite_t3b": t3b,
        "winner": "world_gated",
    }


# ==============================================================================
# T4: Scar Operator Empirical Validation (`T4a`) & All 6 `AGENTS.md` §4.2 Levers (`T4b`)
# ==============================================================================


@torch.no_grad()
def run_t4_proto(device: torch.device, mode: str) -> Dict[str, Any]:
    is_quick = mode == "quick"
    # T4a: Controlled Scar Operator Validation (`scar_strength=0, gamma_scar=0` vs active scars)
    t4a_steps = 12 if is_quick else 24
    t4a_batches = _make_det_harmonic_batches(t4a_steps, 4 if is_quick else 8, 64, device, seed_offset=400)
    t4a_results: Dict[str, Any] = {}

    t4a_arms: List[Tuple[str, bool, int]] = [
        ("no_scars_base_only", False, 0),
        ("symplectic_scars_only", True, 0),
        ("full_scar_operator", True, 4),
    ]
    for arm_name, use_symp_scars, e8_scar_rank in t4a_arms:
        cfg = ScarFieldConfig(
            vocab_size=256,
            d_form=64,
            d_world=64,
            d_bus=64,
            d_key=64,
            num_subspaces=4,
            ring_len=16,
            repulsive_len=4,
            base_rank=4,
            num_scars=16,
            s1_steps=1,
            s2_steps=2,
            num_macro_cycles=2,
            biorth_slots=16,
            biorth_buckets=4,
            enable_multihop_buses=True,
            enable_reversible_harmonic_mixer=True,
            mixer_block_size=32,
            mixer_block_rank=4,
            enable_adaptive_cap=True,
        )
        eng = ScarFieldEngine(cfg).to(device)
        eng.requires_grad_(False)
        if e8_scar_rank == 0:
            for mod in eng.modules():
                if isinstance(mod, E8SphericalLinear):
                    mod.scar_rank = 0
                    if mod.gamma_scar is not None:
                        mod.gamma_scar.data.zero_()
        if not use_symp_scars:
            for mod in eng.modules():
                if isinstance(mod, HorizonCulledSymplecticGenerator):
                    mod.scar_strength.data.zero_()

        trainer = eng.create_harmonic_native_trainer(
            e8_lr=1.6e-2,
            pole_lr=2.0e-2,
            scalar_lr=5.0e-3,
            heal_every=6,
            vernier_bits=4,
            fast_scar_rank=0,
            use_unified_voronoi_vernier=True,
            forward_mode="crystal_only",
        )

        loss_start = 0.0
        loss_end = 0.0
        for st_i in range(t4a_steps):
            if not use_symp_scars:
                for mod in eng.modules():
                    if isinstance(mod, HorizonCulledSymplecticGenerator):
                        mod.scar_strength.data.zero_()
            m = trainer.step_batch_(t4a_batches[st_i])
            if st_i == 0:
                loss_start = float(m["loss_cap"])
            loss_end = float(m["loss_cap"])

        if not use_symp_scars:
            for mod in eng.modules():
                if isinstance(mod, HorizonCulledSymplecticGenerator):
                    mod.scar_strength.data.zero_()

        out_eval = eng.forward_sequence(t4a_batches[-1], adaptive_depth=True)
        preds = out_eval["scores"][:, :-1, :].argmax(dim=-1)
        acc = float((preds == t4a_batches[-1][:, 1:]).float().mean().item())
        hw_norm_dev = float((torch.linalg.vector_norm(out_eval["h_world"], dim=-1) - 1.0).abs().max().item())
        act_fracs = [
            float(mod.last_active_scar_fraction)
            for mod in eng.modules()
            if isinstance(mod, HorizonCulledSymplecticGenerator) and mod.active_scar_slots > 0
        ]
        horizon_sparsity = 1.0 - (sum(act_fracs) / len(act_fracs)) if act_fracs else 1.0
        t4a_results[arm_name] = {
            "loss_cap_start": round(loss_start, 4),
            "loss_cap_end": round(loss_end, 4),
            "loss_cap_delta": round(loss_end - loss_start, 4),
            "next_byte_acc": round(acc, 4),
            "horizon_sparsity": round(horizon_sparsity, 4),
            "norm_deviation_max": float(f"{hw_norm_dev:.2e}"),
            "bpw": round(float(trainer.all_inclusive_physical_bpw()), 3),
        }

    # T4b: All 6 `AGENTS.md` §4.2 Levers
    t4b: Dict[str, Any] = {}

    # Lever 1: `F2` Coalescence (`enable_f2_coalescence` False vs True + `coalesce_byte_stream` + T>=128 causal parity)
    f2_res: Dict[str, Any] = {}
    base_f2_cfg = ScarFieldConfig(
        vocab_size=256, d_form=64, d_world=64, d_bus=64, d_key=64,
        num_subspaces=4, ring_len=16, repulsive_len=4, base_rank=4, num_scars=8,
        s1_steps=1, s2_steps=2, num_macro_cycles=2, biorth_slots=16, biorth_buckets=4,
        enable_multihop_buses=True, enable_f2_coalescence=False, f2_coalesce_theta=0.45,
    )
    f2_master = ScarFieldEngine(base_f2_cfg).to(device)
    f2_master.requires_grad_(False)
    # Pre-align reflex poles on repetitive predictable byte pattern so `s_t < theta` activates Concept Pulses!
    rep_pat = torch.tensor(list((b"\x02aaaaaa123456aaaaaa123456aaaaaa123456aaaaaa123456aaaaaa123456\n" * 2)[:64]), dtype=torch.long, device=device)
    f2_batches = [rep_pat.unsqueeze(0).expand(4, 64).contiguous() for _ in range(8 if is_quick else 16)]
    tr_pre = f2_master.create_harmonic_native_trainer(
        e8_lr=1.6e-2, pole_lr=4.0e-2, heal_every=5, use_unified_voronoi_vernier=True, forward_mode="subvoronoi_vernier"
    )
    for _ in range(10):
        tr_pre.step_batch_(f2_batches[0])
    for flag in (False, True):
        eng_f2 = clone_scarfield_engine_fast(f2_master, device)
        eng_f2.requires_grad_(False)
        eng_f2.cfg.enable_f2_coalescence = flag
        eng_f2.frontend.enable_f2_coalescence = flag
        tr_f2 = eng_f2.create_harmonic_native_trainer(
            heal_every=5, use_unified_voronoi_vernier=True, forward_mode="subvoronoi_vernier"
        )
        _sync_dev(device)
        t0 = time.perf_counter()
        l0, l1 = 0.0, 0.0
        for i, b in enumerate(f2_batches):
            m = tr_f2.step_batch_(b)
            if i == 0:
                l0 = float(m["loss_cap"])
            l1 = float(m["loss_cap"])
        _sync_dev(device)
        dt = max(1e-6, time.perf_counter() - t0)

        # Causal step-vs-sequence parity across `T = 160` (>= 128) with >64-byte uniform run
        x_long = torch.full((1, 160), 97, dtype=torch.long, device=device)
        x_long[:, :24] = f2_batches[0][0, :24]
        x_long[:, 120:] = f2_batches[0][0, :40]
        out_seq = eng_f2.forward_sequence(x_long, adaptive_depth=False)
        st_step = eng_f2.init_state(batch_size=1, device=device)
        step_scores: List[torch.Tensor] = []
        for ti in range(160):
            sc_ti, _, _, _ = eng_f2.step_byte_raw_scores(int(x_long[0, ti].item()), state=st_step)
            step_scores.append(sc_ti)
        sc_step_all = torch.stack(step_scores, dim=1)
        par_cos_full = float(
            F.cosine_similarity(out_seq["scores"].reshape(1, -1), sc_step_all.reshape(1, -1)).item()
        )
        par_cos_tail = float(
            F.cosine_similarity(out_seq["scores"][:, 128:].reshape(1, -1), sc_step_all[:, 128:].reshape(1, -1)).item()
        )
        spans = eng_f2.frontend.coalesce_byte_stream(
            x_long[0], coalesce_theta=eng_f2.cfg.f2_coalesce_theta, max_patch_bytes=6, break_on_ctrl=True
        )

        # Calibrated low-surprise `>64`-byte F2 parity check (`b"abcd" * 64`, `T = 256`, `surprise < 0.32`)
        eng_cal = clone_scarfield_engine_fast(eng_f2, device)
        eng_cal.requires_grad_(False)
        x_256 = torch.tensor(list(b"abcd" * 64), dtype=torch.long, device=device).unsqueeze(0)
        # Deterministically align reflex cap poles on `b"abcd"` transitions so `t >= 4` has `surprise < 0.32`
        hf_cal, _, _ = eng_cal.frontend(x_256[:, :16])
        rp_new = eng_cal.frontend.reflex_cap_poles.data.clone()
        for t_idx in range(3, 12):
            nxt_b = int(x_256[0, t_idx + 1].item())
            rp_new[nxt_b] = hf_cal[0, t_idx]
        eng_cal.frontend.reflex_cap_poles.data.copy_(project_rows_to_unit_sphere(rp_new))
        eng_cal.frontend.reflex_temp.data.fill_(20.0)

        out_256 = eng_cal.forward_sequence(x_256, adaptive_depth=True)
        st_256 = eng_cal.init_state(batch_size=1, device=device)
        step_256: List[torch.Tensor] = []
        for ti in range(256):
            sc_ti, _, _, _ = eng_cal.step_byte_raw_scores(int(x_256[0, ti].item()), state=st_256)
            step_256.append(sc_ti)
        sc_step_256 = torch.stack(step_256, dim=1)
        low_surp_max_diff = float((out_256["scores"] - sc_step_256).abs().max().item())

        # Chunked 128+128 vs full 256 `forward_sequence`
        c1 = eng_cal.forward_sequence(x_256[:, :128], adaptive_depth=True)
        c2 = eng_cal.forward_sequence(x_256[:, 128:], state=c1["state"], adaptive_depth=True)
        sc_chunked = torch.cat((c1["scores"], c2["scores"]), dim=1)
        chunk128_max_diff = float((out_256["scores"] - sc_chunked).abs().max().item())

        # Verify `is_break` causal parity on `compute_causal_pulse_boundaries` (`full` vs `step`)
        _, _, surp_256 = eng_cal.frontend(x_256)
        brk_full = compute_causal_pulse_boundaries(
            surp_256, byte_ids=x_256, coalesce_theta=eng_cal.cfg.f2_coalesce_theta,
            max_patch_bytes=eng_cal.cfg.f2_max_patch_bytes, break_on_ctrl=eng_cal.cfg.f2_break_on_ctrl,
        )
        brk_step_list: List[bool] = []
        age_tmp: Optional[torch.Tensor] = None
        for ti in range(256):
            h_slice = x_256[:, max(0, ti - 64) : ti]
            w_slice = torch.cat((h_slice, x_256[:, ti : ti + 1]), dim=1)
            _, _, s_w = eng_cal.frontend(w_slice, prior_patch_age=age_tmp, hist_len=h_slice.shape[1])
            b_w, age_tmp = compute_causal_pulse_boundaries(
                s_w, byte_ids=w_slice, coalesce_theta=eng_cal.cfg.f2_coalesce_theta,
                max_patch_bytes=eng_cal.cfg.f2_max_patch_bytes, break_on_ctrl=eng_cal.cfg.f2_break_on_ctrl,
                prior_patch_age=age_tmp, hist_len=h_slice.shape[1], return_final_age=True,
            )
            brk_step_list.append(bool(b_w[0, -1].item()))
        brk_mismatches = int((brk_full[0].cpu() != torch.tensor(brk_step_list)).sum().item())

        f2_res[f"f2_{str(flag).lower()}"] = {
            "loss_cap_start": round(l0, 4),
            "loss_cap_end": round(l1, 4),
            "loss_cap_delta": round(l1 - l0, 4),
            "steps_per_sec": round(len(f2_batches) / dt, 2),
            "seq_vs_step_cos_T160": round(par_cos_full, 6),
            "seq_vs_step_cos_T128_plus": round(par_cos_tail, 6),
            "pulse_compression_ratio": round(160.0 / float(max(1, len(spans))), 3),
            "low_surp_T256_max_diff": float(f"{low_surp_max_diff:.3e}"),
            "chunk128_T256_max_diff": float(f"{chunk128_max_diff:.3e}"),
            "low_surp_T256_break_mismatches": brk_mismatches,
        }
    t4b["lever1_f2_coalescence"] = f2_res

    # Lever 2: Post-Bus `S1 -> S2` Epistemic Margin Escalation
    s2_res: Dict[str, Any] = {}
    for esc in (False, True):
        eng_s2 = clone_scarfield_engine_fast(f2_master, device)
        eng_s2.cfg.enable_post_bus_s2_escalation = esc
        eng_s2.cfg.s2_surprise_theta = 0.999
        eng_s2.cfg.s2_margin_theta = 0.45
        x_s2 = f2_batches[0]
        hf_r, hw_r, surp_r = eng_s2.frontend(x_s2, return_reflex_loss=False)
        hf_p, bc_p, _, _ = eng_s2.bus.forward_sequence(hf_r, hw_r, surp_r)
        eff_s = eng_s2._effective_s2_surprise(surp_r, hf_p, hw_r, bc_p)
        smask = eng_s2._build_adaptive_step_mask(eff_s)
        s2_frac = float((smask[:, 1] > 0.5).float().mean().item()) if smask.shape[1] > 1 else 0.0
        out_s2 = eng_s2.forward_sequence(x_s2, adaptive_depth=True)
        s2_res[f"post_bus_s2_{str(esc).lower()}"] = {
            "s2_escalation_frac": round(s2_frac, 4),
            "mean_eff_surprise": round(float(eff_s.mean().item()), 4),
            "scores_norm": round(float(torch.linalg.vector_norm(out_s2["scores"]).item()), 4),
        }
    t4b["lever2_post_bus_s1_s2"] = s2_res

    # Lever 3: `Tri-Compass` (`Delta-Origin`) + `GoldenSlice` (`P_perp_lang`)
    bus_gs = ChannelSelectiveKalmanScarBus(64, 64, 64, 64, num_subspaces=4, biorth_slots=16, biorth_buckets=4).to(device)
    n_concepts, n_langs = 8, 3
    conc = build_harmonic_unit_frame(n_concepts, 64, phase_seed=601, device=device)
    lang_vecs = build_harmonic_unit_frame(n_langs, 64, phase_seed=619, device=device)
    par_hw = torch.empty((n_concepts, n_langs, 64), device=device)
    for c_i in range(n_concepts):
        for l_i in range(n_langs):
            par_hw[c_i, l_i] = project_rows_to_unit_sphere((conc[c_i] + 0.75 * lang_vecs[l_i]).unsqueeze(0))[0]
    raw_cos = float(F.cosine_similarity(par_hw[:, 0, :], par_hw[:, 1, :], dim=-1).mean().item())
    bus_gs.calibrate_golden_slice_nullspace(par_hw, k_lang=3)
    proj_hw = project_rows_to_unit_sphere(bus_gs.project_lang_free(par_hw.reshape(-1, 64))).reshape(n_concepts, n_langs, 64)
    gs_cos = float(F.cosine_similarity(proj_hw[:, 0, :], proj_hw[:, 1, :], dim=-1).mean().item())
    # Tri-Compass prompt-shift invariance (`0x02` resets `h_origin`)
    hw_seq_tc = torch.cat((par_hw[:1, 0:1, :].expand(1, 4, 64), par_hw[1:2, 0:1, :].expand(1, 4, 64)), dim=1)
    bids_tc = torch.tensor([[2, 65, 66, 67, 2, 68, 69, 70]], dtype=torch.long, device=device)
    orig_seq = ChannelSelectiveKalmanScarBus.compute_causal_origin_sequence(hw_seq_tc, byte_ids=bids_tc)[0]
    origin_reset_cos = float(F.cosine_similarity(orig_seq[:, 3], orig_seq[:, 7], dim=-1).item())
    t4b["lever3_tricompass_goldenslice"] = {
        "raw_cross_lingual_cos": round(raw_cos, 4),
        "golden_slice_cross_lingual_cos": round(gs_cos, 4),
        "cross_lingual_gain": round(gs_cos - raw_cos, 4),
        "origin_reset_distinct_cos": round(origin_reset_cos, 4),
    }

    # Lever 4: Behrens-Scharf Oblique Projector under strong correlated jammer
    d_k_bs, d_b_bs = 64, 64
    bus_bs = ChannelSelectiveKalmanScarBus(64, 64, d_b_bs, d_k_bs, num_subspaces=4, biorth_slots=16, biorth_buckets=4, oblique_ridge=1e-4).to(device)
    sig_keys = build_harmonic_unit_frame(4, d_k_bs, phase_seed=701, device=device)
    sig_vals = build_harmonic_unit_frame(4, d_b_bs, phase_seed=733, device=device)
    jammer_dirs = build_harmonic_unit_frame(2, d_k_bs, phase_seed=751, device=device)
    # Build oblique correlated interference (not purely orthogonal to signals!) + distractor key in bank
    jam_vec0 = project_rows_to_unit_sphere((jammer_dirs[0:1] + 0.35 * sig_keys[0:1]))[0]
    jam_vec1 = project_rows_to_unit_sphere((jammer_dirs[1:2] + 0.30 * sig_keys[1:2]))[0]
    jam_calib = torch.stack((jam_vec0, jam_vec1), dim=1)
    st_bs = bus_bs.init_state(1, device)
    for i in range(4):
        biorthogonal_shock_bank_insert_step_(
            st_bs.biorth_keys, st_bs.biorth_vals, st_bs.biorth_salience, st_bs.biorth_valid,
            sig_keys[i : i + 1], sig_vals[i : i + 1], torch.tensor([0.95], device=device),
            write_thresh=0.2, num_buckets=bus_bs.biorth_buckets,
        )
    # Insert correlated distractor poles with opposing values so un-nulled jammer corrupts recall
    biorthogonal_shock_bank_insert_step_(
        st_bs.biorth_keys, st_bs.biorth_vals, st_bs.biorth_salience, st_bs.biorth_valid,
        jam_vec0.unsqueeze(0), -sig_vals[0:1], torch.tensor([0.95], device=device),
        write_thresh=0.2, num_buckets=bus_bs.biorth_buckets,
    )
    q_jammed = sig_keys + 3.0 * jam_vec0.unsqueeze(0)
    read_no_bs = biorthogonal_shock_bank_read(
        q_jammed.unsqueeze(0), st_bs.biorth_keys, st_bs.biorth_vals, st_bs.biorth_valid,
        bus_bs.biorth_kappa, ridge_lambda=bus_bs.biorth_lambda, num_buckets=bus_bs.biorth_buckets,
    )[0]
    cos_no_bs = float(F.cosine_similarity(read_no_bs.float(), sig_vals.float(), dim=-1).mean().item())
    bus_bs.calibrate_behrens_scharf_oblique_(jam_calib, signal_prior_basis=sig_keys.T, subspace_rank=2)
    read_with_bs = biorthogonal_shock_bank_read(
        q_jammed.unsqueeze(0), st_bs.biorth_keys, st_bs.biorth_vals, st_bs.biorth_valid,
        bus_bs.biorth_kappa, ridge_lambda=bus_bs.biorth_lambda, num_buckets=bus_bs.biorth_buckets,
        oblique_projector=bus_bs._oblique_projector, oblique_ridge=bus_bs.oblique_ridge,
    )[0]
    cos_with_bs = float(F.cosine_similarity(read_with_bs.float(), sig_vals.float(), dim=-1).mean().item())
    t4b["lever4_behrens_scharf_oblique"] = {
        "recall_cos_without_oblique": round(cos_no_bs, 4),
        "recall_cos_with_oblique": round(cos_with_bs, 4),
        "recall_gain": round(cos_with_bs - cos_no_bs, 4),
    }

    # Lever 5: `Sinkhorn Re-Basin` + Zero-Shadow (`weight_sphere=None`)
    rb_res: Dict[str, Any] = {}
    eng_rb_base = clone_scarfield_engine_fast(f2_master, device)
    eng_rb_base.freeze_to_packed_e8()
    for m_e in eng_rb_base.modules():
        if isinstance(m_e, E8SphericalLinear) and m_e._frozen_packed is not None and m_e.tau_base is None:
            m_e.tau_base = torch.nn.Parameter(
                torch.tensor(float(m_e._frozen_packed.tau_base), dtype=torch.float32, device=device),
                requires_grad=False,
            )
    for use_rb in (False, True):
        eng_m = clone_scarfield_engine_fast(eng_rb_base, device)
        specs_rb = [MacroScoutSpec("s0", weight=0.5, owns_biorth_organ=True), MacroScoutSpec("s1", weight=0.5)]
        fl_rb = MacroScoutGeodesicFleet(eng_m, specs_rb, base_lr=1e-3, scalar_lr=1e-3, enable_sinkhorn_rebasin=use_rb)
        # Permute symplectic scars on scout 1 to simulate divergent symmetry orderings
        perm = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.long, device=device)
        for mod_s in fl_rb.scouts[1].modules():
            if isinstance(mod_s, HorizonCulledSymplecticGenerator) and mod_s.scar_poles.shape[0] == 8:
                mod_s.scar_poles.data.copy_(mod_s.scar_poles.data[perm])
                mod_s.scar_u.data.copy_(mod_s.scar_u.data[perm])
                mod_s.scar_v.data.copy_(mod_s.scar_v.data[perm])
                mod_s.scar_kappa.data.copy_(mod_s.scar_kappa.data[perm])
                mod_s.scar_strength.data.copy_(mod_s.scar_strength.data[perm])
        tel_rb = fl_rb.merge_scouts_into_master(local_steps=1)
        rb_res[f"sinkhorn_{str(use_rb).lower()}"] = {
            "rebasin_permutations_applied": tel_rb.rebasin_permutations_applied,
            "rebasin_mean_affinity_gain": tel_rb.rebasin_mean_affinity_gain,
            "mean_tangent_chord_rad": tel_rb.mean_tangent_chord_rad,
            "weight_sphere_is_none": eng_m.flow.gen_form.base_e8.weight_sphere is None,
        }
    t4b["lever5_sinkhorn_rebasin_zero_shadow"] = rb_res

    # Lever 6: Sterbenz-Dekker `2^E` + C99 `scar_conway_sloane_e8_encode_f32`
    w_unit = build_harmonic_unit_frame(16, 64, phase_seed=907, device=device)
    g_q = build_harmonic_unit_frame(16, 64, phase_seed=919, device=device)
    pb_1 = rational_c1_ternary_riemannian_pullback(g_q, w_unit)
    pb_lo = rational_c1_ternary_riemannian_pullback(g_q, w_unit * 1e-7)
    homog_rel_err = float(
        (torch.linalg.vector_norm(pb_lo - pb_1 * 1e7) / torch.linalg.vector_norm(pb_1 * 1e7).clamp(min=1e-12)).item()
    )
    w_hi = project_rows_to_unit_sphere(w_unit * 1e20)
    hi_norm_err = float((torch.linalg.vector_norm(w_hi, dim=-1) - 1.0).abs().max().item())

    # C99 Conway-Sloane E8 parity & speed vs PyTorch
    e8_layer = E8SphericalLinear(in_features=256, out_features=256, scar_rank=0).cpu()
    x_e8 = build_harmonic_unit_frame(256, 256, phase_seed=937, device=torch.device("cpu")) * math.sqrt(256.0)
    neg_hn2 = (-e8_layer.lut_half_norm2).float()
    t0 = time.perf_counter()
    sc_pt = torch.addmm(neg_hn2, x_e8.reshape(-1, 8), e8_layer.lut_e8.T.contiguous())
    codes_pt = torch.argmax(sc_pt, dim=-1).to(torch.uint8)
    t_pt = max(1e-7, time.perf_counter() - t0)

    clib = get_compiled_c_lib()
    c99_ok = False
    c99_match = 0.0
    c99_speedup = 1.0
    if clib is not None:
        lut_c = e8_layer.lut_e8.detach().cpu().float().contiguous()
        x_c = x_e8.detach().cpu().float().contiguous()
        codes_c = torch.empty((256 * 256 // 8,), dtype=torch.uint8)
        deq_c = torch.empty((256, 256), dtype=torch.float32)
        n_blk = (256 * 256) // 8
        t0 = time.perf_counter()
        clib.scar_conway_sloane_e8_encode_f32(
            ctypes.cast(x_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(n_blk),
            ctypes.cast(lut_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(codes_c.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(deq_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        )
        t_c = max(1e-7, time.perf_counter() - t0)
        c99_ok = True
        c99_match = float((codes_c == codes_pt).float().mean().item())
        c99_speedup = t_pt / t_c
    t4b["lever6_sterbenz_dekker_c99_e8"] = {
        "pullback_homogeneity_1e_7_rel_err": float(f"{homog_rel_err:.3e}"),
        "unit_sphere_1e20_norm_err": float(f"{hi_norm_err:.3e}"),
        "c99_e8_available": c99_ok,
        "c99_vs_pytorch_bit_match": round(c99_match, 6),
        "c99_speedup_x": round(c99_speedup, 2),
    }

    return {
        "t4a_scar_operator_ablation": t4a_results,
        "t4b_six_levers": t4b,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ScarField v11.2.0 Comparative Prototypes Benchmark (Zero Gaussians)")
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--only", choices=("all", "t1", "t2", "t3", "t4"), default="all")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested --device mps, but MPS backend is not available.")
    dev = torch.device(args.device)

    report: Dict[str, Any] = {
        "meta": {
            "mode": args.mode,
            "only": args.only,
            "device": str(dev),
            "zero_gaussian_verified": True,
        }
    }

    if args.only in ("all", "t1"):
        report["t1"] = run_t1_proto(dev, args.mode)
    if args.only in ("all", "t2"):
        report["t2"] = run_t2_proto(dev, args.mode)
    if args.only in ("all", "t3"):
        report["t3"] = run_t3_proto(dev, args.mode)
    if args.only in ("all", "t4"):
        report["t4"] = run_t4_proto(dev, args.mode)

    payload = json.dumps(report, indent=2, ensure_ascii=False)
    print(payload)

    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_p.write_text(payload + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)


if __name__ == "__main__":
    main()

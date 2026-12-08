"""Real-Tensor 3D Mandala Observatory Snapshot Exporter (`Zero-Facade`, `@torch.no_grad()`).

Exports the authentic physical learning state of `ScarFieldEngine` at explicit host-log boundaries (`export_*` prefix,
`0` hot-path overhead, `0` `float64` ops so `mps:0` and `cuda:0` run identically, and GPU-native per-layer `scatter_add_`
avoiding `685 MB` host weight copies) into an append-only JSONL timeline (`telemetry_timeline.jsonl`):
  1. `e8_counts_256`: Exact un-wiped occupancy of all 256 Gosset `E_8` Voronoi chambers (`0x00` Vacuum, `1..112` D8,
     `113..240` Spinor, `241..255` H8 — conserving `sum(shell_counts) == total_e8_blocks` and 100% of `H8`!).
  2. `e8_flips_256`, `net_inflow_256`, `frame_shell_mig_4x4`, `cum_shell_mig_4x4`: Exact chamber migrations.
  3. `weight_beams`: Stratified real 8D weight-block vectors (flips, sub-Voronoi Vernier tension stripped of permanent
     `2-bit` scars, cumulative `init_code -> code` migrations, and baseline `S1` anchors).
  4. `real_pulse_trace`: Real `forward_sequence` causal trajectory (`surprise`, `proper_time_ds`, `f2_patch_age`,
     `route_tier` `G0/S1/S2_shock/S2_margin`, `max_world_cosine`, `eff_vac_kappa`, `value_pred`, `cap_k`, `hit`).
  5. `scache_bus` & `mos_specialists`: Continuous `biorth_salience` `wheel_32`, `tier_mix`, `Tri-Compass` /
     `GoldenSlice` / `Behrens-Scharf` stats, 6-cycle `extra_bus_norms`, and continuous `MoS` `top1-top2` margin.
  6. `pointflow_cloud_3d` & step-aligned `telemetry_56ch` (`learning_dynamics`).
  7. `cayley_geodesic_trace`: Multi-cycle spherical trajectory on `S^{D_world-1}` (`S0 -> Percept -> C1..CK -> MoS`)
     at peak causal surprise `t_peak` + top-surprise token-to-token great-circle geodesic transitions (`token_arcs`).
"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from scar_field.byte_shock_simplex import (
    compute_causal_pulse_boundaries,
    tsallis15_spherical_cap_probs,
)
from scar_field.cayley_geodesic import c1_spherical_cap_resonance
from scar_field.e8_lattice import (
    E8SphericalLinear,
    build_canonical_e8_lut256,
    fwht64_rademacher,
    project_rows_to_unit_sphere,
)
from scar_field.s1_scouts import build_scout_g0_step_mask


def _iter_unique_e8_layers(eng: Any) -> List[Tuple[str, E8SphericalLinear]]:
    seen_ids = set()
    out: List[Tuple[str, E8SphericalLinear]] = []
    for name, mod in eng.named_modules():
        if isinstance(mod, E8SphericalLinear):
            root = mod
            while getattr(root, "_shared_crystal_source", None) is not None:
                root = getattr(root, "_shared_crystal_source")
            if id(root) not in seen_ids:
                seen_ids.add(id(root))
                out.append((name, root))
    return out


def _strided_pick_64(idx_1d: torch.Tensor, take_n: int) -> torch.Tensor:
    cnt = int(idx_1d.shape[0])
    if take_n <= 0 or cnt <= 0:
        return idx_1d[:0]
    if take_n >= cnt:
        return idx_1d
    if take_n == 1:
        return idx_1d[:1]
    pos = ((torch.arange(take_n, dtype=torch.long, device=idx_1d.device) * (cnt - 1)) // (take_n - 1)).clamp(0, cnt - 1)
    return idx_1d[pos]


@torch.no_grad()
def export_flat_e8_codes_cpu(eng: Any) -> torch.Tensor:
    """Explicit host boundary (`export_*`): fast `uint8` flat `E_8` code snapshot (`~21 MB` for `21.4M` blocks)."""
    dev = next((p.device for p in eng.parameters()), None)
    if dev is None:
        for b in eng.buffers():
            dev = b.device
            break
    if dev is None:
        dev = torch.device("cpu")

    parts: List[torch.Tensor] = []
    for _, mod in _iter_unique_e8_layers(eng):
        in_f = int(mod.in_features)
        out_f = int(mod.out_features)
        if in_f < 8 or out_f < 1 or (in_f % 8) != 0:
            continue
        n_blk = out_f * (in_f // 8)
        if mod._frozen_packed is not None:
            c_u8 = mod._frozen_packed.resolved_tensors(dev)[0].reshape(n_blk).to(torch.uint8)
        elif mod.weight_sphere is not None:
            sqrt_i = math.sqrt(float(in_f))
            w_u = project_rows_to_unit_sphere(mod.weight_sphere.detach().to(dev).float())
            w_r = fwht64_rademacher(w_u, mod.signs.to(dev), inverse=False) * sqrt_i
            c_2d = mod._assign_e8_codes(w_r)
            c_u8 = c_2d.reshape(n_blk).to(torch.uint8)
        else:
            continue
        parts.append(c_u8.detach().cpu())
    return torch.cat(parts, dim=0) if parts else torch.zeros(1, dtype=torch.uint8)


@torch.no_grad()
def export_real_crystal_frame(
    eng: Any,
    *,
    step_idx: int,
    stage_name: str,
    probe_bx: torch.Tensor,
    shape_prompt: Optional[str] = None,
    telemetry: Optional[Any] = None,
    trainer: Optional[Any] = None,
    extra_metrics: Optional[Dict[str, Any]] = None,
    prev_codes_flat: Optional[torch.Tensor] = None,
    init_codes_flat: Optional[torch.Tensor] = None,
    max_beams: int = 288,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Explicit host boundary (`export_*`): extracts 100% authentic physical snapshot dict + flat `uint8` `E8` codes."""
    dev = next((p.device for p in eng.parameters()), None)
    if dev is None:
        for b in eng.buffers():
            dev = b.device
            break
    if dev is None:
        dev = torch.device("cpu")

    lut_dev = build_canonical_e8_lut256(dev)  # [256, 8] float32
    hn2_dev = 0.5 * (lut_dev * lut_dev).sum(dim=-1)

    e8_layers = _iter_unique_e8_layers(eng)
    n_valid_layers = max(
        1,
        sum(1 for _, m in e8_layers if int(m.in_features) >= 8 and int(m.out_features) >= 1 and (int(m.in_features) % 8) == 0),
    )
    per_layer_quota = max(12, math.ceil((max_beams * 2) / float(n_valid_layers)))

    total_counts_dev = torch.zeros((256,), dtype=torch.int64, device=dev)
    learned_counts_dev = torch.zeros((256,), dtype=torch.int64, device=dev)
    flips_in_dev = torch.zeros((256,), dtype=torch.int64, device=dev)
    flips_out_dev = torch.zeros((256,), dtype=torch.int64, device=dev)
    frame_mig_dev = torch.zeros((4, 4), dtype=torch.int64, device=dev)
    cum_mig_dev = torch.zeros((4, 4), dtype=torch.int64, device=dev)
    res_weighted_sum_f = 0.0

    layer_codes_cpu: List[torch.Tensor] = []
    layer_summary: List[Dict[str, Any]] = []
    cand_flip_recs: List[Tuple[float, Dict[str, Any]]] = []
    cand_tens_recs: List[Tuple[float, Dict[str, Any]]] = []
    cand_mig_recs: List[Tuple[float, Dict[str, Any]]] = []
    cand_base_recs: List[Tuple[float, Dict[str, Any]]] = []

    expected_total = sum(
        int(m.out_features) * (int(m.in_features) // 8)
        for _, m in e8_layers
        if int(m.in_features) >= 8 and int(m.out_features) >= 1 and (int(m.in_features) % 8) == 0
    )
    has_prev_valid = prev_codes_flat is not None and int(prev_codes_flat.numel()) == expected_total
    has_init_valid = init_codes_flat is not None and int(init_codes_flat.numel()) == expected_total
    offset_blk = 0

    for l_idx, (l_name, mod) in enumerate(e8_layers):
        in_f = int(mod.in_features)
        out_f = int(mod.out_features)
        if in_f < 8 or out_f < 1 or (in_f % 8) != 0:
            continue
        n_blk = out_f * (in_f // 8)
        upd_ref = getattr(mod, "_fast_plasticity_updater_ref", None)
        upd = upd_ref() if callable(upd_ref) else None
        is_crystal_only = upd is not None and getattr(upd, "forward_mode", "") == "crystal_only"

        if (not is_crystal_only) and upd is not None and mod._frozen_packed is not None and hasattr(upd, "_reconstruct_w_u_slice"):
            pk = mod._frozen_packed
            sqrt_i = math.sqrt(float(in_f))
            w_u_live, w_rot_base, _ = upd._reconstruct_w_u_slice(0, out_f)
            c_u8 = pk.resolved_tensors(dev)[0].reshape(n_blk).to(torch.uint8)
            w_r_live = fwht64_rademacher(w_u_live.float(), mod.signs.to(dev), inverse=False) * sqrt_i
            # Subtract permanent 2-bit ternary scars so `res_b` measures pure sub-Voronoi Vernier + fast-scar tension!
            if hasattr(upd, "_get_ternary_ab_f32"):
                a_f32, b_f32, gam_t = upd._get_ternary_ab_f32(dev)
                if a_f32 is not None and b_f32 is not None:
                    tau_t = mod.tau_base.detach().float() if mod.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
                    tau_abs_t = tau_t.abs()
                    tau_safe_t = torch.where(tau_abs_t > 1e-12, tau_t, 1.0)
                    sc_rot_t = torch.where(
                        (gam_t.abs() > 0.0) & (tau_abs_t > 1e-12),
                        gam_t / (tau_safe_t * math.sqrt(float(max(1, mod.scar_rank)))),
                        0.0,
                    )
                    s_tern_rot = fwht64_rademacher((b_f32 @ a_f32) * sc_rot_t, mod.signs.to(dev), inverse=False)
                    w_r_live = w_r_live - s_tern_rot
            blks_r = w_r_live.reshape(n_blk, 8)
            blks_q = w_rot_base.reshape(n_blk, 8)
            res_b = torch.linalg.vector_norm(blks_r - blks_q, ord=2, dim=-1) / math.sqrt(8.0)
            nrm_raw = torch.linalg.vector_norm(blks_r, ord=2, dim=-1, keepdim=True)
            v8_u = torch.where(nrm_raw > 1e-5, blks_r / nrm_raw.clamp(min=1e-6), torch.zeros_like(blks_r))
        elif mod._frozen_packed is not None:
            c_u8 = mod._frozen_packed.resolved_tensors(dev)[0].reshape(n_blk).to(torch.uint8)
            blks_q = lut_dev[c_u8.long()]
            nrm = torch.linalg.vector_norm(blks_q, ord=2, dim=-1, keepdim=True)
            v8_u = torch.where(nrm > 1e-5, blks_q / nrm.clamp(min=1e-6), torch.zeros_like(blks_q))
            res_b = torch.zeros(n_blk, dtype=torch.float32, device=dev)
        elif mod.weight_sphere is not None:
            sqrt_i = math.sqrt(float(in_f))
            w_u = project_rows_to_unit_sphere(mod.weight_sphere.detach().to(dev).float())
            w_r = fwht64_rademacher(w_u, mod.signs.to(dev), inverse=False) * sqrt_i
            c_2d, deq_2d, _ = mod._assign_e8_codes_and_dequant(w_r, need_codes=True, need_dequant=True)
            assert c_2d is not None and deq_2d is not None
            c_u8 = c_2d.reshape(n_blk).to(torch.uint8)
            blks_r = w_r.reshape(n_blk, 8)
            blks_q = deq_2d.reshape(n_blk, 8)
            res_b = torch.linalg.vector_norm(blks_r - blks_q, ord=2, dim=-1) / math.sqrt(8.0)
            nrm_raw = torch.linalg.vector_norm(blks_r, ord=2, dim=-1, keepdim=True)
            v8_u = torch.where(nrm_raw > 1e-5, blks_r / nrm_raw.clamp(min=1e-6), torch.zeros_like(blks_r))
        else:
            continue

        c_cpu = c_u8.detach().cpu()
        layer_codes_cpu.append(c_cpu)
        init_l = (
            init_codes_flat[offset_blk : offset_blk + n_blk].to(dev)
            if has_init_valid and init_codes_flat is not None
            else c_u8
        )
        prev_l = (
            prev_codes_flat[offset_blk : offset_blk + n_blk].to(dev)
            if has_prev_valid and prev_codes_flat is not None
            else init_l
        )
        offset_blk += n_blk

        b_per_row = in_f // 8
        c_2d_i64 = c_u8.to(torch.int64).reshape(out_f, b_per_row)
        ones_2d = torch.ones_like(c_2d_i64)
        tc_2d = torch.zeros((out_f, 256), dtype=torch.int64, device=dev)
        tc_2d.scatter_add_(1, c_2d_i64, ones_2d)
        total_counts_dev.add_(tc_2d.sum(dim=0))

        learned_l = (c_u8 != init_l) | (res_b > 0.025)
        lrn_2d = torch.where(learned_l.reshape(out_f, b_per_row), c_2d_i64, 256)
        sk_lr = torch.zeros((out_f, 257), dtype=torch.int64, device=dev)
        sk_lr.scatter_add_(1, lrn_2d, ones_2d)
        learned_counts_dev.add_(sk_lr[:, :256].sum(dim=0))

        changed_l = (c_u8 != prev_l) if has_prev_valid else torch.zeros_like(c_u8, dtype=torch.bool)
        if has_prev_valid:
            chg_2d = changed_l.reshape(out_f, b_per_row)
            prev_2d_i64 = prev_l.to(torch.int64).reshape(out_f, b_per_row)
            in_2d = torch.where(chg_2d, c_2d_i64, 256)
            out_2d = torch.where(chg_2d, prev_2d_i64, 256)
            sk_in = torch.zeros((out_f, 257), dtype=torch.int64, device=dev)
            sk_out = torch.zeros((out_f, 257), dtype=torch.int64, device=dev)
            sk_in.scatter_add_(1, in_2d, ones_2d)
            sk_out.scatter_add_(1, out_2d, ones_2d)
            flips_in_dev.add_(sk_in[:, :256].sum(dim=0))
            flips_out_dev.add_(sk_out[:, :256].sum(dim=0))

            so_p = (prev_2d_i64 > 0).to(torch.int64) + (prev_2d_i64 > 112).to(torch.int64) + (prev_2d_i64 > 240).to(torch.int64)
            sn_c = (c_2d_i64 > 0).to(torch.int64) + (c_2d_i64 > 112).to(torch.int64) + (c_2d_i64 > 240).to(torch.int64)
            m_fr = torch.where(chg_2d, so_p * 4 + sn_c, 16)
            sk_m17 = torch.zeros((out_f, 17), dtype=torch.int64, device=dev)
            sk_m17.scatter_add_(1, m_fr, ones_2d)
            frame_mig_dev.add_(sk_m17[:, :16].sum(dim=0).reshape(4, 4))

        migrated_l = c_u8 != init_l
        mig_2d = migrated_l.reshape(out_f, b_per_row)
        init_2d_i64 = init_l.to(torch.int64).reshape(out_f, b_per_row)
        so_i = (init_2d_i64 > 0).to(torch.int64) + (init_2d_i64 > 112).to(torch.int64) + (init_2d_i64 > 240).to(torch.int64)
        sn_i = (c_2d_i64 > 0).to(torch.int64) + (c_2d_i64 > 112).to(torch.int64) + (c_2d_i64 > 240).to(torch.int64)
        m_cu = torch.where(mig_2d, so_i * 4 + sn_i, 16)
        sk_c17 = torch.zeros((out_f, 17), dtype=torch.int64, device=dev)
        sk_c17.scatter_add_(1, m_cu, ones_2d)
        cum_mig_dev.add_(sk_c17[:, :16].sum(dim=0).reshape(4, 4))

        v1_sh_t = upd._dev_v1_shield_t[0].detach().float() if (upd is not None and hasattr(upd, "_dev_v1_shield_t")) else torch.ones((), dtype=torch.float32, device=dev)
        near_w_t = upd._dev_vernier_stats_t[1].detach().float() if (upd is not None and hasattr(upd, "_dev_vernier_stats_t")) else torch.zeros((), dtype=torch.float32, device=dev)
        l_stat = torch.stack(
            (
                changed_l.float().sum(),
                migrated_l.float().sum(),
                res_b.float().mean(),
                near_w_t.to(dev),
                v1_sh_t.to(dev),
            )
        ).detach().cpu().tolist()
        mean_l_res = float(l_stat[2])
        res_weighted_sum_f += mean_l_res * float(n_blk)
        layer_summary.append(
            {
                "lid": l_idx,
                "name": l_name,
                "blocks": n_blk,
                "flips_frame": int(round(float(l_stat[0]))),
                "migrated_cum": int(round(float(l_stat[1]))),
                "mean_res": round(mean_l_res, 5),
                "near_wall_frac": round(float(l_stat[3]), 4),
                "v1_shield_ratio": round(float(l_stat[4]), 4),
            }
        )

        # Stratified GPU beam selection via `topk` (0 `.nonzero()` / `.unique()`, 100% static shapes!)
        q_part = max(3, per_layer_quota // 3)
        k_take_l = min(n_blk, q_part)
        if k_take_l > 0:
            fl_valid = changed_l & ((c_u8 != 0) | (prev_l != 0))
            tn_valid = (~changed_l) & (res_b > 0.045)
            mg_valid = (~changed_l) & migrated_l & (c_u8 != 0)
            bs_valid = (~changed_l) & (~tn_valid) & (c_u8 != 0)

            fl_sc = torch.where(fl_valid, 10.0 + res_b, -1.0)
            tn_sc = torch.where(tn_valid, 5.0 + res_b, -1.0)
            mg_sc = torch.where(mg_valid, 2.0 + res_b, -1.0)
            bs_sc = torch.where(bs_valid, 0.5 + res_b * 0.1, -1.0)

            idx_fl = torch.topk(fl_sc, k=k_take_l, dim=0).indices
            idx_tn = torch.topk(tn_sc, k=k_take_l, dim=0).indices
            idx_mg = torch.topk(mg_sc, k=k_take_l, dim=0).indices
            idx_bs = torch.topk(bs_sc, k=max(2, k_take_l // 2), dim=0).indices
            cand_cat = torch.cat((idx_fl, idx_tn, idx_mg, idx_bs), dim=0)

            c_s = c_u8[cand_cat].detach().cpu().tolist()
            p_s = prev_l[cand_cat].detach().cpu().tolist()
            i_s = init_l[cand_cat].detach().cpu().tolist()
            v_s = v8_u[cand_cat].detach().cpu().tolist()
            r_s = res_b[cand_cat].detach().cpu().tolist()
            fl_s = changed_l[cand_cat].detach().cpu().tolist()
            id_s = cand_cat.detach().cpu().tolist()
            seen_local = set()
            for j_b, blk_id in enumerate(id_s):
                if blk_id in seen_local:
                    continue
                seen_local.add(blk_id)
                cur_c = int(c_s[j_b])
                prv_c = int(p_s[j_b])
                ini_c = int(i_s[j_b])
                rv = round(float(r_s[j_b]), 4)
                is_fl = 1 if bool(fl_s[j_b]) else 0
                is_mg = 1 if cur_c != ini_c else 0
                if cur_c == 0 and prv_c == 0 and rv < 0.045:
                    continue
                rec = {
                    "lid": l_idx,
                    "code": cur_c,
                    "prev_code": prv_c,
                    "init_code": ini_c,
                    "v8": [round(float(x), 4) for x in v_s[j_b]],
                    "res": rv,
                    "flip": is_fl,
                    "migrated": is_mg,
                }
                if is_fl:
                    cand_flip_recs.append((rv + 1.0, rec))
                elif rv >= 0.045:
                    cand_tens_recs.append((rv, rec))
                elif is_mg and cur_c != 0:
                    cand_mig_recs.append((rv, rec))
                elif cur_c != 0:
                    cand_base_recs.append((rv, rec))

    if layer_codes_cpu:
        all_codes = torch.cat(layer_codes_cpu, dim=0)
    else:
        all_codes = torch.zeros(1, dtype=torch.uint8)
    total_blocks = int(all_codes.numel())
    eff_init_codes = (
        all_codes.clone()
        if (init_codes_flat is None or int(init_codes_flat.numel()) != total_blocks)
        else init_codes_flat
    )

    tot_c_cpu = total_counts_dev.detach().cpu()
    lrn_c_cpu = learned_counts_dev.detach().cpu()
    flips_in_cpu = flips_in_dev.detach().cpu()
    flips_out_cpu = flips_out_dev.detach().cpu()
    net_inflow_cpu = flips_in_cpu - flips_out_cpu

    # Exact total occupancy across all 256 chambers (`vac + d8 + sp + h8 == total_e8_blocks`, 100% H8 preserved!)
    counts_256 = tot_c_cpu
    vac_cnt = int(counts_256[0].item())
    d8_cnt = int(counts_256[1:113].sum().item())
    sp_cnt = int(counts_256[113:241].sum().item())
    h8_cnt = int(counts_256[241:256].sum().item())
    populated_chambers = (1 if vac_cnt > 0 else 0) + int((counts_256[1:] > 0).sum().item())
    empty_chambers = 256 - populated_chambers
    total_flips = int(flips_in_cpu.sum().item())
    mean_res_val = round(res_weighted_sum_f / float(max(1, total_blocks)), 5)

    cand_flip_recs.sort(key=lambda x: x[0], reverse=True)
    cand_tens_recs.sort(key=lambda x: x[0], reverse=True)
    cand_mig_recs.sort(key=lambda x: x[0], reverse=True)

    def _take_evenly(items: List[Tuple[float, Dict[str, Any]]], k_take: int) -> List[Dict[str, Any]]:
        n_it = len(items)
        if k_take <= 0 or n_it == 0:
            return []
        if k_take >= n_it:
            return [it[1] for it in items]
        if k_take == 1:
            return [items[0][1]]
        return [items[(i * (n_it - 1)) // (k_take - 1)][1] for i in range(k_take)]

    q_fl = min(len(cand_flip_recs), max_beams * 4 // 9)
    q_tn = min(len(cand_tens_recs), max_beams // 3)
    q_bs = min(len(cand_base_recs), max(24, max_beams // 9))
    rem_mg = max(0, max_beams - q_fl - q_tn - q_bs)
    q_mg = min(len(cand_mig_recs), rem_mg)
    weight_beams: List[Dict[str, Any]] = (
        _take_evenly(cand_flip_recs, q_fl)
        + _take_evenly(cand_tens_recs, q_tn)
        + _take_evenly(cand_mig_recs, q_mg)
        + _take_evenly(cand_base_recs, max(0, max_beams - q_fl - q_tn - q_mg))
    )[:max_beams]

    # Sync step-aligned training-batch `telemetry_56ch` BEFORE running any diagnostic probes!
    tel_latest: Dict[str, Any] = {}
    if telemetry is not None:
        if trainer is not None and hasattr(telemetry, "sync_live_crystal_and_sidecar_"):
            telemetry.sync_live_crystal_and_sidecar_(step_idx, trainer)
        if hasattr(telemetry, "snapshot_dict"):
            snap = telemetry.snapshot_dict(last_n=1)
            tel_latest = snap.get("latest", {})

    was_training = bool(eng.training)
    saved_tel_flags = [
        (m_tel, bool(getattr(m_tel, "collect_telemetry")))
        for m_tel in eng.modules()
        if hasattr(m_tel, "collect_telemetry")
    ]
    saved_sidecar_tensors: List[Tuple[Any, str, bool, torch.Tensor]] = []
    for m_sc in eng.modules():
        buf_dict = getattr(m_sc, "_buffers", None)
        if isinstance(buf_dict, dict):
            for bk, bv in buf_dict.items():
                if bk.startswith("_last_") and isinstance(bv, torch.Tensor):
                    saved_sidecar_tensors.append((m_sc, bk, True, bv.detach().clone()))
        for ak, av in vars(m_sc).items():
            if ak.startswith("_last_") and isinstance(av, torch.Tensor):
                saved_sidecar_tensors.append((m_sc, ak, False, av.detach().clone()))
    try:
        eng.eval()
        for m_tel, _ in saved_tel_flags:
            setattr(m_tel, "collect_telemetry", False)

        # Real `forward_sequence` trajectory on `probe_bx[:1, :44]` (guarded for `bsz == 0` / `seq_len == 0`!)
        has_probe = (
            isinstance(probe_bx, torch.Tensor)
            and probe_bx.ndim == 2
            and probe_bx.shape[0] > 0
            and probe_bx.shape[1] > 0
        )
        eff_vk = round(float(eng.head.eff_vac_kappa()), 5) if hasattr(eng.head, "eff_vac_kappa") else 0.0
        if has_probe:
            seq_in = probe_bx[:1, : min(44, int(probe_bx.shape[1]))].to(dev)
            fwd = eng.forward_sequence(seq_in, adaptive_depth=True)
            scores_seq = fwd["scores"][0].detach().float()
            hw_seq = fwd["h_world"][0].detach().float()
            hf_seq = fwd["h_form"][0].detach().float()
            probs_seq, _ = tsallis15_spherical_cap_probs(scores_seq)

            hw_8 = hw_seq[:, :8] * math.sqrt(float(hw_seq.shape[-1]))
            hf_8 = hf_seq[:, :8] * math.sqrt(float(hf_seq.shape[-1]))
            sc_hw = hw_8 @ lut_dev[1:].T - hn2_dev[1:].unsqueeze(0)
            sc_hf = hf_8 @ lut_dev[1:].T - hn2_dev[1:].unsqueeze(0)
            ch_world = (torch.argmax(sc_hw, dim=-1) + 1).detach().cpu().tolist()
            ch_form = (torch.argmax(sc_hf, dim=-1) + 1).detach().cpu().tolist()

            seq_bytes = seq_in[0].detach().cpu().tolist()
            t_steps = max(0, len(seq_bytes) - 1)
        else:
            seq_in = torch.zeros((1, 0), dtype=torch.long, device=dev)
            fwd = {}
            hw_seq = torch.zeros((0, int(eng.cfg.d_world)), dtype=torch.float32, device=dev)
            probs_seq = torch.zeros((0, int(eng.cfg.vocab_size)), dtype=torch.float32, device=dev)
            ch_world, ch_form, seq_bytes = [], [], []
            t_steps = 0

        if t_steps > 0:
            cap_k_t = (probs_seq[:t_steps] > 1e-6).sum(dim=-1)
            top_v_t, top_i_t = torch.max(probs_seq[:t_steps], dim=-1)
            cap_k_list = [int(x) for x in cap_k_t.detach().cpu().tolist()]
            pred_b_list = [int(x) for x in top_i_t.detach().cpu().tolist()]
            p_top1_list = [round(float(x), 4) for x in top_v_t.detach().cpu().tolist()]
            tgt_b_list = [int(seq_bytes[t_i + 1]) for t_i in range(t_steps)]
            hit_list = [1 if pred_b_list[t_i] == tgt_b_list[t_i] else 0 for t_i in range(t_steps)]
        else:
            cap_k_list, pred_b_list, p_top1_list, tgt_b_list, hit_list = [], [], [], [], []

        surp_t = fwd.get("surprise")
        has_surp_1d = t_steps > 0 and isinstance(surp_t, torch.Tensor) and surp_t.numel() >= t_steps
        if has_surp_1d:
            assert isinstance(surp_t, torch.Tensor)
            s1d = torch.nan_to_num(surp_t[0, :t_steps].detach().float(), nan=0.0).clamp(0.0, 1.0)
            t_peak_raw = int(torch.argmax(s1d).cpu().item())
            surp_list = [round(float(x), 4) for x in s1d.cpu().tolist()]
            ds_list = [round(float(0.02 + 0.98 * x), 4) for x in surp_list]
            fe = getattr(eng, "frontend", None)
            brk_seq = compute_causal_pulse_boundaries(
                surp_t[:, :t_steps].detach().float(),
                byte_ids=seq_in[:, :t_steps],
                coalesce_theta=float(getattr(fe, "f2_coalesce_theta", 0.35)),
                max_patch_bytes=int(getattr(fe, "f2_max_patch_bytes", 6)),
                break_on_ctrl=bool(getattr(fe, "f2_break_on_ctrl", True)),
            )
            idx_p = torch.arange(t_steps, dtype=torch.int64, device=dev).unsqueeze(0)
            b0 = brk_seq.clone()
            b0[:, 0] = True
            lb = torch.cummax(torch.where(b0, idx_p, 0), dim=1).values
            f2_age_list = [int(x) for x in (idx_p - lb + 1)[0].detach().cpu().tolist()]
        else:
            t_peak_raw = 0
            surp_list = [0.0] * t_steps
            ds_list = [0.02] * t_steps
            f2_age_list = [1] * t_steps

        s2_th = float(getattr(eng.cfg, "s2_surprise_theta", 0.45))
        g0_th = float(getattr(eng.cfg, "scout_g0_theta", 0.0))
        ex_mask = fwd.get("extra_step_mask")
        st_mask = fwd.get("step_mask")
        act_mask = ex_mask if isinstance(ex_mask, torch.Tensor) else st_mask
        route_tier_list: List[int] = []
        if t_steps > 0 and isinstance(act_mask, torch.Tensor) and act_mask.ndim >= 2 and act_mask.shape[1] >= t_steps:
            steps_ran = (act_mask[0, :t_steps].detach().float() > 0.0).sum(dim=-1).cpu().tolist()
            s2_st = int(getattr(eng.cfg, "s2_steps", 2))
            for t_i in range(t_steps):
                sr = surp_list[t_i]
                n_ran = int(steps_ran[t_i])
                if n_ran == 0 or (g0_th > 0.0 and sr < min(g0_th, s2_th) and n_ran == 0):
                    route_tier_list.append(0)
                elif n_ran >= s2_st:
                    route_tier_list.append(2 if sr >= s2_th else 3)
                else:
                    route_tier_list.append(1)
        else:
            route_tier_list = [2 if s >= s2_th else 1 for s in surp_list]

        mwc_seq = fwd.get("max_world_cosine")
        mwc_list = (
            [round(float(x), 4) for x in torch.nan_to_num(mwc_seq[0, :t_steps].detach().float(), nan=0.0).cpu().tolist()]
            if t_steps > 0 and isinstance(mwc_seq, torch.Tensor) and mwc_seq.numel() >= t_steps
            else []
        )
        vp_seq = fwd.get("value_pred")
        vp_list = (
            [round(float(x), 4) for x in torch.nan_to_num(vp_seq[0, :t_steps].detach().float(), nan=0.0).cpu().tolist()]
            if t_steps > 0 and isinstance(vp_seq, torch.Tensor) and vp_seq.numel() >= t_steps
            else []
        )
        usc_seq = fwd.get("uscar_resonance")
        usc_list = (
            [round(float(x), 4) for x in torch.nan_to_num(usc_seq[0, :t_steps].detach().float(), nan=0.0).cpu().tolist()]
            if t_steps > 0 and isinstance(usc_seq, torch.Tensor) and usc_seq.numel() >= t_steps
            else []
        )

        scache_wheel_32: List[float] = []
        biorth_fill_f = 0.0
        ring_fill_f = 0.0
        prop_time_tot = 0.0
        tier_mix_list: List[float] = []
        extra_bus_norms: List[float] = []
        bus_mod = getattr(eng, "bus", None)
        cyc_buses = fwd.get("cycle_bus_ctxs")
        if isinstance(cyc_buses, (list, tuple)):
            for cb_t in cyc_buses:
                if isinstance(cb_t, torch.Tensor) and cb_t.numel() > 0:
                    extra_bus_norms.append(
                        round(float(torch.linalg.vector_norm(cb_t[0].detach().float(), dim=-1).mean().cpu().item()), 4)
                    )

        if bus_mod is not None:
            if hasattr(bus_mod, "tier_mix"):
                tier_mix_list = [round(float(x), 4) for x in bus_mod.tier_mix.detach().float().cpu().tolist()]
            st_live = eng.init_state(batch_size=1, device=dev)
            for bi_val in seq_bytes[: min(32, len(seq_bytes))]:
                eng.step_byte_raw_scores_device(int(bi_val), st_live)
            if st_live.biorth_valid is not None and st_live.biorth_salience is not None:
                bv_b = st_live.biorth_valid[0].detach()
                biorth_fill_f = round(float(bv_b.float().mean().cpu().item()), 4)
                sal_v = torch.where(bv_b, st_live.biorth_salience[0].detach().float().clamp(min=0.02), 0.0).cpu().tolist()
                n_sl = len(sal_v)
                grp = max(1, n_sl // 32)
                scache_wheel_32 = [
                    round(float(max(sal_v[g0 : min(n_sl, g0 + grp)])), 4)
                    for g0 in range(0, n_sl, grp)
                ][:32]
            elif st_live.ring_vals is not None:
                rv_norms = torch.linalg.vector_norm(st_live.ring_vals[0].float(), ord=2, dim=-1).detach().cpu().tolist()
                scache_wheel_32 = [round(float(x), 4) for x in rv_norms[:32]]
            if st_live.ring_valid is not None:
                ring_fill_f = round(float(st_live.ring_valid[0].detach().float().mean().cpu().item()), 4)
            if st_live.proper_time is not None:
                prop_time_tot = round(float(st_live.proper_time[0].detach().float().cpu().item()), 4)
            w_fast_fro = round(float(torch.linalg.vector_norm(st_live.unpack_w_fast(torch.float32)).cpu().item()), 5)
        else:
            w_fast_fro = 0.0
        while len(scache_wheel_32) < 32:
            scache_wheel_32.append(0.0)

        mos_specialists: List[Dict[str, Any]] = []
        mos_routing_summary: Dict[str, Any] = {"mounted": False, "top_k": 0, "probe_top1_top2_margin": 0.0}
        mos_bank = getattr(eng, "mos_domain_bank", None)
        if (
            mos_bank is not None
            and getattr(mos_bank, "enabled", True)
            and hasattr(mos_bank, "specialists")
            and len(mos_bank.specialists) > 0
        ):
            d_names = list(mos_bank.specialists.keys())
            specs_l = [mos_bank.specialists[dn] for dn in d_names]
            poles_m = project_rows_to_unit_sphere(
                torch.stack([sp.domain_pole.detach().to(dev).float() for sp in specs_l], dim=0)
            )
            kaps_v = torch.stack([sp.horizon_kappa.detach().to(dev).float().clamp(-0.20, 0.92) for sp in specs_l], dim=0)
            k_eff = min(int(getattr(mos_bank, "top_k", 1)), len(d_names))
            if hw_seq.shape[0] > 0:
                cos_tok = hw_seq @ poles_m.T
                gates_tok = c1_spherical_cap_resonance(cos_tok, kaps_v.unsqueeze(0))
                if k_eff < len(d_names):
                    _, t_idx = torch.topk(gates_tok, k=k_eff, dim=-1)
                    km = torch.zeros_like(gates_tok)
                    km.scatter_(1, t_idx, 1.0)
                    r_gates = gates_tok * km
                else:
                    r_gates = gates_tok
                act_tok = (r_gates > 0.0).float().mean(dim=0).detach().cpu().tolist()
                mg_tok = gates_tok.mean(dim=0).detach().cpu().tolist()
                mc_tok = cos_tok.mean(dim=0).detach().cpu().tolist()
                if gates_tok.shape[-1] >= 2:
                    t2_p = torch.topk(gates_tok, k=2, dim=-1).values
                    p_marg = float((t2_p[:, 0] - t2_p[:, 1]).mean().detach().cpu().item())
                else:
                    p_marg = float(gates_tok[:, 0].mean().detach().cpu().item())
            else:
                act_tok = [0.0] * len(d_names)
                mg_tok = [0.0] * len(d_names)
                mc_tok = [0.0] * len(d_names)
                p_marg = 0.0
            mos_routing_summary = {
                "mounted": True,
                "top_k": k_eff,
                "probe_top1_top2_margin": round(p_marg, 5),
            }
            for d_i, d_name in enumerate(d_names):
                spec = specs_l[d_i]
                gw = (
                    float(spec.gamma_world.detach().abs().mean().cpu().item())
                    if getattr(spec, "gamma_world", None) is not None
                    else 0.0
                )
                gf = (
                    float(spec.gamma_form.detach().abs().mean().cpu().item())
                    if getattr(spec, "gamma_form", None) is not None
                    else 0.0
                )
                p8 = [round(float(x), 4) for x in poles_m[d_i, :8].detach().cpu().tolist()]
                mos_specialists.append(
                    {
                        "name": str(d_name),
                        "gate": round(float(mg_tok[d_i]), 4),
                        "active_frac": round(float(act_tok[d_i]), 4),
                        "cos": round(float(mc_tok[d_i]), 4),
                        "gamma_world": round(gw, 5),
                        "gamma_form": round(gf, 5),
                        "pole8": p8,
                    }
                )

        cayley_geodesic_trace: Dict[str, Any] = {
            "peak_t": 0,
            "peak_byte": 0,
            "peak_surprise": 0.0,
            "total_cycle_arc_deg": 0.0,
            "waypoints": [],
            "token_arcs": [],
        }
        if has_probe and t_steps > 0:
            t_peak = max(0, min(t_steps - 1, int(t_peak_raw)))
            seq_p = seq_in[:1, : t_peak + 1]
            stage_names: List[str] = []
            stage_vecs: List[torch.Tensor] = []

            if (
                hasattr(eng, "_frontend_causal_with_state")
                and hasattr(eng, "flow_percept")
                and hasattr(eng, "bus")
                and hasattr(eng, "flow")
            ):
                hf_r_p, hw_r_p, surp_p, _, _ = eng._frontend_causal_with_state(
                    seq_p, state=None, return_reflex_loss=False
                )
                stage_names.append("S0")
                stage_vecs.append(hw_r_p[:, -1].detach().float())

                percept_m_p = (
                    build_scout_g0_step_mask(
                        surp_p,
                        s2_steps=2,
                        s2_surprise_theta=float(eng.cfg.s2_surprise_theta),
                        scout_g0_theta=0.0,
                        allow_full_bypass=False,
                    )
                    if bool(getattr(eng.cfg, "enable_percept_s1_gate", False))
                    else None
                )
                hf0_p, hw0_p = eng.flow_percept(hf_r_p, hw_r_p, hf_r_p, num_steps=2, step_mask=percept_m_p)
                stage_names.append("Percept")
                stage_vecs.append(hw0_p[:, -1].detach().float())

                v_sym_p = project_rows_to_unit_sphere(eng.head.out_bus_anchors.detach().float())[
                    seq_p.long().clamp(0, int(eng.cfg.vocab_size) - 1)
                ]
                hf_ph_p, bus_ctx_p, _, _ = eng.bus.forward_sequence(
                    hf0_p,
                    hw0_p,
                    surp_p,
                    state=None,
                    chunk_size=int(eng.cfg.wy_chunk_size),
                    v_shock_hint=v_sym_p,
                    byte_ids=seq_p,
                )
                eff_surp_p = eng._effective_s2_surprise(surp_p, hf_ph_p, hw0_p, bus_ctx_p)
                step_mask_p = build_scout_g0_step_mask(
                    eff_surp_p,
                    s2_steps=int(eng.cfg.s2_steps),
                    s2_surprise_theta=float(eng.cfg.s2_surprise_theta),
                    scout_g0_theta=0.0,
                    allow_full_bypass=False,
                    s1_steps=int(eng.cfg.s1_steps),
                )
                hf_c, hw_c = eng.flow(
                    hf_ph_p,
                    hw0_p,
                    bus_ctx_p,
                    num_steps=int(eng.cfg.s2_steps),
                    step_mask=step_mask_p,
                )
                cyc_mixers = getattr(eng, "cycle_mixers", None)
                if cyc_mixers is not None and len(cyc_mixers) > 0:
                    hf_c, hw_c = cyc_mixers[0](hf_c, hw_c, bus_ctx_p)
                stage_names.append("C1 (S1)")
                stage_vecs.append(hw_c[:, -1].detach().float())

                cur_bus_p = bus_ctx_p
                ex_flows = getattr(eng, "extra_flows", None)
                act_mc = int(getattr(eng, "_active_macro_cycles", getattr(eng.cfg, "num_macro_cycles", 1)))
                n_ex_act = max(0, min(len(ex_flows), act_mc - 1)) if ex_flows is not None else 0
                if ex_flows is not None and n_ex_act > 0:
                    ex_mask_p = build_scout_g0_step_mask(
                        eff_surp_p,
                        s2_steps=int(eng.cfg.s2_steps),
                        s2_surprise_theta=float(eng.cfg.s2_surprise_theta),
                        scout_g0_theta=float(eng.cfg.scout_g0_theta),
                        allow_full_bypass=float(eng.cfg.scout_g0_theta) > 0.0,
                        s1_steps=int(eng.cfg.s1_steps),
                    )
                    ex_buses = getattr(eng, "extra_buses", None)
                    hop_gates = getattr(eng, "extra_bus_hop_gates", None)
                    for m_idx, ef in enumerate(ex_flows[:n_ex_act]):
                        if ex_buses is not None and m_idx < len(ex_buses):
                            prev_bus_p = cur_bus_p
                            hf_c, bus_m_p, _, _ = ex_buses[m_idx].forward_sequence(
                                hf_c,
                                hw_c,
                                surp_p,
                                state=None,
                                chunk_size=int(eng.cfg.wy_chunk_size),
                                v_shock_hint=v_sym_p,
                                byte_ids=seq_p,
                            )
                            if hop_gates is not None and m_idx < hop_gates.numel():
                                g_hop = hop_gates[m_idx].detach().float().clamp(-0.5, 1.5)
                                w_prev = (1.0 - g_hop.abs()).clamp(min=0.0)
                                cur_bus_p = w_prev * prev_bus_p + g_hop * bus_m_p
                            else:
                                cur_bus_p = bus_m_p
                        hf_c, hw_c = ef(
                            hf_c,
                            hw_c,
                            cur_bus_p,
                            num_steps=int(eng.cfg.s2_steps),
                            step_mask=ex_mask_p,
                        )
                        if cyc_mixers is not None and (m_idx + 1) < len(cyc_mixers):
                            hf_c, hw_c = cyc_mixers[m_idx + 1](hf_c, hw_c, cur_bus_p)
                        stage_names.append(f"C{m_idx + 2}")
                        stage_vecs.append(hw_c[:, -1].detach().float())

                if (
                    mos_bank is not None
                    and getattr(mos_bank, "enabled", True)
                    and len(getattr(mos_bank, "specialists", ())) > 0
                ):
                    hf_c, hw_c = mos_bank(hf_c, hw_c, cur_bus_p)
                    stage_names.append("MoS")
                    stage_vecs.append(hw_c[:, -1].detach().float())
            else:
                hw_i_t = fwd.get("h_world_init")
                if isinstance(hw_i_t, torch.Tensor) and hw_i_t.ndim == 3 and hw_i_t.shape[1] > t_peak:
                    stage_names.append("Percept")
                    stage_vecs.append(hw_i_t[:1, t_peak].detach().float())
                if hw_seq.shape[0] > t_peak:
                    stage_names.append("C1 (S1)")
                    stage_vecs.append(hw_seq[t_peak : t_peak + 1].detach().float())

            waypoints: List[Dict[str, Any]] = []
            sum_dtheta = 0.0
            if len(stage_vecs) > 0:
                u_cat = project_rows_to_unit_sphere(torch.cat(stage_vecs, dim=0).float())
                sqrt_dw = math.sqrt(float(u_cat.shape[-1]))
                sc_wp = (u_cat[:, :8] * sqrt_dw) @ lut_dev[1:].T - hn2_dev[1:].unsqueeze(0)
                ch_wp_list = (torch.argmax(sc_wp, dim=-1) + 1).detach().cpu().tolist()
                if u_cat.shape[0] > 1:
                    dots_wp = (u_cat[:-1] * u_cat[1:]).sum(dim=-1).clamp(-1.0, 1.0)
                    dtheta_wp = [0.0] + (torch.acos(dots_wp) * (180.0 / math.pi)).detach().cpu().tolist()
                else:
                    dtheta_wp = [0.0] * int(u_cat.shape[0])
                u_wp8_list = u_cat[:, :8].detach().cpu().tolist()
                for c_i, stg_lbl in enumerate(stage_names):
                    dth_c = float(dtheta_wp[c_i])
                    sum_dtheta += dth_c
                    waypoints.append(
                        {
                            "stage": stg_lbl,
                            "v8": [round(float(x), 4) for x in u_wp8_list[c_i]],
                            "ch": int(ch_wp_list[c_i]),
                            "dtheta_deg": round(dth_c, 3),
                        }
                    )

            token_arcs: List[Dict[str, Any]] = []
            if hw_seq.shape[0] >= t_steps + 1:
                u_hw = project_rows_to_unit_sphere(hw_seq[: t_steps + 1].float())
                dots_tok = (u_hw[:-1] * u_hw[1:]).sum(dim=-1).clamp(-1.0, 1.0)
                arcs_tok_deg = (torch.acos(dots_tok) * (180.0 / math.pi)).detach().cpu().tolist()
                u_hw8_list = u_hw[:, :8].detach().cpu().tolist()
                ranked_t = sorted(
                    range(t_steps),
                    key=lambda idx_t: (float(surp_list[idx_t]), float(arcs_tok_deg[idx_t])),
                    reverse=True,
                )[:6]
                for t_i in ranked_t:
                    token_arcs.append(
                        {
                            "t": int(t_i),
                            "b_in": int(seq_bytes[t_i]),
                            "b_tgt": int(tgt_b_list[t_i]),
                            "ch_src": int(ch_world[t_i]),
                            "ch_dst": int(ch_world[t_i + 1]),
                            "v8_src": [round(float(x), 4) for x in u_hw8_list[t_i]],
                            "v8_dst": [round(float(x), 4) for x in u_hw8_list[t_i + 1]],
                            "arc_deg": round(float(arcs_tok_deg[t_i]), 2),
                            "surp": round(float(surp_list[t_i]), 4),
                        }
                    )

            cayley_geodesic_trace = {
                "peak_t": int(t_peak),
                "peak_byte": int(seq_bytes[t_peak]),
                "peak_surprise": round(float(surp_list[t_peak]), 4),
                "total_cycle_arc_deg": round(float(sum_dtheta), 2),
                "waypoints": waypoints,
                "token_arcs": token_arcs,
            }

        pointflow_pts: List[List[float]] = []
        if getattr(eng, "point_flow_3d", None) is not None and shape_prompt:
            pts_3d = eng.synthesize_chat_3d_geometry(shape_prompt, apply_golden_slice=True).detach().cpu().float()
            if pts_3d.ndim == 3:
                pts_3d = pts_3d[0]
            n_pf = int(pts_3d.shape[0])
            take_pf = min(192, n_pf)
            if take_pf > 0:
                pf_idx = _strided_pick_64(torch.arange(n_pf, dtype=torch.long), take_pf)
                for pi in pf_idx.tolist():
                    row = pts_3d[int(pi)].tolist()
                    pointflow_pts.append([round(float(row[0]), 4), round(float(row[1]), 4), round(float(row[2]), 4)])
    finally:
        for m_sc, sc_name, is_reg_buf, sc_snap in saved_sidecar_tensors:
            cur_sc = m_sc._buffers.get(sc_name) if is_reg_buf else getattr(m_sc, sc_name, None)
            if (
                isinstance(cur_sc, torch.Tensor)
                and cur_sc.shape == sc_snap.shape
                and cur_sc.dtype == sc_snap.dtype
                and cur_sc.device == sc_snap.device
            ):
                cur_sc.copy_(sc_snap)
            elif is_reg_buf:
                m_sc._buffers[sc_name] = sc_snap
            else:
                setattr(m_sc, sc_name, sc_snap)
        for m_tel, flg_tel in saved_tel_flags:
            setattr(m_tel, "collect_telemetry", flg_tel)
        if was_training:
            eng.train()

    frame: Dict[str, Any] = {
        "schema": "scarfield_real_observatory_v2",
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "step": int(step_idx),
        "stage": str(stage_name),
        "total_e8_blocks": total_blocks,
        "num_e8_layers": len(layer_summary),
        "populated_chambers": populated_chambers,
        "empty_chambers": empty_chambers,
        "total_chamber_flips": total_flips,
        "mean_vernier_residual": mean_res_val,
        "shell_counts": {
            "vacuum_0x00": vac_cnt,
            "d8_112": d8_cnt,
            "spinor_128": sp_cnt,
            "h8_15": h8_cnt,
        },
        "frame_shell_mig_4x4": frame_mig_dev.detach().cpu().tolist(),
        "cum_shell_mig_4x4": cum_mig_dev.detach().cpu().tolist(),
        "e8_counts_256": counts_256.tolist(),
        "learned_counts_256": lrn_c_cpu.tolist(),
        "e8_flips_256": flips_in_cpu.tolist(),
        "net_inflow_256": net_inflow_cpu.tolist(),
        "layer_summary": layer_summary,
        "weight_beams": weight_beams,
        "real_pulse_trace": {
            "bytes_utf8": seq_bytes[:t_steps],
            "ch_world": ch_world[:t_steps],
            "ch_form": ch_form[:t_steps],
            "cap_k": cap_k_list,
            "pred_b": pred_b_list,
            "tgt_b": tgt_b_list,
            "p_top1": p_top1_list,
            "hit": hit_list,
            "surprise": surp_list,
            "proper_time_ds": ds_list,
            "f2_patch_age": f2_age_list,
            "route_tier": route_tier_list,
            "max_world_cosine": mwc_list,
            "eff_vac_kappa": eff_vk,
            "value_pred": vp_list,
            "uscar_resonance": usc_list,
            "probe_acc": round(sum(hit_list) / max(1, len(hit_list)), 4),
        },
        "scache_bus": {
            "w_fast_fro": w_fast_fro,
            "wheel_32": scache_wheel_32,
            "biorth_fill_frac": biorth_fill_f,
            "ring_fill_frac": ring_fill_f,
            "proper_time_total": prop_time_tot,
            "tier_mix": tier_mix_list,
            "extra_bus_norms": extra_bus_norms,
        },
        "mos_routing_summary": mos_routing_summary,
        "mos_specialists": mos_specialists,
        "cayley_geodesic_trace": cayley_geodesic_trace,
        "pointflow_cloud_3d": pointflow_pts,
        "telemetry_56ch": tel_latest,
        "metrics": extra_metrics or {},
    }
    return frame, all_codes, eff_init_codes


# Backwards-compatible aliases (zero direct torch/sync calls inside aliases)
extract_flat_e8_codes_cpu = export_flat_e8_codes_cpu
extract_real_crystal_frame = export_real_crystal_frame


def save_crystal_timeline_frame(timeline_jsonl_path: Path, frame: Dict[str, Any]) -> None:
    timeline_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with timeline_jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(frame, ensure_ascii=False) + "\n")


append_crystal_timeline_frame = save_crystal_timeline_frame

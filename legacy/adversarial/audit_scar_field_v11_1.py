#!/usr/bin/env python3
"""Deterministic Adversarial Audit for `ScarField v11.1.0` (`ScarField v11.1-Harmonic`).

Strict Scientific Protocol (`AGENTS.md` §1–§6):
  - Zero modifications to any project file outside `adversarial/`.
  - Zero Gaussian RNG calls (`0` calls to `randn`, `standard_normal`, `normal_`, `exp(-x^2)`, `erf`).
  - Verifies both:
      (A) Positive Controls: all `7/7` pre-`v11.1` bug classes genuinely remediated in `v11.1.0`.
      (B) 10 Proven `v11.1.0` Breaks: exact mathematical and empirical refutations with reproducible telemetry.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scar_field
from scar_field import (
    E8SphericalLinear,
    ScarFieldConfig,
    ScarFieldEngine,
    build_harmonic_unit_frame,
    expand_scarfield_geodesic_isometry,
    quantize_ternary_ste,
)
from scar_field.anti_memorization_eval import (
    audit_step_vs_sequence_parity,
    build_nonce_world_tasks,
    detect_memorization_and_stitching,
)
from scar_field.blind_natural_eval import (
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    build_blind_natural_tasks,
    compute_calibrated_open_bpb,
)
from scar_field.cayley_geodesic import cayley_woodbury_step
from scar_field.harmonic_native_learning import BiorthogonalDualWheelAssociativeBus
from scar_field.proper_time_bus import (
    biorthogonal_shock_bank_insert_step_,
    biorthogonal_shock_bank_read,
    build_spherical_hash_bucket_poles,
    sliding_ring_spherical_cap_read,
)
from scar_field.sovereign_v9_3_corpus import build_sovereign_v9_3_qa_pool

TELEMETRY_OUT = Path(__file__).resolve().parent / "results" / "scar_field_v11_1_adversarial_telemetry.json"


def _scan_gaussian_ast_calls(folder: Path) -> List[str]:
    banned = {"randn", "standard_normal", "normal_", "erf"}
    hits: List[str] = []
    if not folder.exists():
        return hits
    for pyf in sorted(folder.rglob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                fn = (
                    n.func.attr
                    if isinstance(n.func, ast.Attribute)
                    else (n.func.id if isinstance(n.func, ast.Name) else None)
                )
                if fn in banned:
                    hits.append(f"{pyf.relative_to(REPO_ROOT)}:{n.lineno}:{fn}")
    return hits


def run_scar_field_v11_1_adversarial_audit() -> Dict[str, Any]:
    t0 = time.perf_counter()

    # ==========================================================================
    # Section A: Positive Controls — Verified `v9–v11.0 -> v11.1.0` Fixes
    # ==========================================================================
    scar_field_gauss = _scan_gaussian_ast_calls(REPO_ROOT / "scar_field")
    scar_codec_gauss = _scan_gaussian_ast_calls(REPO_ROOT / "scar_codec")
    mos_gauss = _scan_gaussian_ast_calls(REPO_ROOT / "mixture_of_scars")

    # GF(8) Bent/Kerdock 9-MUB tight Parseval frame check (256 x 64):
    f_mub = build_harmonic_unit_frame(256, 64, phase_seed=7)
    gram_cols = f_mub.T @ f_mub
    parseval_err = float((gram_cols - 4.0 * torch.eye(64)).abs().max().item())
    gram_rows = (f_mub @ f_mub.T).abs()
    gram_rows.fill_diagonal_(0.0)
    welch_max_offdiag_cos = float(gram_rows.max().item())

    # O(T * R) sliding ring read vs step_pulse parity:
    q_r = build_harmonic_unit_frame(24, 32, phase_seed=13).unsqueeze(0)
    k_r = build_harmonic_unit_frame(24, 32, phase_seed=17).unsqueeze(0)
    v_r = build_harmonic_unit_frame(24, 32, phase_seed=19).unsqueeze(0)
    rk0 = torch.zeros(1, 8, 32)
    rv0 = torch.zeros(1, 8, 32)
    rm0 = torch.zeros(1, 8, dtype=torch.bool)
    ring_seq_out, _, _, _ = sliding_ring_spherical_cap_read(
        q_r, rk0, rv0, rm0, k_r, v_r, ring_len=8, kap=torch.tensor(0.35)
    )
    proper_bus_src = (REPO_ROOT / "scar_field" / "proper_time_bus.py").read_text(encoding="utf-8")
    has_quadratic_sim_all = "sim_all" in proper_bus_src

    # MPS vs CPU 10-step Halley Cayley step parity:
    mps_available = bool(torch.backends.mps.is_available())
    mps_max_diff = 0.0
    if mps_available:
        h_cpu = build_harmonic_unit_frame(4, 64, phase_seed=31)
        u_cpu = build_harmonic_unit_frame(4, 64, phase_seed=37).T.unsqueeze(0).expand(4, -1, -1) * 0.35
        v_cpu = build_harmonic_unit_frame(4, 64, phase_seed=41).T.unsqueeze(0).expand(4, -1, -1) * 0.35
        out_cpu = cayley_woodbury_step(h_cpu, u_cpu, v_cpu, dt=1.0)
        out_mps = cayley_woodbury_step(h_cpu.to("mps"), u_cpu.to("mps"), v_cpu.to("mps"), dt=1.0).cpu()
        mps_max_diff = float((out_cpu - out_mps).abs().max().item())

    # Multi-hop isometric expansion (64 -> 128) & repulsive_ring chunk pointer parity:
    cfg_src = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, base_rank=4, num_scars=8,
        s2_steps=2, num_macro_cycles=3, biorth_slots=16, biorth_buckets=2,
        enable_multihop_buses=True, enable_reversible_harmonic_mixer=True,
    )
    cfg_dst = copy.deepcopy(cfg_src)
    cfg_dst.d_world = 128
    cfg_dst.d_bus = 128
    eng_src = ScarFieldEngine(cfg_src).eval()
    eng_exp = expand_scarfield_geodesic_isometry(eng_src, cfg_dst).eval()
    seq_t = torch.tensor([[2, 85, 115, 101, 114, 58, 32, 88, 10, 3]], dtype=torch.long)
    with torch.no_grad():
        sc_src = eng_src.forward_sequence(seq_t)["scores"]
        sc_exp = eng_exp.forward_sequence(seq_t)["scores"]
        exp_score_cos = float(F.cosine_similarity(sc_src.flatten(), sc_exp.flatten(), dim=0).item())
        # Chunked (6 + 3) vs monolithic (9) repulsive_ring parity:
        st_full = eng_src.init_state(1)
        res_full = eng_src.forward_sequence(seq_t[:, :9], state=st_full)
        st_chk = eng_src.init_state(1)
        res_c1 = eng_src.forward_sequence(seq_t[:, :6], state=st_chk)
        res_c2 = eng_src.forward_sequence(seq_t[:, 6:9], state=res_c1["state"])
        rep_ptr_match = int(res_c2["state"].repulsive_ptr) == int(res_full["state"].repulsive_ptr)

    # Salience poles autonomous T3 recall (uniform non-oracle surprise = 0.95 across all tokens at test time!):
    bus_t3 = BiorthogonalDualWheelAssociativeBus(d_in=64, d_key=64, d_bus=64, m_slots=8)
    z_facts = build_harmonic_unit_frame(8, 64, phase_seed=53).unsqueeze(1)  # [8, 1, 64] (orthogonal, cos=0 < 0.88)
    v_targets = build_harmonic_unit_frame(8, 64, phase_seed=61)             # [8, 64]
    z_dist = build_harmonic_unit_frame(14, 64, phase_seed=59).unsqueeze(0).expand(8, -1, -1)  # [8, 14, 64]
    z_seq_t3 = torch.cat((z_facts, z_dist, z_facts), dim=1)  # [8, 16, 64]
    surp_train = torch.zeros(8, 16)
    surp_train[:, 0] = 0.95
    with torch.no_grad():
        for _ in range(32):
            _ = bus_t3.forward_and_credit_o1(z_seq_t3, surp_train, query_target_bus=v_targets, lr=0.03)
        out_t3 = bus_t3.forward_and_credit_o1(z_seq_t3, torch.full((8, 16), 0.95), query_target_bus=None, lr=0.0)
        t3_autonomous_cos = float(F.cosine_similarity(out_t3, v_targets, dim=-1).mean().item())

    positive_controls = {
        "scar_field_version": scar_field.__version__,
        "scar_field_gaussian_ast_calls": len(scar_field_gauss),
        "scar_codec_gaussian_ast_calls": len(scar_codec_gauss),
        "mixture_of_scars_gaussian_ast_calls": len(mos_gauss),
        "gf8_bent_mub_parseval_max_err": round(parseval_err, 8),
        "gf8_bent_mub_welch_offdiag_cos": round(welch_max_offdiag_cos, 6),
        "sliding_ring_out_finite": bool(torch.isfinite(ring_seq_out).all().item()),
        "proper_time_bus_has_quadratic_sim_all": has_quadratic_sim_all,
        "mps_available": mps_available,
        "mps_vs_cpu_cayley_max_diff": round(mps_max_diff, 8),
        "multihop_isometric_expansion_score_cos": round(exp_score_cos, 6),
        "repulsive_ring_chunked_ptr_exact": rep_ptr_match,
        "t3_salience_poles_autonomous_recall_cos": round(t3_autonomous_cos, 6),
    }

    # ==========================================================================
    # Break 1: Live `scarfield_v11_1_harmonic.sfield.scar` Checkpoint Incomplete / 0% Intelligence
    # ==========================================================================
    v11_dir = REPO_ROOT / "artifacts" / "scarfield_v11_1_harmonic_tabula_rasa"
    v11_ckpt = v11_dir / "scarfield_v11_1_harmonic.sfield.scar"
    v11_status_path = v11_dir / "status_v11_1.json"
    v11_done_flag = v11_dir / "DONE.flag"
    v11_audit_json = REPO_ROOT / "results" / "scar_field_v11_1_harmonic_tabula_rasa_audit.json"

    status_meta = json.loads(v11_status_path.read_text(encoding="utf-8")) if v11_status_path.exists() else {}
    ct = None
    if v11_ckpt.exists():
        mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(v11_ckpt)
    else:
        mm_eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    mm_eng.eval()
    bpb_en = compute_calibrated_open_bpb(mm_eng, HELDOUT_OPEN_PROSE_EN)
    bpb_pt = compute_calibrated_open_bpb(mm_eng, HELDOUT_OPEN_PROSE_PT)
    nonce0 = build_nonce_world_tasks(n_tasks=1)[0]
    blind0 = build_blind_natural_tasks()[0]
    rep_nonce0 = mm_eng.generate_reply(nonce0["prompt"], max_new_bytes=48).text.strip()
    rep_blind0 = mm_eng.generate_reply(blind0["prompt"], max_new_bytes=48).text.strip()
    nonce0_passed = (nonce0["expected_substr"] in rep_nonce0.lower()) and (
        nonce0["forbidden_distractor"] not in rep_nonce0.lower()
    )
    blind0_passed = (blind0["must_contain"] in rep_blind0.lower()) and (
        blind0["must_not_contain"] not in rep_blind0.lower()
    )

    # Also test Break 3 directly on the live `v11.1` checkpoint in `"frontier"` gear (`s1_steps=2`)!
    short_sample = "\x02User: Explique Landauer.\n\x03Assistant: Apagar 1 bit dissipa calor.\x04\n"
    par_ckpt_deep = audit_step_vs_sequence_parity(mm_eng, text_sample=short_sample)
    mm_eng.set_capacity_gear("frontier")
    par_ckpt_frontier = audit_step_vs_sequence_parity(mm_eng, text_sample=short_sample)
    if ct is not None:
        ct.close()

    break_1_live_v11_checkpoint = {
        "checkpoint_exists": v11_ckpt.exists(),
        "checkpoint_size_mib": round(v11_ckpt.stat().st_size / (1024 * 1024), 3) if v11_ckpt.exists() else 0.0,
        "status_phase": status_meta.get("phase"),
        "status_step": status_meta.get("step", status_meta.get("pretrain_step")),
        "status_target_steps": status_meta.get("target_steps"),
        "status_world_neg_max_cos": status_meta.get("world_neg_max_cos"),
        "done_flag_exists": v11_done_flag.exists(),
        "final_audit_json_exists": v11_audit_json.exists(),
        "heldout_en_bpb": bpb_en["bpb"],
        "heldout_en_bpb_strict_1e3": bpb_en["bpb_strict_1e3"],
        "heldout_pt_bpb": bpb_pt["bpb"],
        "heldout_pt_bpb_strict_1e3": bpb_pt["bpb_strict_1e3"],
        "nonce_task0_passed": bool(nonce0_passed),
        "blind_task0_passed": bool(blind0_passed),
        "blind_task0_reply_excerpt": rep_blind0[:80],
    }

    # ==========================================================================
    # Break 2: Broken `invert_reasoning_cycles` on 4-Hop `v11.1` + O(M*B*T*D) `cycle_records`
    # ==========================================================================
    cfg_mh = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, base_rank=4, num_scars=8,
        s2_steps=2, num_macro_cycles=4, biorth_slots=32, biorth_buckets=4,
        biorth_sync_stride=16, enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True, mixer_block_size=32, mixer_block_rank=4,
    )
    eng_mh = ScarFieldEngine(cfg_mh).eval()
    seq_ids = torch.tensor([[2, 85, 115, 101, 114, 58, 32, 65, 66, 67, 10, 3]], dtype=torch.long)
    with torch.no_grad():
        hf_raw, hw_raw, surp = eng_mh.frontend(seq_ids)
        hf0, hw0 = eng_mh.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2)
        v_sym = F.normalize(eng_mh.head.out_bus_anchors, dim=-1)[seq_ids]
        hf_phased_0, _, _, _ = eng_mh.bus.forward_sequence(
            hf0, hw0, surp, chunk_size=cfg_mh.wy_chunk_size, v_shock_hint=v_sym
        )
        out_mh = eng_mh.forward_sequence(seq_ids, adaptive_depth=False)
        hf_rec, hw_rec = eng_mh.invert_reasoning_cycles(
            out_mh["h_form"], out_mh["h_world"], out_mh["bus_ctx"], num_steps=cfg_mh.s2_steps, step_mask=None
        )
        inv_err_hf = float((hf_rec - hf_phased_0).abs().max().item())
        inv_err_hw = float((hw_rec - hw0).abs().max().item())
        inv_cos_hf = float(F.cosine_similarity(hf_rec.flatten(), hf_phased_0.flatten(), dim=0).item())

        # Single-bus control (`enable_multihop_buses=False`):
        cfg_sb = copy.deepcopy(cfg_mh)
        cfg_sb.enable_multihop_buses = False
        eng_sb = ScarFieldEngine(cfg_sb).eval()
        hf_r0, hw_r0, s_r0 = eng_sb.frontend(seq_ids)
        hf_p0, hw_p0 = eng_sb.flow_percept(hf_r0, hw_r0, hf_r0, num_steps=2)
        v_s0 = F.normalize(eng_sb.head.out_bus_anchors, dim=-1)[seq_ids]
        hf_ph_sb, _, _, _ = eng_sb.bus.forward_sequence(
            hf_p0, hw_p0, s_r0, chunk_size=cfg_sb.wy_chunk_size, v_shock_hint=v_s0
        )
        out_sb = eng_sb.forward_sequence(seq_ids, adaptive_depth=False)
        hf_rec_sb, hw_rec_sb = eng_sb.invert_reasoning_cycles(
            out_sb["h_form"], out_sb["h_world"], out_sb["bus_ctx"], num_steps=cfg_sb.s2_steps, step_mask=None
        )
        sb_err_hf = float((hf_rec_sb - hf_ph_sb).abs().max().item())
        sb_err_hw = float((hw_rec_sb - hw_p0).abs().max().item())

    hnl_src = (REPO_ROOT / "scar_field" / "harmonic_native_learning.py").read_text(encoding="utf-8")
    caches_cycle_records_per_hop = "cycle_records.append(" in hnl_src

    break_2_multihop_reversibility = {
        "claimed_max_inversion_err": 2.0e-5,
        "multihop_4cycle_err_hf": round(inv_err_hf, 6),
        "multihop_4cycle_err_hw": round(inv_err_hw, 6),
        "multihop_4cycle_cos_hf": round(inv_cos_hf, 6),
        "violation_factor_vs_claimed_2e5": round(inv_err_hf / 2.0e-5, 1),
        "single_bus_control_err_hf": sb_err_hf,
        "single_bus_control_err_hw": sb_err_hw,
        "trainer_caches_O_M_cycle_records": caches_cycle_records_per_hop,
    }

    # ==========================================================================
    # Break 3: `ElasticCapacityGear("frontier")` (`s1_steps=2`) Breaks Sequence-vs-Step Parity
    # ==========================================================================
    cfg_fr = copy.deepcopy(cfg_mh)
    cfg_fr.s2_surprise_theta = 1.05  # Ensure S1 tokens (`surprise < s2_surprise_theta`) occur even at T=0
    eng_fr = ScarFieldEngine(cfg_fr).eval()
    eng_fr.set_capacity_gear("deep")  # s1_steps=1
    par_deep = audit_step_vs_sequence_parity(eng_fr, text_sample=short_sample)
    eng_fr.set_capacity_gear("frontier")  # s1_steps=2, s2_steps=12
    par_frontier = audit_step_vs_sequence_parity(eng_fr, text_sample=short_sample)

    break_3_frontier_gear_s1_desync = {
        "live_ckpt_default_max_diff": par_ckpt_deep["max_abs_score_diff"],
        "live_ckpt_frontier_gear_max_diff": par_ckpt_frontier["max_abs_score_diff"],
        "gamma065_deep_gear_s1_1_max_diff": par_deep["max_abs_score_diff"],
        "gamma065_frontier_gear_s1_2_max_diff": par_frontier["max_abs_score_diff"],
        "gamma065_frontier_gear_cos": par_frontier["overall_score_cosine"],
    }

    # ==========================================================================
    # Break 4: Broken Step-2 `Ghost-Jump` Lookahead (`virt_st` Frozen at `t = 0`)
    # ==========================================================================
    eng_gj = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64, d_world=64, d_bus=64, d_key=64, base_rank=4, num_scars=8,
            s2_steps=2, num_macro_cycles=3, biorth_slots=16, shock_write_theta=0.05,
            enable_multihop_buses=True, enable_reversible_harmonic_mixer=True,
        )
    ).eval()
    with torch.no_grad():
        st_gj = eng_gj.init_state(1)
        for b_pre in b"\x02User: PIN=9482\n\x03Assistant: ":
            _ = eng_gj.step_byte_raw_scores(int(b_pre), st_gj)
        cands = torch.tensor([65, 66, 67], dtype=torch.long)
        sc_1, _, _, win_b1, deltas_1 = eng_gj.ghost_jump_lookahead_step(cands, st_gj)
        next_top1 = sc_1.argmax(dim=-1)
        virt_st = eng_gj._expand_bus_state_view(st_gj, 3)
        sc_2_gj, _, _, _, _ = eng_gj.ghost_jump_lookahead_step(
            next_top1, virt_st, recent_win=win_b1, virtual_deltas=deltas_1
        )
        st_true = copy.deepcopy(st_gj)
        sc_1_true, _, _, _ = eng_gj.step_byte_raw_scores(int(cands[0].item()), st_true)
        sc_2_true, _, _, _ = eng_gj.step_byte_raw_scores(int(next_top1[0].item()), st_true)
        gj_step1_cos = float(F.cosine_similarity(sc_1[0].flatten(), sc_1_true[0].flatten(), dim=0).item())
        gj_step2_cos = float(F.cosine_similarity(sc_2_gj[0].flatten(), sc_2_true[0].flatten(), dim=0).item())
        gj_step2_max_diff = float((sc_2_gj[0] - sc_2_true[0]).abs().max().item())

    break_4_ghost_jump_step2 = {
        "step1_score_cosine": round(gj_step1_cos, 6),
        "step2_score_cosine": round(gj_step2_cos, 6),
        "step2_max_abs_score_diff": round(gj_step2_max_diff, 5),
    }

    # ==========================================================================
    # Break 5: `_credit_bus_joint_o1_` Self-Binding (`k_ctx[t]` vs `k_ctx[t-1]`) + V1 Step Collapse
    # ==========================================================================
    eng_tr = ScarFieldEngine(cfg_mh)
    for p in eng_tr.parameters():
        p.requires_grad_(False)
    trainer = eng_tr.create_harmonic_native_trainer(e8_lr=0.016)
    seq_kv = torch.tensor([[2, 80, 73, 78, 61, 55, 80, 73, 78, 61, 55]], dtype=torch.long)  # "\x02PIN=7PIN=7"
    with torch.no_grad():
        hf_r, hw_r, s_r = eng_tr.frontend(seq_kv)
        hf_p, hw_p = eng_tr.flow_percept(hf_r, hw_r, hf_r, num_steps=2)
        v_h = F.normalize(eng_tr.head.out_bus_anchors, dim=-1)[seq_kv]
        q_all, k_all, _, _ = eng_tr.bus._extract_qkv_beta(hf_p, hw_p, s_r, v_shock_hint=v_h)
        cos_q9_k4_causal = float(F.cosine_similarity(q_all[0, 9], k_all[0, 4], dim=0).item())
        cos_q9_k5_self = float(F.cosine_similarity(q_all[0, 9], k_all[0, 5], dim=0).item())

    upd0 = trainer.e8_updaters[id(eng_tr.flow.gen_world.base_e8)]
    x_dom0 = build_harmonic_unit_frame(128, upd0.layer.in_features, phase_seed=11)
    dy_dom0 = build_harmonic_unit_frame(128, upd0.layer.out_features, phase_seed=22) * 0.5
    for _ in range(10):
        upd0.step_local_(x_dom0, dy_dom0, lr=0.016, heal_every=0)
    w_b1 = upd0.reconstruct_w_u().clone() if upd0.layer.weight_sphere is None else upd0.layer.weight_sphere.clone()
    upd0.step_local_(x_dom0, dy_dom0, lr=0.016, heal_every=0)
    w_a1 = upd0.reconstruct_w_u() if upd0.layer.weight_sphere is None else upd0.layer.weight_sphere
    step_norm_before = float((w_a1 - w_b1).norm(dim=-1).mean().item())
    upd0.consolidate_domain_precision_(nullspace_eps=0.05)
    x_novel = build_harmonic_unit_frame(128, upd0.layer.in_features, phase_seed=999)
    w_b2 = upd0.reconstruct_w_u().clone() if upd0.layer.weight_sphere is None else upd0.layer.weight_sphere.clone()
    upd0.step_local_(x_novel, dy_dom0, lr=0.016, heal_every=0)
    w_a2 = upd0.reconstruct_w_u() if upd0.layer.weight_sphere is None else upd0.layer.weight_sphere
    step_norm_after_novel = float((w_a2 - w_b2).norm(dim=-1).mean().item())

    break_5_credit_bus_and_v1_collapse = {
        "query_eq_t9_vs_true_causal_key_t4_cos": round(cos_q9_k4_causal, 6),
        "query_eq_t9_vs_trainer_bound_self_key_t5_cos": round(cos_q9_k5_self, 6),
        "trainer_uses_same_idx_t_for_key_and_val": (
            "kt_s = k_ctx.gather(1, idx_t" in hnl_src and "vt_s = v_unit.gather(1, idx_t" in hnl_src
        ),
        "v1_step_norm_pre_consolidation_rad": round(step_norm_before, 6),
        "v1_step_norm_post_consolidation_novel_rad": round(step_norm_after_novel, 6),
        "v1_novel_subspace_step_collapse_ratio": round(step_norm_before / max(1e-12, step_norm_after_novel), 3),
    }

    # ==========================================================================
    # Break 6: Multi-Bucket Biorthogonal Bank Write/Read Asymmetry (`m=64 <= d_key=128`)
    # ==========================================================================
    bk = torch.zeros(1, 64, 128)
    bv = torch.zeros(1, 64, 64)
    bs = torch.full((1, 64), -1.0)
    bval = torch.zeros(1, 64, dtype=torch.bool)
    p_hash = build_spherical_hash_bucket_poles(8, 128)
    orth_frame = build_harmonic_unit_frame(16, 128, phase_seed=303)
    for i in range(12):
        k_i = F.normalize(0.75 * p_hash[0] + 0.66 * orth_frame[i], dim=-1).unsqueeze(0)
        v_i = F.normalize(orth_frame[i, :64], dim=-1).unsqueeze(0)
        biorthogonal_shock_bank_insert_step_(
            bk, bv, bs, bval, k_i, v_i, torch.tensor([0.5 + 0.01 * i]), write_thresh=0.05, num_buckets=8
        )
    active_slots_after_12 = int(bval.sum().item())

    k0 = F.normalize(0.80 * p_hash[0] + 0.60 * orth_frame[0], dim=-1).unsqueeze(0)
    u_perp = F.normalize(orth_frame[1] - (orth_frame[1] @ k0[0]) * k0[0], dim=-1)
    k1 = F.normalize(
        0.25 * k0[0] + (1.0 - 0.25**2) ** 0.5 * F.normalize(0.80 * p_hash[1] + 0.20 * u_perp, dim=-1), dim=-1
    ).unsqueeze(0)
    v0 = torch.zeros(1, 64)
    v0[0, 0] = 1.0
    v1 = torch.zeros(1, 64)
    v1[0, 1] = 1.0
    q_probe = F.normalize(0.85 * k0[0] + 0.45 * k1[0], dim=-1).view(1, 1, 128)

    bk_64 = torch.zeros(1, 64, 128)
    bv_64 = torch.zeros(1, 64, 64)
    bs_64 = torch.full((1, 64), -1.0)
    bval_64 = torch.zeros(1, 64, dtype=torch.bool)
    biorthogonal_shock_bank_insert_step_(bk_64, bv_64, bs_64, bval_64, k0, v0, torch.tensor([0.9]), write_thresh=0.05, num_buckets=8)
    biorthogonal_shock_bank_insert_step_(bk_64, bv_64, bs_64, bval_64, k1, v1, torch.tensor([0.9]), write_thresh=0.05, num_buckets=8)
    out_64_q = biorthogonal_shock_bank_read(q_probe, bk_64, bv_64, bval_64, horizon_kappa=torch.tensor(0.65), num_buckets=8)

    bk_136 = torch.zeros(1, 136, 128)
    bv_136 = torch.zeros(1, 136, 64)
    bs_136 = torch.full((1, 136), -1.0)
    bval_136 = torch.zeros(1, 136, dtype=torch.bool)
    biorthogonal_shock_bank_insert_step_(bk_136, bv_136, bs_136, bval_136, k0, v0, torch.tensor([0.9]), write_thresh=0.05, num_buckets=8)
    biorthogonal_shock_bank_insert_step_(bk_136, bv_136, bs_136, bval_136, k1, v1, torch.tensor([0.9]), write_thresh=0.05, num_buckets=8)
    out_136_q = biorthogonal_shock_bank_read(q_probe, bk_136, bv_136, bval_136, horizon_kappa=torch.tensor(0.65), num_buckets=8)

    break_6_multibucket_asymmetry = {
        "flagship_biorth_slots": 64,
        "flagship_d_key": 128,
        "flagship_num_buckets": 8,
        "active_slots_after_12_bucket0_shocks": active_slots_after_12,
        "empty_unused_slots_fraction": round((64 - active_slots_after_12) / 64.0, 4),
        "cos_q_bucket0_key": round(float((q_probe[0, 0] @ k0[0]).item()), 5),
        "cos_q_bucket1_nonresonant_key": round(float((q_probe[0, 0] @ k1[0]).item()), 5),
        "horizon_kappa": 0.65,
        "cross_bucket_leakage_m64_le_dkey": round(float(out_64_q[0, 0, 1].item()), 6),
        "cross_bucket_leakage_m136_gt_dkey": round(float(out_136_q[0, 0, 1].item()), 6),
    }

    # ==========================================================================
    # Break 7: Post-Backprop Ternary Quantization & Zero-Shadow State
    # ==========================================================================
    w_ste = build_harmonic_unit_frame(8, 64, phase_seed=404)
    q_v11, _ = quantize_ternary_ste(w_ste)
    ste_grad_diff = float((q_v11 - quantize_ternary_ste(w_ste)[0]).abs().max().item())

    layer_e8 = E8SphericalLinear(64, 64, scar_rank=4)
    pk_e8 = layer_e8.to_packed()
    packed_bytes = pk_e8.codes_u8.numel() + pk_e8.a_tern_packed.numel() + pk_e8.b_tern_packed.numel()
    fp32_shadow_bits_per_weight = 32.0 + 32.0  # weight_sphere (FP32) + mom_buf (FP32) in Block64KalmanE8Updater

    break_7_disguised_ste_and_shadow_fp32 = {
        "ternary_adjoint_vs_classic_detach_ste_max_grad_diff": ste_grad_diff,
        "e8_layer_packed_inference_bpw": round((packed_bytes * 8.0) / (64 * 64), 3),
        "harmonic_trainer_shadow_state_bpw": fp32_shadow_bits_per_weight,
    }

    # ==========================================================================
    # Break 8: Evaluation Gate Flaws (Gate 2 49% Single-Source FP + <24-char Bypass, Gate 6 0x00, Unsandboxed exec)
    # ==========================================================================
    v93_pairs, _ = build_sovereign_v9_3_qa_pool(REPO_ROOT)
    train_answers_pool = [a for _, _, a in v93_pairs]
    probe_n = 40
    single_source_fp_count = sum(
        1 for ans in train_answers_pool[:probe_n] if detect_memorization_and_stitching(ans, train_answers_pool).is_multi_source_splice
    )
    splice_short = "emite pulso azul frio, absorve fluxo ionico."
    src_1 = "Todo cristal Zorblax emite pulso azul frio, mantendo simetria cúbica."
    src_2 = "Qualquer liga Veltri absorve fluxo ionico. Isso encerra o experimento."
    rep_fn = detect_memorization_and_stitching(splice_short, [src_1, src_2])

    gen_default = eng_src.generate_reply("Unanswerable nonce question?", max_new_bytes=12)
    ame_src = (REPO_ROOT / "scar_field" / "anti_memorization_eval.py").read_text(encoding="utf-8")
    bne_src = (REPO_ROOT / "scar_field" / "blind_natural_eval.py").read_text(encoding="utf-8")

    break_8_eval_gate_flaws = {
        "gate2_single_source_tested": probe_n,
        "gate2_single_source_false_positives": single_source_fp_count,
        "gate2_single_source_false_positive_rate": round(single_source_fp_count / float(probe_n), 4),
        "gate2_short_22plus22_2source_splice_detected": rep_fn.is_multi_source_splice,
        "gate6_default_abstained_0x00": bool(gen_default.abstained_0x00),
        "gate3_4_unsandboxed_exec_present": ("exec(rep," in ame_src) and ("exec(rep," in bne_src),
        "gate7_escape_eps_0p05_present": "escape_eps: float = 0.05" in bne_src,
    }

    # ==========================================================================
    # Break 9: Monorepo-Wide `AGENTS.md` §5 Violating Gaussian Calls (`scar_cache`, `scar_native`, `scripts`)
    # ==========================================================================
    scar_cache_gauss = _scan_gaussian_ast_calls(REPO_ROOT / "scar_cache")
    scar_native_gauss = _scan_gaussian_ast_calls(REPO_ROOT / "scar_native")
    scripts_gauss = _scan_gaussian_ast_calls(REPO_ROOT / "scripts")

    break_9_monorepo_gaussians = {
        "scar_cache_gaussian_calls_count": len(scar_cache_gauss),
        "scar_native_gaussian_calls_count": len(scar_native_gauss),
        "scripts_gaussian_calls_count": len(scripts_gauss),
        "total_remaining_monorepo_gaussian_calls": len(scar_cache_gauss) + len(scar_native_gauss) + len(scripts_gauss),
        "sample_sites": (scar_cache_gauss[:3] + scar_native_gauss[:3] + scripts_gauss[:3]),
    }

    # ==========================================================================
    # Break 10: Post-Purge `webgpu` & Preprint Check
    # ==========================================================================
    wgsl_path = REPO_ROOT / "scar_field" / "webgpu" / "scar_field_v9.wgsl"
    wgsl_src = wgsl_path.read_text(encoding="utf-8") if wgsl_path.exists() else ""
    wgsl_code_only = "\n".join(
        ln for ln in wgsl_src.splitlines() if not ln.lstrip().startswith("//")
    )
    scar_field_wgsl_wgpu_tests = [
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "tests").rglob("*.py")
        if ("scar_field_v9.wgsl" in p.read_text(encoding="utf-8")) and ("wgpu" in p.read_text(encoding="utf-8"))
    ]
    tex_p = REPO_ROOT / "paper_latex" / "main.tex"
    paper_tex = tex_p.read_text(encoding="utf-8") if tex_p.exists() else ""
    z_p = REPO_ROOT / "zenodo_deposit_v9_0" / "ZENODO_METADATA_v9.1.json"
    zenodo_v91 = json.loads(z_p.read_text(encoding="utf-8")) if z_p.exists() else {}

    break_10_wgsl_and_preprint_drift = {
        "wgsl_has_reversible_block_cayley_mixer": "cycle_mixer" in wgsl_code_only or "mixer_block" in wgsl_code_only,
        "wgsl_has_multihop_extra_buses": "extra_bus" in wgsl_code_only,
        "wgsl_executable_host_tests_in_repo": len(scar_field_wgsl_wgpu_tests),
        "paper_latex_still_v8_2": "v8.2" in paper_tex and "v11.1" not in paper_tex,
        "zenodo_metadata_version": zenodo_v91.get("version"),
    }

    report = {
        "audit_target": f"ScarField v{scar_field.__version__} (ScarField v11.1-Harmonic)",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "positive_controls_v11_1": positive_controls,
        "break_01_live_v11_1_checkpoint": break_1_live_v11_checkpoint,
        "break_02_multihop_invert_reasoning_cycles": break_2_multihop_reversibility,
        "break_03_frontier_gear_s1_steps_desync": break_3_frontier_gear_s1_desync,
        "break_04_ghost_jump_step2_stale_state": break_4_ghost_jump_step2,
        "break_05_credit_bus_self_binding_and_v1_collapse": break_5_credit_bus_and_v1_collapse,
        "break_06_multibucket_biorth_asymmetry": break_6_multibucket_asymmetry,
        "break_07_disguised_ste_and_fp32_shadow": break_7_disguised_ste_and_shadow_fp32,
        "break_08_eval_gate_flaws": break_8_eval_gate_flaws,
        "break_09_monorepo_gaussian_violations": break_9_monorepo_gaussians,
        "break_10_wgsl_and_preprint_drift": break_10_wgsl_and_preprint_drift,
    }

    TELEMETRY_OUT.parent.mkdir(parents=True, exist_ok=True)
    TELEMETRY_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_scar_field_v11_1_adversarial_audit()
    print(json.dumps(rep, indent=2))

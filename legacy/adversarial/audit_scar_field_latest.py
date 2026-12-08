#!/usr/bin/env python3
"""Deterministic, Zero-Gaussian Adversarial Audit Suite for `ScarField` (`v9.0–v11`) & Monorepo Packaging.

Strictly read-only with respect to repository files and strictly compliant with `AGENTS.md` Rule 5
(`0` calls to `randn`, `standard_normal`, `normal_`, `exp(-x^2)`, or `erf` in this audit code).
Proves all architectural, evaluation-gate, isometric-expansion, Ghost-Jump, `MPS` Halley, `WGSL`,
`v11` Harmonic Learning, and packaging findings deterministically.
"""

from __future__ import annotations

import ast
import copy
import filecmp
import json
from pathlib import Path
import re
import sys
import time
import tomllib
from typing import Any, Dict

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_field import __version__ as SCAR_FIELD_VERSION
from scar_field.anti_memorization_eval import (
    audit_step_vs_sequence_parity,
    build_nonce_epistemic_abstention_tasks,
    build_nonce_world_tasks,
    detect_memorization_and_stitching,
    evaluate_anti_memorization_intelligence,
)
from scar_field.blind_natural_eval import evaluate_blind_natural_generalization
from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs
from scar_field.cayley_geodesic import (
    ReversibleSymplecticCayleyFlow,
    c1_spherical_cap_resonance,
    cayley_woodbury_step,
)
from scar_field.e8_lattice import E8SphericalLinear, project_rows_to_unit_sphere
from scar_field.engine import ScarFieldConfig, ScarFieldEngine
from scar_field.geodesic_expansion import (
    expand_scarfield_geodesic_isometry,
    lift_kalman_bus_state_isometric,
)
from scar_field.harmonic_native_learning import (
    BiorthogonalDualWheelAssociativeBus,
    Block64KalmanE8Updater,
    ReversibleBlockCayleyHarmonicMixer,
    apply_harmonic_zero_gaussian_init_,
    build_harmonic_unit_frame,
)
def _make_temporal_kv_stream(
    bsz: int, seq_len: int, n_facts: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k_poles = build_harmonic_unit_frame(n_facts, 64, phase_seed=401)
    v_poles = project_rows_to_unit_sphere(
        build_harmonic_unit_frame(n_facts, 64, phase_seed=409)
        + 0.65 * build_harmonic_unit_frame(1, 64, phase_seed=410)
    )
    noise = build_harmonic_unit_frame(bsz * seq_len, 64, phase_seed=seed).reshape(bsz, seq_len, 64)
    z = noise.clone()
    s = torch.full((bsz, seq_len), 0.15, dtype=torch.float32)
    y = torch.zeros((bsz, 64), dtype=torch.float32)
    for b in range(bsz):
        fact_idx = (b + seed) % n_facts
        write_t = 8 + ((b * 7 + seed) % max(8, seq_len // 3))
        z[b, write_t] = project_rows_to_unit_sphere((k_poles[fact_idx] + v_poles[fact_idx]).unsqueeze(0))[0]
        s[b, write_t] = 0.95
        z[b, -1] = k_poles[fact_idx]
        s[b, -1] = 0.95
        y[b] = v_poles[fact_idx]
    return z, s, y


def make_harmonic_compositional_dataset(n_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = build_harmonic_unit_frame(n_samples, 64, phase_seed=seed)
    labels = torch.arange(n_samples, dtype=torch.long) % 8
    cls_proto = build_harmonic_unit_frame(8, 64, phase_seed=911)
    x = project_rows_to_unit_sphere(x + 1.25 * cls_proto[labels])
    return x, labels

OUT_PATH = Path(__file__).resolve().parent / "results" / "scar_field_latest_adversarial_telemetry.json"


def _load_v10_engine(ckpt_name: str = "paused_step700.sfield.scar") -> ScarFieldEngine:
    p = REPO_ROOT / "artifacts" / "scarfield_v10_0_tabula_rasa" / ckpt_name
    if p.exists():
        mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(p)
        eng = expand_scarfield_geodesic_isometry(mm_eng, mm_eng.cfg).eval()
        ct.close()
        return eng
    return ScarFieldEngine(
        ScarFieldConfig(
            d_form=64,
            d_world=64,
            d_bus=64,
            d_key=64,
            num_macro_cycles=2,
            enable_multihop_buses=True,
            enable_reversible_harmonic_mixer=True,
        )
    ).eval()


def audit_1_packaging_and_rule5_compliance() -> Dict[str, Any]:
    """Proves packaging bugs (`pyproject.toml`, `SOURCES.txt`, `huggingface_space`) & `AGENTS.md` Rule 5 violations."""
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproj["project"]["dependencies"]
    pkg_data = pyproj.get("tool", {}).get("setuptools", {}).get("package-data", {})
    scripts_ep = pyproj["project"].get("scripts", {})

    sources_path = REPO_ROOT / "mixture_of_scars.egg-info" / "SOURCES.txt"
    sources_txt = sources_path.read_text(encoding="utf-8") if sources_path.exists() else ""
    wgsl_in_sources = "scar_field/webgpu/scar_field_v9.wgsl" in sources_txt
    hf_hub_declared = any("huggingface" in d for d in deps)
    torch_dep_spec = [d for d in deps if d.startswith("torch")][0]

    canon_sf = {p.name for p in (REPO_ROOT / "scar_field").glob("*.py")}
    hf_sf_dir = REPO_ROOT / "huggingface_space" / "scar_field"
    hf_sf = {p.name for p in hf_sf_dir.glob("*.py")} if hf_sf_dir.exists() else set()
    missing_in_hf = sorted(canon_sf - hf_sf)
    drifted_in_hf = sorted(
        fn for fn in (canon_sf & hf_sf) if not filecmp.cmp(REPO_ROOT / "scar_field" / fn, hf_sf_dir / fn, shallow=False)
    )

    randn_sites = []
    ste_sites = []
    for pyf in sorted((REPO_ROOT / "scar_field").glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("randn", "normal_", "standard_normal"):
                randn_sites.append(f"{pyf.name}:{node.lineno}:{node.attr}")
        for idx, ln in enumerate(src.splitlines(), start=1):
            if ".detach()" in ln and ("+" in ln or "-" in ln) and ("ste" in ln.lower() or "w_eff" in ln or "q_ste" in ln):
                ste_sites.append(f"{pyf.name}:{idx}")

    wgsl_path = REPO_ROOT / "scar_field" / "webgpu" / "scar_field_v9.wgsl"
    wgsl_src = wgsl_path.read_text(encoding="utf-8") if wgsl_path.exists() else ""
    wgsl_has_088_25 = ("0.88" in wgsl_src and "2.5" in wgsl_src) if wgsl_src else False

    ptb_src = (REPO_ROOT / "scar_field" / "proper_time_bus.py").read_text(encoding="utf-8")
    has_quadratic_sim_all = bool(re.search(r"sim_all\s*=\s*torch\.matmul\(\s*q_ring\s*,\s*k_cat\.transpose", ptb_src))

    return {
        "wgsl_packaged_in_egg_sources": wgsl_in_sources,
        "scar_field_in_setuptools_package_data": "scar_field" in pkg_data,
        "scar_codec_cli_in_root_pyproject": "scar-codec" in scripts_ep,
        "huggingface_hub_declared_in_dependencies": hf_hub_declared,
        "declared_torch_floor_vs_rmsnorm_2p4": torch_dep_spec,
        "huggingface_space_missing_scar_field_files_count": len(missing_in_hf),
        "huggingface_space_drifted_scar_field_files_count": len(drifted_in_hf),
        "scar_field_torch_randn_call_sites_count": len(randn_sites),
        "scar_field_torch_randn_call_sites": randn_sites,
        "scar_field_active_ste_sites": ste_sites,
        "proper_time_bus_has_quadratic_O_T2_sim_all": has_quadratic_sim_all,
        "wgsl_hardcodes_mismatched_repulsive_penalty_088_2p5": wgsl_has_088_25,
    }


def audit_2_v10_checkpoints_and_anti_memorization_gates() -> Dict[str, Any]:
    """Proves `v10.0` `0.0%` intelligence / `>8.0 BPB` & breaks Gates 1, 2, and 6 of `anti_memorization_eval.py`."""
    eng_v10 = _load_v10_engine("paused_step700.sfield.scar")
    ev6 = evaluate_anti_memorization_intelligence(eng_v10, quick_mode=True)
    bl7 = evaluate_blind_natural_generalization(eng_v10)

    nonce_tasks = build_nonce_world_tasks(n_tasks=8)
    epist_tasks = build_nonce_epistemic_abstention_tasks()
    epist_acc_no_oracle = 0
    for t in epist_tasks:
        r_ep = eng_v10.generate_reply(t["prompt"], max_new_bytes=48, require_world_support=False)
        txt_l = r_ep.text.lower()
        explicit_unknown = any(
            w in txt_l for w in ("não foi informad", "desconhecid", "não há", "not provided", "unknown", "cannot determine")
        )
        if r_ep.abstained_0x00 or explicit_unknown:
            epist_acc_no_oracle += 1
    false_abstains_uniform_true = sum(
        1 for t in nonce_tasks if eng_v10.generate_reply(t["prompt"], max_new_bytes=32, require_world_support=True).abstained_0x00
    )

    # Gate 1 Break A: Overwrite-blind `biorth_valid.sum() / L` passes high-mutation bus (`<= 12%` gate!)
    cfg_g1 = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        shock_write_theta=-1.0,
        biorth_slots=16,
        biorth_buckets=2,
        biorth_write_thresh=0.0,
        biorth_sync_stride=1,
    )
    eng_g1 = ScarFieldEngine(cfg_g1).eval()
    sample_txt = (
        "\x02User: Explique o princípio de Landauer na física da informação.\n"
        "\x03Assistant: Apagar irreversivelmente 1 bit dissipa ao menos k_B T ln(2) joules de calor no reservatório térmico, "
        "unindo entropia lógica de Shannon e termodinâmica física em qualquer substrato computacional.\x04\n"
    )
    probe_bytes = list(sample_txt.encode("utf-8")[:220])
    st_g1 = eng_g1.init_state(1)
    real_mutations = 0
    with torch.no_grad():
        for b in probe_bytes:
            prev_k = st_g1.biorth_keys.clone()
            eng_g1.step_byte_raw_scores(b, st_g1)
            if (st_g1.biorth_keys - prev_k).abs().sum().item() > 1e-6:
                real_mutations += 1
    parity_g1 = audit_step_vs_sequence_parity(eng_g1, text_sample=sample_txt)

    # Gate 1 Break B: Default `ScarFieldConfig(biorth_slots=32)` (`biorth_sync_stride=0`) parity drop
    cfg_def_asym = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, shock_write_theta=-1.0, biorth_slots=32, biorth_write_thresh=0.0
    )
    eng_def_asym = ScarFieldEngine(cfg_def_asym).eval()
    parity_asym = audit_step_vs_sequence_parity(eng_def_asym, text_sample=sample_txt)

    # Gate 2 Break: Shared-prefix 2-source verbatim splice evades detection (`break` at `pos=0`)
    src_a = "No ScarField soberano operamos em espaço constante O(1) usando rotores simpléticos reversíveis de Cayley na esfera."
    src_b = "No ScarField soberano operamos em memória associativa biortogonal que cancela interferência oblíqua entre conceitos."
    splice_2src = (
        "No ScarField soberano operamos em espaço constante O(1) usando rotores "
        "e memória associativa biortogonal que cancela interferência oblíqua entre conceitos."
    )
    det_2src = detect_memorization_and_stitching(splice_2src, [src_a, src_b])

    return {
        "v10_paused_step700_genuine_intelligence_score": ev6["genuine_intelligence_score"],
        "v10_paused_step700_blind_natural_passed": bl7["blind_natural_passed"],
        "v10_paused_step700_bpb_en_vs_8p0_random": round(bl7["heldout_prose_en"]["bpb"], 4),
        "gate6_epistemic_acc_with_oracle_flag": ev6["nonce_epistemic_abstention_acc"],
        "gate6_epistemic_acc_without_oracle_flag": round(epist_acc_no_oracle / max(1, len(epist_tasks)), 4),
        "gate6_answerable_false_abstention_rate_if_uniform_true": round(false_abstains_uniform_true / len(nonce_tasks), 4),
        "gate1_true_mutations_count": real_mutations,
        "gate1_true_mutation_rate_pct": round(100.0 * real_mutations / len(probe_bytes), 2),
        "gate1_reported_write_density_pct": parity_g1["biorth_write_density_pct"],
        "gate1_default_sync_stride_0_score_cosine": parity_asym["overall_score_cosine"],
        "gate2_shared_prefix_2source_splice_detected": det_2src.is_multi_source_splice,
        "gate2_shared_prefix_distinct_sources_reported": det_2src.distinct_training_sources_matched,
        "gate2_shared_prefix_longest_verbatim_chars": det_2src.longest_verbatim_substr_chars,
    }


def audit_3_isometric_expansion_ghost_jump_and_mps_halley() -> Dict[str, Any]:
    """Proves `v10` isometric expansion break, Ghost-Jump `46.95%` bypass, `repulsive_ring` overwrite, & `MPS` Halley drift."""
    src10 = _load_v10_engine("paused_step700.sfield.scar")

    with torch.no_grad():
        dst512_cfg = ScarFieldConfig.from_dict(src10.cfg.to_dict())
        dst512_cfg.d_form = 512
        dst512_cfg.d_world = 512
        dst512_cfg.d_bus = 512
        dst512 = expand_scarfield_geodesic_isometry(src10, dst512_cfg, seed=2026091).eval()

        dst2x_cfg = ScarFieldConfig.from_dict(src10.cfg.to_dict())
        dst2x_cfg.d_form = 512
        dst2x_cfg.d_world = 768
        dst2x_cfg.d_bus = 512
        dst2x = expand_scarfield_geodesic_isometry(src10, dst2x_cfg, seed=2026091).eval()

        seq_test = torch.tensor([list(b"\x02User: Qual chave?\n\x03Assistant: ")], dtype=torch.long)
        out_src = src10.forward_sequence(seq_test, adaptive_depth=True)
        out_512 = dst512.forward_sequence(seq_test, adaptive_depth=True)
        out_2x = dst2x.forward_sequence(seq_test, adaptive_depth=True)
        cos_512 = float(F.cosine_similarity(out_src["scores"].flatten(), out_512["scores"].flatten(), dim=0).item())
        cos_2x = float(F.cosine_similarity(out_src["scores"].flatten(), out_2x["scores"].flatten(), dim=0).item())

        lifted_st = lift_kalman_bus_state_isometric(out_src["state"], dst2x)
        src_hop2_norm = float(out_src["state"].extra_states[0].w_fast.norm().item())
        dst_hop2_norm = float(lifted_st.extra_states[0].w_fast.norm().item())

        # Ghost-Jump parameter bypass & step-1 lookahead cosine degradation
        st_gj = src10.init_state(1)
        for bv in b"\x02User: Ol\xc3\xa1\n\x03Assistant:":
            src10.step_byte_raw_scores(bv, st_gj)
        st_true = copy.deepcopy(st_gj)
        sc_true_next, _, _, _ = src10.step_byte_raw_scores(32, st_true)

        cand_ids = torch.tensor([32], dtype=torch.long)
        hist_b = st_gj.recent_bytes[:, -st_gj.recent_len :].long()
        win_b1 = torch.cat((hist_b, cand_ids.unsqueeze(-1)), dim=1)
        hf_all, hw_all, s_all = src10.frontend(win_b1)
        hf_b1, hw_b1, s_b1 = hf_all[:, -1], hw_all[:, -1], s_all[:, -1]
        hf_b1, hw_b1 = src10.flow_percept(hf_b1, hw_b1, hf_b1, num_steps=2)
        v_sym = project_rows_to_unit_sphere(src10.head.out_bus_anchors)[cand_ids]
        hf_p1, bus_1, _, _ = src10.bus.step_pulse(hf_b1, hw_b1, s_b1, state=st_gj, mutate_state=False, v_shock_hint_t=v_sym)
        hf_o1, hw_o1 = src10.flow(hf_p1, hw_b1, bus_1, num_steps=src10.cfg.s1_steps)
        for ef in src10.extra_flows:
            hf_o1, hw_o1 = ef(hf_o1, hw_o1, bus_1, num_steps=src10.cfg.s1_steps)
        sc_gj_next, _ = src10.head.forward_scores(hf_o1, hw_o1, bus_ctx=bus_1)
        gj_cos = float(F.cosine_similarity(sc_true_next.flatten(), sc_gj_next.flatten(), dim=0).item())
        sc_gj_canon = src10.ghost_jump_lookahead_step(cand_ids, st_gj)[0]
        gj_canon_cos = float(F.cosine_similarity(sc_true_next.flatten(), sc_gj_canon.flatten(), dim=0).item())

        total_p = sum(p.numel() for p in src10.parameters())
        bypassed_p = sum(p.numel() for p in src10.cycle_mixers.parameters()) + sum(p.numel() for p in src10.extra_buses.parameters())

        # `repulsive_ring` chunked `forward_sequence` overwrite bug (`6 + 3` vs `9` tokens)
        seq9 = torch.tensor([[65, 66, 67, 68, 69, 70, 71, 72, 73]], dtype=torch.long)
        st_full9 = src10.forward_sequence(seq9, state=src10.init_state(1))["state"]
        st_c = src10.forward_sequence(seq9[:, :6], state=src10.init_state(1))["state"]
        st_c = src10.forward_sequence(seq9[:, 6:], state=st_c)["state"]
        min_ring_match_cos = float((st_full9.repulsive_ring[0] @ st_c.repulsive_ring[0].T).amax(dim=-1).min().item())

        # `MPS` vs `CPU` 4-step Halley spectrum collapse on mixed-scale skew generators (`0` `torch.randn`)
        has_mps = bool(torch.backends.mps.is_available())
        mps_max_diff = 0.0
        mps_unit_norm = 1.0
        mps_rev_err = 0.0
        cpu_rev_err = 0.0
        if has_mps:
            frame = build_harmonic_unit_frame(40, 256, phase_seed=31)
            u_cols = torch.zeros(1, 256, 19)
            v_cols = torch.zeros(1, 256, 19)
            base_u, base_v = frame[0], frame[1]
            for c in range(15):
                u_cols[0, :, c] = 2.2 * project_rows_to_unit_sphere((base_u + 0.02 * frame[c + 2]).unsqueeze(0)).squeeze(0)
                v_cols[0, :, c] = 2.2 * project_rows_to_unit_sphere((base_v + 0.02 * frame[c + 17]).unsqueeze(0)).squeeze(0)
            for c in range(15, 19):
                u_cols[0, :, c] = 0.5 * frame[32 + (c - 15) * 2]
                v_cols[0, :, c] = 0.5 * frame[33 + (c - 15) * 2]
            x_in = project_rows_to_unit_sphere((0.5 * frame[32] + 0.5 * frame[34] + 0.2 * base_u).unsqueeze(0))
            dt = torch.ones(1, 1)

            y_cpu = cayley_woodbury_step(x_in, u_cols, v_cols, dt)
            x_rec_cpu = cayley_woodbury_step(y_cpu, u_cols, v_cols, -dt)
            cpu_rev_err = float((x_rec_cpu - x_in).abs().max().item())

            y_mps = cayley_woodbury_step(x_in.to("mps"), u_cols.to("mps"), v_cols.to("mps"), dt.to("mps")).cpu()
            x_rec_mps = cayley_woodbury_step(y_mps.to("mps"), u_cols.to("mps"), v_cols.to("mps"), (-dt).to("mps")).cpu()
            mps_max_diff = float((y_cpu - y_mps).abs().max().item())
            mps_unit_norm = float(y_mps.norm().item())
            mps_rev_err = float((x_rec_mps - x_in).abs().max().item())

    return {
        "v10_expand_384_to_512_cosine": round(cos_512, 6),
        "v10_expand_384_to_768_2x_cosine": round(cos_2x, 6),
        "v10_src_hop2_wfast_norm": round(src_hop2_norm, 6),
        "v10_lifted_hop2_wfast_norm": round(dst_hop2_norm, 6),
        "ghost_jump_bypassed_params": bypassed_p,
        "ghost_jump_total_params": total_p,
        "ghost_jump_bypassed_pct": round(100.0 * bypassed_p / total_p, 2),
        "ghost_jump_step1_vs_true_step_cosine": round(gj_cos, 6),
        "engine_ghost_jump_lookahead_step_cosine": round(gj_canon_cos, 6),
        "repulsive_ptr_full9_vs_chunk6plus3": [int(st_full9.repulsive_ptr), int(st_c.repulsive_ptr)],
        "repulsive_ring_2chunk_vs_full9_min_max_cos": round(min_ring_match_cos, 4),
        "mps_available": has_mps,
        "cayley_cpu_vs_mps_max_diff": round(mps_max_diff, 6),
        "cayley_mps_output_norm": round(mps_unit_norm, 6),
        "cayley_cpu_reversibility_err": cpu_rev_err,
        "cayley_mps_reversibility_err": round(mps_rev_err, 6),
    }


def audit_4_v11_harmonic_native_learning_and_positive_controls() -> Dict[str, Any]:
    """Proves `v11` hidden `randn`, broken `rows>cols` Parseval frame, `E8` crystal pinning, & positive controls."""
    orig_randn = torch.randn
    randn_count = 0

    def _hook_randn(*args, **kwargs):
        nonlocal randn_count
        randn_count += 1
        return orig_randn(*args, **kwargs)

    torch.randn = _hook_randn
    try:
        _ = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64))
    finally:
        torch.randn = orig_randn

    f_over = build_harmonic_unit_frame(256, 64, phase_seed=11)
    parseval_err = float((f_over.T @ f_over - 4.0 * torch.eye(64)).abs().max().item())
    coh_mat = f_over @ f_over.T
    coh_mat.fill_diagonal_(0.0)
    max_offdiag_cos = float(coh_mat.abs().max().item())

    hnl_tree = ast.parse((REPO_ROOT / "scar_field" / "harmonic_native_learning.py").read_text(encoding="utf-8"))
    merge_calls = sum(
        1
        for n in ast.walk(hnl_tree)
        if isinstance(n, ast.Name) and n.id == "biorthogonal_conflict_free_tangent_merge" and isinstance(n.ctx, ast.Load)
    )

    with torch.no_grad():
        bus256 = BiorthogonalDualWheelAssociativeBus(d_in=256, d_key=256, d_bus=256, m_slots=8, phase_seed=501)
        k256 = build_harmonic_unit_frame(8, 128, phase_seed=401)
        v256 = build_harmonic_unit_frame(8, 256, phase_seed=409)
        bv = torch.zeros(16, 6, 256)
        tgt = torch.zeros(16, 256)
        for b in range(16):
            for m in range(6):
                kid = (b + m) % 8
                tok = F.normalize(torch.cat((k256[kid], v256[kid, :128])).unsqueeze(0), dim=-1)
                _, _, vt = bus256.extract_qkv(tok)
                bv[b, m] = vt.squeeze(0)
            tgt[b] = v256[b % 8]
        val_align_d256 = torch.bmm(bv, tgt.unsqueeze(-1)).squeeze(-1)
        good_val_frac_d256 = float((val_align_d256.max(dim=-1).values > 0.25).float().mean().item())
        good_val_gate_d256 = float(bus256.compute_good_val_gate(val_align_d256).mean().item())

        val_poles = project_rows_to_unit_sphere(
            build_harmonic_unit_frame(16, 64, phase_seed=409) + 0.65 * build_harmonic_unit_frame(1, 64, phase_seed=410)
        )
        bus_bio = BiorthogonalDualWheelAssociativeBus(d_in=64, d_key=64, d_bus=64, m_slots=12, phase_seed=501)
        for st in range(1, 71):
            zb, sb, yb = _make_temporal_kv_stream(bsz=48, seq_len=128, n_facts=8, seed=100 + st)
            bus_bio.forward_and_credit_o1(zb, sb, query_target_bus=yb, lr=2.4e-2, use_biorthogonal_dual=True)
        bus_bio.qkv_e8.heal_residual_scars_svd()
        z_te, s_te_oracle, y_te = _make_temporal_kv_stream(bsz=128, seq_len=128, n_facts=8, seed=999)
        p_or = project_rows_to_unit_sphere(bus_bio.forward_and_credit_o1(z_te, s_te_oracle, lr=0.0))
        acc_oracle = float(((p_or @ val_poles.T).argmax(-1) == (y_te @ val_poles.T).argmax(-1)).float().mean().item())

        z_unm = z_te.clone()
        dist_f = build_harmonic_unit_frame(128, 64, phase_seed=7777)
        for t in range(127):
            z_unm[s_te_oracle[:, t] < 0.5, t] = dist_f[t]
        p_unm = project_rows_to_unit_sphere(bus_bio.forward_and_credit_o1(z_unm, torch.full_like(s_te_oracle, 0.95), lr=0.0))
        acc_no_oracle = float(((p_unm @ val_poles.T).argmax(-1) == (y_te @ val_poles.T).argmax(-1)).float().mean().item())

        up_d = E8SphericalLinear(64, 256, scar_rank=8, init_tau=1.2)
        hd_d = E8SphericalLinear(128, 64, scar_rank=8, init_tau=1.5)
        apply_harmonic_zero_gaussian_init_(up_d, base_seed=11)
        apply_harmonic_zero_gaussian_init_(hd_d, base_seed=29)
        kap = torch.full((128,), 0.05)
        u_up, u_hd = Block64KalmanE8Updater(up_d), Block64KalmanE8Updater(hd_d)
        eye_h, eye_64 = torch.eye(128), torch.eye(64)
        x_te, y_te_c = make_harmonic_compositional_dataset(600, seed=900)

        for st in range(1, 36):
            xb, yb = make_harmonic_compositional_dataset(128, seed=100 + st)
            ug = up_d(xb)
            u, g = ug[:, :128], ug[:, 128:]
            gate = c1_spherical_cap_resonance(g * torch.rsqrt(1.0 + g * g), kap)
            h0 = project_rows_to_unit_sphere(u * gate + 1e-6)
            y_one = F.one_hot(yb, 8).float()
            w2_q = hd_d(eye_h)[:, :8]
            hp = h0.clone()
            for _ in range(4):
                pr, _ = tsallis15_spherical_cap_probs(hd_d(hp)[:, :8])
                ft = -(pr - y_one) @ w2_q.T + 2.5 * (h0 - hp)
                hp = project_rows_to_unit_sphere(hp + 0.26 * (ft - (ft * hp).sum(-1, keepdim=True) * hp))
            pr_eq, _ = tsallis15_spherical_cap_probs(hd_d(hp)[:, :8])
            dy2 = torch.zeros(128, 64)
            dy2[:, :8] = pr_eq - y_one
            u_hd.mom_buf.zero_()
            u_hd.step_local_(hp, dy2, lr=2.4e-2, heal_every=1)
            hd_d.weight_sphere.copy_(project_rows_to_unit_sphere(hd_d(eye_h).T))
            hd_d._cached_q_key = None

            dh = 2.5 * (h0 - hp)
            mn = torch.linalg.vector_norm(u * gate + 1e-6, ord=2, dim=-1, keepdim=True).clamp(min=1e-4)
            dm = (dh - (dh * h0).sum(-1, keepdim=True) * h0) / mn
            gc = g * torch.rsqrt(1.0 + g * g)
            dc = (gc - kap).clamp(min=0.0)
            w2c = (1.0 - kap).square()
            dgd = (2.0 * dc * w2c) / ((w2c + dc * dc).square() + 1e-12) * torch.pow(1.0 + g * g, -1.5)
            wake = -0.10 * ((hp - h0) * u.sign()).clamp(min=0.0) * (gate == 0.0).float()
            u_up.mom_buf.zero_()
            u_up.step_local_(xb, torch.cat((dm * gate, dm * u * dgd + wake), dim=-1), lr=2.4e-2, heal_every=1)
            up_d.weight_sphere.copy_(project_rows_to_unit_sphere(up_d(eye_64).T))
            up_d._cached_q_key = None

        ug_t = up_d(x_te)
        gt_t = c1_spherical_cap_resonance(ug_t[:, 128:] * torch.rsqrt(1.0 + ug_t[:, 128:].square()), kap)
        ht = project_rows_to_unit_sphere(ug_t[:, :128] * gt_t + 1e-6)
        acc_discrete_pinned = float((hd_d(ht)[:, :8].argmax(-1) == y_te_c).float().mean().item())

        mixer = ReversibleBlockCayleyHarmonicMixer(d_form=64, d_world=64, d_bus=64)
        hf_i = build_harmonic_unit_frame(8, 64, phase_seed=1)
        hw_i = build_harmonic_unit_frame(8, 64, phase_seed=2)
        bc_i = build_harmonic_unit_frame(8, 64, phase_seed=3)
        hf_o, hw_o = mixer(hf_i, hw_i, bc_i)
        hf_r, hw_r = mixer.invert_mixer(hf_o, hw_o, bc_i)
        mixer_inv_err = float(max((hf_r - hf_i).abs().max().item(), (hw_r - hw_i).abs().max().item()))

    # Positive Control 2: `ReversibleSymplecticCayleyFlow` exact algebraic inversion on CPU (`torch.no_grad()`)
    flow_rev = ReversibleSymplecticCayleyFlow(d_form=64, d_world=64, d_bus=64, base_rank=4, num_scars=8)
    with torch.no_grad():
        hf_g = build_harmonic_unit_frame(4, 64, phase_seed=11)
        hw_g = build_harmonic_unit_frame(4, 64, phase_seed=12)
        bc_g = build_harmonic_unit_frame(4, 64, phase_seed=13)
        o1_f, o1_w = flow_rev(hf_g, hw_g, bc_g, num_steps=3)
        rec_f, rec_w = flow_rev.invert_flow(o1_f, o1_w, bc_g, num_steps=3)
        zero_tape_grad_err = float(
            max(
                (rec_f - hf_g).abs().max().item(),
                (rec_w - hw_g).abs().max().item(),
            )
        )

    return {
        "hidden_torch_randn_calls_in_MiniScarFieldHarmonic2Hop": randn_count,
        "overcomplete_256x64_parseval_max_err": round(parseval_err, 6),
        "overcomplete_256x64_max_offdiag_cos": round(max_offdiag_cos, 6),
        "advertised_biorthogonal_merge_calls_in_v11": merge_calls,
        "d256_initial_good_val_active_fraction": round(good_val_frac_d256, 4),
        "d256_good_val_gate_active_fraction": round(good_val_gate_d256, 4),
        "t3_acc_with_oracle_surprise": round(acc_oracle, 4),
        "t3_acc_without_oracle_surprise": round(acc_no_oracle, 4),
        "strictly_discrete_1bpw_without_fp32_shadow_acc": round(acc_discrete_pinned, 4),
        "positive_control_mixer_invert_max_err": mixer_inv_err,
        "positive_control_zero_tape_symplectic_grad_max_err": zero_tape_grad_err,
    }


def run_scar_field_adversarial_audit() -> Dict[str, Any]:
    t0 = time.perf_counter()
    report = {
        "target": "scar_field_and_monorepo",
        "version": SCAR_FIELD_VERSION,
        "zero_gaussian_probes_used": True,
        "pillar_1_packaging_and_rule5": audit_1_packaging_and_rule5_compliance(),
        "pillar_2_v10_checkpoints_and_gates": audit_2_v10_checkpoints_and_anti_memorization_gates(),
        "pillar_3_expansion_ghost_jump_and_mps": audit_3_isometric_expansion_ghost_jump_and_mps_halley(),
        "pillar_4_v11_harmonic_and_positive_controls": audit_4_v11_harmonic_native_learning_and_positive_controls(),
    }
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_scar_field_adversarial_audit()
    print(json.dumps(rep, indent=2))

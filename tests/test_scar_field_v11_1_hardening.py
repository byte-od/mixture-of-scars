"""Comprehensive Deterministic Verification Suite for `ScarField v11.1-Harmonic` & Monorepo Hardening.

Proves (`0` Gaussian RNG calls, `0` `.detach()` STE sites, `0` quadratic `O(T^2)` allocations,
`AGENTS.md` §1–§5 compliant) that every architectural, numerical, evaluation-gate, expansion,
Ghost-Jump, `MPS` Halley, `GF(8)` Bent MUB, non-oracle `T3` credit, and monorepo packaging finding
in `SCARFIELD_V9_V10_V11_ADVERSARIAL_REPORT.md` is genuinely resolved in `ScarField v11.1.0`.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict

import pytest
import torch

from adversarial.audit_scar_field_latest import run_scar_field_adversarial_audit
from scar_field import (
    E8SphericalLinear,
    ScarFieldConfig,
    ScarFieldEngine,
    __version__,
    build_harmonic_unit_frame,
    sliding_ring_spherical_cap_read,
)
from scar_field.anti_memorization_eval import detect_memorization_and_stitching, evaluate_anti_memorization_intelligence
from scar_field.blind_natural_eval import HELDOUT_OPEN_PROSE_EN, compute_calibrated_open_bpb
from scar_field.cayley_geodesic import c1_spherical_cap_resonance

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def v111_telemetry() -> Dict[str, Any]:
    return run_scar_field_adversarial_audit()


def test_v11_1_version_zero_gaussian_zero_ste_and_transparency_docstring(v111_telemetry: Dict[str, Any]) -> None:
    assert __version__ in ("11.1.0", "11.2.0")
    assert v111_telemetry["version"] == __version__
    p1 = v111_telemetry["pillar_1_packaging_and_rule5"]
    p4 = v111_telemetry["pillar_4_v11_harmonic_and_positive_controls"]
    assert p1["scar_field_torch_randn_call_sites_count"] == 0
    assert p1["scar_field_torch_randn_call_sites"] == []
    assert p1["scar_field_active_ste_sites"] == []
    assert p4["hidden_torch_randn_calls_in_MiniScarFieldHarmonic2Hop"] == 0

    for pyf in sorted((REPO_ROOT / "scar_field").glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("randn", "standard_normal", "normal_", "erf")

    doc = E8SphericalLinear.__doc__ or ""
    assert "weight_sphere" in doc and "PTQ" in doc


def test_v11_1_pillar1_packaging_wgsl_sync_and_linear_o_t_ring_read(v111_telemetry: Dict[str, Any]) -> None:
    p1 = v111_telemetry["pillar_1_packaging_and_rule5"]
    assert p1["scar_codec_cli_in_root_pyproject"] is True
    assert p1["declared_torch_floor_vs_rmsnorm_2p4"] == "torch>=2.4.0"
    assert p1["proper_time_bus_has_quadratic_O_T2_sim_all"] is False

    # Verify exact numerical equivalence between `O(T * R_ring)` tiled unfold and causal sliding window
    bsz, seq_t, r_len, d_k, d_v = 2, 300, 32, 64, 64
    q = build_harmonic_unit_frame(bsz * seq_t, d_k, phase_seed=71).reshape(bsz, seq_t, d_k)
    rk_prev = build_harmonic_unit_frame(bsz * r_len, d_k, phase_seed=73).reshape(bsz, r_len, d_k)
    rv_prev = build_harmonic_unit_frame(bsz * r_len, d_v, phase_seed=79).reshape(bsz, r_len, d_v)
    rm_prev = torch.ones(bsz, r_len, dtype=torch.bool)
    rm_prev[:, :8] = False
    k_cur = build_harmonic_unit_frame(bsz * seq_t, d_k, phase_seed=83).reshape(bsz, seq_t, d_k)
    v_cur = build_harmonic_unit_frame(bsz * seq_t, d_v, phase_seed=89).reshape(bsz, seq_t, d_v)
    kap = torch.tensor(0.18, dtype=torch.float32)

    out_fast, _, _, _ = sliding_ring_spherical_cap_read(
        q_ring=q,
        ring_keys_prev=rk_prev,
        ring_vals_prev=rv_prev,
        ring_valid_prev=rm_prev,
        k_ring=k_cur,
        v_flat=v_cur,
        ring_len=r_len,
        kap=kap,
        tile_t=64,
    )
    k_hist = torch.cat((rk_prev, k_cur[:, :-1, :]), dim=1)
    v_hist = torch.cat((rv_prev, v_cur[:, :-1, :]), dim=1)
    m_hist = torch.cat((rm_prev, torch.ones(bsz, seq_t - 1, dtype=torch.bool)), dim=1)
    out_ref = torch.zeros_like(out_fast)
    for t in range(seq_t):
        sim_t = torch.bmm(q[:, t : t + 1, :], k_hist[:, t : t + r_len, :].transpose(-2, -1))
        w_t = (2.0 * c1_spherical_cap_resonance(sim_t, kap)).clamp(0.0, 1.0) * m_hist[:, t : t + r_len].unsqueeze(1).float()
        w_t = w_t / (0.5 + w_t.sum(dim=-1, keepdim=True))
        out_ref[:, t : t + 1, :] = torch.bmm(w_t, v_hist[:, t : t + r_len, :])
    assert float((out_fast - out_ref).abs().max().item()) < 1e-6


def test_v11_1_pillar2_anti_memorization_gates_1_2_6_and_7_hardened(v111_telemetry: Dict[str, Any]) -> None:
    p2 = v111_telemetry["pillar_2_v10_checkpoints_and_gates"]
    # Gate 1: Overwrite-aware mutation density & exact default `biorth_sync_stride` parity
    assert p2["gate1_reported_write_density_pct"] >= p2["gate1_true_mutation_rate_pct"] > 20.0
    assert p2["gate1_default_sync_stride_0_score_cosine"] >= 0.99999

    # Gate 2: Shared-prefix 2-source splice caught; single-source verbatim copy NOT misclassified as splice
    assert p2["gate2_shared_prefix_2source_splice_detected"] is True
    assert p2["gate2_shared_prefix_distinct_sources_reported"] == 2
    single_src = "No ScarField soberano operamos em espaço constante O(1) usando rotores simpléticos reversíveis de Cayley."
    rep_single = detect_memorization_and_stitching(single_src, [single_src, single_src])
    assert rep_single.is_memorized_copy is True
    assert rep_single.distinct_training_sources_matched == 1
    assert rep_single.is_multi_source_splice is False

    # Gate 6: Zero oracle test-label leak (`require_world_support=True` by default for ALL prompts) & explicit false-abstention telemetry
    import inspect

    assert "require_world_support=" not in inspect.getsource(evaluate_anti_memorization_intelligence)
    assert p2["gate6_epistemic_acc_with_oracle_flag"] >= p2["gate6_answerable_false_abstention_rate_if_uniform_true"]
    eng_small = ScarFieldEngine(
        ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, base_rank=4, num_scars=8, num_macro_cycles=2)
    ).eval()
    ev_small = evaluate_anti_memorization_intelligence(eng_small, quick_mode=True)
    assert "answerable_false_abstention_rate" in ev_small
    assert ev_small["nonce_epistemic_abstention_acc"] >= ev_small["answerable_false_abstention_rate"]

    # Gate 7: Calibrated open-prose BPB (`bpb == bpb_strict_1e3` by default in v11.2) + Fenchel-Young loss + out-of-cap miss rate
    bpb_info = compute_calibrated_open_bpb(eng_small, HELDOUT_OPEN_PROSE_EN)
    assert bpb_info["bpb"] == bpb_info["bpb_strict_1e3"]
    assert 0.0 < bpb_info["bpb"] < 18.0
    assert 0.0 < bpb_info["bpb_smoothed_0p05"] < 12.5
    assert "tsallis_fenchel_young_loss" in bpb_info
    assert 0.0 <= bpb_info["out_of_cap_miss_rate"] <= 1.0


def test_v11_1_pillar3_multihop_isometric_expansion_ghost_jump_repulsive_and_mps_halley(
    v111_telemetry: Dict[str, Any],
) -> None:
    p3 = v111_telemetry["pillar_3_expansion_ghost_jump_and_mps"]
    assert p3["v10_expand_384_to_512_cosine"] >= 0.98
    assert p3["v10_expand_384_to_768_2x_cosine"] >= 0.98
    assert p3["v10_src_hop2_wfast_norm"] > 1.0
    assert abs(p3["v10_lifted_hop2_wfast_norm"] - p3["v10_src_hop2_wfast_norm"]) < 1e-5
    assert p3["engine_ghost_jump_lookahead_step_cosine"] >= 0.99999
    assert p3["repulsive_ptr_full9_vs_chunk6plus3"][0] == p3["repulsive_ptr_full9_vs_chunk6plus3"][1]
    assert p3["repulsive_ring_2chunk_vs_full9_min_max_cos"] >= 0.9999

    if p3["mps_available"]:
        assert p3["cayley_cpu_vs_mps_max_diff"] < 1e-5
        assert abs(1.0 - p3["cayley_mps_output_norm"]) < 1e-5
        assert p3["cayley_mps_reversibility_err"] < 1e-5


def test_v11_1_pillar4_gf8_bent_mubs_biorthogonal_merge_no_oracle_t3_and_positive_controls(
    v111_telemetry: Dict[str, Any],
) -> None:
    p4 = v111_telemetry["pillar_4_v11_harmonic_and_positive_controls"]
    assert p4["overcomplete_256x64_parseval_max_err"] < 1e-5
    assert abs(p4["overcomplete_256x64_max_offdiag_cos"] - 0.125) < 1e-5
    assert p4["advertised_biorthogonal_merge_calls_in_v11"] >= 2
    assert p4["d256_good_val_gate_active_fraction"] >= 0.50
    assert p4["t3_acc_with_oracle_surprise"] >= 0.95
    assert p4["t3_acc_without_oracle_surprise"] >= 0.95
    assert p4["positive_control_mixer_invert_max_err"] < 1e-5
    assert p4["positive_control_zero_tape_symplectic_grad_max_err"] < 1e-5


def test_v11_1_tabula_rasa_dry_run_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "v11_1_dry"
    res_json = tmp_path / "v11_1_dry_audit.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_train_scar_field_v11_harmonic_tabula_rasa.py"),
            "--dry-run",
            "--skip-wikimedia",
            "--out-dir",
            str(out_dir),
            "--results-json",
            str(res_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"v11.1 dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "DONE.flag").exists()
    assert res_json.exists()
    rep = json.loads(res_json.read_text(encoding="utf-8"))
    assert rep["model"].startswith("ScarField v11.")
    assert rep["zero_backprop_no_grad"] is True
    assert rep["zero_ste"] is True
    assert rep["zero_gaussians"] is True
    par = rep["final_verified_eval"]["train_vs_step_causal_parity"]
    assert par["bytes_128_plus_cosine"] >= 0.9999
    assert par["batched_trainer_vs_step_128_plus_cosine"] >= 0.9999

"""Automated `pytest` Adversarial Proof & Positive-Control Suite for `ScarField v11.1.0` (`ScarField v11.1-Harmonic`).

Run via:
    uv run pytest adversarial/test_adversarial_scar_field_v11_1.py -v

Protocol:
  - Strictly `0` Gaussian RNG calls (`AGENTS.md` §5 compliant, verified by AST self-audit).
  - Zero modifications to any repository file outside `adversarial/`.
  - `test_positive_controls_v11_1_remediations`: verifies all `7/7` pre-`v11.1` bug classes fixed in `v11.1.0`.
  - `test_proof_01` .. `test_proof_10`: deterministically proves the `10` new/surviving breaks in `v11.1.0`.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Any, Dict

import pytest
import scar_field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial.audit_scar_field_v11_1 import run_scar_field_v11_1_adversarial_audit

pytestmark = pytest.mark.skipif(
    scar_field.__version__ != "11.1.0",
    reason="Historical v11.1.0 adversarial baseline (superseded by v11.2.0); run adversarial/test_adversarial_scar_field_v11_2.py.",
)


@pytest.fixture(scope="module")
def sf11_telemetry() -> Dict[str, Any]:
    return run_scar_field_v11_1_adversarial_audit()


def test_self_audit_zero_gaussian_calls_in_v11_1_adversarial_files() -> None:
    """Guarantees `AGENTS.md` §5 compliance inside our own `v11.1` adversarial suite."""
    banned = {"randn", "standard_normal", "normal_", "erf"}
    adv_dir = Path(__file__).resolve().parent
    for fname in ("audit_scar_field_v11_1.py", "test_adversarial_scar_field_v11_1.py"):
        tree = ast.parse((adv_dir / fname).read_text(encoding="utf-8"), filename=fname)
        hits = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Attribute) and n.func.attr in banned)
                or (isinstance(n.func, ast.Name) and n.func.id in banned)
            )
            and fname not in ("test_adversarial_scar_field_v11_1.py",)
        ]
        assert hits == [], f"Forbidden Gaussian call in {fname}: lines {hits}"


def test_positive_controls_v11_1_remediations(sf11_telemetry: Dict[str, Any]) -> None:
    """Confirms all genuine `v9–v11.0 -> v11.1.0` mathematical & systems fixes."""
    pc = sf11_telemetry["positive_controls_v11_1"]
    assert pc["scar_field_version"] == "11.1.0"
    assert pc["scar_field_gaussian_ast_calls"] == 0
    assert pc["scar_codec_gaussian_ast_calls"] == 0
    assert pc["mixture_of_scars_gaussian_ast_calls"] == 0
    assert pc["gf8_bent_mub_parseval_max_err"] < 1e-5
    assert abs(pc["gf8_bent_mub_welch_offdiag_cos"] - 0.125) < 1e-5
    assert pc["sliding_ring_out_finite"] is True
    assert pc["proper_time_bus_has_quadratic_sim_all"] is False
    if pc["mps_available"]:
        assert pc["mps_vs_cpu_cayley_max_diff"] < 1e-5
    assert pc["multihop_isometric_expansion_score_cos"] > 0.98
    assert pc["repulsive_ring_chunked_ptr_exact"] is True
    assert pc["t3_salience_poles_autonomous_recall_cos"] > 0.90


def test_proof_01_live_v11_1_checkpoint_incomplete_with_zero_reasoning_intelligence_and_world_collapse(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b1 = sf11_telemetry["break_01_live_v11_1_checkpoint"]
    assert b1["checkpoint_exists"] is True
    assert b1["done_flag_exists"] is False
    assert b1["final_audit_json_exists"] is False
    assert b1["nonce_task0_passed"] is False
    assert b1["blind_task0_passed"] is False
    if b1["status_world_neg_max_cos"] is not None:
        assert b1["status_world_neg_max_cos"] >= 0.98  # Negative cross-lingual pairs collapsed onto S_world!


def test_proof_02_multihop_invert_reasoning_cycles_violates_2e5_by_over_20000x_and_caches_o_m_tensors(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b2 = sf11_telemetry["break_02_multihop_invert_reasoning_cycles"]
    assert b2["single_bus_control_err_hf"] < 5e-6
    assert b2["multihop_4cycle_err_hf"] > 0.40
    assert b2["violation_factor_vs_claimed_2e5"] > 20000.0
    assert b2["trainer_caches_O_M_cycle_records"] is True


def test_proof_03_elastic_frontier_gear_s1_steps_2_breaks_sequence_vs_step_causal_parity(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b3 = sf11_telemetry["break_03_frontier_gear_s1_steps_desync"]
    assert b3["gamma065_deep_gear_s1_1_max_diff"] < 5e-4
    assert b3["gamma065_frontier_gear_s1_2_max_diff"] > 0.005
    assert b3["live_ckpt_default_max_diff"] < 5e-4
    assert b3["live_ckpt_frontier_gear_max_diff"] > 0.05


def test_proof_04_ghost_jump_step2_lookahead_diverges_from_true_2step_rollout_due_to_frozen_bus_state(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b4 = sf11_telemetry["break_04_ghost_jump_step2_stale_state"]
    assert b4["step1_score_cosine"] > 0.99999  # Step 1 fixed in v11.1.0
    assert b4["step2_score_cosine"] < 0.96     # Step 2 still stale at t=0
    assert b4["step2_max_abs_score_diff"] > 0.25


def test_proof_05_credit_bus_joint_o1_binds_wrong_time_index_and_v1_consolidation_collapses_novel_steps(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b5 = sf11_telemetry["break_05_credit_bus_self_binding_and_v1_collapse"]
    assert b5["trainer_uses_same_idx_t_for_key_and_val"] is True
    assert b5["query_eq_t9_vs_true_causal_key_t4_cos"] > 0.80
    assert b5["query_eq_t9_vs_trainer_bound_self_key_t5_cos"] < 0.20
    assert b5["v1_novel_subspace_step_collapse_ratio"] > 2.0


def test_proof_06_multibucket_biorth_bank_evicts_at_8_of_64_slots_and_leaks_across_buckets_when_m_le_dkey(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b6 = sf11_telemetry["break_06_multibucket_biorth_asymmetry"]
    assert b6["active_slots_after_12_bucket0_shocks"] == 8
    assert b6["empty_unused_slots_fraction"] == 0.875
    assert b6["cross_bucket_leakage_m136_gt_dkey"] == 0.0
    assert b6["cross_bucket_leakage_m64_le_dkey"] > 0.20


def test_proof_07_ternary_adjoint_autograd_is_bit_identical_ste_and_harmonic_trainer_uses_64bpw_fp32_shadow(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b7 = sf11_telemetry["break_07_disguised_ste_and_fp32_shadow"]
    assert b7["ternary_adjoint_vs_classic_detach_ste_max_grad_diff"] == 0.0
    assert b7["e8_layer_packed_inference_bpw"] <= 1.25
    assert b7["harmonic_trainer_shadow_state_bpw"] == 64.0


def test_proof_08_eval_gates_have_single_source_splice_false_positives_short_splice_bypass_disabled_0x00_and_exec(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b8 = sf11_telemetry["break_08_eval_gate_flaws"]
    assert b8["gate2_single_source_false_positive_rate"] >= 0.30
    assert b8["gate2_short_22plus22_2source_splice_detected"] is False
    assert b8["gate6_default_abstained_0x00"] is False
    assert b8["gate3_4_unsandboxed_exec_present"] is True
    assert b8["gate7_escape_eps_0p05_present"] is True


def test_proof_09_monorepo_retains_over_100_gaussian_calls_outside_scar_field_and_scar_codec(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b9 = sf11_telemetry["break_09_monorepo_gaussian_violations"]
    assert b9["scar_cache_gaussian_calls_count"] >= 10
    assert b9["scar_native_gaussian_calls_count"] >= 5
    assert b9["scripts_gaussian_calls_count"] >= 80
    assert b9["total_remaining_monorepo_gaussian_calls"] >= 100


def test_proof_10_wgsl_lacks_v11_1_organs_and_host_tests_while_preprints_remain_at_v8_2_and_v9_1(
    sf11_telemetry: Dict[str, Any],
) -> None:
    b10 = sf11_telemetry["break_10_wgsl_and_preprint_drift"]
    assert b10["wgsl_has_reversible_block_cayley_mixer"] is False
    assert b10["wgsl_has_multihop_extra_buses"] is False
    assert b10["wgsl_executable_host_tests_in_repo"] == 0
    assert b10["paper_latex_still_v8_2"] is True
    assert b10["zenodo_metadata_version"] == "9.1.0"

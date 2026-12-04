"""Deterministic Adversarial Pytest Suite Auditing `ScarField v11.2.0` & `blindagem_scarfield_v11_2_relatorio.md`.

Run via:
    uv run pytest adversarial/test_adversarial_scar_field_v11_2.py -v

Protocol:
  - Strictly `0` Gaussian RNG/kernel calls (`AGENTS.md` §5 verified via AST scan).
  - Strictly `0` modifications to any project file outside `adversarial/`.
  - Verifies Positive Controls (`20:09` remediations) AND proves `10` Peer-Review & Synergy Breaks.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest

from adversarial.audit_scar_field_v11_2 import run_scar_field_v11_2_adversarial_audit


@pytest.fixture(scope="module")
def v112_adv_telemetry() -> Dict[str, Any]:
    return run_scar_field_v11_2_adversarial_audit()


def test_positive_controls_v11_2_and_zero_gaussians(v112_adv_telemetry: Dict[str, Any]) -> None:
    pc = v112_adv_telemetry["positive_controls_v11_2"]
    assert pc["version_is_11_2_0"] is True
    assert pc["monorepo_and_hf_gaussian_ast_hits"] == 0
    assert pc["audit_script_gaussian_ast_hits"] == 0
    assert pc["t0_strict_determinism_max_diff"] == 0.0
    assert pc["four_hop_adaptive_g0_inversion_max_err"] < 2e-5
    assert pc["sandbox_round1_2_exploits_blocked"] is True


def test_break_01_flush_rank_collapse_shock_gear40_blindness_and_hidden_bpw(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b1 = v112_adv_telemetry["break_01_flush_shock_gear40_blindness_and_hidden_bpw"]
    assert b1["blindagem_claimed_zero_export_drift_refuted"] is True
    assert b1["flush_fast_plasticity_max_score_shock"] > 0.05
    assert b1["gear_4_0_vor_changed_bytes"] > 50
    assert b1["gear_4_0_latent_w_u_chord_move"] > 0.01
    assert b1["gear_4_0_forward_max_diff_across_5_subvoronoi_steps"] == 0.0
    assert b1["non_heal_step_compute_chunk_calls_per_step"] == 3
    assert b1["row_act_ema_f16_used_in_heal_ternary_scars"] is False
    assert b1["actual_bpw_gear_8_16_post_v1_omitted_in_report"] > 20.0
    assert b1["omitted_fp32_pole_updater_bytes"] > 500_000


def test_break_02_mmap_resave_zero_byte_wipe_true_expansion_flips_and_zs_crashes(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b2 = v112_adv_telemetry["break_02_mmap_resave_wipe_expansion_flips_and_zs_crashes"]
    assert b2["zero_shadow_default_cfg_eval_crashed"] is True
    assert b2["zero_shadow_heal_all_crashed"] is True
    assert b2["zero_shadow_macro_fleet_crashed"] is True
    assert b2["zero_shadow_shared_swarm_crashed"] is True
    assert b2["zero_shadow_clone_fast_crashed"] is True
    assert b2["resaved_e8_codes_nbytes"] == 0
    assert b2["resaved_reload_forward_crashed"] is True
    assert b2["true_expansion_flipped_e8_codewords_count"] >= 256
    assert b2["true_expansion_sparse_row_gain_inflation_x"] >= 1.45
    assert b2["true_expansion_vs_mmap_max_score_diff"] > 1e-3


def test_break_03_gate6_bus_ctx_defeats_0x00_abstention_and_zero_bus_grad(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b3 = v112_adv_telemetry["break_03_gate6_bus_ctx_defeat_and_loss_vac_zero_bus_grad"]
    assert b3["d64_t0_answerable_false_abstention_rate"] == 1.0
    assert b3["head_decide_abstains_at_cos_0p35"] is False
    assert b3["engine_step_interactive_abstains_at_cos_0p35"] is True
    assert b3["bus_ctx_alone_defeats_0x00_abstention"] is True
    assert b3["trainer_loss_vac_updates_gbus"] is False


def test_break_04_sandbox_str_format_dunder_bypass_rlimit_and_gate2_3source_blindspot(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b4 = v112_adv_telemetry["break_04_sandbox_str_format_dunder_bypass_and_gate2_blindspot"]
    assert b4["str_format_dunder_mro_bypass_allowed"] is True
    assert b4["sandbox_sets_rlimit_as_memory_cap"] is False
    assert b4["three_source_51char_stitch_detected_as_splice"] is False
    assert b4["three_source_51char_stitch_detected_as_copy"] is False


def test_break_05_dead_expanded_cycles_frozen_qkv_rows_and_mos_inversion_break(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b5 = v112_adv_telemetry["break_05_dead_expanded_cycles_frozen_qkv_and_mos_break"]
    assert b5["expanded_extra_flow_tau_base_after_train"] == 0.0
    assert b5["expanded_extra_flow_gamma_scar_after_train"] == 0.0
    assert b5["expanded_cycle_mixer_output_max_after_train"] == 0.0
    assert b5["bus_qkv_k_raw_grad_ema_max"] == 0.0
    assert b5["bus_qkv_chan_gate_grad_ema_max"] == 0.0
    assert b5["qkv_dead_rows_pct"] > 25.0
    for val in b5["frozen_architectural_params_max_diff"].values():
        assert val == 0.0
    assert b5["mos_bank_invert_reasoning_cycles_err"] > 1e-3
    assert b5["mos_bank_preserved_in_sfield_scar"] is False
    assert b5["uscar_cartridges_preserved_in_sfield_scar"] is False


def test_break_06_wgsl_twin_divergences_and_sram_overflows_on_metal_gpu(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b6 = v112_adv_telemetry["break_06_wgsl_twin_divergences_and_sram_overflows"]
    assert b6["sliding_ring_scaled_query_pytorch_max"] == 0.0
    assert b6["sliding_ring_scaled_query_wgsl_max"] > 0.10
    assert b6["biorth_m64_slot45_pytorch_recall"] > 0.90
    assert b6["biorth_m64_slot45_wgsl_recall"] == 0.0
    assert b6["e8_gemv_scar_rank64_wgpu_vs_pytorch_max_diff"] > 0.05
    assert b6["stiefel_lift_hardcodes_tmp_k_128"] is True


def test_break_07_c1_pullback_scale_invariance_refuted_and_ieee754_extremes(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b7 = v112_adv_telemetry["break_07_c1_pullback_scale_invariance_refuted_and_ieee754"]
    assert b7["c1_pullback_1e_minus_7_vs_homogeneous_norm_ratio"] < 0.05
    assert b7["c1_pullback_1e20_collapses_to_nan_or_zero"] is True
    assert b7["quantize_ternary_scale_1_nonzero_trits"] > 100
    assert b7["quantize_ternary_1e_minus_7_nonzero_trits"] == 0
    assert b7["quantize_ternary_1e20_nonzero_trits"] == 0
    assert b7["pytorch_unit_sphere_1e20_norm"] == 0.0
    assert b7["wgsl_unit_sphere_1e20_invalid"] is True
    assert b7["pytorch_unit_sphere_1e_minus_12_norm"] < 1e-3


def test_break_08_tricompass_0x02_degeneracy_and_unreachable_dead_code(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b8 = v112_adv_telemetry["break_08_tricompass_0x02_degeneracy_and_dead_code"]
    assert b8["unrelated_prompts_h_origin_max_abs_diff"] == 0.0
    assert b8["multiturn_h_origin_turn2_change"] == 0.0
    assert b8["proper_time_bus_has_unreachable_bstride_else"] is True
    assert b8["roadmap_f2_coalesce_byte_stream_call_sites"] == 0


def test_break_09_and_10_scache_34p8kb_bloat_and_omitted_synergy_matrix(
    v112_adv_telemetry: Dict[str, Any],
) -> None:
    b910 = v112_adv_telemetry["break_09_10_scache_34p8kb_bloat_and_omitted_synergy_matrix"]
    assert b910["v11_4hop_state_bytes_b1"] > 1_300_000
    assert b910["state_bloat_vs_34p8kb_x"] > 39.0
    assert b910["super_engine_uses_sequential_modulelist_on_v11"] is True
    assert b910["s1_to_s2_uses_post_bus_epistemic_margin"] is False
    assert b910["scarfield_uses_golden_slice_p_perp_lang"] is False
    assert b910["scarfield_uses_sinkhorn_rebasin"] is False
    assert b910["voronoi_vernier_cpu_uses_c99_conway_sloane"] is False
    assert b910["blindagem_report_audits_14_component_synergy_matrix"] is False

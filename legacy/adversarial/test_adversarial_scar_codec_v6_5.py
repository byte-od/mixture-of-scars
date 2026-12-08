"""Automated `pytest` Adversarial Proof & Positive-Control Suite for `ScarCodec v6.5.0`.

Run via:
    uv run pytest adversarial/test_adversarial_scar_codec_v6_5.py -v

Protocol:
  - Strictly `0` Gaussian RNG calls (`AGENTS.md` §5 compliant, verified by AST self-audit).
  - Zero modifications to any repository file outside `adversarial/`.
  - `test_positive_controls_v6_5_remediations`: verifies all targeted `v6.4.0 -> v6.5.0` fixes.
  - `test_proof_01` .. `test_proof_09`: deterministically proves the `9` new/surviving breaks in `v6.5.0` & its report.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial.audit_scar_codec_v6_5 import run_scar_codec_v6_5_adversarial_audit


@pytest.fixture(scope="module")
def sc65_telemetry() -> Dict[str, Any]:
    return run_scar_codec_v6_5_adversarial_audit()


def test_self_audit_zero_gaussian_calls_in_v6_5_adversarial_files() -> None:
    banned = {"randn", "standard_normal", "normal_", "erf"}
    adv_dir = Path(__file__).resolve().parent
    tree = ast.parse((adv_dir / "audit_scar_codec_v6_5.py").read_text(encoding="utf-8"))
    hits = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Attribute) and n.func.attr in banned)
            or (isinstance(n.func, ast.Name) and n.func.id in banned)
        )
    ]
    assert hits == [], f"Forbidden Gaussian calls in audit_scar_codec_v6_5.py: {hits}"


def test_positive_controls_v6_5_remediations(sc65_telemetry: Dict[str, Any]) -> None:
    pc = sc65_telemetry["positive_controls_v6_5"]
    assert pc["scar_codec_version"] == "6.5.0"
    assert pc["scar_codec_gaussian_ast_calls"] == 0
    assert pc["zarr_float64_patch_crc32_fixed"] is True
    assert pc["flt_max_2p5e38_0ulp_fixed"] is True
    assert pc["zarr_int64_exact_fixed"] is True
    assert pc["container_64b_ceiling_fixed"] is True
    assert pc["noaa_180x360_2d_and_3d_zero_mask_fixed"] is True
    assert pc["single_call_mmap_sub_3p5us_fixed"] is True


def test_proof_01_option_b_auto_deactivates_on_50pct_continent_at_w3328_and_diagonal_islands(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b1 = sc65_telemetry["break_01_option_b_coastal_bleed"]
    assert b1["continent_land_fraction_pct"] > 50.0
    assert b1["continent_auto_zero_mask_enabled"] is False
    assert b1["continent_e8_max_coastal_bleed_c"] > 2.0
    assert b1["continent_vq4_max_coastal_bleed_c"] > 0.5
    assert b1["diagonal_3px_islands_land_fraction_pct"] > 4.0
    assert b1["diagonal_3px_auto_zero_mask_enabled"] is False
    assert b1["diagonal_3px_vq4_max_bleed_c"] > 1.5


def test_proof_02_pbiorth_injects_over_600pct_jammer_under_finite_window_correlation_and_amplifies_thermal_noise(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b2 = sc65_telemetry["break_02_pbiorth_jammer_injection"]
    assert abs(b2["finite_window_sample_correlation"]) < 0.08
    assert b2["jammer_amplification_pct_vs_unfiltered"] > 500.0
    assert b2["after_pbiorth_pytorch_jammer_on_us"] > 4000.0
    assert b2["jammer_free_thermal_noise_amplification_x"] > 15.0


def test_proof_03_zarr_decode_silently_discards_non_contiguous_out_buffers_and_wipes_tiny_float64(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b3 = sc65_telemetry["break_03_zarr_out_discard_and_f64_collapse"]
    assert b3["non_contiguous_f32_out_silently_left_all_zero"] is True
    assert b3["non_contiguous_u8_out_silently_left_all_zero"] is True
    assert b3["f64_1e_minus_100_wiped_100pct_to_zero"] is True
    assert b3["f64_1e50_smooth_wave_compression_ratio_x"] < 1.0


def test_proof_04_scache_42_decade_ligo_blindness_variance_ratchet_blindness_and_stuck_valve_false_alarm(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b4 = sc65_telemetry["break_04_scache_ligo_ratchet_and_dc_flaws"]
    assert b4["ligo_1e19_plus_1e6x_shock_surprise"] < 1e-8
    assert b4["ligo_recorded_slots_count"] == 0
    assert b4["post_burst_variance_ratchet_18sigma_surprise"] < 4.2
    assert b4["post_burst_18sigma_fault_captured"] is False
    assert b4["nominal_zero_falsely_stored_in_fault_slots"] is True


def test_proof_05_ieee754_negative_zero_signbit_destroyed_under_0ulp_lossless_mode(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b5 = sc65_telemetry["break_05_ieee754_neg_zero_0ulp_break"]
    assert b5["raw_bypass_triggered"] is False
    assert b5["vq4_gate_g0_signbit_preserved"] is False
    assert b5["vq4_mixed_block_signbit_preserved"] is False
    assert b5["e8_signbit_preserved"] is False
    assert b5["zarr_signbit_preserved"] is False
    assert b5["atan2_branch_cut_jump_rad"] > 6.28


def test_proof_06_scar_e8_lacks_c99_batch_gather_and_decode_full_kernels_refuting_0p44us_hero_star(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b6 = sc65_telemetry["break_06_e8_missing_c99_gather_and_full"]
    assert b6["c_kernels_has_e8_gather_fn"] is False
    assert b6["c_kernels_has_e8_decode_full_fn"] is False
    assert b6["scar_e8_class_has_decode_blocks_gather_o1"] is False
    assert b6["e8_mmap_gather_us_per_blk"] > 1.2
    assert b6["e8_vs_vq4_gather_slowdown_x"] > 3.0
    assert b6["e8_vs_vq4_decode_full_slowdown_x"] > 10.0


def test_proof_07_scar_nd_package_crashes_serialize_scar_bytes_and_is_unused_by_zarr(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b7 = sc65_telemetry["break_07_scar_nd_no_container_or_mmap"]
    assert b7["serialize_scar_bytes_crashed"] is True
    assert b7["zarr_codec_uses_scar_codec_nd"] is False


def test_proof_08_pytorch_twin_physical_vq4_missing_biorthogonal_mode(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b8 = sc65_telemetry["break_08_pytorch_twin_missing_biorthogonal"]
    assert b8["physical_vq4_accepts_biorthogonal_kwarg"] is False


def test_proof_09_v6_5_manuscripts_hero_figure_and_audit_jsons_contain_factual_contradictions(
    sc65_telemetry: Dict[str, Any],
) -> None:
    b9 = sc65_telemetry["break_09_manuscript_and_json_contradictions"]
    assert b9["rosat_17p1x_actual_peak_err_cts"] > 13.0
    assert b9["manuscripts_claim_stale_rosat_7p80_cts"] is True
    assert b9["tohoku_vq4_actual_peak_err_cts"] > 130000.0
    assert b9["tohoku_linf_actual_byte_savings_pct"] < 30.0
    assert b9["main_tex_claims_stale_tohoku_56265_and_38p7pct"] is True
    assert b9["v63_json_retains_stale_4p336us_mmap_vs_blosc2"] is True
    assert b9["manuscripts_claim_57_tests_vs_report_62"] is True

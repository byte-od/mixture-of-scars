"""Automated `pytest` Proof Suite for `ScarCodec v6.3.0` Adversarial Findings & Positive Controls.

Run via:
    uv run pytest adversarial/test_adversarial_scar_codec_v6_3.py -v

Every `test_proof_*` deterministically reproduces and proves a specific mathematical, numerical,
benchmark, C99/NumPy, container, or memory-safety hypothesis break (with `0` Gaussian RNG calls).
Every `test_positive_control_*` verifies a hypothesis that genuinely survived adversarial attack.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial.audit_scar_codec_v6_3 import run_scar_codec_adversarial_audit
import scar_codec

pytestmark = pytest.mark.skipif(
    scar_codec.__version__ != "6.3.0",
    reason="Historical v6.3.0 adversarial baseline (13/14 breaks fixed in v6.4.0); run test_adversarial_scar_codec_v6_4.py.",
)


@pytest.fixture(scope="module")
def codec_telemetry() -> Dict[str, Any]:
    return run_scar_codec_adversarial_audit()


# ==============================================================================
# Pillar 1: 29-Decade `L_inf <= abs_tolerance` & `0-ULP` Claims Broken
# ==============================================================================
def test_proof_01_dekker_fp16_subnormal_floor_breaks_paper_200db_hdr_block_0ulp(codec_telemetry: Dict[str, Any]) -> None:
    p1 = codec_telemetry["pillar_1_linf_29decade_and_ieee754"]
    assert p1["hdr_block_200db_0ulp_array_equal"] is False
    assert p1["hdr_block_200db_tol_1e12_actual_err"] > 6.0e-12  # >6x violation of abs_tolerance=1e-12


def test_proof_02_intra_block_220db_and_29decade_underflow_to_zero(codec_telemetry: Dict[str, Any]) -> None:
    p1 = codec_telemetry["pillar_1_linf_29decade_and_ieee754"]
    assert p1["intra_220db_e8_small_half_reconstructed_max"] == 0.0
    assert p1["intra_220db_e8_tol_1e12_actual_err"] >= 0.99e-11  # 10x violation
    assert p1["intra_220db_nd3d_tol_1e12_actual_err"] > 5.0e-8   # >50,000x violation
    assert p1["intra_220db_nd3d_duplicate_zero_spikes"] == 576
    assert p1["span_29dec_1e_minus_21_reconstructed_max"] == 0.0


def test_proof_03_non_associative_dekker_sum_breaks_real_spitzer_kelvin_field(codec_telemetry: Dict[str, Any]) -> None:
    p1 = codec_telemetry["pillar_1_linf_29decade_and_ieee754"]
    assert p1["kelvin_273k_nd3d_tol_1e6_actual_err"] > 3.0e-5    # >30x violation on real Spitzer+273.15K
    if p1["kelvin_273k_pytorch_vq4_tol_1e6_actual_err"] is not None:
        assert p1["kelvin_273k_pytorch_vq4_tol_1e6_actual_err"] > 3.0e-5


def test_proof_04_valid_normal_float32_1e_minus_36_overflows_inv_scale_to_nan(codec_telemetry: Dict[str, Any]) -> None:
    p1 = codec_telemetry["pillar_1_linf_29decade_and_ieee754"]
    assert p1["normal_float32_1e_minus_36_nan_count"] == 256  # 100% of 4x64 array corrupted to NaN


def test_proof_05_zarr_float64_truncation_and_tight_tolerance_size_bloat(codec_telemetry: Dict[str, Any]) -> None:
    p1 = codec_telemetry["pillar_1_linf_29decade_and_ieee754"]
    assert p1["zarr_float64_violation_factor_x"] > 25000.0
    assert p1["noisy_fp32_compression_ratio_x"] < 0.35  # >3x larger than raw FP32


# ==============================================================================
# Pillar 2: Continent & Astronomical Vacuum Mask Bleed + FITS `NaN` Crash
# ==============================================================================
def test_proof_06_raw_astronomical_fits_crash_without_manual_nan_sanitization(codec_telemetry: Dict[str, Any]) -> None:
    p2 = codec_telemetry["pillar_2_continent_and_vacuum_mask_bleed"]["raw_fits_nan_crashes"]
    assert p2["spitzer_irac.fits"]["raises_value_error"] is True
    assert p2["gc_bolocam_gps.fits"]["raises_value_error"] is True


def test_proof_07_noaa_oisst_3d_23p6x_bleeds_into_antarctica_and_continents(codec_telemetry: Dict[str, Any]) -> None:
    p2 = codec_telemetry["pillar_2_continent_and_vacuum_mask_bleed"]
    # Paper claims exact 0.0000 C Antarctica bleed vs 0.079 C SZ3; actual 3D bleed is > 0.12 C (> SZ3!) & > 6.0 C across continents!
    assert p2["noaa_3d_23p6x_antarctica_pure_rows_max_bleed_c"] > 0.12
    assert p2["noaa_3d_23p6x_all_continents_max_bleed_c"] > 6.0
    assert p2["noaa_2d_e8_all_continents_max_bleed_c"] > 11.5
    assert p2["noaa_2d_e8_non_antarctic_land_nonzero_pct"] > 99.0
    assert p2["noaa_2d_e8_pure_zero_64px_interior_blocks_max_bleed_c"] > 3.5


def test_proof_08_bolocam_bleeds_across_unmapped_sky_corners(codec_telemetry: Dict[str, Any]) -> None:
    p2 = codec_telemetry["pillar_2_continent_and_vacuum_mask_bleed"]
    assert p2["bolocam_vq4_unmapped_mask_max_bleed_jy"] > 0.20
    assert p2["bolocam_e8_unmapped_mask_max_bleed_jy"] > 0.50
    assert p2["bolocam_e8_unmapped_mask_nonzero_pct"] > 75.0


# ==============================================================================
# Pillar 3: Latency Amortization, Fair Chunked SOTA, & C99/NumPy Non-Exactness
# ==============================================================================
def test_proof_09_batch_gather_amortization_and_chunked_zfp_faster_than_1call_mmap(
    codec_telemetry: Dict[str, Any],
) -> None:
    p3 = codec_telemetry["pillar_3_latency_c99_parity_and_threads"]
    assert p3["batch_amortization_inflation_factor_x"] > 8.0
    assert p3["fair_zfp_4x64_tile_decode_us"] < p3["single_call_ScarMmapFile_read_block_o1_us"]
    assert p3["fair_sperr_64x64_chunk_decode_us"] / p3["single_call_ScarMmapFile_read_block_o1_us"] < 20.0


def test_proof_10_c99_vs_numpy_not_bit_identical_and_e8_tie_drift_and_no_pthreads(
    codec_telemetry: Dict[str, Any],
) -> None:
    p3 = codec_telemetry["pillar_3_latency_c99_parity_and_threads"]
    assert p3["c99_vs_numpy_non_bit_identical_elements_pct"] > 40.0
    assert p3["conway_sloane_c99_vs_numpy_tie_linf_diff"] == 4.0
    assert p3["e8_lut_has_pos_h8_0_pole"] is True
    assert p3["e8_lut_has_neg_h8_0_pole"] is False
    assert p3["c_kernels_uses_posix_pthreads"] is False


# ==============================================================================
# Pillar 4: `34.8 KB` `SCache` & `BiorthogonalObliqueProjector` Breaks
# ==============================================================================
def test_proof_11_scache_internal_dead_ram_warmup_blindness_nan_lockout_and_dc_freeze(
    codec_telemetry: Dict[str, Any],
) -> None:
    p4 = codec_telemetry["pillar_4_scache_and_oblique_projector"]
    assert p4["scache_dead_write_only_bytes"] == 11136  # 32.0% write-only dead RAM
    assert p4["kelvin_273k_5000sigma_fault_captured"] is False
    assert p4["raw_1e5_shock_biorth_recall_nan_count"] == 32
    assert p4["priority_slot_lockout_dropped_25sigma_fault"] is True
    assert p4["dc_step_shift_false_positive_pct"] == 100.0


def test_proof_12_real_anomaly_frames_refute_slot_mix_tautologies_and_query_speed_claim(
    codec_telemetry: Dict[str, Any],
) -> None:
    p4 = codec_telemetry["pillar_4_scache_and_oblique_projector"]
    # MIT-BIH: FD beats Biorth SCache across all 321 real PVCs AND Biorth SCache query is SLOWER than FD!
    assert p4["mitbih_321_real_pvcs_mean_FD_cos"] > p4["mitbih_321_real_pvcs_mean_biorth_cos"]
    assert p4["mitbih_biorth_scache_query_us"] > p4["mitbih_FD_query_us"]
    # NASA Shuttle real 8-sensor faults: drops from 0.99994 to ~0.677 (Class 6/7) and ~0.004 (Class 5)
    assert p4["shuttle_real_8sensor_6_bpv_FD_cos"] > p4["shuttle_real_8sensor_6_bpv_biorth_cos"]
    assert p4["shuttle_real_8sensor_809_class5_biorth_cos"] < 0.05
    # IRIS Tohoku real quake frames: drops from 0.99980 to ~0.237
    assert p4["tohoku_860_real_quake_frames_biorth_cos"] < 0.35


def test_proof_13_oblique_jammer_mvdr_equivalence_calib_bug_noise_inflation_and_qr_bug(
    codec_telemetry: Dict[str, Any],
) -> None:
    p4 = codec_telemetry["pillar_4_scache_and_oblique_projector"]
    assert p4["oblique_mvdr_normalized_Pperp_rel_l2_err"] <= p4["oblique_Pbiorth_rel_l2_err"] + 0.002
    assert p4["calib_with_signal_100x_jammer_output_norm"] > 99.9  # 0% jammer suppression!
    assert p4["oblique_3deg_noise_inflation_db"] > 25.0
    assert p4["square_tc_16x16_jammer_unfiltered_norm"] > 3.5
    assert p4["zero_basis_qr_corrupted_clean_channels"] == 4


# ==============================================================================
# Pillar 5: C Stack OOB Write, Container CRC32 Gaps, & Replication Zip Audit
# ==============================================================================
def test_proof_14_c_stack_negative_offset_and_crc32_header_bypasses_and_replication_zip(
    codec_telemetry: Dict[str, Any],
) -> None:
    p5 = codec_telemetry["pillar_5_security_containers_and_replication"]
    assert p5["crafted_scar_unsorted_spike_accepted_with_verify_crc_true"] is True
    assert p5["crafted_scar_computed_c_stack_buf_offset"] == -80
    assert p5["default_ScarMmapFile_accepts_corrupted_crc"] is True
    assert p5["sfield_scar_accepts_tampered_header_with_verify_crc_true"] is True
    assert p5["zarr_szr6_accepts_tampered_shape_without_crc_error"] is True
    assert p5["zenodo_replication_zip_includes_5archive_v2_downloader"] is False
    assert p5["zenodo_replication_zip_includes_scar_field_required_by_ci"] is False
    assert len(p5["agents_rule5_gaussian_calls_in_committed_head_v6_3"]) == 5


# ==============================================================================
# Positive Controls: Claims That Genuinely Survived Adversarial Attack
# ==============================================================================
def test_positive_control_physionet_real_cortical_eeg_and_zenodo_sha256(codec_telemetry: Dict[str, Any]) -> None:
    p4 = codec_telemetry["pillar_4_scache_and_oblique_projector"]
    p5 = codec_telemetry["pillar_5_security_containers_and_replication"]
    assert p4["positive_control_physionet_real_anomalies_biorth_cos"] > p4["positive_control_physionet_real_anomalies_FD_cos"]
    assert p5["zenodo_v3_sha256sums_valid"] is True

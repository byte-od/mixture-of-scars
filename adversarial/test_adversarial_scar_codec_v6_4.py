"""Deterministic Adversarial Pytest Suite for `ScarCodec v6.4.0`.

Verifies:
  - 2 Positive Controls (13 verified fixes from `v6.3.0 -> v6.4.0` + `AGENTS.md` §5 zero-Gaussian AST scan)
  - 10 Proven Adversarial Breaks & Scientific Contradictions in `ScarCodec v6.4.0`
"""

from __future__ import annotations

import pytest
import scar_codec

from adversarial.audit_scar_codec_v6_4 import run_scar_codec_v6_4_adversarial_audit

pytestmark = pytest.mark.skipif(
    scar_codec.__version__ != "6.4.0",
    reason="Historical v6.4.0 adversarial baseline (code breaks resolved in v6.5.0); run tests/test_scar_codec_v6_5_hardening.py.",
)


@pytest.fixture(scope="module")
def v64() -> dict:
    assert scar_codec.__version__ == "6.4.0"
    return run_scar_codec_v6_4_adversarial_audit()


def test_positive_control_01_verified_v6_3_to_v6_4_fixes(v64: dict) -> None:
    fixes = v64["verified_v6_3_to_v6_4_fixes"]
    assert fixes["scar_codec_gaussian_ast_calls"] == []
    assert fixes["hdr_200db_0ulp_array_equal"] is True
    assert fixes["normal_1e_minus_36_nan_count"] == 0
    assert fixes["fits_nan_bitmask_lossless_roundtrip"] is True
    assert fixes["c99_vs_numpy_prime_shape_max_diff"] == 0.0
    assert fixes["scache_physical_bytes"] == 34816
    assert fixes["noaa_3d_static_land_mask_max_bleed_c"] == 0.0
    assert fixes["sfield_v8_rejects_tampered_header_crc"] is True


def test_proof_01_zarr_float64_patch_crashes_with_scar_crc32_mismatch(v64: dict) -> None:
    p1 = v64["proof_01_zarr_float64_patch_crc32_crash"]
    assert p1["compressed_bytes"] < p1["raw_float64_bytes"]
    assert p1["decode_crashed_with_scar_crc32_mismatch"] is True
    assert ".scar CRC32 mismatch" in p1["error_message"]


def test_proof_02_extreme_float32_0ulp_fails_by_5e38_across_all_4_codecs(v64: dict) -> None:
    p2 = v64["proof_02_extreme_float32_0ulp_5e38_violation"]
    assert p2["numpy_vq4_bypass_triggered"] is False
    assert p2["scar_e8_bypass_triggered"] is False
    assert p2["pytorch_vq4_bypass_triggered"] is False
    assert p2["scar_nd_3d_bypass_triggered"] is False
    assert p2["numpy_vq4_linf_err"] > 4.9e38
    assert p2["scar_e8_linf_err"] > 4.9e38
    assert p2["pytorch_vq4_linf_err"] > 4.9e38
    assert p2["scar_nd_3d_linf_err"] > 4.9e38


def test_proof_03_zarr_wide_integer_and_complex_silent_precision_loss(v64: dict) -> None:
    p3 = v64["proof_03_zarr_wide_int_and_complex_corruption"]
    assert p3["sparse_int32_100000003_linf_err"] == 3
    assert p3["sparse_int64_2pow40_plus_777_linf_err"] == 777
    assert p3["complex64_1_plus_50j_linf_err"] >= 50.0


def test_proof_04_sub1024_element_2p78x_bloat_and_scar_padding_overhead(v64: dict) -> None:
    p4 = v64["proof_04_sub1024_and_container_size_bloat"]
    assert p4["sub1024_bloat_factor_x"] > 2.5
    assert p4["sub1024_compression_ratio_x"] < 0.40
    assert p4["ge1024_pkg_physical_bytes"] <= p4["ge1024_raw_fp32_bytes"]
    assert p4["ge1024_scar_overhead_bytes"] > 64


def test_proof_05_oblique_projector_calib_with_signal_leaks_100pct_jammer(v64: dict) -> None:
    p5 = v64["proof_05_oblique_projector_calib_with_signal_rotation"]
    assert p5["unfiltered_jammer_leakage_pct"] > 99.0
    assert p5["after_p_biorth_pytorch_jammer_on_us"] > 800.0


def test_proof_06_2d_coastal_14p7c_bleed_and_3d_seasonal_zero_mask_bleed(v64: dict) -> None:
    p6 = v64["proof_06_2d_coastal_and_3d_seasonal_mask_bleed"]
    assert p6["noaa_2d_e8_all_continents_max_bleed_c"] > 14.0
    assert p6["noaa_2d_e8_non_antarctic_land_nonzero_pct"] > 80.0
    assert p6["noaa_2d_vq4_all_continents_max_bleed_c"] > 4.5
    assert p6["noaa_3d_seasonal_11month_zero_mask_max_bleed_c"] > 0.20
    assert p6["noaa_3d_seasonal_11month_zero_mask_nonzero_pct"] > 95.0


def test_proof_07_scache_variance_storm_grassmannian_lockout_and_c99_nan(v64: dict) -> None:
    p7 = v64["proof_07_scache_variance_storm_lockout_and_c99_nan"]
    assert p7["stationary_5p5x_variance_step_false_positive_pct"] >= 98.0
    assert p7["stationary_5p5x_variance_step_dc_reanchors"] == 0
    assert p7["novel_orthogonal_fault_surprise"] > 9.0
    assert p7["novel_orthogonal_fault_captured_in_slots"] is False
    assert p7["unvalidated_ridge_zero_c99_nan_count"] == 32
    assert p7["unvalidated_ridge_zero_numpy_nan_count"] == 0


def test_proof_08_real_data_biorthogonal_regressions_in_repo_v6_4_json(v64: dict) -> None:
    p8 = v64["proof_08_real_data_regressions_in_repo_v6_4_json"]
    assert p8["physionet_1slot_minheap_cos"] > p8["physionet_biorth_scache_cos"]
    assert p8["mitbih_321_pvcs_fd_cos"] > p8["mitbih_321_pvcs_biorth_cos"]
    assert p8["shuttle_6_bpv_fd_cos"] > p8["shuttle_6_bpv_biorth_cos"] + 0.05
    assert p8["tohoku_860_orth_scache_cos"] > p8["tohoku_860_biorth_scache_cos"]
    assert p8["tohoku_860_biorth_rel_l2_err"] > 2.0
    assert p8["fcrao_3d_biorth_peak_err_k"] > 3.0 * p8["fcrao_3d_orth_peak_err_k"]
    assert p8["mitbih_e8_biorth_peak_err_mv"] > 2.0 * p8["mitbih_e8_orth_peak_err_mv"]
    assert p8["ligo_orth_merger_cos"] > p8["ligo_biorth_merger_cos"]


def test_proof_09_single_call_mmap_slower_than_fair_4x64_zfp_and_11x_batch_gap(v64: dict) -> None:
    p9 = v64["proof_09_single_call_mmap_vs_batch_and_chunked_zfp"]
    assert p9["batch_amortization_ratio_x"] > 8.0
    assert p9["fair_4x64_tile_chunked_zfp_decode_us"] < p9["single_call_ScarMmapFile_read_block_o1_us"]


def test_proof_10_rebuilt_zenodo_pdf_self_contradiction_and_stale_manuscripts(v64: dict) -> None:
    p10 = v64["proof_10_manuscript_and_rebuilt_zenodo_pdf_contradictions"]
    assert p10["joss_paper_still_claims_v6_3_0"] is True
    assert p10["joss_paper_still_claims_0p376us_single_mmap"] is True
    assert p10["joss_paper_still_claims_zero_mask_bleed"] is True
    assert p10["joss_paper_still_claims_retracted_0p99994_shuttle"] is True
    assert p10["latex_main_still_claims_retracted_slot_synthesis"] is True
    assert p10["rebuilt_zenodo_pdf_claims_lift_from_0p7258_down_to_0p65170"] is True

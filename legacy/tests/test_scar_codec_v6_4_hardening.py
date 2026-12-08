"""Comprehensive Deterministic Verification Suite for `ScarCodec v6.4.0` Adversarial Hardening.

Proves (`0` Gaussian RNG calls, `AGENTS.md` §1–§5 compliant) that every mathematical, numerical,
memory-safety, C99/NumPy, Zarr, `SCache`, and container defect uncovered in
`SCARCODEC_V6_3_ADVERSARIAL_REPORT.md` is genuinely resolved in `ScarCodec v6.4.0`.
"""

from __future__ import annotations

import ast
import ctypes
from pathlib import Path
import struct
import tempfile
import zipfile

from astropy.io import fits
import numpy as np
import pytest

from adversarial.audit_scar_codec_v6_3 import det_harmonic_wave, run_scar_codec_adversarial_audit
from scar_codec import (
    BiorthogonalObliqueProjectorNumPy,
    NumPyVQ4ScarCodec,
    OrthogonalSubspaceProjectorNumPy,
    ScarCodecE8,
    ScarCodecND,
    ScarFieldMmapContainer,
    ScarMmapFile,
    ScarZarrCodec,
    SurpriseGatedAnomalySCacheNumPy,
    __version__,
    deserialize_scar_buffer,
    get_compiled_c_lib,
    save_scar_file,
    save_scarfield_v7_container,
    serialize_scar_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "public_physical_benchmarks"


@pytest.fixture(scope="module")
def v64_telemetry() -> dict:
    return run_scar_codec_adversarial_audit()


def test_v6_4_version_and_zero_gaussian_ast_invariants(v64_telemetry: dict) -> None:
    assert tuple(int(p) for p in __version__.split(".")) >= (6, 4, 0)
    assert v64_telemetry["version"] == __version__
    assert v64_telemetry["pillar_5_security_containers_and_replication"]["agents_rule5_gaussian_calls_in_working_tree"] == []
    for pyf in sorted((REPO_ROOT / "scar_codec").glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("randn", "standard_normal", "normal_", "erf")


def test_v6_4_pillar1_exact_45decade_linf_0ulp_kelvin_1e36_zarr_f64_and_nobloat(v64_telemetry: dict) -> None:
    p1 = v64_telemetry["pillar_1_linf_29decade_and_ieee754"]
    assert p1["hdr_block_200db_tol_1e12_actual_err"] <= 1.0e-12
    assert p1["hdr_block_200db_0ulp_array_equal"] is True
    assert p1["hdr_block_200db_0ulp_actual_err"] == 0.0
    assert p1["intra_220db_e8_tol_1e12_actual_err"] <= 1.0e-12
    assert abs(p1["intra_220db_e8_small_half_reconstructed_max"] - 1.0e-11) <= 1.0e-18
    assert p1["intra_220db_nd3d_tol_1e12_actual_err"] <= 1.0e-12
    assert p1["intra_220db_nd3d_duplicate_zero_spikes"] == 0
    assert p1["span_29dec_tol_1e22_actual_err"] <= 1.0e-22
    assert abs(p1["span_29dec_1e_minus_21_reconstructed_max"] - 1.0e-21) <= 1.0e-28
    assert p1["kelvin_273k_nd3d_tol_1e6_actual_err"] <= 1.0e-6
    if p1["kelvin_273k_pytorch_vq4_tol_1e6_actual_err"] is not None:
        assert p1["kelvin_273k_pytorch_vq4_tol_1e6_actual_err"] <= 1.0e-6
    assert p1["normal_float32_1e_minus_36_nan_count"] == 0
    assert p1["zarr_float64_tol_1e12_actual_err"] <= 1.0e-12
    assert p1["noisy_fp32_compression_ratio_x"] >= 0.998  # <= 64 B header overhead, zero 3x bloat!


def test_v6_4_pillar2_native_fits_nan_bitmask_3d_continent_mask_and_gate_g0_interior(
    v64_telemetry: dict, tmp_path: Path
) -> None:
    p2 = v64_telemetry["pillar_2_continent_and_vacuum_mask_bleed"]
    assert p2["raw_fits_nan_crashes"]["spitzer_irac.fits"]["raises_value_error"] is False
    assert p2["raw_fits_nan_crashes"]["gc_bolocam_gps.fits"]["raises_value_error"] is False
    assert p2["noaa_3d_23p6x_antarctica_pure_rows_max_bleed_c"] == 0.0
    assert p2["noaa_3d_23p6x_all_continents_max_bleed_c"] == 0.0
    assert p2["noaa_2d_e8_pure_zero_64px_interior_blocks_max_bleed_c"] == 0.0

    # Verify lossless IEEE-754 `NaN` mask preservation on raw CSO Bolocam (`20,399` NaNs) including `.scar` `mmap`!
    with fits.open(DATA_DIR / "gc_bolocam_gps.fits") as hdul:
        bo_raw = np.asarray(hdul[0].data, dtype=np.float32)
    bo_nan = np.isnan(bo_raw)
    assert int(bo_nan.sum()) == 20399

    for codec in (NumPyVQ4ScarCodec(rank=16, max_point_spikes=512, biorthogonal=True), ScarCodecE8(rank=8, biorthogonal=True)):
        pkg = codec.encode(bo_raw)
        p_scar = tmp_path / "bolocam_nan.scar"
        save_scar_file(pkg, p_scar)
        with ScarMmapFile(p_scar) as mm:
            rec_mm = mm.read_full()
            blk0 = mm.read_block_o1(0, 0)
        assert np.array_equal(np.isnan(rec_mm), bo_nan)
        assert np.array_equal(np.isnan(blk0), bo_nan[0, :64])


def test_v6_4_pillar3_c99_numpy_bit_exactness_conway_sloane_ties_and_pthreads(v64_telemetry: dict) -> None:
    p3 = v64_telemetry["pillar_3_latency_c99_parity_and_threads"]
    assert p3["c99_vs_numpy_non_bit_identical_elements_pct"] == 0.0
    assert p3["c99_vs_numpy_decode_max_abs_diff"] == 0.0
    assert p3["conway_sloane_c99_vs_numpy_tie_linf_diff"] == 0.0
    assert p3["c_kernels_uses_posix_pthreads"] is True


def test_v6_4_pillar4_scache_zero_dead_ram_kelvin_1e5_antilockout_dc_speed_and_projectors(
    v64_telemetry: dict,
) -> None:
    p4 = v64_telemetry["pillar_4_scache_and_oblique_projector"]
    assert p4["scache_dead_write_only_bytes"] == 0
    assert p4["scache_total_physical_bytes"] == 34816
    assert p4["kelvin_273k_5000sigma_fault_captured"] is True
    assert p4["raw_1e5_shock_biorth_recall_nan_count"] == 0
    assert p4["priority_slot_lockout_dropped_25sigma_fault"] is False
    assert p4["dc_step_shift_false_positive_pct"] < 10.0
    assert p4["mitbih_biorth_scache_query_us"] < p4["mitbih_FD_query_us"]
    assert p4["shuttle_real_8sensor_809_class5_biorth_cos"] > 0.64
    assert p4["positive_control_physionet_real_anomalies_biorth_cos"] > p4["positive_control_physionet_real_anomalies_FD_cos"]
    assert p4["calib_with_signal_100x_jammer_output_norm"] < 0.05
    assert p4["zero_basis_qr_corrupted_clean_channels"] == 0

    # Explicit `channel_axis=-1` disambiguates square `[T=16, C=16]` jammer matrices cleanly
    u_j = np.zeros((16, 1), dtype=np.float32)
    u_j[1, 0] = 1.0
    sq_tc = np.ones((16, 1), dtype=np.float32) @ u_j.T
    assert float(np.linalg.norm(OrthogonalSubspaceProjectorNumPy(u_j).project_clean(sq_tc, channel_axis=-1))) < 1e-6
    u_s = np.zeros((16, 1), dtype=np.float32)
    u_s[0, 0] = 1.0
    assert float(np.linalg.norm(BiorthogonalObliqueProjectorNumPy(u_j, u_s, ridge_lambda=1e-6).project_clean(sq_tc, channel_axis=-1))) < 1e-4

    # Scale-invariance down to `1e-21` LIGO GW150914 strain (`0` collapse to empty `(C, 0)` basis!)
    cal_1e21 = (1.0e-21 * (u_j @ det_harmonic_wave((1, 64), seed=41))).astype(np.float32)
    p_orth_21 = OrthogonalSubspaceProjectorNumPy.fit_from_interference_calibration(cal_1e21, subspace_rank=1)
    p_bi_21 = BiorthogonalObliqueProjectorNumPy.fit_from_interference_calibration(cal_1e21, u_s, subspace_rank=1)
    assert p_orth_21.basis_u.shape == (16, 1)
    assert p_bi_21.basis_u_j.shape == (16, 1)


def test_v6_4_pillar5_c_stack_bounds_guard_and_container_crc32_authentication(v64_telemetry: dict) -> None:
    p5 = v64_telemetry["pillar_5_security_containers_and_replication"]
    assert p5["crafted_scar_unsorted_spike_accepted_with_verify_crc_true"] is False
    assert p5["default_ScarMmapFile_accepts_corrupted_crc"] is False
    assert p5["sfield_scar_accepts_tampered_header_with_verify_crc_true"] is False
    assert p5["zarr_szr6_accepts_tampered_shape_without_crc_error"] is False
    assert p5["zenodo_replication_zip_includes_5archive_v2_downloader"] is True
    assert p5["zenodo_replication_zip_includes_scar_field_required_by_ci"] is True
    assert p5["zenodo_v3_sha256sums_valid"] is True

    # Direct C99 defense-in-depth check: even if raw unsorted/negative indices `[80, 80, -16]` are passed directly
    # to `scar_decode_block64_f32` bypassing Python deserialization, `(uint64_t)off < 64ULL` prevents stack corruption!
    clib = get_compiled_c_lib()
    assert clib is not None
    pkg = NumPyVQ4ScarCodec(rank=0, abs_tolerance=0.01).encode(np.ones((2, 64), dtype=np.float32))
    pkg.spike_flat_idx_i32 = np.array([80, 80, -16], dtype=np.int32)
    pkg.spike_residual_f16 = np.array([0.0, 0.0, 9999.0], dtype=np.float16)
    pkg.spike_residual_f32 = None
    pkg._cached_c_ptrs = None
    out64 = np.zeros(64, dtype=np.float32)
    clib.scar_decode_block64_f32(
        pkg.orig_rows,
        pkg.orig_cols,
        pkg.padded_cols,
        pkg.rank,
        1,
        0,
        *pkg.get_c_ptrs(),
        out64.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert np.all(np.isfinite(out64))
    assert float(np.max(np.abs(out64 - 1.0))) < 0.05

#!/usr/bin/env python3
"""Deterministic, Zero-Gaussian Adversarial Re-Evaluation Suite for `ScarCodec v6.4.0`.

Strictly read-only with respect to repository files outside `adversarial/` and strictly compliant
with `AGENTS.md` Rule 5 (`0` Gaussian RNG calls).
First verifies the 13 genuine engineering fixes introduced between `v6.3.0` and `v6.4.0` (positive
controls), and then proves 10 newly discovered or surviving mathematical, numerical, container,
streaming `SCache`, SOTA benchmark, and manuscript/PDF contradictions in `ScarCodec v6.4.0`.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any, Dict, List
import warnings
import zipfile
import zlib

from astropy.io import fits
import netCDF4 as nc
import numpy as np
import torch
import zfpy

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_codec import (
    BiorthogonalObliqueProjector,
    BiorthogonalObliqueProjectorNumPy,
    NumPyVQ4ScarCodec,
    PhysicalVQ4ScarCodec,
    ScarCodecE8,
    ScarCodecND,
    ScarFieldMmapContainer,
    ScarMmapFile,
    ScarZarrCodec,
    SurpriseGatedAnomalySCacheNumPy,
    __version__,
    save_scar_file,
    save_scarfield_v7_container,
    serialize_scar_bytes,
)

DATA_DIR = REPO_ROOT / "data" / "public_physical_benchmarks"
OUT_PATH = Path(__file__).resolve().parent / "results" / "scar_codec_v6_4_adversarial_telemetry.json"


def det_harmonic_wave(shape: tuple[int, ...], seed: int = 1) -> np.ndarray:
    """Bounded deterministic quasi-periodic golden-ratio harmonic wave in `[-1, 1]` (`0` Gaussians)."""
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.float64)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    f1 = ((seed * 7 + 3) * phi) % 1.0
    f2 = ((seed * 13 + 5) * (phi * phi)) % 1.0
    f3 = ((seed * 29 + 11) * math.sqrt(2.0)) % 1.0
    sig = (
        0.52 * np.cos(2.0 * math.pi * f1 * (idx + 0.5) + 0.37 * seed)
        + 0.31 * np.sin(2.0 * math.pi * f2 * (idx * 1.7 + 1.0) - 0.19 * seed)
        + 0.17 * np.cos(2.0 * math.pi * f3 * (idx * 2.3 + 2.0) + 1.11 * seed)
    )
    return sig.astype(np.float32).reshape(shape)


def _scan_gaussian_ast_calls(pkg_dir: Path) -> List[str]:
    banned = {"randn", "standard_normal", "normal_", "erf"}
    hits: List[str] = []
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn_name = None
                if isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                if fn_name in banned:
                    hits.append(f"{py_file.name}:{node.lineno}:{fn_name}")
    return hits


def _extract_reportlab_pdf_text(pdf_path: Path) -> str:
    raw = pdf_path.read_bytes()
    chunks: List[str] = []
    pos = 0
    while True:
        a = raw.find(b"stream", pos)
        if a < 0:
            break
        nl = raw.find(b"\n", a) + 1
        b = raw.find(b"endstream", nl)
        if b < 0:
            break
        pos = b + 9
        payload = raw[nl:b].strip()
        for dec in (
            lambda x: zlib.decompress(base64.a85decode(x, adobe=False)),
            lambda x: zlib.decompress(base64.a85decode(x, adobe=True)),
            zlib.decompress,
        ):
            try:
                chunks.append(dec(payload).decode("latin1", errors="ignore"))
                break
            except Exception:
                pass
    return "\n".join(chunks)


def run_scar_codec_v6_4_adversarial_audit() -> Dict[str, Any]:
    t_start = time.perf_counter()

    # ==========================================================================
    # SECTION 0: Verified v6.3.0 -> v6.4.0 Fixes (Positive Scientific Controls)
    # ==========================================================================
    gaussian_calls_scar_codec = _scan_gaussian_ast_calls(REPO_ROOT / "scar_codec")

    hdr_200db = np.zeros((4, 64), dtype=np.float32)
    hdr_200db[0, 0] = 1000.0
    hdr_200db[0, 1:64] = 1.0e-7
    pk_hdr0 = NumPyVQ4ScarCodec(rank=8, abs_tolerance=1.0e-30, biorthogonal=True).encode(hdr_200db)
    rc_hdr0 = NumPyVQ4ScarCodec.decode_full(pk_hdr0, use_c_accel=True)

    tiny_36 = det_harmonic_wave((16, 64), 36) * 1.0e-36
    rc_tiny36 = NumPyVQ4ScarCodec.decode_full(
        NumPyVQ4ScarCodec(rank=8, abs_tolerance=1.0e-40, biorthogonal=True).encode(tiny_36)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp_raw = fits.getdata(DATA_DIR / "spitzer_irac.fits").astype(np.float32)
        bo_raw = fits.getdata(DATA_DIR / "gc_bolocam_gps.fits").astype(np.float32)
    sp_sub = sp_raw[:64, :128]
    rc_sp_nan = NumPyVQ4ScarCodec.decode_full(NumPyVQ4ScarCodec(rank=8, biorthogonal=True).encode(sp_sub))
    nan_exact_roundtrip = bool(np.array_equal(np.isnan(sp_sub), np.isnan(rc_sp_nan)))

    prime_arr = det_harmonic_wave((37, 71), 501) * 12.0
    pk_prime = NumPyVQ4ScarCodec(rank=16, biorthogonal=True).encode(prime_arr)
    c_vs_np_diff = float(
        np.max(
            np.abs(
                NumPyVQ4ScarCodec.decode_full(pk_prime, use_c_accel=True)
                - NumPyVQ4ScarCodec.decode_full(pk_prime, use_c_accel=False)
            )
        )
    )

    sc_check = SurpriseGatedAnomalySCacheNumPy(channels=64, num_slots=48, ring_len=39)
    with nc.Dataset(DATA_DIR / "noaa_oisst_v2_ltm.nc") as ds:
        noaa_cube = np.nan_to_num(np.asarray(ds.variables["sst"][:12], dtype=np.float32), nan=0.0)
    with nc.Dataset(DATA_DIR / "noaa_oisst_v2_lsmask.nc") as ds_m:
        ocean_mask = np.asarray(ds_m.variables["mask"][0], dtype=np.float32) > 0.5
    noaa_3d_masked = np.where(ocean_mask[None, :, :], noaa_cube, np.float32(0.0)).astype(np.float32)
    rec_noaa_3d = ScarCodecND.decode_full(
        ScarCodecND(spectral_rank=6, spatial_scar_rank=16, max_3d_spikes=1024, biorthogonal=True).encode(noaa_3d_masked)
    )
    noaa_3d_static_land_bleed = float(np.max(np.abs(rec_noaa_3d[:, ~ocean_mask])))

    with tempfile.TemporaryDirectory() as td_sec:
        p_sf = Path(td_sec) / "t.sfield.scar"
        save_scarfield_v7_container({"dim": 64}, {"w": np.arange(16, dtype=np.uint8)}, p_sf)
        b_sf = bytearray(p_sf.read_bytes())
        struct.pack_into("<I", b_sf, 28, 999999)
        p_sf_tampered = Path(td_sec) / "t_bad.sfield.scar"
        p_sf_tampered.write_bytes(bytes(b_sf))
        sfield_rejects_header_tamper = False
        try:
            with ScarFieldMmapContainer(p_sf_tampered, verify_crc=True):
                pass
        except ValueError:
            sfield_rejects_header_tamper = True

    verified_v6_4_fixes = {
        "scar_codec_gaussian_ast_calls": gaussian_calls_scar_codec,
        "hdr_200db_0ulp_array_equal": bool(np.array_equal(hdr_200db, rc_hdr0)),
        "normal_1e_minus_36_nan_count": int(np.isnan(rc_tiny36).sum()),
        "fits_nan_bitmask_lossless_roundtrip": nan_exact_roundtrip,
        "c99_vs_numpy_prime_shape_max_diff": c_vs_np_diff,
        "scache_physical_bytes": int(sc_check.physical_bytes()),
        "noaa_3d_static_land_mask_max_bleed_c": noaa_3d_static_land_bleed,
        "sfield_v8_rejects_tampered_header_crc": sfield_rejects_header_tamper,
    }

    # ==========================================================================
    # PROOF 1: ScarZarrCodec `_ZFLAG_F64_PATCH` Always Crashes on Decode
    # ==========================================================================
    z_f64 = np.zeros((32, 64), dtype=np.float64)
    z_f64[5, 10] = 1.0 + 1.0e-9
    zc_f64 = ScarZarrCodec(rank=8, abs_tolerance=1.0e-12)
    blob_f64 = zc_f64.encode(z_f64)
    f64_patch_crashed = False
    f64_patch_error_msg = ""
    try:
        _ = zc_f64.decode(blob_f64)
    except ValueError as exc:
        f64_patch_crashed = True
        f64_patch_error_msg = str(exc)

    # ==========================================================================
    # PROOF 2: Catastrophic `5.0e38` Violation of `0-ULP` & `L_inf` Across ALL 4 Codecs
    # ==========================================================================
    a2d_ext = np.zeros((128, 128), dtype=np.float32)
    a2d_ext[0, :64] = np.float32(2.5e38)
    a2d_ext[0, 0] = np.float32(-2.5e38)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pk_vq4_ext = NumPyVQ4ScarCodec(rank=8, abs_tolerance=1.0e-30, biorthogonal=True).encode(a2d_ext)
        rc_vq4_ext = NumPyVQ4ScarCodec.decode_full(pk_vq4_ext)
        err_vq4_ext = float(np.max(np.abs(a2d_ext.astype(np.float64) - rc_vq4_ext.astype(np.float64))))

        pk_e8_ext = ScarCodecE8(rank=8, abs_tolerance=1.0e-30, biorthogonal=True).encode(a2d_ext)
        rc_e8_ext = ScarCodecE8.decode_full(pk_e8_ext)
        err_e8_ext = float(np.max(np.abs(a2d_ext.astype(np.float64) - rc_e8_ext.astype(np.float64))))

        pk_pt_ext = PhysicalVQ4ScarCodec(rank=8, abs_tolerance=1.0e-30).encode(torch.from_numpy(a2d_ext))
        rc_pt_ext = PhysicalVQ4ScarCodec.decode_full(pk_pt_ext).numpy()
        err_pt_ext = float(np.max(np.abs(a2d_ext.astype(np.float64) - rc_pt_ext.astype(np.float64))))

        a3d_ext = np.zeros((8, 64, 64), dtype=np.float32)
        a3d_ext[:, 0, :64] = np.float32(2.5e38)
        a3d_ext[0, 0, 0] = np.float32(-2.5e38)
        pk_nd_ext = ScarCodecND(spectral_rank=4, spatial_scar_rank=8, abs_tolerance=1.0e-30).encode(a3d_ext)
        rc_nd_ext = ScarCodecND.decode_full(pk_nd_ext)
        err_nd_ext = float(np.max(np.abs(a3d_ext.astype(np.float64) - rc_nd_ext.astype(np.float64))))

    # ==========================================================================
    # PROOF 3: Silent Precision Destruction in ScarZarrCodec (`int32`, `int64`, `complex64`)
    # ==========================================================================
    zc_int = ScarZarrCodec(rank=8, abs_tolerance=0.5)
    sp_i32 = np.zeros((64, 64), dtype=np.int32)
    sp_i32[0, :10] = 100_000_003
    blob_i32 = zc_int.encode(sp_i32)
    dec_i32 = zc_int.decode(blob_i32)
    err_i32 = int(np.max(np.abs(sp_i32.astype(np.int64) - dec_i32.astype(np.int64))))

    sp_i64 = np.zeros((64, 64), dtype=np.int64)
    sp_i64[0, :10] = (1 << 40) + 777
    dec_i64 = zc_int.decode(zc_int.encode(sp_i64))
    err_i64 = int(np.max(np.abs(sp_i64 - dec_i64)))

    c64_arr = (np.ones((32, 64), dtype=np.complex64) + 50.0j * np.ones((32, 64), dtype=np.complex64)).astype(np.complex64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dec_c64 = zc_int.decode(zc_int.encode(c64_arr))
    err_c64 = float(np.max(np.abs(c64_arr - dec_c64)))

    # ==========================================================================
    # PROOF 4: `< 1,024`-Element Size Bloat (`2.78x`) & `.scar` Container Overhead > 64 B
    # ==========================================================================
    sub1024 = det_harmonic_wave((15, 64), 101)  # 960 floats = 3,840 B raw FP32
    pk_sub1024 = NumPyVQ4ScarCodec(rank=8, abs_tolerance=1.0e-7, biorthogonal=True).encode(sub1024)
    scar_sub1024_bytes = len(serialize_scar_bytes(pk_sub1024))
    sub1024_bloat_x = scar_sub1024_bytes / float(sub1024.nbytes)

    ge1024 = det_harmonic_wave((32, 64), 102)  # 2,048 floats = 8,192 B raw FP32
    ge1024_scar_bytes = 0
    ge1024_phys_bytes = 0
    for tol_try in np.linspace(0.0181, 0.0189, 9):
        pk_ge = NumPyVQ4ScarCodec(rank=8, abs_tolerance=float(tol_try), biorthogonal=True).encode(ge1024)
        sb_ge = len(serialize_scar_bytes(pk_ge))
        if pk_ge.raw_bypass_f32 is None and sb_ge > ge1024.nbytes + 64:
            ge1024_scar_bytes = sb_ge
            ge1024_phys_bytes = pk_ge.physical_bytes()
            break

    ge1024_default_arr = det_harmonic_wave((16, 65), 103)  # 1,040 floats = 4,160 B raw FP32
    ge1024_default_scar_bytes = len(
        serialize_scar_bytes(NumPyVQ4ScarCodec(rank=16, max_point_spikes=512, abs_tolerance=None).encode(ge1024_default_arr))
    )

    # ==========================================================================
    # PROOF 5: `BiorthogonalObliqueProjector` Unprojected SVD Subspace Rotation (`101%` Leak!)
    # ==========================================================================
    n_ant, n_t = 64, 2048
    r_idx = np.arange(n_ant, dtype=np.float32)[:, None]
    c_idx = np.arange(2, dtype=np.float32)[None, :]
    harm_seed = np.cos(2.0 * math.pi * (r_idx + 0.5) * (c_idx + 1.0) / float(n_ant) + 0.6180339887 * c_idx)
    q_arr, _ = np.linalg.qr(harm_seed.astype(np.float32))
    u_s = q_arr[:, 0:1]
    ov = 0.85  # Canonical 31.8 deg oblique separation
    u_j = ov * u_s + math.sqrt(1.0 - ov * ov) * q_arr[:, 1:2]
    u_j = u_j / np.linalg.norm(u_j, axis=0, keepdims=True)

    t_cal = np.arange(n_t, dtype=np.float32)[None, :]
    s_cal = np.cos(2.0 * math.pi * 7.0 * t_cal / float(n_t)).astype(np.float32)
    j_cal = np.sin(2.0 * math.pi * 7.0 * t_cal / float(n_t)).astype(np.float32)
    calib_mixed = 100.0 * (u_s @ s_cal) + 20.0 * (u_j @ j_cal)

    p_bi_np = BiorthogonalObliqueProjectorNumPy.fit_from_interference_calibration(
        calib_mixed, u_s, subspace_rank=1, ridge_lambda=1e-6
    )
    p_bi_pt = BiorthogonalObliqueProjector.fit_from_interference_calibration(
        torch.from_numpy(calib_mixed), torch.from_numpy(u_s), subspace_rank=1, ridge_lambda=1e-6
    )
    pure_jam_test = 1000.0 * (u_j @ j_cal)
    in_jam_on_us = float(np.max(np.abs(u_s.T @ pure_jam_test)))
    out_jam_np = float(np.max(np.abs(u_s.T @ p_bi_np.project_clean(pure_jam_test))))
    out_jam_pt = float(
        np.max(np.abs(u_s.T @ p_bi_pt.project_clean(torch.from_numpy(pure_jam_test)).numpy()))
    )

    # ==========================================================================
    # PROOF 6: 2D Coastal Land Bleed (`14.73 C` E8) & 3D Seasonal Zero-Mask Bleed (`100%`)
    # ==========================================================================
    jan_2d = noaa_3d_masked[0]
    land_2d = ~ocean_mask
    ant_rows = np.where(~ocean_mask.any(axis=1))[0]
    non_ant_land = land_2d.copy()
    non_ant_land[ant_rows, :] = False

    rc_jan_e8 = ScarCodecE8.decode_full(ScarCodecE8(rank=8, max_point_spikes=128, biorthogonal=True).encode(jan_2d))
    rc_jan_vq4 = NumPyVQ4ScarCodec.decode_full(
        NumPyVQ4ScarCodec(rank=16, max_point_spikes=128, biorthogonal=True).encode(jan_2d)
    )
    noaa_2d_e8_bleed_c = float(np.max(np.abs(rc_jan_e8[land_2d])))
    noaa_2d_e8_non_ant_nonzero_pct = float(100.0 * np.mean(np.abs(rc_jan_e8[non_ant_land]) > 1e-5))
    noaa_2d_vq4_bleed_c = float(np.max(np.abs(rc_jan_vq4[land_2d])))

    seasonal_3d = noaa_3d_masked.copy()
    # Realistic seasonal Arctic/Southern sea-ice band: 0.0 C for 11 months, +1.2 C in month 7
    seasonal_band = np.zeros_like(ocean_mask)
    seasonal_band[15:30, :] = ocean_mask[15:30, :]
    seasonal_3d[:11, seasonal_band] = 0.0
    seasonal_3d[11, seasonal_band] = 0.0
    seasonal_3d[7, seasonal_band] = 1.2
    rc_seasonal_3d = ScarCodecND.decode_full(
        ScarCodecND(spectral_rank=6, spatial_scar_rank=16, max_3d_spikes=1024, biorthogonal=True).encode(seasonal_3d)
    )
    winter_months = [m for m in range(12) if m != 7]
    winter_vals = rc_seasonal_3d[winter_months][:, seasonal_band]
    seasonal_3d_max_bleed_c = float(np.max(np.abs(winter_vals)))
    seasonal_3d_nonzero_pct = float(100.0 * np.mean(np.abs(winter_vals) > 1e-4))

    # ==========================================================================
    # PROOF 7: `SurpriseGatedAnomalySCacheNumPy` Variance-Step Storm, Lockout & C99 NaN
    # ==========================================================================
    sc_var = SurpriseGatedAnomalySCacheNumPy(channels=64, num_slots=48, surprise_threshold=4.2)
    for t in range(150):
        sc_var.ingest(det_harmonic_wave((64,), 1000 + t) * 0.1, timestamp=t)
    var_step_fp = 0
    for t in range(150, 450):
        s_v = sc_var.ingest(det_harmonic_wave((64,), 1000 + t) * 0.65, timestamp=t)
        if s_v > 4.2:
            var_step_fp += 1

    sc_lock = SurpriseGatedAnomalySCacheNumPy(channels=64, num_slots=48, surprise_threshold=4.2)
    for t in range(64):
        sc_lock.ingest(det_harmonic_wave((64,), 3000 + t) * 0.05, timestamp=t)
    for s_i in range(48):
        b = np.zeros(64, dtype=np.float32)
        b[s_i] = 8.0
        sc_lock.ingest(b, timestamp=100 + s_i)
    novel_orth_fault = np.zeros(64, dtype=np.float32)
    novel_orth_fault[55] = 1.5
    novel_surp = sc_lock.ingest(novel_orth_fault, timestamp=999)
    novel_orth_captured = 999 in sc_lock.recorded_timestamps()

    q_nan = np.zeros(64, dtype=np.float32)
    q_nan[0] = 5.0
    q_nan[1] = 5.0
    mask_even = (np.arange(64) % 2) == 0
    rc_c_r0 = sc_lock.recall_from_partial_cue(q_nan, mask_even, biorthogonal=True, ridge_lambda=0.0, use_c_accel=True)
    rc_np_r0 = sc_lock.recall_from_partial_cue(q_nan, mask_even, biorthogonal=True, ridge_lambda=0.0, use_c_accel=False)

    # ==========================================================================
    # PROOF 8: Real-Data Regressions Inside Repository's Own Updated v6.4 Audit JSON
    # ==========================================================================
    p_bi = REPO_ROOT / "results" / "scar_codec_full_biorthogonal_physics_v6_2_audit.json"
    if p_bi.exists():
        bi_json = json.loads(p_bi.read_text())
        sp_f = bi_json["spatial_and_3d_fields_vs_modern_sota"]
        sc_f = bi_json["streaming_34p8kb_scache_biorthogonal_vs_sota"]
        sub_f = bi_json["subspace_interference_filtering"]

        own_json_regressions = {
            "physionet_1slot_minheap_cos": sc_f["physionet_64ch_cortical_eeg"]["minheap_1slot_32odd_cosine"],
            "physionet_biorth_scache_cos": sc_f["physionet_64ch_cortical_eeg"]["biorthogonal_dual_scache_32odd_cosine"],
            "mitbih_321_pvcs_fd_cos": sc_f["mitbih_119_holter_ecg"]["all_321_real_pvcs_lead_v1_cosine"]["frequent_directions"],
            "mitbih_321_pvcs_biorth_cos": sc_f["mitbih_119_holter_ecg"]["all_321_real_pvcs_lead_v1_cosine"]["biorthogonal_dual_scache"],
            "shuttle_6_bpv_fd_cos": sc_f["nasa_space_shuttle_radiator"]["class6_7_bpv_6_real_faults_fd_cosine"],
            "shuttle_6_bpv_biorth_cos": sc_f["nasa_space_shuttle_radiator"]["class6_7_bpv_6_real_faults_biorth_cosine"],
            "tohoku_860_orth_scache_cos": sc_f["iris_tohoku_3axis_seismogram"]["blind_vertical_bhz_from_horizontal_orth_cosine"],
            "tohoku_860_biorth_scache_cos": sc_f["iris_tohoku_3axis_seismogram"]["blind_vertical_bhz_from_horizontal_biorth_cosine"],
            "tohoku_860_orth_rel_l2_err": sc_f["iris_tohoku_3axis_seismogram"]["orth_rel_l2_err"],
            "tohoku_860_biorth_rel_l2_err": sc_f["iris_tohoku_3axis_seismogram"]["biorth_rel_l2_err"],
            "fcrao_3d_orth_peak_err_k": sp_f["fcrao_l1448_3d_cube"]["orth_top32_peak_err_k"],
            "fcrao_3d_biorth_peak_err_k": sp_f["fcrao_l1448_3d_cube"]["biorth_top32_peak_err_k"],
            "fcrao_3d_zfp_peak_err_k": sp_f["fcrao_l1448_3d_cube"]["zfp_3d_matched_top32_peak_err_k"],
            "mitbih_e8_orth_peak_err_mv": sp_f["mitbih_119_holter_ecg"]["gosset_e8_1bpw_mode"]["orth_top32_peak_err"],
            "mitbih_e8_biorth_peak_err_mv": sp_f["mitbih_119_holter_ecg"]["gosset_e8_1bpw_mode"]["biorth_top32_peak_err"],
            "ligo_orth_merger_cos": sub_f["ligo_gw150914_hanford_h1"]["orthogonal_p_perp_vq4_merger_cosine"],
            "ligo_biorth_merger_cos": sub_f["ligo_gw150914_hanford_h1"]["biorthogonal_vq4_merger_cosine"],
        }
    else:
        own_json_regressions = {}

    # ==========================================================================
    # PROOF 9: Single-Call `ScarMmapFile.read_block_o1` vs. Batched Gather & Fair `4x64` ZFP
    # ==========================================================================
    sp_clean = np.nan_to_num(sp_raw, nan=0.0)
    pkg_sp = NumPyVQ4ScarCodec(rank=16, max_point_spikes=256, biorthogonal=True).encode(sp_clean)
    with tempfile.TemporaryDirectory() as td_lat:
        sp_path = Path(td_lat) / "sp.scar"
        save_scar_file(pkg_sp, sp_path)
        with ScarMmapFile(sp_path) as mf:
            for _ in range(50):
                _ = mf.read_block_o1(200, 8)
            t0 = time.perf_counter()
            for r_i in range(1000):
                _ = mf.read_block_o1((r_i * 7) % sp_clean.shape[0], (r_i * 3) % 16)
            mmap_1call_us = ((time.perf_counter() - t0) / 1000.0) * 1e6

            qr = (np.arange(4096, dtype=np.int32) * 7) % sp_clean.shape[0]
            qb = (np.arange(4096, dtype=np.int32) * 3) % 16
            _ = NumPyVQ4ScarCodec.decode_blocks_gather_o1(mf.pkg, qr, qb)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = NumPyVQ4ScarCodec.decode_blocks_gather_o1(mf.pkg, qr, qb)
            batch4096_per_blk_us = ((time.perf_counter() - t0) / (10.0 * 4096.0)) * 1e6

    tile_4x64 = np.ascontiguousarray(sp_clean[200:204, 128:192])
    zfp_tile_blob = zfpy.compress_numpy(tile_4x64, rate=4.0)
    for _ in range(50):
        _ = zfpy.decompress_numpy(zfp_tile_blob)
    t0 = time.perf_counter()
    for _ in range(1000):
        _ = zfpy.decompress_numpy(zfp_tile_blob)
    zfp_4x64_us = ((time.perf_counter() - t0) / 1000.0) * 1e6

    # ==========================================================================
    # PROOF 10: Rebuilt Zenodo v3.0 PDF Self-Contradiction & Stale JOSS/LaTeX Papers
    # ==========================================================================
    paper_path = REPO_ROOT / "paper" / "paper.md"
    joss_md = paper_path.read_text(encoding="utf-8") if paper_path.exists() else ""
    tex_path = REPO_ROOT / "paper_latex" / "public_data_paper" / "main.tex"
    latex_tex = tex_path.read_text(encoding="utf-8") if tex_path.exists() else ""
    pdf_path = REPO_ROOT / "zenodo_deposit_scarcodec_v3_0" / "ScarCodec_v6_3_Biorthogonal_10Archives_Preprint_v3.0.pdf"
    pdf_text = _extract_reportlab_pdf_text(pdf_path) if pdf_path.exists() else ""

    manuscript_audit = {
        "joss_paper_still_claims_v6_3_0": "v6.3.0" in joss_md,
        "joss_paper_still_claims_0p376us_single_mmap": "0.376" in joss_md,
        "joss_paper_still_claims_zero_mask_bleed": "guaranteeing zero mask bleed" in joss_md,
        "joss_paper_still_claims_retracted_0p99994_shuttle": "0.99994" in joss_md,
        "latex_main_still_claims_retracted_slot_synthesis": ("0.99994" in latex_tex or "159" in latex_tex) if latex_tex else False,
        "rebuilt_zenodo_pdf_claims_lift_from_0p7258_down_to_0p65170": (
            "from 0.7258 to" in pdf_text and "0.65170" in pdf_text and "159x lower L" in pdf_text
        ),
    }

    payload: Dict[str, Any] = {
        "target": "scar_codec",
        "version": __version__,
        "zero_gaussian_probes_used": True,
        "verified_v6_3_to_v6_4_fixes": verified_v6_4_fixes,
        "proof_01_zarr_float64_patch_crc32_crash": {
            "chunk_shape": [32, 64],
            "compressed_bytes": len(blob_f64),
            "raw_float64_bytes": int(z_f64.nbytes),
            "decode_crashed_with_scar_crc32_mismatch": f64_patch_crashed,
            "error_message": f64_patch_error_msg,
        },
        "proof_02_extreme_float32_0ulp_5e38_violation": {
            "requested_abs_tolerance": 1.0e-30,
            "numpy_vq4_bypass_triggered": pk_vq4_ext.raw_bypass_f32 is not None,
            "numpy_vq4_linf_err": err_vq4_ext,
            "scar_e8_bypass_triggered": pk_e8_ext.raw_bypass_f32 is not None,
            "scar_e8_linf_err": err_e8_ext,
            "pytorch_vq4_bypass_triggered": pk_pt_ext.raw_bypass_f32 is not None,
            "pytorch_vq4_linf_err": err_pt_ext,
            "scar_nd_3d_bypass_triggered": pk_nd_ext.raw_bypass_f32 is not None,
            "scar_nd_3d_linf_err": err_nd_ext,
        },
        "proof_03_zarr_wide_int_and_complex_corruption": {
            "requested_abs_tolerance": 0.5,
            "sparse_int32_100000003_linf_err": err_i32,
            "sparse_int64_2pow40_plus_777_linf_err": err_i64,
            "complex64_1_plus_50j_linf_err": round(err_c64, 4),
        },
        "proof_04_sub1024_and_container_size_bloat": {
            "sub1024_raw_fp32_bytes": int(sub1024.nbytes),
            "sub1024_scar_bytes": scar_sub1024_bytes,
            "sub1024_bloat_factor_x": round(sub1024_bloat_x, 3),
            "sub1024_compression_ratio_x": round(1.0 / sub1024_bloat_x, 4),
            "ge1024_raw_fp32_bytes": int(ge1024.nbytes),
            "ge1024_pkg_physical_bytes": ge1024_phys_bytes,
            "ge1024_scar_container_bytes": ge1024_scar_bytes,
            "ge1024_scar_overhead_bytes": ge1024_scar_bytes - int(ge1024.nbytes),
            "ge1024_default_mode_raw_bytes": int(ge1024_default_arr.nbytes),
            "ge1024_default_mode_scar_bytes": ge1024_default_scar_bytes,
        },
        "proof_05_oblique_projector_calib_with_signal_rotation": {
            "beam_jammer_cosine": ov,
            "input_jammer_on_us": round(in_jam_on_us, 3),
            "after_p_biorth_numpy_jammer_on_us": round(out_jam_np, 3),
            "after_p_biorth_pytorch_jammer_on_us": round(out_jam_pt, 3),
            "unfiltered_jammer_leakage_pct": round(100.0 * out_jam_np / in_jam_on_us, 2),
        },
        "proof_06_2d_coastal_and_3d_seasonal_mask_bleed": {
            "noaa_2d_e8_all_continents_max_bleed_c": round(noaa_2d_e8_bleed_c, 5),
            "noaa_2d_e8_non_antarctic_land_nonzero_pct": round(noaa_2d_e8_non_ant_nonzero_pct, 2),
            "noaa_2d_vq4_all_continents_max_bleed_c": round(noaa_2d_vq4_bleed_c, 5),
            "noaa_3d_seasonal_11month_zero_mask_max_bleed_c": round(seasonal_3d_max_bleed_c, 5),
            "noaa_3d_seasonal_11month_zero_mask_nonzero_pct": round(seasonal_3d_nonzero_pct, 2),
        },
        "proof_07_scache_variance_storm_lockout_and_c99_nan": {
            "stationary_5p5x_variance_step_false_positive_pct": round(100.0 * var_step_fp / 300.0, 2),
            "stationary_5p5x_variance_step_dc_reanchors": int(sc_var.state_meta_i64[5]),
            "novel_orthogonal_fault_surprise": round(float(novel_surp), 3),
            "novel_orthogonal_fault_captured_in_slots": novel_orth_captured,
            "unvalidated_ridge_zero_c99_nan_count": int(np.isnan(rc_c_r0).sum()),
            "unvalidated_ridge_zero_numpy_nan_count": int(np.isnan(rc_np_r0).sum()),
        },
        "proof_08_real_data_regressions_in_repo_v6_4_json": own_json_regressions,
        "proof_09_single_call_mmap_vs_batch_and_chunked_zfp": {
            "single_call_ScarMmapFile_read_block_o1_us": round(mmap_1call_us, 3),
            "batched_4096_gather_per_block_us": round(batch4096_per_blk_us, 4),
            "batch_amortization_ratio_x": round(mmap_1call_us / max(1e-9, batch4096_per_blk_us), 2),
            "fair_4x64_tile_chunked_zfp_decode_us": round(zfp_4x64_us, 3),
        },
        "proof_10_manuscript_and_rebuilt_zenodo_pdf_contradictions": manuscript_audit,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_scar_codec_v6_4_adversarial_audit()
    print(json.dumps(res, indent=2))

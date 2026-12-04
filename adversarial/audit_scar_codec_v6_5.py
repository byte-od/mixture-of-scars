#!/usr/bin/env python3
"""Deterministic Adversarial Audit of `ScarCodec v6.5.0` & `blindagem_scarcoded_v6_5_relatorio.md`.

Strict Scientific Protocol (`AGENTS.md` §1–§6):
  - Zero modifications to any project file outside `adversarial/` (and preserves `audit_scar_codec_v6_4.py` intact).
  - Zero Gaussian RNG calls (`0` calls to `randn`, `standard_normal`, `normal_`, `exp(-x^2)`, `erf`).
  - Verifies both:
      (A) Positive Controls: all `v6.4.0 -> v6.5.0` code fixes on their targeted inputs.
      (B) 9 Proven Breaks (`Breaks 01–09`) refuting over-broad mathematical, systems, and manuscript claims in `v6.5.0`.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial.audit_scar_codec_v6_4 import run_scar_codec_v6_4_adversarial_audit
import scar_codec
from scar_codec import (
    BiorthogonalObliqueProjector,
    BiorthogonalObliqueProjectorNumPy,
    NumPyVQ4ScarCodec,
    PhysicalVQ4ScarCodec,
    ScarCodecE8,
    ScarCodecND,
    ScarMmapFile,
    ScarZarrCodec,
    SurpriseGatedAnomalySCacheNumPy,
    save_scar_file,
    serialize_scar_bytes,
)

TELEMETRY_OUT = Path(__file__).resolve().parent / "results" / "scar_codec_v6_5_adversarial_telemetry.json"


def det_harmonic_field(shape: tuple[int, ...], seed: int = 1) -> np.ndarray:
    """Deterministic irrational-frequency harmonic wave (`0` Gaussian RNG calls)."""
    n = math.prod(shape)
    idx = np.arange(n, dtype=np.float64)
    w = 0.65 * np.sin(0.173 * idx + seed * 1.6180339887) + 0.35 * np.cos(0.071 * idx * (1 + (seed % 5)) + seed)
    return w.astype(np.float32).reshape(shape)


def run_scar_codec_v6_5_adversarial_audit() -> Dict[str, Any]:
    t0 = time.perf_counter()

    # ==========================================================================
    # Section A: Positive Controls — Verified `v6.4.0 -> v6.5.0` Remediations
    # ==========================================================================
    v64_recheck = run_scar_codec_v6_4_adversarial_audit()
    banned = {"randn", "standard_normal", "normal_", "erf"}
    codec_gauss_hits = []
    for pyf in sorted((REPO_ROOT / "scar_codec").glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                fn = (
                    n.func.attr
                    if isinstance(n.func, ast.Attribute)
                    else (n.func.id if isinstance(n.func, ast.Name) else None)
                )
                if fn in banned:
                    codec_gauss_hits.append(f"{pyf.name}:{n.lineno}:{fn}")

    positive_controls = {
        "scar_codec_version": scar_codec.__version__,
        "scar_codec_gaussian_ast_calls": len(codec_gauss_hits),
        "zarr_float64_patch_crc32_fixed": not v64_recheck["proof_01_zarr_float64_patch_crc32_crash"][
            "decode_crashed_with_scar_crc32_mismatch"
        ],
        "flt_max_2p5e38_0ulp_fixed": v64_recheck["proof_02_extreme_float32_0ulp_5e38_violation"]["numpy_vq4_linf_err"] == 0.0,
        "zarr_int64_exact_fixed": v64_recheck["proof_03_zarr_wide_int_and_complex_corruption"][
            "sparse_int64_2pow40_plus_777_linf_err"
        ]
        == 0.0,
        "container_64b_ceiling_fixed": v64_recheck["proof_04_sub1024_and_container_size_bloat"][
            "ge1024_scar_overhead_bytes"
        ]
        <= 64,
        "noaa_180x360_2d_and_3d_zero_mask_fixed": (
            v64_recheck["proof_06_2d_coastal_and_3d_seasonal_mask_bleed"]["noaa_2d_vq4_all_continents_max_bleed_c"] == 0.0
            and v64_recheck["proof_06_2d_coastal_and_3d_seasonal_mask_bleed"][
                "noaa_3d_seasonal_11month_zero_mask_max_bleed_c"
            ]
            == 0.0
        ),
        "single_call_mmap_sub_3p5us_fixed": v64_recheck["proof_09_single_call_mmap_vs_batch_and_chunked_zfp"][
            "single_call_ScarMmapFile_read_block_o1_us"
        ]
        < 3.5,
    }

    # ==========================================================================
    # Break 1: Option B ('auto') Asymptotic Perimeter-to-Area & Diagonal Coastline Bleed
    # ==========================================================================
    sst_cont = 22.0 + 6.0 * det_harmonic_field((64, 3328), seed=101)
    sst_cont[:, :1680] = 0.0  # 50.48% of the entire grid is one contiguous continent (`1680 = 26 * 64 + 16`)
    cont_land = sst_cont == 0.0
    pk_vq_cont = NumPyVQ4ScarCodec(rank=16, biorthogonal=True, preserve_exact_zeros="auto").encode(sst_cont)
    pk_e8_cont = ScarCodecE8(rank=16, biorthogonal=True, preserve_exact_zeros="auto").encode(sst_cont)
    rec_vq_cont = NumPyVQ4ScarCodec.decode_full(pk_vq_cont)
    rec_e8_cont = ScarCodecE8.decode_full(pk_e8_cont)

    sst_diag = 20.0 + 5.0 * det_harmonic_field((128, 128), seed=102)
    for r in range(128):
        for dc in range(3):
            if r + dc < 128:
                sst_diag[r, r + dc] = 0.0
        c2 = (r + 40) % 125
        sst_diag[r, c2 : c2 + 3] = 0.0
    diag_land = sst_diag == 0.0
    pk_diag = NumPyVQ4ScarCodec(rank=16, biorthogonal=True, preserve_exact_zeros="auto").encode(sst_diag)
    rec_diag = NumPyVQ4ScarCodec.decode_full(pk_diag)

    break_01_option_b_coastal_bleed = {
        "continent_grid_shape": [64, 3328],
        "continent_land_fraction_pct": round(100.0 * float(cont_land.mean()), 2),
        "continent_auto_zero_mask_enabled": pk_vq_cont.zero_mask_u64 is not None,
        "continent_vq4_max_coastal_bleed_c": round(float(np.max(np.abs(rec_vq_cont[cont_land]))), 5),
        "continent_e8_max_coastal_bleed_c": round(float(np.max(np.abs(rec_e8_cont[cont_land]))), 5),
        "diagonal_3px_islands_land_fraction_pct": round(100.0 * float(diag_land.mean()), 2),
        "diagonal_3px_auto_zero_mask_enabled": pk_diag.zero_mask_u64 is not None,
        "diagonal_3px_vq4_max_bleed_c": round(float(np.max(np.abs(rec_diag[diag_land]))), 5),
    }

    # ==========================================================================
    # Break 2: `BiorthogonalObliqueProjector` (`P_biorth`) 629% Jammer Injection & 24x Thermal Blowup
    # ==========================================================================
    c_ant, n_t = 32, 256
    u_s = np.zeros((c_ant, 1), dtype=np.float32)
    u_s[0, 0] = 1.0
    u_j = np.zeros((c_ant, 1), dtype=np.float32)
    u_j[0, 0] = 0.85
    u_j[1, 0] = math.sqrt(1.0 - 0.85**2)
    t_grid = np.linspace(0.0, 1.0, n_t, dtype=np.float32)[None, :]
    s_cal = np.sin(2.0 * np.pi * 5.0 * t_grid).astype(np.float32)
    j_cal = np.sin(2.0 * np.pi * 5.35 * t_grid + 0.4).astype(np.float32)
    emp_corr = float(np.dot(s_cal.ravel(), j_cal.ravel()) / (np.linalg.norm(s_cal) * np.linalg.norm(j_cal)))
    cal_mix = 100.0 * (u_s @ s_cal) + 1.0 * (u_j @ j_cal)

    p_bi_np = BiorthogonalObliqueProjectorNumPy.fit_from_interference_calibration(cal_mix, u_s, subspace_rank=1)
    p_bi_pt = BiorthogonalObliqueProjector.fit_from_interference_calibration(
        torch.from_numpy(cal_mix), torch.from_numpy(u_s), subspace_rank=1
    )
    pure_jammer = 1000.0 * (u_j @ j_cal)
    raw_jam_us = float(np.max(np.abs(u_s.T @ pure_jammer)))
    after_np_jam_us = float(np.max(np.abs(u_s.T @ p_bi_np.project_clean(pure_jammer))))
    after_pt_jam_us = float(np.max(np.abs(u_s.T @ p_bi_pt.project_clean(torch.from_numpy(pure_jammer)).numpy())))

    thermal = 1.0e-3 * det_harmonic_field((c_ant, n_t), seed=303)
    cal_no_jam = 100.0 * (u_s @ s_cal) + thermal
    p_bi_nojam = BiorthogonalObliqueProjectorNumPy.fit_from_interference_calibration(cal_no_jam, u_s, subspace_rank=1)
    thermal_gain_x = float(np.linalg.norm(p_bi_nojam.project_clean(thermal)) / np.linalg.norm(thermal))

    break_02_pbiorth_jammer_injection = {
        "finite_window_sample_correlation": round(emp_corr, 5),
        "raw_jammer_on_us": round(raw_jam_us, 3),
        "after_pbiorth_numpy_jammer_on_us": round(after_np_jam_us, 3),
        "after_pbiorth_pytorch_jammer_on_us": round(after_pt_jam_us, 3),
        "jammer_amplification_pct_vs_unfiltered": round(100.0 * after_np_jam_us / raw_jam_us, 2),
        "jammer_free_thermal_noise_amplification_x": round(thermal_gain_x, 3),
    }

    # ==========================================================================
    # Break 3: `ScarZarrCodec.decode(out=...)` Silent Discard on Non-Contiguous Slices + `float64` Scale Collapse
    # ==========================================================================
    zc = ScarZarrCodec(rank=8, abs_tolerance=1e-4, mode="vq4")
    arr_1d = 10.0 + det_harmonic_field((1024,), seed=21)
    blob_1d = zc.encode(arr_1d)
    big_f32 = np.zeros((64, 64), dtype=np.float32)
    out_sub_f32 = big_f32[:32, :32]
    _ = zc.decode(blob_1d, out=out_sub_f32)
    big_u8 = np.zeros((64, 256), dtype=np.uint8)
    out_sub_u8 = big_u8[:32, :128]
    _ = zc.decode(blob_1d, out=out_sub_u8)

    t64 = np.linspace(0.0, 2.0 * np.pi, 64 * 256, dtype=np.float64).reshape(64, 256)
    f64_1e100 = 1.0e-100 * np.sin(4.0 * t64)
    zc_lossy = ScarZarrCodec(rank=8, abs_tolerance=None, mode="vq4")
    rec_f64_1e100 = zc_lossy.decode(zc_lossy.encode(f64_1e100))
    f64_1e50 = 1.0e50 * np.sin(4.0 * t64)
    blob_f64_1e50 = zc_lossy.encode(f64_1e50)

    break_03_zarr_out_discard_and_f64_collapse = {
        "non_contiguous_f32_out_silently_left_all_zero": bool(np.all(out_sub_f32 == 0.0)),
        "non_contiguous_u8_out_silently_left_all_zero": bool(np.all(out_sub_u8 == 0)),
        "f64_1e_minus_100_lossy_reconstructed_max": float(np.max(np.abs(rec_f64_1e100))),
        "f64_1e_minus_100_wiped_100pct_to_zero": bool(np.all(rec_f64_1e100 == 0.0)),
        "f64_1e50_smooth_wave_compression_ratio_x": round(f64_1e50.nbytes / float(len(blob_f64_1e50)), 4),
    }

    # ==========================================================================
    # Break 4: `SCache` 42-Decade Blindness (`LIGO 1e-19`), Variance Ratchet Blindness & Stuck-Sensor False Alarm
    # ==========================================================================
    sc_ligo = SurpriseGatedAnomalySCacheNumPy(channels=64, num_slots=48)
    for t in range(64):
        sc_ligo.ingest(det_harmonic_field((64,), seed=400 + t) * np.float32(1.0e-19), timestamp=t)
    s_ligo = sc_ligo.ingest(np.full(64, 1.0e-13, dtype=np.float32), timestamp=999)

    sc_ratchet = SurpriseGatedAnomalySCacheNumPy(channels=64, num_slots=48)
    ch = np.arange(64, dtype=np.float64)
    for t in range(64):
        f = (0.10 * np.cos(0.31 * t * (ch + 1.0) + 0.7 * ch) + 0.08 * np.sin(0.53 * t * (ch + 2.0))).astype(np.float32)
        sc_ratchet.ingest(f, timestamp=t)
    for t in range(20):
        b_t = 20.0 * (
            0.10 * np.cos(0.37 * (t + 5) * (ch + 1.0) + 0.9 * ch) + 0.08 * np.sin(0.61 * (t + 5) * (ch + 2.0))
        ).astype(np.float32)
        sc_ratchet.ingest(b_t, timestamp=100 + t)
    for t in range(20):
        f = (0.10 * np.cos(0.31 * (t + 90) * (ch + 1.0) + 0.7 * ch) + 0.08 * np.sin(0.53 * (t + 90) * (ch + 2.0))).astype(
            np.float32
        )
        sc_ratchet.ingest(f, timestamp=200 + t)
    s_missed_18sigma = sc_ratchet.ingest(np.full(64, 2.0, dtype=np.float32), timestamp=888)

    sc_dc = SurpriseGatedAnomalySCacheNumPy(channels=64, num_slots=48)
    for t in range(64):
        sc_dc.ingest(det_harmonic_field((64,), seed=900 + t) * 0.1, timestamp=t)
    for t in range(12):
        sc_dc.ingest(np.full(64, 1.0, dtype=np.float32), timestamp=300 + t)
    s_nominal_false = sc_dc.ingest(np.zeros(64, dtype=np.float32), timestamp=555)

    break_04_scache_ligo_ratchet_and_dc_flaws = {
        "ligo_1e19_plus_1e6x_shock_surprise": s_ligo,
        "ligo_recorded_slots_count": len(sc_ligo.recorded_timestamps()),
        "post_burst_variance_ratchet_18sigma_surprise": round(s_missed_18sigma, 4),
        "post_burst_18sigma_fault_captured": 888 in sc_ratchet.recorded_timestamps(),
        "return_to_normal_after_12step_stuck_valve_surprise": round(s_nominal_false, 4),
        "nominal_zero_falsely_stored_in_fault_slots": 555 in sc_dc.recorded_timestamps(),
    }

    # ==========================================================================
    # Break 5: IEEE-754 `-0.0f` Sign-Bit Destruction (`2*pi` Branch-Cut Jump) Under `0-ULP` Mode
    # ==========================================================================
    nz_arr = np.full((32, 128), -0.0, dtype=np.float32)
    nz_arr[:8, :64] = det_harmonic_field((8, 64), seed=11)
    nz_arr[0, 10:20] = np.float32(-0.0)
    pk_vq_nz = NumPyVQ4ScarCodec(rank=8, abs_tolerance=1e-45, preserve_exact_zeros=True).encode(nz_arr)
    pk_e8_nz = ScarCodecE8(rank=8, abs_tolerance=1e-45, preserve_exact_zeros=True).encode(nz_arr)
    rec_vq_nz = NumPyVQ4ScarCodec.decode_full(pk_vq_nz)
    rec_e8_nz = ScarCodecE8.decode_full(pk_e8_nz)
    rec_zarr_nz = ScarZarrCodec(rank=8, abs_tolerance=1e-45, preserve_exact_zeros=True).decode(
        ScarZarrCodec(rank=8, abs_tolerance=1e-45, preserve_exact_zeros=True).encode(nz_arr)
    )
    atan2_jump = abs(float(np.atan2(rec_vq_nz[16, 0], -1.0)) - float(np.atan2(nz_arr[16, 0], -1.0)))

    break_05_ieee754_neg_zero_0ulp_break = {
        "raw_bypass_triggered": pk_vq_nz.raw_bypass_f32 is not None,
        "vq4_gate_g0_signbit_preserved": bool(np.signbit(rec_vq_nz[16, 0])),
        "vq4_mixed_block_signbit_preserved": bool(np.signbit(rec_vq_nz[0, 12])),
        "e8_signbit_preserved": bool(np.signbit(rec_e8_nz[16, 0])),
        "zarr_signbit_preserved": bool(np.signbit(rec_zarr_nz[16, 0])),
        "atan2_branch_cut_jump_rad": round(atan2_jump, 6),
    }

    # ==========================================================================
    # Break 6: Phantom `(21.3x, 0.44 us)` E8 Batch Star in Hero Fig. 1E & 27x E8 `decode_full` Gap
    # ==========================================================================
    big_field = det_harmonic_field((256, 1024), seed=802)
    pk_vq_big = NumPyVQ4ScarCodec(rank=8, biorthogonal=True).encode(big_field)
    pk_e8_big = ScarCodecE8(rank=8, biorthogonal=True).encode(big_field)
    with tempfile.TemporaryDirectory() as td:
        p_v = Path(td) / "v.scar"
        p_e = Path(td) / "e.scar"
        save_scar_file(pk_vq_big, p_v)
        save_scar_file(pk_e8_big, p_e)
        q_r = np.arange(1024, dtype=np.int32) % 256
        q_b = np.arange(1024, dtype=np.int32) % 16
        with ScarMmapFile(p_v) as m_v, ScarMmapFile(p_e) as m_e:
            _ = m_v.read_blocks_gather_o1(q_r, q_b)
            _ = m_e.read_blocks_gather_o1(q_r, q_b)
            t_s = time.perf_counter()
            for _ in range(8):
                _ = m_v.read_blocks_gather_o1(q_r, q_b)
            vq_gather_us = ((time.perf_counter() - t_s) / (8 * 1024)) * 1e6
            t_s = time.perf_counter()
            for _ in range(8):
                _ = m_e.read_blocks_gather_o1(q_r, q_b)
            e8_gather_us = ((time.perf_counter() - t_s) / (8 * 1024)) * 1e6

    t_s = time.perf_counter()
    _ = NumPyVQ4ScarCodec.decode_full(pk_vq_big, use_c_accel=True)
    vq_full_ms = (time.perf_counter() - t_s) * 1e3
    t_s = time.perf_counter()
    _ = ScarCodecE8.decode_full(pk_e8_big, use_c_accel=True)
    e8_full_ms = (time.perf_counter() - t_s) * 1e3

    c_src = (REPO_ROOT / "scar_codec" / "c_kernels.c").read_text(encoding="utf-8")
    break_06_e8_missing_c99_gather_and_full = {
        "c_kernels_has_e8_gather_fn": "scar_e8_decode_blocks_gather" in c_src,
        "c_kernels_has_e8_decode_full_fn": "scar_e8_decode_full" in c_src,
        "scar_e8_class_has_decode_blocks_gather_o1": hasattr(ScarCodecE8, "decode_blocks_gather_o1"),
        "vq4_mmap_gather_us_per_blk": round(vq_gather_us, 4),
        "e8_mmap_gather_us_per_blk": round(e8_gather_us, 4),
        "e8_vs_vq4_gather_slowdown_x": round(e8_gather_us / max(1e-9, vq_gather_us), 2),
        "vq4_decode_full_ms": round(vq_full_ms, 3),
        "e8_decode_full_ms": round(e8_full_ms, 3),
        "e8_vs_vq4_decode_full_slowdown_x": round(e8_full_ms / max(1e-9, vq_full_ms), 2),
    }

    # ==========================================================================
    # Break 7: `ScarCodecND` Missing `.scar` Serialization, `CRC32`, `mmap`, and Zarr 3D Path
    # ==========================================================================
    nd_pkg = ScarCodecND(spectral_rank=4, spatial_scar_rank=8).encode(det_harmonic_field((8, 16, 16), seed=801))
    nd_serialize_crashed = False
    nd_err = ""
    try:
        _ = serialize_scar_bytes(nd_pkg)
    except Exception as exc:
        nd_serialize_crashed = True
        nd_err = f"{type(exc).__name__}: {exc}"
    zarr_src = (REPO_ROOT / "scar_codec" / "zarr_codec.py").read_text(encoding="utf-8")

    break_07_scar_nd_no_container_or_mmap = {
        "serialize_scar_bytes_crashed": nd_serialize_crashed,
        "error_message": nd_err,
        "zarr_codec_uses_scar_codec_nd": "ScarCodecND" in zarr_src,
    }

    # ==========================================================================
    # Break 8: PyTorch Twin `PhysicalVQ4ScarCodec` Missing `biorthogonal=True` (`AGENTS.md` §6)
    # ==========================================================================
    pt_biorth_crashed = False
    try:
        _ = PhysicalVQ4ScarCodec(rank=8, biorthogonal=True)  # type: ignore[call-arg]
    except TypeError:
        pt_biorth_crashed = True

    break_08_pytorch_twin_missing_biorthogonal = {
        "physical_vq4_accepts_biorthogonal_kwarg": not pt_biorth_crashed,
    }

    # ==========================================================================
    # Break 9: Manuscript, Hero Figure & Audit JSON Contradictions in `v6.5.0`
    # ==========================================================================
    p_v62 = REPO_ROOT / "results" / "scar_codec_full_biorthogonal_physics_v6_2_audit.json"
    p_v63 = REPO_ROOT / "results" / "scar_codec_v6_3_forensic_real_data_audit.json"
    p_paper = REPO_ROOT / "paper" / "paper.md"
    p_tex = REPO_ROOT / "paper_latex" / "public_data_paper" / "main.tex"
    j_v62 = json.loads(p_v62.read_text(encoding="utf-8")) if p_v62.exists() else {}
    j_v63 = json.loads(p_v63.read_text(encoding="utf-8")) if p_v63.exists() else {}
    paper_md = p_paper.read_text(encoding="utf-8") if p_paper.exists() else ""
    main_tex = p_tex.read_text(encoding="utf-8") if p_tex.exists() else ""

    rosat_pure_e8_actual_peak = float(
        j_v62.get("spatial_and_3d_fields_vs_modern_sota", {})
        .get("rosat_allsky_xray", {})
        .get("gosset_e8_pure_1bpw_no_zero_mask", {})
        .get("biorth_top32_peak_err", 0.0)
    )
    tohoku_vq4_actual_peak = float(
        j_v62.get("spatial_and_3d_fields_vs_modern_sota", {})
        .get("iris_tohoku_mw91_3axis", {})
        .get("vq4_mode", {})
        .get("biorth_top32_peak_err", 0.0)
    )
    tohoku_linf_actual_savings_pct = float(
        j_v62.get("spatial_and_3d_fields_vs_modern_sota", {})
        .get("iris_tohoku_mw91_3axis", {})
        .get("error_bounded_linf_mode", {})
        .get("biorth_byte_savings_pct", 0.0)
    )
    v63_blosc2_scar_mmap_us = float(
        j_v63.get("biorthogonal_vs_modern_2026_sota_highlights", {})
        .get("random_read_speedup_vs_blosc2_ccsds121", {})
        .get("random_64float_block_latency_us", {})
        .get("scar_c99_simd_ssd_mmap_us", 0.0)
    )

    break_09_manuscript_and_json_contradictions = {
        "rosat_17p1x_actual_peak_err_cts": rosat_pure_e8_actual_peak,
        "manuscripts_claim_stale_rosat_7p80_cts": ("7.80" in paper_md) and ("7.80" in main_tex),
        "tohoku_vq4_actual_peak_err_cts": tohoku_vq4_actual_peak,
        "tohoku_linf_actual_byte_savings_pct": tohoku_linf_actual_savings_pct,
        "main_tex_claims_stale_tohoku_56265_and_38p7pct": ("56{,}265" in main_tex) and ("-38.7\\%" in main_tex),
        "v63_json_retains_stale_4p336us_mmap_vs_blosc2": v63_blosc2_scar_mmap_us > 4.0,
        "manuscripts_claim_57_tests_vs_report_62": ("$57$" in paper_md) and ("57/57" in main_tex),
    }

    report = {
        "audit_target": f"ScarCodec v{scar_codec.__version__} & blindagem_scarcoded_v6_5_relatorio.md",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "positive_controls_v6_5": positive_controls,
        "break_01_option_b_coastal_bleed": break_01_option_b_coastal_bleed,
        "break_02_pbiorth_jammer_injection": break_02_pbiorth_jammer_injection,
        "break_03_zarr_out_discard_and_f64_collapse": break_03_zarr_out_discard_and_f64_collapse,
        "break_04_scache_ligo_ratchet_and_dc_flaws": break_04_scache_ligo_ratchet_and_dc_flaws,
        "break_05_ieee754_neg_zero_0ulp_break": break_05_ieee754_neg_zero_0ulp_break,
        "break_06_e8_missing_c99_gather_and_full": break_06_e8_missing_c99_gather_and_full,
        "break_07_scar_nd_no_container_or_mmap": break_07_scar_nd_no_container_or_mmap,
        "break_08_pytorch_twin_missing_biorthogonal": break_08_pytorch_twin_missing_biorthogonal,
        "break_09_manuscript_and_json_contradictions": break_09_manuscript_and_json_contradictions,
    }

    TELEMETRY_OUT.parent.mkdir(parents=True, exist_ok=True)
    TELEMETRY_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_scar_codec_v6_5_adversarial_audit(), indent=2))

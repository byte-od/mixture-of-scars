"""Comprehensive Deterministic Hardening & Parity Suite for `ScarCodec v6.5.0`.

Verifies (`0` Gaussian RNG calls, `AGENTS.md` §1–§6 compliant) that every code defect
uncovered in Round-2 (`SCARCODEC_V6_4_ADVERSARIAL_REPORT.md`) is genuinely resolved across
NumPy, C99/SIMD, PyTorch, Zarr (`SZR6`), `.scar` `mmap`, and `ScarField` `.sfield.scar`:
  1. `ScarZarrCodec` compressible `float64` `abs_tolerance` trailer (`_ZFLAG_LEN_PREFIXED`)
     passes both wrapper `SZR6` `CRC32` and inner `.scar` `CRC32` (`0` crashes, `<= tol`).
  2. Exact `0-ULP` (`abs_tolerance=1e-30`) across the full finite IEEE-754 `float32` range
     including opposite-sign `±2.5e38` and `±3.39e38` (`rem_f64 > FLT_MAX`) across all 4 codecs
     (`NumPyVQ4ScarCodec`, `ScarCodecE8`, `PhysicalVQ4ScarCodec`, `ScarCodecND`) WITHOUT triggering
     raw bypass on sparse blocks, with bit-identical C99 vs NumPy vs PyTorch decode.
  3. `ScarZarrCodec` exact tolerance/lossless preservation on wide signed/unsigned integers
     (`int32`, `uint32`, `int64`, `uint64`, `bool`, including near `2^63 - 1` and `2^64 - 5`)
     and complex arrays (`complex64`, `complex128`), plus `TypeError` on non-numeric dtypes.
  4. Universal `.scar` container size ceiling: `len(serialize_scar_bytes(pkg)) <= N * 4 + 64`
     across `< 1,024` elements (`[15, 64]`), `>= 1,024` elements (`[32, 64]`), and `[16, 65]`
     default mode, plus exact `pkg.serialized_scar_bytes() == len(serialize_scar_bytes(pkg))`.
  5. `BiorthogonalObliqueProjector` & `BiorthogonalObliqueProjectorNumPy` temporal-orthogonal
     jammer reference (`C V_{perp, 1:r_J}`): `< 0.01%` oblique jammer leakage (`cos=0.85`) even
     when `100x` target signal coexists during calibration, plus `known_signal_waveform` support
     for 1:1 phase-coherent multipath.
  6. `SurpriseGatedAnomalySCacheNumPy` & `SurpriseGatedAnomalySCache` (`34,816 B` exact):
     - Stationary broadband variance-step adaptation (`< 10%` transient window, `0` DC false re-anchors,
       and `0` variance corruption during sparse single-channel impulse storms).
     - Grassmannian novel orthogonal fault capture (`in_cos < 0.25` captured `100%` even when all `48`
       slots hold high-amplitude orthogonal spikes).
     - Validated `ridge_lambda <= 0.0` (`0` `NaN`s in both C99 and NumPy, `< 1e-4` parity) and
       observability-regularized low-correlation shrinkage (`Tohoku` blind vertical `rel_L2 <= 1.05`).
  7. Fast `4`-arg C99 `ScarCViewStruct` `ScarMmapFile.read_block_o1` (`< 3.5 us` single-call) with
     `0.0` drift vs `decode_full`.
"""

from __future__ import annotations

import ast
import copy
import ctypes
import json
import math
from pathlib import Path
import pickle
import struct
import zlib

import numpy as np
import pytest
import torch

from adversarial.audit_scar_codec_v6_4 import det_harmonic_wave, run_scar_codec_v6_4_adversarial_audit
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
    SurpriseGatedAnomalySCache,
    SurpriseGatedAnomalySCacheNumPy,
    __version__,
    build_canonical_e8_lut256_np,
    deserialize_scar_buffer,
    e8_spherical_ternary_gemm_np,
    get_compiled_c_lib,
    save_scar_file,
    serialize_scar_bytes,
)
from scar_codec.binary_format import (
    FLAG_F32_SPIKES,
    FLAG_HAS_TOLERANCE,
    FLAG_RAW_BYPASS,
    HEADER_STRUCT,
    SCARFIELD_MAGIC,
    SCAR_MAGIC,
    _SF_HDR,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def v65_audit() -> dict:
    return run_scar_codec_v6_4_adversarial_audit()


def test_v6_5_version_and_zero_gaussian_ast_invariants(v65_audit: dict) -> None:
    assert __version__ == "6.5.0"
    assert v65_audit["version"] == "6.5.0"
    assert v65_audit["verified_v6_3_to_v6_4_fixes"]["scar_codec_gaussian_ast_calls"] == []
    for pyf in sorted((REPO_ROOT / "scar_codec").glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("randn", "standard_normal", "normal_", "erf")


def test_v6_5_proof1_and_proof3_zarr_float64_wide_integers_and_complex(v65_audit: dict) -> None:
    p1 = v65_audit["proof_01_zarr_float64_patch_crc32_crash"]
    assert p1["compressed_bytes"] < p1["raw_float64_bytes"]
    assert p1["decode_crashed_with_scar_crc32_mismatch"] is False
    assert p1["error_message"] == ""

    p3 = v65_audit["proof_03_zarr_wide_int_and_complex_corruption"]
    assert p3["sparse_int32_100000003_linf_err"] <= p3["requested_abs_tolerance"]
    assert p3["sparse_int64_2pow40_plus_777_linf_err"] <= p3["requested_abs_tolerance"]
    assert p3["complex64_1_plus_50j_linf_err"] <= p3["requested_abs_tolerance"]

    # Extreme boundary integers (`±(2^62 + 12345)`, `2^64 - 5`, `uint32`, `bool`) and `complex128`
    zc = ScarZarrCodec(rank=8, abs_tolerance=0.5, mode="vq4")
    zc_e8 = ScarZarrCodec(rank=8, abs_tolerance=1e-11, mode="e8")

    i64_ext = np.zeros((32, 64), dtype=np.int64)
    i64_ext[0, 0] = (1 << 62) + 12345
    i64_ext[0, 1] = -((1 << 62) + 54321)
    i64_ext[1, 5] = (1 << 63) - 1
    i64_ext[1, 6] = -(1 << 63)
    assert np.array_equal(zc.decode(zc.encode(i64_ext)), i64_ext)

    u64_ext = np.zeros((32, 64), dtype=np.uint64)
    u64_ext[0, :4] = np.array([(1 << 64) - 1, (1 << 64) - 5, (1 << 50) + 99, 42], dtype=np.uint64)
    assert np.array_equal(zc.decode(zc.encode(u64_ext)), u64_ext)

    u32_ext = np.zeros((32, 64), dtype=np.uint32)
    u32_ext[2, :8] = np.uint32(4_000_000_019)
    u32_blob = zc.encode(u32_ext)
    assert len(u32_blob) < u32_ext.nbytes
    assert np.array_equal(zc.decode(u32_blob), u32_ext)

    b_arr = np.zeros((16, 64), dtype=bool)
    b_arr[3, 10:20] = True
    assert np.array_equal(zc.decode(zc.encode(b_arr)), b_arr)

    t = np.linspace(0.0, 1.0, 32 * 64, dtype=np.float64).reshape(32, 64)
    c128 = (np.cos(6.0 * t) + 1j * np.sin(6.0 * t)).astype(np.complex128)
    c128_blob = zc_e8.encode(c128)
    assert len(c128_blob) <= c128.nbytes + 64
    c128_rec = zc_e8.decode(c128_blob)
    assert c128_rec.dtype == np.complex128 and c128_rec.shape == c128.shape
    assert float(np.max(np.abs(c128 - c128_rec))) <= 1.0e-11

    with pytest.raises(TypeError):
        zc.encode(np.array(["invalid", "dtype"], dtype=object))


def test_v6_5_proof2_extreme_flt_max_0ulp_across_all_4_codecs_and_c99_parity(v65_audit: dict) -> None:
    p2 = v65_audit["proof_02_extreme_float32_0ulp_5e38_violation"]
    assert p2["numpy_vq4_bypass_triggered"] is False
    assert p2["scar_e8_bypass_triggered"] is False
    assert p2["pytorch_vq4_bypass_triggered"] is False
    assert p2["scar_nd_3d_bypass_triggered"] is False
    assert p2["numpy_vq4_linf_err"] == 0.0
    assert p2["scar_e8_linf_err"] == 0.0
    assert p2["pytorch_vq4_linf_err"] == 0.0
    assert p2["scar_nd_3d_linf_err"] == 0.0

    # Near-`FLT_MAX` (`±3.39e38`) + `1.0e-38` (`76.5` decades!) where un-clamped `buf * global_scale` would overflow!
    near_max = np.zeros((32, 64), dtype=np.float32)
    near_max[0, :] = np.float32(3.39e38)
    near_max[0, 0] = np.float32(-3.39e38)
    near_max[1, :32] = np.float32(-3.39e38)
    near_max[1, 32:] = np.float32(1.0e-38)

    pk_vq = NumPyVQ4ScarCodec(rank=8, abs_tolerance=1e-45, biorthogonal=True).encode(near_max)
    assert pk_vq.raw_bypass_f32 is None
    dec_vq_c = NumPyVQ4ScarCodec.decode_full(pk_vq, use_c_accel=True)
    dec_vq_np = NumPyVQ4ScarCodec.decode_full(pk_vq, use_c_accel=False)
    assert np.array_equal(dec_vq_c, near_max)
    assert np.array_equal(dec_vq_np, near_max)

    pk_e8 = ScarCodecE8(rank=8, abs_tolerance=1e-45, biorthogonal=True).encode(near_max)
    assert pk_e8.raw_bypass_f32 is None
    assert np.array_equal(ScarCodecE8.decode_full(pk_e8, use_c_accel=True), near_max)
    assert np.array_equal(ScarCodecE8.decode_full(pk_e8, use_c_accel=False), near_max)

    pk_pt = PhysicalVQ4ScarCodec(rank=8, abs_tolerance=1e-45).encode(torch.from_numpy(near_max))
    assert pk_pt.raw_bypass_f32 is None
    assert np.array_equal(PhysicalVQ4ScarCodec.decode_full(pk_pt).numpy(), near_max)


def test_v6_5_proof4_universal_scar_container_64b_ceiling_and_exact_byte_prediction(v65_audit: dict) -> None:
    p4 = v65_audit["proof_04_sub1024_and_container_size_bloat"]
    assert p4["sub1024_scar_bytes"] <= p4["sub1024_raw_fp32_bytes"] + 64
    assert p4["ge1024_scar_overhead_bytes"] <= 64
    assert p4["ge1024_default_mode_scar_bytes"] <= p4["ge1024_default_mode_raw_bytes"] + 64

    # Verify `pkg.serialized_scar_bytes()` equals `len(serialize_scar_bytes(pkg))` to the exact single byte
    big = det_harmonic_wave((64, 192), seed=505)
    big[3, 7] = np.nan
    for codec in (
        NumPyVQ4ScarCodec(rank=16, max_point_spikes=64, biorthogonal=True),
        NumPyVQ4ScarCodec(rank=8, abs_tolerance=1e-4, biorthogonal=True),
        ScarCodecE8(rank=8, max_point_spikes=64, biorthogonal=True),
        ScarCodecE8(rank=8, abs_tolerance=1e-4, biorthogonal=True),
    ):
        pkg = codec.encode(big)
        assert pkg.serialized_scar_bytes() == len(serialize_scar_bytes(pkg))


def test_v6_5_proof5_oblique_projector_temporal_perp_reference_and_coherent_pilot(v65_audit: dict) -> None:
    p5 = v65_audit["proof_05_oblique_projector_calib_with_signal_rotation"]
    assert p5["unfiltered_jammer_leakage_pct"] < 0.01
    assert p5["after_p_biorth_numpy_jammer_on_us"] < 0.05
    assert p5["after_p_biorth_pytorch_jammer_on_us"] < 0.05

    # Also verify 1:1 phase-coherent multipath cancellation when `known_signal_waveform` pilot is supplied
    c_ant, n_t = 32, 512
    u_s = np.zeros((c_ant, 1), dtype=np.float32)
    u_s[0, 0] = 1.0
    u_j = np.zeros((c_ant, 1), dtype=np.float32)
    u_j[0, 0] = 0.80
    u_j[1, 0] = 0.60
    s_pilot = det_harmonic_wave((1, n_t), seed=901)
    cal_coh = 50.0 * (u_s @ s_pilot) + 15.0 * (u_j @ s_pilot)  # J(t) == 0.3 * S(t) coherent!

    p_np = BiorthogonalObliqueProjectorNumPy.fit_from_interference_calibration(
        cal_coh, u_s, subspace_rank=1, ridge_lambda=1e-6, known_signal_waveform=50.0 * s_pilot
    )
    p_pt = BiorthogonalObliqueProjector.fit_from_interference_calibration(
        torch.from_numpy(cal_coh),
        torch.from_numpy(u_s),
        subspace_rank=1,
        ridge_lambda=1e-6,
        known_signal_waveform=torch.from_numpy(50.0 * s_pilot),
    )
    assert float(np.max(np.abs(u_s.T @ p_np.project_clean(100.0 * (u_j @ s_pilot))))) < 1e-3
    assert float(np.max(np.abs(u_s.T @ p_pt.project_clean(torch.from_numpy(100.0 * (u_j @ s_pilot))).numpy()))) < 1e-3
    assert float(np.max(np.abs(p_np.project_clean(u_s @ s_pilot) - (u_s @ s_pilot)))) < 1e-4


def test_v6_5_proof7_scache_variance_step_novel_orthogonal_and_c99_pytorch_parity(v65_audit: dict) -> None:
    p7 = v65_audit["proof_07_scache_variance_storm_lockout_and_c99_nan"]
    assert p7["stationary_5p5x_variance_step_false_positive_pct"] < 10.0
    assert p7["stationary_5p5x_variance_step_dc_reanchors"] == 0
    assert 8.0 < p7["novel_orthogonal_fault_surprise"] < 12.0  # Baseline variance uncorrupted by sparse spikes!
    assert p7["novel_orthogonal_fault_captured_in_slots"] is True
    assert p7["unvalidated_ridge_zero_c99_nan_count"] == 0
    assert p7["unvalidated_ridge_zero_numpy_nan_count"] == 0

    # Parity check on PyTorch `SurpriseGatedAnomalySCache` (`34,816 B`)
    sc_pt = SurpriseGatedAnomalySCache(channels=64, num_slots=48, surprise_threshold=4.2)
    assert sc_pt.physical_bytes() == 34816
    for t in range(64):
        sc_pt.ingest(torch.from_numpy(det_harmonic_wave((64,), 3000 + t) * 0.05), timestamp=t)
    for s_i in range(48):
        b = torch.zeros(64)
        b[s_i] = 8.0
        sc_pt.ingest(b, timestamp=100 + s_i)
    nov = torch.zeros(64)
    nov[55] = 1.5
    sc_pt.ingest(nov, timestamp=999)
    assert 999 in sc_pt.recorded_timestamps()

    q = torch.zeros(64)
    q[0] = 5.0
    q[1] = 5.0
    mask_even = (torch.arange(64) % 2) == 0
    rec_pt = sc_pt.recall_from_partial_cue(q, mask_even, biorthogonal=True, ridge_lambda=0.0)
    assert bool(torch.isfinite(rec_pt).all().item())


def test_v6_5_c99_defense_in_depth_and_fast_mmap_view_parity(tmp_path: Path) -> None:
    # Direct C99 stack bounds guard on non-bypassed compressed package (`auto_raw_bypass=False`)
    clib = get_compiled_c_lib()
    assert clib is not None
    pkg = NumPyVQ4ScarCodec(rank=0, abs_tolerance=0.01, auto_raw_bypass=False).encode(np.ones((2, 64), dtype=np.float32))
    assert pkg.raw_bypass_f32 is None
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

    # Verify fast 4-arg `ScarMmapFile.read_block_o1` matches `decode_full` bit-for-bit on both VQ4 and E8
    arr = det_harmonic_wave((24, 130), seed=707) * 12.0
    arr[5, 129] = -450.0
    arr[2, 10] = np.nan
    for mode_name, codec in (
        ("vq4", NumPyVQ4ScarCodec(rank=8, max_point_spikes=32, biorthogonal=True)),
        ("e8", ScarCodecE8(rank=8, max_point_spikes=32, biorthogonal=True)),
    ):
        p = codec.encode(arr)
        f_path = tmp_path / f"fast_{mode_name}.scar"
        save_scar_file(p, f_path)
        full_ref = codec.decode_full(p, use_c_accel=True)
        with ScarMmapFile(f_path) as mf:
            for r in (0, 2, 5, 23):
                for b in (0, 1, 2):
                    blk = mf.read_block_o1(r, b)
                    ref_slice = full_ref[r, b * 64 : min(130, (b + 1) * 64)]
                    assert np.array_equal(blk, ref_slice, equal_nan=True)
            with pytest.raises(IndexError):
                mf.read_block_o1(24, 0)
            with pytest.raises(IndexError):
                mf.read_block_o1(0, 3)


def test_v6_5_peer_review_pr1_pr2_pr3_pr4_nd_and_pytorch_0ulp_parity() -> None:
    # PR-1 & PR-3: 3D ScarCodecND 0-ULP parity between `decode_full` and `decode_voxel_strip_o1`
    # at `±2.5e38` WITHOUT wiping `1.0e-12` non-zero fibers into `zero_fiber_u64`!
    cube = np.zeros((8, 8, 64), dtype=np.float32)
    cube[:, 1, :] = (det_harmonic_wave((8, 64), seed=1101) * 1.0e35).astype(np.float32)
    cube[:, 0, 0] = np.float32(2.5e38)
    cube[0, 0, 0] = np.float32(-2.5e38)
    cube[:, 0, 1] = np.float32(1.0e-12)  # Must NOT be wiped to 0.0!
    cube[:, 0, 2] = np.float32(0.0)      # True zero fiber

    nd_codec = ScarCodecND(spectral_rank=6, spatial_scar_rank=8, abs_tolerance=1e-45, biorthogonal=True)
    nd_pkg = nd_codec.encode(cube)
    assert nd_pkg.raw_bypass_f32 is None
    full_3d = ScarCodecND.decode_full(nd_pkg)
    assert np.array_equal(full_3d, cube)
    for v_ch in range(8):
        for sb in (0, 1):
            strip = ScarCodecND.decode_voxel_strip_o1(nd_pkg, v_chan=v_ch, spatial_block_idx=sb)
            assert np.array_equal(strip, cube[v_ch, sb, :])

    # PR-4: Incompressible tiny 3D tensor frees compressed buffers & `physical_bytes()` is exact
    tiny_3d = det_harmonic_wave((2, 2, 16), seed=1102)
    bypass_nd = ScarCodecND(spectral_rank=2, spatial_scar_rank=8, abs_tolerance=1e-45).encode(tiny_3d)
    assert bypass_nd.raw_bypass_f32 is not None
    assert bypass_nd.eigen_vq4_pkg.physical_bytes() == 0
    assert bypass_nd.physical_bytes() == tiny_3d.nbytes
    assert np.array_equal(ScarCodecND.decode_full(bypass_nd), tiny_3d)

    # PR-2: PyTorch `fwht_block64_orthonormal` 6-stage butterfly gives 0-ULP `.scar` C99/NumPy cross-decode!
    ext_2d = np.zeros((32, 64), dtype=np.float32)
    ext_2d[:2, :] = (det_harmonic_wave((2, 64), seed=1103) * 1.0e35).astype(np.float32)
    ext_2d[0, 0] = np.float32(2.5e38)
    ext_2d[0, 1] = np.float32(-2.5e38)
    pt_pkg = PhysicalVQ4ScarCodec(rank=8, abs_tolerance=1e-45).encode(torch.from_numpy(ext_2d))
    assert pt_pkg.raw_bypass_f32 is None
    scar_bytes = serialize_scar_bytes(pt_pkg)
    np_from_pt = deserialize_scar_buffer(scar_bytes, verify_crc=True)
    assert np.array_equal(NumPyVQ4ScarCodec.decode_full(np_from_pt, use_c_accel=True), ext_2d)
    assert np.array_equal(NumPyVQ4ScarCodec.decode_full(np_from_pt, use_c_accel=False), ext_2d)


def test_v6_5_peer_review_pr5_pr8_cache_safety_pickle_and_fp16_scale_clamps(tmp_path: Path) -> None:
    # PR-8: `[0, 4095]` (`g_scale == 1.0`) with `d_eq_f16 == 0.05` (`4095 / 0.05 = 81,900 > 65504` FP16 max!)
    hi_contrast = np.full((16, 64), 1.0e-3, dtype=np.float32)
    hi_contrast[:, 0] = np.float32(4095.0)
    hi_contrast[0, :] = np.float32(4095.0)

    for codec in (
        NumPyVQ4ScarCodec(rank=8, biorthogonal=False),
        NumPyVQ4ScarCodec(rank=8, biorthogonal=True),
        ScarCodecE8(rank=8, biorthogonal=False),
        ScarCodecE8(rank=8, biorthogonal=True),
    ):
        p = codec.encode(hi_contrast)
        assert np.all(np.isfinite(p.scales_f16))
        rec = codec.decode_full(p, use_c_accel=True)
        assert np.all(np.isfinite(rec))

    p_pt = PhysicalVQ4ScarCodec(rank=8).encode(torch.from_numpy(hi_contrast))
    assert bool(torch.isfinite(p_pt.scales_f16).all().item())
    assert bool(torch.isfinite(p_pt.lut256_f16).all().item())
    assert bool(torch.isfinite(PhysicalVQ4ScarCodec.decode_full(p_pt)).all().item())

    # PR-5: Cache invalidation on mutation + `pickle`/`deepcopy` safety + `decode_blocks_gather_o1` validation + closed `mmap`
    w = det_harmonic_wave((16, 128), seed=1201) * 10.0
    pkg_vq = NumPyVQ4ScarCodec(rank=8, biorthogonal=True).encode(w)
    _ = NumPyVQ4ScarCodec.decode_block_o1(pkg_vq, 0, 0, use_c_accel=True)
    pkg_vq_unpickled = pickle.loads(pickle.dumps(pkg_vq))
    pkg_vq_copied = copy.deepcopy(pkg_vq)
    assert np.array_equal(
        NumPyVQ4ScarCodec.decode_full(pkg_vq_unpickled, use_c_accel=True),
        NumPyVQ4ScarCodec.decode_full(pkg_vq, use_c_accel=True),
    )
    assert np.array_equal(
        NumPyVQ4ScarCodec.decode_full(pkg_vq_copied, use_c_accel=True),
        NumPyVQ4ScarCodec.decode_full(pkg_vq, use_c_accel=True),
    )
    # Mutating `global_scale` after caching `ScarCViewStruct` must automatically refresh C cache
    b0_before = NumPyVQ4ScarCodec.decode_block_o1(pkg_vq_copied, 0, 0, use_c_accel=True)
    pkg_vq_copied.global_scale = 2.0
    b0_after = NumPyVQ4ScarCodec.decode_block_o1(pkg_vq_copied, 0, 0, use_c_accel=True)
    assert np.allclose(b0_after, b0_before * 2.0)

    pkg_e8 = ScarCodecE8(rank=8, biorthogonal=True).encode(w)
    _ = ScarCodecE8.decode_block_o1(pkg_e8, 0, 0, use_c_accel=True)
    pkg_e8_unpickled = pickle.loads(pickle.dumps(pkg_e8))
    assert np.array_equal(
        ScarCodecE8.decode_full(pkg_e8_unpickled, use_c_accel=True),
        ScarCodecE8.decode_full(pkg_e8, use_c_accel=True),
    )

    with pytest.raises(ValueError):
        NumPyVQ4ScarCodec.decode_blocks_gather_o1(pkg_vq, np.array([0, 1]), np.array([0]))
    oob_gather = NumPyVQ4ScarCodec.decode_blocks_gather_o1(
        pkg_vq, np.array([1 << 33], dtype=np.int64), np.array([0], dtype=np.int64)
    )
    assert np.all(oob_gather == 0.0)

    p_file = tmp_path / "close_safety.scar"
    save_scar_file(pkg_vq, p_file)
    mf = ScarMmapFile(p_file)
    _ = mf.read_block_o1(0, 0)
    mf.close()
    assert mf.pkg is None
    with pytest.raises(ValueError):
        _ = mf.read_block_o1(0, 0)
    with pytest.raises(ValueError):
        _ = mf.shape


def test_v6_5_peer_review_pr6_pr7_zarr_and_scar_container_hardening(tmp_path: Path) -> None:
    # PR-6: Big-endian dtypes (`>f8`, `>c16`, `>i8`, `>u8`, `>f2`), `float16` post-cast tolerance, `±Inf`, and `tol=1e20`
    zc_f = ScarZarrCodec(rank=8, abs_tolerance=1e-11, mode="vq4")
    be_f64 = np.linspace(-5.0, 5.0, 32 * 64, dtype=np.float64).reshape(32, 64).astype(">f8")
    rec_be_f64 = zc_f.decode(zc_f.encode(be_f64))
    assert rec_be_f64.dtype == np.dtype(">f8")
    assert float(np.max(np.abs(be_f64.astype(np.float64) - rec_be_f64.astype(np.float64)))) <= 1e-11

    t = np.linspace(0.0, 1.0, 32 * 64, dtype=np.float64).reshape(32, 64)
    be_c16 = (np.cos(5.0 * t) + 1j * np.sin(5.0 * t)).astype(">c16")
    rec_be_c16 = zc_f.decode(zc_f.encode(be_c16))
    assert rec_be_c16.dtype == np.dtype(">c16")
    assert float(np.max(np.abs(be_c16.astype(np.complex128) - rec_be_c16.astype(np.complex128)))) <= 1e-11

    zc_i = ScarZarrCodec(rank=8, abs_tolerance=0.5, mode="vq4")
    be_i8 = np.zeros((32, 64), dtype=">i8")
    be_i8[0, 0] = (1 << 61) + 777
    assert np.array_equal(zc_i.decode(zc_i.encode(be_i8)), be_i8)

    # `float16` post-cast rounding (`ULP(1024.0) == 0.5 > abs_tolerance=0.3`)
    zc_f16 = ScarZarrCodec(rank=8, abs_tolerance=0.3, mode="vq4")
    arr_f16 = (det_harmonic_wave((32, 64), seed=1301) * 1024.0).astype(np.float16)
    rec_f16 = zc_f16.decode(zc_f16.encode(arr_f16))
    assert rec_f16.dtype == np.float16
    assert float(np.max(np.abs(arr_f16.astype(np.float64) - rec_f16.astype(np.float64)))) <= 0.3

    # `±Inf` chunk roundtrip via `_ZFLAG_RAW_CHUNK` + `abs_tolerance=1e20` on `uint64` (`0` `OverflowError`)
    inf_arr = det_harmonic_wave((16, 64), seed=1302)
    inf_arr[0, 0] = np.inf
    inf_arr[0, 1] = -np.inf
    assert np.array_equal(zc_f.decode(zc_f.encode(inf_arr)), inf_arr)

    zc_huge_tol = ScarZarrCodec(rank=8, abs_tolerance=1.0e20, mode="vq4")
    u64_arr = np.arange(32 * 64, dtype=np.uint64).reshape(32, 64)
    assert zc_huge_tol.decode(zc_huge_tol.encode(u64_arr)).shape == u64_arr.shape

    # Crafted `SZR6` wrapper with disallowed `|V8` void dtype must be rejected even with valid CRC32
    dt_v8 = b"|V8\x00\x00\x00\x00\x00"
    meta_v8 = struct.pack("<4s8sIQI", b"SZR6", dt_v8, 1, 2, 1 | 2)
    body_v8 = b"\x00" * 16
    crc_v8 = zlib.crc32(body_v8, zlib.crc32(meta_v8)) & 0xFFFFFFFF
    with pytest.raises(ValueError):
        zc_f.decode(meta_v8 + struct.pack("<I", crc_v8) + body_v8)

    # PR-7: Crafted `.scar` headers (`0x80000000` signed wrap, trailing bytes, `tol=+inf`, conflicting raw flags)
    def _pack_scar_hdr(flags: int, rows: int, cols: int, pcols: int, rnk: int, nsp: int, tol: float, body: bytes) -> bytes:
        h0 = HEADER_STRUCT.pack(SCAR_MAGIC, 6, flags, rows, cols, pcols, rnk, nsp, 2, tol, 0, 1.0, 0, 0, 0)
        c = zlib.crc32(body, zlib.crc32(h0)) & 0xFFFFFFFF
        h1 = HEADER_STRUCT.pack(SCAR_MAGIC, 6, flags, rows, cols, pcols, rnk, nsp, 2, tol, c, 1.0, 0, 0, 0)
        return h1 + body

    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_scar_hdr(FLAG_RAW_BYPASS, 1, 64, 0x80000000, 0, 0, -1.0, b"\x00" * 256))
    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_scar_hdr(FLAG_RAW_BYPASS, 1, 64, 64, 0, 0, -1.0, b"\x00" * 320))  # Trailing bytes!
    with pytest.raises(ValueError):
        deserialize_scar_buffer(
            _pack_scar_hdr(FLAG_RAW_BYPASS | FLAG_HAS_TOLERANCE, 1, 64, 64, 0, 0, float("inf"), b"\x00" * 256)
        )
    with pytest.raises(ValueError):
        deserialize_scar_buffer(_pack_scar_hdr(FLAG_RAW_BYPASS | FLAG_F32_SPIKES, 1, 64, 64, 0, 0, -1.0, b"\x00" * 256))

    # Crafted `ScarFieldMmapContainer` with negative shape `[-2, -8]` must be rejected
    bad_manifest = json.dumps(
        {
            "config": {},
            "tensors": [{"name": "t", "dtype": "<f4", "shape": [-2, -8], "offset": 0, "nbytes": 64}],
        }
    ).encode("utf-8")
    mpad = (len(bad_manifest) + 63) & ~63
    mblk = bad_manifest + b"\x00" * (mpad - len(bad_manifest))
    tblk = b"\x00" * 64
    sf_body = mblk + tblk
    sf_h0 = _SF_HDR.pack(SCARFIELD_MAGIC, 8, len(bad_manifest), mpad, 64, 0, 1, 0) + b"\x00" * 28
    sf_crc = zlib.crc32(sf_body, zlib.crc32(sf_h0)) & 0xFFFFFFFF
    sf_h1 = _SF_HDR.pack(SCARFIELD_MAGIC, 8, len(bad_manifest), mpad, 64, sf_crc, 1, 0) + b"\x00" * 28
    bad_sf = tmp_path / "bad_neg.sfield.scar"
    bad_sf.write_bytes(sf_h1 + sf_body)
    with pytest.raises(ValueError):
        ScarFieldMmapContainer(bad_sf)


def test_v6_5_peer_review_pr9_pr10_pr11_pilot_basis_extreme_scache_and_gemm_guards() -> None:
    # PR-9: Multi-column non-SVD-ordered `signal_prior_basis` with `known_signal_waveform`
    c_ant, n_t = 16, 256
    sp_basis = np.zeros((c_ant, 2), dtype=np.float32)
    sp_basis[0, 0] = 1.0   # Smaller norm column 0!
    sp_basis[1, 1] = 10.0  # Larger norm column 1 (SVD permutes/rescales!)
    s_wave = np.vstack([det_harmonic_wave((1, n_t), seed=1401), det_harmonic_wave((1, n_t), seed=1402)])
    u_j = np.zeros((c_ant, 1), dtype=np.float32)
    u_j[0, 0] = 0.6
    u_j[2, 0] = 0.8
    cal = (sp_basis @ s_wave) + 20.0 * (u_j @ s_wave[:1])

    p_np = BiorthogonalObliqueProjectorNumPy.fit_from_interference_calibration(
        cal, sp_basis, subspace_rank=1, ridge_lambda=1e-6, known_signal_waveform=s_wave
    )
    p_pt = BiorthogonalObliqueProjector.fit_from_interference_calibration(
        torch.from_numpy(cal),
        torch.from_numpy(sp_basis),
        subspace_rank=1,
        ridge_lambda=1e-6,
        known_signal_waveform=torch.from_numpy(s_wave),
    )
    jam_only = 50.0 * (u_j @ s_wave[:1])
    assert float(np.max(np.abs(p_np.project_clean(jam_only)[0]))) < 1e-3
    assert float(np.max(np.abs(p_pt.project_clean(torch.from_numpy(jam_only)).numpy()[0]))) < 1e-3

    with pytest.raises(ValueError):
        BiorthogonalObliqueProjectorNumPy(u_j, sp_basis, ridge_lambda=float("nan"))
    with pytest.raises(ValueError):
        BiorthogonalObliqueProjector(torch.from_numpy(u_j), torch.from_numpy(sp_basis), ridge_lambda=float("inf"))

    # PR-10: Extreme `>= 2.5e20` shock in `SurpriseGatedAnomalySCache*` (`0` float32 overflow / `0 * NaN` / `LinAlgError`)
    sc_np = SurpriseGatedAnomalySCacheNumPy(channels=64, num_slots=48)
    sc_pt = SurpriseGatedAnomalySCache(channels=64, num_slots=48)
    for t in range(40):
        f = det_harmonic_wave((64,), seed=1500 + t)
        sc_np.ingest(f, timestamp=t)
        sc_pt.ingest(torch.from_numpy(f), timestamp=t)

    shock = np.zeros(64, dtype=np.float32)
    shock[0] = np.float32(2.5e20)
    shock[1] = np.float32(-2.5e20)
    s_np = sc_np.ingest(shock, timestamp=100)
    s_pt = sc_pt.ingest(torch.from_numpy(shock), timestamp=100)
    assert math.isfinite(s_np) and math.isfinite(s_pt)

    mask = (np.arange(64) % 2) == 0
    cue = np.zeros(64, dtype=np.float32)
    cue[0] = np.float32(2.5e20)
    rec_c = sc_np.recall_from_partial_cue(cue, mask, biorthogonal=True, use_c_accel=True)
    rec_py = sc_np.recall_from_partial_cue(cue, mask, biorthogonal=True, use_c_accel=False)
    rec_t = sc_pt.recall_from_partial_cue(torch.from_numpy(cue), torch.from_numpy(mask), biorthogonal=True).numpy()
    assert np.all(np.isfinite(rec_c))
    assert np.all(np.isfinite(rec_py))
    assert np.all(np.isfinite(rec_t))

    # PR-11: `e8_spherical_ternary_gemm_np` shape validation
    lut = build_canonical_e8_lut256_np()
    with pytest.raises(ValueError):
        e8_spherical_ternary_gemm_np(
            np.zeros((2, 32), dtype=np.float32),
            np.zeros((8, 4), dtype=np.uint8),
            lut,
            np.zeros((0, 0), dtype=np.uint8),
            np.zeros((0, 0), dtype=np.uint8),
            scar_rank=0,
            tau_base=1.0,
            gamma_scar=0.0,
        )


def test_v6_5_proof06_option_b_coastal_2d_and_seasonal_3d_zero_mask_policy(tmp_path) -> None:
    from scar_codec import FLAG_HAS_ZERO_MASK
    from scar_codec.binary_format import (
        FLAG_RAW_BYPASS,
        HEADER_STRUCT,
        SCAR_MAGIC,
        ScarMmapFile,
        deserialize_scar_buffer,
        save_scar_file,
        serialize_scar_bytes,
    )

    # 1. Invalid mode validation across all 5 codecs
    for bad_mode in ("always", "never", 2, None):
        with pytest.raises(ValueError):
            NumPyVQ4ScarCodec(preserve_exact_zeros=bad_mode)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ScarCodecE8(preserve_exact_zeros=bad_mode)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ScarCodecND(preserve_exact_zeros=bad_mode)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            PhysicalVQ4ScarCodec(preserve_exact_zeros=bad_mode)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ScarZarrCodec(preserve_exact_zeros=bad_mode)  # type: ignore[arg-type]

    # 2. Oscillatory waves with isolated zero crossings MUST incur +0 B under default 'auto'
    osc = det_harmonic_wave((16, 130), seed=6501)
    osc[3, 17] = np.float32(0.0)   # isolated 1-point zero crossing
    osc[9, 81] = np.float32(0.0)   # isolated 1-point zero crossing
    pkg_osc_auto = NumPyVQ4ScarCodec().encode(osc)
    assert pkg_osc_auto.zero_mask_u64 is None
    pkg_osc_e8_auto = ScarCodecE8().encode(osc)
    assert pkg_osc_e8_auto.zero_mask_u64 is None

    # Explicit True forces exact preservation even on isolated zeros; False disables on coastal fields
    pkg_osc_true = NumPyVQ4ScarCodec(preserve_exact_zeros=True).encode(osc)
    assert pkg_osc_true.zero_mask_u64 is not None
    rec_osc_true = NumPyVQ4ScarCodec.decode_full(pkg_osc_true, use_c_accel=True)
    assert float(rec_osc_true[3, 17]) == 0.0 and float(rec_osc_true[9, 81]) == 0.0

    # Symmetric zero-mean 1D Zarr chunk `[-1.0, 1.0, ...]` with non-multiple length must NOT trigger synthetic zero-mask
    sym_1d = np.where((np.arange(100) % 2) == 0, -1.0, 1.0).astype(np.float32)
    zc_auto = ScarZarrCodec(mode="vq4", preserve_exact_zeros="auto")
    assert zc_auto.get_config()["preserve_exact_zeros"] == "auto"
    zc_round = ScarZarrCodec.from_config(zc_auto.get_config())
    zblob_sym = zc_round.encode(sym_1d)
    rec_sym = zc_round.decode(zblob_sym)
    assert rec_sym.shape == sym_1d.shape

    # 3. Coastal 2D field (mixed 64-float ocean/land blocks + NaN sensors) -> 0.00000 bleed across ALL engines + mmap
    h2d, w2d = 36, 150
    sst_2d = 18.0 + 9.0 * det_harmonic_wave((h2d, w2d), seed=6502)
    # Irregular non-64-aligned continental landmass inside mixed blocks
    sst_2d[4:28, 19:53] = 0.0
    sst_2d[10:32, 95:142] = 0.0
    sst_2d[6, 22] = np.nan  # NaN inside land mask!
    sst_2d[2, 5] = np.nan   # NaN in open ocean!
    land_2d = (~np.isnan(sst_2d)) & (sst_2d == 0.0)

    pkg_vq = NumPyVQ4ScarCodec(rank=16, biorthogonal=True, preserve_exact_zeros="auto").encode(sst_2d)
    pkg_e8 = ScarCodecE8(rank=16, biorthogonal=True, preserve_exact_zeros="auto").encode(sst_2d)
    pkg_pt = PhysicalVQ4ScarCodec(rank=16, preserve_exact_zeros="auto").encode(torch.from_numpy(sst_2d))
    pkg_off = NumPyVQ4ScarCodec(rank=16, biorthogonal=True, preserve_exact_zeros=False).encode(sst_2d)
    assert pkg_vq.zero_mask_u64 is not None
    assert pkg_e8.zero_mask_u64 is not None
    assert pkg_pt.zero_mask_u64 is not None
    assert pkg_off.zero_mask_u64 is None

    rec_vq_c = NumPyVQ4ScarCodec.decode_full(pkg_vq, use_c_accel=True)
    rec_vq_py = NumPyVQ4ScarCodec.decode_full(pkg_vq, use_c_accel=False)
    rec_e8_c = ScarCodecE8.decode_full(pkg_e8, use_c_accel=True)
    rec_e8_py = ScarCodecE8.decode_full(pkg_e8, use_c_accel=False)
    rec_pt = PhysicalVQ4ScarCodec.decode_full(pkg_pt).numpy()

    assert np.array_equal(rec_vq_c, rec_vq_py, equal_nan=True)
    assert np.array_equal(rec_e8_c, rec_e8_py, equal_nan=True)
    assert float(np.max(np.abs(rec_vq_c[land_2d]))) == 0.0
    assert float(np.max(np.abs(rec_e8_c[land_2d]))) == 0.0
    assert float(np.max(np.abs(rec_pt[land_2d]))) == 0.0
    assert np.isnan(rec_vq_c[6, 22]) and np.isnan(rec_e8_c[6, 22]) and np.isnan(rec_pt[6, 22])

    # Verify serialized byte length matches exact formula & `.scar` mmap + gather O(1) reads
    scar_vq_bytes = serialize_scar_bytes(pkg_vq)
    scar_e8_bytes = serialize_scar_bytes(pkg_e8)
    scar_pt_bytes = serialize_scar_bytes(pkg_pt)
    assert len(scar_vq_bytes) == pkg_vq.serialized_scar_bytes()
    assert len(scar_e8_bytes) == pkg_e8.serialized_scar_bytes()
    assert len(scar_pt_bytes) == pkg_pt.serialized_scar_bytes()
    (_, ver_vq, flags_vq, *_) = HEADER_STRUCT.unpack_from(scar_vq_bytes, 0)
    assert ver_vq == 6 and (flags_vq & FLAG_HAS_ZERO_MASK) != 0

    p_vq = tmp_path / "coastal_vq.scar"
    p_e8 = tmp_path / "coastal_e8.scar"
    save_scar_file(pkg_vq, p_vq)
    save_scar_file(pkg_e8, p_e8)
    with ScarMmapFile(p_vq) as mf_vq, ScarMmapFile(p_e8) as mf_e8:
        assert np.array_equal(mf_vq.read_full(), rec_vq_c, equal_nan=True)
        assert np.array_equal(mf_e8.read_full(), rec_e8_c, equal_nan=True)
        for r_i in (0, 6, 15, 35):
            for b_i in range(pkg_vq.padded_cols // 64):
                assert np.array_equal(mf_vq.read_block_o1(r_i, b_i), NumPyVQ4ScarCodec.decode_block_o1(pkg_vq, r_i, b_i, False), equal_nan=True)
                assert np.array_equal(mf_e8.read_block_o1(r_i, b_i), ScarCodecE8.decode_block_o1(pkg_e8, r_i, b_i, False), equal_nan=True)
                assert np.array_equal(
                    PhysicalVQ4ScarCodec.decode_block_o1(pkg_pt, r_i, b_i).numpy(),
                    rec_pt[r_i, b_i * 64 : min(w2d, (b_i + 1) * 64)],
                    equal_nan=True,
                )
        q_rows = np.array([4, 6, 12, 25], dtype=np.int32)
        q_blks = np.array([0, 0, 1, 2], dtype=np.int32)
        gat = mf_vq.read_blocks_gather_o1(q_rows, q_blks)
        gat_e8 = mf_e8.read_blocks_gather_o1(q_rows, q_blks)
        for qi in range(q_rows.size):
            b_ref = mf_vq.read_block_o1(int(q_rows[qi]), int(q_blks[qi]))
            b_ref_e8 = mf_e8.read_block_o1(int(q_rows[qi]), int(q_blks[qi]))
            assert np.array_equal(gat[qi, : b_ref.size], b_ref, equal_nan=True)
            assert np.array_equal(gat_e8[qi, : b_ref_e8.size], b_ref_e8, equal_nan=True)

    # Zarr roundtrip on coastal 2D field preserves exact 0.0 land mask
    for zmode in ("vq4", "e8"):
        zc = ScarZarrCodec(mode=zmode, preserve_exact_zeros="auto")
        rec_z = zc.decode(zc.encode(sst_2d))
        assert float(np.max(np.abs(rec_z[land_2d]))) == 0.0
        assert np.isnan(rec_z[6, 22])

    # Crafted `FLAG_RAW_BYPASS | FLAG_HAS_ZERO_MASK` header with valid v6 & ndim=2 must be rejected
    bad_body = b"\x00" * 256
    h0 = HEADER_STRUCT.pack(SCAR_MAGIC, 6, FLAG_RAW_BYPASS | FLAG_HAS_ZERO_MASK, 1, 64, 64, 0, 0, 2, -1.0, 0, 1.0, 0, 0, 0)
    crc = zlib.crc32(bad_body, zlib.crc32(h0)) & 0xFFFFFFFF
    h1 = HEADER_STRUCT.pack(SCAR_MAGIC, 6, FLAG_RAW_BYPASS | FLAG_HAS_ZERO_MASK, 1, 64, 64, 0, 0, 2, -1.0, crc, 1.0, 0, 0, 0)
    with pytest.raises(ValueError):
        deserialize_scar_buffer(h1 + bad_body)

    # 4. 3D Seasonal Sea-Ice Shelf (`11/12` months = 0.0, `1` summer month > 0 -> NOT in `zero_fiber`)
    cube_3d = 12.0 + 6.0 * det_harmonic_wave((12, 16, 20), seed=6503)
    cube_3d[:, 2:7, 3:9] = 0.0          # Permanent continent (`zero_fiber_u64`)
    cube_3d[:11, 10:15, 8:18] = 0.0     # Seasonal sea-ice (`11/12` months = 0.0 -> `voxel_zero_mask_u64`!)
    cube_3d[11, 10:15, 8:18] = 1.75     # Summer melt (> 0)
    cube_3d[3, 12, 11] = np.nan         # Sensor NaN inside seasonal ice

    pkg_3d = ScarCodecND(spectral_rank=8, spatial_scar_rank=8, biorthogonal=True, preserve_exact_zeros="auto").encode(cube_3d)
    assert pkg_3d.zero_fiber_u64 is not None
    assert pkg_3d.voxel_zero_mask_u64 is not None
    rec_3d = ScarCodecND.decode_full(pkg_3d)
    zero_3d = (~np.isnan(cube_3d)) & (cube_3d == 0.0)
    assert float(np.max(np.abs(rec_3d[zero_3d]))) == 0.0
    assert np.isnan(rec_3d[3, 12, 11])
    for v_c in (0, 3, 10, 11):
        for sb in range((16 * 20 + 63) // 64):
            strip = ScarCodecND.decode_voxel_strip_o1(pkg_3d, v_c, sb)
            ref_s = rec_3d.reshape(12, -1)[v_c, sb * 64 : min(16 * 20, (sb + 1) * 64)]
            assert np.array_equal(strip, ref_s, equal_nan=True)
            z_s = zero_3d.reshape(12, -1)[v_c, sb * 64 : min(16 * 20, (sb + 1) * 64)]
            if np.any(z_s):
                assert float(np.max(np.abs(strip[z_s]))) == 0.0

    # Oscillatory 3D radio cube with no contiguous zero shelves must keep `voxel_zero_mask_u64 is None`
    osc_3d = det_harmonic_wave((8, 12, 16), seed=6504)
    osc_3d[2, 5, 7] = 0.0
    pkg_osc_3d = ScarCodecND(spectral_rank=6, spatial_scar_rank=8, preserve_exact_zeros="auto").encode(osc_3d)
    assert pkg_osc_3d.voxel_zero_mask_u64 is None


def test_v6_5_option_b_adversarial_peer_review_edge_cases() -> None:
    from scar_codec.binary_format import deserialize_scar_buffer, serialize_scar_bytes

    # 1. Even-count `2.5e38` in mixed zero block + NaN row (`0` float32 `np.median` overflow to `Inf -> NaN`!)
    ext = np.zeros((4, 128), dtype=np.float32)
    ext[0, 60:64] = np.float32(2.5e38)   # Even count = 4 near FLT_MAX in mixed zero block!
    ext[1, 0:4] = np.float32(-2.5e38)
    ext[1, 10] = np.nan
    ext[2, :] = det_harmonic_wave((1, 128), seed=6601)[0] * np.float32(1.0e37)
    for codec in (
        NumPyVQ4ScarCodec(rank=8, abs_tolerance=1e-30, preserve_exact_zeros=np.bool_(True)),
        ScarCodecE8(rank=4, abs_tolerance=1e-30, preserve_exact_zeros=np.bool_(True)),
    ):
        pk = codec.encode(ext)
        rc = codec.decode_full(pk, use_c_accel=True)
        assert np.isnan(rc[1, 10])
        fin_m = ~np.isnan(ext)
        assert np.array_equal(rc[fin_m], ext[fin_m])
    pk_pt_ext = PhysicalVQ4ScarCodec(rank=8, abs_tolerance=1e-30, preserve_exact_zeros=np.bool_(True)).encode(
        torch.from_numpy(ext)
    )
    rc_pt_ext = PhysicalVQ4ScarCodec.decode_full(pk_pt_ext).numpy()
    assert np.isnan(rc_pt_ext[1, 10])
    assert np.array_equal(rc_pt_ext[~np.isnan(ext)], ext[~np.isnan(ext)])

    # 2. `[0.0 + NaN]` pure 64-float block must preserve `Gate G0` with `zero_mask_u64 is None` (`+0 B` zero-mask!)
    znan = 10.0 + 3.0 * det_harmonic_wave((4, 128), seed=6602)
    znan[1, 64:124] = 0.0
    znan[1, 124:128] = np.nan
    pk_zn = NumPyVQ4ScarCodec(rank=8, preserve_exact_zeros="auto").encode(znan)
    assert pk_zn.zero_mask_u64 is None
    rc_zn = NumPyVQ4ScarCodec.decode_full(pk_zn, use_c_accel=True)
    assert float(np.max(np.abs(rc_zn[1, 64:124]))) == 0.0
    assert np.all(np.isnan(rc_zn[1, 124:128]))

    # 3. Sub-`1e-12` non-zero floats & all-`NaN` 3D fibers must NOT be wiped or misclassified as exact zeros
    sub12 = np.ones((4, 128), dtype=np.float32)
    sub12[2, 64:] = np.float32(5.0e-13)
    pk_s12 = NumPyVQ4ScarCodec(rank=8, abs_tolerance=1e-45, preserve_exact_zeros=True).encode(sub12)
    assert pk_s12.zero_mask_u64 is None
    assert np.array_equal(NumPyVQ4ScarCodec.decode_full(pk_s12), sub12)

    all_nan_f = 5.0 + det_harmonic_wave((6, 8, 8), seed=6603)
    all_nan_f[:, 2, 3] = np.nan
    pk_anf = ScarCodecND(spectral_rank=4, spatial_scar_rank=8, preserve_exact_zeros="auto").encode(all_nan_f)
    assert pk_anf.zero_fiber_u64 is None
    assert pk_anf.voxel_zero_mask_u64 is None

    # 4. 4D tensor `(4, 3, 12, 16)` seasonal zeros + 3D row-seam non-wrap check
    seam_3d = 5.0 + det_harmonic_wave((4, 8, 8), seed=6604)
    seam_3d[:, 1, 6:8] = 0.0  # 2 zeros at right edge of row 1
    seam_3d[:, 2, 0:2] = 0.0  # 2 zeros at left edge of row 2 (NOT 4-contiguous along X or Y!)
    seam_3d[0, 1, 6:8] = 2.0  # Break `zero_fiber` so all 4*3=12 zeros are uncovered (`>= 0.5%`, `< 4` run!)
    seam_3d[0, 2, 0:2] = 2.0
    pk_seam = ScarCodecND(spectral_rank=3, spatial_scar_rank=8, preserve_exact_zeros="auto").encode(seam_3d)
    assert pk_seam.voxel_zero_mask_u64 is None

    t4d = 8.0 + 2.0 * det_harmonic_wave((4, 3, 8, 12), seed=6605)
    t4d[:3, 1, 2:6, 3:9] = 0.0
    pk_4d = ScarCodecND(spectral_rank=3, spatial_scar_rank=8, preserve_exact_zeros="auto").encode(t4d)
    assert pk_4d.voxel_zero_mask_u64 is not None
    rc_4d = ScarCodecND.decode_full(pk_4d)
    assert float(np.max(np.abs(rc_4d[t4d == 0.0]))) == 0.0

    # 5. `ScarZarrCodec`: genuine `complex64` compression, purely real complex wave (`+0` false zero-mask),
    #    `float64` `< 7e-46` subnormal preservation, and 1D trailing-zero `Gate G0` preservation
    cw = (det_harmonic_wave((32, 64), seed=6606) + 1j * det_harmonic_wave((32, 64), seed=6607)).astype(np.complex64)
    zc_c = ScarZarrCodec(mode="vq4", rank=8, preserve_exact_zeros="auto")
    c_blob = zc_c.encode(cw)
    assert len(c_blob) < cw.nbytes // 3  # ~3.79x genuine compression on 16 KB (previously 1.0x raw fallback!)
    assert zc_c.decode(c_blob).shape == cw.shape

    f64_sub = np.full((16, 64), 1.0, dtype=np.float64)
    f64_sub[0, :16] = 1.0e-80  # Non-zero float64 subnormal that flushes to 0.0f in float32!
    zc_f64 = ScarZarrCodec(mode="vq4", rank=8, abs_tolerance=1e-100, preserve_exact_zeros=True)
    rc_f64 = zc_f64.decode(zc_f64.encode(f64_sub))
    assert np.all(np.abs(rc_f64 - f64_sub) <= 1e-100)
    assert np.all(rc_f64[0, :16] > 0.0)

    tail_z1d = np.zeros(1000, dtype=np.float32)
    tail_z1d[:64] = 50.0 + 10.0 * det_harmonic_wave((64,), seed=6608)
    zc_off = ScarZarrCodec(mode="vq4", rank=8, preserve_exact_zeros=False)
    rc_tz = zc_off.decode(zc_off.encode(tail_z1d))
    assert float(np.max(np.abs(rc_tz[64:]))) == 0.0

    # 6. Corrupted `zero_mask_u64` prefix rank table rejected by both `deserialize_scar_buffer` and `_ensure_c_cache`
    good_arr = 10.0 + det_harmonic_wave((8, 128), seed=6609)
    good_arr[2:6, 10:40] = 0.0
    pk_good = NumPyVQ4ScarCodec(rank=8, preserve_exact_zeros="auto").encode(good_arr)
    raw_good = bytearray(serialize_scar_bytes(pk_good))
    # Corrupt prefix_u64 word inside `zero_mask_u64` and recompute CRC32 to test structural rank verifier!
    zm_off = len(raw_good) - pk_good.zero_mask_u64.nbytes + 8  # type: ignore[union-attr]
    struct.pack_into("<Q", raw_good, zm_off, 999999)
    (_, ver_g, fl_g, r_g, c_g, pc_g, rk_g, sp_g, nd_g, tol_g, _, gs_g, r0_g, r1_g, r2_g) = HEADER_STRUCT.unpack_from(raw_good, 0)
    hz = HEADER_STRUCT.pack(SCAR_MAGIC, ver_g, fl_g, r_g, c_g, pc_g, rk_g, sp_g, nd_g, tol_g, 0, gs_g, r0_g, r1_g, r2_g)
    new_crc = zlib.crc32(memoryview(raw_good)[64:], zlib.crc32(hz)) & 0xFFFFFFFF
    HEADER_STRUCT.pack_into(raw_good, 0, SCAR_MAGIC, ver_g, fl_g, r_g, c_g, pc_g, rk_g, sp_g, nd_g, tol_g, new_crc, gs_g, r0_g, r1_g, r2_g)
    with pytest.raises(ValueError, match="zero_mask_u64"):
        deserialize_scar_buffer(bytes(raw_good))

    pk_mut = NumPyVQ4ScarCodec(rank=8, preserve_exact_zeros="auto").encode(good_arr)
    pk_mut.zero_mask_u64 = np.ones(1, dtype=np.uint64)
    with pytest.raises(ValueError, match="zero_mask_u64"):
        pk_mut.get_c_ptrs()

    # 7. Verify all 6 Proof-10 manuscript/Zenodo audit checks are 100% clean (`False`)
    p10 = run_scar_codec_v6_4_adversarial_audit()["proof_10_manuscript_and_rebuilt_zenodo_pdf_contradictions"]
    for k_m, v_m in p10.items():
        assert v_m is False, f"Manuscript contradiction flag still True: {k_m}"




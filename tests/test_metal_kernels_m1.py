"""Milestone M1 (`MSL_Core_E8_Cayley`) Verification Suite (`G1..G6`).

Verifies:
  - G1: FTZ subnormal-safe Sterbenz-Dekker `2^E` norms/pullbacks/retractions/ternary
        across `1e-40..1e35`, `±FLT_MAX`, `±0.0`, and `NaN`/`Inf` contracts.
  - G2: Small-matrix linalg (`msl_qr_orthonormal_cols`, `msl_qr_factorize`,
        `msl_jacobi_eigh_sym`, `msl_one_sided_jacobi_svd_k64`, `msl_skew_cayley_inv`,
        `msl_halley_spd_inv`, `msl_block_unit_tril_inv`) + `scar_codec/core.py` wiring.
  - G3: `msl_conway_sloane_e8_pack_u8` & `msl_conway_sloane_e8_encode` vs `c_kernels.c`
        across all 256 LUT roots, tie-breaking, and `±0.0` / `H_8` / `NaN`.
  - G4: Fused `msl_e8_fwht64_ternary_vernier_fwd` & `bwd_x` (all `O, N, r, vernier_bits, fast_r`,
        zero `[O, I]` FP32 DRAM alloc, `<y, gy> == <x, gx>` adjoint),
        `cayley_woodbury_step_with_gate_deriv` FD verification (including `gate=0.0` & `x_dot`),
        and P2 helpers (`msl_tsallis15_cap`, `msl_f2_causal_boundaries`, `msl_f2_causal_coalesce`).
  - G5: `.sfield.scar` `0.000000` export shock & `ScarFieldMmapContainer` `mmap` reload on `mps:0`.
  - G6: Runtime `WATCH_OPS == []`, `driver_allocated_memory() <= 3.5 GiB`, and AST purity across all 5 M1 files.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import tempfile
import warnings

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from scar_codec import (
    ScarFieldMmapContainer,
    build_canonical_e8_lut256_np,
    get_compiled_c_lib,
)
from scar_codec.binary_format import save_scarfield_v7_container
from scar_field.engine import ScarFieldConfig, ScarFieldEngine
from scar_codec.core import (
    _ldexp_no_ftz_mps,
    _mps_col_norm_chol_qr3_safe,
    _mps_safe_qr,
    _mps_safe_svd_jacobi,
    _mps_shifted_chol_qr3,
)
from scar_field import metal_kernels as mk
from scar_field.byte_shock_simplex import (
    causal_coalesce_wave_pool,
    compute_causal_pulse_boundaries,
)
from scar_field.cayley_geodesic import (
    _c1_spherical_cap_gates_2e_2d,
    _fast_skew_cayley_inv_cuda,
    _halley_spd_inv_direct,
    _squash_uv_norm_2e_impl,
    _unit_rows_bwd_2e,
    _unit_rows_with_2e_cache,
    _unit_rows_with_norm,
    cayley_woodbury_step,
    cayley_woodbury_step_with_gate_deriv,
)
from scar_field.e8_lattice import (
    E8SphericalLinear,
    PackedE8TernaryMatrix,
    _pow2_exp_f32,
    _pow2_row_scales_2e,
    _riemannian_sphere_tangent_pullback_2e,
    _scale_by_pow2_2step,
    _scale_by_pow2_3step,
    _scale_global_2e,
    _scale_rows_2e,
    _unscale_2e_pair,
    build_canonical_e8_lut256,
    fwht64_rademacher,
    pack_ternary_2bit,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    rademacher_signs_det,
    rational_c1_ternary_riemannian_pullback,
    riemannian_exp_retract_2d,
)
from scar_field.triton_kernels import tsallis15_spherical_cap_probs_fast
from tests.e2e_r1_r5.conftest import (
    REPO_ROOT,
    assert_driver_memory_bounded,
    profile_watch_ops_dispatch,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_layers,
    scan_hot_paths_for_float64,
    scan_hot_paths_for_syncs,
)
from tests.test_m_scarfield_mps import _MPSWatchMode, _assert_no_mps_fallback_warnings


pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Apple Metal MPS device required for M1 MSL tests",
)


def _det_harmonic(shape: tuple[int, ...], seed: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    idx = torch.arange(n, dtype=torch.float32, device=device)
    vals = torch.cos(0.37 * idx + float(seed) * 0.13) + 0.5 * torch.sin(0.61 * idx - float(seed) * 0.07)
    return vals.reshape(shape).to(dtype)


class _LargeFP32AllocTracker(TorchDispatchMode):
    """Detects any DRAM allocation >= `min_elems` float32 elements (catching `[O, I]` unpack)."""

    def __init__(self, min_elems: int) -> None:
        super().__init__()
        self.min_elems = int(min_elems)
        self.large_fp32_allocs: list[tuple[str, tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        res = func(*args, **kwargs or {})
        if isinstance(res, torch.Tensor) and res.device.type == "mps":
            if res.dtype == torch.float32 and res.numel() >= self.min_elems:
                self.large_fp32_allocs.append((str(func), tuple(res.shape)))
        return res


# ---------------------------------------------------------------------------
# G1: FTZ Subnormal-Safe 2^E & NaN/Inf Contracts
# ---------------------------------------------------------------------------

def test_g1_ftz_2e_unit_rows_pullback_retract_extremes_and_nan_contract() -> None:
    dev = torch.device("mps:0")
    flt_max = float(np.finfo(np.float32).max)

    # 1. Subnormal preservation across 1e-40 .. ±FLT_MAX
    for scale in (1e-40, 1e-38, 1e-30, 1.0, 1e20, 1e35, flt_max * 0.5):
        x_cpu = _det_harmonic((8, 64), seed=11, device=torch.device("cpu")) * scale
        x_mps = x_cpu.to(dev)
        u_mps, n_mps = mk.msl_unit_rows_2e(x_mps)
        u_cpu, n_cpu = mk.msl_unit_rows_2e(x_cpu)
        assert torch.isfinite(u_mps).all() and torch.isfinite(n_mps).all(), f"Non-finite at scale={scale}"
        assert (u_mps.cpu() - u_cpu).abs().max().item() < 1e-5
        rel_n = ((n_mps.cpu() - n_cpu).abs() / n_cpu.clamp(min=1e-44)).max().item()
        assert rel_n < 1e-5

        # Exact subnormal single-coord preservation
        if scale == 1e-40:
            xs = torch.zeros((2, 64), dtype=torch.float32, device=dev)
            xs[0, 0] = 1e-40
            xs[1, 0] = -1e-40
            us, ns = mk.msl_unit_rows_2e(xs)
            assert abs(float(us[0, 0].item()) - 1.0) < 1e-6
            assert abs(float(us[1, 0].item()) + 1.0) < 1e-6
            assert float(ns[0, 0].item()) > 0.0

    # 2. ±0.0 row handling
    xz = torch.zeros((2, 64), dtype=torch.float32, device=dev)
    xz[1, :] = -0.0
    uz, nz = _unit_rows_with_norm(xz, eps=1e-8)
    assert torch.isfinite(uz).all() and float(uz.abs().max().item()) == 0.0
    assert torch.allclose(nz.cpu(), torch.full((2, 1), 1e-8))

    # 3. NaN/Inf contracts: project_rows_to_unit_sphere & rational_c1 preserve NaN;
    #    _unit_rows_with_2e_cache sanitizes to finite 4-tuple.
    clean = project_rows_to_unit_sphere(_det_harmonic((1, 64), seed=233, device=dev))
    w_mix = clean.repeat(4, 1)
    w_mix[1, 0] = float("nan")
    w_mix[2, 0] = float("inf")
    w_mix[3, 0] = float("-inf")
    out_sp = project_rows_to_unit_sphere(w_mix)
    assert torch.equal(out_sp[:1].cpu(), project_rows_to_unit_sphere(clean).cpu())
    assert torch.isfinite(out_sp[0]).all()
    assert torch.isnan(out_sp[1:]).any(dim=-1).all()

    gq = _det_harmonic((4, 64), seed=234, device=dev)
    out_pb = rational_c1_ternary_riemannian_pullback(gq, w_mix)
    assert torch.isfinite(out_pb[0]).all()
    assert torch.isnan(out_pb[1:]).any(dim=-1).all()

    u_c, cache_c = _unit_rows_with_2e_cache(w_mix)
    assert len(cache_c) == 4
    assert torch.isfinite(u_c).all() and all(torch.isfinite(c).all() for c in cache_c)

    # 4. Tangent pullback, unit_rows_bwd_2e, exp_retract, squash_uv, c1_cap parity & extremes
    w0 = _det_harmonic((6, 64), seed=31, device=dev) * 1e20
    delta = _det_harmonic((6, 64), seed=32, device=dev) * 1e-20
    ret_m = riemannian_exp_retract_2d(w0, delta)
    ret_c = riemannian_exp_retract_2d(w0.cpu(), delta.cpu())
    assert torch.isfinite(ret_m).all()
    assert (ret_m.cpu() - ret_c).abs().max().item() < 1e-5
    assert (ret_m.norm(dim=-1) - 1.0).abs().max().item() < 1e-5

    g_u = _det_harmonic((6, 64), seed=33, device=dev) * 1e-39
    pb_m = _riemannian_sphere_tangent_pullback_2e(g_u, w0)
    pb_c = _riemannian_sphere_tangent_pullback_2e(g_u.cpu(), w0.cpu())
    assert torch.isfinite(pb_m).all()
    assert (pb_m.cpu() - pb_c).abs().max().item() <= 1e-5

    u_k, cache_k = _unit_rows_with_2e_cache(_det_harmonic((6, 64), seed=34, device=dev) * 1e-25)
    bwd_m = _unit_rows_bwd_2e(_det_harmonic((6, 64), seed=35, device=dev) * 1e15, u_k, cache_k)
    assert torch.isfinite(bwd_m).all()

    uv = _det_harmonic((4, 2, 64, 4), seed=36, device=dev) * 1e20
    uv_b_m, inv_m = _squash_uv_norm_2e_impl(uv)
    uv_b_c, inv_c = _squash_uv_norm_2e_impl(uv.cpu())
    assert torch.isfinite(uv_b_m).all() and torch.isfinite(inv_m).all()
    assert (uv_b_m.cpu() - uv_b_c).abs().max().item() < 1e-5

    hc = _det_harmonic((8, 64), seed=37, device=dev) * 1e20
    poles = project_rows_to_unit_sphere(_det_harmonic((12, 64), seed=38, device=dev))
    kappa = torch.full((12,), 0.15, dtype=torch.float32, device=dev)
    res_m = _c1_spherical_cap_gates_2e_2d(hc, poles, kappa)
    res_c = _c1_spherical_cap_gates_2e_2d(hc.cpu(), poles.cpu(), kappa.cpu())
    assert len(res_m) == 10
    assert (res_m[0].cpu() - res_c[0]).abs().max().item() < 1e-5

    # 5. _ldexp_no_ftz_mps subnormal preservation
    sub_in = torch.full((16,), 1.0, dtype=torch.float32, device=dev)
    exp_sub = torch.full((16,), -135, dtype=torch.int32, device=dev)
    ld_m = _ldexp_no_ftz_mps(sub_in, exp_sub)
    assert float(ld_m[0].item()) > 0.0
    assert abs(float(ld_m[0].item()) - (2.0 ** -135)) < 1e-44


# ---------------------------------------------------------------------------
# G2: Small-Matrix Linalg (QR, Jacobi Eigh/SVD, Cayley 16x16, Halley 64x64, Tril 32/64)
# ---------------------------------------------------------------------------

def test_g2_small_matrix_linalg_and_codec_wiring() -> None:
    dev = torch.device("mps:0")

    # 1. QR orthonormal cols (including rank-deficient / zero columns + batched)
    mat = _det_harmonic((3, 96, 24), seed=41, device=dev)
    mat[1, :, 3] = 0.0
    mat[1, :, 7] = mat[1, :, 2] * 3.0
    mat[2, :, :] = mat[2, :, :] * 1e-35
    q, r = _mps_safe_qr(mat, mode="reduced")
    qtq = torch.matmul(q.transpose(-2, -1), q)
    assert (qtq - torch.eye(24, device=dev)).abs().max().item() < 2e-5
    assert (torch.matmul(q, r) - mat).abs().max().item() < 2e-5

    # Shifted chol QR3 & col-norm chol QR3 safe
    z = _det_harmonic((128, 16), seed=42, device=dev)
    z[:, 4] = 0.0
    fb = project_rows_to_unit_sphere(_det_harmonic((16, 128), seed=43, device=dev)).T
    q_s = _mps_shifted_chol_qr3(z, torch.eye(16, device=dev))
    assert (q_s.T @ q_s - torch.eye(16, device=dev)).abs().max().item() < 1e-5
    q_c = _mps_col_norm_chol_qr3_safe(z, torch.eye(16, device=dev), fb)
    assert (q_c.T @ q_c - torch.eye(16, device=dev)).abs().max().item() < 1e-5

    # 2. Jacobi Eigh (odd k=37 & k=64, batched)
    for k in (17, 37, 64):
        a = _det_harmonic((2, k, k), seed=50 + k, device=dev)
        g = torch.matmul(a, a.transpose(-2, -1))
        ev, evec = mk.msl_jacobi_eigh_sym(g)
        ev_ref, _ = torch.linalg.eigh(g.cpu())
        ev_ref = ev_ref.flip(-1)
        assert (ev.cpu() - ev_ref).abs().max().item() < 1e-4 + 1e-5 * float(ev_ref.abs().max().item())
        assert (torch.matmul(evec.transpose(-2, -1), evec) - torch.eye(k, device=dev)).abs().max().item() < 2e-4

    # 3. _mps_safe_svd_jacobi (uses msl_one_sided_jacobi_svd_k64)
    w_svd = _det_harmonic((96, 32), seed=61, device=dev)
    u_s, s_s, vh_s = _mps_safe_svd_jacobi(w_svd, full_matrices=False)
    u_ref, s_ref, vh_ref = torch.linalg.svd(w_svd.cpu(), full_matrices=False)
    assert (s_s.cpu() - s_ref).abs().max().item() < 1e-4
    assert ((u_s * s_s.unsqueeze(0)) @ vh_s - w_svd).abs().max().item() < 1e-4

    # 4. Skew-Cayley 16x16 inv (already_formed=True and False, plus _fast_skew_cayley_inv_cuda)
    a16 = _det_harmonic((6, 16, 16), seed=71, device=dev)
    a16 = a16 - a16.transpose(-2, -1)
    m16 = torch.eye(16, device=dev) + 0.5 * a16
    m16_inv = _fast_skew_cayley_inv_cuda(m16, torch.eye(16, device=dev))
    assert (torch.matmul(m16, m16_inv) - torch.eye(16, device=dev)).abs().max().item() < 1e-5
    c_full = mk.msl_skew_cayley_inv(a16, dt=1.0, already_formed=False, full_cayley=True)
    assert (torch.matmul(c_full, c_full.transpose(-2, -1)) - torch.eye(16, device=dev)).abs().max().item() < 1e-5

    # 5. Halley/Cholesky SPD 64x64 inv (normal & 1e20 scale)
    for sc in (1.0, 1e20):
        x64 = _det_harmonic((4, 64, 64), seed=81, device=dev)
        g64 = (torch.matmul(x64, x64.transpose(-2, -1)) + 0.5 * torch.eye(64, device=dev)) * sc
        g64_inv = _halley_spd_inv_direct(g64, torch.eye(64, device=dev))
        assert torch.isfinite(g64_inv).all()
        assert (torch.matmul(g64, g64_inv) - torch.eye(64, device=dev)).abs().max().item() < 1e-4

    # 6. Block unit lower triangular inv (n=32 & n=64)
    for n_tr in (32, 64):
        l_tr = torch.tril(_det_harmonic((4, n_tr, n_tr), seed=90 + n_tr, device=dev) * 0.2, diagonal=-1)
        t_inv = mk.msl_block_unit_tril_inv(l_tr)
        assert (torch.matmul(torch.eye(n_tr, device=dev) + l_tr, t_inv) - torch.eye(n_tr, device=dev)).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# G3: Conway-Sloane E8 Packing vs C99 (0 diffs across 256 LUT & ties)
# ---------------------------------------------------------------------------

def test_g3_conway_sloane_e8_pack_exact_c99_parity() -> None:
    dev = torch.device("mps:0")
    lut_np = build_canonical_e8_lut256_np()
    lut_mps = torch.from_numpy(lut_np).to(dev)

    # Exact 256-root LUT roundtrip
    codes_lut = mk.msl_conway_sloane_e8_pack_u8(lut_mps)
    assert torch.equal(codes_lut.cpu().reshape(-1), torch.arange(256, dtype=torch.uint8))

    # Adversarial ties, ±0.0, H8 outer shell, NaN, and dense harmonic blocks vs C99
    rng_blocks = _det_harmonic((512, 8), seed=101, device=torch.device("cpu")) * 2.5
    rng_blocks[0, :] = 0.0
    rng_blocks[1, :] = -0.0
    rng_blocks[2, :] = torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0]) * 1.1  # odd neg tie
    rng_blocks[3, :] = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    rng_blocks[4, :] = torch.from_numpy(lut_np[241] * 1.2)
    rng_blocks[5, :] = torch.from_numpy(lut_np[255] * 1.3)
    rng_blocks[6, 0] = float("nan")
    rng_blocks = rng_blocks.contiguous()

    clib = get_compiled_c_lib()
    assert clib is not None
    c_codes = torch.empty((512,), dtype=torch.uint8)
    c_deq = torch.empty((512, 8), dtype=torch.float32)
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    clib.scar_conway_sloane_e8_encode_f32(
        ctypes.cast(rng_blocks.data_ptr(), f32_p),
        ctypes.c_int64(512),
        ctypes.cast(torch.from_numpy(lut_np).contiguous().data_ptr(), f32_p),
        ctypes.cast(c_codes.data_ptr(), u8_p),
        ctypes.cast(c_deq.data_ptr(), f32_p),
    )

    m_codes, m_deq_f32, m_deq_bf16 = mk.msl_conway_sloane_e8_encode(
        rng_blocks.to(dev), lut_mps, need_codes=True, need_dequant_f32=True, need_dequant_bf16=True
    )
    assert m_codes is not None and m_deq_f32 is not None and m_deq_bf16 is not None
    assert torch.equal(m_codes.cpu().reshape(-1), c_codes)
    assert torch.equal(m_deq_f32.cpu(), c_deq)
    assert torch.equal(m_deq_bf16.cpu(), c_deq.bfloat16())


# ---------------------------------------------------------------------------
# G4: Fused E8 + FWHT-64 + Ternary + Vernier + Cayley Gate Deriv + P2 Helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("out_f,n_rows,rank,v_bits,fast_r", [
    (1, 1, 0, 0, 0),
    (3, 17, 4, 4, 0),
    (4, 17, 8, 8, 4),
    (128, 17, 80, 0, 4),
    (384, 64, 8, 4, 0),
    (512, 3072, 8, 0, 0),
])
def test_g4_fused_e8_fwht64_ternary_vernier_parity_and_adjoint(
    out_f: int, n_rows: int, rank: int, v_bits: int, fast_r: int
) -> None:
    dev = torch.device("mps:0")
    in_f = 128

    x = _det_harmonic((n_rows, in_f), seed=201, device=dev)
    gy = _det_harmonic((n_rows, out_f), seed=202, device=dev)
    codes_u8 = mk.msl_conway_sloane_e8_pack_u8(_det_harmonic((out_f, in_f), seed=203, device=dev) * 1.5)

    if rank > 0:
        _, a_i8 = quantize_ternary_pure(_det_harmonic((rank, in_f), seed=204, device=dev))
        _, b_i8 = quantize_ternary_pure(_det_harmonic((out_f, rank), seed=205, device=dev))
        a_tern = pack_ternary_2bit(a_i8)
        b_tern = pack_ternary_2bit(b_i8)
    else:
        a_tern, b_tern = None, None

    if v_bits == 4:
        vor_pk = ((torch.arange(out_f * (in_f // 2), device=dev) * 37) % 256).to(torch.uint8).reshape(out_f, in_f // 2)
        v_delta = 1.20 / 7.5
    elif v_bits == 8:
        vor_pk = (((torch.arange(out_f * in_f, device=dev) * 53) % 255) - 127).to(torch.int8).reshape(out_f, in_f)
        v_delta = 1.28 / 127.0
    else:
        vor_pk = None
        v_delta = 0.0

    if fast_r > 0:
        ap_f16 = _det_harmonic((fast_r, in_f), seed=206, device=dev, dtype=torch.float16)
        bp_f16 = _det_harmonic((out_f, fast_r), seed=207, device=dev, dtype=torch.float16)
    else:
        ap_f16, bp_f16 = None, None

    tau_t = torch.full((), 1.35, dtype=torch.float32, device=dev)
    gam_t = torch.full((), 0.42, dtype=torch.float32, device=dev)

    y_m, xr_m = mk.msl_e8_fwht64_ternary_vernier_fwd(
        x, codes_u8, a_tern, b_tern, tau_t, gam_t,
        vor_packed=vor_pk, v_delta=v_delta, vernier_bits=v_bits, ap_f16=ap_f16, bp_f16=bp_f16,
    )
    gx_m = mk.msl_e8_fwht64_ternary_vernier_bwd_x(
        gy, codes_u8, a_tern, b_tern, tau_t, gam_t,
        vor_packed=vor_pk, v_delta=v_delta, vernier_bits=v_bits, ap_f16=ap_f16, bp_f16=bp_f16,
    )

    y_ref, xr_ref = mk.msl_e8_fwht64_ternary_vernier_fwd(
        x.cpu(), codes_u8.cpu(),
        a_tern.cpu() if a_tern is not None else None,
        b_tern.cpu() if b_tern is not None else None,
        tau_t.cpu(), gam_t.cpu(),
        vor_packed=vor_pk.cpu() if vor_pk is not None else None,
        v_delta=v_delta, vernier_bits=v_bits,
        ap_f16=ap_f16.cpu() if ap_f16 is not None else None,
        bp_f16=bp_f16.cpu() if bp_f16 is not None else None,
    )
    gx_ref = mk.msl_e8_fwht64_ternary_vernier_bwd_x(
        gy.cpu(), codes_u8.cpu(),
        a_tern.cpu() if a_tern is not None else None,
        b_tern.cpu() if b_tern is not None else None,
        tau_t.cpu(), gam_t.cpu(),
        vor_packed=vor_pk.cpu() if vor_pk is not None else None,
        v_delta=v_delta, vernier_bits=v_bits,
        ap_f16=ap_f16.cpu() if ap_f16 is not None else None,
        bp_f16=bp_f16.cpu() if bp_f16 is not None else None,
    )

    assert (y_m.cpu() - y_ref).abs().max().item() < 1e-3
    assert (xr_m.cpu() - xr_ref).abs().max().item() < 1e-4
    assert (gx_m.cpu() - gx_ref).abs().max().item() < 1e-3

    # Adjoint consistency <y, gy> == <x, gx>
    lhs = float((y_m.cpu().double() * gy.cpu().double()).sum().item())
    rhs = float((x.cpu().double() * gx_m.cpu().double()).sum().item())
    assert abs(lhs - rhs) <= 1e-3 * max(1.0, abs(lhs))


def test_g4_zero_fp32_weight_dram_alloc_in_packed_and_frozen_e8() -> None:
    dev = torch.device("mps:0")
    layer = E8SphericalLinear(in_features=256, out_features=512, scar_rank=8).to(dev)
    layer.freeze_to_packed()
    pk = layer._frozen_packed
    assert pk is not None
    x = _det_harmonic((4, 256), seed=210, device=dev)
    gy = _det_harmonic((4, 512), seed=211, device=dev)

    # Warmup shaders first
    _ = pk.forward(x, layer.lut_e8, layer.signs)
    _, xr, xa, ys = layer.forward_cached_for_analytic_bwd(x)
    _ = layer.accumulate_analytic_bwd(gy, x, xr, xa, ys)

    # 512 * 256 = 131,072 elements: no FP32 tensor >= 65,536 elements may be allocated!
    with _LargeFP32AllocTracker(min_elems=65536) as tr:
        _ = pk.forward(x, layer.lut_e8, layer.signs)
        _, xr2, xa2, ys2 = layer.forward_cached_for_analytic_bwd(x)
        _ = layer.accumulate_analytic_bwd(gy, x, xr2, xa2, ys2)
    assert tr.large_fp32_allocs == [], f"Unexpected large FP32 DRAM allocs: {tr.large_fp32_allocs}"


def test_g4_cayley_woodbury_step_with_gate_deriv_and_p2_helpers() -> None:
    dev = torch.device("mps:0")
    n, d, r, k_dir = 8, 64, 4, 3
    x = project_rows_to_unit_sphere(_det_harmonic((n, d), seed=220, device=dev))
    u = _det_harmonic((n, d, r), seed=221, device=dev) * 0.25
    v_base = _det_harmonic((n, d, r), seed=222, device=dev) * 0.25
    x_dot = _det_harmonic((n, k_dir, d), seed=223, device=dev) * 0.1
    v_dot_extra = _det_harmonic((n, k_dir, d, r), seed=224, device=dev) * 0.1

    for g_val in (0.0, 0.45, 1.0):
        gate = torch.full((n, 1), g_val, dtype=torch.float32, device=dev)
        y, dy_dg, y_dot, m_inv = cayley_woodbury_step_with_gate_deriv(
            x, u, v_base, gate, dt=-1.0, x_dot=x_dot, v_dot_extra=v_dot_extra
        )
        assert y_dot is not None and m_inv.shape == (n, 2 * r, 2 * r)
        y_ref = cayley_woodbury_step(x, u, gate.unsqueeze(-1) * v_base, dt=-1.0)
        assert (y - y_ref).abs().max().item() < 1e-5

        eps = 1e-3
        yp = cayley_woodbury_step(x, u, (gate + eps).unsqueeze(-1) * v_base, dt=-1.0)
        ym = cayley_woodbury_step(x, u, (gate - eps).unsqueeze(-1) * v_base, dt=-1.0)
        fd_dg = (yp - ym) / (2.0 * eps)
        assert (dy_dg - fd_dg).abs().max().item() < 1e-3

        for kd in range(k_dir):
            yp_k = cayley_woodbury_step(
                x + eps * x_dot[:, kd, :],
                u,
                gate.unsqueeze(-1) * v_base + eps * v_dot_extra[:, kd, :, :],
                dt=-1.0,
            )
            ym_k = cayley_woodbury_step(
                x - eps * x_dot[:, kd, :],
                u,
                gate.unsqueeze(-1) * v_base - eps * v_dot_extra[:, kd, :, :],
                dt=-1.0,
            )
            fd_k = (yp_k - ym_k) / (2.0 * eps)
            assert (y_dot[:, kd, :] - fd_k).abs().max().item() < 1e-3

    # P2 helpers: Tsallis-1.5 (V=256 and V=130) & F2 boundaries + coalesce
    for v_dim in (256, 130):
        sc = _det_harmonic((6, v_dim), seed=230 + v_dim, device=dev) * 2.5
        pm, lm = mk.msl_tsallis15_cap(sc)
        pc, lc = tsallis15_spherical_cap_probs_fast(sc.cpu())
        assert (pm.cpu() - pc).abs().max().item() < 1e-5
        assert (lm.cpu() - lc).abs().max().item() < 1e-5

    surp = _det_harmonic((4, 48), seed=240, device=dev).abs() * 0.5
    bids = ((torch.arange(4 * 48, device=dev) % 250) + 1).reshape(4, 48)
    bids[0, 12] = 2
    prior_age = torch.full((4,), 3, dtype=torch.int32, device=dev)
    brk_m, age_m = mk.msl_f2_causal_boundaries(
        surp, bids, coalesce_theta=0.32, max_patch_bytes=6, prior_patch_age=prior_age, hist_len=5
    )
    brk_c, age_c = compute_causal_pulse_boundaries(
        surp.cpu(), bids.cpu(), coalesce_theta=0.32, max_patch_bytes=6, prior_patch_age=prior_age.cpu(), hist_len=5, return_final_age=True
    )
    assert torch.equal(brk_m.cpu(), brk_c) and torch.equal(age_m.cpu(), age_c)

    hf = project_rows_to_unit_sphere(_det_harmonic((4, 48, 128), seed=241, device=dev))
    hw = project_rows_to_unit_sphere(_det_harmonic((4, 48, 128), seed=242, device=dev))
    hfm, hwm = mk.msl_f2_causal_coalesce(hf, hw, brk_m, max_patch_bytes=6, decay=0.85, pulse_mix=0.35)
    hfc_p = causal_coalesce_wave_pool(hf.cpu(), brk_c, max_patch_bytes=6, decay=0.85)
    hwc_p = causal_coalesce_wave_pool(hw.cpu(), brk_c, max_patch_bytes=6, decay=0.85)
    hfc = project_rows_to_unit_sphere(0.65 * hf.cpu() + 0.35 * hfc_p)
    hwc = project_rows_to_unit_sphere(0.65 * hw.cpu() + 0.35 * hwc_p)
    assert (hfm.cpu() - hfc).abs().max().item() < 1e-5
    assert (hwm.cpu() - hwc).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# G5: .sfield.scar 0.000000 Export Shock & mmap Zero-Copy Reload on MPS
# ---------------------------------------------------------------------------

def test_g5_sfield_scar_zero_export_shock_and_mmap_reload() -> None:
    dev = torch.device("mps:0")
    layer = E8SphericalLinear(in_features=128, out_features=64, scar_rank=8).to(dev)
    x = project_rows_to_unit_sphere(_det_harmonic((5, 128), seed=250, device=dev))

    y_before = layer(x)
    pk_cpu = layer.to_packed(device="cpu")
    layer.freeze_to_packed()
    y_frozen = layer(x)
    assert (y_before.cpu() - y_frozen.cpu()).abs().max().item() < 1e-5

    with tempfile.TemporaryDirectory() as tmpd:
        scar_path = Path(tmpd) / "m1_layer.sfield.scar"
        c_t, a_t, b_t = pk_cpu.resolved_tensors(torch.device("cpu"))
        save_scarfield_v7_container(
            {"arch": "m1_test"},
            {
                "e8::w::codes_u8": c_t.numpy(),
                "e8::w::a_tern": a_t.numpy(),
                "e8::w::b_tern": b_t.numpy(),
                "e8::w::scalars": np.asarray([pk_cpu.tau_base, pk_cpu.gamma_scar], dtype=np.float32),
                "e8::w::shape": np.asarray([pk_cpu.out_features, pk_cpu.in_features, pk_cpu.scar_rank], dtype=np.int32),
            },
            scar_path,
        )
        with ScarFieldMmapContainer(scar_path, verify_crc=True) as cont:
            sc = cont.arrays["e8::w::scalars"]
            shp = cont.arrays["e8::w::shape"]
            pk_mm = PackedE8TernaryMatrix(
                out_features=int(shp[0]),
                in_features=int(shp[1]),
                scar_rank=int(shp[2]),
                codes_u8=torch.empty((0,), dtype=torch.uint8),
                a_tern_packed=torch.empty((0,), dtype=torch.uint8),
                b_tern_packed=torch.empty((0,), dtype=torch.uint8),
                tau_base=float(sc[0]),
                gamma_scar=float(sc[1]),
                _mmap_views=(
                    cont.arrays["e8::w::codes_u8"],
                    cont.arrays["e8::w::a_tern"],
                    cont.arrays["e8::w::b_tern"],
                ),
            )
            cont.register_holder(pk_mm)
            y_mm = pk_mm.forward(x, layer.lut_e8, layer.signs)
            assert (y_frozen.cpu() - y_mm.cpu()).abs().max().item() < 1e-5
            del sc, shp, pk_mm

        # Full ScarFieldEngine .sfield.scar save + mmap reload on MPS
        cfg = ScarFieldConfig(
            vocab_size=256, d_form=64, d_world=64, d_bus=64, d_key=64,
            num_macro_cycles=1, s1_steps=1, s2_steps=1, wy_chunk_size=16,
            enable_multihop_buses=True, enable_reversible_harmonic_mixer=True,
            enable_adaptive_cap=True, biorth_slots=4,
        )
        eng = ScarFieldEngine(cfg).to(dev)
        eng.freeze_to_packed_e8()
        ids = ((torch.arange(2 * 16, device=dev) * 29 + 7) % 250 + 1).reshape(2, 16)
        out_before = eng.forward_sequence(ids)
        loss_before = float(eng.compute_loss(ids)["loss_cap"].item())
        eng_path = Path(tmpd) / "m1_eng.sfield.scar"
        eng.save_packed_scar_container(eng_path)
        eng_mm, cont_mm = ScarFieldEngine.load_packed_scar_mmap(eng_path, verify_crc=True)
        with cont_mm:
            eng_mm = eng_mm.to(dev)
            out_after = eng_mm.forward_sequence(ids)
            loss_after = float(eng_mm.compute_loss(ids)["loss_cap"].item())
            assert abs(loss_before - loss_after) < 1e-5
            assert (out_before["scores"].cpu() - out_after["scores"].cpu()).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# G6: Zero-Sync WATCH_OPS == [] + Driver <= 3.5 GiB + Static AST Purity
# ---------------------------------------------------------------------------

def test_g6_zero_sync_watch_ops_driver_budget_and_ast_purity() -> None:
    dev = torch.device("mps:0")
    x = _det_harmonic((8, 128), seed=260, device=dev)
    gy = _det_harmonic((8, 64), seed=261, device=dev)
    layer = E8SphericalLinear(in_features=128, out_features=64, scar_rank=8).to(dev)
    layer.freeze_to_packed()
    pk = layer._frozen_packed
    assert pk is not None

    m16 = torch.eye(16, device=dev) + 0.1 * (lambda m: m - m.T)(_det_harmonic((16, 16), seed=262, device=dev))
    m16_b = m16.unsqueeze(0).expand(4, 16, 16).contiguous()
    x64 = _det_harmonic((2, 64, 64), seed=263, device=dev)
    g64 = torch.matmul(x64, x64.transpose(-2, -1)) + 0.5 * torch.eye(64, device=dev)
    q_mat = _det_harmonic((2, 64, 16), seed=264, device=dev)
    u_c = _det_harmonic((8, 64, 4), seed=265, device=dev) * 0.2
    v_c = _det_harmonic((8, 64, 4), seed=266, device=dev) * 0.2
    gate_c = torch.full((8, 1), 0.5, dtype=torch.float32, device=dev)
    x_c = project_rows_to_unit_sphere(_det_harmonic((8, 64), seed=267, device=dev))
    x_dot_c = _det_harmonic((8, 2, 64), seed=268, device=dev) * 0.1

    def _run_m1_hot_ops() -> None:
        _ = project_rows_to_unit_sphere(x)
        _ = mk.msl_unit_rows_2e(x)
        _ = mk.msl_qr_factorize(q_mat, mode="reduced")
        _ = mk.msl_jacobi_eigh_sym(g64)
        _ = _fast_skew_cayley_inv_cuda(m16_b, torch.eye(16, device=dev))
        _ = _halley_spd_inv_direct(g64, torch.eye(64, device=dev))
        _ = mk.msl_conway_sloane_e8_pack_u8(x)
        _ = pk.forward(x, layer.lut_e8, layer.signs)
        _, xr, xa, ys = layer.forward_cached_for_analytic_bwd(x)
        _ = layer.accumulate_analytic_bwd(gy, x, xr, xa, ys)
        _ = cayley_woodbury_step_with_gate_deriv(x_c, u_c, v_c, gate_c, dt=-1.0, x_dot=x_dot_c)

    # Warmup shader compilation once
    _run_m1_hot_ops()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _MPSWatchMode() as wm:
            _run_m1_hot_ops()
    _assert_no_mps_fallback_warnings(caught)
    assert wm.watch_ops == [], f"Unexpected _MPSWatchMode hits: {wm.watch_ops}"

    hits = profile_watch_ops_dispatch(dev, _run_m1_hot_ops)
    assert hits == [], f"Unexpected profile_watch_ops_dispatch hits: {hits}"
    assert_driver_memory_bounded(dev)

    # AST purity across all 5 M1 files
    m1_src_files = [
        (p, REPO_ROOT / p)
        for p in (
            "scar_field/metal_kernels.py",
            "scar_field/e8_lattice.py",
            "scar_field/cayley_geodesic.py",
            "scar_codec/core.py",
        )
    ]
    m1_all_files = m1_src_files + [("tests/test_metal_kernels_m1.py", REPO_ROOT / "tests/test_metal_kernels_m1.py")]
    assert scan_hot_paths_for_syncs(m1_src_files) == []
    assert scan_hot_paths_for_float64(m1_src_files) == []
    assert scan_files_for_gaussians(m1_all_files) == []
    assert scan_files_for_autograd(m1_all_files) == []
    assert scan_files_for_legacy_layers(m1_all_files) == []


# ---------------------------------------------------------------------------
# G7: Iteration 2 Consolidated Defect Regression Tests (Fixes 1..9)
# ---------------------------------------------------------------------------

def test_g7_iter2_unit_rows_bwd_qr_svd_subnormal_and_half_clamp() -> None:
    dev = torch.device("mps:0")
    cpu = torch.device("cpu")

    # Fix 1a: msl_unit_rows_bwd_2e normal (1.0, 1.0) and subnormal (1e-40, 1e-38)
    for sc_x, sc_g in ((1.0, 1.0), (1e-40, 1e-38)):
        x_c = _det_harmonic((6, 64), seed=301, device=cpu) * sc_x
        g_c = _det_harmonic((6, 64), seed=302, device=cpu) * sc_g
        pm = mk.msl_unit_rows_bwd_2e(x_c.to(dev), g_c.to(dev))
        pc = _riemannian_sphere_tangent_pullback_2e(g_c, x_c)
        rel = float(((pm.cpu() - pc).abs().max() / pc.abs().max()).item())
        assert rel < 1e-5, f"bwd rel={rel} for scales=({sc_x}, {sc_g})"
        # Orthogonality <grad_x, x> == 0
        x_u, _ = mk.msl_unit_rows_2e(x_c)
        pm_u, _ = mk.msl_unit_rows_2e(pm.cpu())
        assert float((pm_u * x_u).sum(dim=-1).abs().max().item()) < 1e-5

    # Fix 1b: broadcastable g_exp on 3D inputs
    x3_c = _det_harmonic((2, 3, 64), seed=303, device=cpu)
    g3_c = _det_harmonic((2, 3, 64), seed=304, device=cpu)
    for ge_shape in ((2, 1, 1), (1, 3, 1)):
        ge_c = _det_harmonic(ge_shape, seed=305, device=cpu).round().to(torch.int32) * 5
        pm_b = mk.msl_unit_rows_bwd_2e(x3_c.to(dev), g3_c.to(dev), g_exp=ge_c.to(dev))
        pc_b = _riemannian_sphere_tangent_pullback_2e(g3_c, x3_c, g_exp=ge_c)
        rel_b = float(((pm_b.cpu() - pc_b).abs().max() / pc_b.abs().max()).item())
        assert rel_b < 1e-5

    # Fix 1c: NaN/Inf propagation when sanitize_nonfinite=False
    g_nf = g3_c.to(dev).clone()
    g_nf[0, 1, 5] = float("nan")
    g_nf[1, 2, 7] = float("inf")
    pm_nf = mk.msl_unit_rows_bwd_2e(x3_c.to(dev), g_nf, sanitize_nonfinite=False)
    assert torch.isfinite(pm_nf[0, 0]).all()
    assert torch.isnan(pm_nf[0, 1]).any()
    assert torch.isnan(pm_nf[1, 2]).any()

    # Fix 2: QR ill-conditioned (46, 17) + rank-1 fb_cols in-span + _mps_safe_svd_jacobi k=17, 52, 64
    a_ill = _det_harmonic((46, 4), seed=310, device=dev) @ _det_harmonic((4, 17), seed=311, device=dev)
    q_ill, r_ill = mk.msl_qr_factorize(a_ill)
    assert float((q_ill.T @ q_ill - torch.eye(17, device=dev)).abs().max().item()) < 1e-5
    assert float((q_ill @ r_ill - a_ill).abs().max().item()) < 1e-5

    z_r1 = _det_harmonic((64, 1), seed=312, device=dev).expand(64, 8).clone()
    fb_in = _det_harmonic((64, 1), seed=312, device=dev).expand(64, 8).clone()
    fb_in[:, 3:] = _det_harmonic((64, 5), seed=313, device=dev)
    q_fb = _mps_col_norm_chol_qr3_safe(z_r1, torch.eye(8, device=dev), fb_in)
    assert float((q_fb.T @ q_fb - torch.eye(8, device=dev)).abs().max().item()) < 1e-5

    for k in (17, 52, 64):
        w_rd = _det_harmonic((64, k), seed=320 + k, device=dev)
        w_rd[:, k // 3 :] = 0.0
        w_rd[:, 2] = w_rd[:, 0] * 2.0
        u_s, s_s, vh_s = _mps_safe_svd_jacobi(w_rd, full_matrices=False)
        _, s_ref, _ = torch.linalg.svd(w_rd.cpu(), full_matrices=False)
        assert float((s_s.cpu() - s_ref).abs().max().item()) < 1e-4
        assert float((u_s.T @ u_s - torch.eye(k, device=dev)).abs().max().item()) < 1e-5
        assert float((vh_s @ vh_s.T - torch.eye(k, device=dev)).abs().max().item()) < 1e-5
        assert float(((u_s * s_s.unsqueeze(0)) @ vh_s - w_rd).abs().max().item()) < 1e-5

    # Fix 3: msl_one_sided_jacobi_svd_k64 subnormal 1e-40 (well-conditioned)
    for k in (17, 64):
        base_wc = torch.eye(k, dtype=torch.float32, device=cpu) + 0.2 * _det_harmonic((k, k), seed=330 + k, device=cpu)
        r_sub_c = base_wc * 1e-40
        v_sub = mk.msl_one_sided_jacobi_svd_k64(r_sub_c.to(dev))
        s_m = (r_sub_c.double() @ v_sub.cpu().double()).norm(dim=0).sort(descending=True).values
        s_c = torch.linalg.svdvals(r_sub_c.double())
        rel_sub = float(((s_m - s_c).abs() / s_c.clamp(min=1e-45)).max().item())
        assert rel_sub < 1e-5
        assert float((v_sub.T @ v_sub - torch.eye(k, device=dev)).abs().max().item()) < 1e-5

    # Fix 4: msl_squash_uv_norm_2e subnormal 1e-40 & 1e-38
    for sc in (1e-40, 1e-38):
        uv_c = _det_harmonic((4, 2, 64, 3), seed=340, device=cpu) * sc
        um, im = _squash_uv_norm_2e_impl(uv_c.to(dev))
        uc, ic = _squash_uv_norm_2e_impl(uv_c)
        assert float(um.abs().max().item()) > 0.0
        rel_u = float(((um.cpu() - uc).abs() / uc.abs().max()).max().item())
        assert rel_u < 1e-5
        assert float((im.cpu() - ic).abs().max().item()) < 1e-5

    # Fix 5: msl_f2_causal_coalesce non-break subnormal 1e-40
    hf_c = _det_harmonic((1, 6, 64), seed=350, device=cpu) * 1e-40
    hw_c = _det_harmonic((1, 6, 64), seed=351, device=cpu) * 1e-40
    brk = torch.zeros((1, 6), dtype=torch.bool, device=dev)
    hfm, hwm = mk.msl_f2_causal_coalesce(hf_c.to(dev), hw_c.to(dev), brk, max_patch_bytes=6, decay=0.85, pulse_mix=0.35)
    assert float((hfm.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float((hwm.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
    hfc_p = causal_coalesce_wave_pool(hf_c, brk.cpu(), max_patch_bytes=6, decay=0.85)
    hfc = project_rows_to_unit_sphere(0.65 * hf_c + 0.35 * hfc_p)
    assert float((hfm.cpu() - hfc).abs().max().item()) < 1e-5

    # Fix 8: float16 / bfloat16 nrm clamp in msl_unit_rows_2e
    for dt_h in (torch.float16, torch.bfloat16):
        fmax = torch.finfo(dt_h).max
        xh = torch.full((2, 64), fmax, dtype=dt_h, device=dev)
        uh, nh = mk.msl_unit_rows_2e(xh)
        assert torch.isfinite(uh).all() and torch.isfinite(nh).all()
        assert float(nh[0, 0].item()) == float(fmax)


def test_g7_iter2_cayley_dt_scalar_exp_and_shared_frozen_bwd() -> None:
    dev = torch.device("mps:0")
    cpu = torch.device("cpu")

    # Fix 6: cayley_woodbury_step_with_gate_deriv tensor dt broadcasting (0-D, [N], [N,1], [B,T,1])
    x2 = project_rows_to_unit_sphere(_det_harmonic((8, 64), seed=360, device=dev))
    u2 = _det_harmonic((8, 64, 4), seed=361, device=dev) * 0.2
    v2 = _det_harmonic((8, 64, 4), seed=362, device=dev) * 0.2
    g2 = torch.full((8, 1), 0.5, dtype=torch.float32, device=dev)
    xd2 = _det_harmonic((8, 2, 64), seed=363, device=dev) * 0.1
    vd2 = _det_harmonic((8, 2, 64, 4), seed=364, device=dev) * 0.1
    y0, dg0, yd0, _ = cayley_woodbury_step_with_gate_deriv(x2, u2, v2, g2, dt=-1.0, x_dot=xd2, v_dot_extra=vd2)
    assert yd0 is not None
    for dt_t in (
        torch.tensor(-1.0, device=dev),
        torch.full((8,), -1.0, device=dev),
        torch.full((8, 1), -1.0, device=dev),
    ):
        y1, dg1, yd1, _ = cayley_woodbury_step_with_gate_deriv(x2, u2, v2, g2, dt=dt_t, x_dot=xd2, v_dot_extra=vd2)
        assert yd1 is not None
        assert float((y1 - y0).abs().max().item()) < 1e-5
        assert float((dg1 - dg0).abs().max().item()) < 1e-5
        assert float((yd1 - yd0).abs().max().item()) < 1e-5

    x3 = project_rows_to_unit_sphere(_det_harmonic((2, 4, 64), seed=365, device=dev))
    u3 = _det_harmonic((2, 4, 64, 4), seed=366, device=dev) * 0.2
    v3 = _det_harmonic((2, 4, 64, 4), seed=367, device=dev) * 0.2
    g3 = torch.full((2, 4, 1), 0.5, dtype=torch.float32, device=dev)
    xd3 = _det_harmonic((2, 4, 2, 64), seed=368, device=dev) * 0.1
    vd3 = _det_harmonic((2, 4, 2, 64, 4), seed=369, device=dev) * 0.1
    y3_s, dg3_s, yd3_s, _ = cayley_woodbury_step_with_gate_deriv(x3, u3, v3, g3, dt=-1.0, x_dot=xd3, v_dot_extra=vd3)
    y3_t, dg3_t, yd3_t, _ = cayley_woodbury_step_with_gate_deriv(
        x3, u3, v3, g3, dt=torch.full((2, 4, 1), -1.0, device=dev), x_dot=xd3, v_dot_extra=vd3
    )
    assert yd3_s is not None and yd3_t is not None
    assert float((y3_t - y3_s).abs().max().item()) < 1e-5
    assert float((dg3_t - dg3_s).abs().max().item()) < 1e-5
    assert float((yd3_t - yd3_s).abs().max().item()) < 1e-5

    # Fix 7 & 9c: _prepare_scalar_and_exp_args + r_rank % 4 guard
    codes = mk.msl_conway_sloane_e8_pack_u8(_det_harmonic((16, 128), seed=370, device=dev))
    _, a_i8 = quantize_ternary_pure(_det_harmonic((8, 128), seed=371, device=dev))
    _, b_i8 = quantize_ternary_pure(_det_harmonic((16, 8), seed=372, device=dev))
    a_pk = pack_ternary_2bit(a_i8)
    b_pk = pack_ternary_2bit(b_i8)
    xe = _det_harmonic((4, 128), seed=373, device=dev)
    gye = _det_harmonic((4, 16), seed=374, device=dev)

    e20 = torch.full((), 20, dtype=torch.int32, device=dev)
    e0 = torch.zeros((), dtype=torch.int32, device=dev)
    y_a, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(xe, codes, a_pk, b_pk, 1.0, 1.0, e_tau=e20, e_gam=None)
    y_b, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(xe, codes, a_pk, b_pk, 1.0, 1.0, e_tau=e20, e_gam=e0)
    assert float((y_a - y_b).abs().max().item()) < 1e-4

    gx_a = mk.msl_e8_fwht64_ternary_vernier_bwd_x(gye, codes, a_pk, b_pk, 1.0, 1.0, e_tau=None, e_gam=e20)
    gx_b = mk.msl_e8_fwht64_ternary_vernier_bwd_x(gye, codes, a_pk, b_pk, 1.0, 1.0, e_tau=e0, e_gam=e20)
    assert float((gx_a - gx_b).abs().max().item()) < 1e-4

    e40 = torch.full((), 40, dtype=torch.int32, device=dev)
    y_z0, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(xe, codes, a_pk, b_pk, 0.0, 0.75, e_tau=e40, e_gam=None)
    y_z1, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(xe, codes, a_pk, b_pk, 0.0, 0.75)
    assert float((y_z0 - y_z1).abs().max().item()) < 1e-5

    e80 = torch.full((), 80, dtype=torch.int32, device=dev)
    en80 = torch.full((), -80, dtype=torch.int32, device=dev)
    y_zt0, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(
        xe, codes, a_pk, b_pk, torch.zeros((), device=dev), torch.ones((), device=dev), e_tau=e80, e_gam=en80
    )
    y_zt1, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(
        xe, codes, a_pk, b_pk, 0.0, 1.0, e_tau=None, e_gam=en80
    )
    assert float(y_zt0.abs().max().item()) > 0.0
    assert float((y_zt0 - y_zt1).abs().max().item()) < 1e-12

    x3e = _det_harmonic((2, 4, 128), seed=375, device=cpu)
    gy3e = _det_harmonic((2, 4, 16), seed=376, device=cpu)
    ex_b = torch.tensor([[[3]], [[-3]]], dtype=torch.int32)
    y_ex_m, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(x3e.to(dev), codes, a_pk, b_pk, 1.0, 1.0, e_x=ex_b.to(dev))
    y_ex_c, _ = mk.msl_e8_fwht64_ternary_vernier_fwd(x3e, codes.cpu(), a_pk.cpu(), b_pk.cpu(), 1.0, 1.0, e_x=ex_b)
    assert float((y_ex_m.cpu() - y_ex_c).abs().max().item()) < 1e-3
    gx_ex_m = mk.msl_e8_fwht64_ternary_vernier_bwd_x(gy3e.to(dev), codes, a_pk, b_pk, 1.0, 1.0, e_x=ex_b.to(dev))
    gx_ex_c = mk.msl_e8_fwht64_ternary_vernier_bwd_x(gy3e, codes.cpu(), a_pk.cpu(), b_pk.cpu(), 1.0, 1.0, e_x=ex_b)
    assert float((gx_ex_m.cpu() - gx_ex_c).abs().max().item()) < 1e-3

    with pytest.raises(ValueError, match="divisible by 4"):
        mk.msl_e8_fwht64_ternary_vernier_fwd(
            xe, codes, torch.zeros((3, 32), dtype=torch.uint8, device=dev), torch.zeros((16, 1), dtype=torch.uint8, device=dev), 1.0, 1.0
        )
    with pytest.raises(ValueError, match="divisible by 4"):
        mk.msl_e8_fwht64_ternary_vernier_bwd_x(
            gye, codes, torch.zeros((3, 32), dtype=torch.uint8, device=dev), torch.zeros((16, 1), dtype=torch.uint8, device=dev), 1.0, 1.0
        )

    # Fix 9a: frozen _shared_crystal_source child accumulate_analytic_bwd has 0 large FP32 DRAM allocs
    master = E8SphericalLinear(in_features=256, out_features=512, scar_rank=8).to(dev)
    child = E8SphericalLinear(in_features=256, out_features=512, scar_rank=8).to(dev)
    child.bind_shared_e8_crystal(master)
    master.freeze_to_packed()
    x_sh = _det_harmonic((4, 256), seed=380, device=dev)
    gy_sh = _det_harmonic((4, 512), seed=381, device=dev)
    _ = child.forward_cached_for_analytic_bwd(x_sh)
    with _LargeFP32AllocTracker(min_elems=65536) as tr:
        y_sh, xr_sh, xa_sh, ys_sh = child.forward_cached_for_analytic_bwd(x_sh)
        gx_sh = child.accumulate_analytic_bwd(gy_sh, x_sh, xr_sh, xa_sh, ys_sh)
    assert tr.large_fp32_allocs == [], f"Unexpected large FP32 allocs in frozen shared bwd: {tr.large_fp32_allocs}"
    lhs_sh = float((y_sh.cpu().double() * gy_sh.cpu().double()).sum().item())
    rhs_sh = float((x_sh.cpu().double() * gx_sh.cpu().double()).sum().item())
    assert abs(lhs_sh - rhs_sh) <= 1e-3 * max(1.0, abs(lhs_sh))


# ---------------------------------------------------------------------------
# G8: Iteration 3 P1/C1 Parity Regression Tests
# ---------------------------------------------------------------------------

def test_g8_iter3_c1_cap_ternary_quant_and_pullback_parity() -> None:
    dev = torch.device("mps:0")
    cpu = torch.device("cpu")

    # 1. msl_rational_c1_ternary_pullback broadcastable g_exp shapes
    w3_c = _det_harmonic((2, 3, 64), seed=401, device=cpu)
    g3_c = _det_harmonic((2, 3, 64), seed=402, device=cpu)
    ge_variants = [
        torch.tensor([[[10]], [[-10]]], dtype=torch.int32),
        torch.tensor([[[5], [0], [-5]]], dtype=torch.int32),
        torch.tensor([[2, -3, 4], [-1, 0, 5]], dtype=torch.int32),
        torch.tensor([2, -3, 4, -1, 0, 5], dtype=torch.int32),
        torch.tensor([[2], [-3], [4], [-1], [0], [5]], dtype=torch.int32),
    ]
    for ge_c in ge_variants:
        pm = mk.msl_rational_c1_ternary_pullback(g3_c.to(dev), w3_c.to(dev), g_exp=ge_c.to(dev))
        pc = mk.msl_rational_c1_ternary_pullback(g3_c, w3_c, g_exp=ge_c)
        rel = float(((pm.cpu() - pc).abs().max() / pc.abs().max().clamp(min=1e-12)).item())
        assert rel < 1e-5, f"ternary pullback broadcast g_exp shape={tuple(ge_c.shape)} rel={rel}"

    # 2. msl_rational_c1_ternary_pullback NaN/Inf parity with g_exp=None and g_exp!=None
    w_nf_c = _det_harmonic((4, 64), seed=403, device=cpu)
    g_nf_c = _det_harmonic((4, 64), seed=404, device=cpu)
    g_nf_c[0, 2] = float("nan")
    g_nf_c[1, 2] = float("inf")
    ge4_c = torch.tensor([[3], [-3], [0], [2]], dtype=torch.int32)
    for ge_arg in (None, ge4_c):
        pm_nf = mk.msl_rational_c1_ternary_pullback(
            g_nf_c.to(dev), w_nf_c.to(dev), g_exp=(None if ge_arg is None else ge_arg.to(dev))
        )
        pc_nf = mk.msl_rational_c1_ternary_pullback(g_nf_c, w_nf_c, g_exp=ge_arg)
        assert torch.equal(torch.isnan(pm_nf.cpu()), torch.isnan(pc_nf))
        assert torch.allclose(
            torch.nan_to_num(pm_nf.cpu(), nan=0.0),
            torch.nan_to_num(pc_nf, nan=0.0),
            rtol=1e-5,
            atol=1e-5,
        )

    # 3. msl_c1_cap_post_dot_2e e_pos_tot==0 on pos_f<=0 & Inf/NaN preservation
    cs_a = torch.tensor(
        [
            [0.9, 0.2, -0.5, 0.0],
            [0.9, 0.5, -0.1, 0.3],
            [0.9, 0.1, -0.2, 0.8],
            [0.9, 0.9, 0.9, 0.9],
        ],
        dtype=torch.float32,
        device=cpu,
    )
    eh_a = torch.tensor([[0], [50], [-10], [120]], dtype=torch.int32, device=cpu)
    iz_a = torch.tensor([[False], [False], [False], [True]], dtype=torch.bool, device=cpu)
    kap_a = torch.tensor([0.2, 0.5, 0.1, 0.95], dtype=torch.float32, device=cpu)
    m_out = mk.msl_c1_cap_post_dot_2e(cs_a.to(dev), eh_a.to(dev), iz_a.to(dev), kap_a.to(dev))
    c_out = mk.msl_c1_cap_post_dot_2e(cs_a, eh_a, iz_a, kap_a)
    for idx in range(7):
        mv = m_out[idx].cpu()
        cv = c_out[idx]
        if mv.dtype == torch.int32:
            assert torch.equal(mv, cv), f"msl_c1_cap_post_dot_2e int idx={idx} mismatch"
        else:
            assert torch.allclose(mv, cv, rtol=1e-6, atol=1e-7), f"msl_c1_cap_post_dot_2e idx={idx} mismatch"

    cs_nf = torch.tensor([[float("nan"), float("inf"), float("-inf"), 0.5]], dtype=torch.float32, device=cpu)
    eh_nf = torch.zeros((1, 1), dtype=torch.int32, device=cpu)
    iz_nf = torch.zeros((1, 1), dtype=torch.bool, device=cpu)
    m_nf = mk.msl_c1_cap_post_dot_2e(cs_nf.to(dev), eh_nf.to(dev), iz_nf.to(dev), kap_a.to(dev))
    c_nf = mk.msl_c1_cap_post_dot_2e(cs_nf, eh_nf, iz_nf, kap_a)
    for idx in range(7):
        mv = m_nf[idx].cpu()
        cv = c_nf[idx]
        assert torch.equal(torch.isnan(mv), torch.isnan(cv)), f"msl_c1_cap_post_dot_2e nan idx={idx}"
        assert torch.equal(torch.isinf(mv), torch.isinf(cv)), f"msl_c1_cap_post_dot_2e inf idx={idx}"
        assert torch.allclose(
            torch.nan_to_num(mv.float(), nan=0.0, posinf=0.0, neginf=0.0),
            torch.nan_to_num(cv.float(), nan=0.0, posinf=0.0, neginf=0.0),
            rtol=1e-6,
            atol=1e-7,
        )

    # 4. msl_quantize_ternary_pure NaN/Inf full-row zeroing parity
    wq_c = _det_harmonic((3, 64), seed=405, device=cpu)
    wq_c[0, 3] = float("nan")
    wq_c[1, 5] = float("inf")
    qfm, qim = quantize_ternary_pure(wq_c.to(dev))
    qfc, qic = quantize_ternary_pure(wq_c)
    assert torch.equal(qfm.cpu(), qfc)
    assert torch.equal(qim.cpu(), qic)
    assert float(qfm[0].abs().sum().item()) == 0.0
    assert float(qfm[1].abs().sum().item()) == 0.0
    assert float(qfm[2].abs().sum().item()) > 0.0

    # 5. msl_unit_rows_bwd_2e sanitize_nonfinite=True with NaN/Inf in g_u
    x_u_c = _det_harmonic((3, 64), seed=406, device=cpu)
    g_u_c = _det_harmonic((3, 64), seed=407, device=cpu)
    g_u_c[0, 1] = float("nan")
    g_u_c[1, 2] = float("inf")
    ge_u_c = torch.tensor([[2], [-2], [0]], dtype=torch.int32)
    for ge_arg in (None, ge_u_c):
        pm_u = mk.msl_unit_rows_bwd_2e(
            x_u_c.to(dev),
            g_u_c.to(dev),
            g_exp=(None if ge_arg is None else ge_arg.to(dev)),
            sanitize_nonfinite=True,
        )
        pc_u = mk.msl_unit_rows_bwd_2e(x_u_c, g_u_c, g_exp=ge_arg, sanitize_nonfinite=True)
        assert torch.equal(torch.isnan(pm_u.cpu()), torch.isnan(pc_u))
        assert torch.allclose(
            torch.nan_to_num(pm_u.cpu(), nan=0.0),
            torch.nan_to_num(pc_u, nan=0.0),
            rtol=1e-5,
            atol=1e-5,
        )

